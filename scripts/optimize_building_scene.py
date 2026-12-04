"""Optimize a metre-scale, textured campus GLB with Y up.

Fits local structural planes across the scene, constrains small deviations
with an edge guard, removes speck-sized detached triangles, and closes small
coplanar internal rims with compatible UVs. The input is a static GLB with
untransformed meshes, embedded textures, normals, and one UV set.
"""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from repair_building_planes import (
    attribute,
    cast,
    export,
    leaf_primitives,
    make_buffer_view,
    mesh_arrays,
    ray_scene,
    read_glb,
)


STRUCTURE = {"none", "concrete", "paint", "glass", "tile", "metal", "asphalt", "brick", "stone", "ceramic"}
CLOSABLE = {"concrete", "paint", "tile", "asphalt", "brick", "stone", "ceramic", "metal"}
CELL = 14.0
MARGIN = 3.0


def triangle_normals(points, faces):
    a, b, c = points[faces].transpose(1, 0, 2)
    vectors = np.cross(b - a, c - a)
    lengths = np.linalg.norm(vectors, axis=1)
    return vectors / np.maximum(lengths[:, None], 1e-14), lengths / 2


def edge_groups(faces):
    edges = np.stack((faces, np.roll(faces, -1, axis=1)), axis=-1).reshape(-1, 2)
    ordered = np.sort(edges, axis=1)
    order = np.lexsort((ordered[:, 1], ordered[:, 0]))
    first = np.r_[0, np.flatnonzero(np.any(np.diff(ordered[order], axis=0), axis=1)) + 1]
    lengths = np.diff(np.r_[first, len(order)])
    return edges, order, first, lengths


def detached_faces(verts, faces, area, protected):
    edges = np.stack((faces, np.roll(faces, -1, axis=1)), axis=-1).reshape(-1, 2)
    graph = coo_matrix(
        (np.ones(len(edges), dtype=bool), (edges[:, 0], edges[:, 1])),
        shape=(len(verts), len(verts)),
    ).tocsr()
    total, labels = connected_components(graph, directed=False)
    owners = labels[faces[:, 0]]
    counts = np.bincount(owners, minlength=total)
    areas = np.bincount(owners, weights=area, minlength=total)
    fixed = np.bincount(owners[protected], minlength=total) > 0
    tiny = (counts > 0) & (counts <= 24) & (areas <= .8) & ~fixed
    used = np.bincount(faces.ravel(), minlength=len(verts)) > 0
    main = used & (counts[labels] >= 100)
    candidates = np.flatnonzero(tiny[labels] & used)
    if not main.any() or not len(candidates):
        return np.zeros(len(faces), dtype=bool)
    distance, _ = cKDTree(verts[main]).query(verts[candidates], workers=4)
    minimum = np.full(total, np.inf)
    np.minimum.at(minimum, labels[candidates], distance)
    return tiny[owners] & (minimum[owners] > 1.2)


def building_directions(normals, area, eligible):
    wall = eligible & (np.abs(normals[:, 1]) < .34)
    azimuth = np.arctan2(normals[wall, 2], normals[wall, 0]) % np.pi
    hist = np.histogram(azimuth, bins=90, range=(0, np.pi), weights=np.minimum(area[wall], 1.5))[0]
    smooth = gaussian_filter1d(hist, 2.0, mode="wrap")
    peak = smooth.max()
    axes = [np.array([0., 1., 0.])]
    for _ in range(4):
        i = int(smooth.argmax())
        if not peak or smooth[i] < .23 * peak:
            break
        theta = (i + .5) * np.pi / len(hist)
        axes.append(np.array([np.cos(theta), 0., np.sin(theta)]))
        smooth[(i + np.arange(-12, 13)) % len(hist)] = 0
    return np.array(axes)


def tangent_frame(axis):
    seed = np.array([1., 0., 0.]) if abs(axis[1]) > .8 else np.array([0., 1., 0.])
    u = np.cross(seed, axis)
    u /= np.linalg.norm(u)
    return np.stack((u, np.cross(axis, u)), axis=1)


def weighted_plane(points, weights):
    center = np.average(points, weights=weights, axis=0)
    offsets = points - center
    cov = (offsets * weights[:, None]).T @ offsets / weights.sum()
    sizes, axes = np.linalg.eigh(cov)
    return center, axes[:, 0], sizes


def plane_layers(points, areas, axis, min_area):
    projection = points @ axis
    weights = np.minimum(areas, 1.3)
    possible = np.ones(len(points), dtype=bool)
    step = .17
    bins = np.floor((projection - projection.min()) / step).astype(int)
    for _ in range(6):
        mass = np.bincount(bins[possible], weights=weights[possible], minlength=int(bins.max()) + 1)
        window = np.convolve(mass, np.ones(5), mode="full")
        peak = int(window.argmax()) - 2
        seed = possible & (np.abs(bins - peak) <= 2)
        if seed.sum() < 18 or areas[seed].sum() < min_area:
            break
        support = seed
        for tolerance in (.23, .19, .16):
            center, normal, spreads = weighted_plane(points[support], weights[support])
            if abs(normal @ axis) < .94 or spreads[1] < .4:
                break
            residual = np.abs((points - center) @ normal)
            support = possible & (residual <= tolerance)
            if support.sum() < 18 or areas[support].sum() < min_area:
                break
        else:
            if areas[seed & support].sum() >= .55 * areas[seed].sum():
                if normal @ axis < 0:
                    normal = -normal
                yield center, normal, support
        possible &= ~(seed | support)


def proposal_for_planes(vertices, faces, normals, areas, materials, eligible, rims, args):
    centers = vertices[faces].mean(axis=1)
    axes = building_directions(normals, areas, eligible)
    projections = np.abs(normals @ axes.T)
    family = projections.argmax(axis=1)
    movement = np.zeros_like(vertices, dtype=np.float64)
    shading = np.zeros_like(movement)
    mass = np.zeros(len(vertices))
    accepted = 0
    reference_distance = np.zeros(len(vertices))
    for label, axis in enumerate(axes):
        chosen = np.flatnonzero(eligible & (family == label) & (projections[:, label] >= .85))
        if not len(chosen):
            continue
        edge = rims.copy()
        edge[faces[(projections[:, label] < .72) | (materials == "repair")].ravel()] = True
        basis = tangent_frame(axis)
        uv = centers[chosen] @ basis
        cells = np.floor(uv / CELL).astype(int)
        by_cell = defaultdict(list)
        for i, (a, b) in enumerate(cells):
            by_cell[(a, b)].append(i)
        for (a, b), core in by_cell.items():
            if areas[chosen[core]].sum() < args.min_plane_area_m2 / 2:
                continue
            start = np.array([a, b]) * CELL
            related = np.array([i for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                                for i in by_cell.get((a+dx, b+dy), ())], dtype=int)
            expanded = (((uv[related] >= start-MARGIN) & (uv[related] <= start+CELL+MARGIN)).all(axis=1))
            indices = chosen[related[expanded]]
            for center, plane, on_plane in plane_layers(centers[indices], areas[indices], axis, args.min_plane_area_m2):
                approaching = np.unique(faces[indices[on_plane]])
                approaching = approaching[~edge[approaching]]
                coords = vertices[approaching]
                deviation = (coords - center) @ plane
                viable = (np.abs(deviation) >= .004) & (np.abs(deviation) <= .21)
                ids = approaching[viable]
                if not len(ids):
                    continue
                deviation = deviation[viable]
                vxy = coords[viable] @ basis
                beyond = np.maximum(np.maximum(start-vxy, vxy-(start+CELL)), 0)
                fade = np.clip(1-beyond.max(axis=1)/MARGIN, 0, 1)
                if not np.any(fade):
                    continue
                shift = np.clip(.78 * deviation, -args.max_shift_m, args.max_shift_m)
                movement[ids] -= plane[None, :] * (shift*fade)[:, None]
                shading[ids] += plane[None, :] * fade[:, None]
                reference_distance[ids] += (deviation * fade)
                mass[ids] += fade
                accepted += 1
    active = mass > 0
    movement[active] /= mass[active, None]
    shade_size = np.linalg.norm(shading, axis=1)
    shading[active] /= np.maximum(shade_size[active, None], 1e-10)
    reference_distance[active] /= mass[active]
    return movement, shading, active, reference_distance, accepted


def protect_triangles(vertices, faces, welded, normal, area, move, active):
    blocked = set()
    # Revert the vertices of any triangle that would fold or become very thin.
    keys = welded[faces]
    while True:
        affected = active[keys].any(axis=1)
        indices = np.flatnonzero(affected & (area > 1e-8))
        if not len(indices):
            break
        n, size = triangle_normals(vertices+move[welded], faces[indices])
        angle = np.einsum("ij,ij->i", n, normal[indices])
        failed = indices[(angle < .74) | (size < .35*area[indices])]
        if not len(failed):
            break
        revert = np.unique(keys[failed])
        revert = revert[active[revert]]
        if not len(revert):
            raise RuntimeError("Unable to retain valid triangle orientation")
        active[revert] = False
        move[revert] = 0
        blocked.update(revert.tolist())
    return len(blocked)


def trace_rims(edges, order, first, lengths):
    boundary = order[first[lengths == 1]]
    successor = defaultdict(list)
    degree = Counter()
    for eid in boundary:
        a,b = map(int, edges[eid])
        successor[a].append((b,eid))
        degree[a] += 1
        degree[b] += 1
    seen = set()
    for start in successor:
        if start in seen or degree[start] != 2:
            continue
        loop=[]
        tip=start
        while tip not in seen and degree[tip]==2 and len(successor.get(tip, ()))==1:
            seen.add(tip)
            dest,eid=successor[tip][0]
            loop.append(eid)
            tip=dest
        if tip==start and 3<=len(loop)<=36:
            yield np.array(loop)


def cross2(a, b):
    return a[0]*b[1]-a[1]*b[0]


def triangulate_rim(uv):
    """Ear clipping for a consistently counter-clockwise simple polygon."""
    keep=list(range(len(uv)))
    triangles=[]
    while len(keep)>3:
        for i,b in enumerate(keep):
            a,c=keep[i-1],keep[(i+1)%len(keep)]
            p,q,r=uv[[a,b,c]]
            if cross2(q-p,r-p)<=1e-8:
                continue
            other=[k for k in keep if k not in (a,b,c)]
            z=uv[other]
            edges=np.array([q-p,r-q,p-r])
            offsets=z[None,:,:]-np.array([p,q,r])[:,None,:]
            values=edges[:,0,None]*offsets[:,:,1]-edges[:,1,None]*offsets[:,:,0]
            if np.any((values>=-1e-9).all(axis=0)):
                continue
            triangles.append((a,b,c))
            keep.pop(i)
            break
        else:
            return None
    if cross2(uv[keep[1]]-uv[keep[0]],uv[keep[2]]-uv[keep[0]])<=1e-8:
        return None
    triangles.append(tuple(keep))
    return np.asarray(triangles,dtype=np.int32)


def close_small_rims(xyz, faces, welded, normals, names, owner, accessor_uv, output_origins, args):
    # Use welded edges only for topology; each new triangle uses the original
    # local indices of its own primitive, so it inherits the original UV atlas.
    edges,order,first,lengths=edge_groups(welded)
    patches=defaultdict(list)
    repaired_area=0.
    tried=0
    scene=ray_scene(xyz,faces)
    for loop in trace_rims(edges,order,first,lengths):
        incident=loop//3
        primitive=owner[incident[0]]
        if not np.all(owner[incident]==primitive) or names[incident[0]] not in CLOSABLE:
            continue
        actual=faces[incident,loop%3]
        closing=faces[incident,(loop%3+1)%3]
        if not np.array_equal(np.roll(actual,-1),closing):
            continue
        p=xyz[actual]
        if np.linalg.norm(np.ptp(p,axis=0))>args.max_hole_span_m:
            continue
        mean=p.mean(axis=0)
        average=normals[incident].mean(axis=0)
        if np.linalg.norm(average)<.94:
            continue
        average/=np.linalg.norm(average)
        if np.max(np.abs((p-mean)@average))>.045:
            continue
        chart=(p-mean)@tangent_frame(average)
        twice=(chart[:,0]*np.roll(chart[:,1],-1)-chart[:,1]*np.roll(chart[:,0],-1)).sum()
        surf=-.5*twice
        # An internal hole winds inwards relative to the surrounding faces.
        if not .002<=surf<=args.max_hole_area_m2:
            continue
        local=actual-output_origins[primitive]
        uv=accessor_uv[primitive][local]
        system=np.column_stack((chart,np.ones(len(chart))))
        fit,*_=np.linalg.lstsq(system,uv,rcond=None)
        if np.max(np.linalg.norm(system@fit-uv,axis=1))>.003:
            continue
        rev=chart[::-1]
        tri=triangulate_rim(rev)
        if tri is None:
            continue
        points=p[::-1][tri].mean(axis=1)
        rays=cast(scene,points+.38*average,np.broadcast_to(-average,points.shape))["t_hit"].numpy()
        if np.any(rays<.45):
            continue
        patches[int(primitive)].append(local[::-1][tri])
        repaired_area+=float(surf)
        tried+=1
    return patches,repaired_area,tried


def pack_model(doc, original, primitives, records, xyz, new_xyz, normal_values,
               movement, retained, owners, faces, patches, target):
    images=doc.get("images",[])
    payload=[bytes(memoryview(original)[
        doc["bufferViews"][img["bufferView"]].get("byteOffset",0):
        doc["bufferViews"][img["bufferView"]].get("byteOffset",0)+doc["bufferViews"][img["bufferView"]]["byteLength"]
    ]) for img in images]
    uv_values=[attribute(doc,original,p["attributes"]["TEXCOORD_0"]) for p in primitives]
    dst=deepcopy(doc)
    dst["accessors"]=[]
    dst["bufferViews"]=[]
    dst["buffers"]=[dict(byteLength=0)]
    body=bytearray()
    for img,data in zip(dst.get("images",[]),payload):
        img["bufferView"]=make_buffer_view(dst,body,data)

    def add(arr,kind,typ,target_code,bounds=False):
        arr=np.ascontiguousarray(arr,dtype=typ)
        ctype=5126 if typ=="<f4" else 5125
        view=make_buffer_view(dst,body,memoryview(arr).cast("B"),target_code)
        acc=dict(bufferView=view,componentType=ctype,count=len(arr),type=kind)
        if bounds:
            acc.update(min=arr.min(axis=0).tolist(),max=arr.max(axis=0).tolist())
        dst["accessors"].append(acc)
        return len(dst["accessors"])-1

    result=[]
    count=0
    for i,(p,(_,_,span),old_normal,uv) in enumerate(zip(primitives,records,normal_values,uv_values)):
        tri=faces[retained & (owners==i)]-span.start
        if i in patches:
            tri=np.concatenate((tri,*patches[i]),axis=0)
        if not len(tri):
            continue
        used,indices=np.unique(tri,return_inverse=True)
        pos=new_xyz[span][used]
        nv=old_normal[used].copy()
        chosen=movement[span][used]
        affected=np.linalg.norm(pos-xyz[span][used],axis=1)>1e-6
        align=np.sign(np.einsum("ij,ij->i",nv,chosen)+1e-12)[:,None]
        smooth=nv[affected]*.62+chosen[affected]*align[affected]*.38
        nv[affected]=smooth/np.maximum(np.linalg.norm(smooth,axis=1,keepdims=True),1e-12)
        result.append(dict(mode=4, material=p["material"],attributes=dict(
            POSITION=add(pos,"VEC3","<f4",34962,True),NORMAL=add(nv,"VEC3","<f4",34962),
            TEXCOORD_0=add(uv[used],"VEC2","<f4",34962)),indices=add(indices.ravel(),"SCALAR","<u4",34963)))
        count+=len(tri)
    dst["meshes"]=[dict(name="Optimized_Campus",primitives=result)]
    dst["nodes"]=[dict(name="Optimized_Campus",mesh=0)]
    dst["scenes"][0]["nodes"]=[0]
    target.parent.mkdir(parents=True,exist_ok=True)
    export(dst,body,target)
    # Check the written texture bytes and geographic metadata.
    loaded,stored=read_glb(target)
    assert loaded["asset"]==doc["asset"] and loaded["materials"]==doc["materials"]
    assert all(memoryview(stored)[loaded["bufferViews"][i["bufferView"]]["byteOffset"]:
                                  loaded["bufferViews"][i["bufferView"]]["byteOffset"]+len(p)]==memoryview(p)
               for i,p in zip(loaded.get("images",[]),payload))
    assert sum(loaded["accessors"][p["indices"]]["count"]//3 for p in loaded["meshes"][0]["primitives"])==count
    return count


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--report",type=Path,required=True)
    parser.add_argument("--max-shift-m",type=float,default=.12)
    parser.add_argument("--min-plane-area-m2",type=float,default=4.)
    parser.add_argument("--max-hole-area-m2",type=float,default=.15)
    parser.add_argument("--max-hole-span-m",type=float,default=.66)
    args=parser.parse_args()
    if args.mesh.resolve()==args.out.resolve() or args.out.suffix.lower()!=".glb":
        parser.error("use a separate .glb output path")
    if not (0<args.max_shift_m<=.25 and args.min_plane_area_m2>0 and
            0<=args.max_hole_area_m2<=.5 and 0<args.max_hole_span_m<=1):
        parser.error("use positive metric constraints within the local repair limits")
    doc,body=read_glb(args.mesh)
    if doc.get("extensionsUsed") or any(set(p["attributes"])!={"POSITION","NORMAL","TEXCOORD_0"} for p in leaf_primitives(doc)):
        raise ValueError("Expected a plain textured GLB without extra vertex streams")
    if any("bufferView" not in image or "uri" in image for image in doc.get("images", [])):
        raise ValueError("Expected embedded images")
    primitives=leaf_primitives(doc)
    xyz,faces,records=mesh_arrays(doc,body,primitives)
    owners=np.concatenate([np.full(doc["accessors"][p["indices"]]["count"]//3,i,dtype=np.int32)
                           for i,p in enumerate(primitives)])
    categories=[]
    for p in primitives:
        m=doc["materials"][p["material"]]
        categories.append("repair" if m["name"].startswith("Repair_") else m.get("extras",{}).get("dms",{}).get("category","none"))
    names=np.asarray(categories)[owners]
    raw,weld=np.unique(np.rint(xyz*1000).astype(np.int32),axis=0,return_inverse=True)
    weld=weld.ravel()
    points=raw.astype(np.float64)/1000.
    welded=weld[faces]
    normals,areas=triangle_normals(xyz,faces)
    nearly_zero=areas<1e-10
    floaters=detached_faces(points,welded,areas,np.isin(names,["foliage","treewood","repair"]))
    retain=~(nearly_zero|floaters)
    edges,order,starts,lengths=edge_groups(welded[retain])
    protected=np.zeros(len(points),bool)
    protected[edges[order[starts[lengths!=2]]].ravel()]=True
    move,shade,active,relative,planes=proposal_for_planes(
        points,welded[retain],normals[retain],areas[retain],names[retain],
        np.isin(names[retain],list(STRUCTURE)),protected,args,
    )
    reverted=protect_triangles(xyz,faces[retain],weld,normals[retain],areas[retain],move,active)
    shade[~active]=0
    new=(xyz+move[weld]).astype("f4")
    final_normals,_=triangle_normals(new,faces[retain])
    uv=[attribute(doc,body,p["attributes"]["TEXCOORD_0"]) for p in primitives]
    starts=[r[2].start for r in records]
    if args.max_hole_area_m2:
        patches,hole_area,rims=close_small_rims(new,faces[retain],welded[retain],
            final_normals,names[retain],owners[retain],uv,starts,args)
    else:
        patches,hole_area,rims={},0.,0
    added=sum(len(p) for rings in patches.values() for p in rings)
    print(f"Local planes {planes}; adjusted vertices {active.sum()}; filled rims {rims}; removed faces {(~retain).sum()}",flush=True)
    authored_normals=[attribute(doc,body,i) for _,i,_ in records]
    faces_out=pack_model(doc,body,primitives,records,xyz,new,authored_normals,shade[weld],retain,owners,faces,patches,args.out)
    assert faces_out==retain.sum()+added
    measured=np.linalg.norm(move[active],axis=1)
    correction=np.einsum("ij,ij->i",move[active],shade[active])
    before=np.abs(relative[active])
    after=np.abs(relative[active]+correction)
    quantiles=lambda x:np.quantile(x,[.5,.9,.95]).tolist() if len(x) else []
    stats={"input":str(args.mesh.resolve()),"model":str(args.out.resolve()),
        "faces_before":len(faces),"faces_after":int(faces_out),"tiny_detached_faces_removed":int(floaters.sum()),
        "degenerate_input_faces":int(nearly_zero.sum()),"small_internal_rims_filled":rims,"new_triangles":added,
        "small_gap_area_m2":hole_area,"local_plane_fits":planes,"adjusted_welded_vertices":int(active.sum()),
        "unsafe_vertex_moves_reverted":reverted,"max_vertex_shift_m":float(measured.max()) if len(measured) else 0.,
        "plane_deviation_m_before_median_p90_p95":quantiles(before),
        "plane_deviation_m_after_median_p90_p95":quantiles(after),
        "geographic_metadata_and_texture_bytes_preserved":True}
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(stats,indent=2),encoding="utf8")
    print(json.dumps(stats,indent=2),flush=True)


if __name__=="__main__":
    main()

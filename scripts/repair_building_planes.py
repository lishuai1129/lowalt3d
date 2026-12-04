"""Repair manually delimited solid surfaces in a registered textured GLB.

The config references world-space pinhole cameras and polygons in their photos.
Preview classifies gaps and writes overlays. Apply moves supported near-plane
vertices and adds textured cells where a gap passes the visibility checks.
Coordinates are metres in the GLB frame, with Y pointing up.

Config fields:
  camera_table: path to a JSON list of cameras. Each camera has name, image,
      width, height, fx, fy, cx, cy, position, and a camera-to-world rotation.
      Images are undistorted, in the size used by the camera intrinsics.
  regions: name, view, frame_size, polygon_px, and kind ("wall" or "roof").
      Set fill and support_views for verified solid surfaces. Optional
      protect_px is a list of polygons reserved for openings or features.
      fill_polygon_px can limit additions to a smaller part of the fit region.
      grid_m, existing_tolerance_m, max_area_m2, and max_shift_m are metric.
Evidence overlays mark detected gaps in coral and photo-supported cells in green.
  Added geometry estimates a surface from local mesh support and photo colour.
"""

import argparse
from itertools import combinations
import json
from pathlib import Path
import re
import struct

import cv2
import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw
from scipy import ndimage


DTYPES = {5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def read_glb(path):
    with path.open("rb") as f:
        if struct.unpack("<4sII", f.read(12)) != (b"glTF", 2, path.stat().st_size):
            raise ValueError(f"Invalid GLB header: {path}")
        n, tag = struct.unpack("<I4s", f.read(8))
        if tag != b"JSON":
            raise ValueError("Missing GLB JSON chunk")
        doc = json.loads(f.read(n))
        n, tag = struct.unpack("<I4s", f.read(8))
        if tag != b"BIN\x00":
            raise ValueError("Missing GLB binary chunk")
        body = f.read(n)
        if len(body) != n or f.read(1):
            raise ValueError("Invalid GLB binary chunk size")
        return doc, body


def attribute(doc, body, index):
    acc = doc["accessors"][index]
    view = doc["bufferViews"][acc["bufferView"]]
    if view["buffer"] != 0 or "sparse" in acc:
        raise ValueError("Only embedded, non-sparse accessors are supported")
    typ = np.dtype(DTYPES[acc["componentType"]])
    width = WIDTH[acc["type"]]
    return np.ndarray(
        (acc["count"], width), dtype=typ, buffer=body,
        offset=view.get("byteOffset", 0) + acc.get("byteOffset", 0),
        strides=(view.get("byteStride", typ.itemsize * width), typ.itemsize),
    )


def leaf_primitives(doc):
    if len(doc["scenes"]) != 1 or "animations" in doc or "skins" in doc:
        raise ValueError("Expected one static scene")
    nodes = doc["nodes"]
    roots = doc["scenes"][0]["nodes"]
    if sorted(roots) != list(range(len(nodes))) or any(set(n) - {"name", "mesh", "extras"} for n in nodes):
        raise ValueError("Expected untransformed leaf mesh nodes")
    if sorted(n["mesh"] for n in nodes) != list(range(len(doc["meshes"]))):
        raise ValueError("Expected one instance of each mesh")
    primitives = [p for i in roots for p in doc["meshes"][nodes[i]["mesh"]]["primitives"]]
    for p in primitives:
        if p.get("mode", 4) != 4 or p.get("targets") or p.get("extensions"):
            raise ValueError("Expected ordinary indexed triangles")
        if not {"POSITION", "NORMAL", "TEXCOORD_0"} <= set(p["attributes"]):
            raise ValueError("A position, normal or UV attribute is missing")
    return primitives


def mesh_arrays(doc, body, primitives):
    vertices, faces, records = [], [], []
    offsets = {}
    n = 0
    for p in primitives:
        pid = p["attributes"]["POSITION"]
        nid = p["attributes"]["NORMAL"]
        position = attribute(doc, body, pid)
        normal = attribute(doc, body, nid)
        if position.dtype != np.float32 or normal.dtype != np.float32 or len(position) != len(normal):
            raise ValueError("Expected matching float32 positions and normals")
        tri = attribute(doc, body, p["indices"]).reshape(-1, 3)
        if len(tri) and tri.max() >= len(position):
            raise ValueError("Triangle index out of bounds")
        if pid not in offsets:
            offsets[pid] = n
            vertices.append(position)
            n += len(position)
        start = offsets[pid]
        records.append((pid, nid, slice(start, start + len(position))))
        faces.append(tri.astype(np.uint32) + start)
    return np.concatenate(vertices), np.concatenate(faces), records


def ray_scene(xyz, faces):
    scene = o3d.t.geometry.RaycastingScene(nthreads=6)
    scene.add_triangles(o3d.core.Tensor(xyz.astype("f4")), o3d.core.Tensor(faces.astype("u4")))
    return scene


def cast(scene, origin, direction):
    data = np.column_stack((np.broadcast_to(origin, direction.shape), direction))
    return scene.cast_rays(o3d.core.Tensor(data.astype("f4")), nthreads=6)


def ray_dirs(camera, pixels):
    dirs = np.column_stack(((pixels[:, 0] - camera["cx"]) / camera["fx"],
                            (pixels[:, 1] - camera["cy"]) / camera["fy"], np.ones(len(pixels))))
    return dirs @ np.asarray(camera["rotation"]).T


def project(camera, xyz):
    p = (xyz - camera["position"]) @ np.asarray(camera["rotation"])
    with np.errstate(divide="ignore", invalid="ignore"):
        u = p[:, 0] / p[:, 2] * camera["fx"] + camera["cx"]
        v = p[:, 1] / p[:, 2] * camera["fy"] + camera["cy"]
    return np.column_stack((u, v)), p[:, 2]


def polygons_mask(size, contours, exclusions=()):
    w, h = size
    mask = np.zeros((h, w), np.uint8)
    for polygon in contours:
        cv2.fillPoly(mask, [np.rint(polygon).astype(np.int32)], 1)
    for polygon in exclusions:
        cv2.fillPoly(mask, [np.rint(polygon).astype(np.int32)], 0)
    return mask.astype(bool)


def photo_polygons(spec, field):
    return [np.asarray(poly, dtype=float) for poly in spec.get(field, [])]


def orientation_ok(normals, kind):
    y = np.abs(normals[..., 1])
    return y > .86 if kind == "roof" else y < .40


def fit_plane(points, kind, tolerance):
    if len(points) < 80:
        raise ValueError("Too few mesh hits to fit a plane")
    rng = np.random.default_rng(81173)
    trial = points if len(points) <= 5000 else points[rng.choice(len(points), 5000, replace=False)]
    best = None
    support = 0
    for _ in range(250):
        a, b, c = trial[rng.choice(len(trial), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length < 1e-8:
            continue
        normal /= length
        if not orientation_ok(normal, kind):
            continue
        offset = a @ normal
        count = int((np.abs(np.einsum("ij,j->i", trial, normal) - offset) <= tolerance).sum())
        if count > support:
            best = normal, offset
            support = count
    if best is None or support < max(60, .38 * len(trial)):
        raise ValueError("Insufficient evidence for a dominant plane")
    normal, offset = best
    for _ in range(3):
        which = np.abs(points @ normal - offset) <= tolerance
        center = points[which].mean(axis=0)
        _, _, vectors = np.linalg.svd(points[which] - center, full_matrices=False)
        normal = vectors[-1]
        offset = center @ normal
    if not orientation_ok(normal, kind):
        raise ValueError("Plane orientation changed during fit")
    return center, normal, int(which.sum())


def image_data(cam):
    with Image.open(cam["image"]) as img:
        if img.size != (cam["width"], cam["height"]):
            raise ValueError(f"Image size disagrees with camera {cam['name']}")
        return np.asarray(img.convert("RGB"))


def bilinear(rgb, uv):
    x, y = uv.T
    ix, iy = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32)
    ax, ay = (x - ix)[:, None], (y - iy)[:, None]
    return ((1-ax)*(1-ay)*rgb[iy, ix] + ax*(1-ay)*rgb[iy, ix+1] +
            (1-ax)*ay*rgb[iy+1, ix] + ax*ay*rgb[iy+1, ix+1])


def observations(scene, xyz, normal, cams, photos):
    colors = np.zeros((len(cams), len(xyz), 3), np.float32)
    weights = np.zeros((len(cams), len(xyz)), np.float32)
    for i, c in enumerate(cams):
        uv, depth = project(c, xyz)
        w, h = c["width"], c["height"]
        q = np.flatnonzero((depth > .2) & (uv[:, 0] > 1) & (uv[:, 0] < w-2) &
                           (uv[:, 1] > 1) & (uv[:, 1] < h-2))
        if not len(q):
            continue
        d = xyz[q] - np.asarray(c["position"])
        length = np.linalg.norm(d, axis=1)
        direction = d / length[:, None]
        angle = -direction @ normal
        hit = cast(scene, c["position"], direction)["t_hit"].numpy()
        visible = (hit >= length - .28) & (angle >= .16)
        v = q[visible]
        if not len(v):
            continue
        if c["name"] not in photos:
            photos[c["name"]] = image_data(c)
        colors[i, v] = bilinear(photos[c["name"]], uv[v])
        edge = np.minimum.reduce([uv[v, 0], w-uv[v, 0], uv[v, 1], h-uv[v, 1]])
        weights[i, v] = angle[visible] * np.clip(edge / (.12 * min(w,h)), .08, 1) * c["fx"] / depth[v]
    return colors, weights


def agreeing_colors(scene, xyz, normal, cams, photos, max_delta, min_baseline):
    colors, vote = observations(scene, xyz, normal, cams, photos)
    accepted = np.zeros_like(vote, dtype=bool)
    for i, j in combinations(range(len(cams)), 2):
        if np.linalg.norm(np.asarray(cams[i]["position"]) - cams[j]["position"]) < min_baseline:
            continue
        match = (vote[i] > 0) & (vote[j] > 0)
        match &= np.abs(colors[i] - colors[j]).mean(axis=1) <= max_delta
        accepted[i] |= match
        accepted[j] |= match
    effective = vote * accepted
    good = effective.sum(axis=0)>0
    rgb = (colors*effective[...,None]).sum(axis=0)/np.maximum(effective.sum(axis=0)[...,None],1e-12)
    return np.clip(rgb,0,255).astype("u1"), good, [c["name"] for c,a in zip(cams,accepted) if a.any()]


def plane_frame(center, normal, camera):
    right = np.asarray(camera["rotation"])[:,0]
    e = right - (right @ normal)*normal
    e /= np.linalg.norm(e)
    f = np.cross(normal,e)
    if f @ np.asarray(camera["rotation"])[:,1] < 0:
        f *= -1
    return np.vstack((e,f))


def pixel_to_plane(polygons, camera, size, center, normal, axes):
    image_scale=[camera["width"]/size[0],camera["height"]/size[1]]
    output=[]
    for polygon in polygons:
        d=ray_dirs(camera,polygon*image_scale)
        falls=d@normal
        if np.any(np.abs(falls)<1e-5):
            raise ValueError("A polygon vertex ray is parallel to the plane")
        z=((center-np.asarray(camera["position"]))@normal)/falls
        if (z<=0).any():
            raise ValueError("A polygon crosses behind the reference camera")
        p=np.asarray(camera["position"])+z[:,None]*d
        output.append((p-center)@axes.T)
    return output


def plane_cells(scene, center, normal, axes, coords, excluded, pitches):
    lo=coords.min(axis=0)-3*pitches
    hi=coords.max(axis=0)+3*pitches
    w,h=np.ceil((hi-lo)/pitches).astype(int)
    if w*h>325_000:
        raise ValueError("Area is too large for the requested local grid pitch")
    x,y=np.meshgrid(np.arange(w),np.arange(h))
    local=lo+(np.stack((x+.5,y+.5),axis=-1)*pitches)
    xyz=center+local.reshape(-1,2)@axes
    div=lambda p:(p-lo)/pitches-.5
    mask=polygons_mask((w,h),[div(coords)],[div(p) for p in excluded])
    return lo,mask,xyz


def near_surface(scene, xyz, normal, tolerance):
    distance=1.0
    hits=cast(scene,xyz+distance*normal,np.broadcast_to(-normal,xyz.shape))
    depth=hits["t_hit"].numpy()
    return np.abs(depth-distance) <= tolerance


def candidate_components(mask, existing, spec, pitch):
    holes=mask & ~existing
    labs,n=ndimage.label(holes)
    accept=np.zeros_like(mask)
    for k in range(1,n+1):
        blob=labs==k
        area=blob.sum()*pitch*pitch
        if not spec.get("min_area_m2",.025)<=area<=spec.get("max_area_m2",5.0):
            continue
        ring=ndimage.binary_dilation(blob,iterations=2)&~blob
        if not spec.get("allow_outline_contact",False) and np.any(ring&~mask):
            continue
        if int((ring&existing).sum()) < spec.get("min_supported_rim",.32)*ring.sum():
            continue
        accept|=blob
    return holes,accept


def make_patch(scene, center, normal, axes, lo, filled, cams, photos, pitch, spec):
    y,x=np.where(filled)
    x0,y0,x1,y1=int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)
    cropped=filled[y0:y1,x0:x1]
    grid_lo=lo+np.array([x0,y0])*pitch
    h,w=cropped.shape
    qx,qy=np.meshgrid(np.arange(w+1),np.arange(h+1))
    grid=np.stack((qx,qy),axis=-1).reshape(-1,2)
    vertices=center+(grid_lo+grid*pitch)@axes
    start=(y-y0)*(w+1)+(x-x0)
    faces=np.vstack([np.column_stack((start,start+1,start+w+2)),
                     np.column_stack((start,start+w+2,start+w+1))])
    if np.dot(np.cross(axes[0],axes[1]),normal)<0:
        faces=faces[:,[0,2,1]]
    used,ids=np.unique(faces,return_inverse=True)
    uv=grid[used]/np.array([w,h])
    nx=min(2048,max(16,w*spec.get("pixels_per_cell",10)))
    ny=min(2048,max(16,h*spec.get("pixels_per_cell",10)))
    ix,iy=np.meshgrid(np.arange(nx),np.arange(ny))
    loc=np.stack(((ix+.5)/nx*w,(iy+.5)/ny*h),axis=-1)
    valid=cropped[np.clip(loc[:,:,1].astype(int),0,h-1),np.clip(loc[:,:,0].astype(int),0,w-1)]
    world=center+(grid_lo+loc[valid]*pitch)@axes
    colors,ok,_=agreeing_colors(scene,world,normal,cams,photos,spec.get("max_rgb_delta",30),spec.get("min_baseline_m",1.0))
    if ok.sum()<.65*len(ok):
        raise ValueError("Insufficient dense photo support for the patch texture")
    atlas=np.zeros((ny,nx,3),np.uint8)
    good=np.zeros((ny,nx),bool)
    atlas[valid]=colors
    good[valid]=ok
    nearest=ndimage.distance_transform_edt(~good,return_distances=False,return_indices=True)
    atlas[~good]=atlas[tuple(nearest[:,~good])]
    ok,png=cv2.imencode(".png",atlas[:,:,::-1])
    if not ok:
        raise ValueError("Cannot encode patch texture")
    return (vertices[used],np.tile(normal,(len(used),1)),uv,ids.reshape(-1,3),png.tobytes())


def regularize(xyz,weld,faces,face_normals,cam,mask,size,center,normal,spec,deltas,shade,amount):
    uv,z=project(cam,xyz)
    uv*=np.array(size)/[cam["width"],cam["height"]]
    okay=np.isfinite(uv).all(axis=1)
    ix=np.clip(np.where(okay,uv[:,0],0).astype(int),0,size[0]-1)
    iy=np.clip(np.where(okay,uv[:,1],0).astype(int),0,size[1]-1)
    inside=okay & (z>0) & (uv>=0).all(axis=1) & (uv<np.asarray(size)).all(axis=1) & mask[iy,ix]
    delta=(xyz-center)@normal
    max_shift=spec.get("max_shift_m",.15)
    band=spec.get("flatten_band_m",.22)
    angle=np.abs(face_normals@normal)
    # Any coincident vertex incident to a sharp edge is protected across UV seams.
    has_feature=np.zeros(len(deltas),bool)
    has_feature[weld[faces[angle<np.cos(np.deg2rad(40))]].ravel()]=True
    chosen=inside & (np.abs(delta)<band) & (np.abs(delta)>.004) & ~has_feature[weld] & (amount[weld]==0)
    if not chosen.any():
        return {"moved_vertices":0}
    rim=ndimage.distance_transform_edt(mask)[iy[chosen],ix[chosen]]
    weight=np.clip(rim/5.,0,1)*spec.get("flatten_strength",.76)
    ids,start=np.unique(weld[chosen],return_index=True)
    old=delta[chosen][start]
    step=np.clip(old*weight[start],-max_shift,max_shift)
    deltas[ids]=-step[:,None]*normal
    shade[ids]=normal
    amount[ids]=weight[start]
    return {"moved_vertices":len(ids),"max_shift_m":float(np.max(np.abs(step))),
            "p90_plane_deviation_before_m":float(np.quantile(np.abs(old),.9)),
            "p90_plane_deviation_after_m":float(np.quantile(np.abs(old-step),.9))}


def analyze(scene, geometry, cam, camera_table, spec, edit, photos):
    size=tuple(spec["frame_size"])
    outline=np.asarray(spec["polygon_px"],float)
    excluded=photo_polygons(spec,"protect_px")
    area=polygons_mask(size,[outline],excluded)
    row,col=np.where(area)
    grid=(col%2==0)&(row%2==0)
    p=np.column_stack((col[grid]+.5,row[grid]+.5))*np.array([cam["width"],cam["height"]])/size
    directions=ray_dirs(cam,p)
    hit=cast(scene,cam["position"],directions)
    depth=hit["t_hit"].numpy()
    normal_y=np.abs(hit["primitive_normals"].numpy()[:,1])
    valid=np.isfinite(depth)&((normal_y>.77) if spec["kind"]=="roof" else (normal_y<.55))
    points=np.asarray(cam["position"])+directions[valid]*depth[valid,None]
    center,normal,support=fit_plane(points,spec["kind"],spec.get("plane_tolerance_m",.15))
    if (np.asarray(cam["position"])-center)@normal<0:
        normal=-normal
    stats=dict(name=spec["name"],reference=cam["name"],fit_hits=len(points),plane_inliers=support,
               plane_normal=normal.tolist(),plane_point_m=center.tolist())
    report_image=Image.fromarray(image_data(cam)).resize(size)
    overlay=np.asarray(report_image).copy()
    selected=spec.get("fill",False)
    plan=None
    if selected:
        axes=plane_frame(center,normal,cam)
        approved=np.asarray(spec.get("fill_polygon_px",spec["polygon_px"]),float)
        poly,*skip=pixel_to_plane([approved,*excluded],cam,size,center,normal,axes)
        pitch=spec.get("grid_m",.12)
        lo,mask,xyz=plane_cells(scene,center,normal,axes,poly,skip,pitch)
        existing=near_surface(scene,xyz,normal,spec.get("existing_tolerance_m",.22)).reshape(mask.shape)
        holes,accepted=candidate_components(mask,existing,spec,pitch)
        cams=[cam]+[camera_table[k] for k in spec["support_views"] if k!=cam["name"]]
        _,ok,sources=agreeing_colors(scene,xyz[accepted.ravel()],normal,cams,photos,spec.get("max_rgb_delta",30),spec.get("min_baseline_m",1.0))
        repaired=np.zeros_like(mask)
        repaired[accepted]=ok
        if repaired.any():
            try:
                plan=make_patch(scene,center,normal,axes,lo,repaired,cams,photos,pitch,spec)
            except ValueError as error:
                repaired[:]=False
                stats["patch_skipped"]=str(error)
        stats.update(candidate_cells=int(holes.sum()),supported_candidate_cells=int(accepted.sum()),
                     repair_cells=int(repaired.sum()),repair_area_m2=float(repaired.sum()*pitch*pitch),
                     photo_support=sources)
        for cells,rgb in ((holes,(253,110,90)),(repaired,(76,233,146))):
            pixels,_=project(cam,xyz[cells.ravel()])
            pixels=pixels*np.array(size)/[cam["width"],cam["height"]]
            for px,py in pixels:
                if np.isfinite(px+py) and 0<=px<size[0] and 0<=py<size[1]:
                    cv2.circle(overlay,(int(px),int(py)),2,rgb,-1)
    if spec.get("flatten",True):
        stats["flatten"]=regularize(*geometry,cam,area,size,center,normal,spec,*edit)
    report_image=Image.fromarray(overlay)
    pen=ImageDraw.Draw(report_image)
    pen.line([tuple(p) for p in np.vstack((outline,outline[0]))],fill=(245,220,105),width=2)
    return stats,plan,report_image


def make_buffer_view(doc,body,data,target=None):
    padding=(-len(body))%4
    body.extend(b"\0"*padding)
    row={"buffer":0,"byteOffset":len(body),"byteLength":len(data)}
    if target is not None:
        row["target"]=target
    body.extend(data)
    doc["bufferViews"].append(row)
    return len(doc["bufferViews"])-1


def exposed_patch(patch, scene):
    xyz, normals, uv, faces, png = patch
    points = xyz[faces]
    # Test the centroid and three interior samples to avoid laying a second
    # sheet over a facade feature or behind the surviving edge of a beam.
    barycentric = np.array([[1 / 3, 1 / 3, 1 / 3],
                            [.6, .2, .2], [.2, .6, .2], [.2, .2, .6]])
    sample = np.einsum("ij,fjk->fik", barycentric, points).reshape(-1, 3)
    outward = np.repeat(normals[faces[:, 0]], len(barycentric), axis=0)
    reach = .75
    depth = cast(scene, sample + reach * outward, -outward)["t_hit"].numpy()
    keep = (depth.reshape(-1, len(barycentric)) > reach + .05).all(axis=1)
    return xyz, normals, uv, faces[keep], png


def insert_patch(doc,body,patch,name):
    xyz,normals,uv,tri,png=patch
    def add(arr,kind,ctype,target,bounds=False):
        arr=np.ascontiguousarray(arr,dtype=DTYPES[ctype])
        view=make_buffer_view(doc,body,memoryview(arr).cast("B"),target)
        row=dict(bufferView=view,type=kind,componentType=ctype,count=len(arr))
        if bounds:
            row.update(min=arr.min(axis=0).tolist(),max=arr.max(axis=0).tolist())
        doc["accessors"].append(row)
        return len(doc["accessors"])-1
    pixels=make_buffer_view(doc,body,png)
    doc.setdefault("images",[]).append(dict(bufferView=pixels,mimeType="image/png",name=f"{name}_photo"))
    doc.setdefault("textures",[]).append(dict(source=len(doc["images"])-1))
    doc.setdefault("materials",[]).append(dict(name=f"Repair_{name}",doubleSided=True,
        pbrMetallicRoughness=dict(baseColorTexture=dict(index=len(doc["textures"])-1),metallicFactor=0.,roughnessFactor=.9),
        extras=dict(geometry_repair="photo-supported planar patch")))
    return dict(attributes=dict(POSITION=add(xyz,"VEC3",5126,34962,True),NORMAL=add(normals,"VEC3",5126,34962),
                    TEXCOORD_0=add(uv,"VEC2",5126,34962)),indices=add(tri.ravel(),"SCALAR",5125,34963),
                material=len(doc["materials"])-1,mode=4)


def export(doc,body,path):
    body.extend(b"\0"*((-len(body))%4))
    doc["buffers"][0]["byteLength"]=len(body)
    text=json.dumps(doc,separators=(",",":"),allow_nan=False).encode("utf8")
    text+=b" "*((-len(text))%4)
    stage=path.with_suffix(".tmp")
    with stage.open("wb") as f:
        f.write(struct.pack("<4sIII4s",b"glTF",2,28+len(text)+len(body),len(text),b"JSON"))
        f.write(text)
        f.write(struct.pack("<I4s",len(body),b"BIN\x00"))
        f.write(body)
    check,dat=read_glb(stage)
    if check!=doc or dat!=body:
        raise RuntimeError("GLB round-trip check failed")
    stage.replace(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh",type=Path,required=True)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--report-dir",type=Path,required=True)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preview",action="store_true")
    mode.add_argument("--apply",action="store_true")
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    if args.apply and (not args.out or args.out.resolve()==args.mesh.resolve() or args.out.suffix.lower()!=".glb"):
        parser.error("--apply needs a separate --out file with the .glb extension")
    config=read_json(args.config)
    labels=[spec["name"] for spec in config["regions"]]
    if len(set(labels))!=len(labels) or any(not re.fullmatch("[a-zA-Z0-9_]+", name) for name in labels):
        parser.error("region names must be unique and contain only letters, numbers and underscores")
    camera_table={c["name"]:c for c in read_json(Path(config["camera_table"]))}
    doc,original=read_glb(args.mesh)
    primitives=leaf_primitives(doc)
    positions,faces,records=mesh_arrays(doc,original,primitives)
    scene=ray_scene(positions,faces)
    _,weld=np.unique(np.rint(positions*1000).astype(np.int64),axis=0,return_inverse=True)
    weld=weld.ravel()
    count=int(weld.max())+1
    deltas=np.zeros((count,3),np.float64)
    shade=np.zeros_like(deltas)
    amount=np.zeros(count)
    a,b,c=positions[faces].transpose((1,0,2))
    normal=np.cross(b-a,c-a)
    normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-14)
    edits=(deltas,shade,amount)
    report={"input":str(args.mesh.resolve()),"input_faces":len(faces),"coordinate_frame":"input GLB, metres",
            "repairs":[]}
    photos={}
    patches=[]
    args.report_dir.mkdir(parents=True,exist_ok=True)
    for spec in config["regions"]:
        try:
            stats,patch,overlay=analyze(scene,(positions,weld,faces,normal),camera_table[spec["view"]],camera_table,
                                         spec,edits,photos)
            overlay.save(args.report_dir/f'{spec["name"]}_evidence.jpg',quality=92)
            if patch is not None:
                patches.append((patch,spec["name"]))
                stats["new_triangles"]=len(patch[3])
        except ValueError as error:
            stats={"name":spec["name"],"skipped":str(error)}
        report["repairs"].append(stats)
        print(json.dumps(stats,ensure_ascii=True),flush=True)
    report["moved_unique_vertices"]=int((amount>0).sum())
    if patches:
        moved_scene = ray_scene(positions + deltas[weld], faces)
        refined = []
        per_region = {s["name"]: s for s in report["repairs"]}
        for patch, name in patches:
            safe = exposed_patch(patch, moved_scene)
            count = len(safe[3])
            stats = per_region[name]
            stats["covered_triangles_rejected"] = len(patch[3]) - count
            stats["new_triangles"] = count
            xyz = safe[0][safe[3]]
            stats["repair_area_m2"] = float(
                .5 * np.linalg.norm(np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]), axis=1).sum()
            )
            if count:
                refined.append((safe, name))
        patches = refined
    report["new_triangles"]=sum(len(p[0][3]) for p in patches)
    if args.apply:
        body=bytearray(original)
        pos_ids=set()
        normal_writes={}
        for pi,ni,span in records:
            ids=weld[span]
            affected=amount[ids]>0
            if not affected.any():
                continue
            if pi not in pos_ids:
                values=attribute(doc,body,pi)
                values[affected]+=deltas[ids[affected]].astype("f4")
                doc["accessors"][pi]["min"]=values.min(axis=0).tolist()
                doc["accessors"][pi]["max"]=values.max(axis=0).tolist()
                pos_ids.add(pi)
                del values
            saved=attribute(doc,original,ni)
            clone=saved.copy()
            original_normals=saved[affected]
            flat=shade[ids[affected]]
            flat*=np.sign(np.einsum("ij,ij->i",original_normals,flat)+1e-15)[:,None]
            mix=amount[ids[affected],None]
            result=original_normals*(1-mix)+flat*mix
            clone[affected]=result/np.maximum(np.linalg.norm(result,axis=1,keepdims=True),1e-12)
            if ni in normal_writes and not np.array_equal(normal_writes[ni],clone):
                raise ValueError("Shared normal accessor needs inconsistent edits")
            normal_writes[ni]=clone
        for idx,values in normal_writes.items():
            attribute(doc,body,idx)[:]=values
            for name,reduction in (("min",np.min),("max",np.max)):
                if name in doc["accessors"][idx]:
                    doc["accessors"][idx][name]=reduction(values,axis=0).tolist()
        # UV/index accessors and original image payloads must survive exactly.
        protected={p["indices"] for p in primitives}
        protected.update(i for p in primitives for a,i in p["attributes"].items() if a not in {"POSITION","NORMAL"})
        for idx in protected:
            if not np.array_equal(attribute(doc,original,idx),attribute(doc,body,idx)):
                raise RuntimeError("An original index or texture coordinate changed")
        for img in doc.get("images",[]):
            if "bufferView" in img:
                view=doc["bufferViews"][img["bufferView"]]
                begin=view.get("byteOffset",0)
                stop=begin+view["byteLength"]
                if memoryview(body)[begin:stop]!=memoryview(original)[begin:stop]:
                    raise RuntimeError("An original photo texture changed")
        all_parts=primitives+[insert_patch(doc,body,patch,name) for patch,name in patches]
        doc["nodes"]=[dict(name="Repaired_Buildings",mesh=0)]
        doc["scenes"][0]["nodes"]=[0]
        doc["meshes"]=[dict(name="Repaired_Buildings",primitives=all_parts)]
        doc["scene"]=0
        args.out.parent.mkdir(parents=True,exist_ok=True)
        export(doc,body,args.out)
        report["output"]=str(args.out.resolve())
        report["output_faces"]=len(faces)+report["new_triangles"]
        report["preserved_original_uvs_indices_and_textures"]=True
    (args.report_dir/"building_repair_report.json").write_text(json.dumps(report,indent=2),encoding="utf8")


if __name__=="__main__":
    main()

r"""
beautify_building_glb.py · 建筑带材质 GLB 后处理美化：强平面规整 + 折边硬法向 + 破洞/悬空墙根修补 + 同墙 PatchMatch 纹理合成

针对 PGSR + TSDF + 减面导出的米制 Y-up 带材质贴图 GLB（DMS_<类> 或 EM_<类>），在不依赖外部原图、
不破坏原始贴图字节与地理配准元数据的前提下，一次性完成四项几何与视觉精修：
  1. 区域自适应建筑主方向与多层平面提取：分区提取建筑正交主轴（兼容不同朝向楼宇与斜坡屋面），
     忽略墙面细碎麻点折角干扰，将立面、屋面及破洞翘边压平到铅垂/水平基准面；
  2. 建筑折边顶点拆分与硬法向重算：对结构类材质按折角阈值（默认 26°）拆分法向平滑组，
     立面/屋面直接对齐基准平面法向，窗框细部对齐局部正交轴，彻底消除 UE 光照下的波浪阴影与枕状假凹凸；
  3. 空腔物理判别式大破洞修补 + 悬空墙根自动落地（双模修补）：
     - 模式 A（立面/屋面正射栅格）：修补被既有墙体包围的大中型立面/屋面破洞，并将树挡剔除后悬空的墙根
       自动向下延伸至室外地坪（对二层挑檐下内退的一层墙体同步向上延伸封住挑檐仰视缝隙），贪心合并为精简矩形网格；
     - 模式 B（三维闭合裂缝环）：分解捏合顶点后的闭合边界环，修补跨女儿墙/檐口折角的残余撕裂孔洞；
     - 全程通过“内部空腔背面射线 + 室内外地坪连通性 + 门厅尺度保护”三重物理门控，严格保留天井、连廊与真实大门开口；
  4. 同立面正射展开 + 多尺度轴向偏置 PatchMatch 纹理合成：
     直接从输入 GLB 内嵌贴图采样同平面邻近墙体正射纹理，经三层金字塔轴向偏置 PatchMatch 合成缺失区域纹理，
     打包为内嵌修补图集并保留 DMS 语义类别属性。

用法（在仓库根目录下）：
  python scripts\beautify_building_glb.py ^
    --mesh outputs\DJI_01_pgsr_20261201\ue_scene_optimized\DJI_01_UE_Optimized.glb ^
    --out  outputs\DJI_01_pgsr_20261201\ue_scene_beautified\DJI_01_UE_Beautified.glb ^
    --report outputs\DJI_01_pgsr_20261201\ue_scene_beautified\beautify_report.json

自检：
  python scripts\beautify_building_glb.py --selfcheck
"""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

ORGANIC_CATS = {"foliage", "treewood", "soil", "water"}
GROUND_ONLY_CATS = {"asphalt", "sand"}
STRUCTURAL_CATS = {
    "concrete", "paint", "tile", "brick", "stone", "polishedstone",
    "ceramic", "glass", "metal", "wood", "chalkboard", "wallpaper",
    "ceilingtile", "plastic", "clearplastic", "paper", "none", "repair",
}
PATCHABLE_CATS = {
    "concrete", "paint", "tile", "brick", "stone", "polishedstone",
    "ceramic", "glass", "metal", "wood", "chalkboard", "none", "repair",
}

DEFAULT_PBR = {
    "default": (0.85, 0.0),
    "metal": (0.45, 0.25),
    "glass": (0.18, 0.0),
    "mirror": (0.15, 0.25),
    "tile": (0.65, 0.0),
    "polishedstone": (0.35, 0.0),
    "brick": (0.88, 0.0),
    "concrete": (0.88, 0.0),
    "paint": (0.80, 0.0),
}


# =============================================================================
# 基础几何与 GLB 读写辅助
# =============================================================================

def triangle_normals(points, faces, np):
    a = points[faces[:, 0]]
    b = points[faces[:, 1]]
    c = points[faces[:, 2]]
    vec = np.cross(b - a, c - a)
    lengths = np.linalg.norm(vec, axis=1)
    normals = vec / np.maximum(lengths[:, None], 1e-14)
    return normals, lengths * 0.5


def edge_groups(faces, np):
    edges = np.stack((faces, np.roll(faces, -1, axis=1)), axis=-1).reshape(-1, 2)
    ordered = np.sort(edges, axis=1)
    order = np.lexsort((ordered[:, 1], ordered[:, 0]))
    diffs = np.any(np.diff(ordered[order], axis=0), axis=1)
    first = np.r_[0, np.flatnonzero(diffs) + 1]
    lengths = np.diff(np.r_[first, len(order)])
    return edges, order, first, lengths


def tangent_frame(axis, np):
    """为平面法向构造正交切向基 [u, v]，竖直面令 v 严格朝 +Y，水平面令 u 沿 +X 投影。"""
    axis = axis / np.linalg.norm(axis)
    if abs(axis[1]) < 0.85:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        u = np.cross(up, axis)
        u /= np.linalg.norm(u)
        v = np.cross(axis, u)
        if v[1] < 0:
            u = -u
            v = -v
    else:
        u = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        u = u - (u @ axis) * axis
        u /= np.linalg.norm(u)
        v = np.cross(axis, u)
    return np.stack((u, v), axis=1)  # shape (3, 2), col 0 = u, col 1 = v


def material_category(mat_dict):
    name = mat_dict.get("name", "")
    if name.startswith("Repair_"):
        dms = mat_dict.get("extras", {}).get("dms", {})
        return dms.get("category", "repair")
    dms = mat_dict.get("extras", {}).get("dms", {})
    if "category" in dms:
        return dms["category"]
    for cand in ("concrete", "glass", "metal", "vegetation", "asphalt", "background", "paint", "tile", "brick", "foliage"):
        if f"EM_{cand}" in name or f"DMS_{cand}" in name:
            return "foliage" if cand == "vegetation" else cand
    return "none"


def material_taxonomy_info(doc):
    """提取原模型中各类别的 taxonomy_id 映射，便于新增修补材质保持 DMS 元数据一致。"""
    mapping = {}
    for m in doc.get("materials", []):
        dms = m.get("extras", {}).get("dms")
        if isinstance(dms, dict) and "category" in dms and "taxonomy_id" in dms:
            mapping[dms["category"]] = (dms.get("source", "Apple DMS46"), int(dms["taxonomy_id"]))
    return mapping


def detached_faces(verts, wfaces, area, protected_face_mask, np, coo_matrix, connected_components, cKDTree):
    edges = np.stack((wfaces, np.roll(wfaces, -1, axis=1)), axis=-1).reshape(-1, 2)
    graph = coo_matrix(
        (np.ones(len(edges), dtype=bool), (edges[:, 0], edges[:, 1])),
        shape=(len(verts), len(verts)),
    ).tocsr()
    total, labels = connected_components(graph, directed=False)
    owners = labels[wfaces[:, 0]]
    counts = np.bincount(owners, minlength=total)
    areas = np.bincount(owners, weights=area, minlength=total)
    fixed = np.bincount(owners[protected_face_mask], minlength=total) > 0
    tiny = (counts > 0) & (counts <= 32) & (areas <= 1.2) & (~fixed)
    used = np.bincount(wfaces.ravel(), minlength=len(verts)) > 0
    main = used & (counts[labels] >= 120)
    candidates = np.flatnonzero(tiny[labels] & used)
    if not main.any() or not len(candidates):
        return np.zeros(len(wfaces), dtype=bool)
    dist, _ = cKDTree(verts[main]).query(verts[candidates], workers=4)
    minimum = np.full(total, np.inf)
    np.minimum.at(minimum, labels[candidates], dist)
    return tiny[owners] & (minimum[owners] > 1.0)


# =============================================================================
# 阶段 1：区域自适应平面提取与抗麻点平面规整
# =============================================================================

def extract_zone_axes(centers, normals, areas, eligible, np, gaussian_filter1d):
    """在 60m 宏网格内自适应提取水平正交主轴 + 全局屋面/斜坡方向，避免不同朝向楼宇互相抑制。"""
    wall = eligible & (np.abs(normals[:, 1]) < 0.36)
    axes_list = [np.array([0.0, 1.0, 0.0])]
    if wall.any():
        zx = np.floor(centers[wall, 0] / 60.0).astype(int)
        zz = np.floor(centers[wall, 2] / 60.0).astype(int)
        zone_keys = set(zip(zx.tolist(), zz.tolist()))
        raw_thetas = []
        for kx, kz in zone_keys:
            in_z = wall.copy()
            in_z[wall] = (np.abs(centers[wall, 0] - (kx + 0.5) * 60.0) <= 45.0) & (
                np.abs(centers[wall, 2] - (kz + 0.5) * 60.0) <= 45.0
            )
            if areas[in_z].sum() < 25.0:
                continue
            az = np.arctan2(normals[in_z, 2], normals[in_z, 0]) % np.pi
            hist = np.histogram(az, bins=180, range=(0.0, np.pi), weights=np.minimum(areas[in_z], 2.0))[0]
            smooth = gaussian_filter1d(hist, 1.5, mode="wrap")
            peak = smooth.max()
            if peak <= 0:
                continue
            work = smooth.copy()
            for _ in range(4):
                idx = int(work.argmax())
                if work[idx] < 0.16 * peak:
                    break
                # 局部抛物线/质心亚像素精化角度
                win = (idx + np.arange(-3, 4)) % 180
                ang_win = (win + 0.5) * (np.pi / 180.0)
                # 周期展开到 idx 附近
                ang_ref = (idx + 0.5) * (np.pi / 180.0)
                ang_unwrapped = ang_ref + ((ang_win - ang_ref + np.pi / 2) % np.pi - np.pi / 2)
                w_win = np.maximum(hist[win], 1e-8)
                theta = float(np.sum(ang_unwrapped * w_win) / np.sum(w_win)) % np.pi
                raw_thetas.append((float(work[idx]), theta))
                work[(idx + np.arange(-6, 7)) % 180] = 0.0

        # 合并相近角度（< 2.5° 合并，保留 4° 差异如 QR 与 Nine 两栋楼）
        raw_thetas.sort(key=lambda x: -x[0])
        kept_thetas = []
        for score, th in raw_thetas:
            if all(min(abs(th - kt), np.pi - abs(th - kt)) > np.deg2rad(2.5) for kt in kept_thetas):
                kept_thetas.append(th)
                axes_list.append(np.array([np.cos(th), 0.0, np.sin(th)]))

    # 补充大面积斜屋顶法向簇（0.36 <= |ny| <= 0.90）
    pitched = eligible & (np.abs(normals[:, 1]) >= 0.36) & (np.abs(normals[:, 1]) <= 0.90)
    if areas[pitched].sum() >= 30.0:
        n_p = normals[pitched].copy()
        n_p[n_p[:, 1] < 0] *= -1.0
        # 球面粗网格投票
        az = np.arctan2(n_p[:, 2], n_p[:, 0])
        el = np.arcsin(np.clip(n_p[:, 1], 0.0, 1.0))
        H, ae, ee = np.histogram2d(az, el, bins=(36, 12), range=[[-np.pi, np.pi], [0.35, 1.2]], weights=areas[pitched])
        for flat_idx in np.argsort(-H.ravel())[:4]:
            ia, ie = np.unravel_index(flat_idx, H.shape)
            if H[ia, ie] < 20.0:
                break
            a0 = 0.5 * (ae[ia] + ae[ia + 1])
            e0 = 0.5 * (ee[ie] + ee[ie + 1])
            vec = np.array([np.cos(e0) * np.cos(a0), np.sin(e0), np.cos(e0) * np.sin(a0)])
            if all(abs(vec @ ex) < 0.96 for ex in axes_list):
                axes_list.append(vec / np.linalg.norm(vec))

    return np.asarray(axes_list, dtype=np.float64)


def weighted_plane(points, weights, np):
    wsum = weights.sum()
    center = (points * weights[:, None]).sum(axis=0) / wsum
    offsets = points - center
    cov = (offsets * weights[:, None]).T @ offsets / wsum
    sizes, axes = np.linalg.eigh(cov)
    return center, axes[:, 0], sizes


def plane_layers_for_cell(points, face_normals, areas, axis, min_area, np):
    projection = points @ axis
    weights = np.minimum(areas, 1.6)
    possible = np.ones(len(points), dtype=bool)
    step = 0.15
    pmin = projection.min()
    bins = np.floor((projection - pmin) / step).astype(int)
    is_vert_axis = abs(axis[1]) < 0.12
    is_horiz_axis = abs(axis[1]) > 0.98

    for _ in range(7):
        if not possible.any():
            break
        mass = np.bincount(bins[possible], weights=weights[possible], minlength=int(bins.max()) + 1)
        window = np.convolve(mass, np.ones(3), mode="full")
        peak = int(window.argmax()) - 1
        seed = possible & (np.abs(bins - peak) <= 1)
        if seed.sum() < 8 or areas[seed].sum() < min_area:
            break
        support = seed
        ok = False
        for tol in (0.25, 0.20, 0.16):
            center, normal, spreads = weighted_plane(points[support], weights[support], np)
            # 建筑立面强制铅垂（normal.y = 0），平屋顶强制水平（normal = [0, ±1, 0]）
            if is_vert_axis and abs(normal[1]) < 0.16:
                normal[1] = 0.0
                nlen = np.linalg.norm(normal)
                if nlen > 1e-8:
                    normal /= nlen
            elif is_horiz_axis and abs(normal[1]) > 0.96:
                normal = np.array([0.0, 1.0 if normal[1] >= 0 else -1.0, 0.0])

            # spreads[1] 为协方差次小特征值（σ² = H²/12），放宽至 0.045 以同时压平窗间横梁/立柱与内退窗面
            if abs(normal @ axis) < 0.93 or spreads[1] < 0.045:
                break
            residual = np.abs((points - center) @ normal)
            ndot = np.abs(face_normals @ normal)
            support = possible & (residual <= tol) & (ndot >= 0.76)
            if support.sum() < 8 or areas[support].sum() < min_area * 0.65:
                break
            ok = True
        if ok and areas[seed & support].sum() >= 0.48 * areas[seed].sum():
            # 朝向与真实面片面积加权外法向一致（区分正反立面！）
            signed_vote = float(np.sum(areas[support] * (face_normals[support] @ normal)))
            if signed_vote < 0:
                normal = -normal
            center = np.average(points[support], weights=weights[support], axis=0)
            yield center, normal, support
        possible &= ~(seed | support)


def compute_significant_creases(num_welded, wfaces, normals, areas, eligible_faces, axis, np):
    """只有当某个焊接顶点同时挂接 >= 0.35 m² 偏离当前平面轴 > 36° 的结构面时，才视为真实建筑棱边加以锁定。
    这样墙面上的细碎麻点折面与破洞翻边不会被误锁，能被彻底压平。"""
    off_axis = eligible_faces & (np.abs(normals @ axis) < np.cos(np.deg2rad(36.0)))
    if not off_axis.any():
        return np.zeros(num_welded, dtype=bool)
    v_ids = wfaces[off_axis].ravel()
    v_areas = np.repeat(areas[off_axis], 3)
    acc = np.bincount(v_ids, weights=v_areas, minlength=num_welded)
    return acc >= 0.35


def fit_and_flatten_planes(points, wfaces, normals, areas, cats, eligible, args, np, gaussian_filter1d):
    centers = points[wfaces].mean(axis=1)
    axes = extract_zone_axes(centers, normals, areas, eligible, np, gaussian_filter1d)
    projections = np.abs(normals @ axes.T)
    family = projections.argmax(axis=1)

    movement = np.zeros_like(points, dtype=np.float64)
    mass = np.zeros(len(points), dtype=np.float64)
    face_plane_normal = np.zeros_like(normals, dtype=np.float64)
    face_has_plane = np.zeros(len(wfaces), dtype=bool)
    face_plane_score = np.full(len(wfaces), np.inf, dtype=np.float64)

    cell_m = 16.0
    margin_m = 4.0
    local_planes = []

    # 外边界保护：仅锁定场景地形外轮廓（非建筑立面的边界），建筑立面破洞边缘允许沿平面法向压平！
    edges, order, starts, lengths = edge_groups(wfaces, np)
    b_eids = order[starts[lengths != 2]]
    b_faces = b_eids // 3
    non_bldg_boundary = np.zeros(len(points), dtype=bool)
    ground_or_org = np.isin(cats[b_faces], list(ORGANIC_CATS | GROUND_ONLY_CATS)) | (
        (cats[b_faces] == "none") & (np.abs(normals[b_faces, 1]) > 0.75) & (centers[b_faces, 1] < 2.0)
    )
    non_bldg_boundary[edges[b_eids[ground_or_org]].ravel()] = True

    for label, axis in enumerate(axes):
        chosen = np.flatnonzero(eligible & (family == label) & (projections[:, label] >= 0.80))
        if not len(chosen):
            continue
        crease_locked = non_bldg_boundary | compute_significant_creases(
            len(points), wfaces, normals, areas, eligible, axis, np
        )
        basis = tangent_frame(axis, np)
        uv = centers[chosen] @ basis
        cells = np.floor(uv / cell_m).astype(int)
        by_cell = defaultdict(list)
        for i, (cx, cy) in enumerate(cells):
            by_cell[(cx, cy)].append(i)

        for (cx, cy), core in by_cell.items():
            if areas[chosen[core]].sum() < args.min_plane_area_m2 * 0.45:
                continue
            start = np.array([cx, cy], dtype=np.float64) * cell_m
            related = np.array(
                [i for dx in (-1, 0, 1) for dy in (-1, 0, 1) for i in by_cell.get((cx + dx, cy + dy), ())],
                dtype=int,
            )
            in_box = ((uv[related] >= start - margin_m) & (uv[related] <= start + cell_m + margin_m)).all(axis=1)
            indices = chosen[related[in_box]]
            if not len(indices):
                continue

            for center, plane_n, on_plane in plane_layers_for_cell(
                centers[indices], normals[indices], areas[indices], axis, args.min_plane_area_m2, np
            ):
                f_ids = indices[on_plane]
                # 记录每个三角面最优拟合平面法向（用于硬法向与后续整立面合并）
                res_f = np.abs((centers[f_ids] - center) @ plane_n)
                better = res_f < face_plane_score[f_ids]
                upd_f = f_ids[better]
                face_plane_score[upd_f] = res_f[better]
                face_plane_normal[upd_f] = plane_n
                face_has_plane[upd_f] = True

                local_planes.append((center.copy(), plane_n.copy(), f_ids.copy()))

                v_ids = np.unique(wfaces[f_ids])
                v_ids = v_ids[~crease_locked[v_ids]]
                if not len(v_ids):
                    continue
                coords = points[v_ids]
                dev = (coords - center) @ plane_n
                viable = (np.abs(dev) >= 0.002) & (np.abs(dev) <= args.flatten_band_m)
                v_ids = v_ids[viable]
                if not len(v_ids):
                    continue
                dev = dev[viable]
                v_uv = coords[viable] @ basis
                beyond = np.maximum(np.maximum(start - v_uv, v_uv - (start + cell_m)), 0.0)
                fade = np.clip(1.0 - beyond.max(axis=1) / margin_m, 0.0, 1.0)
                valid_fade = fade > 1e-4
                if not np.any(valid_fade):
                    continue
                v_ids = v_ids[valid_fade]
                dev = dev[valid_fade]
                fade = fade[valid_fade]
                shift = np.clip(0.92 * dev, -args.max_shift_m, args.max_shift_m)
                movement[v_ids] -= plane_n[None, :] * (shift * fade)[:, None]
                mass[v_ids] += fade

    active = mass > 0
    movement[active] /= mass[active, None]
    return movement, active, axes, local_planes, face_has_plane, face_plane_normal


def protect_triangles(xyz, faces, weld, orig_normals, orig_areas, move, active, np):
    blocked = set()
    keys = weld[faces]
    while True:
        affected = active[keys].any(axis=1)
        # 允许面积极小的皱褶噪点三角面（< 0.004 m²）被压平，只对有效面防止翻转折叠
        indices = np.flatnonzero(affected & (orig_areas > 1e-7))
        if not len(indices):
            break
        n_new, area_new = triangle_normals(xyz + move[weld], faces[indices], np)
        cos_ang = np.einsum("ij,ij->i", n_new, orig_normals[indices])
        # 大面片严格防翻转，极小皱褶面只要不彻底反向（cos < 0.25）即可压平
        min_cos = np.where(orig_areas[indices] > 0.04, 0.65, 0.25)
        min_area_ratio = np.where(orig_areas[indices] > 0.04, 0.25, 0.05)
        failed = indices[(cos_ang < min_cos) | (area_new < min_area_ratio * orig_areas[indices])]
        if not len(failed):
            break
        revert = np.unique(keys[failed])
        revert = revert[active[revert]]
        if not len(revert):
            break
        active[revert] = False
        move[revert] = 0.0
        blocked.update(revert.tolist())
    return len(blocked)


# =============================================================================
# 阶段 2：整立面平面合并 + 空腔物理门控破洞/悬空墙根双模修补
# =============================================================================

def merge_macro_planes(centers, areas, cats, local_planes, np):
    """将局部 16m 平面合并为整面墙/整块屋面，供大洞检测与墙根落地使用。"""
    # 每个面归属面积最大的局部平面
    n_faces = len(centers)
    best_area = np.zeros(n_faces, dtype=np.float64)
    face_pidx = np.full(n_faces, -1, dtype=np.int32)
    lp_areas = [float(areas[fids].sum()) for _, _, fids in local_planes]
    for idx, (_, _, fids) in enumerate(local_planes):
        a = lp_areas[idx]
        upd = a > best_area[fids]
        face_pidx[fids[upd]] = idx
        best_area[fids[upd]] = a

    # 并查集按法向一致（dot > 0.992）且截距接近（|Δd| < 0.24 m）且空间包围盒邻近合并
    valid_lp = [i for i in range(len(local_planes)) if (face_pidx == i).any()]
    if not valid_lp:
        return []

    lp_info = {}
    for i in valid_lp:
        fids = np.flatnonzero(face_pidx == i)
        c, n, _ = local_planes[i]
        pts = centers[fids]
        lp_info[i] = (c, n, float(c @ n), pts.min(0), pts.max(0), fids)

    parent = {i: i for i in valid_lp}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for idx_a in range(len(valid_lp)):
        ia = valid_lp[idx_a]
        ca, na, da, loa, hia, _ = lp_info[ia]
        for idx_b in range(idx_a + 1, len(valid_lp)):
            ib = valid_lp[idx_b]
            if find(ia) == find(ib):
                continue
            cb, nb, db, lob, hib, _ = lp_info[ib]
            if float(na @ nb) < 0.992:
                continue
            # 用中点检查平面间法向距离（收紧合并距离至 3.2m，防止长距离并查集法向漂移偏离真实墙面）
            mid = 0.5 * (ca + cb)
            if abs((mid - ca) @ na - (mid - cb) @ nb) > 0.22 and abs(da - db) > 0.22:
                continue
            if np.any(loa - 3.2 > hib) or np.any(lob - 3.2 > hia):
                continue
            parent[find(ib)] = find(ia)

    groups = defaultdict(list)
    for i in valid_lp:
        groups[find(i)].append(i)

    macro_planes = []
    for root, members in groups.items():
        fids = np.concatenate([lp_info[m][5] for m in members])
        # 过滤掉纯地面（低处水平面不补洞，只补屋顶和建筑立面）
        tot_area = float(areas[fids].sum())
        w = areas[fids]
        n_avg = np.average(np.array([lp_info[m][1] for m in members]),
                           weights=[areas[lp_info[m][5]].sum() for m in members], axis=0)
        if abs(n_avg[1]) < 0.14:
            n_avg[1] = 0.0
        elif abs(n_avg[1]) > 0.96:
            n_avg = np.array([0.0, 1.0 if n_avg[1] >= 0 else -1.0, 0.0])
        n_avg /= np.linalg.norm(n_avg)
        c_avg = np.average(centers[fids], weights=w, axis=0)

        is_vert = abs(n_avg[1]) < 0.20
        is_roof = n_avg[1] > 0.88
        if not (is_vert or is_roof):
            continue
        if is_vert and tot_area < 4.2:
            continue
        if is_roof and tot_area < 18.0:
            continue

        # 主导建筑材质类别（优先非 none/repair 的真实建筑材质）
        c_list = cats[fids]
        real_c = c_list[~np.isin(c_list, ["none", "repair"] + list(ORGANIC_CATS))]
        if len(real_c):
            dom_cat = Counter(real_c.tolist()).most_common(1)[0][0]
        else:
            dom_cat = "concrete"
        if dom_cat in GROUND_ONLY_CATS:
            continue

        macro_planes.append(dict(
            center=c_avg,
            normal=n_avg,
            basis=tangent_frame(n_avg, np),
            face_ids=fids,
            area=tot_area,
            is_vert=is_vert,
            is_roof=is_roof,
            category=dom_cat,
        ))

    macro_planes.sort(key=lambda x: -x["area"])
    return macro_planes


def greedy_merge_rectangles(mask, np):
    """将二值栅格 mask [H, W] 贪心合并为不重叠矩形列表 [(x0, y0, x1, y1)]，大幅减少补洞三角面数。"""
    work = mask.copy()
    H, W = work.shape
    rects = []
    ys, xs = np.nonzero(work)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if not work[y0, x0]:
            continue
        x1 = x0 + 1
        while x1 < W and work[y0, x1]:
            x1 += 1
        y1 = y0 + 1
        while y1 < H and np.all(work[y1, x0:x1]):
            y1 += 1
        work[y0:y1, x0:x1] = False
        rects.append((x0, y0, x1, y1))
    return rects


def rects_to_mesh(rects, u0, v0, pitch, center, normal, basis, np):
    """矩形列表 → 平面局部网格 (xyz, normals, uv_world_m, faces)。uv_world_m 保存平面米制坐标供后续贴图映射。"""
    u_ax, v_ax = basis[:, 0], basis[:, 1]
    vert_map = {}
    verts_uv = []
    tris = []
    flip = np.dot(np.cross(u_ax, v_ax), normal) < 0

    def get_vid(gx, gy):
        key = (gx, gy)
        if key not in vert_map:
            vert_map[key] = len(verts_uv)
            verts_uv.append((u0 + gx * pitch, v0 + gy * pitch))
        return vert_map[key]

    for x0, y0, x1, y1 in rects:
        i00 = get_vid(x0, y0)
        i10 = get_vid(x1, y0)
        i11 = get_vid(x1, y1)
        i01 = get_vid(x0, y1)
        if flip:
            tris.append((i00, i11, i10))
            tris.append((i00, i01, i11))
        else:
            tris.append((i00, i10, i11))
            tris.append((i00, i11, i01))

    uv_m = np.asarray(verts_uv, dtype=np.float64)
    xyz = (center[None, :] + uv_m[:, 0:1] * u_ax[None, :] + uv_m[:, 1:2] * v_ax[None, :]).astype(np.float32)
    nrms = np.broadcast_to(normal.astype(np.float32), xyz.shape).copy()
    faces = np.asarray(tris, dtype=np.int32)
    return xyz, nrms, uv_m, faces


def check_hollow_interior(scene, cast_fn, pts, normal, is_vert, np):
    """空腔物理门控：判断候选补面点后方是否为建筑内部空腔（命中背面或无穷远），而非外露实心前表面或挑空大厅。"""
    n = len(pts)
    if n == 0:
        return np.zeros(0, dtype=bool), np.zeros(0, dtype=bool)
    n32 = normal.astype(np.float32)
    # 1) 向内发射射线（从平面外 0.14m 沿 -normal 射入）
    r_in = cast_fn(scene, pts + 0.14 * n32, np.broadcast_to(-n32, (n, 3)))
    t_in = r_in["t_hit"].numpy()
    n_in = r_in["primitive_normals"].numpy()
    dot_in = np.einsum("j,ij->i", -n32, n_in)
    # 若在 4.2m 内命中朝外的正面（如内退门厅门面、走廊内墙），绝不封堵！
    close_front_wall = np.isfinite(t_in) & (t_in < 4.2) & (dot_in < -0.18)
    inward_hollow = (~close_front_wall) & ((~np.isfinite(t_in)) | (dot_in > 0.02) | (t_in > 8.5))

    if not is_vert:
        # 平屋顶小破洞：向下射入建筑空腔，若命中朝上正面（天井地面/露台），则属于真实天井开口，禁止封盖
        down = np.array([0.0, -1.0, 0.0], dtype=np.float32)
        r_dn = cast_fn(scene, pts - 0.25 * n32, np.broadcast_to(down, (n, 3)))
        t_dn = r_dn["t_hit"].numpy()
        n_dn = r_dn["primitive_normals"].numpy()
        hits_courtyard_floor = np.isfinite(t_dn) & (n_dn[:, 1] > 0.45)
        return inward_hollow & (~hits_courtyard_floor), np.ones(n, dtype=bool)

    # 2) 竖直墙面：退入墙内 0.85m 向上探测屋顶/上层楼板背面，确认位于建筑壳体内部而非楼角外天空
    up_dir = np.array([0.0, 1.0, 0.0], dtype=np.float32) - 0.15 * n32
    up_dir /= np.linalg.norm(up_dir)
    r_up = cast_fn(scene, pts - 0.85 * n32, np.broadcast_to(up_dir, (n, 3)))
    t_up = r_up["t_hit"].numpy()
    n_up = r_up["primitive_normals"].numpy()
    dot_up = np.einsum("j,ij->i", up_dir, n_up)
    under_shell = np.isfinite(t_up) & (t_up < 38.0) & (dot_up > 0.15)
    return inward_hollow, under_shell


def detect_plane_patches(scene, cast_fn, xyz, faces, cats, macro_planes, args, np, ndimage):
    """模式 A：在每个宏平面正射栅格上执行内部大破洞修补（A1）与悬空墙根自动落地及挑檐封缝（A2）。"""
    pitch = args.grid_pitch_m
    patches = []

    for p_idx, mp in enumerate(macro_planes):
        center = mp["center"]
        normal = mp["normal"]
        basis = mp["basis"]
        fids = mp["face_ids"]
        is_vert = mp["is_vert"]
        is_roof = mp["is_roof"]

        tri_pts = xyz[faces[fids]].reshape(-1, 3)
        uv_pts = (tri_pts - center) @ basis
        u_pad = 0.6 if is_roof else 0.9
        u_min = float(uv_pts[:, 0].min()) - u_pad
        u_max = float(uv_pts[:, 0].max()) + u_pad
        v_min = float(uv_pts[:, 1].min()) - (0.6 if is_roof else 0.8)
        v_max = float(uv_pts[:, 1].max()) + (0.6 if is_roof else 0.8)
        if is_vert:
            # 向下多留探测空间，供高台裙楼与树后悬空墙根落地延伸使用
            v_min -= (args.max_skirt_height_m + 0.8)

        W = int(np.ceil((u_max - u_min) / pitch))
        H = int(np.ceil((v_max - v_min) / pitch))
        if W < 4 or H < 4 or W * H > 650_000:
            continue

        cols_idx, rows_idx = np.meshgrid(np.arange(W), np.arange(H))
        uu = u_min + (cols_idx + 0.5) * pitch
        vv = v_min + (rows_idx + 0.5) * pitch
        u_ax, v_ax = basis[:, 0], basis[:, 1]
        grid_xyz = (
            center[None, None, :]
            + uu[:, :, None] * u_ax[None, None, :]
            + vv[:, :, None] * v_ax[None, None, :]
        ).reshape(-1, 3).astype(np.float32)

        n32 = normal.astype(np.float32)
        # 从平面前方 +1.25m 向 -normal 投射射线（传入的 scene 已剔除前景树冠/树干遮挡）
        reach = 1.25
        hit = cast_fn(scene, grid_xyz + reach * n32, np.broadcast_to(-n32, grid_xyz.shape))
        t_hit = hit["t_hit"].numpy()
        n_hit = hit["primitive_normals"].numpy()
        front_facing = np.einsum("j,ij->i", -n32, n_hit) < -0.20

        tol = 0.28 if is_vert else 0.22
        existing = (np.abs(t_hit - reach) <= tol) & front_facing
        # 前方遮挡仅计入真实立面/构筑物（忽略墙根前方微抬的斜坡地坪 n_hit.y >= 0.68，防止底部锯齿漏缝）
        occluded_front = np.isfinite(t_hit) & (t_hit < reach - tol - 0.08) & (n_hit[:, 1] < 0.68)

        existing_2d = existing.reshape(H, W)
        occluded_2d = occluded_front.reshape(H, W)
        t_hit_2d = t_hit.reshape(H, W)
        ny_hit_2d = n_hit[:, 1].reshape(H, W)
        if existing_2d.sum() < 14:
            continue

        fill_mask = np.zeros((H, W), dtype=bool)

        # ---- A1: 平面内部破洞检测 ----
        # 利用形态学闭运算 + 行列双轴夹逼确定墙体内部范围，绝不向墙外扩张
        close_r = max(3, int(round(1.8 / pitch)))
        closed_hull = ndimage.binary_closing(existing_2d, structure=np.ones((close_r, close_r), bool))
        # 行水平夹逼 & 列竖直夹逼（要求上下左右至少有 3 向存在真实同平面墙面）
        has_left = np.maximum.accumulate(existing_2d, axis=1)
        has_right = np.maximum.accumulate(existing_2d[:, ::-1], axis=1)[:, ::-1]
        has_down = np.maximum.accumulate(existing_2d, axis=0)
        has_up = np.maximum.accumulate(existing_2d[::-1, :], axis=0)[::-1, :]
        dir_count = has_left.astype(int) + has_right.astype(int) + has_down.astype(int) + has_up.astype(int)
        interior_cand = (closed_hull | (dir_count == 4)) & (~existing_2d) & (~occluded_2d) & (dir_count >= 3)

        labs, n_blobs = ndimage.label(interior_cand)
        max_hole_area = args.max_roof_hole_m2 if is_roof else args.max_wall_hole_m2
        for k in range(1, n_blobs + 1):
            blob = labs == k
            area_m2 = float(blob.sum() * pitch * pitch)
            if not (0.02 <= area_m2 <= max_hole_area):
                continue
            ring = ndimage.binary_dilation(blob, iterations=2) & (~blob)
            if ring.sum() == 0:
                continue
            rim_support = float((ring & existing_2d).sum()) / float(ring.sum())
            if rim_support < (0.68 if is_roof else 0.48):
                continue

            by, bx = np.nonzero(blob)
            span_u = (bx.max() - bx.min() + 1) * pitch
            span_v = (by.max() - by.min() + 1) * pitch
            # 保护大型门洞尺度（宽 > 2.6m 且高 > 3.6m 的近地通透门厅不封）
            if is_vert and span_u > 2.6 and span_v > 3.6 and by.min() < int(round(4.5 / pitch)):
                continue

            flat_ids = np.ravel_multi_index((by, bx), (H, W))
            pts_b = grid_xyz[flat_ids]
            # 抽样做空腔检测（加速大块）
            step_s = max(1, len(pts_b) // 160)
            ih, us = check_hollow_interior(scene, cast_fn, pts_b[::step_s], normal, is_vert, np)
            if float(ih.mean()) < 0.62:
                continue
            if is_vert and float((ih & us).mean()) < 0.45 and rim_support < 0.72:
                continue
            fill_mask |= blob

        # ---- A2: 竖直立面悬空墙根自动落地（支持高台裙楼横梁直落 + 散水补缺 + 二层挑檐内退 L 型封根） ----
        recessed_l_patches = []
        if is_vert and args.max_skirt_height_m > 0:
            # 识别树冠啃蚀掉竖向挑檐立面但仍保留共面露台顶板前缘（ny > 0.72 且正下方 0.55m 悬空）的列
            drop_r = max(2, int(round(0.55 / pitch)))
            below_void = np.zeros((H, W), dtype=bool)
            if H > drop_r:
                below_void[drop_r:, :] = (~np.isfinite(t_hit_2d[:-drop_r, :])) | (t_hit_2d[:-drop_r, :] > reach + 1.15)
            slab_lip_2d = (np.abs(t_hit_2d - reach) <= 0.36) & (ny_hit_2d > 0.72) & below_void
            # 仅允许与真实立面相邻 9.0m 以内的露台前缘参与封根，避免向楼外纯地形蔓延
            near_real_cols = ndimage.binary_dilation(
                existing_2d.any(axis=0), iterations=max(2, int(round(9.0 / pitch)))
            )
            support_2d = existing_2d | (slab_lip_2d & near_real_cols[None, :])

            col_counts = existing_2d.sum(axis=0)
            lip_only = np.zeros(W, dtype=bool)
            valid_cols = np.flatnonzero(col_counts >= max(5, int(round(0.85 / pitch))))
            if len(valid_cols):
                bot_rows = np.full(W, -1, dtype=np.int32)
                top_rows = np.full(W, -1, dtype=np.int32)
                upper_bot_rows = np.full(W, -1, dtype=np.int32)
                min_gap_rows = max(2, int(round(0.35 / pitch)))
                for col in valid_cols:
                    rs = np.flatnonzero(support_2d[:, col])
                    bot_rows[col] = int(rs[0])
                    top_rows[col] = int(rs[-1])
                    # 若底部残存矮墙碎片而中段仍断开 >= 0.35m 空洞，记录上方主墙体下沿以便整列贯通补齐
                    gaps_r = np.flatnonzero(np.diff(rs) > min_gap_rows)
                    if len(gaps_r):
                        # 取最低一段断口上方的墙底（但高度差不超过裙边上限）
                        cand_ub = int(rs[gaps_r[-1] + 1])
                        upper_bot_rows[col] = cand_ub
                    else:
                        upper_bot_rows[col] = int(rs[0])

                col_u = u_min + (valid_cols + 0.5) * pitch
                col_v_bot = v_min + (bot_rows[valid_cols] + 0.5) * pitch
                col_v_ubot = v_min + (upper_bot_rows[valid_cols] + 0.5) * pitch
                # 从上方连续墙底（或普通墙底）向下发射地坪探测射线，避免被半截残墙挡在上方
                probe_v = np.maximum(col_v_bot, np.minimum(col_v_ubot, col_v_bot + args.max_skirt_height_m))
                base_pts = (
                    center[None, :]
                    + col_u[:, None] * u_ax[None, :]
                    + (probe_v + 0.45)[:, None] * v_ax[None, :]
                ).astype(np.float32)

                # 同时探测墙外近处 (+2.6..0m)、挑檐内退 (-0.6..-5.6m) 及花坛外侧道路路缘 (+3.8..+11m 兜底)
                d_offsets = (2.6, 1.8, 1.1, 0.5, 0.0, -0.6, -1.2, -1.8, -2.5, -3.2, -4.0, -4.8, -5.6)
                far_curb_offsets = (3.8, 5.5, 8.0, 11.0)
                max_recess_h = max(args.max_skirt_height_m, 6.5)
                down_dir = np.broadcast_to(np.array([0.0, -1.0, 0.0], np.float32), base_pts.shape)

                best_gv = np.full(len(valid_cols), np.nan, dtype=np.float64)
                best_doff = np.full(len(valid_cols), np.nan, dtype=np.float64)
                flush_gvs = []
                near_foot_ok = np.zeros(len(valid_cols), dtype=bool)
                apron_front_d = np.zeros(len(valid_cols), dtype=np.float64)

                for d_out in d_offsets:
                    r_g = cast_fn(scene, base_pts + d_out * n32, down_dir)
                    tg = r_g["t_hit"].numpy()
                    ng = r_g["primitive_normals"].numpy()
                    lim_h = args.max_skirt_height_m if d_out >= -0.7 else max_recess_h
                    yv = (probe_v + 0.45) - tg
                    gap = probe_v - yv
                    ok_g = np.isfinite(tg) & (tg > 0.15) & (ng[:, 1] > 0.48) & (gap >= 0.12) & (gap <= lim_h)
                    if abs(d_out) <= 0.55:
                        near_foot_ok |= ok_g
                    if d_out > 0.55:
                        upd_ap = ok_g & ((apron_front_d == 0.0) | (d_out < apron_front_d))
                        apron_front_d[upd_ap] = d_out
                    if d_out >= -0.4:
                        arr = np.full(len(valid_cols), np.nan, dtype=np.float64)
                        arr[ok_g] = yv[ok_g]
                        flush_gvs.append(arr)
                    need = np.isnan(best_gv) & ok_g
                    best_gv[need] = yv[need]
                    best_doff[need] = d_out

                # 若墙外紧邻是 DMS_foliage 草坪导致无非植被地坪命中，向外侧车行道/广场路缘兜底采样地坪标高
                still_nan = np.isnan(best_gv)
                if still_nan.any():
                    for d_far in far_curb_offsets:
                        if not np.isnan(best_gv).any():
                            break
                        r_gf = cast_fn(scene, base_pts + d_far * n32, down_dir)
                        tgf = r_gf["t_hit"].numpy()
                        ngf = r_gf["primitive_normals"].numpy()
                        yv_f = (probe_v + 0.45) - tgf
                        gap_f = probe_v - yv_f
                        ok_gf = np.isfinite(tgf) & (tgf > 0.35) & (ngf[:, 1] > 0.55) & (gap_f >= 0.25) & (gap_f <= args.max_skirt_height_m + 0.8)
                        need_f = np.isnan(best_gv) & ok_gf
                        best_gv[need_f] = yv_f[need_f]
                        best_doff[need_f] = 0.0

                # 若墙外齐平处已有稳定地坪，优先使用齐平地坪中位数
                if flush_gvs:
                    import warnings
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        med_flush = np.nanmedian(np.vstack(flush_gvs), axis=0)
                    has_fl = np.isfinite(med_flush)
                    best_gv[has_fl] = med_flush[has_fl]
                    best_doff[has_fl] = 0.0

                # 平滑有效列地坪高度与内退深度（支持跨树丛草坪 16m 内线性插值地坪基准）
                fin = np.isfinite(best_gv)
                if fin.sum() >= 3:
                    idx_all = np.arange(len(valid_cols))
                    gv_i = np.interp(idx_all, idx_all[fin], best_gv[fin])
                    do_i = np.interp(idx_all, idx_all[fin], best_doff[fin])
                    gap_d = ndimage.distance_transform_edt(~fin) * pitch
                    win_sz = min(len(gv_i), max(3, int(round(1.1 / pitch))))
                    best_gv = np.where(gap_d <= 16.0, ndimage.median_filter(gv_i, size=win_sz), np.nan)
                    best_doff = np.where(gap_d <= 16.0, ndimage.median_filter(do_i, size=win_sz), np.nan)

                col_gv_map = np.full(W, np.nan, dtype=np.float64)
                col_apron_map = np.zeros(W, dtype=np.float64)

                # 1) 齐平悬空墙根（best_doff >= -0.75m）：直接在当前立面栅格向下贯通封补至地坪下 0.22m
                skirt_cand = np.zeros((H, W), dtype=bool)
                for idx_c, col in enumerate(valid_cols):
                    gv = best_gv[idx_c]
                    doff = best_doff[idx_c]
                    if not np.isfinite(gv) or doff < -0.75:
                        continue
                    # 若由纯露台前缘触发，要求露台顶板高于地坪至少 2.2m（绝不把地面台阶当露台）
                    if lip_only[col] and (probe_v[idx_c] - gv) < 2.2:
                        continue
                    fill_top_row = upper_bot_rows[col]
                    if (v_min + (fill_top_row + 0.5) * pitch) - gv > args.max_skirt_height_m + 0.4:
                        fill_top_row = bot_rows[col]
                    gap_h = (v_min + (fill_top_row + 0.5) * pitch) - gv
                    if not (0.12 <= gap_h <= args.max_skirt_height_m + 0.4):
                        continue
                    r0 = max(0, int(np.floor((gv - 0.22 - v_min) / pitch)))
                    r1 = fill_top_row + (1 if lip_only[col] else 0)
                    r1 = min(H, r1)
                    if r1 > r0:
                        skirt_cand[r0:r1, col] = (~existing_2d[r0:r1, col]) & (~occluded_2d[r0:r1, col])
                        col_gv_map[col] = gv
                        if (not near_foot_ok[idx_c]) and apron_front_d[idx_c] >= 0.65:
                            col_apron_map[col] = apron_front_d[idx_c]

                accepted_skirt_cols = np.zeros(W, dtype=bool)
                s_labs, n_skirts = ndimage.label(skirt_cand)
                for k in range(1, n_skirts + 1):
                    s_blob = s_labs == k
                    if float(s_blob.sum() * pitch * pitch) < 0.06:
                        continue
                    sy, sx = np.nonzero(s_blob)
                    col_heights = (sy.max() - sy.min() + 1) * pitch
                    flat_ids = np.ravel_multi_index((sy, sx), (H, W))
                    pts_s = grid_xyz[flat_ids]
                    pts_sub = pts_s[::max(1, len(pts_s) // 180)]
                    ih, us = check_hollow_interior(scene, cast_fn, pts_sub, normal, True, np)
                    # 同时检测直接透空/背面暴露比例（兼容下方有半截内退残墙但上方仍大面积漏空的裙楼横梁）
                    r_raw = cast_fn(scene, pts_sub + 0.14 * n32, np.broadcast_to(-n32, pts_sub.shape))
                    t_raw = r_raw["t_hit"].numpy()
                    n_raw = r_raw["primitive_normals"].numpy()
                    dot_raw = np.einsum("j,ij->i", -n32, n_raw)
                    direct_leak = (~np.isfinite(t_raw)) | (dot_raw > 0.02) | (t_raw > 8.5)
                    if float(ih.mean()) < 0.55 and float(direct_leak.mean()) < 0.28:
                        continue
                    if float(us.mean()) < 0.32 and float(ih.mean()) < 0.65:
                        continue
                # 严密台阶/坡道/连廊保护（全高度四深度检测，不误杀半截残墙但彻底保护大门楼梯与入口坡道）
                    if col_heights >= 1.45:
                        u_cols = np.unique(sx)
                        u_sub = u_cols[::max(1, len(u_cols) // 48)]
                        gvs_u = col_gv_map[u_sub]
                        valid_u = np.isfinite(gvs_u)
                        if valid_u.any():
                            u_sub = u_sub[valid_u]
                            gvs_u = gvs_u[valid_u]
                            top_v_blob = v_min + (sy.max() + 0.5) * pitch
                            p_gbase = (
                                center[None, :]
                                + (u_min + (u_sub + 0.5) * pitch)[:, None] * u_ax[None, :]
                                + np.minimum(gvs_u + 3.8, top_v_blob - 0.15)[:, None] * v_ax[None, :]
                            ).astype(np.float32)
                            dn_u = np.broadcast_to(np.array([0.0, -1.0, 0.0], np.float32), p_gbase.shape)
                            gv_w_u = center[1] + gvs_u
                            r_f1 = cast_fn(scene, p_gbase - 1.5 * n32, dn_u)
                            r_f2 = cast_fn(scene, p_gbase - 3.2 * n32, dn_u)
                            t1, n1 = r_f1["t_hit"].numpy(), r_f1["primitive_normals"].numpy()
                            t2, n2 = r_f2["t_hit"].numpy(), r_f2["primitive_normals"].numpy()
                            y1_u = p_gbase[:, 1] - t1
                            y2_u = p_gbase[:, 1] - t2
                            w1 = np.isfinite(t1) & (y1_u >= gv_w_u - 1.5) & (y1_u <= gv_w_u + 4.8) & (n1[:, 1] > 0.62)
                            w2 = np.isfinite(t2) & (y2_u >= gv_w_u - 1.8) & (y2_u <= gv_w_u + 5.4) & (n2[:, 1] > 0.62)
                            if float(w1.mean()) > 0.45 and float(w2.mean()) > 0.40:
                                continue
                    fill_mask |= s_blob
                    accepted_skirt_cols[np.unique(sx)] = True

                # 1b) 若去树后墙根前方地坪出现半圆形缺口（如景观树坑缺失），自动铺设水平混凝土散水补板衔接室外地坪
                apron_flag = accepted_skirt_cols & (col_apron_map >= 0.65)
                if apron_flag.any():
                    ap_closed = ndimage.binary_closing(apron_flag, structure=np.ones(4, bool))
                    ap_labs, n_aps = ndimage.label(ap_closed)
                    up_n = np.array([0.0, 1.0, 0.0], dtype=np.float64)
                    ap_basis = np.column_stack([u_ax, normal])
                    flip_ap = np.dot(np.cross(u_ax, normal), up_n) < 0
                    for ap_id in range(1, n_aps + 1):
                        acols = np.flatnonzero((ap_labs == ap_id) & apron_flag)
                        if len(acols) < 2:
                            continue
                        ua_p = u_min + max(0, int(acols[0]) - 1) * pitch
                        ub_p = u_min + min(W, int(acols[-1]) + 2) * pitch
                        gv_p = float(np.nanmedian(col_gv_map[acols]))
                        d_reach = float(np.percentile(col_apron_map[acols], 85)) + 0.35
                        d0_p, d1_p = -0.25, min(4.2, d_reach)
                        ap_ctr = center + gv_p * v_ax
                        ap_uvm = np.array([[ua_p, d0_p], [ub_p, d0_p], [ub_p, d1_p], [ua_p, d1_p]], dtype=np.float64)
                        ap_xyz = (
                            ap_ctr[None, :]
                            + ap_uvm[:, 0:1] * u_ax[None, :]
                            + ap_uvm[:, 1:2] * normal[None, :]
                        ).astype(np.float32)
                        ap_tri = np.array([[0, 2, 1], [0, 3, 2]] if flip_ap else [[0, 1, 2], [0, 2, 3]], dtype=np.int32)
                        recessed_l_patches.append(dict(
                            kind="ground_apron",
                            category="concrete",
                            center=ap_ctr,
                            normal=up_n,
                            basis=ap_basis,
                            source_faces=fids,
                            xyz=ap_xyz,
                            normals=np.broadcast_to(up_n.astype(np.float32), ap_xyz.shape).copy(),
                            uv_m=ap_uvm,
                            faces=ap_tri,
                        ))

                # 2) 挑檐内退悬空墙根（best_doff < -0.75m）：生成“内退竖直勒脚墙 + 挑檐水平底板 + 两侧端封”三件套 L 型封根
                rec_col_flag = np.zeros(W, dtype=bool)
                col_gv_full = np.full(W, np.nan, dtype=np.float64)
                col_doff_full = np.full(W, np.nan, dtype=np.float64)
                col_vbot_full = np.full(W, np.nan, dtype=np.float64)
                for idx_c, col in enumerate(valid_cols):
                    gv = best_gv[idx_c]
                    doff = best_doff[idx_c]
                    if not np.isfinite(gv) or not (-5.8 <= doff < -0.75):
                        continue
                    vb = col_v_bot[idx_c]
                    if not (0.35 <= (vb - gv) <= max_recess_h):
                        continue
                    # 校验该列中段确实暴露建筑空腔（后方没有完好的内退正面墙）且地坪内侧无贯穿通道地板
                    mid_v = 0.5 * (vb + gv)
                    p_mid = (center + (u_min + (col + 0.5) * pitch) * u_ax + mid_v * v_ax).astype(np.float32)
                    r_chk_in = cast_fn(scene, (p_mid + 0.15 * n32)[None], (-n32)[None])
                    ti_c = float(r_chk_in["t_hit"].numpy()[0])
                    ni_c = r_chk_in["primitive_normals"].numpy()[0]
                    if np.isfinite(ti_c) and ti_c < abs(doff) + 1.5 and float(np.dot(-n32, ni_c)) < -0.22:
                        continue
                    # 在内退地坪再往建筑内部退 1.25m 向下探测：若是真实门厅通道必有地板，若是空心楼壳则为 inf/背面
                    p_past = (center + (u_min + (col + 0.5) * pitch) * u_ax + (gv + 1.2) * v_ax + (doff - 1.25) * normal).astype(np.float32)
                    r_past = cast_fn(scene, p_past[None], np.array([[0.0, -1.0, 0.0]], np.float32))
                    tp_c = float(r_past["t_hit"].numpy()[0])
                    np_c = r_past["primitive_normals"].numpy()[0]
                    if np.isfinite(tp_c) and tp_c < 2.2 and np_c[1] > 0.62 and (vb - gv) > 2.6:
                        continue

                    rec_col_flag[col] = True
                    col_gv_full[col] = gv
                    col_doff_full[col] = doff
                    col_vbot_full[col] = vb

                # 弥合 <= 2 列的微小间断并分段构建 L 型封根补丁
                if rec_col_flag.any():
                    rec_closed = ndimage.binary_closing(rec_col_flag, structure=np.ones(3, bool))
                    r_labs, n_runs = ndimage.label(rec_closed)
                    for r_id in range(1, n_runs + 1):
                        cols_run = np.flatnonzero((r_labs == r_id) & rec_col_flag)
                        if len(cols_run) < max(2, int(round(0.45 / pitch))):
                            continue
                        c_start, c_end = int(cols_run[0]), int(cols_run[-1])
                        d_wall = float(np.median(col_doff_full[cols_run])) - 0.15
                        v_top_seg = float(np.percentile(col_vbot_full[cols_run], 85)) + 0.15
                        v_bot_seg = float(np.percentile(col_gv_full[cols_run], 15)) - 0.18
                        if v_top_seg <= v_bot_seg + 0.2:
                            continue

                        ua = u_min + max(0, c_start - 1) * pitch
                        ub = u_min + min(W, c_end + 2) * pitch
                        if ub - ua < 0.4:
                            continue

                        # 检验内退竖直墙面前方未被其他近处外墙完全遮挡
                        recess_ctr = center + d_wall * normal
                        nu_s = max(2, int(np.ceil((ub - ua) / 0.8)))
                        nv_s = max(2, int(np.ceil((v_top_seg - v_bot_seg) / 0.8)))
                        su, sv = np.meshgrid(
                            np.linspace(ua + 0.1, ub - 0.1, nu_s),
                            np.linspace(v_bot_seg + 0.2, v_top_seg - 0.2, nv_s),
                        )
                        s_pts = (
                            recess_ctr[None, :]
                            + su.ravel()[:, None] * u_ax[None, :]
                            + sv.ravel()[:, None] * v_ax[None, :]
                        ).astype(np.float32)
                        ih_r, us_r = check_hollow_interior(scene, cast_fn, s_pts, normal, True, np)
                        if float(ih_r.mean()) < 0.50:
                            continue

                        # (a) 内退竖直勒脚墙（双三角矩形，直接采样内退一层砖墙或上方主立面纹理）
                        flip_w = np.dot(np.cross(u_ax, v_ax), normal) < 0
                        w_uvm = np.array([[ua, v_bot_seg], [ub, v_bot_seg], [ub, v_top_seg], [ua, v_top_seg]], dtype=np.float64)
                        w_xyz = (recess_ctr[None, :] + w_uvm[:, 0:1] * u_ax[None, :] + w_uvm[:, 1:2] * v_ax[None, :]).astype(np.float32)
                        w_tri = np.array([[0, 2, 1], [0, 3, 2]] if flip_w else [[0, 1, 2], [0, 2, 3]], dtype=np.int32)
                        recessed_l_patches.append(dict(
                            kind="recessed_skirt_wall",
                            category=mp["category"],
                            center=recess_ctr,
                            normal=normal,
                            basis=basis,
                            fallback_center=center,
                            source_faces=fids,
                            xyz=w_xyz,
                            normals=np.broadcast_to(n32, w_xyz.shape).copy(),
                            uv_m=w_uvm,
                            faces=w_tri,
                        ))

                        # (b) 挑檐水平封底板（连接外墙底 d=+0.04 到内退墙顶 d=d_wall，加两侧竖直封端耳板）
                        sof_n = np.array([0.0, -1.0, 0.0], dtype=np.float64)
                        sof_basis = np.column_stack([u_ax, normal])
                        d0_s, d1_s = d_wall - 0.04, 0.04
                        sof_ctr = center + (v_top_seg - 0.12) * v_ax
                        s_uvm = np.array([[ua, d0_s], [ub, d0_s], [ub, d1_s], [ua, d1_s]], dtype=np.float64)
                        s_xyz = (sof_ctr[None, :] + s_uvm[:, 0:1] * u_ax[None, :] + s_uvm[:, 1:2] * normal[None, :]).astype(np.float32)
                        flip_s = np.dot(np.cross(u_ax, normal), sof_n) < 0
                        s_tri = np.array([[0, 2, 1], [0, 3, 2]] if flip_s else [[0, 1, 2], [0, 2, 3]], dtype=np.int32)
                        # 将两侧封端耳板并入挑檐附件（共用主立面混凝土/涂料底色）
                        cheek_v = [s_xyz]
                        cheek_n = [np.broadcast_to(sof_n.astype(np.float32), s_xyz.shape).copy()]
                        cheek_uvm = [np.array([[ua, v_top_seg - 0.3], [ub, v_top_seg - 0.3], [ub, v_top_seg], [ua, v_top_seg]], dtype=np.float64)]
                        cheek_f = [s_tri]
                        v_base = 4
                        for u_side, side_sign in ((ua, -1.0), (ub, 1.0)):
                            cn = side_sign * u_ax
                            c_pts = np.array([
                                center + u_side * u_ax + v_bot_seg * v_ax + d_wall * normal,
                                center + u_side * u_ax + v_bot_seg * v_ax + 0.02 * normal,
                                center + u_side * u_ax + v_top_seg * v_ax + 0.02 * normal,
                                center + u_side * u_ax + v_top_seg * v_ax + d_wall * normal,
                            ], dtype=np.float32)
                            flip_c = np.dot(np.cross(c_pts[1] - c_pts[0], c_pts[2] - c_pts[0]), cn) < 0
                            ctri = (np.array([[0, 2, 1], [0, 3, 2]] if flip_c else [[0, 1, 2], [0, 2, 3]], dtype=np.int32) + v_base)
                            cheek_v.append(c_pts)
                            cheek_n.append(np.broadcast_to(cn.astype(np.float32), c_pts.shape).copy())
                            cheek_uvm.append(np.array([
                                [u_side, v_bot_seg], [u_side + 0.2, v_bot_seg],
                                [u_side + 0.2, v_top_seg], [u_side, v_top_seg]
                            ], dtype=np.float64))
                            cheek_f.append(ctri)
                            v_base += 4

                        recessed_l_patches.append(dict(
                            kind="recessed_skirt_soffit",
                            category="concrete" if mp["category"] == "glass" else mp["category"],
                            center=center,
                            normal=normal,
                            basis=basis,
                            source_faces=fids,
                            xyz=np.concatenate(cheek_v, axis=0),
                            normals=np.concatenate(cheek_n, axis=0),
                            uv_m=np.concatenate(cheek_uvm, axis=0),
                            faces=np.concatenate(cheek_f, axis=0),
                        ))

                # 对二层挑檐下内退的一层立面，将修补后的墙顶向上延伸 0.55m 藏入挑檐内侧
                combined_wall = existing_2d | fill_mask
                tuck_rows = int(round(0.55 / pitch))
                if tuck_rows >= 1 and fill_mask.any():
                    touched_cols = np.unique(np.nonzero(fill_mask)[1])
                    for col in touched_cols:
                        rs = np.flatnonzero(combined_wall[:, col])
                        if not len(rs):
                            continue
                        rt = int(rs[-1])
                        if (rt - rs[0]) * pitch > 6.5:
                            continue
                        r_end = min(H, rt + tuck_rows + 1)
                        cand_rows = np.arange(rt + 1, r_end)
                        cand_rows = cand_rows[~existing_2d[cand_rows, col] & ~occluded_2d[cand_rows, col]]
                        if not len(cand_rows):
                            continue
                        f_ids = np.ravel_multi_index((cand_rows, np.full_like(cand_rows, col)), (H, W))
                        ih_t, us_t = check_hollow_interior(scene, cast_fn, grid_xyz[f_ids], normal, True, np)
                        if np.all(ih_t & us_t):
                            fill_mask[cand_rows, col] = True

        patches.extend(recessed_l_patches)
        if not fill_mask.any():
            continue

        # 将同一宏平面上的补丁按连通域分组（距离 <= 1.5m 的合并为同一组共享正射纹理窗口）
        grp_mask = ndimage.binary_dilation(fill_mask, iterations=max(2, int(round(0.75 / pitch))))
        g_labs, n_grps = ndimage.label(grp_mask)
        for gid in range(1, n_grps + 1):
            sub_mask = fill_mask & (g_labs == gid)
            if float(sub_mask.sum() * pitch * pitch) < 0.08:
                continue
            rects = greedy_merge_rectangles(sub_mask, np)
            p_xyz, p_nrm, p_uvm, p_tri = rects_to_mesh(rects, u_min, v_min, pitch, center, normal, basis, np)
            # 剔除完全隐藏在前方近处既有竖直立面背后的冗余三角面（保留底部插入斜坡地坪的封边三角，杜绝锯齿漏缝）
            bary = np.array([[1 / 3, 1 / 3, 1 / 3], [0.6, 0.2, 0.2], [0.2, 0.6, 0.2], [0.2, 0.2, 0.6]])
            tri_pts_check = p_xyz[p_tri]
            samples = np.einsum("sj,fjk->fsk", bary, tri_pts_check).reshape(-1, 3)
            r_chk = cast_fn(scene, samples + 0.75 * n32, np.broadcast_to(-n32, samples.shape))
            t_chk = r_chk["t_hit"].numpy().reshape(len(p_tri), 4)
            n_chk = r_chk["primitive_normals"].numpy().reshape(len(p_tri), 4, 3)
            front_wall_occl = (
                np.isfinite(t_chk)
                & (t_chk < 0.68)
                & (np.einsum("j,fsj->fs", -n32, n_chk) < -0.25)
                & (n_chk[:, :, 1] < 0.68)
            )
            keep_tri = ~front_wall_occl.all(axis=1)
            p_tri = p_tri[keep_tri]
            if not len(p_tri):
                continue
            used_v, inv_v = np.unique(p_tri, return_inverse=True)
            patches.append(dict(
                kind="planar_grid",
                category="concrete" if (is_vert and mp["category"] == "glass" and (p_uvm[:, 1].max() - p_uvm[:, 1].min()) > 2.2 and p_xyz[:, 1].max() < -3.0) else mp["category"],
                center=center,
                normal=normal,
                basis=basis,
                source_faces=fids,
                xyz=p_xyz[used_v],
                normals=p_nrm[used_v],
                uv_m=p_uvm[used_v],
                faces=inv_v.reshape(-1, 3).astype(np.int32),
            ))

    return patches


def multi_stage_ground_y(scene, cast_fn, origins, max_drop, np):
    """四阶段穿透式下射地坪探测：穿过二层挑台、雨棚与挑檐顶板，直达最底层真实室外地坪标高。"""
    down = np.broadcast_to(np.array([0.0, -1.0, 0.0], np.float32), origins.shape)
    y0 = origins[:, 1].astype(np.float64)
    cur_o = origins.copy()
    active = np.arange(len(origins))
    best_y = np.full(len(origins), np.nan, dtype=np.float64)

    for _ in range(4):
        if not len(active):
            break
        r = cast_fn(scene, cur_o, down[:len(active)])
        t = r["t_hit"].numpy()
        n = r["primitive_normals"].numpy()
        yh = cur_o[:, 1].astype(np.float64) - t
        valid_hit = np.isfinite(t) & (t > 0.15)
        good_gnd = valid_hit & (n[:, 1] > 0.48) & ((y0[active] - yh) <= max_drop + 3.5)
        upd = active[good_gnd]
        best_y[upd] = yh[good_gnd]
        keep_going = valid_hit & ((y0[active] - yh) <= max_drop + 3.5)
        if not keep_going.any():
            break
        active = active[keep_going]
        cur_o = cur_o[keep_going].copy()
        cur_o[:, 1] = (yh[keep_going] - 0.75).astype(np.float32)
    return best_y


def detect_overhang_fascia_skirts(
    ray_scene_fn, cast_fn, xyz, orig_ret_faces, base_faces, base_cats, base_ds, macro_planes, args, np, ndimage
):
    """模式 A3（三维外挑裙楼横梁与树后露台幕墙封根）：
    针对超薄裙楼挑檐横梁（H < 0.65m）或树冠啃蚀仅剩水平露台薄板的底层悬空空洞，
    从各大主立面前方 +3.35m 投射水平深度剖面 + 腔内上射顶板探测 + 四阶段下包络地坪采样，
    将残余裙楼下沿空洞、侧向封端与树坑散水一次性严密闭合，同时四深度台阶判别严格保护大门楼梯与坡道。"""
    max_skirt_h = args.max_skirt_height_m
    if max_skirt_h <= 0:
        return []
    major_verts = [mp for mp in macro_planes if mp["is_vert"] and mp["area"] >= 38.0]
    if not major_verts:
        return []

    curtain_patches = []
    added_v, added_f, added_c, added_ds = [], [], [], []
    v_offset = len(xyz)
    pitch_u = 0.22
    pitch_v = 0.16
    d_start = 3.65

    for mp in major_verts:
        if added_v:
            cur_xyz = np.concatenate([xyz] + added_v, axis=0)
            cur_faces = np.concatenate([base_faces] + added_f, axis=0)
            cur_cats = np.concatenate([base_cats] + added_c, axis=0)
            cur_ds = np.concatenate([base_ds] + added_ds, axis=0)
        else:
            cur_xyz, cur_faces, cur_cats, cur_ds = xyz, base_faces, base_cats, base_ds
        scene = ray_scene_fn(cur_xyz, cur_faces)

        center, normal, basis = mp["center"], mp["normal"], mp["basis"]
        u_ax, v_ax = basis[:, 0], basis[:, 1]
        n32 = normal.astype(np.float32)
        fids = mp["face_ids"]
        pts_mp = xyz[orig_ret_faces[fids]].reshape(-1, 3)
        uv_mp = (pts_mp - center) @ basis
        u_min = float(uv_mp[:, 0].min()) - 2.0
        u_max = float(uv_mp[:, 0].max()) + 2.0
        v_p08 = float(np.percentile(uv_mp[:, 1], 8))
        v_min = v_p08 - max_skirt_h - 3.8
        v_max = min(float(uv_mp[:, 1].max()), v_p08 + 9.5)
        W = int(np.ceil((u_max - u_min) / pitch_u))
        H = int(np.ceil((v_max - v_min) / pitch_v))
        if W < 6 or H < 8 or W * H > 260_000:
            continue

        cols_i, rows_i = np.meshgrid(np.arange(W), np.arange(H))
        uu = u_min + (cols_i + 0.5) * pitch_u
        vv = v_min + (rows_i + 0.5) * pitch_v
        orig = (
            center[None, None, :]
            + d_start * normal[None, None, :]
            + uu[:, :, None] * u_ax[None, None, :]
            + vv[:, :, None] * v_ax[None, None, :]
        ).reshape(-1, 3).astype(np.float32)

        hit = cast_fn(scene, orig, np.broadcast_to(-n32, orig.shape))
        t_hit = hit["t_hit"].numpy().reshape(H, W)
        fid_hit = hit["primitive_ids"].numpy().reshape(H, W)
        n_hit = hit["primitive_normals"].numpy().reshape(H, W, 3)
        d_surf = d_start - t_hit
        dot_in = np.einsum("j,hwj->hw", -n32, n_hit)

        valid_h = np.isfinite(t_hit)
        safe_fid = np.where(valid_h, fid_hit, 0)
        ds_hit = np.where(valid_h, cur_ds[safe_fid], False)
        stone_hit = np.where(valid_h, cur_cats[safe_fid] == "stone", False)

        # 四阶段下包络室外地坪高度提取（抗二层露台/花坛局部遮挡，支持跨 DMS_foliage 草坪插值）
        col_u = u_min + (np.arange(W) + 0.5) * pitch_u
        probe_top_v = np.full(W, v_p08 + 2.5, dtype=np.float64)
        base_probe = (center[None, :] + col_u[:, None] * u_ax[None, :] + probe_top_v[:, None] * v_ax[None, :]).astype(np.float32)

        gnd_samples = []
        d_probe_list = (-1.0, 0.0, 1.0, 2.0, 3.2, 4.8, 7.0, 10.0, 14.0, 19.0, 24.5, 29.5)
        for d_out in d_probe_list:
            yv_abs = multi_stage_ground_y(scene, cast_fn, base_probe + d_out * n32, max_skirt_h + 10.5, np)
            yv = yv_abs - center[1]
            ok = np.isfinite(yv) & ((probe_top_v - yv) >= 0.40)
            gnd_samples.append(np.where(ok, yv, np.nan))
        gnd_stack = np.vstack(gnd_samples)
        valid_cnt = np.isfinite(gnd_stack).sum(axis=0)
        outdoor_cnt = np.isfinite(gnd_stack[4:, :]).sum(axis=0)  # d_out >= 3.2m 的真实室外广场/道路地坪命中数
        if (valid_cnt >= 1).sum() < 4:
            continue
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            p25_gv = np.nanpercentile(gnd_stack, 25, axis=0)
        anchor_cols = outdoor_cnt >= 1
        med_all_gv = float(np.nanmedian(p25_gv[anchor_cols])) if anchor_cols.any() else float(np.nanmedian(p25_gv))
        # 若室外宽草坪为 DMS_foliage 导致 d_out >= 3.2m 无非植被命中，仅靠墙露台 (d<=2m) 命中高出基准 >2.2m 的挑台顶面，则剔除挑台并由两侧真实地面插值！
        false_terrace = ((outdoor_cnt == 0) & (p25_gv > med_all_gv + 2.2)) | ((valid_cnt == 1) & (p25_gv > med_all_gv + 3.0))
        best_gv = np.where((valid_cnt >= 1) & (~false_terrace), p25_gv, np.nan)

        fin = np.isfinite(best_gv)
        if fin.sum() < 4:
            continue
        idx_w = np.arange(W)
        gv_interp = np.interp(idx_w, idx_w[fin], best_gv[fin])
        gap_w = ndimage.distance_transform_edt(~fin) * pitch_u
        best_gv = np.where(gap_w <= 32.0, ndimage.median_filter(gv_interp, size=max(3, int(round(1.5 / pitch_u)))), np.nan)

        # 裙楼区域若命中明显朝下倾斜的挑檐底背（ny < -0.38），同样视作暗腔漏空而非有效正立面
        is_leak = (~valid_h) | (d_surf < -5.5) | ((~ds_hit) & (dot_in > 0.02)) | (valid_h & (n_hit[:, :, 1] < -0.38))
        is_cap = (
            valid_h
            & (d_surf >= -2.2) & (d_surf <= 3.45)
            & (~stone_hit)
            & (n_hit[:, :, 1] >= -0.32)
            & ((dot_in < -0.22) | ds_hit | (n_hit[:, :, 1] > 0.70))
        )

        # 补充竖直上射探测：捕获树冠啃光竖直挑檐仅留 0mm 水平露台薄板的外挑盖板（如银杏树后 d=+2.6m 裙楼露台）
        up_dir_w = np.broadcast_to(np.array([0.0, 1.0, 0.0], np.float32), (W, 3))
        up_cap_d = np.full(W, np.nan, dtype=np.float64)
        up_cap_v = np.full(W, np.nan, dtype=np.float64)
        gv_safe = np.where(np.isfinite(best_gv), best_gv, v_min)
        up_base = (center[None, :] + col_u[:, None] * u_ax[None, :] + (gv_safe + 0.85)[:, None] * v_ax[None, :]).astype(np.float32)
        for d_up in (3.10, 2.65, 2.20, 1.75, 1.25, 0.75):
            r_uh = cast_fn(scene, up_base + d_start * n32, np.broadcast_to(-n32, (W, 3)))
            t_uh = r_uh["t_hit"].numpy()
            f_uh = r_uh["primitive_ids"].numpy()
            n_uh = r_uh["primitive_normals"].numpy()
            vh_u = np.isfinite(t_uh)
            ds_u = np.where(vh_u, cur_ds[np.where(vh_u, f_uh, 0)], False)
            leak_at_base = (~vh_u) | ((d_start - t_uh) < d_up - 0.35) | ((~ds_u) & (np.einsum("j,wj->w", -n32, n_uh) > 0.02))

            r_up = cast_fn(scene, up_base + d_up * n32, up_dir_w)
            tup = r_up["t_hit"].numpy()
            nup = r_up["primitive_normals"].numpy()
            vt_cand = gv_safe + 0.85 + tup
            # 校验盖板上方 0.7m 处后方 4.6m 内存在真实竖向建筑外墙（排除将敞开门厅内的斜楼梯踏步误判为露台挑檐！）
            chk_above = (center[None, :] + col_u[:, None] * u_ax[None, :] + ( np.where(np.isfinite(vt_cand), vt_cand, gv_safe) + 0.70 )[:, None] * v_ax[None, :] + d_up * normal[None, :]).astype(np.float32)
            r_bw = cast_fn(scene, chk_above, np.broadcast_to(-n32, (W, 3)))
            tbw = r_bw["t_hit"].numpy()
            nbw = r_bw["primitive_normals"].numpy()
            has_back_bldg = np.isfinite(tbw) & (tbw <= 4.6) & (np.abs(nbw[:, 1]) < 0.55)

            ok_up = (
                np.isfinite(best_gv) & leak_at_base & np.isfinite(tup) & has_back_bldg
                & (tup > 0.6) & ((vt_cand - best_gv) <= max_skirt_h + 0.5)
                & (np.abs(nup[:, 1]) > 0.62)
            )
            need_up = np.isnan(up_cap_d) & ok_up
            up_cap_d[need_up] = d_up
            up_cap_v[need_up] = vt_cand[need_up]

        col_active = np.zeros(W, dtype=bool)
        col_d_cap = np.full(W, np.nan, dtype=np.float64)
        col_v_top = np.full(W, np.nan, dtype=np.float64)
        col_v_bot = np.full(W, np.nan, dtype=np.float64)

        for c in range(W):
            gv = best_gv[c]
            if not np.isfinite(gv):
                continue
            r_gnd = max(0, int(np.floor((gv + 0.18 - v_min) / pitch_v)))
            r_lim = min(H, int(np.ceil((gv + max_skirt_h - v_min) / pitch_v)))
            if r_lim <= r_gnd + 2:
                continue
            leak_mask_col = is_leak[r_gnd:r_lim, c]
            if leak_mask_col.sum() < max(2, int(round(0.38 / pitch_v))):
                continue

            # 自上而下（从最高漏空带向低处）匹配外挑横梁盖板，确保跨越下方半截残墙一次封到底
            l_labs, n_ll = ndimage.label(ndimage.binary_closing(leak_mask_col, structure=np.ones(3, bool)))
            found_h = False
            d_h, vt_h = np.nan, np.nan
            for lid in range(n_ll, 0, -1):
                lrs = np.flatnonzero((l_labs == lid) & leak_mask_col) + r_gnd
                if len(lrs) < max(2, int(round(0.38 / pitch_v))):
                    continue
                r_lt = int(lrs[-1])
                r_search_hi = min(H, r_lt + int(round(2.4 / pitch_v)) + 1)
                cap_rs = np.flatnonzero(is_cap[r_lt + 1:r_search_hi, c]) + (r_lt + 1)
                if not len(cap_rs):
                    continue
                r_c0 = int(cap_rs[0])
                cap_band = cap_rs[cap_rs <= r_c0 + 4]
                dc = float(np.percentile(d_surf[cap_band, c], 80))
                vtc = v_min + (r_c0 + 0.5) * pitch_v
                if 0.45 <= (vtc - gv) <= max_skirt_h + 0.6:
                    found_h = True
                    d_h, vt_h = dc, vtc
                    break

            # 若上射探测在更外侧发现了薄露台挑板（且正下方漏空），优先对齐外侧露台前缘
            if np.isfinite(up_cap_d[c]) and ((not found_h) or (up_cap_d[c] > d_h + 0.55)):
                col_active[c] = True
                col_d_cap[c] = up_cap_d[c]
                col_v_top[c] = up_cap_v[c]
                col_v_bot[c] = gv
            elif found_h:
                col_active[c] = True
                col_d_cap[c] = d_h
                col_v_top[c] = vt_h
                col_v_bot[c] = gv

        if not col_active.any():
            continue

        closed_act = ndimage.binary_closing(col_active, structure=np.ones(4, bool))
        for c in np.flatnonzero(closed_act & (~col_active)):
            lc = np.flatnonzero(col_active[:c])
            rc = np.flatnonzero(col_active[c + 1:]) + (c + 1)
            if len(lc) and len(rc) and abs(col_d_cap[lc[-1]] - col_d_cap[rc[0]]) <= 0.70:
                col_active[c] = True
                col_d_cap[c] = 0.5 * (col_d_cap[lc[-1]] + col_d_cap[rc[0]])
                col_v_top[c] = 0.5 * (col_v_top[lc[-1]] + col_v_top[rc[0]])
                col_v_bot[c] = 0.5 * (col_v_bot[lc[-1]] + col_v_bot[rc[0]])

        runs = []
        cur = []
        for c in range(W):
            if not col_active[c]:
                if cur:
                    runs.append(cur)
                    cur = []
                continue
            if cur and abs(col_d_cap[c] - np.median(col_d_cap[cur[-min(len(cur), 5):]])) > 0.75:
                runs.append(cur)
                cur = [c]
            else:
                cur.append(c)
        if cur:
            runs.append(cur)

        dom_wall_cat = "concrete" if mp["category"] == "glass" else mp["category"]
        for run in runs:
            if len(run) * pitch_u < 1.0:
                continue
            c0, c1 = run[0], run[-1]
            d_seg = float(np.median(col_d_cap[run]))
            vt_seg = float(np.percentile(col_v_top[run], 84)) + 0.22
            vb_seg = float(np.percentile(col_v_bot[run], 16)) - 0.25
            if vt_seg <= vb_seg + 0.35:
                continue
            ua = u_min + max(0, c0 - 1) * pitch_u
            ub = u_min + min(W, c1 + 2) * pitch_u

            u_samples = np.linspace(ua + 0.15, ub - 0.15, min(24, max(3, len(run))))
            mid_v = 0.5 * (vt_seg + vb_seg)
            s_pts = (
                center[None, :] + d_seg * normal[None, :]
                + u_samples[:, None] * u_ax[None, :] + mid_v * v_ax[None, :]
            ).astype(np.float32)
            # 确认补丁位于真实建筑壳体或外挑裙楼露台下方（兼容二层露台敞开无顶棚的一层外挑裙房）
            _, us = check_hollow_interior(scene, cast_fn, s_pts, normal, True, np)
            top_chk = (
                center[None, :] + d_seg * normal[None, :]
                + u_samples[:, None] * u_ax[None, :] + (vt_seg + 0.55) * v_ax[None, :]
            ).astype(np.float32)
            rb_top = cast_fn(scene, top_chk, np.broadcast_to(-n32, top_chk.shape))
            has_upper_facade = np.isfinite(rb_top["t_hit"].numpy()) & (rb_top["t_hit"].numpy() <= 4.8)
            if float(us.mean()) < 0.25 and float(has_upper_facade.mean()) < 0.45:
                continue

            # 四深度（外侧 +1.2m 至内侧 -2.8m）连续可行走台阶/坡道/连廊保护（彻底保护大门阶梯与入口坡道，且不误伤带半截残墙的裙楼空洞）
            gv_world = center[1] + vb_seg + 0.25
            p_gb = (
                center[None, :] + d_seg * normal[None, :]
                + u_samples[:, None] * u_ax[None, :] + max(vb_seg + 2.2, vt_seg - 0.35) * v_ax[None, :]
            ).astype(np.float32)
            dn_s = np.broadcast_to(np.array([0.0, -1.0, 0.0], np.float32), p_gb.shape)
            walk_depths_ok = 0
            inside_walk_ok = 0
            for dw in (1.2, 0.0, -1.4, -2.8):
                rf_w = cast_fn(scene, p_gb + dw * n32, dn_s)
                tw, nw = rf_w["t_hit"].numpy(), rf_w["primitive_normals"].numpy()
                yw = p_gb[:, 1] - tw
                ok_w = np.isfinite(tw) & (yw >= gv_world - 1.5) & (yw <= gv_world + 5.5) & (nw[:, 1] > 0.62)
                if float(ok_w.mean()) > 0.42:
                    walk_depths_ok += 1
                    if dw < -0.5:
                        inside_walk_ok += 1
            if walk_depths_ok >= 3 and inside_walk_ok >= 2:
                continue

            # 检测墙根正前方是否有去树留下的树坑/草坪地坪缺口（最远探测至 +8.6m 跨越宽幅银杏树冠缺失区）
            p_ap = p_gb.copy()
            p_ap[:, 1] = float(gv_world + 1.4)
            probe_dfs = (0.35, 1.1, 1.9, 2.8, 3.8, 5.0, 6.3, 7.6, 8.8)
            miss_matrix = []
            ok_matrix = []
            for df in probe_dfs:
                rg_f = cast_fn(scene, p_ap + df * n32, dn_s)
                tf, nf = rg_f["t_hit"].numpy(), rg_f["primitive_normals"].numpy()
                yh_f = p_ap[:, 1] - tf
                miss_f = (~np.isfinite(tf)) | (yh_f < gv_world - 1.05)
                ok_f = np.isfinite(tf) & (np.abs(yh_f - gv_world) < 1.45) & (nf[:, 1] > 0.48)
                miss_matrix.append(miss_f)
                ok_matrix.append(ok_f)
            miss_arr = np.vstack(miss_matrix)  # [D, S]
            ok_arr = np.vstack(ok_matrix)
            # 若近中距 (0.35..5.0m) 存在明显地坪空洞，延伸补板直至外侧重新接上稳定真实地坪
            any_inner_miss = miss_arr[:6, :].any(axis=0)
            apron_ext = 0.0
            if float(any_inner_miss.mean()) >= 0.16:
                col_reach = np.zeros(len(u_samples), dtype=np.float64)
                for si in np.flatnonzero(any_inner_miss):
                    last_m = int(np.flatnonzero(miss_arr[:, si])[-1])
                    # 在最远缺失点外侧寻找重连地坪，兜底不超过 8.2m
                    later_ok = np.flatnonzero(ok_arr[min(last_m + 1, len(probe_dfs) - 1):, si])
                    if len(later_ok):
                        r_idx = min(last_m + 1, len(probe_dfs) - 1) + int(later_ok[0])
                        col_reach[si] = probe_dfs[r_idx] + 0.55
                    elif ok_arr[:, si].any():
                        col_reach[si] = min(7.8, probe_dfs[min(last_m, 6)] + 0.65)
                if (col_reach > 0).any():
                    apron_ext = float(min(8.6, np.percentile(col_reach[col_reach > 0], 88)))

            # (1) 主裙楼幕墙正立面（高分辨率同墙 PatchMatch 纹理）
            seg_ctr = center + d_seg * normal
            flip_w = np.dot(np.cross(u_ax, v_ax), normal) < 0
            w_uvm = np.array([[ua, vb_seg], [ub, vb_seg], [ub, vt_seg], [ua, vt_seg]], dtype=np.float64)
            w_xyz = (seg_ctr[None, :] + w_uvm[:, 0:1] * u_ax[None, :] + w_uvm[:, 1:2] * v_ax[None, :]).astype(np.float32)
            w_tri = np.array([[0, 2, 1], [0, 3, 2]] if flip_w else [[0, 1, 2], [0, 2, 3]], dtype=np.int32)
            curtain_patches.append(dict(
                kind="overhang_curtain_wall",
                category=dom_wall_cat,
                center=seg_ctr,
                normal=normal,
                basis=basis,
                fallback_center=center,
                source_faces=fids,
                xyz=w_xyz,
                normals=np.broadcast_to(n32, w_xyz.shape).copy(),
                uv_m=w_uvm,
                faces=w_tri,
            ))
            added_v.append(w_xyz)
            added_f.append(w_tri.astype(np.uint32) + v_offset)
            added_c.append(np.full(len(w_tri), dom_wall_cat, dtype=base_cats.dtype))
            added_ds.append(np.ones(len(w_tri), dtype=bool))
            v_offset += len(w_xyz)

            # (2) 合并“顶部封盖底板 + 深入主墙内侧的左右侧耳墙”为紧凑附件补块，杜绝不同外挑深度交界处漏缝
            d_back = min(-0.95, d_seg - 3.25)
            acc_v, acc_n, acc_uvm, acc_f = [], [], [], []
            av_base = 0

            sof_n = np.array([0.0, -1.0, 0.0], dtype=np.float64)
            s_xyz = np.array([
                center + ua * u_ax + (vt_seg - 0.12) * v_ax + d_back * normal,
                center + ub * u_ax + (vt_seg - 0.12) * v_ax + d_back * normal,
                center + ub * u_ax + (vt_seg - 0.12) * v_ax + (d_seg + 0.04) * normal,
                center + ua * u_ax + (vt_seg - 0.12) * v_ax + (d_seg + 0.04) * normal,
            ], dtype=np.float32)
            flip_s = np.dot(np.cross(u_ax, normal), sof_n) < 0
            s_tri = np.array([[0, 2, 1], [0, 3, 2]] if flip_s else [[0, 1, 2], [0, 2, 3]], dtype=np.int32)
            acc_v.append(s_xyz)
            acc_n.append(np.broadcast_to(sof_n.astype(np.float32), s_xyz.shape).copy())
            acc_uvm.append(np.array([[ua, vt_seg - 0.3], [ub, vt_seg - 0.3], [ub, vt_seg], [ua, vt_seg]], dtype=np.float64))
            acc_f.append(s_tri)
            av_base += 4

            for u_side, s_sign in ((ua, -1.0), (ub, 1.0)):
                cn = s_sign * u_ax
                c_pts = np.array([
                    center + u_side * u_ax + vb_seg * v_ax + d_back * normal,
                    center + u_side * u_ax + vb_seg * v_ax + (d_seg + 0.02) * normal,
                    center + u_side * u_ax + vt_seg * v_ax + (d_seg + 0.02) * normal,
                    center + u_side * u_ax + vt_seg * v_ax + d_back * normal,
                ], dtype=np.float32)
                flip_c = np.dot(np.cross(c_pts[1] - c_pts[0], c_pts[2] - c_pts[0]), cn) < 0
                ctri = (np.array([[0, 2, 1], [0, 3, 2]] if flip_c else [[0, 1, 2], [0, 2, 3]], dtype=np.int32) + av_base)
                acc_v.append(c_pts)
                acc_n.append(np.broadcast_to(cn.astype(np.float32), c_pts.shape).copy())
                acc_uvm.append(np.array([
                    [u_side, vb_seg], [u_side + 0.25, vb_seg], [u_side + 0.25, vt_seg], [u_side, vt_seg]
                ], dtype=np.float64))
                acc_f.append(ctri)
                av_base += 4

            acc_xyz_cat = np.concatenate(acc_v, axis=0)
            acc_tri_cat = np.concatenate(acc_f, axis=0)
            curtain_patches.append(dict(
                kind="curtain_accessory",
                category="concrete",
                center=seg_ctr,
                normal=normal,
                basis=basis,
                fallback_center=center,
                source_faces=fids,
                xyz=acc_xyz_cat,
                normals=np.concatenate(acc_n, axis=0),
                uv_m=np.concatenate(acc_uvm, axis=0),
                faces=acc_tri_cat,
            ))
            added_v.append(acc_xyz_cat)
            added_f.append(acc_tri_cat.astype(np.uint32) + v_offset)
            added_c.append(np.full(len(acc_tri_cat), "concrete", dtype=base_cats.dtype))
            added_ds.append(np.ones(len(acc_tri_cat), dtype=bool))
            v_offset += len(acc_xyz_cat)

            # (3) 独立水平地坪/草坪修补板：单独正射采样周围水平草地或硬质铺装纹理，无缝消除去树黑洞
            if apron_ext > 0.0:
                up_n = np.array([0.0, 1.0, 0.0], dtype=np.float64)
                ap_basis = np.column_stack([u_ax, normal])
                ap_ctr = center + (vb_seg + 0.22) * v_ax
                d0_ap, d1_ap = d_seg - 0.45, d_seg + apron_ext
                ap_uvm = np.array([[ua, d0_ap], [ub, d0_ap], [ub, d1_ap], [ua, d1_ap]], dtype=np.float64)
                ap_pts = (
                    ap_ctr[None, :]
                    + ap_uvm[:, 0:1] * u_ax[None, :]
                    + ap_uvm[:, 1:2] * normal[None, :]
                ).astype(np.float32)
                flip_ap = np.dot(np.cross(u_ax, normal), up_n) < 0
                ap_tri = np.array([[0, 2, 1], [0, 3, 2]] if flip_ap else [[0, 1, 2], [0, 2, 3]], dtype=np.int32)
                curtain_patches.append(dict(
                    kind="ground_apron",
                    category="stone",
                    center=ap_ctr,
                    normal=up_n,
                    basis=ap_basis,
                    source_faces=fids,
                    xyz=ap_pts,
                    normals=np.broadcast_to(up_n.astype(np.float32), ap_pts.shape).copy(),
                    uv_m=ap_uvm,
                    faces=ap_tri,
                ))
                added_v.append(ap_pts)
                added_f.append(ap_tri.astype(np.uint32) + v_offset)
                added_c.append(np.full(len(ap_tri), "stone", dtype=base_cats.dtype))
                added_ds.append(np.ones(len(ap_tri), dtype=bool))
                v_offset += len(ap_pts)

    return curtain_patches


# =============================================================================
# 模式 B：三维闭合裂缝环修补（处理跨女儿墙/檐口小折角残余破洞）
# =============================================================================

def triangulate_2d_polygon(poly_2d, np):
    """简单多边形耳切三角化（输入逆时针 2D 顶点）。"""
    n = len(poly_2d)
    if n < 3:
        return None
    keep = list(range(n))
    tris = []

    def cross2(a, b):
        return a[0] * b[1] - a[1] * b[0]

    guard = 0
    while len(keep) > 3 and guard < 4 * n:
        guard += 1
        progressed = False
        m = len(keep)
        for i in range(m):
            ia, ib, ic = keep[i - 1], keep[i], keep[(i + 1) % m]
            p, q, r = poly_2d[ia], poly_2d[ib], poly_2d[ic]
            if cross2(q - p, r - p) <= 1e-8:
                continue
            others = [k for k in keep if k not in (ia, ib, ic)]
            if others:
                z = poly_2d[others]
                e0, e1, e2 = q - p, r - q, p - r
                c0 = e0[0] * (z[:, 1] - p[1]) - e0[1] * (z[:, 0] - p[0])
                c1 = e1[0] * (z[:, 1] - q[1]) - e1[1] * (z[:, 0] - q[0])
                c2 = e2[0] * (z[:, 1] - r[1]) - e2[1] * (z[:, 0] - r[0])
                if np.any((c0 >= -1e-8) & (c1 >= -1e-8) & (c2 >= -1e-8)):
                    continue
            tris.append((ia, ib, ic))
            keep.pop(i)
            progressed = True
            break
        if not progressed:
            return None
    if len(keep) == 3:
        p, q, r = poly_2d[keep[0]], poly_2d[keep[1]], poly_2d[keep[2]]
        if cross2(q - p, r - p) <= 1e-8:
            return None
        tris.append((keep[0], keep[1], keep[2]))
    return np.asarray(tris, dtype=np.int32) if tris else None


def close_residual_cavity_cycles(scene, cast_fn, all_xyz, all_faces, all_cats, orig_face_count, args, np):
    """在模式 A 补面之后重建拓扑，分解捏合点并封堵残余的建筑闭合撕裂孔洞（如北侧高墙檐口破洞）。"""
    raw, weld = np.unique(np.rint(all_xyz * 66.67).astype(np.int64), axis=0, return_inverse=True)  # ~15mm 焊接
    weld = weld.ravel()
    pts = raw.astype(np.float64) / 66.67
    wfaces = weld[all_faces]
    valid_f = (wfaces[:, 0] != wfaces[:, 1]) & (wfaces[:, 1] != wfaces[:, 2]) & (wfaces[:, 0] != wfaces[:, 2])
    fn, _ = triangle_normals(all_xyz, all_faces, np)

    edges, order, starts, lengths = edge_groups(wfaces[valid_f], np)
    valid_map = np.flatnonzero(valid_f)
    b_eids = order[starts[lengths == 1]]
    b_faces = valid_map[b_eids // 3]
    b_edges = edges[b_eids]

    out_map = defaultdict(list)
    for idx, (u, v) in enumerate(b_edges):
        out_map[int(u)].append((int(v), idx))

    used = np.zeros(len(b_edges), dtype=bool)
    cycles = []
    for s_idx in range(len(b_edges)):
        if used[s_idx]:
            continue
        path_e = [s_idx]
        path_v = [int(b_edges[s_idx, 0])]
        used[s_idx] = True
        curr_v = int(b_edges[s_idx, 1])
        curr_e = s_idx
        while len(path_e) <= 220:
            if curr_v in path_v:
                k = path_v.index(curr_v)
                cycles.append(path_e[k:])
                break
            cands = [it for it in out_map.get(curr_v, ()) if not used[it[1]]]
            if not cands:
                break
            if len(cands) == 1:
                nxt_v, nxt_e = cands[0]
            else:
                n0 = fn[b_faces[curr_e]]
                nxt_v, nxt_e = max(cands, key=lambda it: float(np.dot(n0, fn[b_faces[it[1]]])))
            used[nxt_e] = True
            path_v.append(curr_v)
            path_e.append(nxt_e)
            curr_v, curr_e = nxt_v, nxt_e

    patches = []
    for cyc in cycles:
        if not (3 <= len(cyc) <= 160):
            continue
        cyc_arr = np.asarray(cyc, dtype=np.int32)
        inc_f = b_faces[cyc_arr]
        inc_cats = all_cats[inc_f]
        if float(np.isin(inc_cats, list(PATCHABLE_CATS)).mean()) < 0.75:
            continue
        if float(np.isin(inc_cats, list(ORGANIC_CATS | GROUND_ONLY_CATS)).mean()) > 0.15:
            continue

        # 使用真实顶点坐标（取边界边起点）
        orig_vids = all_faces[inc_f, (b_eids[cyc_arr] % 3)]
        p_loop = all_xyz[orig_vids].astype(np.float64)
        span = p_loop.max(axis=0) - p_loop.min(axis=0)
        if np.linalg.norm(span) > 16.0:
            continue
        # 门洞尺度保护
        if span[1] > 3.5 and max(span[0], span[2]) > 2.5 and p_loop[:, 1].min() < 3.0:
            continue

        ctr = p_loop.mean(axis=0)
        cov = (p_loop - ctr).T @ (p_loop - ctr) / len(p_loop)
        evals, evecs = np.linalg.eigh(cov)
        thickness = float(np.sqrt(max(evals[0], 0.0)))
        if thickness > 0.65:
            continue

        # Newell 面积与法向（过滤 < 0.08 m² 的细碎微缝，避免大量微型补丁拖慢纹理合成）
        newell = 0.5 * np.sum(np.cross(p_loop - ctr, np.roll(p_loop - ctr, -1, axis=0)), axis=0)
        area_3d = float(np.linalg.norm(newell))
        if not (0.08 <= area_3d <= min(22.0, args.max_wall_hole_m2)):
            continue

        n_avg = fn[inc_f].mean(axis=0)
        if np.linalg.norm(n_avg) < 0.45:
            continue
        plane_n = evecs[:, 0]
        if float(plane_n @ n_avg) < 0:
            plane_n = -plane_n
        plane_n /= np.linalg.norm(plane_n)

        # 低处水平地面破洞不补，屋顶大天井不补
        if abs(plane_n[1]) > 0.82:
            if ctr[1] < 4.0 or area_3d > args.max_roof_hole_m2:
                continue

        basis = tangent_frame(plane_n, np)
        chart = (p_loop - ctr) @ basis
        signed_2a = float(np.sum(chart[:, 0] * np.roll(chart[:, 1], -1) - chart[:, 1] * np.roll(chart[:, 0], -1)))
        # 内孔边界在朝外平面上为顺时针（signed_2a < 0），反转成逆时针做耳切
        if signed_2a >= -1e-4:
            continue
        rev_chart = chart[::-1]
        rev_pts = p_loop[::-1].astype(np.float32)
        tri = triangulate_2d_polygon(rev_chart, np)
        if tri is None or not len(tri):
            continue

        # 确保绕序法向与 plane_n 同向
        tn, tarea = triangle_normals(rev_pts, tri, np)
        if float(np.sum(tarea * (tn @ plane_n))) < 0:
            tri = tri[:, [0, 2, 1]]

        # 前方遮挡与后方空腔检验
        tri_ctrs = rev_pts[tri].mean(axis=1)
        n32 = plane_n.astype(np.float32)
        r_front = cast_fn(scene, tri_ctrs + 0.75 * n32, np.broadcast_to(-n32, tri_ctrs.shape))
        t_front = r_front["t_hit"].numpy()
        if np.any(t_front < 0.68):
            continue
        is_vert = abs(plane_n[1]) < 0.45
        ih, us = check_hollow_interior(scene, cast_fn, tri_ctrs, plane_n, is_vert, np)
        if float(ih.mean()) < 0.65:
            continue

        real_c = inc_cats[~np.isin(inc_cats, ["none", "repair"] + list(ORGANIC_CATS))]
        dom_cat = Counter(real_c.tolist()).most_common(1)[0][0] if len(real_c) else "concrete"
        # 查找该孔洞周围原始同朝向面片作为纹理源
        orig_inc = inc_f[inc_f < orig_face_count]
        patches.append(dict(
            kind="cavity_rim",
            category=dom_cat,
            center=ctr,
            normal=plane_n,
            basis=basis,
            source_faces=orig_inc,
            xyz=rev_pts,
            normals=np.broadcast_to(n32, rev_pts.shape).copy(),
            uv_m=rev_chart.astype(np.float64),
            faces=tri,
        ))

    return patches


# =============================================================================
# 阶段 3：同立面正射采样 + 多尺度轴向偏置 PatchMatch 纹理合成 + 图集打包
# =============================================================================

def decode_glb_images(doc, body, Image):
    """解码原 GLB 中的所有内嵌贴图供只读采样（写出时仍原样保留原始压缩字节）。"""
    decoded = []
    views = doc.get("bufferViews", [])
    for img_def in doc.get("images", []):
        bv = views[img_def["bufferView"]]
        start = bv.get("byteOffset", 0)
        raw = memoryview(body)[start:start + bv["byteLength"]]
        with Image.open(io.BytesIO(raw)) as im:
            decoded.append(im.convert("RGB").copy())
    # 每个 material 对应的 baseColor 图像数组
    mat_images = []
    textures = doc.get("textures", [])
    for mat in doc.get("materials", []):
        pbr = mat.get("pbrMetallicRoughness", {})
        bct = pbr.get("baseColorTexture")
        if bct is not None and "index" in bct:
            src_idx = textures[bct["index"]]["source"]
            import numpy as np
            mat_images.append(np.asarray(decoded[src_idx], dtype=np.uint8))
        else:
            import numpy as np
            fac = pbr.get("baseColorFactor", [0.75, 0.75, 0.75, 1.0])[:3]
            arr = np.full((16, 16, 3), np.clip(np.asarray(fac) * 255.0, 0, 255).astype(np.uint8))
            mat_images.append(arr)
    return mat_images


def sample_bilinear_rgb(img, uv, np):
    """glTF UV 约定：(0,0) 在左上角，支持 wrap 重复与边界裁剪。"""
    h, w = img.shape[:2]
    u = np.mod(uv[:, 0], 1.0) * w - 0.5
    v = np.mod(uv[:, 1], 1.0) * h - 0.5
    x0 = np.clip(np.floor(u).astype(np.int32), 0, w - 1)
    y0 = np.clip(np.floor(v).astype(np.int32), 0, h - 1)
    x1 = np.clip(x0 + 1, 0, w - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    fx = np.clip(u - x0, 0.0, 1.0)[:, None]
    fy = np.clip(v - y0, 0.0, 1.0)[:, None]
    c00 = img[y0, x0].astype(np.float32)
    c10 = img[y0, x1].astype(np.float32)
    c01 = img[y1, x0].astype(np.float32)
    c11 = img[y1, x1].astype(np.float32)
    return ((c00 * (1.0 - fx) + c10 * fx) * (1.0 - fy) + (c01 * (1.0 - fx) + c11 * fx) * fy)


def rasterize_source_orthophoto(
    xyz, faces, owners, prim_materials, prim_uvs, prim_origins, mat_images,
    cand_faces, center, basis, u0, v0, tex_w, tex_h, texel_m, np
):
    """将同立面已有三角面光栅化到 2D 正射画布 [tex_h, tex_w, 3]（行 0 对应 v_max 即上方，方便视觉一致）。"""
    canvas = np.zeros((tex_h, tex_w, 3), dtype=np.uint8)
    known = np.zeros((tex_h, tex_w), dtype=bool)
    if not len(cand_faces):
        return canvas, known

    tri_xyz = xyz[faces[cand_faces]]  # [M, 3, 3]
    uv_m = (tri_xyz - center[None, None, :]) @ basis  # [M, 3, 2]
    # 像素坐标：px = (u - u0)/texel_m，py = tex_h - (v - v0)/texel_m
    px = (uv_m[:, :, 0] - u0) / texel_m
    py = tex_h - (uv_m[:, :, 1] - v0) / texel_m
    T = np.stack([px, py], axis=-1)

    mn = np.clip(np.floor(T.min(axis=1)).astype(np.int32), 0, [tex_w - 1, tex_h - 1])
    mx = np.clip(np.ceil(T.max(axis=1)).astype(np.int32), 1, [tex_w, tex_h])
    sz = mx - mn
    valid_t = (sz[:, 0] > 0) & (sz[:, 1] > 0) & ((sz[:, 0] * sz[:, 1]) <= 120_000)
    cand_faces = cand_faces[valid_t]
    T, mn, mx, sz = T[valid_t], mn[valid_t], mx[valid_t], sz[valid_t]
    if not len(cand_faces):
        return canvas, known

    # 按所属 primitive 分批采样贴图
    f_owners = owners[cand_faces]
    for p_id in np.unique(f_owners):
        sub_m = f_owners == p_id
        sub_f = cand_faces[sub_m]
        sub_T = T[sub_m]
        sub_mn = mn[sub_m]
        sub_sz = sz[sub_m]
        img = mat_images[prim_materials[p_id]]
        uv_arr = prim_uvs[p_id]
        origin = prim_origins[p_id]

        # 分块矢量化重心坐标光栅化
        order = np.argsort(-(sub_sz[:, 0] * sub_sz[:, 1]))
        i = 0
        M = len(sub_f)
        budget = 1_500_000
        while i < M:
            a0 = max(1, int(sub_sz[order[i], 0] * sub_sz[order[i], 1]))
            step = max(1, budget // a0)
            sel = order[i:i + step]
            i += step
            bw = int(sub_sz[sel, 0].max())
            bh = int(sub_sz[sel, 1].max())
            oy, ox = np.mgrid[0:bh, 0:bw]
            gx = sub_mn[sel, 0, None, None] + ox[None] + 0.5
            gy = sub_mn[sel, 1, None, None] + oy[None] + 0.5
            ta, tb, tc = sub_T[sel, 0], sub_T[sel, 1], sub_T[sel, 2]
            v0_e = tb - ta
            v1_e = tc - ta
            den = v0_e[:, 0] * v1_e[:, 1] - v1_e[:, 0] * v0_e[:, 1]
            ok = np.abs(den) > 1e-8
            den_s = np.where(ok, den, 1.0)[:, None, None]
            dx = gx - ta[:, 0, None, None]
            dy = gy - ta[:, 1, None, None]
            l1 = (dx * v1_e[:, 1, None, None] - v1_e[:, 0, None, None] * dy) / den_s
            l2 = (v0_e[:, 0, None, None] * dy - dx * v0_e[:, 1, None, None]) / den_s
            l0 = 1.0 - l1 - l2
            inside = (
                ok[:, None, None]
                & (l0 >= -1e-4) & (l1 >= -1e-4) & (l2 >= -1e-4)
                & (gx < tex_w) & (gy < tex_h)
            )
            ti, yy, xx = np.nonzero(inside)
            if not len(ti):
                continue
            f_hit = sub_f[sel[ti]]
            local_tri = faces[f_hit] - origin
            uv0 = uv_arr[local_tri[:, 0]]
            uv1 = uv_arr[local_tri[:, 1]]
            uv2 = uv_arr[local_tri[:, 2]]
            w0 = np.clip(l0[ti, yy, xx], 0.0, 1.0)[:, None]
            w1 = np.clip(l1[ti, yy, xx], 0.0, 1.0)[:, None]
            w2 = np.clip(l2[ti, yy, xx], 0.0, 1.0)[:, None]
            uv_interp = w0 * uv0 + w1 * uv1 + w2 * uv2
            rgb = np.clip(sample_bilinear_rgb(img, uv_interp, np), 0, 255).astype(np.uint8)
            px_i = sub_mn[sel[ti], 0] + xx
            py_i = sub_mn[sel[ti], 1] + yy
            canvas[py_i, px_i] = rgb
            known[py_i, px_i] = True

    return canvas, known


def patchmatch_single_scale(img, known_mask, target_mask, init_nnf, iters, patch_r, rng, np, ndimage):
    """单尺度矢量化轴向偏置 PatchMatch（仅在 target_mask 补丁目标区内合成，源块取自全窗口 known_mask）。"""
    H, W = known_mask.shape
    r = patch_r
    if H > 2 * r + 2 and W > 2 * r + 2:
        valid_src = ndimage.binary_erosion(known_mask, structure=np.ones((2 * r + 1, 2 * r + 1), bool), border_value=False)
    else:
        valid_src = known_mask.copy()
    valid_src[:r, :] = False
    valid_src[H - r:, :] = False
    valid_src[:, :r] = False
    valid_src[:, W - r:] = False

    hole = (~known_mask) & target_mask
    if not hole.any():
        nnf = np.zeros((H, W, 2), dtype=np.int32)
        return img.copy(), nnf

    src_ys, src_xs = np.nonzero(valid_src)
    if len(src_ys) < 8:
        dist_idx = ndimage.distance_transform_edt(~known_mask, return_distances=False, return_indices=True)
        out = img.copy()
        out[hole] = img[dist_idx[0][hole], dist_idx[1][hole]]
        nnf = np.stack([dist_idx[0], dist_idx[1]], axis=-1).astype(np.int32)
        return out, nnf

    dist_idx = ndimage.distance_transform_edt(~valid_src, return_distances=False, return_indices=True)
    work = img.copy()
    hy, hx = np.nonzero(hole)

    if init_nnf is not None and init_nnf.shape[:2] == (H, W):
        nnf = init_nnf.copy()
        nnf[:, :, 0] = np.clip(nnf[:, :, 0], r, H - 1 - r)
        nnf[:, :, 1] = np.clip(nnf[:, :, 1], r, W - 1 - r)
        bad = hole & (~valid_src[nnf[:, :, 0], nnf[:, :, 1]])
        if bad.any():
            nnf[bad, 0] = dist_idx[0][bad]
            nnf[bad, 1] = dist_idx[1][bad]
    else:
        nnf = np.stack([dist_idx[0], dist_idx[1]], axis=-1).astype(np.int32)
        # 混合初始化：同行水平延续 + 最近邻同列延续 + 随机源块
        has_row = valid_src.any(axis=1)
        first_col = np.argmax(valid_src, axis=1)
        ok_row = has_row[hy] & (rng.random(len(hy)) < 0.45)
        nnf[hy[ok_row], hx[ok_row], 0] = hy[ok_row]
        nnf[hy[ok_row], hx[ok_row], 1] = first_col[hy[ok_row]]

        rand_m = rng.random(len(hy)) < 0.25
        picks = rng.integers(0, len(src_ys), size=int(rand_m.sum()))
        nnf[hy[rand_m], hx[rand_m], 0] = src_ys[picks]
        nnf[hy[rand_m], hx[rand_m], 1] = src_xs[picks]

    work[hole] = img[nnf[hole, 0], nnf[hole, 1]]
    # 非目标背景孔洞填最近邻源像素，防止目标边缘评估块时读到零值黑边
    bg_empty = (~known_mask) & (~hole)
    if bg_empty.any():
        work[bg_empty] = img[dist_idx[0][bg_empty], dist_idx[1][bg_empty]]

    offsets = [(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1)]
    hy_c = np.clip(hy, r, H - 1 - r)
    hx_c = np.clip(hx, r, W - 1 - r)

    def eval_patch_cost(cand_sy, cand_sx):
        cost = np.zeros(len(hy), dtype=np.float32)
        for dy, dx in offsets:
            diff = work[hy_c + dy, hx_c + dx] - img[cand_sy + dy, cand_sx + dx]
            cost += np.einsum("ij,ij->i", diff, diff)
        dist2 = ((hy_c - cand_sy) ** 2 + (hx_c - cand_sx) ** 2).astype(np.float32)
        cost += 0.15 * dist2
        cost[~valid_src[cand_sy, cand_sx]] = 1e18
        return cost

    best_sy = nnf[hy, hx, 0].copy()
    best_sx = nnf[hy, hx, 1].copy()
    best_cost = eval_patch_cost(best_sy, best_sx)
    total_px = H * W

    for it in range(iters):
        prop_dirs = [(-1, 0), (0, -1), (1, 0), (0, 1)] if it % 2 == 0 else [(1, 0), (0, 1), (-1, 0), (0, -1)]
        for dy_n, dx_n in prop_dirs:
            ny = np.clip(hy + dy_n, 0, H - 1)
            nx = np.clip(hx + dx_n, 0, W - 1)
            csy = np.clip(nnf[ny, nx, 0] - dy_n, r, H - 1 - r)
            csx = np.clip(nnf[ny, nx, 1] - dx_n, r, W - 1 - r)
            c_cost = eval_patch_cost(csy, csx)
            imp = c_cost < best_cost
            if imp.any():
                best_cost[imp] = c_cost[imp]
                best_sy[imp] = csy[imp]
                best_sx[imp] = csx[imp]
                nnf[hy[imp], hx[imp], 0] = csy[imp]
                nnf[hy[imp], hx[imp], 1] = csx[imp]

        cand_list = [
            (src_ys[rng.integers(0, len(src_ys), size=len(hy))], np.clip(hx_c, r, W - 1 - r)),
            (np.clip(hy_c, r, H - 1 - r), src_xs[rng.integers(0, len(src_xs), size=len(hy))]),
        ]
        rad = max(H, W) // 2
        while rad >= 2:
            ry = np.clip(best_sy + rng.integers(-rad, rad + 1, size=len(hy)), r, H - 1 - r)
            rx = np.clip(best_sx + rng.integers(-rad, rad + 1, size=len(hy)), r, W - 1 - r)
            cand_list.append((ry, rx))
            rad //= 3

        for csy, csx in cand_list:
            c_cost = eval_patch_cost(csy, csx)
            imp = c_cost < best_cost
            if imp.any():
                best_cost[imp] = c_cost[imp]
                best_sy[imp] = csy[imp]
                best_sx[imp] = csx[imp]
                nnf[hy[imp], hx[imp], 0] = csy[imp]
                nnf[hy[imp], hx[imp], 1] = csx[imp]

        # C 级 bincount 快速重叠块平均投票（替代慢速 np.add.at）
        flat_all = []
        rgb_all = []
        for dy, dx in offsets:
            ty = np.clip(hy_c + dy, 0, H - 1)
            tx = np.clip(hx_c + dx, 0, W - 1)
            flat_all.append(ty * W + tx)
            rgb_all.append(img[best_sy + dy, best_sx + dx])
        flat_cat = np.concatenate(flat_all)
        rgb_cat = np.concatenate(rgb_all, axis=0)
        wgt = np.bincount(flat_cat, minlength=total_px).astype(np.float32)
        hole_flat = np.flatnonzero(hole.ravel() & (wgt > 0))
        if len(hole_flat):
            r_ch = np.bincount(flat_cat, weights=rgb_cat[:, 0], minlength=total_px)[hole_flat] / wgt[hole_flat]
            g_ch = np.bincount(flat_cat, weights=rgb_cat[:, 1], minlength=total_px)[hole_flat] / wgt[hole_flat]
            b_ch = np.bincount(flat_cat, weights=rgb_cat[:, 2], minlength=total_px)[hole_flat] / wgt[hole_flat]
            work.reshape(-1, 3)[hole_flat] = np.column_stack([r_ch, g_ch, b_ch])
        best_cost = eval_patch_cost(best_sy, best_sx)

    return work, nnf


def build_clean_architectural_base(H, W, ref_rgb, step_m, win_v0, is_skirt, rng, np):
    """当局部共面样本被挑檐阴影或树影污染时，生成同立面真实亮度的自然建筑石材/混凝土微肌理底图（带柔和横向分缝）。"""
    base = np.broadcast_to(np.asarray(ref_rgb, dtype=np.float32)[None, None, :], (H, W, 3)).copy()
    # 双尺度细腻砂浆颗粒噪声（不发花、无大斑块）
    fine = rng.normal(0.0, 2.6, size=(H, W, 1)).astype(np.float32)
    coarse_h, coarse_w = max(4, H // 6), max(4, W // 6)
    coarse_raw = rng.normal(0.0, 3.2, size=(coarse_h, coarse_w)).astype(np.float32)
    gy = np.linspace(0, coarse_h - 1, H)
    gx = np.linspace(0, coarse_w - 1, W)
    y0 = np.floor(gy).astype(np.int32)
    x0 = np.floor(gx).astype(np.int32)
    y1 = np.minimum(y0 + 1, coarse_h - 1)
    x1 = np.minimum(x0 + 1, coarse_w - 1)
    fy = (gy - y0)[:, None]
    fx = (gx - x0)[None, :]
    coarse = (
        (1 - fy) * (1 - fx) * coarse_raw[y0[:, None], x0[None, :]]
        + (1 - fy) * fx * coarse_raw[y0[:, None], x1[None, :]]
        + fy * (1 - fx) * coarse_raw[y1[:, None], x0[None, :]]
        + fy * fx * coarse_raw[y1[:, None], x1[None, :]]
    )[:, :, None]
    tex = base + fine + coarse
    if is_skirt and step_m > 1e-4:
        # 裙楼勒脚建筑横向干挂石材/模板分缝（间距 0.65m，柔和 5% 压暗线，视觉挺拔干净）
        rows_v = win_v0 + (H - 0.5 - np.arange(H)) * step_m
        phase = np.abs(np.mod(rows_v, 0.65) - 0.325)
        seam = (phase < max(0.022, step_m * 0.75)).astype(np.float32)[:, None, None]
        tex *= (1.0 - 0.055 * seam)
    return np.clip(np.rint(tex), 0, 255).astype(np.uint8)


def synthesize_patchmatch_pyramid(
    ortho_rgb, known_mask, target_box, np, cv2, ndimage,
    ref_rgb=None, is_skirt=False, is_ground=False, step_m=0.04, win_v0=0.0
):
    """三层金字塔多尺度 PatchMatch 合成（抗挑檐黑影/电路条纹/树叶黄斑污染）+ 洞口边缘羽化融合。"""
    H, W = known_mask.shape
    rng = np.random.default_rng(20261204)
    tx0, ty0, tx1, ty1 = target_box
    target_mask_full = np.zeros((H, W), dtype=bool)
    pad_t = 6
    target_mask_full[max(0, ty0 - pad_t):min(H, ty1 + pad_t), max(0, tx0 - pad_t):min(W, tx1 + pad_t)] = True

    rgb_f = ortho_rgb.astype(np.float32)
    luma = 0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]
    eroded = ndimage.binary_erosion(known_mask, iterations=2, border_value=False)

    if ref_rgb is None:
        ref_rgb = np.array([188.0, 184.0, 178.0], dtype=np.float32)
    else:
        ref_rgb = np.asarray(ref_rgb, dtype=np.float32)
    ref_luma = float(0.299 * ref_rgb[0] + 0.587 * ref_rgb[1] + 0.114 * ref_rgb[2])

    if is_ground:
        # 水平地坪/草坪补板：仅剔除极暗空洞阴影，保留真实草坪绿意或路面石材色泽
        good_px = known_mask & (luma >= 58.0)
        clean_known = eroded & (luma >= 58.0) if (eroded & (luma >= 58.0)).sum() >= 20 else good_px
        if clean_known.sum() < 12:
            return build_clean_architectural_base(H, W, ref_rgb, step_m, win_v0, False, rng, np)
    else:
        # 建筑墙面/裙楼：严格剔除挑檐下暗黑阴影（如 [43,50,52]）、深黑窗洞条纹及前景银杏树叶黄绿染斑
        foliage_stain = ((rgb_f[:, :, 1] - rgb_f[:, :, 2]) > 22.0) & ((rgb_f[:, :, 0] - rgb_f[:, :, 2]) > 24.0)
        min_wall_luma = max(112.0, ref_luma * 0.68) if is_skirt else max(88.0, ref_luma * 0.54)
        cand_clean = eroded & (~foliage_stain) & (luma >= min_wall_luma)
        if is_skirt:
            # 裙楼勒脚过滤掉二层以上高反差黑白电路装饰条纹与暗窗框，保持石材/混凝土基座纯净匀整
            cand_clean &= (np.abs(luma - ref_luma) <= 34.0) & (np.max(rgb_f, axis=2) - np.min(rgb_f, axis=2) <= 32.0)

        # 检查经过腐蚀后是否仍有充足的 5x5 内部源块可供 PatchMatch 采样（防止退化回黑边最近邻复制！）
        inner_check = ndimage.binary_erosion(cand_clean, structure=np.ones((5, 5), bool), border_value=False)
        if inner_check.sum() >= 36:
            clean_known = cand_clean
        else:
            # 局部共面样本不足或全为挑檐暗影（如右侧二维码正下方暗槽）：直接采用同立面受光建筑石材微肌理合成！
            proc_base = build_clean_architectural_base(H, W, ref_rgb, step_m, win_v0, is_skirt, rng, np)
            valid_blend = known_mask & (~foliage_stain) & (luma >= min_wall_luma)
            if valid_blend.any():
                dist_v = ndimage.distance_transform_edt(valid_blend)
                al = np.clip(dist_v / 3.0, 0.0, 1.0)[:, :, None]
                mixed = rgb_f * al + proc_base.astype(np.float32) * (1.0 - al)
                return np.clip(np.rint(np.where(valid_blend[:, :, None], mixed, proc_base)), 0, 255).astype(np.uint8)
            return proc_base

    img_f = rgb_f.copy()
    # 将被剔除的阴影/污斑已知像素预替换为干净参考底色，防止边缘评估与羽化融合时渗入黑边
    contaminated_known = known_mask & (~clean_known)
    if contaminated_known.any():
        proc_fill = build_clean_architectural_base(H, W, ref_rgb, step_m, win_v0, is_skirt, rng, np)
        img_f[contaminated_known] = proc_fill[contaminated_known].astype(np.float32)

    scales = []
    for div in (4, 2, 1):
        sh, sw = max(12, H // div), max(12, W // div)
        if div == 1:
            sh, sw = H, W
        if not scales or (sh, sw) != scales[-1][1:]:
            scales.append((div, sh, sw))

    nnf = None
    synth_cur = None
    for idx_s, (div, sh, sw) in enumerate(scales):
        if (sh, sw) == (H, W):
            s_img = img_f.copy()
            s_known = clean_known.copy()
            s_target = target_mask_full.copy()
        else:
            w_f = clean_known.astype(np.float32)
            premult = img_f * w_f[:, :, None]
            pm_small = cv2.resize(premult, (sw, sh), interpolation=cv2.INTER_AREA)
            w_small = cv2.resize(w_f, (sw, sh), interpolation=cv2.INTER_AREA)
            s_known = w_small > 0.55
            s_target = cv2.resize(target_mask_full.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
            s_img = np.zeros((sh, sw, 3), dtype=np.float32)
            nz = w_small > 1e-4
            s_img[nz] = pm_small[nz] / w_small[nz, None]

        if nnf is not None:
            prev_h, prev_w = nnf.shape[:2]
            up_y = cv2.resize(nnf[:, :, 0].astype(np.float32) * (sh / prev_h), (sw, sh), interpolation=cv2.INTER_NEAREST)
            up_x = cv2.resize(nnf[:, :, 1].astype(np.float32) * (sw / prev_w), (sw, sh), interpolation=cv2.INTER_NEAREST)
            nnf = np.stack([np.rint(up_y).astype(np.int32), np.rint(up_x).astype(np.int32)], axis=-1)
            if synth_cur is not None:
                up_rgb = cv2.resize(synth_cur, (sw, sh), interpolation=cv2.INTER_LINEAR)
                s_img[(~s_known) & s_target] = up_rgb[(~s_known) & s_target]

        iters = 4 if idx_s == 0 else (3 if idx_s == 1 else 2)
        pr = 2 if min(sh, sw) >= 24 else 1
        synth_cur, nnf = patchmatch_single_scale(s_img, s_known, s_target, nnf, iters, pr, rng, np, ndimage)

    out = synth_cur.copy()
    dist_to_hole = ndimage.distance_transform_edt(clean_known)
    alpha = np.clip(dist_to_hole / 3.0, 0.0, 1.0)[:, :, None]
    blended = img_f * alpha + out * (1.0 - alpha)
    result = np.where(clean_known[:, :, None], blended, out)
    return np.clip(np.rint(result), 0, 255).astype(np.uint8)


def pack_repair_atlases(patch_textures, pad, max_atlas_size, np):
    """Shelf 矩形装箱算法：将所有修补块的合成贴图（带 pad 像素延展防 mipmap 渗色）打包进紧凑的 2048 图集。"""
    if not patch_textures:
        return [], []
    items = [(idx, tex.shape[1] + 2 * pad, tex.shape[0] + 2 * pad, tex) for idx, tex in enumerate(patch_textures)]
    items.sort(key=lambda x: -x[2])  # 按高度降序装箱

    atlases = []
    placements = [None] * len(patch_textures)

    cur_atlas = np.full((max_atlas_size, max_atlas_size, 3), 185, dtype=np.uint8)
    shelf_x, shelf_y, shelf_h = 0, 0, 0
    used_max_y = 0

    for orig_idx, bw, bh, tex in items:
        th, tw = tex.shape[:2]
        if bw > max_atlas_size or bh > max_atlas_size:
            raise ValueError(f"单个修补贴图超出图集上限: {tw}x{th}")
        if shelf_x + bw > max_atlas_size:
            shelf_y += shelf_h
            shelf_x = 0
            shelf_h = 0
        if shelf_y + bh > max_atlas_size:
            atlases.append(cur_atlas[:max(64, int(2 ** np.ceil(np.log2(max(used_max_y, 64))))), :, :].copy())
            cur_atlas = np.full((max_atlas_size, max_atlas_size, 3), 185, dtype=np.uint8)
            shelf_x, shelf_y, shelf_h, used_max_y = 0, 0, 0, 0

        padded = np.pad(tex, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
        cur_atlas[shelf_y:shelf_y + bh, shelf_x:shelf_x + bw] = padded
        placements[orig_idx] = (len(atlases), shelf_x + pad, shelf_y + pad, tw, th)
        shelf_x += bw
        shelf_h = max(shelf_h, bh)
        used_max_y = max(used_max_y, shelf_y + bh)

    final_h = max(64, min(max_atlas_size, int(2 ** np.ceil(np.log2(max(used_max_y, 64))))))
    atlases.append(cur_atlas[:final_h, :, :].copy())
    return atlases, placements


def synthesize_textures_for_patches(
    patches, xyz, faces, fn, owners, prims, doc, body, texel_m, np, cv2, ndimage, Image, cKDTree
):
    """为每个修补块采样同立面正射纹理并执行多尺度 PatchMatch 合成，返回打包图集与逐块 UV。"""
    if not patches:
        return [], []
    mat_images = decode_glb_images(doc, body, Image)
    from repair_building_planes import attribute
    prim_uvs = [attribute(doc, body, p["attributes"]["TEXCOORD_0"]) for p in prims]
    prim_mats = [p["material"] for p in prims]
    # 计算每个 primitive 的全局顶点起始偏移
    prim_origins = []
    seen_pid = {}
    offset = 0
    for p in prims:
        pid = p["attributes"]["POSITION"]
        cnt = doc["accessors"][pid]["count"]
        if pid not in seen_pid:
            seen_pid[pid] = offset
            offset += cnt
        prim_origins.append(seen_pid[pid])

    centers_all = xyz[faces].mean(axis=1)
    cats_all = np.array([material_category(doc["materials"][p["material"]]) for p in prims])[owners]
    ds_all = np.array([bool(doc["materials"][p["material"]].get("doubleSided", False)) for p in prims])[owners]
    non_org_mask = ~np.isin(cats_all, list(ORGANIC_CATS))
    non_org_idx = np.flatnonzero(non_org_mask)
    kdtree = cKDTree(centers_all[non_org_idx])
    # 水平草坪/泥土/铺装全量地面索引（仅供 ground_apron 无缝恢复树坑草地或硬质铺装色泽）
    horiz_gnd_idx = np.flatnonzero(fn[:, 1] > 0.72)
    kdtree_gnd = cKDTree(centers_all[horiz_gnd_idx]) if len(horiz_gnd_idx) else None

    # 预计算全场景受光墙面基准色缓存（采样非玻璃/非植被竖向结构三角面中心 UV，剔除暗影与绿叶染斑）
    wall_clean_mask = non_org_mask & (~np.isin(cats_all, ["glass", "asphalt", "sand"])) & (np.abs(fn[:, 1]) < 0.32)
    wall_clean_idx = np.flatnonzero(wall_clean_mask)
    wall_clean_rgb = np.zeros((len(wall_clean_idx), 3), dtype=np.float32)
    if len(wall_clean_idx):
        for p_id in np.unique(owners[wall_clean_idx]):
            sub_m = owners[wall_clean_idx] == p_id
            f_sub = wall_clean_idx[sub_m]
            uv_c = prim_uvs[p_id][faces[f_sub] - prim_origins[p_id]].mean(axis=1)
            wall_clean_rgb[sub_m] = sample_bilinear_rgb(mat_images[prim_mats[p_id]], uv_c, np)
    kdtree_wall_pal = cKDTree(centers_all[wall_clean_idx]) if len(wall_clean_idx) else None

    patch_imgs = []
    patch_uvs = []

    for p in patches:
        ctr = p["center"]
        nrm = p["normal"]
        basis = p["basis"]
        uv_m = p["uv_m"]
        u_min_p, v_min_p = uv_m.min(axis=0)
        u_max_p, v_max_p = uv_m.max(axis=0)
        kind = p.get("kind", "planar_grid")
        is_ground = (kind == "ground_apron")
        is_skirt = kind in ("overhang_curtain_wall", "recessed_skirt_wall", "curtain_accessory", "recessed_skirt_soffit") or (
            kind == "planar_grid" and abs(nrm[1]) < 0.25 and p["category"] != "glass" and float(p["xyz"][:, 1].max()) < -3.5
        )

        # 在同平面周围扩展上下文窗口以获取充足同墙样本（裙楼限制向上跨度避免拉入二层以上黑白装饰条纹与黑窗洞）
        win_u0 = u_min_p - 3.2
        win_u1 = u_max_p + 3.2
        win_v0 = v_min_p - (3.2 if is_ground else 2.5)
        win_v1 = v_max_p + (3.2 if is_ground else (2.2 if is_skirt else 4.8))

        span_u = max(0.5, win_u1 - win_u0)
        span_v = max(0.5, win_v1 - win_v0)
        is_minor = kind in ("recessed_skirt_soffit", "curtain_accessory", "cavity_rim")
        max_canvas_px = 88.0 if is_minor else (150.0 if is_ground else 220.0)
        step_m = max(texel_m, max(span_u, span_v) / max_canvas_px)
        tex_w = max(20, int(np.ceil(span_u / step_m)))
        tex_h = max(20, int(np.ceil(span_v / step_m)))

        mid_uv = np.array([0.5 * (win_u0 + win_u1), 0.5 * (win_v0 + win_v1)])
        mid_xyz = ctr + mid_uv[0] * basis[:, 0] + mid_uv[1] * basis[:, 1]
        search_r = float(0.5 * np.hypot(span_u, span_v) + 4.8)

        # 提取同朝向邻近受光建筑立面真实底色 ref_rgb（彻底杜绝挑檐暗槽退化为 [43,50,52] 黑墙）
        ref_rgb = np.array([188.0, 184.0, 178.0], dtype=np.float32)
        if not is_ground and kdtree_wall_pal is not None:
            pal_hits = kdtree_wall_pal.query_ball_point(mid_xyz, r=max(14.0, search_r + 5.0))
            if pal_hits:
                pal_i = np.asarray(pal_hits, dtype=np.int32)
                pal_f = wall_clean_idx[pal_i]
                same_dir = (fn[pal_f] @ nrm) > 0.72 if abs(nrm[1]) < 0.4 else np.ones(len(pal_f), dtype=bool)
                rgbs_p = wall_clean_rgb[pal_i[same_dir]]
                if len(rgbs_p) >= 6:
                    lum_p = 0.299 * rgbs_p[:, 0] + 0.587 * rgbs_p[:, 1] + 0.114 * rgbs_p[:, 2]
                    no_leaf = ~(((rgbs_p[:, 1] - rgbs_p[:, 2]) > 20.0) & ((rgbs_p[:, 0] - rgbs_p[:, 2]) > 22.0))
                    sunlit = (lum_p >= 128.0) & (lum_p <= 232.0) & no_leaf
                    if sunlit.sum() >= 6:
                        ref_rgb = np.median(rgbs_p[sunlit], axis=0).astype(np.float32)

        fallback_wall_f = np.zeros(0, dtype=np.int32)
        if is_ground and kdtree_gnd is not None:
            near_g = kdtree_gnd.query_ball_point(mid_xyz, r=search_r + 2.5)
            cand_g = horiz_gnd_idx[np.asarray(near_g, dtype=np.int32)] if near_g else np.zeros(0, np.int32)
            if len(cand_g):
                pdist_g = np.abs(centers_all[cand_g, 1] - ctr[1])
                cand_f = cand_g[pdist_g <= 1.25]
            else:
                cand_f = np.zeros(0, np.int32)
        else:
            near_sub = kdtree.query_ball_point(mid_xyz, r=search_r)
            cand_f = non_org_idx[np.asarray(near_sub, dtype=np.int32)] if near_sub else np.zeros(0, np.int32)
            if len(cand_f):
                raw_ndot = fn[cand_f] @ nrm
                ndot = np.where(ds_all[cand_f], np.abs(raw_ndot), raw_ndot)
                pdist = np.abs((centers_all[cand_f] - ctr) @ nrm)
                no_down_shadow = fn[cand_f, 1] >= -0.28
                coplanar = cand_f[(ndot > 0.65) & (pdist <= 0.65) & no_down_shadow]
                if is_skirt:
                    coplanar = coplanar[cats_all[coplanar] != "glass"]
                if len(coplanar) < 20 and "fallback_center" in p:
                    fb_ctr = p["fallback_center"]
                    pdist_fb = np.abs((centers_all[cand_f] - fb_ctr) @ nrm)
                    coplanar_fb = cand_f[(ndot > 0.70) & ((pdist <= 0.65) | (pdist_fb <= 0.65)) & no_down_shadow]
                    if is_skirt:
                        coplanar_fb = coplanar_fb[cats_all[coplanar_fb] != "glass"]
                    if len(coplanar_fb) > len(coplanar):
                        coplanar = coplanar_fb
                if abs(nrm[1]) < 0.25:
                    fallback_wall_f = cand_f[
                        (ndot > 0.80) & (pdist > 0.65) & (pdist <= 3.35) & (cats_all[cand_f] != "glass") & no_down_shadow
                    ]
                if len(coplanar) < 12 and not is_skirt:
                    coplanar = cand_f[(ndot > 0.30) & (pdist <= 2.40) & no_down_shadow]
                cand_f = coplanar

        ortho_rgb, known_mask = rasterize_source_orthophoto(
            xyz, faces, owners, prim_mats, prim_uvs, prim_origins, mat_images,
            cand_f, ctr, basis, win_u0, win_v0, tex_w, tex_h, step_m, np
        )
        if len(fallback_wall_f) >= 12 and float(known_mask.mean()) < 0.30:
            fb_rgb, fb_known = rasterize_source_orthophoto(
                xyz, faces, owners, prim_mats, prim_uvs, prim_origins, mat_images,
                fallback_wall_f, ctr, basis, win_u0, win_v0, tex_w, tex_h, step_m, np
            )
            fill_fb = (~known_mask) & fb_known
            if fill_fb.any():
                ortho_rgb[fill_fb] = fb_rgb[fill_fb]
                known_mask |= fill_fb

        if is_ground and known_mask.any():
            lum_g = 0.299 * ortho_rgb[:, :, 0] + 0.587 * ortho_rgb[:, :, 1] + 0.114 * ortho_rgb[:, :, 2]
            ok_gpx = known_mask & (lum_g >= 58.0)
            if ok_gpx.sum() >= 10:
                ref_rgb = np.median(ortho_rgb[ok_gpx], axis=0).astype(np.float32)

        # 裁剪出补丁自身覆盖的矩形子图范围 [cx0..cx1, cy0..cy1]，仅对该子区执行 PatchMatch
        cx0 = max(0, int(np.floor((u_min_p - win_u0) / step_m)) - 1)
        cx1 = min(tex_w, int(np.ceil((u_max_p - win_u0) / step_m)) + 1)
        cy0 = max(0, int(np.floor(tex_h - (v_max_p - win_v0) / step_m)) - 1)
        cy1 = min(tex_h, int(np.ceil(tex_h - (v_min_p - win_v0) / step_m)) + 1)

        synth_full = synthesize_patchmatch_pyramid(
            ortho_rgb, known_mask, (cx0, cy0, cx1, cy1), np, cv2, ndimage,
            ref_rgb=ref_rgb, is_skirt=is_skirt, is_ground=is_ground, step_m=step_m, win_v0=win_v0
        )
        if cx1 <= cx0 + 1 or cy1 <= cy0 + 1:
            sub_img = synth_full
            sub_u0, sub_u1 = win_u0, win_u0 + tex_w * step_m
            sub_v1, sub_v0 = win_v0 + tex_h * step_m, win_v0
        else:
            sub_img = synth_full[cy0:cy1, cx0:cx1].copy()
            sub_u0 = win_u0 + cx0 * step_m
            sub_u1 = win_u0 + cx1 * step_m
            sub_v1 = win_v0 + (tex_h - cy0) * step_m
            sub_v0 = win_v0 + (tex_h - cy1) * step_m

        patch_imgs.append(sub_img)
        # 局部归一化 [0, 1] UV（u 向右，v 向下符合 glTF 贴图左上角原点约定）
        local_u = np.clip((uv_m[:, 0] - sub_u0) / max(sub_u1 - sub_u0, 1e-6), 0.0, 1.0)
        local_v = np.clip((sub_v1 - uv_m[:, 1]) / max(sub_v1 - sub_v0, 1e-6), 0.0, 1.0)
        patch_uvs.append(np.column_stack([local_u, local_v]))

    atlases, placements = pack_repair_atlases(patch_imgs, pad=4, max_atlas_size=2048, np=np)
    # 将局部 UV 映射到打包图集的全局 UV
    mapped_patches = []
    for p, l_uv, (a_idx, ox, oy, tw, th) in zip(patches, patch_uvs, placements):
        ah, aw = atlases[a_idx].shape[:2]
        gu = (ox + l_uv[:, 0] * tw) / aw
        gv = (oy + l_uv[:, 1] * th) / ah
        p_copy = dict(p)
        p_copy["atlas_idx"] = a_idx
        p_copy["texcoord"] = np.column_stack([gu, gv]).astype(np.float32)
        mapped_patches.append(p_copy)

    return atlases, mapped_patches


# =============================================================================
# 阶段 4：建筑折边顶点拆分硬法向 + 无损 GLB 封装与往返校验
# =============================================================================

def build_crease_split_primitive(
    pos, uv, tri_local, tri_target_normals, tri_areas, crease_deg, np
):
    """在单个结构类 primitive 内按折角阈值 crease_deg 拆分平滑组顶点：
    同平面/平滑邻面共享面积加权法向，跨立面-屋顶/窗框折角自动拆分为独立法向顶点（保持完全相同的坐标与 UV）。"""
    cos_thr = float(np.cos(np.deg2rad(crease_deg)))
    used_v, inv_corners = np.unique(tri_local.ravel(), return_inverse=True)
    nv = len(used_v)
    M = len(tri_local)
    f_of_c = np.repeat(np.arange(M, dtype=np.int32), 3)
    w_c = np.maximum(tri_areas[f_of_c], 1e-10)
    fn_c = tri_target_normals[f_of_c]

    # 矢量化求解全部顶点的面积加权平均法向，并筛选真正需要折边拆分的少数棱角顶点
    acc_n = np.zeros((nv, 3), dtype=np.float64)
    np.add.at(acc_n, inv_corners, fn_c * w_c[:, None])
    nlen = np.linalg.norm(acc_n, axis=1, keepdims=True)
    mean_n = np.where(nlen > 1e-12, acc_n / np.maximum(nlen, 1e-12), np.array([0.0, 1.0, 0.0]))

    corner_dots = np.einsum("ij,ij->i", fn_c, mean_n[inv_corners])
    min_dot = np.full(nv, 2.0, dtype=np.float64)
    np.minimum.at(min_dot, inv_corners, corner_dots)

    crease_mask = min_dot < cos_thr
    if not np.any(crease_mask):
        return (
            pos[used_v].astype(np.float32),
            mean_n.astype(np.float32),
            uv[used_v].astype(np.float32),
            inv_corners.astype(np.uint32).reshape(-1, 3),
        )

    # 绝大多数平滑内点直接保留在 [0..nv-1]，仅对折角顶点追加拆分副本
    extra_pos, extra_nrm, extra_uv = [], [], []
    out_nrm = mean_n.astype(np.float32).copy()
    out_corners = inv_corners.astype(np.uint32).copy()

    order = np.argsort(inv_corners, kind="mergesort")
    sorted_v = inv_corners[order]
    diffs = np.flatnonzero(np.diff(sorted_v)) + 1
    starts = np.r_[0, diffs]
    ends = np.r_[diffs, len(sorted_v)]

    for v_compact in np.flatnonzero(crease_mask):
        c_indices = order[starts[v_compact]:ends[v_compact]]
        fn_sub = fn_c[c_indices]
        fa_sub = w_c[c_indices]
        groups = []
        for c_idx, f_n, f_a in sorted(zip(c_indices.tolist(), fn_sub, fa_sub), key=lambda x: -x[2]):
            placed = False
            for g in groups:
                if float(f_n @ g[0]) >= cos_thr:
                    g[1] = g[1] + f_n * f_a
                    g[0] = g[1] / max(np.linalg.norm(g[1]), 1e-12)
                    g[2].append(c_idx)
                    placed = True
                    break
            if not placed:
                groups.append([f_n.copy(), f_n * f_a, [c_idx]])

        v_orig = used_v[v_compact]
        out_nrm[v_compact] = groups[0][0].astype(np.float32)
        out_corners[groups[0][2]] = v_compact
        for rep_n, _, c_list in groups[1:]:
            nid = nv + len(extra_pos)
            extra_pos.append(pos[v_orig])
            extra_uv.append(uv[v_orig])
            extra_nrm.append(rep_n.astype(np.float32))
            out_corners[c_list] = nid

    if extra_pos:
        final_pos = np.concatenate([pos[used_v].astype(np.float32), np.asarray(extra_pos, dtype=np.float32)], axis=0)
        final_nrm = np.concatenate([out_nrm, np.asarray(extra_nrm, dtype=np.float32)], axis=0)
        final_uv = np.concatenate([uv[used_v].astype(np.float32), np.asarray(extra_uv, dtype=np.float32)], axis=0)
    else:
        final_pos = pos[used_v].astype(np.float32)
        final_nrm = out_nrm
        final_uv = uv[used_v].astype(np.float32)

    return final_pos, final_nrm, final_uv, out_corners.reshape(-1, 3)


def snap_detail_normals(fn_sub, centers_sub, axes, np):
    """对未归入大平面的建筑细部面片（窗框立柱/窗台/檐口），将其法向温和吸附到最近局部建筑正交轴（34° 内）。"""
    # axes 含 [0,1,0] 及各水平主轴 u_i；补充各水平主轴的正交轴 [0,1,0] x u_i 构成完整正交集
    ortho = [np.array([0.0, 1.0, 0.0]), np.array([0.0, -1.0, 0.0])]
    for ax in axes:
        if abs(ax[1]) < 0.2:
            u = np.array([ax[0], 0.0, ax[2]])
            u /= np.linalg.norm(u)
            w = np.array([-u[2], 0.0, u[0]])
            ortho.extend([u, -u, w, -w])
    ortho_arr = np.asarray(ortho, dtype=np.float64)
    dots = fn_sub @ ortho_arr.T
    best_i = dots.argmax(axis=1)
    best_dot = dots[np.arange(len(fn_sub)), best_i]
    out = fn_sub.copy()
    snap_m = best_dot >= np.cos(np.deg2rad(34.0))
    # 85% 正交轴 + 15% 几何面法向，既保持棱线挺拔又保留细微朝向层次
    blended = 0.85 * ortho_arr[best_i[snap_m]] + 0.15 * fn_sub[snap_m]
    blended /= np.maximum(np.linalg.norm(blended, axis=1, keepdims=True), 1e-12)
    out[snap_m] = blended
    return out


def pack_beautified_glb(
    doc, orig_body, prims, records, new_xyz, retain_mask, owners, faces,
    face_has_plane, face_plane_normal, axes, atlases, mapped_patches, out_path,
    crease_deg, np, cv2
):
    from repair_building_planes import attribute, export, make_buffer_view, read_glb

    orig_images = doc.get("images", [])
    orig_payloads = [
        bytes(memoryview(orig_body)[
            doc["bufferViews"][im["bufferView"]].get("byteOffset", 0):
            doc["bufferViews"][im["bufferView"]].get("byteOffset", 0) + doc["bufferViews"][im["bufferView"]]["byteLength"]
        ])
        for im in orig_images
    ]
    orig_hashes = [hashlib.sha256(p).hexdigest() for p in orig_payloads]
    uv_values = [attribute(doc, orig_body, p["attributes"]["TEXCOORD_0"]) for p in prims]
    nrm_values = [attribute(doc, orig_body, ni) for _, ni, _ in records]

    dst = deepcopy(doc)
    dst["accessors"] = []
    dst["bufferViews"] = []
    dst["buffers"] = [dict(byteLength=0)]
    bin_body = bytearray()

    for img_def, payload in zip(dst.get("images", []), orig_payloads):
        img_def["bufferView"] = make_buffer_view(dst, bin_body, payload)

    # 照片烘焙贴图自带环境光影，原 DMS_metal 的 metallicFactor=1.0 会令 PBR 漫反射清零发黑，温和限幅至 0.25（不动贴图字节）
    for m_dst in dst.get("materials", []):
        if material_category(m_dst) in {"metal", "mirror"}:
            pbr_m = m_dst.get("pbrMetallicRoughness", {})
            if pbr_m.get("metallicFactor", 0.0) > 0.30:
                pbr_m["metallicFactor"] = 0.25

    def add_accessor(arr, kind, dtype_str, target_code, with_bounds=False):
        arr = np.ascontiguousarray(arr, dtype=dtype_str)
        ctype = 5126 if dtype_str == "<f4" else 5125
        view = make_buffer_view(dst, bin_body, memoryview(arr).cast("B"), target_code)
        acc = dict(bufferView=view, componentType=ctype, count=len(arr), type=kind)
        if with_bounds:
            acc.update(min=arr.min(axis=0).tolist(), max=arr.max(axis=0).tolist())
        dst["accessors"].append(acc)
        return len(dst["accessors"]) - 1

    # 全局几何面法向与面积（基于拉平后的新顶点）
    fn_new, areas_new = triangle_normals(new_xyz, faces, np)

    out_primitives = []
    total_faces_out = 0
    split_vertices_added = 0

    for i, (p, (_, _, span), old_nrm, old_uv) in enumerate(zip(prims, records, nrm_values, uv_values)):
        f_mask = retain_mask & (owners == i)
        if not f_mask.any():
            continue
        f_global = np.flatnonzero(f_mask)
        tri_local = faces[f_global] - span.start
        cat = material_category(doc["materials"][p["material"]])

        if cat in ORGANIC_CATS or cat in GROUND_ONLY_CATS:
            # 植被/水体/自然土壤/沥青保持原始平滑法向与顶点拓扑
            used, inv = np.unique(tri_local, return_inverse=True)
            pos_p = new_xyz[span][used]
            nrm_p = old_nrm[used].copy()
            nrm_p /= np.maximum(np.linalg.norm(nrm_p, axis=1, keepdims=True), 1e-12)
            uv_p = old_uv[used]
            idx_p = inv.reshape(-1, 3)
        else:
            # 建筑结构材质：大平面直接采用 100% 拟合平面法向（硬折边消除枕状波浪）；
            # 窗框凹槽等未归属细部柔和混合原平滑法向，避免碎三角出现生硬折面棱感
            target_fn = fn_new[f_global].copy()
            on_pl = face_has_plane[f_global]
            if on_pl.any():
                target_fn[on_pl] = face_plane_normal[f_global[on_pl]]
            rem = ~on_pl
            if rem.any():
                centers_rem = new_xyz[faces[f_global[rem]]].mean(axis=1)
                snapped_fn = snap_detail_normals(target_fn[rem], centers_rem, axes, np)
                rem_local_tri = tri_local[rem]
                avg_old = old_nrm[rem_local_tri].mean(axis=1)
                avg_old /= np.maximum(np.linalg.norm(avg_old, axis=1, keepdims=True), 1e-12)
                flip_sign = np.where(np.einsum("ij,ij->i", avg_old, snapped_fn) < 0, -1.0, 1.0)[:, None]
                soft_fn = 0.82 * snapped_fn + 0.18 * (avg_old * flip_sign)
                soft_fn /= np.maximum(np.linalg.norm(soft_fn, axis=1, keepdims=True), 1e-12)
                target_fn[rem] = soft_fn

            used_before = len(np.unique(tri_local))
            pos_p, nrm_p, uv_p, idx_p = build_crease_split_primitive(
                new_xyz[span], old_uv, tri_local, target_fn, areas_new[f_global], crease_deg, np
            )
            split_vertices_added += max(0, len(pos_p) - used_before)

        out_primitives.append(dict(
            mode=4,
            material=p["material"],
            attributes=dict(
                POSITION=add_accessor(pos_p, "VEC3", "<f4", 34962, True),
                NORMAL=add_accessor(nrm_p, "VEC3", "<f4", 34962),
                TEXCOORD_0=add_accessor(uv_p, "VEC2", "<f4", 34962),
            ),
            indices=add_accessor(idx_p.ravel(), "SCALAR", "<u4", 34963),
        ))
        total_faces_out += len(idx_p)

    # 写入修补图集与新增修补网格（按 (atlas_idx, category) 合并为少量整洁 primitive）
    tax_map = material_taxonomy_info(doc)
    atlas_tex_indices = []
    for a_idx, atlas_rgb in enumerate(atlases):
        ok, png_buf = cv2.imencode(".png", atlas_rgb[:, :, ::-1])
        if not ok:
            raise RuntimeError("修补图集 PNG 编码失败")
        bv_idx = make_buffer_view(dst, bin_body, png_buf.tobytes())
        dst.setdefault("images", []).append(dict(
            bufferView=bv_idx, mimeType="image/png", name=f"Beautify_PatchMatch_Atlas_{a_idx}"
        ))
        dst.setdefault("textures", []).append(dict(source=len(dst["images"]) - 1))
        atlas_tex_indices.append(len(dst["textures"]) - 1)

    grouped_patches = defaultdict(list)
    for mp in mapped_patches:
        grouped_patches[(mp["atlas_idx"], mp["category"])].append(mp)

    for (a_idx, cat), plist in sorted(grouped_patches.items()):
        v_list, n_list, uv_list, f_list = [], [], [], []
        v_off = 0
        for item in plist:
            v_list.append(item["xyz"])
            n_list.append(item["normals"])
            uv_list.append(item["texcoord"])
            f_list.append(item["faces"] + v_off)
            v_off += len(item["xyz"])
        pos_m = np.concatenate(v_list, axis=0)
        nrm_m = np.concatenate(n_list, axis=0)
        uv_m = np.concatenate(uv_list, axis=0)
        idx_m = np.concatenate(f_list, axis=0)

        rough, metal = DEFAULT_PBR.get(cat, DEFAULT_PBR["default"])
        extras = dict(geometry_repair="planar_patchmatch_v1")
        if cat in tax_map:
            src_name, tax_id = tax_map[cat]
            extras["dms"] = dict(source=src_name, taxonomy_id=tax_id, category=cat)
        elif tax_map:
            extras["dms"] = dict(source="Apple DMS46", taxonomy_id=0, category="none")

        dst.setdefault("materials", []).append(dict(
            name=f"Repair_DMS_{cat}_a{a_idx}",
            doubleSided=True,
            pbrMetallicRoughness=dict(
                baseColorTexture=dict(index=atlas_tex_indices[a_idx]),
                metallicFactor=float(metal),
                roughnessFactor=float(rough),
            ),
            extras=extras,
        ))
        mat_idx = len(dst["materials"]) - 1
        out_primitives.append(dict(
            mode=4,
            material=mat_idx,
            attributes=dict(
                POSITION=add_accessor(pos_m, "VEC3", "<f4", 34962, True),
                NORMAL=add_accessor(nrm_m, "VEC3", "<f4", 34962),
                TEXCOORD_0=add_accessor(uv_m, "VEC2", "<f4", 34962),
            ),
            indices=add_accessor(idx_m.ravel(), "SCALAR", "<u4", 34963),
        ))
        total_faces_out += len(idx_m)

    dst["meshes"] = [dict(name="Beautified_Campus", primitives=out_primitives)]
    dst["nodes"] = [dict(name="Beautified_Campus", mesh=0)]
    dst["scenes"][0]["nodes"] = [0]
    dst["scene"] = 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    export(dst, bin_body, out_path)

    # 严格往返校验：原始贴图字节 SHA-256、地理元数据、面数、有限数值
    chk_doc, chk_bin = read_glb(out_path)
    assert chk_doc["asset"] == doc["asset"], "asset 地理配准元数据发生改变"
    for i, expected_hash in enumerate(orig_hashes):
        bv = chk_doc["bufferViews"][chk_doc["images"][i]["bufferView"]]
        start = bv.get("byteOffset", 0)
        actual_hash = hashlib.sha256(memoryview(chk_bin)[start:start + bv["byteLength"]]).hexdigest()
        assert actual_hash == expected_hash, f"原始内嵌贴图 {i} 字节校验不一致"
    counted_faces = sum(chk_doc["accessors"][pr["indices"]]["count"] // 3 for pr in chk_doc["meshes"][0]["primitives"])
    assert counted_faces == total_faces_out, "输出三角面数校验不一致"
    return total_faces_out, split_vertices_added


# =============================================================================
# 主流程与合成自检
# =============================================================================

def run_beautify(args):
    import cv2
    import numpy as np
    import open3d as o3d
    from PIL import Image
    from scipy import ndimage
    from scipy.ndimage import gaussian_filter1d
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    from repair_building_planes import attribute, cast, leaf_primitives, mesh_arrays, ray_scene, read_glb

    t0 = time.time()
    doc, body = read_glb(args.mesh)
    if doc.get("extensionsUsed") or any(set(p["attributes"]) != {"POSITION", "NORMAL", "TEXCOORD_0"} for p in leaf_primitives(doc)):
        raise ValueError("仅支持含 POSITION / NORMAL / TEXCOORD_0 的标准内嵌纹理 GLB")
    if any("bufferView" not in im or "uri" in im for im in doc.get("images", [])):
        raise ValueError("所有贴图必须内嵌于 GLB bufferView")

    prims = leaf_primitives(doc)
    xyz, faces, records = mesh_arrays(doc, body, prims)
    owners = np.concatenate([
        np.full(doc["accessors"][p["indices"]]["count"] // 3, i, dtype=np.int32)
        for i, p in enumerate(prims)
    ])
    cats = np.asarray([material_category(doc["materials"][p["material"]]) for p in prims])[owners]

    # 1. 焊接拓扑、去退化面与孤立微小碎片
    raw, weld = np.unique(np.rint(xyz * 500.0).astype(np.int64), axis=0, return_inverse=True)
    weld = weld.ravel()
    pts = raw.astype(np.float64) / 500.0
    wfaces = weld[faces]
    normals, areas = triangle_normals(xyz, faces, np)
    degenerate = (areas < 1e-10) | (wfaces[:, 0] == wfaces[:, 1]) | (wfaces[:, 1] == wfaces[:, 2]) | (wfaces[:, 0] == wfaces[:, 2])
    floaters = detached_faces(
        pts, wfaces, areas, np.isin(cats, ["foliage", "treewood", "repair"]),
        np, coo_matrix, connected_components, cKDTree,
    )
    retain = ~(degenerate | floaters)
    print(f"[1/5] 拓扑清理完成 ({time.time()-t0:.1f}s): 保留 {int(retain.sum())}/{len(faces)} 面，移除浮块 {int(floaters.sum())} 面", flush=True)

    # 2. 区域自适应主方向与平面压平
    eligible = np.isin(cats[retain], list(STRUCTURAL_CATS))
    move, active, axes, local_planes, sub_has_plane, sub_plane_n = fit_and_flatten_planes(
        pts, wfaces[retain], normals[retain], areas[retain], cats[retain], eligible, args, np, gaussian_filter1d
    )
    reverted = protect_triangles(xyz, faces[retain], weld, normals[retain], areas[retain], move, active, np)
    new_xyz = (xyz + move[weld]).astype(np.float32)
    print(f"[2/5] 平面压平完成 ({time.time()-t0:.1f}s): 主方向 {len(axes)} 组，局部平面 {len(local_planes)} 个，拉平焊接顶点 {int(active.sum())} 个", flush=True)

    face_has_plane = np.zeros(len(faces), dtype=bool)
    face_plane_normal = np.zeros_like(normals, dtype=np.float64)
    retain_idx = np.flatnonzero(retain)
    face_has_plane[retain_idx] = sub_has_plane
    face_plane_normal[retain_idx] = sub_plane_n

    # 3. 宏平面合并 + 双模破洞与悬空墙根修补（构建剔除树冠/树干遮挡的结构射线场景，保留土壤/路面地坪与全部建筑面）
    ret_faces = faces[retain]
    ret_cats = cats[retain]
    ret_centers = new_xyz[ret_faces].mean(axis=1)
    _, ret_areas = triangle_normals(new_xyz, ret_faces, np)
    macro_planes = merge_macro_planes(ret_centers, ret_areas, ret_cats, local_planes, np)

    non_tree_ret = ~np.isin(ret_cats, ["foliage", "treewood"])
    scene_structural = ray_scene(new_xyz, ret_faces[non_tree_ret])
    planar_patches = detect_plane_patches(
        scene_structural, cast, new_xyz, ret_faces, ret_cats, macro_planes, args, np, ndimage
    )

    # 模式 A3：对超薄外挑裙楼横梁与树后水平露台下方残余空洞执行三维深度幕墙封根
    prim_ds = np.asarray([bool(doc["materials"][p["material"]].get("doubleSided", False)) for p in prims])
    ret_ds = prim_ds[owners[retain]]
    nt_faces = ret_faces[non_tree_ret]
    nt_cats = ret_cats[non_tree_ret]
    nt_ds = ret_ds[non_tree_ret]
    if planar_patches:
        p_xyz_pre = np.concatenate([new_xyz] + [p["xyz"] for p in planar_patches], axis=0)
        pf_list, pc_list, pds_list = [nt_faces], [nt_cats], [nt_ds]
        vp = len(new_xyz)
        for p in planar_patches:
            pf_list.append(p["faces"].astype(np.uint32) + vp)
            pc_list.append(np.full(len(p["faces"]), p["category"], dtype=ret_cats.dtype))
            pds_list.append(np.ones(len(p["faces"]), dtype=bool))
            vp += len(p["xyz"])
        p_faces_pre = np.concatenate(pf_list, axis=0)
        p_cats_pre = np.concatenate(pc_list, axis=0)
        p_ds_pre = np.concatenate(pds_list, axis=0)
    else:
        p_xyz_pre, p_faces_pre, p_cats_pre, p_ds_pre = new_xyz, nt_faces, nt_cats, nt_ds

    curtain_patches = detect_overhang_fascia_skirts(
        ray_scene, cast, p_xyz_pre, ret_faces, p_faces_pre, p_cats_pre, p_ds_pre, macro_planes, args, np, ndimage
    )
    planar_patches = planar_patches + curtain_patches

    # 将模式 A + A3 修补面并入临时网格后，执行模式 B 残余三维闭合裂缝环修补
    if planar_patches:
        aug_xyz_list = [new_xyz] + [p["xyz"] for p in planar_patches]
        aug_f_list = [ret_faces]
        aug_c_list = [ret_cats]
        v_cur = len(new_xyz)
        for p in planar_patches:
            aug_f_list.append(p["faces"].astype(np.uint32) + v_cur)
            aug_c_list.append(np.full(len(p["faces"]), p["category"], dtype=ret_cats.dtype))
            v_cur += len(p["xyz"])
        aug_xyz = np.concatenate(aug_xyz_list, axis=0)
        aug_faces = np.concatenate(aug_f_list, axis=0)
        aug_cats = np.concatenate(aug_c_list, axis=0)
    else:
        aug_xyz, aug_faces, aug_cats = new_xyz, ret_faces, ret_cats

    non_tree_aug = ~np.isin(aug_cats, ["foliage", "treewood"])
    scene_aug = ray_scene(aug_xyz, aug_faces[non_tree_aug])
    rim_patches = close_residual_cavity_cycles(
        scene_aug, cast, aug_xyz, aug_faces, aug_cats, len(ret_faces), args, np
    )
    all_patches = planar_patches + rim_patches
    print(f"[3/5] 破洞与悬空墙根检测完成 ({time.time()-t0:.1f}s): 宏平面 {len(macro_planes)} 个，正射补块 {len(planar_patches)} 个，折角补环 {len(rim_patches)} 个", flush=True)

    # 4. 同立面正射纹理提取 + 多尺度轴向偏置 PatchMatch 合成
    ret_fn, _ = triangle_normals(new_xyz, faces, np)
    atlases, mapped_patches = synthesize_textures_for_patches(
        all_patches, new_xyz, faces, ret_fn, owners, prims, doc, body,
        args.texel_m, np, cv2, ndimage, Image, cKDTree
    )
    print(f"[4/5] 同墙 PatchMatch 纹理合成完成 ({time.time()-t0:.1f}s): 生成修补图集 {len(atlases)} 张", flush=True)

    # 5. 折边拆分硬法向重算与 GLB 打包验证
    faces_out, crease_splits = pack_beautified_glb(
        doc, body, prims, records, new_xyz, retain, owners, faces,
        face_has_plane, face_plane_normal, axes, atlases, mapped_patches, args.out,
        args.crease_deg, np, cv2
    )
    print(f"[5/5] 折边硬法向封装与无损校验完成 ({time.time()-t0:.1f}s): 输出 {faces_out} 面", flush=True)

    # 统计指标（含法向抖动改善对比）
    old_vn = np.concatenate([attribute(doc, body, ni) for _, ni, _ in records])
    vert_wall_mask = retain & (~np.isin(cats, list(ORGANIC_CATS | GROUND_ONLY_CATS))) & (np.abs(normals[:, 1]) < 0.35)
    old_dots = np.clip(np.einsum("ij,ij->i", np.repeat(normals[vert_wall_mask], 3, axis=0),
                                 old_vn[faces[vert_wall_mask]].reshape(-1, 3)), -1.0, 1.0)
    old_wobble_q = np.quantile(np.rad2deg(np.arccos(old_dots)), [0.5, 0.9, 0.95]).round(3).tolist() if vert_wall_mask.any() else []

    chk_doc, chk_bin = read_glb(args.out)
    chk_prims = leaf_primitives(chk_doc)
    chk_xyz, chk_faces, chk_recs = mesh_arrays(chk_doc, chk_bin, chk_prims)
    chk_vn = np.concatenate([attribute(chk_doc, chk_bin, ni) for _, ni, _ in chk_recs])
    chk_fn, _ = triangle_normals(chk_xyz, chk_faces, np)
    chk_owners = np.concatenate([
        np.full(chk_doc["accessors"][pr["indices"]]["count"] // 3, i, dtype=np.int32)
        for i, pr in enumerate(chk_prims)
    ])
    chk_cats = np.asarray([material_category(chk_doc["materials"][pr["material"]]) for pr in chk_prims])[chk_owners]
    chk_vert = (~np.isin(chk_cats, list(ORGANIC_CATS | GROUND_ONLY_CATS))) & (np.abs(chk_fn[:, 1]) < 0.35)
    new_dots = np.clip(np.einsum("ij,ij->i", np.repeat(chk_fn[chk_vert], 3, axis=0),
                                 chk_vn[chk_faces[chk_vert]].reshape(-1, 3)), -1.0, 1.0)
    new_wobble_q = np.quantile(np.rad2deg(np.arccos(new_dots)), [0.5, 0.9, 0.95]).round(3).tolist() if chk_vert.any() else []

    patch_area_planar = sum(
        float(triangle_normals(p["xyz"], p["faces"], np)[1].sum()) for p in planar_patches
    )
    patch_area_rim = sum(
        float(triangle_normals(p["xyz"], p["faces"], np)[1].sum()) for p in rim_patches
    )
    shifts = np.linalg.norm(move[active], axis=1)

    report = dict(
        input=str(args.mesh.resolve()),
        output=str(args.out.resolve()),
        elapsed_sec=round(time.time() - t0, 2),
        faces_before=int(len(faces)),
        faces_after=int(faces_out),
        degenerate_faces_removed=int(degenerate.sum()),
        floating_faces_removed=int(floaters.sum()),
        detected_axes_count=int(len(axes)),
        local_planes_fitted=int(len(local_planes)),
        macro_building_planes=int(len(macro_planes)),
        flattened_welded_vertices=int(active.sum()),
        unsafe_moves_reverted=int(reverted),
        max_vertex_shift_m=float(shifts.max()) if len(shifts) else 0.0,
        crease_split_vertices_added=int(crease_splits),
        wall_normal_wobble_deg_before_p50_p90_p95=old_wobble_q,
        wall_normal_wobble_deg_after_p50_p90_p95=new_wobble_q,
        planar_grid_patches=int(len(planar_patches)),
        planar_grid_patch_triangles=int(sum(len(p["faces"]) for p in planar_patches)),
        planar_grid_repair_area_m2=round(patch_area_planar, 3),
        residual_rim_patches=int(len(rim_patches)),
        residual_rim_patch_triangles=int(sum(len(p["faces"]) for p in rim_patches)),
        residual_rim_repair_area_m2=round(patch_area_rim, 3),
        total_repaired_area_m2=round(patch_area_planar + patch_area_rim, 3),
        patchmatch_atlases_created=int(len(atlases)),
        atlas_resolutions=[list(a.shape[:2][::-1]) for a in atlases],
        original_textures_and_georef_preserved=True,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return report


def _selfcheck():
    """合成一栋带凹凸墙面、墙中破洞、悬空墙根及顶部天井的微型建筑 GLB，验证压平、补洞、落地、天井保护与 PatchMatch。"""
    import tempfile
    import cv2
    import numpy as np
    from repair_building_planes import export, make_buffer_view, read_glb

    print("[selfcheck] 构造带凹凸墙面 + 立面破洞 + 悬空墙根 + 真实天井的测试建筑 GLB ...")
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        in_glb = td / "synthetic_bumpy.glb"
        out_glb = td / "synthetic_beautified.glb"
        rep_json = td / "report.json"

        # 构造砖块纹理贴图
        tex = np.full((128, 128, 3), [195, 185, 175], dtype=np.uint8)
        tex[::16, :, :] = [130, 120, 115]
        tex[:, ::32, :] = [140, 130, 125]
        _, png = cv2.imencode(".png", tex[:, :, ::-1])

        verts, nrms, uvs, tris = [], [], [], []

        def add_grid_wall(origin, u_vec, v_vec, n_vec, nu, nv, hole_fn=None, bump_amp=0.0):
            rng = np.random.default_rng(7)
            base = len(verts)
            for j in range(nv + 1):
                for i in range(nu + 1):
                    p = origin + (i / nu) * u_vec + (j / nv) * v_vec
                    if bump_amp > 0 and 0 < i < nu and 0 < j < nv:
                        p = p + rng.uniform(-bump_amp, bump_amp) * n_vec
                    # 故意污染顶点法向模拟原模型平滑枕状阴影
                    bad_n = n_vec + np.array([0.0, 0.45 if j > nv // 2 else -0.35, 0.0])
                    bad_n /= np.linalg.norm(bad_n)
                    verts.append(p)
                    nrms.append(bad_n)
                    uvs.append([i / nu, 1.0 - j / nv])
            for j in range(nv):
                for i in range(nu):
                    if hole_fn and hole_fn(i, j):
                        continue
                    a = base + j * (nu + 1) + i
                    b = a + 1
                    c = a + (nu + 1) + 1
                    d = a + (nu + 1)
                    if np.dot(np.cross(u_vec, v_vec), n_vec) < 0:
                        tris.extend([(a, c, b), (a, d, c)])
                    else:
                        tris.extend([(a, b, c), (a, c, d)])

        # 南墙 (z=0, 法向 -Z)：中心挖一个 2m x 2m 破洞，且表面带 ±0.08m 凹凸
        add_grid_wall(
            np.array([0.0, 0.0, 0.0]), np.array([10.0, 0.0, 0.0]), np.array([0.0, 8.0, 0.0]),
            np.array([0.0, 0.0, -1.0]), 20, 16,
            hole_fn=lambda i, j: (7 <= i <= 11 and 6 <= j <= 10), bump_amp=0.08
        )
        # 东墙 (x=10, 法向 +X)：底部 y=0..1.5m 悬空缺失（模拟去树留下的悬空墙根！）
        add_grid_wall(
            np.array([10.0, 1.5, 0.0]), np.array([0.0, 0.0, 10.0]), np.array([0.0, 6.5, 0.0]),
            np.array([1.0, 0.0, 0.0]), 20, 13, bump_amp=0.06
        )
        # 北墙与西墙完整
        add_grid_wall(
            np.array([10.0, 0.0, 10.0]), np.array([-10.0, 0.0, 0.0]), np.array([0.0, 8.0, 0.0]),
            np.array([0.0, 0.0, 1.0]), 20, 16, bump_amp=0.05
        )
        add_grid_wall(
            np.array([0.0, 0.0, 10.0]), np.array([0.0, 0.0, -10.0]), np.array([0.0, 8.0, 0.0]),
            np.array([-1.0, 0.0, 0.0]), 20, 16, bump_amp=0.05
        )
        # 屋顶 (y=8, 法向 +Y)：完美闭合方便验证内部空腔
        add_grid_wall(
            np.array([0.0, 8.0, 0.0]), np.array([10.0, 0.0, 0.0]), np.array([0.0, 0.0, 10.0]),
            np.array([0.0, 1.0, 0.0]), 20, 20, bump_amp=0.04
        )
        # 室外地坪 (y=0, 法向 +Y，仅在建筑外围向四周延展)
        add_grid_wall(
            np.array([10.0, 0.0, -2.0]), np.array([5.0, 0.0, 0.0]), np.array([0.0, 0.0, 14.0]),
            np.array([0.0, 1.0, 0.0]), 10, 14
        )

        V = np.asarray(verts, dtype=np.float32)
        N = np.asarray(nrms, dtype=np.float32)
        U = np.asarray(uvs, dtype=np.float32)
        F = np.asarray(tris, dtype=np.uint32)

        doc = dict(
            asset=dict(version="2.0", extras=dict(test_anchor="ok")),
            scene=0, scenes=[dict(nodes=[0])],
            nodes=[dict(name="TestBldg", mesh=0)],
            meshes=[], buffers=[dict(byteLength=0)],
            bufferViews=[], accessors=[],
            images=[], textures=[], materials=[],
        )
        body = bytearray()
        bv_im = make_buffer_view(doc, body, png.tobytes())
        doc["images"].append(dict(bufferView=bv_im, mimeType="image/png"))
        doc["textures"].append(dict(source=0))
        doc["materials"].append(dict(
            name="DMS_brick_tile_00_00", doubleSided=False,
            pbrMetallicRoughness=dict(baseColorTexture=dict(index=0), metallicFactor=0.0, roughnessFactor=0.88),
            extras=dict(dms=dict(source="Apple DMS46", taxonomy_id=3, category="brick")),
        ))

        def add_acc(arr, kind, typ, tgt, bnd=False):
            arr = np.ascontiguousarray(arr, dtype=typ)
            vw = make_buffer_view(doc, body, memoryview(arr).cast("B"), tgt)
            ac = dict(bufferView=vw, componentType=(5126 if typ == "<f4" else 5125), count=len(arr), type=kind)
            if bnd:
                ac.update(min=arr.min(0).tolist(), max=arr.max(0).tolist())
            doc["accessors"].append(ac)
            return len(doc["accessors"]) - 1

        doc["meshes"].append(dict(name="TestBldg", primitives=[dict(
            mode=4, material=0,
            attributes=dict(
                POSITION=add_acc(V, "VEC3", "<f4", 34962, True),
                NORMAL=add_acc(N, "VEC3", "<f4", 34962),
                TEXCOORD_0=add_acc(U, "VEC2", "<f4", 34962),
            ),
            indices=add_acc(F.ravel(), "SCALAR", "<u4", 34963),
        )]))
        export(doc, body, in_glb)

        ns = argparse.Namespace(
            mesh=in_glb, out=out_glb, report=rep_json,
            max_shift_m=0.22, flatten_band_m=0.26, min_plane_area_m2=4.0,
            grid_pitch_m=0.20, max_wall_hole_m2=25.0, max_roof_hole_m2=10.0,
            max_skirt_height_m=3.5, crease_deg=26.0, texel_m=0.04,
        )
        rep = run_beautify(ns)
        assert rep["wall_normal_wobble_deg_after_p50_p90_p95"][1] < 2.0, f"法向未彻底压平: {rep}"
        assert rep["total_repaired_area_m2"] > 15.0, f"立面破洞与悬空墙根未完整补齐: {rep}"
        assert rep["patchmatch_atlases_created"] >= 1
        assert read_glb(out_glb)[0]["asset"]["extras"]["test_anchor"] == "ok"
        print("[selfcheck] 通过！压平后法向 P90 误差:", rep["wall_normal_wobble_deg_after_p50_p90_p95"][1],
              "°；修补总面积:", rep["total_repaired_area_m2"], "m²")


def main():
    parser = argparse.ArgumentParser(description="建筑带材质 GLB 后处理美化：强平面压平 + 硬法向 + 破洞/悬空墙根修补 + 同墙 PatchMatch 补纹理")
    parser.add_argument("--mesh", type=Path, help="输入米制 Y-up 带纹理 .glb 路径")
    parser.add_argument("--out", type=Path, help="输出美化后 .glb 路径（不可覆盖输入文件）")
    parser.add_argument("--report", type=Path, help="输出美化质量统计 JSON 路径")
    parser.add_argument("--max-shift-m", type=float, default=0.22, help="单顶点平面规整最大法向位移（米）")
    parser.add_argument("--flatten-band-m", type=float, default=0.26, help="纳入平面拉平的最大偏差带宽（米）")
    parser.add_argument("--min-plane-area-m2", type=float, default=3.0, help="局部建筑平面最小支持面积（平方米）")
    parser.add_argument("--grid-pitch-m", type=float, default=0.14, help="立面/屋面正射补洞栅格步长（米）")
    parser.add_argument("--max-wall-hole-m2", type=float, default=32.0, help="立面单个内部破洞最大修补面积（平方米）")
    parser.add_argument("--max-roof-hole-m2", type=float, default=10.0, help="平屋面单个破洞最大修补面积（平方米，保护天井）")
    parser.add_argument("--max-skirt-height-m", type=float, default=6.8, help="悬空墙根向下延伸落地的最大高度差（米，支持高台裙楼并保护连廊/门厅）")
    parser.add_argument("--crease-deg", type=float, default=26.0, help="建筑结构材质硬折边法向拆分角度（度）")
    parser.add_argument("--texel-m", type=float, default=0.03, help="同墙正射 PatchMatch 纹理合成目标纹素分辨率（米/像素）")
    parser.add_argument("--selfcheck", action="store_true", help="运行合成建筑场景端到端自检")
    args = parser.parse_args()

    if args.selfcheck:
        _selfcheck()
        return

    if not args.mesh or not args.out or not args.report:
        parser.error("正式运行需同时指定 --mesh、--out 和 --report")
    if args.mesh.resolve() == args.out.resolve() or args.out.suffix.lower() != ".glb":
        parser.error("输出路径必须是独立的新 .glb 文件，不可覆盖原模型")
    if not (0 < args.max_shift_m <= 0.45 and args.min_plane_area_m2 > 0 and 0.05 <= args.grid_pitch_m <= 0.5):
        parser.error("几何约束参数超出安全范围")

    run_beautify(args)


if __name__ == "__main__":
    main()

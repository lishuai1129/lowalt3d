r"""
refine_glb_glass_materials.py · 基于 Grounding DINO + SAM 多视角投影修正 GLB 建筑玻璃材质并导出材质着色 GLB

针对航拍重建 GLB 中 Apple DMS46 将整面混凝土/铝板立面误标为 glass（蓝墙漫灌）的问题，
利用原始去畸变航拍图像与相机位姿，自动筛选斜拍建筑立面的视角，通过投影裁剪高分辨率立面区域，
运行 Grounding DINO + SAM 提取精准窗户掩码，经 Open3D 多视角深度遮挡射线投票投射到目标 GLB 面片，
再结合竖直立面几何门控与连通域去噪，仅修正目标建筑区域的玻璃/墙体归属（完整保留九教等已有精准区域），
最终导出按材质位置着色的 GLB（保留全部几何顶点、法向及 WGS84/ENU 地理配准元数据）。

用法：
  python scripts/refine_glb_glass_materials.py ^
    --glb outputs/DJI_01_road_patch_edge_clean_20261205/DJI_01_UE_Road_Patched_EdgeClean.glb ^
    --cameras outputs/DJI_01_pgsr_20261201/cameras_dms.json ^
    --images data/DJI_01_recon_20261201/images ^
    --geo-transform outputs/DJI_01_pgsr_20261201/geo_transform.json ^
    --geo-reference outputs/DJI_01_road_patch_edge_clean_20261205/geo_reference.json ^
    --out outputs/DJI_01_road_patch_edge_clean_20261205/DJI_01_UE_Road_Patched_EdgeClean_GlassRefined_Colors.glb

自检：
  python scripts/refine_glb_glass_materials.py --selfcheck
"""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import json
import os
from pathlib import Path
import struct
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

DISPLAY_GROUPS = {
    "vegetation": ("植被", [60, 170, 70]),
    "asphalt": ("沥青", [90, 90, 90]),
    "structure": ("建筑与铺装", [200, 200, 200]),
    "glass": ("玻璃", [80, 160, 230]),
    "metal": ("金属", [230, 180, 60]),
    "earth": ("土壤与木材", [169, 135, 88]),
    "water": ("水面", [70, 154, 165]),
    "other": ("其他已识别材质", [162, 157, 172]),
    "unclassified": ("未分类", [128, 128, 128]),
}

GROUP_BY_CATEGORY = {
    "foliage": "vegetation",
    "asphalt": "asphalt",
    "glass": "glass",
    "metal": "metal",
    "concrete": "structure",
    "stone": "structure",
    "polishedstone": "structure",
    "brick": "structure",
    "paint": "structure",
    "tile": "structure",
    "ceilingtile": "structure",
    "wallpaper": "structure",
    "repair": "structure",
    "soil": "earth",
    "wood": "earth",
    "treewood": "earth",
    "water": "water",
    "none": "unclassified",
}

REASSIGNABLE_BUILDING_CATS = {
    "glass", "concrete", "paint", "tile", "brick", "stone",
    "polishedstone", "ceramic", "metal", "wood", "none", "repair",
}


def srgb_to_linear(v):
    c = v / 255.0
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def material_category(mat_dict):
    dms = mat_dict.get("extras", {}).get("dms", {})
    if isinstance(dms, dict) and "category" in dms:
        return dms["category"]
    name = mat_dict.get("name", "")
    if name.startswith("Repair_"):
        return "concrete"
    for cand in ("concrete", "glass", "metal", "vegetation", "asphalt", "paint", "tile", "brick", "foliage"):
        if f"EM_{cand}" in name or f"DMS_{cand}" in name:
            return "foliage" if cand == "vegetation" else cand
    return "none"


def transform_cameras_to_glb(cams, geo_t, geo_r, np):
    """将 COLMAP 坐标系下的 cameras_dms.json 转换为目标米制 Y-up GLB 坐标系。"""
    scale = float(geo_t["scale"])
    R_geo = np.asarray(geo_t["R"], dtype=np.float64)
    t_geo = np.asarray(geo_t["t"], dtype=np.float64)
    orig_enu = np.asarray(geo_r["origin_enu_m"], dtype=np.float64)
    M_enu_to_gltf = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float64)

    out = []
    for c in cams:
        pos_c = np.asarray(c["position"], dtype=np.float64)
        rot_c = np.asarray(c["rotation"], dtype=np.float64)
        pos_enu = scale * (R_geo @ pos_c) + t_geo
        pos_glb = M_enu_to_gltf @ (pos_enu - orig_enu)
        rot_glb = M_enu_to_gltf @ R_geo @ rot_c
        out.append(dict(
            img_name=c["img_name"],
            width=int(c["width"]),
            height=int(c["height"]),
            fx=float(c["fx"]),
            fy=float(c["fy"]),
            cx=float(c.get("cx", c["width"] * 0.5)),
            cy=float(c.get("cy", c["height"] * 0.5)),
            position=pos_glb,
            rotation=rot_glb,
        ))
    return out


def compute_target_crop_in_camera(cam, bbox_corners, img_w, img_h, np):
    """将目标建筑 3D 包围盒 8 个角点投影至相机图像，返回紧凑 2D 裁剪框 (x0, y0, x1, y1)。"""
    rel = bbox_corners - cam["position"][None, :]
    pts_cam = rel @ cam["rotation"]  # world -> cam
    valid = pts_cam[:, 2] > 1.0
    if valid.sum() < 2:
        return 0, 0, img_w, img_h
    pts_v = pts_cam[valid]
    sx = img_w / cam["width"]
    sy = img_h / cam["height"]
    us = (cam["fx"] * (pts_v[:, 0] / pts_v[:, 2]) + cam["cx"]) * sx
    vs = (cam["fy"] * (pts_v[:, 1] / pts_v[:, 2]) + cam["cy"]) * sy
    pad_x = 0.04 * img_w
    pad_y = 0.04 * img_h
    x0 = max(0, int(np.floor(us.min() - pad_x)))
    y0 = max(0, int(np.floor(vs.min() - pad_y)))
    x1 = min(img_w, int(np.ceil(us.max() + pad_x)))
    y1 = min(img_h, int(np.ceil(vs.max() + pad_y)))
    if (x1 - x0) < 180 or (y1 - y0) < 140:
        return None
    return x0, y0, x1, y1


def detect_windows_tiled_sam(
    pil_img, crop_box, gdino_proc, gdino_model, sam_proc, sam_model,
    prompt, box_thr, text_thr, dev, torch, np
):
    """在建筑立面裁剪框内分块运行 Grounding DINO + SAM，输出整图尺寸的 bool 窗户掩码与框列表。"""
    from detect_windows import gdino_boxes, filter_windows

    W, H = pil_img.size
    full_mask = np.zeros((H, W), dtype=bool)
    all_boxes_global = []

    cx0, cy0, cx1, cy1 = crop_box
    cw, ch = cx1 - cx0, cy1 - cy0

    # 若立面横向跨度较宽 (> 1350px)，切分为 2 个重叠 18% 的子块以保证每个窗格在 DINO 中高分辨率清晰可见
    tiles = []
    if cw > 1350:
        mid = cx0 + cw // 2
        ov = int(0.10 * cw)
        tiles.append((cx0, cy0, min(cx1, mid + ov), cy1))
        tiles.append((max(cx0, mid - ov), cy0, cx1, cy1))
    else:
        tiles.append((cx0, cy0, cx1, cy1))

    for tx0, ty0, tx1, ty1 in tiles:
        tw, th = tx1 - tx0, ty1 - ty0
        sub_pil = pil_img.crop((tx0, ty0, tx1, ty1))
        raw_boxes = gdino_boxes(gdino_proc, gdino_model, sub_pil, prompt, box_thr, text_thr, dev, torch)
        keep = filter_windows(
            raw_boxes, tw, th,
            max_frac=0.085, max_wh=0.22, contain_drop=3,
            min_win_px=max(180, int(0.00025 * tw * th)),
        )
        if not keep:
            continue
        # 使用 SAM 对每个检测窗框精化贴边掩码，并严格限制在窗框内部防止溢出到混凝土墙面
        tile_mask = np.zeros((th, tw), dtype=bool)
        batch = 24
        for s in range(0, len(keep), batch):
            sub_b = keep[s:s + batch]
            bb = [[list(map(float, b)) for b in sub_b]]
            inp = sam_proc(sub_pil, input_boxes=bb, return_tensors="pt").to(dev)
            with torch.no_grad():
                out = sam_model(**inp, multimask_output=False)
            masks = sam_proc.image_processor.post_process_masks(
                out.pred_masks.cpu(), inp["original_sizes"].cpu(), inp["reshaped_input_sizes"].cpu()
            )[0]
            masks_np = masks[:, 0].numpy().astype(bool)
            for bi, (bx0, by0, bx1, by1) in enumerate(sub_b):
                m_i = masks_np[bi]
                box_clip = np.zeros((th, tw), dtype=bool)
                box_clip[by0:by1, bx0:bx1] = True
                m_clipped = m_i & box_clip
                # 若 SAM 掩码过小（< 20% 框面积），温和回退至内缩 10% 的矩形窗心
                box_area = max(1, (bx1 - bx0) * (by1 - by0))
                if m_clipped.sum() < 0.20 * box_area:
                    px = max(1, int(0.08 * (bx1 - bx0)))
                    py = max(1, int(0.08 * (by1 - by0)))
                    if bx1 - px > bx0 + px and by1 - py > by0 + py:
                        tile_mask[by0 + py:by1 - py, bx0 + px:bx1 - px] = True
                else:
                    tile_mask |= m_clipped
                all_boxes_global.append((tx0 + bx0, ty0 + by0, tx0 + bx1, ty0 + by1))
        full_mask[ty0:ty1, tx0:tx1] |= tile_mask

    return full_mask, all_boxes_global


def clean_glass_components(xyz, faces, areas, face_normals, is_glass, target_region, reassignable, min_win_area_m2, np, coo_matrix, connected_components):
    """基于焊接顶点邻接图做三维连通域清洗：剔除 < min_win_area_m2 的碎玻璃噪点，并填补被玻璃完全包围的小洞。"""
    raw, weld = np.unique(np.rint(xyz * 200.0).astype(np.int64), axis=0, return_inverse=True)
    weld = weld.ravel()
    wfaces = weld[faces]

    # 构建共享边三角面邻接图（仅在 target_region 内部清洗，不动九教等其他区域）
    tgt_idx = np.flatnonzero(target_region & reassignable & (np.abs(face_normals[:, 1]) < 0.58))
    if not len(tgt_idx):
        return is_glass

    sub_f = wfaces[tgt_idx]
    edges = np.stack((sub_f, np.roll(sub_f, -1, axis=1)), axis=-1).reshape(-1, 2)
    ordered = np.sort(edges, axis=1)
    f_ids = np.repeat(np.arange(len(tgt_idx), dtype=np.int32), 3)
    order = np.lexsort((ordered[:, 1], ordered[:, 0]))
    s_ord = ordered[order]
    s_fid = f_ids[order]
    same = np.all(s_ord[:-1] == s_ord[1:], axis=1)
    u_f = s_fid[:-1][same]
    v_f = s_fid[1:][same]

    sub_glass = is_glass[tgt_idx].copy()
    M = len(tgt_idx)

    # 1) 剔除面积过小的孤立玻璃碎斑
    g_edge = sub_glass[u_f] & sub_glass[v_f]
    g_graph = coo_matrix(
        (np.ones(g_edge.sum() * 2, dtype=bool), (np.r_[u_f[g_edge], v_f[g_edge]], np.r_[v_f[g_edge], u_f[g_edge]])),
        shape=(M, M),
    ).tocsr()
    n_comp, comp = connected_components(g_graph, directed=False)
    comp_areas = np.bincount(comp, weights=areas[tgt_idx], minlength=n_comp)
    tiny_glass = sub_glass & (comp_areas[comp] < min_win_area_m2)
    sub_glass[tiny_glass] = False

    # 2) 填补被玻璃包围的小面积混凝土孔洞（< 0.18 m² 且邻边 >= 70% 为玻璃）
    ng_edge = (~sub_glass[u_f]) & (~sub_glass[v_f])
    ng_graph = coo_matrix(
        (np.ones(ng_edge.sum() * 2, dtype=bool), (np.r_[u_f[ng_edge], v_f[ng_edge]], np.r_[v_f[ng_edge], u_f[ng_edge]])),
        shape=(M, M),
    ).tocsr()
    n_nc, ncomp = connected_components(ng_graph, directed=False)
    nc_areas = np.bincount(ncomp, weights=areas[tgt_idx], minlength=n_nc)

    # 统计每个非玻璃连通块与玻璃面的跨界边占比
    cross_a = (~sub_glass[u_f]) & sub_glass[v_f]
    cross_b = sub_glass[u_f] & (~sub_glass[v_f])
    b_glass_cnt = np.bincount(ncomp[u_f[cross_a]], minlength=n_nc) + np.bincount(ncomp[v_f[cross_b]], minlength=n_nc)
    # 与非玻璃面邻接的边界（或自身面数）
    c_sizes = np.bincount(ncomp, minlength=n_nc)
    fill_holes = (~sub_glass) & (nc_areas[ncomp] < 0.18) & (b_glass_cnt[ncomp] >= np.maximum(2, c_sizes[ncomp]))
    sub_glass[fill_holes] = True

    out_glass = is_glass.copy()
    out_glass[tgt_idx] = sub_glass
    return out_glass


def converge_scene_materials(xyz, faces, areas, face_normals, cats, target_region, np, coo_matrix, connected_components, cKDTree):
    """全局材质拓扑收敛：
    1) 消除建筑立面、屋顶与地面的 unclassified(none) 及杂类花斑（沿 3D 共享边邻接图向 concrete/asphalt/foliage/soil 收敛，不扩散 glass）；
    2) 剔除立面/高处屋顶的误标 asphalt 噪点与零碎 metal 噪点（回归 concrete）；
    3) 对水平地面上的 asphalt 车行道与 concrete 铺装执行连通域闭运算与面积去噪，使道路与混凝土边界整齐连贯。"""
    nfaces = len(faces)
    out = cats.copy()

    # 焊接顶点并建立全场景共享边邻接表 (u_f, v_f)
    raw, weld = np.unique(np.rint(xyz * 200.0).astype(np.int64), axis=0, return_inverse=True)
    weld = weld.ravel()
    wfaces = weld[faces]
    edges = np.stack((wfaces, np.roll(wfaces, -1, axis=1)), axis=-1).reshape(-1, 2)
    ordered = np.sort(edges, axis=1)
    f_ids = np.repeat(np.arange(nfaces, dtype=np.int32), 3)
    order = np.lexsort((ordered[:, 1], ordered[:, 0]))
    s_ord = ordered[order]
    s_fid = f_ids[order]
    same = np.all(s_ord[:-1] == s_ord[1:], axis=1)
    u_f = s_fid[:-1][same]
    v_f = s_fid[1:][same]
    # 双向边索引
    eu = np.r_[u_f, v_f]
    ev = np.r_[v_f, u_f]

    f_centers = xyz[faces].mean(axis=1)
    is_vert = np.abs(face_normals[:, 1]) < 0.58
    is_horiz = face_normals[:, 1] > 0.62

    # 1. 将建筑立面上的非核心杂类（paper/plastic/fabric/chalkboard 等）与立面/高屋顶误标 asphalt 收敛为 concrete
    misc_cats = {
        "paper", "plastic", "fabric", "chalkboard", "cardboard", "carpet",
        "rubber", "photograph", "clearplastic", "wallpaper", "ceilingtile",
    }
    out[np.isin(out, list(misc_cats))] = "concrete"
    # 沥青仅允许存在于水平路面，立面或高处屋顶上的 asphalt 归回 concrete
    bad_asphalt = (out == "asphalt") & ((~is_horiz) | (f_centers[:, 1] > 1.0))
    out[bad_asphalt] = "concrete"

    # 2. 清理零碎孤立 metal 噪点（< 1.8 m² 的零星黄色金属点回归 concrete，保留真实大片金属屋面/雨棚）
    is_metal = out == "metal"
    if is_metal.any():
        m_edge = is_metal[u_f] & is_metal[v_f]
        m_graph = coo_matrix(
            (np.ones(m_edge.sum() * 2, dtype=bool), (np.r_[u_f[m_edge], v_f[m_edge]], np.r_[v_f[m_edge], u_f[m_edge]])),
            shape=(nfaces, nfaces),
        ).tocsr()
        n_mc, mcomp = connected_components(m_graph, directed=False)
        m_areas = np.bincount(mcomp, weights=areas, minlength=n_mc)
        out[is_metal & (m_areas[mcomp] < 1.8)] = "concrete"

    # 3. 建筑立面与高处屋顶上的 unclassified(none) 直接收敛为 concrete（杜绝楼体大块暗灰花斑）
    bldg_none = (out == "none") & (is_vert | (f_centers[:, 1] > -1.5))
    out[bldg_none] = "concrete"

    # 4. 其余地坪/道路/树丛中的 none 面片，沿 3D 网格拓扑邻接图按面积加权多数投票收敛（禁止 glass 扩散）
    seed_classes = ["concrete", "asphalt", "foliage", "soil", "water", "tile", "paint", "brick", "stone", "metal"]
    cls_to_i = {c: i for i, c in enumerate(seed_classes)}
    # 将 paint/tile/brick/stone 统一映射为 structure 权重组以稳定投票，保留原具体类
    for _ in range(8):
        none_m = out == "none"
        if not none_m.any():
            break
        # 边 eu -> ev：若 eu 为 none 且 ev 为已知非玻璃材质，ev 给 eu 投票
        src_ok = none_m[eu] & (~none_m[ev]) & (out[ev] != "glass")
        if not src_ok.any():
            break
        tgt_faces = eu[src_ok]
        nbr_cats = out[ev[src_ok]]
        nbr_w = areas[ev[src_ok]]
        best_score = np.zeros(nfaces, dtype=np.float64)
        best_cls = np.full(nfaces, -1, dtype=np.int32)
        for ci, cname in enumerate(seed_classes):
            cm = nbr_cats == cname
            if not cm.any():
                continue
            sc = np.bincount(tgt_faces[cm], weights=nbr_w[cm], minlength=nfaces)
            better = sc > best_score
            best_score[better] = sc[better]
            best_cls[better] = ci
        upd = none_m & (best_cls >= 0)
        if not upd.any():
            break
        for ci, cname in enumerate(seed_classes):
            out[upd & (best_cls == ci)] = cname

    # 极少数孤立未连通的残留 none 面片用空间最近邻非玻璃面兜底（彻底清零 unclassified）
    rem_none = out == "none"
    if rem_none.any():
        known_idx = np.flatnonzero((out != "none") & (out != "glass"))
        if len(known_idx):
            _, nn = cKDTree(f_centers[known_idx]).query(f_centers[rem_none], workers=4)
            out[rem_none] = out[known_idx[nn]]
        else:
            out[rem_none] = "concrete"

    # 5. 沥青道路与混凝土铺装的几何/拓扑收敛（仅作用于水平地面 is_horiz 且为 asphalt/concrete/stone/tile/paint）
    struct_gnd = is_horiz & np.isin(out, ["concrete", "paint", "tile", "brick", "stone", "polishedstone"])
    asph_m = is_horiz & (out == "asphalt")
    if asph_m.any():
        # 5a) 剔除孤立小块沥青噪点 (< 3.0 m²) -> concrete
        a_edge = asph_m[u_f] & asph_m[v_f]
        a_graph = coo_matrix(
            (np.ones(a_edge.sum() * 2, dtype=bool), (np.r_[u_f[a_edge], v_f[a_edge]], np.r_[v_f[a_edge], u_f[a_edge]])),
            shape=(nfaces, nfaces),
        ).tocsr()
        n_ac, acomp = connected_components(a_graph, directed=False)
        a_areas = np.bincount(acomp, weights=areas, minlength=n_ac)
        out[asph_m & (a_areas[acomp] < 3.0)] = "concrete"

        # 5b) 对水平道路与广场做 3 轮面积加权平滑，收拢沥青道路内部的混凝土碎斑与毛边
        road_pool = is_horiz & np.isin(out, ["asphalt", "concrete", "paint", "tile", "brick", "stone"])
        for _ in range(3):
            cur_a = out == "asphalt"
            pool_e = road_pool[eu] & road_pool[ev]
            te = eu[pool_e]
            ne = ev[pool_e]
            w_a = np.bincount(te[cur_a[ne]], weights=areas[ne[cur_a[ne]]], minlength=nfaces)
            w_c = np.bincount(te[~cur_a[ne]], weights=areas[ne[~cur_a[ne]]], minlength=nfaces)
            tot = w_a + w_c
            has_n = road_pool & (tot > 0)
            to_a = has_n & (~cur_a) & (w_a > 0.56 * tot)
            to_c = has_n & cur_a & (w_c > 0.62 * tot)
            out[to_a] = "asphalt"
            out[to_c] = "concrete"

        # 5c) 填补被沥青道路完全包围的 < 4.5 m² 混凝土小岛 -> asphalt
        cur_a = out == "asphalt"
        cur_c = is_horiz & np.isin(out, ["concrete", "paint", "tile", "brick", "stone"])
        c_edge = cur_c[u_f] & cur_c[v_f]
        c_graph = coo_matrix(
            (np.ones(c_edge.sum() * 2, dtype=bool), (np.r_[u_f[c_edge], v_f[c_edge]], np.r_[v_f[c_edge], u_f[c_edge]])),
            shape=(nfaces, nfaces),
        ).tocsr()
        n_cc, ccomp = connected_components(c_graph, directed=False)
        c_areas = np.bincount(ccomp, weights=areas, minlength=n_cc)
        # 统计每个小块混凝土外边界中与沥青接壤的比例
        b_all = cur_c[eu] & (~cur_c[ev])
        b_asph = cur_c[eu] & cur_a[ev]
        cnt_all = np.bincount(ccomp[eu[b_all]], minlength=n_cc)
        cnt_asph = np.bincount(ccomp[eu[b_asph]], minlength=n_cc)
        fill_road = cur_c & (c_areas[ccomp] < 4.5) & (cnt_all[ccomp] > 0) & (cnt_asph[ccomp] >= 0.60 * cnt_all[ccomp])
        out[fill_road] = "asphalt"

    # 6. 建筑结构材质统一归并清理：立面上被 paint/tile/brick 夹杂的小碎斑在显示组中均属 structure，保持干净一致
    # 同时对建筑墙面上的孤立极小 foliage 噪点 (< 0.8 m² 且在立面高处) 归回 concrete
    high_veg = (out == "foliage") & is_vert & (f_centers[:, 1] > 0.0)
    if high_veg.any():
        v_edge = high_veg[u_f] & high_veg[v_f]
        v_graph = coo_matrix(
            (np.ones(v_edge.sum() * 2, dtype=bool), (np.r_[u_f[v_edge], v_f[v_edge]], np.r_[v_f[v_edge], u_f[v_edge]])),
            shape=(nfaces, nfaces),
        ).tocsr()
        n_vc, vcomp = connected_components(v_graph, directed=False)
        v_areas = np.bincount(vcomp, weights=areas, minlength=n_vc)
        out[high_veg & (v_areas[vcomp] < 0.8)] = "concrete"

    return out


def export_material_color_glb(src_doc, xyz, normals, faces, new_cats, out_path, np):
    """按更新后的面片类别打包输出纯色材质 GLB（完整保留原几何坐标、法向与 WGS84/ENU 地理锚点）。"""
    from repair_building_planes import export, make_buffer_view

    # 提取原模型 taxonomy_id 映射
    tax_map = {}
    for m in src_doc.get("materials", []):
        dms = m.get("extras", {}).get("dms")
        if isinstance(dms, dict) and "category" in dms and "taxonomy_id" in dms:
            tax_map[dms["category"]] = (dms.get("source", "Apple DMS46"), int(dms["taxonomy_id"]))

    dst = dict(
        asset=deepcopy(src_doc["asset"]),
        scene=0,
        scenes=[dict(nodes=[0])],
        nodes=[dict(name="Refined_Glass_Campus", mesh=0)],
        meshes=[],
        materials=[],
        accessors=[],
        bufferViews=[],
        buffers=[dict(byteLength=0)],
    )
    bin_body = bytearray()

    def add_accessor(arr, kind, dtype_str, target_code, with_bounds=False):
        arr = np.ascontiguousarray(arr, dtype=dtype_str)
        ctype = 5126 if dtype_str == "<f4" else 5125
        view = make_buffer_view(dst, bin_body, memoryview(arr).cast("B"), target_code)
        acc = dict(bufferView=view, componentType=ctype, count=len(arr), type=kind)
        if with_bounds:
            acc.update(min=arr.min(axis=0).tolist(), max=arr.max(axis=0).tolist())
        dst["accessors"].append(acc)
        return len(dst["accessors"]) - 1

    primitives = []
    faces_by_group = Counter()
    faces_by_cat = Counter()

    for cat in sorted(np.unique(new_cats).tolist()):
        f_idx = np.flatnonzero(new_cats == cat)
        if not len(f_idx):
            continue
        sub_tri = faces[f_idx]
        used_v, inv_v = np.unique(sub_tri, return_inverse=True)
        pos_c = xyz[used_v].astype(np.float32)
        nrm_c = normals[used_v].astype(np.float32)
        nlen = np.linalg.norm(nrm_c, axis=1, keepdims=True)
        nrm_c = np.where(nlen > 1e-8, nrm_c / np.maximum(nlen, 1e-8), np.array([0.0, 1.0, 0.0], np.float32))
        idx_c = inv_v.astype(np.uint32).reshape(-1, 3)

        grp = GROUP_BY_CATEGORY.get(cat, "other")
        label, srgb = DISPLAY_GROUPS[grp]
        extras = dict(display_material=dict(group=grp, label=label, srgb=srgb))
        if cat in tax_map:
            src_name, tid = tax_map[cat]
            extras["dms"] = dict(source=src_name, taxonomy_id=tid, category=cat)
        elif cat == "glass":
            extras["dms"] = dict(source="Apple DMS46 + DINO-SAM", taxonomy_id=19, category="glass")
        else:
            extras["dms"] = dict(source="Apple DMS46", taxonomy_id=0, category=cat)

        dst["materials"].append(dict(
            name=f"DMS_{cat}",
            doubleSided=False,
            pbrMetallicRoughness=dict(
                baseColorFactor=[*(srgb_to_linear(c) for c in srgb), 1.0],
                roughnessFactor=0.22 if cat == "glass" else 0.92,
                metallicFactor=0.0,
            ),
            extras=extras,
        ))
        mat_idx = len(dst["materials"]) - 1
        primitives.append(dict(
            mode=4,
            material=mat_idx,
            attributes=dict(
                POSITION=add_accessor(pos_c, "VEC3", "<f4", 34962, True),
                NORMAL=add_accessor(nrm_c, "VEC3", "<f4", 34962),
            ),
            indices=add_accessor(idx_c.ravel(), "SCALAR", "<u4", 34963),
        ))
        faces_by_group[grp] += len(f_idx)
        faces_by_cat[cat] += len(f_idx)

    dst["meshes"] = [dict(name="Refined_Glass_Campus", primitives=primitives)]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    export(dst, bin_body, out_path)
    return faces_by_group, faces_by_cat


def _tile_suffix_from_material(mat_dict):
    """提取原材质名中的贴图块后缀（保留 tile_XX_YY_DJI01 / Road / Repair 等标识）。"""
    name = str(mat_dict.get("name", "tile"))
    if name.startswith("DMS_"):
        parts = name.split("_", 2)
        if len(parts) == 3:
            return parts[2]
    if name.startswith("Repair_DMS_"):
        parts = name.split("_", 3)
        if len(parts) == 4:
            return f"Repair_{parts[3]}"
    return name


def export_textured_refined_glb(src_doc, src_body, prims, owners, xyz, normals, uvs, faces, new_cats, out_path, np):
    """保留原始全部航拍贴图与 UV，按收敛后的新材质重新切分图元并导出带材质槽位的 UE GLB。"""
    from repair_building_planes import export, make_buffer_view

    tax_map = {}
    for m in src_doc.get("materials", []):
        dms = (m.get("extras") or {}).get("dms")
        if isinstance(dms, dict) and dms.get("category"):
            tax_map[str(dms["category"]).lower()] = (
                dms.get("source", "Apple DMS46"),
                int(dms.get("taxonomy_id", 0)),
            )

    dst = dict(
        asset=deepcopy(src_doc["asset"]),
        scene=0,
        scenes=[dict(nodes=[0])],
        nodes=[dict(name=src_doc.get("nodes", [{}])[0].get("name", "Refined_Campus_Textured"), mesh=0)],
        meshes=[],
        materials=[],
        textures=[],
        images=[],
        accessors=[],
        bufferViews=[],
        buffers=[dict(byteLength=0)],
    )
    if src_doc.get("samplers"):
        dst["samplers"] = deepcopy(src_doc["samplers"])
    bin_body = bytearray()

    def add_accessor(arr, kind, dtype_str, target_code, with_bounds=False):
        arr = np.ascontiguousarray(arr, dtype=dtype_str)
        ctype = 5126 if dtype_str == "<f4" else 5125
        view = make_buffer_view(dst, bin_body, memoryview(arr).cast("B"), target_code)
        acc = dict(bufferView=view, componentType=ctype, count=len(arr), type=kind)
        if with_bounds:
            acc.update(min=arr.min(axis=0).tolist(), max=arr.max(axis=0).tolist())
        dst["accessors"].append(acc)
        return len(dst["accessors"]) - 1

    # 按需拷贝原始贴图与图像数据，保持索引紧凑无冗余
    tex_remap = {}
    img_remap = {}
    src_textures = src_doc.get("textures", [])
    src_images = src_doc.get("images", [])
    src_bvs = src_doc.get("bufferViews", [])

    def copy_texture(src_tex_idx):
        if src_tex_idx is None:
            return None
        if src_tex_idx in tex_remap:
            return tex_remap[src_tex_idx]
        t_obj = deepcopy(src_textures[src_tex_idx])
        src_img_idx = t_obj["source"]
        if src_img_idx not in img_remap:
            im = deepcopy(src_images[src_img_idx])
            bv = src_bvs[im["bufferView"]]
            off = int(bv.get("byteOffset", 0))
            length = int(bv["byteLength"])
            new_bv = make_buffer_view(dst, bin_body, src_body[off:off + length])
            im["bufferView"] = new_bv
            dst["images"].append(im)
            img_remap[src_img_idx] = len(dst["images"]) - 1
        t_obj["source"] = img_remap[src_img_idx]
        dst["textures"].append(t_obj)
        tex_remap[src_tex_idx] = len(dst["textures"]) - 1
        return tex_remap[src_tex_idx]

    # 按原 primitive 记录贴图签名：(base_tex_idx, mr_tex_idx, tile_suffix)
    prim_tile_key = []
    for p in prims:
        m = src_doc["materials"][p["material"]]
        pbr = m.get("pbrMetallicRoughness", {})
        bt = (pbr.get("baseColorTexture") or {}).get("index")
        mrt = (pbr.get("metallicRoughnessTexture") or {}).get("index")
        suf = _tile_suffix_from_material(m)
        prim_tile_key.append((bt, mrt, suf))

    # 将全部面片按 (new_cat, tile_key) 分组（确保相同贴图块与相同新材质合并为单一图元）
    groups = {}
    for p_idx in range(len(prims)):
        f_of_p = np.flatnonzero(owners == p_idx)
        if not len(f_of_p):
            continue
        tkey = prim_tile_key[p_idx]
        cats_p = new_cats[f_of_p]
        for cat in np.unique(cats_p).tolist():
            sub_f = f_of_p[cats_p == cat]
            groups.setdefault((cat, tkey), []).append(sub_f)

    # 无 MR 贴图时按材质类别给定物理粗糙度/金属度
    default_pbr = dict(
        glass=(0.18, 0.0),
        metal=(0.45, 0.25),
        tile=(0.65, 0.0),
        paint=(0.80, 0.0),
        stone=(0.85, 0.0),
        concrete=(0.88, 0.0),
        brick=(0.88, 0.0),
        asphalt=(0.92, 0.0),
        foliage=(0.95, 0.0),
        water=(0.15, 0.0),
    )

    primitives = []
    for (cat, (bt, mrt, suf)) in sorted(groups.keys(), key=lambda x: (x[1][2], x[0])):
        f_idx = np.concatenate(groups[(cat, (bt, mrt, suf))])
        sub_tri = faces[f_idx]
        used_v, inv_v = np.unique(sub_tri, return_inverse=True)
        pos_c = xyz[used_v].astype(np.float32)
        nrm_c = normals[used_v].astype(np.float32)
        nlen = np.linalg.norm(nrm_c, axis=1, keepdims=True)
        nrm_c = np.where(nlen > 1e-8, nrm_c / np.maximum(nlen, 1e-8), np.array([0.0, 1.0, 0.0], np.float32))
        uv_c = uvs[used_v].astype(np.float32)
        idx_c = inv_v.astype(np.uint32).reshape(-1, 3)

        pbr = {}
        new_bt = copy_texture(bt)
        if new_bt is not None:
            pbr["baseColorTexture"] = dict(index=new_bt)
        new_mrt = copy_texture(mrt)
        if new_mrt is not None:
            pbr["metallicRoughnessTexture"] = dict(index=new_mrt)
            pbr["roughnessFactor"] = 0.18 if cat == "glass" else 1.0
            pbr["metallicFactor"] = 0.25 if cat == "metal" else 1.0
        else:
            rf, mf = default_pbr.get(cat, (0.90, 0.0))
            pbr["roughnessFactor"] = rf
            pbr["metallicFactor"] = mf

        if cat in tax_map:
            src_name, tid = tax_map[cat]
            dms_meta = dict(source=src_name, taxonomy_id=tid, category=cat)
        elif cat == "glass":
            dms_meta = dict(source="Apple DMS46 + DINO-SAM", taxonomy_id=20, category="glass")
        else:
            dms_meta = dict(source="Apple DMS46", taxonomy_id=0, category=cat)

        dst["materials"].append(dict(
            name=f"DMS_{cat}_{suf}",
            doubleSided=False,
            pbrMetallicRoughness=pbr,
            extras=dict(dms=dms_meta),
        ))
        mat_idx = len(dst["materials"]) - 1
        primitives.append(dict(
            mode=4,
            material=mat_idx,
            attributes=dict(
                POSITION=add_accessor(pos_c, "VEC3", "<f4", 34962, True),
                NORMAL=add_accessor(nrm_c, "VEC3", "<f4", 34962),
                TEXCOORD_0=add_accessor(uv_c, "VEC2", "<f4", 34962),
            ),
            indices=add_accessor(idx_c.ravel(), "SCALAR", "<u4", 34963),
        ))

    mesh_name = src_doc.get("meshes", [{}])[0].get("name", "Refined_Campus_Textured")
    dst["meshes"] = [dict(name=mesh_name, primitives=primitives)]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    export(dst, bin_body, out_path)
    return len(dst["materials"]), len(dst["images"])


def run_refine(args):
    import cv2
    import numpy as np
    import open3d as o3d
    from PIL import Image
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    import torch
    from transformers import AutoProcessor, GroundingDinoForObjectDetection, SamModel, SamProcessor

    from repair_building_planes import attribute, cast, leaf_primitives, mesh_arrays, ray_scene, read_glb
    from beautify_building_glb import triangle_normals

    t0 = time.time()
    doc, body = read_glb(args.glb)
    prims = leaf_primitives(doc)
    xyz, faces, records = mesh_arrays(doc, body, prims)
    v_normals = np.concatenate([attribute(doc, body, ni) for _, ni, _ in records], axis=0)
    owners = np.concatenate([
        np.full(doc["accessors"][p["indices"]]["count"] // 3, i, dtype=np.int32)
        for i, p in enumerate(prims)
    ])
    cats = np.asarray([material_category(doc["materials"][p["material"]]) for p in prims])[owners]
    f_normals, f_areas = triangle_normals(xyz, faces, np)
    f_centers = xyz[faces].mean(axis=1)
    nfaces = len(faces)
    print(f"[1/5] 加载目标 GLB ({time.time()-t0:.1f}s): {nfaces:,} 面，原玻璃面 {(cats=='glass').sum():,}", flush=True)

    # 目标修正区域（默认 X < region_x_max，完整保留九教 X >= 65m 原有清晰窗户标注）
    target_region = (f_centers[:, 0] < args.region_x_max) & (f_centers[:, 0] > -40.0) & (f_centers[:, 2] > -125.0) & (f_centers[:, 2] < 65.0)
    reassignable = np.isin(cats, list(REASSIGNABLE_BUILDING_CATS))

    # 计算目标区域建筑包围盒（用于每张照片自适应裁剪建筑区域，提升 DINO 检窗分辨率）
    bldg_mask = target_region & reassignable & (f_centers[:, 1] > -12.0) & (f_centers[:, 1] < 24.0)
    b_pts = f_centers[bldg_mask]
    b_lo, b_hi = np.percentile(b_pts, 1, axis=0), np.percentile(b_pts, 99, axis=0)
    bbox_corners = np.array([
        [x, y, z]
        for x in (b_lo[0], b_hi[0])
        for y in (b_lo[1], b_hi[1])
        for z in (b_lo[2], b_hi[2])
    ], dtype=np.float64)

    # 加载并变换相机位姿到 GLB 坐标系
    geo_t = json.loads(args.geo_transform.read_text(encoding="utf-8"))
    geo_r = json.loads(args.geo_reference.read_text(encoding="utf-8"))
    raw_cams = json.loads(args.cameras.read_text(encoding="utf-8"))
    cams_glb = transform_cameras_to_glb(raw_cams, geo_t, geo_r, np)

    img_map = {p.stem.casefold(): p for p in args.images.iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")}
    scene = ray_scene(xyz, faces)

    # 筛选斜拍目标建筑立面的相机
    oblique_views = []
    for c in cams_glb:
        stem = Path(c["img_name"].replace("\\", "/")).stem.casefold()
        if stem not in img_map:
            continue
        fwd = c["rotation"][:, 2]
        if abs(fwd[1]) >= 0.80:
            continue  # 跳过正射俯拍（看不到立面窗户）
        r = cast(scene, c["position"].astype(np.float32)[None], fwd.astype(np.float32)[None])
        th = float(r["t_hit"].numpy()[0])
        if not np.isfinite(th) or th > 220.0:
            continue
        hp = c["position"] + th * fwd
        if (b_lo[0] - 12.0 <= hp[0] <= b_hi[0] + 12.0) and (b_lo[2] - 12.0 <= hp[2] <= b_hi[2] + 12.0):
            oblique_views.append((c, img_map[stem]))

    # 均匀抽稀（若视角极多，按 cam_step 间隔抽取以兼顾全立面覆盖与运行速度）
    if args.cam_step > 1 and len(oblique_views) > 40:
        oblique_views = oblique_views[::args.cam_step]
    print(f"[2/5] 筛选斜拍立面相机完成 ({time.time()-t0:.1f}s): 共 {len(oblique_views)} 个视角覆盖目标建筑立面", flush=True)

    win_views = np.zeros(nfaces, dtype=np.uint16)
    obs_views = np.zeros(nfaces, dtype=np.uint16)
    win_px = np.zeros(nfaces, dtype=np.uint32)
    obs_px = np.zeros(nfaces, dtype=np.uint32)
    # 远景兜底统计（当某面片从未在 <= max_vote_dist_m 近景相机中出现时启用）
    far_win_views = np.zeros(nfaces, dtype=np.uint16)
    far_obs_views = np.zeros(nfaces, dtype=np.uint16)

    cache_path = args.out.parent / f"{args.out.stem}_votes_cache.npz"
    total_boxes = 0
    if args.use_cache and cache_path.is_file():
        print(f"[3/5] 复用已有 DINO+SAM 3D 投票缓存: {cache_path}", flush=True)
        z = np.load(cache_path)
        win_views, obs_views = z["win_views"], z["obs_views"]
        win_px, obs_px = z["win_px"], z["obs_px"]
        far_win_views, far_obs_views = z["far_win_views"], z["far_obs_views"]
        total_boxes = int(z["total_boxes"])
    else:
        # 加载 Grounding DINO + SAM
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[3/5] 加载 {args.gdino_model} 与 {args.sam_model} ({dev}) ...", flush=True)
        gdino_proc = AutoProcessor.from_pretrained(args.gdino_model)
        gdino_model = GroundingDinoForObjectDetection.from_pretrained(args.gdino_model).to(dev).eval()
        sam_proc = SamProcessor.from_pretrained(args.sam_model)
        sam_model = SamModel.from_pretrained(args.sam_model).to(dev).eval()

        preview_dir = args.out.parent / "glass_mask_previews"
        preview_dir.mkdir(parents=True, exist_ok=True)
        prompt = args.prompt if args.prompt.strip().endswith(".") else args.prompt.strip() + "."
        stride = args.pixel_stride

        for idx_v, (cam, img_path) in enumerate(oblique_views, 1):
            with Image.open(img_path) as im:
                pil = im.convert("RGB")
                W, H = pil.size
                crop = compute_target_crop_in_camera(cam, bbox_corners, W, H, np)
                if crop is None:
                    continue
                mask, boxes = detect_windows_tiled_sam(
                    pil, crop, gdino_proc, gdino_model, sam_proc, sam_model,
                    prompt, args.box_threshold, args.text_threshold, dev, torch, np
                )
                total_boxes += len(boxes)

                if idx_v <= 6 or idx_v % 25 == 0:
                    vis = np.asarray(pil, dtype=np.uint8)[:, :, ::-1].copy()
                    ov = vis.copy()
                    ov[mask] = (230, 160, 80)
                    vis = cv2.addWeighted(vis, 0.58, ov, 0.42, 0)
                    for bx0, by0, bx1, by1 in boxes:
                        cv2.rectangle(vis, (bx0, by0), (bx1, by1), (0, 235, 255), 2)
                    cv2.imwrite(str(preview_dir / f"{idx_v:03d}_{img_path.stem}.jpg"), cv2.resize(vis, (W // 2, H // 2)))

            cx0, cy0, cx1, cy1 = crop
            ys = np.arange(cy0, cy1, stride)
            xs = np.arange(cx0, cx1, stride)
            gx, gy = np.meshgrid(xs, ys)
            gx_f = gx.ravel()
            gy_f = gy.ravel()
            is_w_ray = mask[gy_f, gx_f]

            sx, sy = W / cam["width"], H / cam["height"]
            ux = (gx_f + 0.5) / sx
            uy = (gy_f + 0.5) / sy
            dirs_cam = np.column_stack(((ux - cam["cx"]) / cam["fx"], (uy - cam["cy"]) / cam["fy"], np.ones_like(ux)))
            dirs_w = dirs_cam @ cam["rotation"].T
            dirs_w /= np.maximum(np.linalg.norm(dirs_w, axis=1, keepdims=True), 1e-12)

            rays = np.empty((len(dirs_w), 6), dtype=np.float32)
            rays[:, :3] = cam["position"]
            rays[:, 3:] = dirs_w
            res = scene.cast_rays(o3d.core.Tensor(rays))
            fids = res["primitive_ids"].numpy()
            thits = res["t_hit"].numpy()
            valid = (fids < nfaces) & np.isfinite(thits)
            if not valid.any():
                continue

            vf = fids[valid]
            vt = thits[valid]
            vw = is_w_ray[valid]
            vd = dirs_w[valid]
            cos_inc = -np.einsum("ij,ij->i", vd, f_normals[vf])
            base_good = (cos_inc > 0.24) & target_region[vf] & reassignable[vf] & (np.abs(f_normals[vf, 1]) < 0.58)
            if not base_good.any():
                continue

            near_good = base_good & (vt <= args.max_vote_dist_m)
            if near_good.any():
                vf_g = vf[near_good]
                vw_g = vw[near_good]
                obs_cnt = np.bincount(vf_g, minlength=nfaces)
                win_cnt = np.bincount(vf_g[vw_g], minlength=nfaces)
                seen_f = np.flatnonzero(obs_cnt > 0)
                obs_views[seen_f] += 1
                win_px[seen_f] += win_cnt[seen_f].astype(np.uint32)
                obs_px[seen_f] += obs_cnt[seen_f].astype(np.uint32)
                win_vote_f = seen_f[win_cnt[seen_f] >= np.maximum(1, np.ceil(0.30 * obs_cnt[seen_f]))]
                win_views[win_vote_f] += 1

            far_good = base_good & (vt > args.max_vote_dist_m) & (vt <= 125.0)
            if far_good.any():
                vf_f = vf[far_good]
                vw_f = vw[far_good]
                obs_f = np.bincount(vf_f, minlength=nfaces)
                win_f = np.bincount(vf_f[vw_f], minlength=nfaces)
                sf = np.flatnonzero(obs_f > 0)
                far_obs_views[sf] += 1
                far_win_views[sf[win_f[sf] >= np.maximum(1, np.ceil(0.35 * obs_f[sf]))]] += 1

            if idx_v % 10 == 0 or idx_v == len(oblique_views):
                print(f"  [{idx_v}/{len(oblique_views)}] 累计检窗 {total_boxes} 个 ({time.time()-t0:.1f}s)", flush=True)

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_path, win_views=win_views, obs_views=obs_views, win_px=win_px, obs_px=obs_px,
            far_win_views=far_win_views, far_obs_views=far_obs_views, total_boxes=np.array(total_boxes)
        )

    # 阶段 4：多视角投票裁决 + 竖直几何门 + 3D 连通域清洗
    new_cats = cats.copy()
    # 先将目标区域内原有被 DMS 漫灌的 glass 统一回退为 concrete（九教区域 X >= region_x_max 原封不动）
    was_qr_glass = target_region & (cats == "glass")
    new_cats[was_qr_glass] = "concrete"

    view_ratio = win_views / np.maximum(obs_views, 1)
    px_ratio = win_px / np.maximum(obs_px, 1)
    far_ratio = far_win_views / np.maximum(far_obs_views, 1)
    cand_glass = (
        target_region & reassignable & (np.abs(f_normals[:, 1]) < 0.58)
        & (
            ((obs_views >= 2) & ((view_ratio >= args.min_view_ratio) | ((px_ratio >= 0.36) & (win_views >= 2))))
            | ((obs_views == 1) & (px_ratio >= 0.55) & (obs_px >= 2))
            | ((obs_views == 0) & (far_obs_views >= 2) & (far_ratio >= 0.35))
        )
    )
    clean_glass = clean_glass_components(
        xyz, faces, f_areas, f_normals, cand_glass, target_region, reassignable,
        args.min_win_area_m2, np, coo_matrix, connected_components
    )
    new_cats[clean_glass] = "glass"

    # 阶段 4b：全局混凝土、沥青道路与未分类花斑拓扑收敛（不触动已确认的玻璃面）
    if args.converge_materials:
        glass_locked = new_cats == "glass"
        new_cats = converge_scene_materials(
            xyz, faces, f_areas, f_normals, new_cats, target_region, np, coo_matrix, connected_components, cKDTree
        )
        new_cats[glass_locked] = "glass"

    qr_glass_after = int((target_region & (new_cats == "glass")).sum())
    nine_glass_after = int(((~target_region) & (new_cats == "glass")).sum())
    print(
        f"[4/5] 3D 投影与清洗完成 ({time.time()-t0:.1f}s): "
        f"目标楼玻璃面 {int(was_qr_glass.sum()):,} -> {qr_glass_after:,}（九教原玻璃 {nine_glass_after:,} 完整保留）",
        flush=True,
    )

    # 阶段 5：导出材质着色 GLB（及可选带贴图材质槽位 UE GLB）+ 统计报告
    faces_by_group, faces_by_cat = export_material_color_glb(doc, xyz, v_normals, faces, new_cats, args.out, np)
    tex_info = None
    if args.out_textured is not None:
        uvs = np.concatenate([attribute(doc, body, p["attributes"]["TEXCOORD_0"]) for p in prims], axis=0)
        n_mats, n_imgs = export_textured_refined_glb(
            doc, body, prims, owners, xyz, v_normals, uvs, faces, new_cats, args.out_textured, np
        )
        tex_info = dict(output_textured_glb=str(args.out_textured.resolve()), materials=n_mats, images=n_imgs)
        print(f"[5b/5] 带贴图材质槽位 GLB 导出完成 ({time.time()-t0:.1f}s): {args.out_textured} ({n_mats} 材质, {n_imgs} 贴图)", flush=True)

    report = dict(
        source_glb=str(args.glb.resolve()),
        output_glb=str(args.out.resolve()),
        elapsed_sec=round(time.time() - t0, 2),
        views_processed=len(oblique_views),
        total_2d_windows_detected=int(total_boxes),
        total_faces=int(nfaces),
        target_region_x_max=args.region_x_max,
        target_glass_faces_before=int(was_qr_glass.sum()),
        target_glass_faces_after=qr_glass_after,
        preserved_other_glass_faces=nine_glass_after,
        faces_by_display_group={k: int(v) for k, v in faces_by_group.items()},
        faces_by_category={k: int(v) for k, v in faces_by_cat.items()},
    )
    if tex_info is not None:
        report["textured_export"] = tex_info
    rep_path = args.out.with_suffix(".json")
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[5/5] 玻璃着色 GLB 导出完成 ({time.time()-t0:.1f}s): {args.out}", flush=True)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def _selfcheck():
    import numpy as np
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    # 合成 10x10 竖直墙面网格，中心 4x4 为窗 + 角落 1 个孤立碎点，验证连通域清洗
    verts = np.array([[i * 0.5, j * 0.5, 0.0] for j in range(11) for i in range(11)], dtype=np.float32)
    tris = []
    for j in range(10):
        for i in range(10):
            a = j * 11 + i
            tris.extend([[a, a + 1, a + 12], [a, a + 12, a + 11]])
    faces = np.asarray(tris, dtype=np.int32)
    areas = np.full(len(faces), 0.125, dtype=np.float64)
    fn = np.tile(np.array([[0.0, 0.0, 1.0]]), (len(faces), 1))
    is_g = np.zeros(len(faces), dtype=bool)
    # 中心 4x4 窗（2 m²）
    for j in range(3, 7):
        for i in range(3, 7):
            is_g[(j * 10 + i) * 2:(j * 10 + i) * 2 + 2] = True
    # 角落 1 个孤立碎点（0.125 m² < 0.25）
    is_g[0] = True
    # 窗户内部挖 1 个小洞（0.125 m² < 0.18）
    is_g[(4 * 10 + 4) * 2] = False
    cleaned = clean_glass_components(
        verts, faces, areas, fn, is_g, np.ones(len(faces), bool), np.ones(len(faces), bool),
        0.25, np, coo_matrix, connected_components
    )
    assert not cleaned[0], "孤立小玻璃碎点未被清除"
    assert cleaned[(4 * 10 + 4) * 2], "窗内小孔未被补齐"
    assert cleaned.sum() == 32, f"期望 32 个窗面，实际 {cleaned.sum()}"
    # 同步校验 converge_scene_materials（水平沥青道路中夹杂小块 concrete 与 none）
    from scipy.spatial import cKDTree
    g_verts = np.array([[i * 1.0, -10.0, j * 1.0] for j in range(11) for i in range(11)], dtype=np.float32)
    g_areas = np.full(len(faces), 0.5, dtype=np.float64)
    g_fn = np.tile(np.array([[0.0, 1.0, 0.0]]), (len(faces), 1))
    g_cats = np.full(len(faces), "asphalt", dtype="<U16")
    g_cats[88:92] = "concrete"  # 路中小块 2 m² concrete 岛 -> 应收敛回 asphalt
    g_cats[100:104] = "none"    # 路中 none -> 应收敛回 asphalt
    conv = converge_scene_materials(g_verts, faces, g_areas, g_fn, g_cats, np.ones(len(faces), bool), np, coo_matrix, connected_components, cKDTree)
    assert (conv == "none").sum() == 0, "none 未彻底收敛清零"
    assert (conv == "asphalt").all(), f"路中碎块未收敛回 asphalt: {np.unique(conv, return_counts=True)}"
    print("[selfcheck] refine_glb_glass_materials 通过！")


def main():
    ap = argparse.ArgumentParser(description="基于 Grounding DINO + SAM 多视角投影修正 GLB 玻璃材质并导出着色 GLB")
    ap.add_argument("--glb", type=Path, help="输入目标 GLB 路径")
    ap.add_argument("--cameras", type=Path, help="去畸变相机位姿 cameras_dms.json")
    ap.add_argument("--images", type=Path, help="去畸变航拍图像目录")
    ap.add_argument("--geo-transform", type=Path, help="COLMAP -> ENU 变换 geo_transform.json")
    ap.add_argument("--geo-reference", type=Path, help="目标 GLB 地理原点 geo_reference.json")
    ap.add_argument("--out", type=Path, help="输出玻璃材质着色 GLB 路径（不可覆盖输入文件）")
    ap.add_argument("--out-textured", type=Path, default=None, help="可选：同步导出保留原贴图与新材质槽位的 UE GLB 路径")
    ap.add_argument("--gdino-model", default="IDEA-Research/grounding-dino-base")
    ap.add_argument("--sam-model", default="facebook/sam-vit-base")
    ap.add_argument("--prompt", default="window. glass window.")
    ap.add_argument("--box-threshold", type=float, default=0.15)
    ap.add_argument("--text-threshold", type=float, default=0.20)
    ap.add_argument("--pixel-stride", type=int, default=3)
    ap.add_argument("--cam-step", type=int, default=2, help="斜拍相机抽稀步长（2 约 127 视角，兼顾全覆盖与速度）")
    ap.add_argument("--max-vote-dist-m", type=float, default=68.0, help="近景优先投票最大射线距离（米）")
    ap.add_argument("--min-view-ratio", type=float, default=0.26)
    ap.add_argument("--min-win-area-m2", type=float, default=0.22)
    ap.add_argument("--region-x-max", type=float, default=65.0, help="仅修正 X < 此阈值的楼宇玻璃，保留九教等已有精准标注")
    ap.add_argument("--converge-materials", action="store_true", default=True, help="同步收敛混凝土、沥青与未分类花斑")
    ap.add_argument("--use-cache", action="store_true", help="若存在同目录投票缓存 npz 则直接复用，秒级重算收敛")
    ap.add_argument("--selfcheck", action="store_true")
    args = ap.parse_args()

    if args.selfcheck:
        _selfcheck()
        return

    req = (args.glb, args.cameras, args.images, args.geo_transform, args.geo_reference, args.out)
    if any(x is None for x in req):
        ap.error("正式运行需提供 --glb --cameras --images --geo-transform --geo-reference --out")
    if args.glb.resolve() == args.out.resolve():
        ap.error("输出路径不可覆盖原 GLB 文件")
    if args.out_textured is not None and args.glb.resolve() == args.out_textured.resolve():
        ap.error("带贴图输出路径不可覆盖原 GLB 文件")
    run_refine(args)


if __name__ == "__main__":
    main()

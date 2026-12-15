"""refine_mesh_sharp_edges.py · 保锐边建筑网格精修（双边面法向滤波 + 限幅正交顶点投影）

背景：即使 PGSR 高斯已经拉平，Open3D 标量 TSDF + Marching Cubes 仍会在屋檐、女儿墙和斜屋脊
处残留体素阶梯锯齿与细微橘皮。本脚本实现经典的保特征几何网格去噪（Zheng et al. TVCG 2011
双边面法向滤波 + Sun et al. 2007 顶点正交投影），并加入工程保护：
  1. 面积加权双边面法向滤波：仅在同平面邻接面之间平滑法向，跨 90° 屋檐/墙角和 30°–60° 斜屋脊
     权重自动归零，不圆角、不压扁斜屋顶；
  2. 高频植被自动保护（或可选 DMS 材质过滤）：局部法向无主平面支撑的杂乱树冠区域自动跳过；
  3. 限幅正交顶点更新：屋檐处相邻屋面与墙面法向的正交投影自动把锯齿顶点拉直为笔直锐棱，
     同时严格限制最大位移（默认 0.12 m）并拒绝翻转三角面，确保零幻觉、RF 几何安全。

建议接在 `prepare_dms_mesh.py` 之后、`project_dms_materials.py` 之前（对 100 万面仅需几秒）。

用法（在仓库根目录下）：
  python scripts\\refine_mesh_sharp_edges.py ^
    --mesh outputs\\<SCENE>\\mesh_for_dms.ply ^
    --out  outputs\\<SCENE>\\mesh_for_dms_sharp.ply ^
    --geo_transform outputs\\<SCENE>\\geo_transform.json

自检：
  python scripts\\refine_mesh_sharp_edges.py --selfcheck
"""
import argparse
import json
import time
from pathlib import Path


def _face_normals_and_areas(verts, faces, np):
    p0 = verts[faces[:, 0]]
    p1 = verts[faces[:, 1]]
    p2 = verts[faces[:, 2]]
    cross = np.cross(p1 - p0, p2 - p0)
    dbl_area = np.linalg.norm(cross, axis=1)
    normals = cross / np.maximum(dbl_area[:, None], 1e-12)
    return normals, 0.5 * dbl_area


def _build_face_adjacency(faces, np):
    """通过共享边构建无向面-面邻接对（返回对称展开的 src, dst 一维索引数组）。"""
    n_f = len(faces)
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0)
    e_sorted = np.sort(edges, axis=1)
    fids = np.tile(np.arange(n_f, dtype=np.int32), 3)
    order = np.lexsort((e_sorted[:, 1], e_sorted[:, 0]))
    es = e_sorted[order]
    fi = fids[order]

    # 只取恰好被两个不同面共享的流形内边
    same = (es[:-1, 0] == es[1:, 0]) & (es[:-1, 1] == es[1:, 1])
    # 排除非流形 3+ 面共享边
    run_prev = np.concatenate([[False], same])
    run_next = np.concatenate([same, [False]])
    is_pair_start = same & (~run_prev[:-1]) & (~run_next[1:])
    idx = np.flatnonzero(is_pair_start)
    fa = fi[idx]
    fb = fi[idx + 1]
    keep = fa != fb
    fa, fb = fa[keep], fb[keep]
    src = np.concatenate([fa, fb])
    dst = np.concatenate([fb, fa])
    return src, dst


def refine_mesh_sharp(
    verts,
    faces,
    normal_iters=8,
    vertex_iters=12,
    sigma_angle_deg=22.0,
    max_shift=0.005,
    gravity_up=None,
    gravity_snap_deg=0.0,
    lock_face_mask=None,
):
    """对三角网格执行保锐边双边面法向滤波与限幅正交顶点投影。返回 (new_verts, stats)。"""
    import numpy as np

    verts0 = np.asarray(verts, dtype=np.float64).copy()
    faces = np.asarray(faces, dtype=np.int32)
    n_v = len(verts0)
    n_f = len(faces)
    if n_f == 0:
        return verts0, dict(faces=0, verts=n_v)

    normals0, areas0 = _face_normals_and_areas(verts0, faces, np)
    src, dst = _build_face_adjacency(faces, np)

    # 仅在局部存在共面支撑的面片上平滑，自动避开杂乱高频树冠
    cos_support = np.cos(np.deg2rad(max(sigma_angle_deg * 1.25, 25.0)))
    pair_cos0 = np.sum(normals0[src] * normals0[dst], axis=1)
    deg_total = np.bincount(src, minlength=n_f)
    deg_coplanar = np.bincount(src, weights=(pair_cos0 > cos_support).astype(np.float64), minlength=n_f)
    # 至少有 1 条共面邻边（或面积较大面）才参与滤波，杂乱孤立树叶跳过
    active_face = (deg_total > 0) & (deg_coplanar >= 1.0) & (areas0 > 1e-12)
    if lock_face_mask is not None:
        active_face &= ~np.asarray(lock_face_mask, dtype=bool)

    # 1. 双边面积加权面法向滤波（Zheng et al. 风格，使用 C 级 bincount 加速）
    sigma_r = 2.0 * np.sin(0.5 * np.deg2rad(sigma_angle_deg))  # 单位球面弦长尺度
    inv_2sr2 = 1.0 / max(2.0 * sigma_r * sigma_r, 1e-8)
    n_cur = normals0.copy()
    area_scale = areas0 / max(float(np.median(areas0[areas0 > 0])), 1e-12)
    area_w = np.clip(area_scale, 0.25, 4.0)

    # 空间权重：面心距离越近权重越高
    centers0 = verts0[faces].mean(axis=1)
    pair_dist = np.linalg.norm(centers0[src] - centers0[dst], axis=1)
    sigma_c = max(float(np.median(pair_dist)) * 1.5, 1e-8) if len(pair_dist) else 1.0
    spatial_w = np.exp(-0.5 * (pair_dist / sigma_c) ** 2) * area_w[dst]

    for _ in range(int(normal_iters)):
        diff_n = n_cur[src] - n_cur[dst]
        dn2 = np.einsum("ij,ij->i", diff_n, diff_n)
        w = spatial_w * np.exp(-dn2 * inv_2sr2)
        # 自身权重保持稳定性，防止薄片漂移
        self_w = area_w * 0.35
        nx = self_w * n_cur[:, 0] + np.bincount(src, weights=w * n_cur[dst, 0], minlength=n_f)
        ny = self_w * n_cur[:, 1] + np.bincount(src, weights=w * n_cur[dst, 1], minlength=n_f)
        nz = self_w * n_cur[:, 2] + np.bincount(src, weights=w * n_cur[dst, 2], minlength=n_f)
        n_next = np.column_stack([nx, ny, nz])
        n_len = np.linalg.norm(n_next, axis=1, keepdims=True)
        valid = active_face & (n_len[:, 0] > 1e-8)
        n_cur[valid] = n_next[valid] / n_len[valid]

    # 可选：温和重力轴对齐（只对已经非常接近竖直/水平的滤波后结构面做微调，斜屋面完全不动）
    if gravity_up is not None and gravity_snap_deg > 0.0:
        up = np.asarray(gravity_up, dtype=np.float64)
        up = up / max(float(np.linalg.norm(up)), 1e-12)
        dot_u = n_cur @ up
        sin_th = np.sin(np.deg2rad(gravity_snap_deg))
        cos_th = np.cos(np.deg2rad(gravity_snap_deg))
        # 接近竖直的立面：去掉微小垂直分量
        is_wall = active_face & (np.abs(dot_u) < sin_th)
        if is_wall.any():
            proj = n_cur[is_wall] - dot_u[is_wall, None] * up[None, :]
            proj /= np.maximum(np.linalg.norm(proj, axis=1, keepdims=True), 1e-12)
            # 软融合 0.7，保留真实微倾细节的同时把立面拉正
            blended = 0.3 * n_cur[is_wall] + 0.7 * proj
            n_cur[is_wall] = blended / np.maximum(np.linalg.norm(blended, axis=1, keepdims=True), 1e-12)
        # 接近水平的平屋顶/路面：拉向 +/- up
        is_horiz = active_face & (np.abs(dot_u) > cos_th)
        if is_horiz.any():
            target = np.sign(dot_u[is_horiz])[:, None] * up[None, :]
            blended = 0.3 * n_cur[is_horiz] + 0.7 * target
            n_cur[is_horiz] = blended / np.maximum(np.linalg.norm(blended, axis=1, keepdims=True), 1e-12)

    # 2. Sun et al. 顶点正交投影更新（把屋檐锯齿自动拉直为屋面∩墙面的清晰交线）
    verts = verts0.copy()
    f_flat = faces.ravel()
    f_idx_rep = np.repeat(np.arange(n_f, dtype=np.int32), 3)
    active_rep = active_face[f_idx_rep]
    f_flat_act = f_flat[active_rep]
    f_idx_act = f_idx_rep[active_rep]

    # 顶点只受 active 面驱动，避免边界或树冠被乱拉
    w_v_denom = np.bincount(f_flat_act, weights=areas0[f_idx_act], minlength=n_v)
    movable_v = w_v_denom > 1e-12
    w_v_safe = np.where(movable_v, w_v_denom, 1.0)

    step_alpha = 0.8
    for _ in range(int(vertex_iters)):
        centers = verts[faces].mean(axis=1)
        diff_c = centers[f_idx_act] - verts[f_flat_act]
        nf_act = n_cur[f_idx_act]
        proj_scalar = np.einsum("ij,ij->i", diff_c, nf_act)
        w_f = areas0[f_idx_act]
        disp = (w_f * proj_scalar)[:, None] * nf_act

        dx = np.bincount(f_flat_act, weights=disp[:, 0], minlength=n_v) / w_v_safe
        dy = np.bincount(f_flat_act, weights=disp[:, 1], minlength=n_v) / w_v_safe
        dz = np.bincount(f_flat_act, weights=disp[:, 2], minlength=n_v) / w_v_safe
        cand = verts.copy()
        cand[movable_v, 0] += step_alpha * dx[movable_v]
        cand[movable_v, 1] += step_alpha * dy[movable_v]
        cand[movable_v, 2] += step_alpha * dz[movable_v]

        # 严格位移限幅（绝不偏离实测表面超过 max_shift）
        delta = cand - verts0
        dnorm = np.linalg.norm(delta, axis=1)
        over = dnorm > float(max_shift)
        if over.any():
            cand[over] = verts0[over] + delta[over] * (float(max_shift) / dnorm[over, None])

        # 回退导致面翻转或面积坍缩的局部顶点
        n_after, a_after = _face_normals_and_areas(cand, faces, np)
        bad_f = (np.einsum("ij,ij->i", n_after, normals0) < 0.25) | (a_after < areas0 * 0.05)
        if bad_f.any():
            bad_v = np.unique(faces[bad_f].ravel())
            cand[bad_v] = verts[bad_v]
        verts = cand

    n_final, _ = _face_normals_and_areas(verts, faces, np)
    shift = np.linalg.norm(verts - verts0, axis=1)
    pair_cos_before = np.clip(np.sum(normals0[src] * normals0[dst], axis=1), -1.0, 1.0)
    pair_cos_after = np.clip(np.sum(n_final[src] * n_final[dst], axis=1), -1.0, 1.0)
    ang_before = np.degrees(np.arccos(pair_cos_before))
    ang_after = np.degrees(np.arccos(pair_cos_after))
    smooth_pairs = active_face[src] & active_face[dst] & (ang_before < 35.0)
    sharp_pairs = active_face[src] & active_face[dst] & (ang_before >= 65.0)

    stats = dict(
        faces=int(n_f),
        verts=int(n_v),
        active_face_ratio=round(float(active_face.mean()), 4),
        shift_mean=float(shift.mean()),
        shift_p95=float(np.percentile(shift, 95)),
        shift_max=float(shift.max()),
        smooth_dihedral_before_deg=round(float(np.median(ang_before[smooth_pairs])), 3) if smooth_pairs.any() else 0.0,
        smooth_dihedral_after_deg=round(float(np.median(ang_after[smooth_pairs])), 3) if smooth_pairs.any() else 0.0,
        sharp_dihedral_before_deg=round(float(np.median(ang_before[sharp_pairs])), 3) if sharp_pairs.any() else 0.0,
        sharp_dihedral_after_deg=round(float(np.median(ang_after[sharp_pairs])), 3) if sharp_pairs.any() else 0.0,
    )
    return verts, stats


def _selfcheck():
    """合成带屋檐锯齿噪声的立方体+45°斜坡屋顶网格，验证墙面拉平、90°屋檐与45°折脊保持锐利。"""
    import numpy as np
    import open3d as o3d

    # 构造细分盒体（4 个 90° 竖直立面 + 2 个水平面）并加锯齿噪声
    box = o3d.geometry.TriangleMesh.create_box(width=4.0, height=4.0, depth=3.0)
    box = box.subdivide_midpoint(number_of_iterations=3)
    v_clean = np.asarray(box.vertices, dtype=np.float64)
    f = np.asarray(box.triangles, dtype=np.int32)
    # 顶部折成 45° 双坡屋顶：z > 2.9 的顶点按 |x - 2.0| 抬高
    top = v_clean[:, 2] > 2.95
    v_clean[top, 2] = 3.0 + (2.0 - np.abs(v_clean[top, 0] - 2.0)) * 0.7

    rng = np.random.default_rng(123)
    v_noisy = v_clean + rng.normal(0.0, 0.035, size=v_clean.shape)

    v_ref, stats = refine_mesh_sharp(
        v_noisy, f,
        normal_iters=8, vertex_iters=14,
        sigma_angle_deg=22.0, max_shift=0.12,
        gravity_up=np.array([0.0, 0.0, 1.0]), gravity_snap_deg=8.0,
    )
    assert stats["smooth_dihedral_after_deg"] < stats["smooth_dihedral_before_deg"] * 0.25, stats
    assert stats["sharp_dihedral_after_deg"] > 75.0, f"90° 屋檐/墙角被磨圆：{stats}"
    assert stats["shift_max"] <= 0.12 + 1e-6, stats
    # 确认 45° 斜屋顶高度未被重力压平
    roof_ridge_z = float(v_ref[top, 2].max())
    assert roof_ridge_z > 4.2, f"斜屋顶被误压：{roof_ridge_z}"
    print(f"refine_mesh_sharp_edges selfcheck OK: {stats} (ridge_z={roof_ridge_z:.2f})")


def main():
    ap = argparse.ArgumentParser(description="保锐边建筑网格精修（双边面法向滤波 + 限幅正交顶点投影）")
    ap.add_argument("--mesh", type=Path, help="输入三角网格（.ply）")
    ap.add_argument("--out", type=Path, help="输出精修后三角网格（.ply）")
    ap.add_argument("--geo_transform", type=Path, default=None,
                    help="可选：geo_transform.json（用于把 --max_shift_m 换算为 COLMAP 单位及提供重力轴）")
    ap.add_argument("--scale", type=float, default=1.0,
                    help="未传 --geo_transform 时的米/COLMAP单位比例（默认 1.0，即假设输入已为米）")
    ap.add_argument("--normal_iters", type=int, default=8, help="双边面法向滤波迭代次数")
    ap.add_argument("--vertex_iters", type=int, default=12, help="正交顶点投影迭代次数")
    ap.add_argument("--sigma_angle", type=float, default=22.0, help="双边法向夹角阈值（度，越大越平滑，越小越保细折角）")
    ap.add_argument("--max_shift_m", type=float, default=0.12, help="单个顶点最大允许位移（米），严防几何漂移")
    ap.add_argument("--gravity_snap_deg", type=float, default=6.0,
                    help="温和重力轴微调角阈值（度，0=关闭；只修正已近竖直/水平的面，斜屋面不受影响）")
    ap.add_argument("--selfcheck", action="store_true", help="运行合成带斜屋顶建筑网格自检")
    args = ap.parse_args()

    if args.selfcheck:
        _selfcheck()
        return
    if not args.mesh or not args.out:
        ap.error("需要 --mesh 和 --out。")
    if args.mesh.resolve() == args.out.resolve():
        ap.error("输出路径不能覆盖输入网格。")

    import numpy as np
    import open3d as o3d

    scale = float(args.scale)
    gravity_up = None
    if args.geo_transform and args.geo_transform.is_file():
        geo = json.loads(args.geo_transform.read_text(encoding="utf-8"))
        scale = float(geo["scale"])
        R = np.asarray(geo["R"], dtype=np.float64)
        gravity_up = R[2, :] / np.linalg.norm(R[2, :])

    max_shift_native = float(args.max_shift_m) / max(scale, 1e-8)

    t0 = time.time()
    mesh = o3d.io.read_triangle_mesh(str(args.mesh))
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.triangles, dtype=np.int32)
    new_verts, stats = refine_mesh_sharp(
        verts, faces,
        normal_iters=args.normal_iters,
        vertex_iters=args.vertex_iters,
        sigma_angle_deg=args.sigma_angle,
        max_shift=max_shift_native,
        gravity_up=gravity_up,
        gravity_snap_deg=args.gravity_snap_deg,
    )
    mesh.vertices = o3d.utility.Vector3dVector(new_verts)
    mesh.compute_vertex_normals()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if not o3d.io.write_triangle_mesh(str(args.out), mesh):
        raise RuntimeError(f"写出网格失败：{args.out}")

    stats["shift_mean_cm"] = round(stats["shift_mean"] * scale * 100.0, 2)
    stats["shift_p95_cm"] = round(stats["shift_p95"] * scale * 100.0, 2)
    stats["shift_max_cm"] = round(stats["shift_max"] * scale * 100.0, 2)
    stats["elapsed_s"] = round(time.time() - t0, 2)
    stats["scale"] = scale
    args.out.with_suffix(".sharp_report.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"[SharpRefine] {stats['faces']:,} 面完成 ({stats['elapsed_s']}s): "
        f"平面波浪中位角 {stats['smooth_dihedral_before_deg']}° -> {stats['smooth_dihedral_after_deg']}°  "
        f"锐边折角 {stats['sharp_dihedral_before_deg']}° -> {stats['sharp_dihedral_after_deg']}°  "
        f"顶点位移 P95={stats['shift_p95_cm']}cm (上限 {stats['shift_max_cm']}cm)",
        flush=True,
    )


if __name__ == "__main__":
    main()

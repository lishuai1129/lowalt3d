r"""
relabel_tiles.py  ·  给已烘焙好的带纹理分块换一份材质标签（不重新烘焙照片贴图）

用途：export_textured_ue.py 导出时用的是未清洗的 face_materials.csv（例如 material_gauss_v2），
之后跑完材质裁决链得到 material_win，想让分块用清洗后的标签，又不想花几小时重烘焙。
做法（与 export_textured_ue.py 抽面后的定类方式相同）：
  1. 读每块 tile.glb 的面片质心，按 tiles.json 的原点和 geo_transform 逆变换回 COLMAP 坐标；
  2. 在【原始网格】面片质心上找最近面，取新 CSV 里该面的类别；
  3. 用原 UV 重新光栅化 material_id.png 和 orm.png，basecolor.png 原样复用（硬链接，失败则复制）；
  4. 写新的 tile.glb（几何、UV、照片贴图不变，只换 ORM）、face_cls.npy、tiles.json。
源目录不会被修改。之后照常跑 split_tiles_em.py 拆电磁材质槽。

--verify_materials 传导出时用的旧 CSV：用同样的方法重新定类，与源目录里的 face_cls.npy 逐面比对，
一致率应接近 100%，否则说明坐标逆变换或网格不配对，脚本会停止。

运行（仓库根目录）：
  python scripts\relabel_tiles.py --tiles_dir outputs\scene02_merged\ue_textured_hq ^
    --mesh outputs\scene02_merged\mesh\tsdf_fusion_post.ply ^
    --materials outputs\scene02_merged\material_win\face_materials.csv ^
    --verify_materials outputs\scene02_merged\material_gauss_v2\face_materials.csv ^
    --geo_transform outputs\scene02_merged\geo_transform.json ^
    --out_dir outputs\scene02_merged\ue_textured_hq_clean
"""
import os, sys, json, argparse, shutil, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read_ids(path, n_faces):
    """只读 material_id 一列（第 2 列），比 genfromtxt 整表解析快得多。"""
    ids = np.loadtxt(path, delimiter=",", skiprows=1, usecols=1, dtype=np.int64)
    assert len(ids) == n_faces, f"csv 行数 {len(ids)} != 原始网格面数 {n_faces}: {path}"
    return ids


def link_or_copy(src, dst):
    if os.path.exists(dst):
        os.remove(dst)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser(description="给已烘焙的纹理分块换材质标签（不重烘焙）")
    ap.add_argument("--tiles_dir", required=True, help="export_textured_ue 的输出目录（含 tiles.json）")
    ap.add_argument("--mesh", required=True, help="原始网格（与 CSV 配对的那份）")
    ap.add_argument("--materials", required=True, help="新的 face_materials.csv（如 material_win）")
    ap.add_argument("--verify_materials", default=None, help="导出时用的旧 CSV，用于校验定类方法")
    ap.add_argument("--geo_transform", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--pbr", default=os.path.join(ROOT, "configs", "visual_pbr.yaml"))
    ap.add_argument("--min_agree", type=float, default=0.995, help="校验一致率下限")
    args = ap.parse_args()

    import open3d as o3d, trimesh
    from PIL import Image
    from scipy.spatial import cKDTree
    from export_textured_ue import rasterize_uv, fill_nearest, load_pbr
    Image.MAX_IMAGE_PIXELS = None

    src_dir = os.path.abspath(args.tiles_dir); out_dir = os.path.abspath(args.out_dir)
    assert os.path.normcase(src_dir) != os.path.normcase(out_dir), "输出目录不能与源目录相同"
    meta = json.load(open(os.path.join(src_dir, "tiles.json"), encoding="utf-8"))
    class_order = meta["class_order"]; K = len(class_order)
    rough_t, metal_t = load_pbr(args.pbr, class_order)
    geo = json.load(open(args.geo_transform, encoding="utf-8"))
    s = float(geo["scale"]); Rg = np.array(geo["R"], np.float64); tg = np.array(geo["t"], np.float64)
    Cg = np.array(meta["origin_enu_m"], np.float64)
    W = H = int(meta["tex"])

    mesh = o3d.io.read_triangle_mesh(args.mesh)
    V0 = np.asarray(mesh.vertices, np.float64); F0 = np.asarray(mesh.triangles, np.int64)
    print(f"原始网格: {len(F0)} 面")
    tree = cKDTree(V0[F0].mean(1))
    new_ids = read_ids(args.materials, len(F0))
    assert new_ids.min() >= 0 and new_ids.max() < K, "新 CSV 的 material_id 超出类别范围"
    old_ids = read_ids(args.verify_materials, len(F0)) if args.verify_materials else None

    os.makedirs(out_dir, exist_ok=True)
    tiles_out, agree_n, total_n, changed_n = [], 0, 0, 0
    for t in meta["tiles"]:
        t0 = time.time()
        sdir = os.path.join(src_dir, t["dir"]); ddir = os.path.join(out_dir, t["dir"])
        tm = trimesh.load(os.path.join(sdir, "tile.glb"), force="mesh", process=False)
        Vg = np.asarray(tm.vertices, np.float64); F = np.asarray(tm.faces, np.int64)
        uv = np.asarray(tm.visual.uv, np.float64)
        prev = np.load(os.path.join(sdir, "face_cls.npy"), allow_pickle=False)
        assert len(F) == t["faces"] == len(prev), f"面数不一致: {t['dir']}"
        # glTF(x=E, y=U, z=-N) → ENU → COLMAP
        enu = np.column_stack([Vg[:, 0], -Vg[:, 2], Vg[:, 1]]) + Cg
        Vc = ((enu - tg) / s) @ Rg                       # R^T·x 的行向量写法
        _, idx = tree.query(Vc[F].mean(1), workers=-1)
        if old_ids is not None:
            agree_n += int((old_ids[idx] == prev).sum())
        total_n += len(F)
        fcls = new_ids[idx].astype(np.uint8)
        changed_n += int((fcls != prev).sum())

        os.makedirs(ddir, exist_ok=True)
        uv_px = np.column_stack([uv[:, 0] * W, (1.0 - uv[:, 1]) * H])   # trimesh 的 v 朝上 → 图像行朝下
        tri, xx, yy, _ = rasterize_uv(uv_px, F, W, H)
        cmask = np.zeros((H, W), bool); cmask[yy, xx] = True
        cid = np.zeros((H, W), np.uint8); cid[yy, xx] = fcls[tri]
        cid = fill_nearest(cid, cmask)
        orm = np.zeros((H, W, 3), np.uint8)
        orm[..., 0] = 255
        orm[..., 1] = (rough_t[cid] * 255).round().astype(np.uint8)
        orm[..., 2] = (metal_t[cid] * 255).round().astype(np.uint8)
        orm_img = Image.fromarray(orm)
        orm_img.save(os.path.join(ddir, "orm.png"))
        Image.fromarray(cid).save(os.path.join(ddir, "material_id.png"))
        np.save(os.path.join(ddir, "face_cls.npy"), fcls)
        link_or_copy(os.path.join(sdir, "basecolor.png"), os.path.join(ddir, "basecolor.png"))
        if os.path.isfile(os.path.join(sdir, "collision.glb")):
            link_or_copy(os.path.join(sdir, "collision.glb"), os.path.join(ddir, "collision.glb"))
        with Image.open(os.path.join(sdir, "basecolor.png")) as im:
            base_img = im.convert("RGB"); base_img.load()
        i, j = t["tile"]
        mat = trimesh.visual.material.PBRMaterial(
            name=f"PH_tile_{i:02d}_{j:02d}", baseColorTexture=base_img,
            metallicRoughnessTexture=orm_img, metallicFactor=1.0, roughnessFactor=1.0)
        trimesh.Trimesh(vertices=np.asarray(tm.vertices), faces=F, process=False,
                        visual=trimesh.visual.TextureVisuals(uv=uv, material=mat)
                        ).export(os.path.join(ddir, "tile.glb"))
        e = {k: v for k, v in t.items() if k != "export_signature"}
        e["class_faces"] = {class_order[k]: int((fcls == k).sum()) for k in range(K) if (fcls == k).any()}
        tiles_out.append(e)
        print(f"  {t['dir']}: {len(F)} 面, 改类 {int((fcls != prev).sum())}, {time.time()-t0:.1f}s", flush=True)
        if old_ids is not None and total_n >= 200000 and agree_n / total_n < args.min_agree:
            raise SystemExit(f"[停止] 旧标签复现一致率只有 {agree_n/total_n*100:.2f}%，坐标或网格不配对")

    out_meta = {k: v for k, v in meta.items() if k != "tiles"}
    out_meta.update(relabeled_from=src_dir, materials=os.path.abspath(args.materials), tiles=tiles_out)
    json.dump(out_meta, open(os.path.join(out_dir, "tiles.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    if old_ids is not None:
        print(f"[校验] 用旧 CSV 复现源标签：{agree_n}/{total_n} 一致 ({agree_n/total_n*100:.3f}%)")
    print(f"[完成] {len(tiles_out)} 块 / {total_n} 面，其中 {changed_n} 面 ({changed_n/total_n*100:.2f}%) 换了类别 → {out_dir}")


if __name__ == "__main__":
    main()

r"""
split_tiles_em.py  ·  把 export_textured_ue.py 的带纹理分块 tile.glb 按材质类拆成【电磁材质槽】→ tile_em.glb

export_textured_ue.py 每块只有一个材质 PH_tile_i_j，UE 里的 RFRayTracer 按命中处材质名里的
类名关键词（metal/glass/concrete/...）查电磁参数，查不到就按 0 dB 穿透（墙对信号透明，且不报警）。
本脚本不重新烘焙，只做后处理：
  1. 逐面定类：优先读导出时存的 face_cls.npy（新版 export_textured_ue 会写，逐面精确）；
     没有则在 material_id.png 上按面片 UV 采样（质心 + 3 个内点投票，平局取质心，Nearest）；
  2. 按类拆成子网格，每个子网格一个 PBR 材质，名字 EM_<类名>_t<i>_<j>
     （带块号是为了多块导进同一个 UE 目录时材质不重名、不串贴图；类名关键词照样被 RFRayTracer 匹配）；
     所有槽共用原 basecolor / orm 贴图、UV 和拆分前的顶点法线；
  3. 与 tiles.json 里导出时记录的 class_faces 对比，打印逐类面数偏差（采样定类的自检）；
  4. 写 em_slots.json（来源、坐标锚点、槽名与面数）和 ue_materials.csv（电磁参数）；
     --out_dir 可输出到独立目录，--combined_name 可额外输出一份完整场景 GLB。

坐标/单位/原点与 tile.glb 相同。GLB 单位为米；UE 已自动换算厘米时保持比例 1，避免重复乘 100。
UE 侧：静态网格开 Complex collision（RFRayTracer 用 bTraceComplex + FaceIndex 取材质槽），
       当前按面片材质名识别，无需读取碰撞 UV；玻璃槽可单独配置透明外观，但应保留 EM 类名。

运行（仓库根目录，conda 环境）：
  python scripts\split_tiles_em.py --tiles_dir outputs\scene02_merged\ue_textured
  python scripts\split_tiles_em.py --tiles_dir outputs\scene02_merged\ue_textured ^
    --out_dir outputs\scene02_merged\ue_textured_em --combined_name scene_textured_em.glb
自检：python scripts\split_tiles_em.py --selfcheck
"""
import os, sys, json, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from material_common import load_radio_params

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def classes_from_idmap(uv_gl, faces, cid):
    """按 UV 在 material_id.png 上采样逐面类别。uv_gl 为 trimesh(OpenGL) 约定：行 = (1-v)*H。"""
    H, W = cid.shape[:2]
    t = uv_gl[faces]                                   # [F,3,2]
    c = t.mean(1)                                      # 质心
    pts = np.stack([c] + [c + 0.5 * (t[:, k] - c) for k in range(3)], 1)   # [F,4,2]
    ix = np.clip(np.floor(pts[..., 0] * W), 0, W - 1).astype(np.int64)
    iy = np.clip(np.floor((1.0 - pts[..., 1]) * H), 0, H - 1).astype(np.int64)
    s = cid[iy, ix].astype(np.int64)                   # [F,4]
    votes = (s[:, :, None] == s[:, None, :]).sum(2)    # 每个样本的同票数
    return s[np.arange(len(s)), np.argmax(votes, 1)]   # argmax 平局取首个 = 质心


def _glb_name(name):
    """输出名只接受当前目录下的 GLB 文件，避免误覆盖源目录中的其他文件。"""
    if not name or os.path.basename(name) != name or "/" in name or "\\" in name or not name.lower().endswith(".glb"):
        raise ValueError(f"输出名必须是单个 .glb 文件名: {name!r}")
    return name


def split_tile(tdir, tag, class_order, out_name="tile_em.glb", out_dir=None, combined_scene=None):
    import trimesh
    from PIL import Image
    tdir = os.path.abspath(tdir)
    out_dir = os.path.abspath(out_dir or tdir)
    out_name = _glb_name(out_name)
    source_glb = os.path.join(tdir, "tile.glb")
    out = os.path.join(out_dir, out_name)
    if os.path.normcase(out) == os.path.normcase(source_glb):
        raise ValueError("输出不能覆盖输入 tile.glb")
    mesh = trimesh.load(source_glb, force="mesh", process=False)
    vis = mesh.visual
    uv = np.asarray(vis.uv, np.float64)
    if uv.shape != (len(mesh.vertices), 2) or not np.isfinite(uv).all():
        raise ValueError(f"UV 形状或数值无效: {source_glb}")
    # 必须在整块上读取/计算法线，再按原顶点索引拆分；各类单独重算会产生硬缝。
    normals = np.array(mesh.vertex_normals, dtype=np.float64, copy=True)
    if normals.shape != (len(mesh.vertices), 3) or not np.isfinite(normals).all():
        raise ValueError(f"顶点法线无效: {source_glb}")
    mat = vis.material
    base_img = getattr(mat, "baseColorTexture", None)
    orm_img = getattr(mat, "metallicRoughnessTexture", None)
    if base_img is None:
        with Image.open(os.path.join(tdir, "basecolor.png")) as im:
            base_img = im.copy()
    if orm_img is None:
        with Image.open(os.path.join(tdir, "orm.png")) as im:
            orm_img = im.copy()
    F = np.asarray(mesh.faces, np.int64)

    fc_path = os.path.join(tdir, "face_cls.npy")
    if os.path.isfile(fc_path):
        raw = np.load(fc_path, allow_pickle=False)
        if raw.shape != (len(F),) or raw.dtype.kind not in "iu":
            raise ValueError(f"逐面类别必须是长度 {len(F)} 的一维整数数组: {fc_path}, 得 {raw.shape}/{raw.dtype}")
        fcls = raw.astype(np.int64); src = "face_cls.npy"
        labels_path = fc_path
    else:
        labels_path = os.path.join(tdir, "material_id.png")
        with Image.open(labels_path) as im:
            cid = np.asarray(im)
        if cid.ndim == 3:
            cid = cid[..., 0]
        if cid.ndim != 2:
            raise ValueError(f"材质标签图必须是二维 ID 图: {labels_path}")
        fcls = classes_from_idmap(uv, F, cid); src = "material_id.png 采样"
    if len(fcls) and ((fcls < 0).any() or (fcls >= len(class_order)).any()):
        raise ValueError(f"类别 ID 超出 [0,{len(class_order)-1}]，不能丢弃这些面: {labels_path}")

    scene = trimesh.Scene()
    slots = {}
    for k, cls in enumerate(class_order):
        fm = fcls == k
        if not fm.any():
            continue
        vids, inv = np.unique(F[fm], return_inverse=True)
        name = f"EM_{cls}_{tag}"
        m = trimesh.visual.material.PBRMaterial(
            name=name, baseColorTexture=base_img, metallicRoughnessTexture=orm_img,
            metallicFactor=1.0, roughnessFactor=1.0)
        sub = trimesh.Trimesh(vertices=mesh.vertices[vids], faces=inv.reshape(-1, 3), process=False,
                              vertex_normals=normals[vids],
                              visual=trimesh.visual.TextureVisuals(uv=uv[vids], material=m))
        scene.add_geometry(sub, geom_name=name, node_name=name)
        if combined_scene is not None:
            if name in combined_scene.geometry:
                raise ValueError(f"合并场景中的几何名称重复: {name}")
            combined_scene.add_geometry(sub, geom_name=name, node_name=name)
        slots[name] = int(fm.sum())
    if sum(slots.values()) != len(F):
        raise ValueError(f"拆分前后面数不一致: {source_glb}")
    os.makedirs(out_dir, exist_ok=True)
    scene.export(out, include_normals=True)
    counts = {class_order[k]: int((fcls == k).sum()) for k in range(len(class_order)) if (fcls == k).any()}
    return dict(glb=os.path.relpath(out, os.path.dirname(out_dir)), output_glb=out,
                source_glb=source_glb, source_labels=os.path.abspath(labels_path),
                faces=int(len(F)), source=src, label_assignment=("exact_face_labels" if src == "face_cls.npy" else "uv_sampled_approximation"),
                normals="preserved_or_computed_on_full_tile_before_split", slots=slots, class_faces=counts,
                bytes_in=os.path.getsize(source_glb), bytes_out=os.path.getsize(out))


def run(tiles_dir, radio_yaml, out_name="tile_em.glb", log=print, out_dir=None, combined_name=None):
    import trimesh
    tiles_dir = os.path.abspath(tiles_dir)
    out_dir = os.path.abspath(out_dir or tiles_dir)
    out_name = _glb_name(out_name)
    if combined_name:
        combined_name = _glb_name(combined_name)
    meta = json.load(open(os.path.join(tiles_dir, "tiles.json"), encoding="utf-8"))
    class_order = meta["class_order"]
    if not class_order or len(set(class_order)) != len(class_order):
        raise ValueError("tiles.json 类别表为空或含重复类别")
    yaml_order, em = load_radio_params(radio_yaml)
    if list(yaml_order) != list(class_order):
        log(f"[警告] tiles.json 类别顺序 {class_order} 与 radio_params {yaml_order} 不一致，按 tiles.json")
    report = []
    combined = trimesh.Scene() if combined_name else None
    for t in meta["tiles"]:
        tdir = os.path.join(tiles_dir, t["dir"])
        i, j = t["tile"]
        # 输出目录沿用 tile_XX_YY 分块层级，原始 GLB/贴图和清单不写入或覆盖。
        dest = os.path.abspath(os.path.join(out_dir, t["dir"]))
        if os.path.commonpath([dest, out_dir]) != out_dir:
            raise ValueError(f"分块目录超出输出目录: {t['dir']}")
        r = split_tile(tdir, f"t{i:02d}_{j:02d}", class_order, out_name, dest, combined)
        r["glb"] = os.path.relpath(r["output_glb"], out_dir)
        ref = t.get("class_faces", {})
        diff = {c: r["class_faces"].get(c, 0) - ref.get(c, 0)
                for c in sorted(set(ref) | set(r["class_faces"])) if r["class_faces"].get(c, 0) != ref.get(c, 0)}
        minimum_changed = sum(abs(v) for v in diff.values()) / 2
        count_delta_ratio = minimum_changed / max(1, r["faces"])
        r.update(tile=t["tile"], dir=t["dir"], diff_vs_export=diff,
                 class_count_delta_min_faces=minimum_changed, class_count_delta_ratio=count_delta_ratio,
                 source_class_faces=ref, bbox_enu_m=t.get("bbox_enu_m"))
        report.append(r)
        log(f"  {t['dir']}: {r['faces']} 面 → {len(r['slots'])} 槽 {list(r['class_faces'].items())}  "
            f"[{r['source']}] 类别数量偏差下界 {count_delta_ratio*100:.2f}%（非逐面错分率）  "
            f"{r['bytes_in']/2**20:.1f}→{r['bytes_out']/2**20:.1f} MB")
    os.makedirs(out_dir, exist_ok=True)
    total_faces = sum(r["faces"] for r in report)
    combined_info = None
    if combined is not None:
        combined_path = os.path.join(out_dir, combined_name)
        log(f"正在合并完整场景: {len(combined.geometry)} 个材质分组 / {total_faces} 面")
        combined.export(combined_path, include_normals=True)
        combined_info = dict(glb=combined_name, faces=total_faces, material_groups=len(combined.geometry),
                             bytes=os.path.getsize(combined_path))
    # 保留源坐标原点、经纬锚点、贴图和视觉参数，单独写新清单而不改源 tiles.json。
    export_meta = {k: v for k, v in meta.items() if k != "tiles"}
    export_meta.update(source_tiles_dir=tiles_dir, source_manifest=os.path.join(tiles_dir, "tiles.json"),
                       source_units=meta.get("units"),
                       units="GLB=米，glTF Y-up(x=E,y=U,z=-N)；保留源原点。UE已自动换算厘米时保持比例1，避免重复乘100。",
                       radio_params=(os.path.abspath(radio_yaml) if radio_yaml else "built_in_defaults"),
                       note="材质槽含类别关键词；电磁参数由配套CSV/DataTable提供，并未嵌入GLB。类别数量偏差是逐面错分数量的下界，不是逐面准确率。",
                       combined=combined_info, total_faces=total_faces, tiles=report)
    with open(os.path.join(out_dir, "em_slots.json"), "w", encoding="utf-8") as fp:
        json.dump(export_meta, fp, indent=2, ensure_ascii=False)
    with open(os.path.join(out_dir, "ue_materials.csv"), "w", encoding="utf-8") as fp:
        fp.write("Name,eps_r,sigma,penetration_loss_db\n")
        for c in class_order:
            p = em.get(c, {})
            fp.write(f"EM_{c},{p.get('eps_r', 1.0)},{p.get('sigma', 0.0)},{p.get('penetration_loss_db', 0.0)}\n")
    worst = max((r["class_count_delta_ratio"] for r in report), default=0.0)
    log(f"完成 {len(report)} 块 / {total_faces} 面；逐块最大类别数量偏差下界 {worst*100:.2f}%；"
        f"写出 em_slots.json、ue_materials.csv")
    return report


def selfcheck():
    import tempfile, trimesh, struct
    from PIL import Image
    class_order = ["background", "vegetation", "asphalt", "concrete", "glass", "metal"]
    n = 40                                              # n×n 网格，左半 concrete(3) 右半 glass(4)
    g = np.stack(np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="xy"), -1).reshape(-1, 2)
    V = np.column_stack([g[:, 0], np.zeros(len(g)), -g[:, 1]]).astype(np.float64)
    uv = g / n                                          # OpenGL 约定 uv
    F = []
    for y in range(n):
        for x in range(n):
            a = y * (n + 1) + x; b = a + 1; c = a + n + 1; d = c + 1
            F += [[a, b, d], [a, d, c]]
    F = np.array(F)
    H = W = 256
    cid = np.full((H, W), 3, np.uint8); cid[:, W // 2:] = 4
    cid[:H // 4, :] = 5                                 # 图像上 1/4 行 = v∈(0.75,1] → metal
    with tempfile.TemporaryDirectory() as d:
        tdir = os.path.join(d, "tile_00_00"); os.makedirs(tdir)
        base = Image.fromarray(np.full((H, W, 3), 128, np.uint8)); orm = Image.fromarray(np.full((H, W, 3), 200, np.uint8))
        base.save(os.path.join(tdir, "basecolor.png")); orm.save(os.path.join(tdir, "orm.png"))
        Image.fromarray(cid).save(os.path.join(tdir, "material_id.png"))
        m = trimesh.visual.material.PBRMaterial(name="PH", baseColorTexture=base, metallicRoughnessTexture=orm)
        trimesh.Trimesh(V, F, process=False, visual=trimesh.visual.TextureVisuals(uv=uv, material=m)).export(
            os.path.join(tdir, "tile.glb"))
        fc = uv[F].mean(1)
        exp = np.where(fc[:, 1] > 0.75, 5, np.where(fc[:, 0] < 0.5, 3, 4))
        ref = {class_order[k]: int((exp == k).sum()) for k in (3, 4, 5)}
        json.dump(dict(class_order=class_order, tiles=[dict(tile=[0, 0], dir="tile_00_00", class_faces=ref)]),
                  open(os.path.join(d, "tiles.json"), "w"))
        rep = run(d, None)[0]
        assert rep["class_faces"] == ref, (rep["class_faces"], ref)
        sc = trimesh.load(os.path.join(tdir, "tile_em.glb"), process=False)
        names = sorted(g.visual.material.name for g in sc.geometry.values())
        assert names == ["EM_concrete_t00_00", "EM_glass_t00_00", "EM_metal_t00_00"], names
        assert sum(len(g.faces) for g in sc.geometry.values()) == len(F)
        assert rep["source"] == "material_id.png 采样"

        # 两个非共面的三角形共享平滑法线；精确标签分支不能在拆槽后分别重算法线。
        source_dir = os.path.join(d, "exact_source")
        source_tile = os.path.join(source_dir, "tile_00_01")
        dest_dir = os.path.join(d, "exact_export")
        os.makedirs(source_tile)
        bent = trimesh.Trimesh(
            vertices=[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
            faces=[[0, 1, 2], [0, 3, 1]], process=False)
        bent.visual = trimesh.visual.TextureVisuals(
            uv=[[0., 0.], [1., 0.], [0., 1.], [1., 1.]], material=m)
        bent.export(os.path.join(source_tile, "tile.glb"), include_normals=True)
        np.save(os.path.join(source_tile, "face_cls.npy"), np.array([3, 4], np.uint8))
        anchor = dict(latitude=22., longitude=113., height=40.)
        with open(os.path.join(source_dir, "tiles.json"), "w", encoding="utf-8") as fp:
            json.dump(dict(class_order=class_order, origin_enu_m=[1., 2., 3.], cesium_anchor=anchor,
                           tiles=[dict(tile=[0, 1], dir="tile_00_01", class_faces={"concrete": 1, "glass": 1})]), fp)
        exact = run(source_dir, None, out_dir=dest_dir, combined_name="scene_textured_em.glb")[0]
        assert exact["source"] == "face_cls.npy"
        assert not os.path.exists(os.path.join(source_tile, "tile_em.glb")), "独立输出不能写入源目录"
        before = trimesh.load(os.path.join(source_tile, "tile.glb"), force="mesh", process=False)
        after = trimesh.load(os.path.join(dest_dir, "tile_00_01", "tile_em.glb"), process=False)
        expected_classes = {"EM_concrete_t00_01": 0, "EM_glass_t00_01": 1}
        for part in after.geometry.values():
            source_face = before.faces[expected_classes[part.visual.material.name]]
            assert len(part.faces) == 1
            assert {tuple(v) for v in part.vertices} == {tuple(v) for v in before.vertices[source_face]}
            for index, vertex in enumerate(part.vertices):
                old_index = np.argmin(np.linalg.norm(before.vertices - vertex, axis=1))
                assert np.allclose(part.vertex_normals[index], before.vertex_normals[old_index], atol=1e-6), "拆槽丢失平滑法线"
                assert np.allclose(part.visual.uv[index], before.visual.uv[old_index], atol=1e-6), "拆槽改变UV"
            assert np.array_equal(np.asarray(part.visual.material.baseColorTexture), np.asarray(base))
        with open(os.path.join(dest_dir, "scene_textured_em.glb"), "rb") as fp:
            fp.read(12)
            length, _ = struct.unpack("<II", fp.read(8))
            doc = json.loads(fp.read(length))
        assert all("NORMAL" in p["attributes"] for mesh in doc["meshes"] for p in mesh["primitives"])
        combined = trimesh.load(os.path.join(dest_dir, "scene_textured_em.glb"), process=False)
        assert len(combined.geometry) == 2 and sum(len(g.faces) for g in combined.geometry.values()) == 2
        with open(os.path.join(dest_dir, "em_slots.json"), encoding="utf-8") as fp:
            saved = json.load(fp)
        assert saved["cesium_anchor"] == anchor and saved["origin_enu_m"] == [1., 2., 3.]
        for invalid in (np.array([[3, 4]], np.uint8), np.array([3, 99], np.uint8)):
            np.save(os.path.join(source_tile, "face_cls.npy"), invalid)
            try:
                split_tile(source_tile, "t00_01", class_order, out_dir=os.path.join(dest_dir, "invalid"))
            except ValueError:
                pass
            else:
                raise AssertionError("形状或ID无效的标签应拒绝导出，不能静默丢面")
    print("selfcheck OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tiles_dir", help="export_textured_ue 的输出目录（含 tiles.json）")
    ap.add_argument("--radio_params", default=os.path.join(ROOT, "configs", "radio_params.yaml"))
    ap.add_argument("--out_name", default="tile_em.glb")
    ap.add_argument("--out_dir", default=None, help="独立输出目录；默认写到源分块旁，不覆盖源 tile.glb")
    ap.add_argument("--combined_name", default=None, help="额外合并完整场景的GLB文件名，例如 scene_textured_em.glb")
    ap.add_argument("--selfcheck", action="store_true")
    a = ap.parse_args()
    if a.selfcheck:
        return selfcheck()
    if not a.tiles_dir:
        ap.error("需要 --tiles_dir")
    run(a.tiles_dir, a.radio_params, a.out_name, out_dir=a.out_dir, combined_name=a.combined_name)


if __name__ == "__main__":
    main()

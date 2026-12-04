"""Project indexed material masks onto a mesh using the first triangle hit by each camera ray."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from material_common import _DEFAULT_CLASS_ORDER, load_radio_params


def image_stem(name):
    return Path(name.replace("\\", "/")).stem.casefold()


def read_cameras(path):
    cameras = json.loads(path.read_text(encoding="utf-8"))
    stems = Counter(image_stem(cam["img_name"]) for cam in cameras)
    duplicates = [stem for stem, count in stems.items() if count > 1]
    if duplicates:
        raise ValueError(f"相机文件有同名图像，无法匹配平铺掩码：{duplicates[:5]}")
    return cameras


def add_camera_votes(scene, camera, mask, stride, votes):
    import open3d as o3d

    w, h = int(camera["width"]), int(camera["height"])
    fx, fy = float(camera["fx"]), float(camera["fy"])
    cx, cy = float(camera.get("cx", w / 2)), float(camera.get("cy", h / 2))
    rotation = np.asarray(camera["rotation"], dtype=np.float64)
    center = np.asarray(camera["position"], dtype=np.float64)
    name = camera["img_name"]
    if (min(w, h, fx, fy) <= 0 or not np.isfinite([fx, fy, cx, cy]).all()
            or rotation.shape != (3, 3) or center.shape != (3,)
            or not np.isfinite(rotation).all() or not np.isfinite(center).all()):
        raise ValueError(f"相机内参或位姿无效：{name}")
    mh, mw = mask.shape
    sx, sy = mw / w, mh / h
    if abs(sx - sy) > 1 / w + 1 / h:
        raise ValueError(f"掩码尺寸 {mw}×{mh} 与相机 {w}×{h} 宽高比不匹配：{name}")

    # COLMAP uses pixel centers at i + 0.5. Background and ignore labels abstain.
    sampled = mask[::stride, ::stride]
    rows, cols = np.nonzero((sampled > 0) & (sampled < votes.shape[1]))
    if not rows.size:
        return 0
    labels = sampled[rows, cols]
    x = (cols * stride + 0.5) / sx
    y = (rows * stride + 0.5) / sy
    directions = np.column_stack(((x - cx) / fx, (y - cy) / fy, np.ones_like(x)))
    world = directions @ rotation.T
    rays = np.empty((len(world), 6), dtype=np.float32)
    rays[:, :3] = center
    rays[:, 3:] = world
    faces = scene.cast_rays(o3d.core.Tensor(rays))["primitive_ids"].numpy()
    hit = faces < len(votes)
    np.add.at(votes, (faces[hit], labels[hit]), 1)
    return int(hit.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mesh", type=Path, required=True, help="待标注的三角网格")
    ap.add_argument("--cameras", type=Path, required=True, help="与网格坐标一致的 cameras.json")
    ap.add_argument("--masks_dir", type=Path, required=True, help="每图一张同名的类别索引 PNG")
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--unseen-class", choices=_DEFAULT_CLASS_ORDER, required=True,
                    help="无有效投票的面片使用的类别")
    ap.add_argument("--pixel-stride", type=int, default=2, help="掩码采样间隔，1 为逐像素投射")
    ap.add_argument("--radio_params", type=Path,
                    default=Path(__file__).resolve().parents[1] / "configs" / "radio_params.yaml")
    args = ap.parse_args()
    if args.pixel_stride < 1:
        ap.error("--pixel-stride 必须大于等于 1")

    import open3d as o3d
    from PIL import Image

    classes, em = load_radio_params(args.radio_params)
    if classes != _DEFAULT_CLASS_ORDER:
        ap.error(f"电磁参数表类别顺序与现有掩码不一致：{classes}")
    cams = read_cameras(args.cameras)
    masks = {p.stem.casefold(): p for p in args.masks_dir.iterdir()
             if p.is_file() and p.suffix.lower() == ".png"}
    views = [(cam, masks[image_stem(cam["img_name"])]) for cam in cams if image_stem(cam["img_name"]) in masks]
    if not views:
        ap.error("没有匹配的相机与掩码。请使用同一批去畸变照片生成类别索引 PNG。")

    mesh = o3d.io.read_triangle_mesh(str(args.mesh))
    if not mesh.has_triangles():
        ap.error(f"网格无三角面：{args.mesh}")
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    votes = np.zeros((len(mesh.triangles), len(classes)), dtype=np.uint32)
    total_hits = 0
    for i, (camera, path) in enumerate(views, 1):
        with Image.open(path) as im:
            mask = np.asarray(im)
        if (mask.ndim != 2 or not np.issubdtype(mask.dtype, np.integer)
                or np.any((mask != 255) & ((mask < 0) | (mask >= len(classes))))):
            ap.error(f"需要类别索引掩码（0–{len(classes) - 1} 或 255）：{path}")
        total_hits += add_camera_votes(scene, camera, mask, args.pixel_stride, votes)
        if i % 25 == 0 or i == len(views):
            print(f"投票 {i}/{len(views)} 张", flush=True)
    if not total_hits:
        ap.error("没有有效类别射线命中网格，请检查网格、相机坐标和掩码。")

    observed = votes.any(axis=1)
    labels = votes.argmax(axis=1)
    labels[~observed] = classes.index(args.unseen_class)
    params = []
    for name in classes:
        material = em[name]
        params.append((name, material["eps_r"], material["sigma"], material["penetration_loss_db"]))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "face_materials.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("face_id", "material_id", "material_name", "eps_r", "sigma", "penetration_loss_db"))
        writer.writerows((i, label, *params[label]) for i, label in enumerate(labels))

    counts = np.bincount(labels, minlength=len(classes))
    report = {
        "mesh": str(args.mesh.resolve()),
        "registered_views": len(cams),
        "views_with_mask": len(views),
        "sampled_pixel_stride": args.pixel_stride,
        "valid_hits": total_hits,
        "faces": len(labels),
        "faces_with_votes": int(observed.sum()),
        "faces_without_votes": int((~observed).sum()),
        "unseen_class": args.unseen_class,
        "faces_per_class": {name: int(count) for name, count in zip(classes, counts)},
    }
    (args.out_dir / "material_coverage.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"有效投票覆盖 {observed.mean():.1%} 面片，其余使用 {args.unseen_class}。")


if __name__ == "__main__":
    main()

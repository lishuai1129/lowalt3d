"""将苹果原始 DMS taxonomy 掩码按多视角面片投票投射到重建网格。

这不是电磁参数推断：CSV 保存真实 DMS 类别与投票一致率，未观察/不一致区域保留 none。
"""
import argparse
import csv
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mesh', type=Path, required=True)
    ap.add_argument('--cameras', type=Path, required=True)
    ap.add_argument('--masks-dir', type=Path, required=True)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--taxonomy', type=Path, default=Path('E:/rebuiuld3d/ml-dms-dataset/taxonomy.json'))
    ap.add_argument('--pixel-stride', type=int, default=4)
    ap.add_argument('--min-agreement', type=float, default=0.55)
    ap.add_argument('--min-views', type=int, default=1)
    args = ap.parse_args()
    if args.pixel_stride < 1 or args.min_views < 1 or not 0 <= args.min_agreement <= 1:
        ap.error('采样步长/min-views 必须为正，min-agreement 必须在 0–1。')
    import numpy as np
    import open3d as o3d
    from PIL import Image
    from infer_dms import DMS46_IDS
    from project_mesh_materials import read_cameras, image_stem, add_camera_votes

    taxonomy = json.loads(args.taxonomy.read_text(encoding='utf-8'))
    names = taxonomy['shortnames']
    cameras = read_cameras(args.cameras)
    masks = {p.stem.casefold(): p for p in args.masks_dir.glob('*.png')}
    missing = [c['img_name'] for c in cameras if image_stem(c['img_name']) not in masks]
    if missing:
        raise ValueError(f'注册相机有 {len(missing)} 张缺少 DMS 掩码，例如 {missing[:3]}')
    mesh = o3d.io.read_triangle_mesh(str(args.mesh))
    if not mesh.has_triangles():
        raise ValueError('输入网格为空。')
    nfaces = len(mesh.triangles)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    # 每张照片对一个面最多投一票，避免近距离/大面片的像素数量支配融合。
    votes = np.zeros((nfaces, len(names)), np.uint16)
    local = np.zeros((nfaces, len(names)), np.uint32)
    hits = 0
    for index, camera in enumerate(cameras, 1):
        with Image.open(masks[image_stem(camera['img_name'])]) as im:
            raw = np.asarray(im)
        if raw.ndim != 2 or raw.dtype.kind not in 'iu' or not np.isin(raw, DMS46_IDS).all():
            raise ValueError('需要原始 DMS taxonomy 索引掩码，而不是彩色图或六类掩码。')
        raw = raw.copy()
        raw[raw == 38] = 0  # Sky 不作为实体面的材质证据。
        local.fill(0)
        hits += add_camera_votes(scene, camera, raw, args.pixel_stride, local)
        observed = local.any(axis=1)
        face_ids = np.flatnonzero(observed)
        labels = local.argmax(axis=1)
        votes[face_ids, labels[face_ids]] += 1
        if index % 10 == 0 or index == len(cameras):
            print(f'DMS 网格投票 {index}/{len(cameras)}', flush=True)
    if not hits:
        raise RuntimeError('DMS 射线没有命中网格；请检查相机坐标和内参。')
    nviews = votes.sum(axis=1)
    labels = votes.argmax(axis=1).astype(np.uint8)
    agreement = votes.max(axis=1) / np.maximum(nviews, 1)
    accepted = (nviews >= args.min_views) & (agreement >= args.min_agreement)
    labels[~accepted] = 0
    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.out_dir / 'face_dms_ids.npy', labels, allow_pickle=False)
    np.save(args.out_dir / 'face_view_support.npy', nviews, allow_pickle=False)
    np.save(args.out_dir / 'face_vote_agreement.npy', agreement.astype(np.float32), allow_pickle=False)
    with (args.out_dir / 'face_materials.csv').open('w', encoding='utf-8', newline='') as fp:
        writer = csv.writer(fp)
        writer.writerow(['face_id', 'material_id', 'material_name', 'view_support', 'vote_agreement'])
        writer.writerows((i, int(label), names[label], int(nviews[i]), round(float(agreement[i]), 5)) for i,label in enumerate(labels))
    (args.out_dir / 'classes_dms.txt').write_text('\n'.join(names)+'\n', encoding='utf-8')
    # 仅为展示的近似 PBR；不宣称由 DMS 测出了粗糙度或电磁参数。
    (args.out_dir / 'visual_pbr_dms.yaml').write_text('default: {roughness: 0.85, metallic: 0.0}\nmetal: {roughness: 0.35, metallic: 1.0}\nglass: {roughness: 0.18, metallic: 0.0}\nmirror: {roughness: 0.08, metallic: 0.0}\n', encoding='utf-8')
    triangles = np.asarray(mesh.triangles)
    vertices = np.asarray(mesh.vertices)
    areas = np.linalg.norm(np.cross(vertices[triangles[:,1]]-vertices[triangles[:,0]], vertices[triangles[:,2]]-vertices[triangles[:,0]]),axis=1)/2
    counts = np.bincount(labels, minlength=len(names))
    area_counts = np.bincount(labels, weights=areas, minlength=len(names))
    report = dict(mesh=str(args.mesh.resolve()), cameras=str(args.cameras.resolve()), faces=nfaces,
                  views=len(cameras), pixel_stride=args.pixel_stride, total_pixel_hits=hits,
                  faces_observed=int((nviews>0).sum()), faces_accepted=int(accepted.sum()),
                  faces_unseen=int((nviews==0).sum()), faces_ambiguous=int(((nviews>0)&~accepted).sum()),
                  area_observed_fraction=float(areas[nviews>0].sum()/areas.sum()),
                  area_accepted_fraction=float(areas[accepted].sum()/areas.sum()),
                  min_agreement=args.min_agreement, min_views=args.min_views, taxonomy=taxonomy,
                  class_order=names, faces_per_class={n:int(c) for n,c in zip(names,counts) if c},
                  area_per_class_native_units={n:float(c) for n,c in zip(names,area_counts) if c},
                  note='每视角每面一票；vote_agreement 是视角一致率，不是模型置信度或准确率；none 是未观察或不一致，不代表空气。')
    (args.out_dir / 'material_coverage.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'DMS 网格完成：{accepted.mean():.1%} 面片接受材质，{np.mean(nviews==0):.1%} 面片未观察；{args.out_dir}',flush=True)

if __name__ == '__main__':
    main()

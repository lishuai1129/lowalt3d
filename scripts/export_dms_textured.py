"""复用照片纹理烘焙器，导出苹果原始 DMS 类别的 GLB，不更改既有六类电磁契约。"""
import argparse
import json
import os
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('mesh', 'materials', 'cameras', 'images', 'geo_transform', 'out_dir', 'classes', 'pbr'):
        ap.add_argument('--'+name, required=True)
    ap.add_argument('--target_faces', type=int, default=1000000)
    ap.add_argument('--tile_m', type=float, default=100.)
    ap.add_argument('--tex', type=int, default=2048)
    ap.add_argument('--padding', type=int, default=4)
    ap.add_argument('--depth_scale', type=float, default=0.25)
    ap.add_argument('--depth_tol', type=float, default=0.02)
    ap.add_argument('--min_cos', type=float, default=0.15)
    ap.add_argument('--edge_frac', type=float, default=0.1)
    ap.add_argument('--blend_power', type=float, default=4.)
    ap.add_argument('--collision_ratio', type=float, default=0.1)
    ap.add_argument('--scale', type=float, default=1.)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--bake_device', choices=('cuda','cpu'), default='cuda')
    args = ap.parse_args()
    import numpy as np
    import export_textured_ue as exporter
    if args.tex < 64 or args.target_faces < 0 or not 0 <= args.collision_ratio <= 1:
        ap.error('贴图尺寸/目标面数/碰撞比例无效。')
    for name in ('mesh','materials','cameras','geo_transform','classes','pbr'):
        path = Path(getattr(args,name)).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        setattr(args,name,str(path))
    args.images, args.out_dir = str(Path(args.images).resolve()), str(Path(args.out_dir).resolve())
    class_order = Path(args.classes).read_text(encoding='utf-8').splitlines()
    if not class_order or class_order[0] != 'none' or len(set(class_order)) != len(class_order):
        raise ValueError('需要与 DMS taxonomy ID 顺序完全一致的 classes_dms.txt。')
    cameras = json.loads(Path(args.cameras).read_text(encoding='utf-8'))
    if not cameras:
        raise ValueError('相机表为空。')
    image_index = exporter.index_images(args.images)
    missing = [c['img_name'] for c in cameras if c['img_name'] not in image_index]
    if missing:
        raise ValueError(f'缺少 {len(missing)} 张去畸变照片。')
    # 既有 PGSR/烘焙器使用中心主点。检查差异，不能默默忽略明显非中心内参。
    principal_offset = max(max(abs(c.get('cx',c['width']/2)-c['width']/2),abs(c.get('cy',c['height']/2)-c['height']/2)) for c in cameras)
    if principal_offset > 2:
        raise ValueError(f'当前烘焙器仅支持中心主点，COLMAP 偏移 {principal_offset:.2f}px，需先适配。')
    V,F,classes = exporter.load_mesh_and_classes(args,class_order)
    geo = json.loads(Path(args.geo_transform).read_text(encoding='utf-8'))
    os.makedirs(args.out_dir,exist_ok=True)
    meta = exporter.export_tiles(V,F,classes,cameras,image_index,args,geo,class_order,args.out_dir)
    meta.update(material_source='Apple DMS46', taxonomy_ids='原始 taxonomy ID；none 是未观察/多视角不一致。',
                principal_point_max_offset_px=principal_offset,
                pbr_note='视觉粗糙度/金属度是类别近似值，不是 DMS 测量结果；没有推断电磁参数。')
    Path(args.out_dir,'tiles.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    coverage = [t['coverage'] for t in meta['tiles']]
    print(f'DMS 纹理导出完成：{len(coverage)} 块，平均纹理覆盖 {np.mean(coverage):.1%}：{args.out_dir}',flush=True)

if __name__ == '__main__':
    main()

"""在 DMS 标注前固定交付网格，支持仅清理或减面，保留原始 TSDF。"""
import argparse
import json
from pathlib import Path


def remove_zero_area_faces(mesh):
    # Also handles collinear triangles with three distinct indices.
    import numpy as np

    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)
    if not np.isfinite(vertices).all():
        raise ValueError('网格包含非有限顶点。')
    if len(triangles) and (triangles.min() < 0 or triangles.max() >= len(vertices)):
        raise ValueError('网格包含无效的三角面顶点索引。')

    bad = np.zeros(len(triangles), dtype=bool)
    batch_size = 250_000
    for start in range(0, len(triangles), batch_size):
        stop = min(start + batch_size, len(triangles))
        a, b, c = triangles[start:stop].T
        origin = vertices[a]
        normal = np.cross(vertices[b] - origin, vertices[c] - origin)
        bad[start:stop] = (normal == 0).all(axis=1)

    removed = int(bad.sum())
    if removed:
        mesh.remove_triangles_by_mask(bad)
    return removed


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mesh',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--target-faces',type=int,default=1000000,help='减面目标，0 表示保留清理后的全部有效三角面。')
    args=ap.parse_args()
    if args.mesh.resolve()==args.out.resolve() or args.target_faces<0:
        ap.error('输出必须与原始网格分离，目标面数不能为负。')
    import open3d as o3d
    mesh = o3d.io.read_triangle_mesh(str(args.mesh))
    original_faces = len(mesh.triangles)
    if not original_faces:
        raise ValueError('原始网格为空。')
    zero_area_before = remove_zero_area_faces(mesh)
    mesh.remove_duplicated_triangles()
    mesh.remove_unreferenced_vertices()
    prepared_faces = len(mesh.triangles)
    if not prepared_faces:
        raise ValueError('原始网格没有有效三角面。')

    decimated = 0 < args.target_faces < prepared_faces
    zero_area_after = 0
    if decimated:
        mesh = mesh.simplify_quadric_decimation(args.target_faces)
        zero_area_after = remove_zero_area_faces(mesh)
        mesh.remove_duplicated_triangles()
        mesh.remove_unreferenced_vertices()
    if not mesh.has_triangles():
        raise ValueError('准备交付网格后没有有效三角面。')
    mesh.compute_vertex_normals()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    if not o3d.io.write_triangle_mesh(str(args.out),mesh):
        raise RuntimeError('网格写出失败。')
    report=dict(source=str(args.mesh.resolve()),out=str(args.out.resolve()),original_faces=original_faces,
                delivery_faces=len(mesh.triangles),vertices=len(mesh.vertices),target_faces=args.target_faces,
                decimated=decimated,faces_before_decimation=prepared_faces,
                zero_area_faces_removed_before=zero_area_before,zero_area_faces_removed_after=zero_area_after,
                note='在材质投影前固定交付网格。后续 CSV 与该网格逐面对应。')
    args.out.with_suffix('.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'DMS 展示网格：{original_faces} → {len(mesh.triangles)} 面：{args.out}',flush=True)

if __name__=='__main__':
    main()

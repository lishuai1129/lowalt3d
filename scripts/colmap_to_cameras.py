"""将 COLMAP 的真实内参和位姿转换为本项目共享相机 JSON，保留 cx/cy。"""
import argparse
import json
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--sparse', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    import numpy as np
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'repos' / 'pgsr'))
    from scene.colmap_loader import read_extrinsics_binary, read_intrinsics_binary, qvec2rotmat
    extrinsics = read_extrinsics_binary(str(args.sparse / 'images.bin'))
    intrinsics = read_intrinsics_binary(str(args.sparse / 'cameras.bin'))
    cameras = []
    for image_id, extr in sorted(extrinsics.items(), key=lambda x: x[1].name):
        intr = intrinsics[extr.camera_id]
        if intr.model == 'PINHOLE':
            fx, fy, cx, cy = intr.params
        elif intr.model == 'SIMPLE_PINHOLE':
            fx, cx, cy = intr.params
            fy = fx
        else:
            raise ValueError(f'必须使用去畸变后的 PINHOLE 相机，实际为 {intr.model}')
        world_to_camera = qvec2rotmat(extr.qvec)
        rotation = world_to_camera.T
        center = -rotation @ np.asarray(extr.tvec)
        cameras.append(dict(id=int(image_id), img_name=Path(extr.name).stem, width=int(intr.width), height=int(intr.height),
                            fx=float(fx), fy=float(fy), cx=float(cx), cy=float(cy),
                            rotation=rotation.tolist(), position=center.tolist()))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(cameras, indent=2), encoding='utf-8')
    print(f'共享相机表：{len(cameras)} 张；保留 COLMAP 主点 cx/cy：{args.out}')

if __name__ == '__main__':
    main()

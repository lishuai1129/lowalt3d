"""离线单目法向先验推理：为 PGSR 训练生成与相机系对齐的 16-bit 表面法向图。

背景：PGSR 的多视角 NCC 与深度-法向自监督在弱纹理白墙、深阴影和反光玻璃上梯度极弱，
容易产生波浪墙面与玻璃穿孔。本脚本在训练前对去畸变图批量运行单目法向基础模型，
将预测法向统一换算到 PGSR OpenCV 相机坐标系（+X右/+Y下/+Z前，朝向相机即正面 n_z < 0），
无损编码为 16-bit PNG 存盘，供 train.py 训练阶段按需加载（不增显存占用）。

支持后端：
  - dsine        （默认，轻量高效，torch.hub 加载 hugoycj/DSINE-hub 或本地 hub 目录）
  - stablenormal （扩散模型先验，torch.hub 加载 Stable-X/StableNormal）
  - marigold     （HuggingFace diffusers MarigoldNormalsPipeline）
  - metric3d     （torch.hub 加载 yvanyin/metric3d，取其法向分支）

用法（在仓库根目录下）：
  python scripts\\infer_normals.py ^
    --images data\\<SCENE>\\images ^
    --out-dir outputs\\<SCENE>\\normals ^
    --backend dsine --max-image-size 1024 --resume

自检：
  python scripts\\infer_normals.py --selfcheck
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

EXTENSIONS = {'.jpg', '.jpeg', '.png', '.tif', '.tiff'}


def opengl_to_pgsr_camera_normal(normal_hwc):
    """OpenGL 相机系（+X右/+Y上/+Z朝相机）→ PGSR OpenCV 相机系（+X右/+Y下/+Z前，法向朝相机 n_z<0）。"""
    import numpy as np
    n = np.asarray(normal_hwc, dtype=np.float32).copy()
    n[..., 1] = -n[..., 1]
    n[..., 2] = -n[..., 2]
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    return n / np.maximum(norm, 1e-8)


def opencv_away_to_pgsr_camera_normal(normal_hwc):
    """OpenCV 背离相机系（DSINE 默认：+X右/+Y下/+Z前，法向背离相机 n_z>0）→ PGSR 朝相机系（-1,-1,-1）。"""
    import numpy as np
    n = -np.asarray(normal_hwc, dtype=np.float32)
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    return n / np.maximum(norm, 1e-8)


def encode_normal_u16(normal_hwc):
    """单位法向 [-1, 1]（H, W, 3，顺序 nx, ny, nz）→ uint16 [0, 65535]。"""
    import numpy as np
    n = np.asarray(normal_hwc, dtype=np.float32)
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    n = n / np.maximum(norm, 1e-8)
    u16 = np.rint(np.clip((n + 1.0) * 0.5, 0.0, 1.0) * 65535.0).astype(np.uint16)
    return u16


def decode_normal_u16(u16_hwc):
    """uint16 [0, 65535] → 单位法向 [-1, 1]（H, W, 3）。"""
    import numpy as np
    n = u16_hwc.astype(np.float32) / 65535.0 * 2.0 - 1.0
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    return n / np.maximum(norm, 1e-8)


def save_normal_png16(path, normal_hwc):
    """以 RGB 通道顺序（R=nx, G=ny, B=nz）保存 16-bit 无损 PNG。"""
    import cv2
    u16_rgb = encode_normal_u16(normal_hwc)
    ok = cv2.imwrite(str(path), u16_rgb[:, :, ::-1])
    if not ok:
        raise RuntimeError(f'写入 16-bit 法向 PNG 失败：{path}')


def load_normal_png16(path):
    """读取由 save_normal_png16 写出的 16-bit 法向 PNG，返回 float32 单位法向 (H, W, 3)。"""
    import cv2
    import numpy as np
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.ndim != 3 or raw.shape[2] < 3:
        raise ValueError(f'无法读取法向图：{path}')
    rgb = raw[:, :, :3][:, :, ::-1]
    if rgb.dtype == np.uint16:
        return decode_normal_u16(rgb)
    n = rgb.astype(np.float32) / 255.0 * 2.0 - 1.0
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-8)


def normal_to_preview_rgb(normal_hwc):
    """将 PGSR 相机系法向转为常规易读伪彩（转回 OpenGL 方向显示：正面偏蓝、向上偏绿、向右偏红）。"""
    import numpy as np
    vis = np.asarray(normal_hwc, dtype=np.float32).copy()
    vis[..., 1] = -vis[..., 1]
    vis[..., 2] = -vis[..., 2]
    return np.clip(np.rint((vis + 1.0) * 127.5), 0, 255).astype(np.uint8)


def _pad_to_multiple(img_np, multiple):
    import numpy as np
    h, w = img_np.shape[:2]
    ph = (multiple - h % multiple) % multiple
    pw = (multiple - w % multiple) % multiple
    if ph == 0 and pw == 0:
        return img_np, (h, w)
    padded = np.pad(img_np, ((0, ph), (0, pw), (0, 0)), mode='edge')
    return padded, (h, w)


class NormalEstimator:
    """统一封装多种单目法向后端，输出均为 PGSR OpenCV 相机系法向 (H, W, 3)。"""

    def __init__(self, backend, device, model_id=None, hub_dir=None, convention='auto'):
        self.backend = backend
        self.device = device
        self.model_id = model_id
        self.hub_dir = hub_dir
        self.convention = convention
        self.model = None
        self.pipe = None
        self._load()

    def _load(self):
        import torch
        if self.hub_dir:
            torch.hub.set_dir(str(self.hub_dir))

        if self.backend == 'dsine':
            repo = self.model_id or 'hugoycj/DSINE-hub'
            source = 'local' if Path(repo).exists() else 'github'
            self.model = torch.hub.load(repo, 'DSINE', trust_repo=True, source=source, skip_validation=True)
            if hasattr(self.model, 'to'):
                self.model = self.model.to(self.device)
            if hasattr(self.model, 'eval'):
                self.model.eval()
            if self.convention == 'auto':
                # 实测 DSINE-hub 输出为 OpenCV 背离相机系，与 PGSR rendered_normal 三轴全反号（余弦 0.89+）
                self.convention = 'opencv_away'

        elif self.backend == 'stablenormal':
            repo = self.model_id or 'Stable-X/StableNormal'
            source = 'local' if Path(repo).exists() else 'github'
            self.pipe = torch.hub.load(
                repo, 'StableNormal_turbo', trust_repo=True, source=source,
                skip_validation=True, yoso_version='yoso-normal-v1-8-1',
            )
            if hasattr(self.pipe, 'to'):
                self.pipe = self.pipe.to(self.device)
            if self.convention == 'auto':
                self.convention = 'opengl'

        elif self.backend == 'marigold':
            from diffusers import MarigoldNormalsPipeline
            repo = self.model_id or 'prs-eth/marigold-normals-lcm-v0-1'
            dtype = torch.float16 if self.device == 'cuda' else torch.float32
            self.pipe = MarigoldNormalsPipeline.from_pretrained(repo, torch_dtype=dtype).to(self.device)
            if self.convention == 'auto':
                self.convention = 'opengl'

        elif self.backend == 'metric3d':
            repo = self.model_id or 'yvanyin/metric3d'
            source = 'local' if Path(repo).exists() else 'github'
            self.model = torch.hub.load(
                repo, 'metric3d_vit_large', pretrain=True, trust_repo=True, source=source, skip_validation=True,
            )
            self.model = self.model.to(self.device).eval()
            if self.convention == 'auto':
                self.convention = 'opengl'

        else:
            raise ValueError(f'不支持的后端：{self.backend}')

    def predict(self, pil_img):
        import numpy as np
        import torch

        if self.backend == 'dsine':
            with torch.inference_mode():
                if hasattr(self.model, 'infer_pil'):
                    out = self.model.infer_pil(pil_img)
                    if isinstance(out, torch.Tensor):
                        arr = out.detach().cpu().numpy()
                    else:
                        arr = np.asarray(out, dtype=np.float32)
                    if arr.ndim == 4:
                        arr = arr[0]
                    if arr.shape[0] == 3 and arr.shape[-1] != 3:
                        arr = arr.transpose(1, 2, 0)
                else:
                    rgb = np.asarray(pil_img, dtype=np.float32) / 255.0
                    rgb, (oh, ow) = _pad_to_multiple(rgb, 32)
                    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
                    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
                    t = torch.from_numpy(((rgb - mean) / std).transpose(2, 0, 1))[None].to(self.device)
                    pred = self.model(t)
                    if isinstance(pred, (list, tuple)):
                        pred = pred[-1]
                    arr = pred[0, :3, :oh, :ow].detach().cpu().numpy().transpose(1, 2, 0)

        elif self.backend == 'stablenormal':
            with torch.inference_mode():
                res = self.pipe(pil_img)
                if hasattr(res, 'convert'):
                    arr = np.asarray(res.convert('RGB'), dtype=np.float32) / 127.5 - 1.0
                elif isinstance(res, dict) and 'prediction' in res:
                    arr = np.asarray(res['prediction'], dtype=np.float32)
                else:
                    arr = np.asarray(res, dtype=np.float32)
                if arr.ndim == 4:
                    arr = arr[0]
                if arr.shape[0] == 3 and arr.shape[-1] != 3:
                    arr = arr.transpose(1, 2, 0)

        elif self.backend == 'marigold':
            with torch.inference_mode():
                res = self.pipe(pil_img)
                arr = np.asarray(res.prediction[0], dtype=np.float32)
                if arr.shape[0] == 3 and arr.shape[-1] != 3:
                    arr = arr.transpose(1, 2, 0)

        elif self.backend == 'metric3d':
            import cv2
            rgb = np.asarray(pil_img, dtype=np.float32)
            oh, ow = rgb.shape[:2]
            in_h, in_w = 616, 1064
            scale = min(in_h / oh, in_w / ow)
            nh, nw = int(round(oh * scale)), int(round(ow * scale))
            resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
            pad_h, pad_w = in_h - nh, in_w - nw
            top, bottom = pad_h // 2, pad_h - pad_h // 2
            left, right = pad_w // 2, pad_w - pad_w // 2
            padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=[123.675, 116.28, 103.53])
            mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
            std = np.array([58.395, 57.12, 57.375], dtype=np.float32)
            t = torch.from_numpy(((padded - mean) / std).transpose(2, 0, 1))[None].to(self.device)
            with torch.inference_mode():
                _, _, output_dict = self.model.inference({'input': t})
                norm_out = output_dict['prediction_normal'][0, :3].detach().cpu().numpy().transpose(1, 2, 0)
            cropped = norm_out[top:in_h - bottom, left:in_w - right]
            arr = cv2.resize(cropped, (ow, oh), interpolation=cv2.INTER_LINEAR)

        else:
            raise ValueError(f'未知后端：{self.backend}')

        arr = np.asarray(arr, dtype=np.float32)
        if self.convention == 'opengl':
            arr = opengl_to_pgsr_camera_normal(arr)
        elif self.convention == 'opencv_away':
            arr = opencv_away_to_pgsr_camera_normal(arr)
        else:
            arr = arr / np.maximum(np.linalg.norm(arr, axis=-1, keepdims=True), 1e-8)
        return arr


def _selfcheck():
    import tempfile
    import numpy as np

    # 1. 验证 OpenGL → PGSR OpenCV 坐标系转换（与 PGSR depth_pcd2normal 解析法向对照）
    # 正对相机墙面：OpenGL (0, 0, +1) -> PGSR (0, 0, -1)
    # 水平地面朝上：OpenGL (0, +1, 0) -> PGSR (0, -1, 0)
    # 朝右竖直面：  OpenGL (+1, 0, 0) -> PGSR (+1, 0, 0)
    gl_normals = np.array([[[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]], dtype=np.float32)
    pgsr_normals = opengl_to_pgsr_camera_normal(gl_normals)
    expected = np.array([[[0.0, 0.0, -1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]]], dtype=np.float32)
    assert np.allclose(pgsr_normals, expected, atol=1e-6), f'坐标系转换不符：{pgsr_normals}'

    # 用合成深度图手算 PGSR depth_pcd2normal 公式，确认完全一致
    H, W = 16, 16
    fx = fy = 100.0
    cx, cy = W * 0.5, H * 0.5
    xx, yy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    # 场景 A：正对相机平面 z = 5.0
    z_wall = np.full((H, W), 5.0, dtype=np.float32)
    pts_wall = np.stack([(xx - cx) / fx * z_wall, (yy - cy) / fy * z_wall, z_wall], axis=-1)
    lr = pts_wall[1:-1, 2:] - pts_wall[1:-1, :-2]
    bt = pts_wall[:-2, 1:-1] - pts_wall[2:, 1:-1]
    n_wall = np.cross(lr, bt)
    n_wall /= np.linalg.norm(n_wall, axis=-1, keepdims=True)
    assert np.allclose(n_wall[H // 2, W // 2], [0.0, 0.0, -1.0], atol=1e-5), n_wall[H // 2, W // 2]

    # 场景 B：水平地面 y_cam = +2.0（相机水平朝前看下方地面，y_pixel > cy 时 z = 2 * fy / (y - cy)）
    yy_g = np.clip(yy - cy, 1.0, None)
    z_floor = 2.0 * fy / yy_g
    pts_floor = np.stack([(xx - cx) / fx * z_floor, (yy - cy) / fy * z_floor, z_floor], axis=-1)
    lr_f = pts_floor[H - 4:H - 2, 2:] - pts_floor[H - 4:H - 2, :-2]
    bt_f = pts_floor[H - 5:H - 3, 1:-1] - pts_floor[H - 3:H - 1, 1:-1]
    n_floor = np.cross(lr_f, bt_f)
    n_floor /= np.linalg.norm(n_floor, axis=-1, keepdims=True)
    assert np.allclose(n_floor[0, W // 2], [0.0, -1.0, 0.0], atol=1e-4), n_floor[0, W // 2]

    # 2. 验证 16-bit PNG 往返编解码精度（最大角度误差 < 0.01°）
    rng = np.random.default_rng(42)
    rand_n = rng.normal(size=(64, 64, 3)).astype(np.float32)
    rand_n[..., 2] = -np.abs(rand_n[..., 2]) - 0.1
    rand_n /= np.linalg.norm(rand_n, axis=-1, keepdims=True)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / 'test_normal.png'
        save_normal_png16(p, rand_n)
        dec = load_normal_png16(p)
    diff_norm = np.linalg.norm(rand_n.astype(np.float64) - dec.astype(np.float64), axis=-1)
    sum_norm = np.linalg.norm(rand_n.astype(np.float64) + dec.astype(np.float64), axis=-1)
    max_deg = float(np.degrees(2.0 * np.arctan2(diff_norm, sum_norm)).max())
    assert max_deg < 0.01, f'16-bit 编解码误差过大：{max_deg:.4f}°'
    print(f'infer_normals selfcheck OK（坐标系与 PGSR 对齐；16-bit PNG 最大误差 {max_deg:.5f}°）')


def main():
    ap = argparse.ArgumentParser(description='离线单目法向先验推理（输出 PGSR 相机系 16-bit PNG）')
    ap.add_argument('--images', type=Path, help='去畸变图目录（data/<SCENE>/images）')
    ap.add_argument('--out-dir', type=Path, help='输出目录（将生成 normals_16bit/、previews/ 与清单）')
    ap.add_argument('--backend', choices=('dsine', 'stablenormal', 'marigold', 'metric3d'), default='dsine',
                    help='单目法向后端（默认 dsine，轻量且对白墙/玻璃平整度极佳）')
    ap.add_argument('--model-id', type=str, default=None, help='可选：覆盖默认 HuggingFace/torch.hub 仓库或本地目录')
    ap.add_argument('--hub-dir', type=Path, default=None, help='可选：指定 torch.hub 缓存目录')
    ap.add_argument('--convention', choices=('auto', 'opencv_away', 'opengl', 'opencv'), default='auto',
                    help='模型原始法向坐标系（auto：dsine 用 opencv_away，其余用 opengl，均统一转 PGSR 朝相机系）')
    ap.add_argument('--max-image-size', type=int, default=1024,
                    help='推理时长边缩放上限（像素）；输出保持该分辨率，训练加载时按需对齐相机分辨率')
    ap.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    ap.add_argument('--preview-count', type=int, default=6, help='输出前 N 张对照预览图')
    ap.add_argument('--resume', action='store_true', help='跳过已完成且校验通过的法向图')
    ap.add_argument('--selfcheck', action='store_true', help='运行坐标系与 16-bit 编解码合成自检')
    args = ap.parse_args()

    if args.selfcheck:
        _selfcheck()
        return

    if not args.images or not args.out_dir:
        ap.error('需要 --images 和 --out-dir。')
    if args.max_image_size < 64:
        ap.error('--max-image-size 不能小于 64。')

    import cv2
    import numpy as np
    import torch
    from PIL import Image

    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('要求 CUDA，但当前环境无可用 GPU。')

    images = sorted(p for p in args.images.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not images:
        ap.error(f'图像目录为空：{args.images}')
    if len({p.stem.casefold() for p in images}) != len(images):
        ap.error('存在同名不同扩展名照片，无法一图一法向文件。')

    signature = dict(
        backend=args.backend,
        model_id=args.model_id or 'default',
        convention=args.convention,
        max_image_size=args.max_image_size,
        images=[dict(name=p.name, size=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns) for p in images],
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    normals_dir = args.out_dir / 'normals_16bit'
    previews_dir = args.out_dir / 'previews'
    normals_dir.mkdir(exist_ok=True)
    previews_dir.mkdir(exist_ok=True)

    manifest_path = args.out_dir / 'normals_manifest.json'
    if manifest_path.exists():
        prev = json.loads(manifest_path.read_text(encoding='utf-8'))
        if prev.get('signature') != signature:
            raise ValueError('输入或法向推理参数已变化，请使用新的输出目录。')
    elif args.resume and any(normals_dir.iterdir()):
        raise ValueError('无来源清单的旧法向输出不能直接续跑。')

    manifest_path.write_text(json.dumps(dict(
        signature=signature,
        status='running',
        convention='pgsr_opencv_toward_cam',
    ), ensure_ascii=False, indent=2), encoding='utf-8')

    estimator = None
    nz_means = []
    for idx, path in enumerate(images, 1):
        out_path = normals_dir / f'{path.stem}.png'
        reused = False
        if args.resume and out_path.exists():
            raw = cv2.imread(str(out_path), cv2.IMREAD_UNCHANGED)
            if raw is not None and raw.ndim == 3 and raw.shape[2] == 3 and raw.dtype == np.uint16:
                reused = True
                dec = decode_normal_u16(raw[:, :, ::-1])
                nz_means.append(float(dec[..., 2].mean()))

        if not reused:
            if estimator is None:
                estimator = NormalEstimator(
                    backend=args.backend,
                    device=args.device,
                    model_id=args.model_id,
                    hub_dir=args.hub_dir,
                    convention=args.convention,
                )
            with Image.open(path) as im:
                original = im.convert('RGB')
            ow, oh = original.size
            scale = min(1.0, args.max_image_size / max(ow, oh))
            tw, th = max(16, int(round(ow * scale))), max(16, int(round(oh * scale)))
            working = original.resize((tw, th), Image.Resampling.LANCZOS) if scale < 1.0 else original
            pred_n = estimator.predict(working)
            if pred_n.shape[:2] != (th, tw):
                pred_n = cv2.resize(pred_n, (tw, th), interpolation=cv2.INTER_LINEAR)
                pred_n /= np.maximum(np.linalg.norm(pred_n, axis=-1, keepdims=True), 1e-8)
            save_normal_png16(out_path, pred_n)
            nz_mean = float(pred_n[..., 2].mean())
            nz_means.append(nz_mean)
            if idx == 1 and nz_mean > 0.0:
                print(f'[警告] 首图平均 n_z={nz_mean:+.3f} > 0，与 PGSR 朝相机约定（n_z<0）相反，请检查 --convention。',
                      flush=True)

            if idx <= args.preview_count:
                vis_n = Image.fromarray(normal_to_preview_rgb(pred_n))
                left = working.copy()
                left.thumbnail((800, 800))
                vis_n.thumbnail((800, 800))
                joined = Image.new('RGB', (left.width + vis_n.width, max(left.height, vis_n.height)))
                joined.paste(left, (0, 0))
                joined.paste(vis_n, (left.width, 0))
                joined.save(previews_dir / f'{path.stem}.png')

        print(f'Normals {idx}/{len(images)} {path.name}' + (' [续跑]' if reused else ''), flush=True)

    mean_nz_all = float(sum(nz_means) / max(len(nz_means), 1))
    report = dict(
        signature=signature,
        status='complete',
        convention='pgsr_opencv_toward_cam',
        image_count=len(images),
        mean_nz=round(mean_nz_all, 4),
        normals_dir=str(normals_dir),
    )
    manifest_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'法向先验推理完成：{normals_dir}（全局平均 n_z={mean_nz_all:+.3f}）', flush=True)


if __name__ == '__main__':
    main()

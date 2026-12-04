"""苹果 DMS46 推理：保留原始材质 taxonomy ID，并生成兼容六类管线的保守掩码。

官方模型只返回硬类别，不提供置信度。重叠切块使用类别票数融合，不伪造置信度。
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

DMS46_IDS = [1,2,3,4,5,6,7,8,9,10,11,12,13,15,16,17,18,19,20,21,23,24,26,27,29,30,32,33,34,35,36,37,38,39,41,43,44,46,47,48,49,50,51,52,53,56]
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.tif', '.tiff'}
# 不把 paint/brick/stone 等外观类别冒充混凝土基底；完整标签始终保存在 raw_masks。
DIRECT_MAPPING = {16: 1, 56: 2, 10: 3, 20: 4, 26: 5, 38: 0}


def starts(length, tile, overlap):
    if length <= tile:
        return [0]
    values = list(range(0, length - tile + 1, tile - overlap))
    if values[-1] != length - tile:
        values.append(length - tile)
    return values


def to_taxonomy(prediction):
    import numpy as np
    values = np.asarray(prediction)
    if values.dtype.kind not in 'iu' or values.size == 0 or values.min() < 0 or values.max() >= 46:
        raise ValueError('DMS 输出必须是 0–45 的模型通道 ID，不是 taxonomy ID。')
    return np.asarray(DMS46_IDS, dtype=np.uint8)[values]


def to_six(raw):
    import numpy as np
    lut = np.full(256, 255, np.uint8)
    for original, target in DIRECT_MAPPING.items():
        lut[original] = target
    return lut[raw]


def selfcheck():
    import numpy as np
    assert len(DMS46_IDS) == len(set(DMS46_IDS)) == 46
    assert to_taxonomy(np.array([9, 14, 18, 22, 45])) .tolist() == [10, 16, 20, 26, 56]
    assert to_six(np.array([10, 16, 20, 26, 56, 29, 3], np.uint8)).tolist() == [3, 1, 4, 5, 2, 255, 255]
    for height, width in ((240, 320), (512, 512), (769, 1025), (1536, 2048)):
        coverage = np.zeros((height, width), np.uint8)
        for y in starts(height, 512, 128):
            for x in starts(width, 512, 128):
                coverage[y:y+512, x:x+512] += 1
        assert coverage.min() >= 1 and coverage.max() <= 9
    try:
        to_taxonomy(np.array([46]))
    except ValueError:
        pass
    else:
        raise AssertionError('无效通道没有被拒绝。')
    print('DMS selfcheck OK：通道映射、六类保守映射、切块覆盖。')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--images', type=Path)
    ap.add_argument('--model', type=Path, default=Path('E:/rebuiuld3d/ml-dms-dataset/DMS46_v1.pt'))
    ap.add_argument('--taxonomy', type=Path, default=Path('E:/rebuiuld3d/ml-dms-dataset/taxonomy.json'))
    ap.add_argument('--out-dir', type=Path)
    ap.add_argument('--max-image-size', type=int, default=2048)
    ap.add_argument('--tile-size', type=int, default=512)
    ap.add_argument('--overlap', type=int, default=128)
    ap.add_argument('--batch-size', type=int, default=4)
    ap.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--selfcheck', action='store_true')
    args = ap.parse_args()
    if args.selfcheck:
        return selfcheck()
    if not args.images or not args.out_dir:
        ap.error('需要 --images 和 --out-dir。')
    if min(args.max_image_size, args.tile_size, args.batch_size) < 1 or not 0 <= args.overlap < args.tile_size:
        ap.error('尺寸和 batch-size 必须为正，overlap 应小于 tile-size。')
    import numpy as np
    import torch
    from PIL import Image
    from material_common import _DEFAULT_CLASS_ORDER

    images = sorted(p for p in args.images.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not images or len({p.stem.casefold() for p in images}) != len(images):
        ap.error('照片为空，或存在同名不同扩展名照片，无法生成一图一掩码。')
    taxonomy = json.loads(args.taxonomy.read_text(encoding='utf-8'))
    palette = np.asarray(taxonomy['srgb_colormap'], np.uint8)
    if len(taxonomy['names']) <= max(DMS46_IDS) or len(palette) != len(taxonomy['names']):
        ap.error('taxonomy.json 与 DMS46 模型不兼容。')
    model_hash = hashlib.sha256(args.model.read_bytes()).hexdigest()
    signature = dict(model_sha256=model_hash, taxonomy_sha256=hashlib.sha256(args.taxonomy.read_bytes()).hexdigest(),
                     max_image_size=args.max_image_size, tile_size=args.tile_size, overlap=args.overlap,
                     images=[dict(name=p.name, size=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns) for p in images])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out_dir / 'inference_manifest.json'
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding='utf-8'))
        if previous['signature'] != signature:
            raise ValueError('输入或推理参数发生变化，请使用新的输出目录。')
    elif args.resume and any(args.out_dir.iterdir()):
        raise ValueError('无来源清单的旧输出不能直接续跑。')
    manifest_path.write_text(json.dumps(dict(signature=signature, status='running'), ensure_ascii=False, indent=2), encoding='utf-8')
    folders = {name: args.out_dir / name for name in ('raw_masks', 'masks_six', 'previews')}
    for folder in folders.values():
        folder.mkdir(exist_ok=True)
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('要求 CUDA，但当前环境无可用 GPU。')
    torch.set_num_threads(8)
    model = torch.jit.load(str(args.model), map_location=args.device).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1,3,1,1) * 255
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1,3,1,1) * 255
    total = np.zeros(len(taxonomy['names']), np.int64)
    summaries = []
    for index, path in enumerate(images, 1):
        with Image.open(path) as im:
            original = im.convert('RGB')
        width, height = original.size
        raw_path = folders['raw_masks'] / f'{path.stem}.png'
        six_path = folders['masks_six'] / f'{path.stem}.png'
        reuse = False
        if args.resume and raw_path.exists() and six_path.exists():
            with Image.open(raw_path) as im:
                raw = np.asarray(im)
                reuse = im.size == original.size and raw.ndim == 2 and np.isin(raw, DMS46_IDS).all()
            with Image.open(six_path) as im:
                reuse = reuse and im.size == original.size and np.array_equal(np.asarray(im), to_six(raw))
        if not reuse:
            scale = min(1., args.max_image_size / max(width, height))
            working = original.resize((max(1, round(width*scale)), max(1, round(height*scale))), Image.Resampling.LANCZOS)
            image = np.asarray(working)
            h, w = image.shape[:2]
            coordinates = [(y,x) for y in starts(h,args.tile_size,args.overlap) for x in starts(w,args.tile_size,args.overlap)]
            votes = np.zeros((h,w,46), np.uint8)
            for first in range(0,len(coordinates),args.batch_size):
                batch_coords = coordinates[first:first+args.batch_size]
                patches, shapes = [], []
                for y,x in batch_coords:
                    patch = image[y:y+args.tile_size,x:x+args.tile_size]
                    ph,pw = patch.shape[:2]
                    shapes.append((ph,pw))
                    patch = np.pad(patch,((0,args.tile_size-ph),(0,args.tile_size-pw),(0,0)),mode='edge')
                    patches.append(patch.transpose(2,0,1))
                tensor = torch.from_numpy(np.stack(patches).copy()).float()
                tensor = ((tensor-mean)/std).to(args.device)
                with torch.inference_mode():
                    output = model(tensor)[0].detach().cpu().numpy()
                if output.ndim != 4 or output.shape[:2] != (len(batch_coords),1) or output.shape[2:] != (args.tile_size,args.tile_size):
                    raise ValueError(f'不支持的 DMS 输出形状：{output.shape}')
                if output.min() < 0 or output.max() >= 46:
                    raise ValueError('模型输出不是 DMS46 通道 ID。')
                for (y,x),(ph,pw),pred in zip(batch_coords,shapes,output[:,0]):
                    yy,xx = np.indices((ph,pw))
                    votes[y+yy,x+xx,pred[:ph,:pw].astype(np.int64)] += 1
            raw_small = to_taxonomy(votes.argmax(axis=2))
            raw = np.asarray(Image.fromarray(raw_small).resize((width,height),Image.Resampling.NEAREST))
            Image.fromarray(raw).save(raw_path)
            Image.fromarray(to_six(raw)).save(six_path)
            del votes
        counts = np.bincount(raw.ravel(),minlength=len(total))
        total += counts
        summaries.append(dict(image=path.name,width=width,height=height,
                              mapped_six_fraction=float(np.mean(to_six(raw)!=255)),
                              materials={taxonomy['shortnames'][i]:int(c) for i,c in enumerate(counts) if c}))
        if index <= 6:
            preview = Image.fromarray(palette[raw])
            preview.thumbnail((800,800))
            left = original.copy(); left.thumbnail((800,800))
            joined = Image.new('RGB',(left.width+preview.width,left.height))
            joined.paste(left,(0,0)); joined.paste(preview,(left.width,0))
            joined.save(folders['previews']/f'{path.stem}.png')
        print(f'DMS {index}/{len(images)} {path.name}'+(' [续跑]' if reuse else ''),flush=True)
    report = dict(signature=signature,status='complete',image_count=len(images),model_channels=DMS46_IDS,
                  taxonomy=taxonomy,class_order_six=_DEFAULT_CLASS_ORDER,direct_mapping=DIRECT_MAPPING,
                  notes=['raw_masks 为原始 taxonomy ID，不是 0–45 通道。',
                         'masks_six 中 255 表示无法可靠对应；paint/brick/stone 不冒充 concrete。',
                         '官方模型无置信度；切块融合结果不代表经过验证的航拍识别准确率。'],
                  pixels_per_material={taxonomy['shortnames'][i]:int(c) for i,c in enumerate(total) if c},images=summaries)
    manifest_path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'DMS 完成：{args.out_dir}',flush=True)

if __name__ == '__main__':
    main()

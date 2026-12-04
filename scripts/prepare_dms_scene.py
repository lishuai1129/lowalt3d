"""在独立目录准备 DMS 重建场景：保留原图，COLMAP 求位姿并去畸变。"""
import argparse
import json
import os
import shutil
import struct
import subprocess
import time
from pathlib import Path

EXTENSIONS = {'.jpg', '.jpeg', '.png', '.tif', '.tiff'}

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, required=True)
    ap.add_argument('--scene', type=Path, required=True)
    ap.add_argument('--colmap', type=Path, required=True)
    ap.add_argument('--max-image-size', type=int, default=2400)
    args = ap.parse_args()
    source, scene, colmap = (p.resolve() for p in (args.source, args.scene, args.colmap))
    if source == scene or source in scene.parents or scene in source.parents:
        ap.error('场景工作目录必须与原图目录分离，不能嵌套。')
    images = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if len(images) < 3:
        ap.error('至少需要三张照片。')
    scene.mkdir(parents=True, exist_ok=True)
    logs = scene / 'logs'
    logs.mkdir(exist_ok=True)
    state_path = scene / 'preparation.json'
    manifest = [{'name': p.name, 'size': p.stat().st_size, 'mtime_ns': p.stat().st_mtime_ns} for p in images]
    signature = {'source': str(source), 'images': manifest, 'max_image_size': args.max_image_size, 'colmap': str(colmap)}
    state = json.loads(state_path.read_text(encoding='utf-8')) if state_path.exists() else {'signature': signature, 'completed': []}
    if state['signature'] != signature:
        raise ValueError('续跑输入与已有记录不同，请使用新的场景工作目录。')
    def save():
        state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding='utf-8')
    save()
    input_dir = scene / 'input'
    input_dir.mkdir(exist_ok=True)
    for p in images:
        dest = input_dir / p.name
        if dest.exists():
            if dest.stat().st_size != p.stat().st_size:
                raise ValueError(f'拒绝覆盖不同的工作副本：{dest}')
        else:
            shutil.copy2(p, dest)
    print(f'原图已保留；工作副本 {len(images)} 张：{input_dir}', flush=True)
    env = os.environ.copy()
    env['PATH'] = str(colmap.parent) + os.pathsep + env.get('PATH', '')
    env['QT_PLUGIN_PATH'] = str(colmap.parent.parent / 'plugins')
    def run(stage, command):
        if stage in state['completed']:
            print(f'[跳过已完成] {stage}', flush=True)
            return
        state.update(status='running', stage=stage, started=time.time())
        save()
        log = logs / f'{stage}.log'
        print(f'[{stage}] 日志：{log}', flush=True)
        with log.open('w', encoding='utf-8') as fp:
            fp.write(subprocess.list2cmdline([str(c) for c in command]) + '\n')
            fp.flush()
            result = subprocess.run([str(c) for c in command], stdout=fp, stderr=subprocess.STDOUT, env=env)
        if result.returncode:
            state.update(status='failed', returncode=result.returncode)
            save()
            raise RuntimeError(f'{stage} 失败，见 {log}')
        state['completed'].append(stage)
        state.update(status='completed', finished=time.time())
        save()
        print(f'[完成] {stage}', flush=True)
    database = scene / 'database.db'
    raw_sparse = scene / 'sfm'
    raw_sparse.mkdir(exist_ok=True)
    run('features', [colmap, 'feature_extractor', '--database_path', database, '--image_path', input_dir,
        '--ImageReader.single_camera', '1', '--ImageReader.camera_model', 'OPENCV',
        '--FeatureExtraction.use_gpu', '1', '--FeatureExtraction.max_image_size', args.max_image_size])
    run('matching', [colmap, 'exhaustive_matcher', '--database_path', database,
        '--FeatureMatching.use_gpu', '1', '--ExhaustiveMatching.block_size', '25'])
    run('mapping', [colmap, 'mapper', '--database_path', database, '--image_path', input_dir,
        '--output_path', raw_sparse, '--Mapper.ba_global_function_tolerance', '0.000001'])
    models = []
    for path in raw_sparse.iterdir():
        if path.is_dir() and (path / 'images.bin').exists():
            with (path / 'images.bin').open('rb') as fp:
                count = struct.unpack('<Q', fp.read(8))[0]
            models.append((count, path))
    if not models:
        raise RuntimeError('COLMAP 没有生成可用稀疏模型。')
    count, model = max(models, key=lambda x: x[0])
    state.update(registered_images=count, input_images=len(images), selected_model=str(model))
    save()
    if count / len(images) < 0.8:
        raise RuntimeError(f'只注册了 {count}/{len(images)} 张，暂不输出残缺场景，需先诊断匹配。')
    run('undistortion', [colmap, 'image_undistorter', '--image_path', input_dir, '--input_path', model,
        '--output_path', scene, '--output_type', 'COLMAP', '--max_image_size', args.max_image_size])
    # 当前本地 PGSR 读取 sparse/*.bin；兼容 COLMAP 的 sparse/0/*.bin 输出。
    sparse = scene / 'sparse'
    for name in ('cameras.bin', 'images.bin', 'points3D.bin'):
        if not (sparse / name).exists() and (sparse / '0' / name).exists():
            shutil.copy2(sparse / '0' / name, sparse / name)
        if not (sparse / name).exists():
            raise RuntimeError(f'缺少去畸变模型文件：{sparse / name}')
    state['status'] = 'ready_for_training'
    save()
    print(f'COLMAP 完成：{count}/{len(images)} 张；训练场景：{scene}', flush=True)

if __name__ == '__main__':
    main()

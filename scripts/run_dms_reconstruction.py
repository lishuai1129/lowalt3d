"""可断点续跑的航拍重建：COLMAP → 苹果 DMS → (可选法向先验) → PGSR → TSDF → DMS 网格 → 照片纹理 GLB。

仅在独立场景/输出目录创建结果，不覆盖原图，默认不启用新增几何先验，不破坏既有六类契约。
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    scripts, pgsr = root/'scripts', root/'repos'/'pgsr'
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, required=True)
    ap.add_argument('--scene', type=Path, required=True)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--colmap', type=Path, default=root/'tools'/'COLMAP'/'bin'/'colmap.exe')
    ap.add_argument('--iterations', type=int, default=30000)
    ap.add_argument('--resolution', type=int, default=2)
    ap.add_argument('--max-points', type=int, default=0, help='0 保持 PGSR 默认上限；显存受限时可明确限制新增点。')
    ap.add_argument('--multi-view-samples', type=int, default=102400)
    ap.add_argument('--voxel-m', type=float, default=0.10)
    ap.add_argument('--max-depth', type=float, default=10., help='COLMAP 原始单位；远景截断，避免异常远深度生成巨量 TSDF。')
    ap.add_argument('--target-faces', type=int, default=1000000)
    ap.add_argument('--tex', type=int, default=2048)
    ap.add_argument('--use-geo-priors', action='store_true',
                    help='启用 PGSR 语义与几何先验（单目法向 + 重力轴软正交 + 语义法向平滑 + 玻璃保护）')
    ap.add_argument('--skip-mono-normal', action='store_true',
                    help='配合 --use-geo-priors：跳过离线单目法向模型，仅启用重力轴 + DMS 平滑 + 玻璃保护')
    ap.add_argument('--normal-backend', choices=('dsine', 'stablenormal', 'marigold', 'metric3d'), default='dsine')
    ap.add_argument('--normal-max-size', type=int, default=1024)
    ap.add_argument('--mono-normal-weight', type=float, default=0.04)
    ap.add_argument('--gravity-ortho-weight', type=float, default=0.03)
    ap.add_argument('--normal-tv-weight', type=float, default=0.02)
    ap.add_argument('--glass-ncc-scale', type=float, default=0.2)
    ap.add_argument('--sharp-mesh', action='store_true',
                    help='启用模块三：TSDF 重力+主墙轴对齐、多视角深度滤波、天空剔除与保锐边双边网格精修')
    ap.add_argument('--stop-after', choices=('colmap','dms','normals','train','mesh','projection','export'), default='export')
    args = ap.parse_args()
    if args.iterations < 8000 or args.resolution < 1 or args.voxel_m <= 0 or args.max_points < 0 or args.multi_view_samples < 1 or not 0 < args.max_depth < 65:
        ap.error('PGSR 平面/多视角约束从 7000 步开始；至少训练 8000 步，分辨率/体素尺寸为正。')
    args.source, args.scene, args.out_dir = (p.resolve() for p in (args.source,args.scene,args.out_dir))
    if args.source == args.scene or args.source == args.out_dir or args.scene == args.out_dir:
        ap.error('原图、场景与模型输出必须是三个不同目录。')
    out = args.out_dir
    out.mkdir(parents=True,exist_ok=True)
    logs = out/'logs'; logs.mkdir(exist_ok=True)
    state_path = out/'reconstruction.json'
    prior_keys = {'use_geo_priors','skip_mono_normal','normal_backend','normal_max_size',
                  'mono_normal_weight','gravity_ortho_weight','normal_tv_weight','glass_ncc_scale'}
    signature = {
        k: str(v) if isinstance(v, Path) else v
        for k, v in vars(args).items()
        if k != 'stop_after'
        and (args.use_geo_priors or k not in prior_keys)
        and (args.sharp_mesh or k != 'sharp_mesh')
    }
    state = json.loads(state_path.read_text(encoding='utf-8')) if state_path.exists() else dict(signature=signature, completed=[])
    if state['signature'] != signature:
        raise ValueError('输入或重建参数变化，拒绝混用已有结果，请用新的输出目录。')
    env = os.environ.copy()
    env['PYTHONUNBUFFERED']='1'
    env['TORCH_CUDA_ARCH_LIST']='12.0'
    env['OMP_NUM_THREADS']='8'
    env['OPENBLAS_NUM_THREADS']='8'
    def save():
        state_path.write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding='utf-8')
    def run(stage, command, cwd=root):
        if stage in state['completed']:
            print(f'[跳过已完成] {stage}',flush=True)
            return
        state.update(status='running',stage=stage,started=time.time())
        save()
        log = logs/f'{stage}.log'
        print(f'[{stage}] 日志：{log}',flush=True)
        with log.open('a',encoding='utf-8') as fp:
            fp.write('\n'+subprocess.list2cmdline([str(c) for c in command])+'\n'); fp.flush()
            result = subprocess.run([str(c) for c in command],cwd=str(cwd),env=env,stdout=fp,stderr=subprocess.STDOUT)
        if result.returncode:
            state.update(status='failed',returncode=result.returncode)
            save()
            raise RuntimeError(f'{stage} 失败，见 {log}')
        state['completed'].append(stage)
        state.update(status='stage_completed',finished=time.time())
        save()
        print(f'[完成] {stage}',flush=True)
    save()
    prep = args.scene/'preparation.json'
    # 上一个已启动的 COLMAP 任务继续跑；不重复启动写同一个数据库的进程。
    if prep.exists():
        deadline=time.time()+7200
        previous=json.loads(prep.read_text(encoding='utf-8'))
        if Path(previous['signature']['source']).resolve()!=args.source:
            raise ValueError('COLMAP 场景来自另一批原图。')
        while previous.get('status') in ('running','completed'):
            if time.time()>deadline:
                raise RuntimeError('等待既有 COLMAP 任务超时，请检查进程和 preparation.json。')
            time.sleep(10)
            previous=json.loads(prep.read_text(encoding='utf-8'))
        if previous.get('status')=='failed':
            raise RuntimeError(f"已有 COLMAP 任务失败：{previous.get('stage')}")
    if not prep.exists() or json.loads(prep.read_text(encoding='utf-8')).get('status')!='ready_for_training':
        run('colmap',[sys.executable,scripts/'prepare_dms_scene.py','--source',args.source,'--scene',args.scene,'--colmap',args.colmap])
    elif 'colmap' not in state['completed']:
        state['completed'].append('colmap'); save()
        print('[完成] colmap（复用刚完成的独立场景）',flush=True)
    if args.stop_after=='colmap':
        return
    cameras=out/'cameras_dms.json'
    run('cameras',[sys.executable,scripts/'colmap_to_cameras.py','--sparse',args.scene/'sparse','--out',cameras])
    geo=out/'geo_transform.json'
    run('georeference',[sys.executable,scripts/'georeference.py','--images',args.scene/'input','--cameras',cameras,'--out',geo])
    dms=out/'dms'
    run('dms',[sys.executable,scripts/'infer_dms.py','--images',args.scene/'images','--out-dir',dms,'--resume'])
    if args.stop_after=='dms':
        return
    normals = out/'normals'
    if args.use_geo_priors and not args.skip_mono_normal:
        run('normals',[sys.executable,scripts/'infer_normals.py','--images',args.scene/'images','--out-dir',normals,
                       '--backend',args.normal_backend,'--max-image-size',args.normal_max_size,'--resume'])
    if args.stop_after=='normals':
        return
    model=out/'pgsr'
    saves=sorted(set([v for v in (5000,7000,10000,15000,20000,25000,args.iterations) if v<=args.iterations]))
    command=[sys.executable,pgsr/'train.py','-s',args.scene,'-m',model,'-i','images','-r',args.resolution,
             '--iterations',args.iterations,'--data_device','cpu','--save_iterations',*saves,
             '--checkpoint_iterations',*saves,'--test_iterations',999999,'--multi_view_sample_num',args.multi_view_samples]
    if args.max_points:
        command.extend(['--max_all_points',args.max_points])
    if args.use_geo_priors:
        command.extend([
            '--dms_mask_dir', dms/'raw_masks',
            '--geo_transform_path', geo,
            '--gravity_ortho_weight', args.gravity_ortho_weight,
            '--normal_tv_weight', args.normal_tv_weight,
            '--glass_ncc_scale', args.glass_ncc_scale,
        ])
        if not args.skip_mono_normal:
            command.extend([
                '--normal_prior_dir', normals/'normals_16bit',
                '--mono_normal_weight', args.mono_normal_weight,
            ])
    # PGSR 训练失败/中断后从最近的完整优化器 checkpoint 续跑，不把 PLY 当作训练 checkpoint。
    checkpoints=sorted(model.glob('chkpnt*.pth'),key=lambda p:int(p.stem.replace('chkpnt',''))) if model.exists() else []
    if checkpoints:
        command.extend(['--start_checkpoint',checkpoints[-1]])
    run('train',command,cwd=pgsr)
    if args.stop_after=='train':
        return
    scale=float(json.loads(geo.read_text(encoding='utf-8'))['scale'])
    if not 0<scale<100000:
        raise ValueError('无效的地理尺度，拒绝按错误尺度提取网格。')
    voxel=max(0.001,min(0.05,args.voxel_m/scale))
    state['mesh_parameters']=dict(voxel_native=voxel,voxel_m=voxel*scale,max_depth_native=args.max_depth)
    save()
    render_cmd = [sys.executable,pgsr/'render.py','-m',model,'-i','images','-r',args.resolution,'--iteration',args.iterations,
                  '--max_depth',args.max_depth,'--voxel_size',voxel,'--num_cluster',50 if args.sharp_mesh else 20,'--use_depth_filter','--skip_test']
    if args.sharp_mesh:
        render_cmd.extend([
            '--align_geo_transform', geo,
            '--sdf_trunc_mult', 4.5,
            '--depth_filter_angle', 85.0,
        ])
    run('mesh', render_cmd, cwd=pgsr)
    if args.stop_after=='mesh':
        return
    raw_mesh=model/'mesh'/'tsdf_fusion_post.ply'
    mesh=out/'mesh_for_dms.ply'
    if args.sharp_mesh:
        decimated_mesh = out/'mesh_decimated_raw.ply'
        closed_mesh = out/'mesh_decimated_closed.ply'
        run('delivery_mesh',[sys.executable,scripts/'prepare_dms_mesh.py','--mesh',raw_mesh,'--out',decimated_mesh,'--target-faces',args.target_faces])
        run('close_holes',[sys.executable,scripts/'close_facade_holes.py','--mesh',decimated_mesh,'--out',closed_mesh,'--hole_size',f'{3.0/scale:.5f}'])
        run('sharp_refine',[sys.executable,scripts/'refine_mesh_sharp_edges.py','--mesh',closed_mesh,'--out',mesh,'--geo_transform',geo])
    else:
        run('delivery_mesh',[sys.executable,scripts/'prepare_dms_mesh.py','--mesh',raw_mesh,'--out',mesh,'--target-faces',args.target_faces])
    materials=out/'material_dms'
    run('projection',[sys.executable,scripts/'project_dms_materials.py','--mesh',mesh,'--cameras',cameras,
                     '--masks-dir',dms/'raw_masks','--out-dir',materials])
    if args.stop_after=='projection':
        return
    tiles=out/'ue_textured_dms'
    run('textures',[sys.executable,scripts/'export_dms_textured.py','--mesh',mesh,'--materials',materials/'face_materials.csv',
                    '--cameras',cameras,'--images',args.scene/'images','--geo_transform',geo,'--out_dir',tiles,
                    '--classes',materials/'classes_dms.txt','--pbr',materials/'visual_pbr_dms.yaml',
                    '--target_faces',0,'--tex',args.tex,'--resume'])
    final=out/'model'
    run('export',[sys.executable,scripts/'split_dms_tiles.py','--tiles-dir',tiles,'--out-dir',final])
    artifact=final/'scene_dms_textured.glb'
    if not artifact.is_file() or artifact.stat().st_size<1024:
        raise RuntimeError('导出没有生成有效的 GLB。')
    state.update(status='complete',artifact=str(artifact),finished=time.time())
    save()
    print(f'重建完成：{artifact}',flush=True)

if __name__=='__main__':
    main()

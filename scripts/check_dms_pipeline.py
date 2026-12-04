"""DMS 接入的合成集成检查：类别 ID → 多视角面片 → 照片纹理 → 原始类别材质槽。"""
import argparse
import json
import struct
import subprocess
import sys
from pathlib import Path


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out-dir',type=Path,required=True)
    args=ap.parse_args()
    import numpy as np
    import open3d as o3d
    import trimesh
    from PIL import Image
    root=Path(__file__).resolve().parents[1]
    scripts=root/'scripts'
    work=args.out_dir.resolve()
    work.mkdir(parents=True,exist_ok=True)
    masks,images=work/'masks',work/'images'
    masks.mkdir(exist_ok=True); images.mkdir(exist_ok=True)
    # 两块共面的面片；左 glass、右 paint。验证 paint 不被硬改成 concrete。
    vertices=np.array([[-1,-1,2],[0,-1,2],[1,-1,2],[-1,1,2],[0,1,2],[1,1,2]],float)
    faces=np.array([[0,1,4],[0,4,3],[1,2,5],[1,5,4]])
    mesh=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices),o3d.utility.Vector3iVector(faces))
    mesh.compute_vertex_normals()
    mesh_path=work/'mesh.ply'
    o3d.io.write_triangle_mesh(str(mesh_path),mesh)
    raw=np.full((32,32),29,np.uint8); raw[:,:16]=20
    rgb=np.zeros((32,32,3),np.uint8); rgb[:,:16]=[220,30,40]; rgb[:,16:]=[30,80,220]
    cameras=[]
    for name in ('a','b','c'):
        Image.fromarray(raw).save(masks/f'{name}.png')
        Image.fromarray(rgb).save(images/f'{name}.png')
        cameras.append(dict(img_name=name,width=32,height=32,fx=32,fy=32,cx=16,cy=16,
                            rotation=np.eye(3).tolist(),position=[0,0,0]))
    camera_path=work/'cameras.json'
    camera_path.write_text(json.dumps(cameras),encoding='utf-8')
    geo=work/'geo.json'
    geo.write_text(json.dumps(dict(scale=1,R=np.eye(3).tolist(),t=[0,0,0],ref_lat=29.,ref_lon=106.,ref_alt=300.)),encoding='utf-8')
    def run(name,*args):
        subprocess.run([sys.executable,str(scripts/name),*[str(v) for v in args]],cwd=root,check=True)
    materials=work/'materials'
    run('project_dms_materials.py','--mesh',mesh_path,'--cameras',camera_path,'--masks-dir',masks,
        '--out-dir',materials,'--pixel-stride',1,'--min-views',2)
    assert np.load(materials/'face_dms_ids.npy').tolist()==[20,20,29,29]
    assert np.load(materials/'face_view_support.npy').tolist()==[3,3,3,3]
    tiles=work/'tiles'
    run('export_dms_textured.py','--mesh',mesh_path,'--materials',materials/'face_materials.csv',
        '--cameras',camera_path,'--images',images,'--geo_transform',geo,'--out_dir',tiles,
        '--classes',materials/'classes_dms.txt','--pbr',materials/'visual_pbr_dms.yaml',
        '--tex',128,'--tile_m',0,'--target_faces',0,'--bake_device','cpu')
    final=work/'final'
    run('split_dms_tiles.py','--tiles-dir',tiles,'--out-dir',final)
    artifact=final/'scene_dms_textured.glb'
    scene=trimesh.load(artifact,process=False)
    assert sum(len(g.faces) for g in scene.geometry.values())==4
    names=sorted(g.visual.material.name for g in scene.geometry.values())
    assert names==['DMS_glass_tile_00_00','DMS_paint_tile_00_00'],names
    with artifact.open('rb') as glb:
        glb.seek(12)
        length, chunk_type = struct.unpack('<I4s', glb.read(8))
        assert chunk_type == b'JSON'
        material_entries = json.loads(glb.read(length))['materials']
    properties = {entry['name']: entry['extras']['dms'] for entry in material_entries}
    assert properties == {
        'DMS_glass_tile_00_00': {'source': 'Apple DMS46', 'taxonomy_id': 20, 'category': 'glass'},
        'DMS_paint_tile_00_00': {'source': 'Apple DMS46', 'taxonomy_id': 29, 'category': 'paint'},
    }, properties
    for g in scene.geometry.values():
        assert g.visual.uv.shape==(len(g.vertices),2)
        assert g.visual.material.baseColorTexture is not None
        assert np.isfinite(g.vertex_normals).all()
    (work/'check_result.json').write_text(json.dumps(dict(status='passed',material_names=names,faces=4,
            checks=['taxonomy ID 映射','每视角每面一票','保留 paint 原类别','GLB 拆槽不丢面',
                    'GLB 材质字段','保留照片纹理/UV/法线']),ensure_ascii=False,indent=2),encoding='utf-8')
    print('DMS pipeline integration check OK',flush=True)

if __name__=='__main__':
    main()

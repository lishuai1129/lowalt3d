"""按原始 DMS 类别拆分照片纹理材质槽并合并 GLB；不把视觉类别冒充电磁参数。"""
import argparse
import json
import struct
from pathlib import Path
from optimize_dms_glb import DMS_SOURCE, dms_material_properties, optimize



def validate_glb(path, expected_faces, *, class_order=None):
    with Path(path).open('rb') as fp:
        magic, version, length = struct.unpack('<4sII', fp.read(12))
        if magic != b'glTF' or version != 2 or length != Path(path).stat().st_size:
            raise ValueError('GLB 文件头无效。')
        chunk_length, chunk_type = struct.unpack('<II', fp.read(8))
        if chunk_type != 0x4E4F534A:
            raise ValueError('GLB 缺少 JSON chunk。')
        doc = json.loads(fp.read(chunk_length))
    faces = 0
    for mesh in doc.get('meshes', []):
        for primitive in mesh['primitives']:
            if primitive.get('mode', 4) != 4:
                raise ValueError('预期三角网格。')
            if not {'POSITION','NORMAL','TEXCOORD_0'} <= set(primitive['attributes']):
                raise ValueError('GLB 丢失顶点、法线或 UV。')
            accessor = doc['accessors'][primitive['indices']]
            if accessor['count'] % 3:
                raise ValueError('三角索引数量无效。')
            faces += accessor['count'] // 3
            material = doc['materials'][primitive['material']]
            if not material.get('name','').startswith('DMS_') or 'baseColorTexture' not in material.get('pbrMetallicRoughness', {}):
                raise ValueError('DMS 材质槽或照片贴图丢失。')
    if faces != expected_faces or not doc.get('images') or any('bufferView' not in image for image in doc['images']):
        raise ValueError('面数不一致，或贴图没有内嵌进 GLB。')
    report = dict(faces=faces, material_slots=len(doc['materials']), embedded_images=len(doc['images']),
                  bytes=Path(path).stat().st_size, normals=True, uv=True, textures_embedded=True)
    if class_order is not None:
        category_ids = {name: index for index, name in enumerate(class_order)}
        for material in doc['materials']:
            if material.get('extras', {}).get('dms') != dms_material_properties(material['name'], category_ids):
                raise ValueError(f"DMS 类别编号或来源与材质槽不一致：{material['name']}")
        report['structured_dms_slots'] = len(doc['materials'])
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--tiles-dir', type=Path, required=True)
    ap.add_argument('--out-dir', type=Path, required=True)
    args = ap.parse_args()
    source, dest = args.tiles_dir.resolve(), args.out_dir.resolve()
    if source == dest or source in dest.parents or dest in source.parents:
        ap.error('输出必须与纹理分块目录分离。')
    import numpy as np
    import trimesh
    from PIL import Image
    meta = json.loads((source/'tiles.json').read_text(encoding='utf-8'))
    names = meta['class_order']
    combined, collision = trimesh.Scene(), trimesh.Scene()
    report = []
    dest.mkdir(parents=True,exist_ok=True)
    total = 0
    for entry in meta['tiles']:
        relative = Path(entry['dir'])
        tile_dir = (source/relative).resolve()
        out_tile = (dest/relative).resolve()
        if source not in tile_dir.parents or dest not in out_tile.parents:
            raise ValueError('分块路径超出指定目录。')
        mesh = trimesh.load(tile_dir/'tile.glb',force='mesh',process=False)
        labels = np.load(tile_dir/'face_cls.npy',allow_pickle=False)
        if not len(mesh.faces) or labels.shape != (len(mesh.faces),) or labels.dtype.kind not in 'iu' or labels.min() < 0 or labels.max() >= len(names):
            raise ValueError('分块逐面 DMS 标签无效。')
        uv = np.asarray(mesh.visual.uv)
        normals = np.asarray(mesh.vertex_normals)
        if uv.shape != (len(mesh.vertices),2) or not np.isfinite(uv).all() or not np.isfinite(normals).all():
            raise ValueError('源 GLB 的 UV/法线无效。')
        material = mesh.visual.material
        base, orm = material.baseColorTexture, material.metallicRoughnessTexture
        if base is None:
            base = Image.open(tile_dir/'basecolor.png').copy()
        if orm is None:
            orm = Image.open(tile_dir/'orm.png').copy()
        scene = trimesh.Scene()
        slot_faces = {}
        tag = relative.name
        for cls in np.unique(labels):
            faces = np.asarray(mesh.faces)[labels==cls]
            vids, inverse = np.unique(faces,return_inverse=True)
            name = f'DMS_{names[int(cls)]}_{tag}'
            pbr = trimesh.visual.material.PBRMaterial(name=name,baseColorTexture=base,metallicRoughnessTexture=orm,
                                                       metallicFactor=1.,roughnessFactor=1.)
            part = trimesh.Trimesh(vertices=np.asarray(mesh.vertices)[vids],faces=inverse.reshape(-1,3),
                                  vertex_normals=normals[vids],process=False,
                                  visual=trimesh.visual.TextureVisuals(uv=uv[vids],material=pbr))
            scene.add_geometry(part,geom_name=name,node_name=name)
            combined.add_geometry(part,geom_name=name,node_name=name)
            slot_faces[name] = len(faces)
        if sum(slot_faces.values()) != len(mesh.faces):
            raise ValueError('拆分材质槽时发生丢面。')
        out_tile.mkdir(parents=True,exist_ok=True)
        scene.export(out_tile/'tile_dms.glb',include_normals=True)
        collision_path = tile_dir/'collision.glb'
        if collision_path.exists():
            proxy = trimesh.load(collision_path,force='mesh',process=False)
            collision.add_geometry(proxy,geom_name=tag,node_name=tag)
        total += len(mesh.faces)
        report.append(dict(dir=str(relative),faces=len(mesh.faces),slots=slot_faces))
        print(f'DMS 材质槽：{tag} / {len(mesh.faces)} 面 / {len(slot_faces)} 类',flush=True)
    combined_path = dest/'scene_dms_textured.glb'
    combined.export(combined_path,include_normals=True)
    optimization = optimize(combined_path, class_order=names)
    validation = validate_glb(combined_path, total, class_order=names)
    if collision.geometry:
        collision.export(dest/'scene_collision.glb',include_normals=True)
    manifest = dict(material_source=DMS_SOURCE, material_fields='materials[].extras.dms',
                    source_tiles=str(source), combined=str(combined_path),
                    faces=total, class_order=names, cesium_anchor=meta.get('cesium_anchor'),
                    origin_enu_m=meta.get('origin_enu_m'), units='米；glTF Y-up；UE 自动换算厘米时不要重复乘 100。',
                    validation=validation, texture_optimization=optimization, note='DMS_none 表示未观察或不一致；不含电磁参数；保留照片纹理、UV、法线和逐面标签。',tiles=report)
    (dest/'dms_model.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'合并 DMS 模型：{combined_path}，{total} 面。',flush=True)

if __name__ == '__main__':
    main()

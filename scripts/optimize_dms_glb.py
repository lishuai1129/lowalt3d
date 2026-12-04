"""无损合并 GLB 的内嵌纹理，并可写入原始 DMS 材质类别。"""
import argparse
import hashlib
import json
import os
import struct
from pathlib import Path


DMS_SOURCE = 'Apple DMS46'


def dms_material_properties(slot_name, category_ids):
    category, separator, tile = slot_name[4:].rpartition('_tile_')
    if not slot_name.startswith('DMS_') or not separator or not tile or category not in category_ids:
        raise ValueError(f'无法识别 DMS 材质槽：{slot_name!r}')
    return {'source': DMS_SOURCE, 'taxonomy_id': category_ids[category], 'category': category}


def optimize(path, *, class_order=None):
    path=Path(path).resolve()
    data=path.read_bytes()
    magic,version,total=struct.unpack_from('<4sII',data,0)
    if magic!=b'glTF' or version!=2 or total!=len(data):
        raise ValueError('无效 GLB 文件头。')
    json_length,json_type=struct.unpack_from('<II',data,12)
    if json_type!=0x4E4F534A:
        raise ValueError('GLB 缺少 JSON chunk。')
    doc=json.loads(data[20:20+json_length])
    if class_order is not None:
        if not class_order or class_order[0] != 'none' or len(set(class_order)) != len(class_order):
            raise ValueError('DMS 类别表须以 none 开头，且类别名须唯一。')
        category_ids = {name: index for index, name in enumerate(class_order)}
        for material in doc['materials']:
            extras = material.setdefault('extras', {})
            if not isinstance(extras, dict):
                raise ValueError('DMS 材质的 extras 须为 JSON 对象。')
            extras['dms'] = dms_material_properties(material['name'], category_ids)
    position=20+json_length
    binary_length,binary_type=struct.unpack_from('<II',data,position)
    if binary_type!=0x004E4942 or len(doc['buffers'])!=1:
        raise ValueError('仅支持单个内嵌 BIN buffer。')
    binary=memoryview(data)[position+8:position+8+binary_length]
    views=doc['bufferViews']
    old_images=len(doc.get('images',[])); old_textures=len(doc.get('textures',[]))
    images=[]; image_ids={}; image_remap={}
    for i,image in enumerate(doc.get('images',[])):
        if 'bufferView' not in image:
            raise ValueError('图片必须内嵌，不能含外部 URI。')
        view=views[image['bufferView']]
        start=view.get('byteOffset',0)
        digest=hashlib.sha256(binary[start:start+view['byteLength']]).hexdigest()
        key=(image.get('mimeType'),digest)
        if key not in image_ids:
            image_ids[key]=len(images); images.append(image)
        image_remap[i]=image_ids[key]
    doc['images']=images
    textures=[]; texture_ids={}; texture_remap={}
    for i,texture in enumerate(doc.get('textures',[])):
        if 'source' not in texture:
            raise ValueError('当前导出不应包含扩展纹理源。')
        texture=dict(texture); texture['source']=image_remap[texture['source']]
        key=json.dumps({k:v for k,v in texture.items() if k!='name'},sort_keys=True)
        if key not in texture_ids:
            texture_ids[key]=len(textures); textures.append(texture)
        texture_remap[i]=texture_ids[key]
    doc['textures']=textures
    def remap_texture_values(value):
        if isinstance(value,dict):
            for key,item in value.items():
                if key.endswith('Texture') and isinstance(item,dict) and 'index' in item:
                    item['index']=texture_remap[item['index']]
                remap_texture_values(item)
        elif isinstance(value,list):
            for item in value: remap_texture_values(item)
    remap_texture_values(doc.get('materials',[]))
    used=set()
    def collect(value):
        if isinstance(value,dict):
            for key,item in value.items():
                if key=='bufferView': used.add(item)
                if key!='bufferViews': collect(item)
        elif isinstance(value,list):
            for item in value: collect(item)
    collect(doc)
    packed=bytearray(); new_views=[]; view_remap={}
    for old in sorted(used):
        view=dict(views[old])
        if view.get('buffer',0)!=0:
            raise ValueError('不支持外部 buffer。')
        offset=view.get('byteOffset',0)
        payload=binary[offset:offset+view['byteLength']]
        packed.extend(b'\0'*((-len(packed))%4))
        view['byteOffset']=len(packed)
        packed.extend(payload)
        view_remap[old]=len(new_views); new_views.append(view)
    def remap_views(value):
        if isinstance(value,dict):
            for key,item in list(value.items()):
                if key=='bufferView': value[key]=view_remap[item]
                elif key!='bufferViews': remap_views(item)
        elif isinstance(value,list):
            for item in value: remap_views(item)
    remap_views(doc)
    doc['bufferViews']=new_views
    packed.extend(b'\0'*((-len(packed))%4))
    doc['buffers'][0]['byteLength']=len(packed)
    encoded=json.dumps(doc,separators=(',',':'),ensure_ascii=False).encode('utf-8')
    encoded+=b' '*((-len(encoded))%4)
    output=struct.pack('<4sII',b'glTF',2,12+8+len(encoded)+8+len(packed))+struct.pack('<II',len(encoded),0x4E4F534A)+encoded+struct.pack('<II',len(packed),0x004E4942)+packed
    temporary=path.with_suffix('.optimized.tmp')
    if temporary.parent!=path.parent:
        raise ValueError('临时文件必须在同一模型目录。')
    temporary.write_bytes(output)
    # 确认每个唯一图片的原始压缩字节仍保持不变。
    new_hashes=[]
    for image in images:
        view=new_views[image['bufferView']]
        begin=view.get('byteOffset',0)
        new_hashes.append(hashlib.sha256(packed[begin:begin+view['byteLength']]).hexdigest())
    if set(new_hashes)!={key[1] for key in image_ids}:
        raise ValueError('图片字节校验不一致，拒绝替换 GLB。')
    os.replace(temporary,path)
    report=dict(before_bytes=len(data),after_bytes=len(output),before_images=old_images,after_images=len(images),
                before_textures=old_textures,after_textures=len(textures),geometry_unchanged=True,image_bytes_unchanged=True)
    if class_order is not None:
        report['structured_dms_slots'] = len(doc['materials'])
    print('GLB 无损纹理去重：'+json.dumps(report,ensure_ascii=False),flush=True)
    return report


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('model',type=Path)
    ap.add_argument('--classes', type=Path, help='按 taxonomy ID 排列的 classes_dms.txt')
    args=ap.parse_args()
    class_order = args.classes.read_text(encoding='utf-8').splitlines() if args.classes else None
    optimize(args.model, class_order=class_order)

if __name__=='__main__':
    main()

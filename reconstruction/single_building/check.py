import cv2
import json
import numpy as np
import struct
from .scene import D, read, save
import open3d as o3
from collections import Counter
runmeta=read(D/'analysis.json');s=runmeta['derived']
def check(p):
 r=(D/p).read_bytes();magic,ver,size,n,kind=struct.unpack_from('<4s4I',r)
 assert magic==b'glTF' and size==len(r) and ver==2
 d=json.loads(r[20:20+n]);buf=memoryview(r)[28+n:]
 assert len(buf)==d['buffers'][0]['byteLength']
 def view(idx):
  item=d['bufferViews'][idx];v=item['byteOffset'];assert v%4==0
  return buf[v:v+item['byteLength']]
 def acc(idx):
  item=d['accessors'][idx];return np.frombuffer(view(item['bufferView']),{5126:'f',5125:'I'}[item['componentType']]).reshape(item['count'],-1)
 for im in d.get('images',[]):
  assert 'uri' not in im and cv2.imdecode(np.frombuffer(view(im['bufferView']),np.uint8),1) is not None
 ray=o3.t.geometry.RaycastingScene();legend={};tri=0
 for m in d['meshes']:
  for p0 in m['primitives']:
   P=acc(p0['attributes']['POSITION']);N=acc(p0['attributes']['NORMAL']);idx=acc(p0['indices']).reshape(-1,3)
   assert np.isfinite(P).all() and idx.max()<len(P)
   assert np.allclose(np.linalg.norm(N,axis=1),1)
   G=P[idx];norm=np.cross(G[:,1]-G[:,0],G[:,2]-G[:,0]);assert np.all(np.sum(norm*N[idx[:,0]],1)>1e-10)
   tri+=len(idx)
   if 'images' in d:assert np.isfinite(acc(p0['attributes']['TEXCOORD_0'])).all()
   key=ray.add_triangles(o3.core.Tensor(P.copy()),o3.core.Tensor(idx.copy()))
   legend[key]=[m['name'],d['materials'][p0['material']]['name'].split('_')[1]]
 def cast(rays):
  ans=ray.cast_rays(o3.core.Tensor(np.asarray(rays,'f')))
  return [legend.get(i,('empty','miss')) for i in ans['geometry_ids'].numpy()]
 out={}
 for name in ['front','rear']:
  a=s['facades'][name];q=a['grid'];l,r,g,t,dep,axis,sg=a['info'];x=np.array(q['x']);mids=(x[1:]+x[:-1])/2
  wins=[b for e in a['features'] for b in e['glass'] if e['meta']['rect'][0]<np.mean(x)<e['meta']['rect'][1]]
  fins=cast([[u,(b+y)/2,sg*(dep+3),0,0,-sg] for u,b,y in zip(x,q['bottom'],q['top'])])
  result=[];pairs=[];samewall=[]
  for j,(x0,x1,y0,y1,score,recession) in enumerate(wins):
   for u in mids:
    v=(y0+y1)/2
    if x0+.1*(x1-x0)<u<x1-.1*(x1-x0):
     result.append([u,v,sg*(dep+3),0,0,-sg]);pairs.append(j)
  for u in mids:
   Y=np.median([w[3] for w in wins])
   H=max(b[3] for b in wins)
   h0=[(v[2]+v[3])/2 for v in wins if abs(v[3]-H)<.2]
   v=np.mean(h0)
   if not any(b[0]-.16<u<b[1]+.16 and b[2]-.16<v<b[3]+.16 for b in wins):samewall.append([u,v,sg*(dep+3),0,0,-sg])
  labels=cast(result);glass=set(pairs[k] for k,v in enumerate(labels) if v[1]=='glass')
  out[name]=dict(fins=Counter(k for k,m in fins),glass_test=Counter(m for k,m in labels),windows_with_hits=len(glass),detected_window_groups=len(wins),wall_test=Counter(m for k,m in cast(samewall)))
 a,b,h,_=s['facades']['front']['opening'];e,f,j,_=s['facades']['rear']['opening']
 y=(min(h,j)+s['lobby'])/2
 clear=cast([[x,y,s['facades']['front']['info'][4]+3,0,0,-1] for x in np.linspace(max(a,e),min(b,f),11)[1:-1]])
 out.update(passage=Counter(k for k,m in clear),triangle_count=tri,embedded_images=len(d.get('images',[])),materials=len(d['materials']))
 print(p,out)
 return out


def main():
    output={k:check(runmeta[k]['file']) for k in ('visual','rf')}
    save(D/'validation.json',output)


if __name__ == '__main__':
    main()

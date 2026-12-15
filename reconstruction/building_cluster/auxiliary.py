from scipy.spatial import cKDTree
import cv2
import math
from scipy import ndimage as ndi
import numpy as np
from ..common.glyph import Frame, groups, mat, tex, uv, write_glb
from ..common.base import G, read, save
from .base import W, pic
from .rebuild import configure, runs
from scipy.spatial import Delaunay
def patterned_triangle(o,points,rect,key):
 pts=np.array(points);mid=np.mean(pts,axis=0);edge=(pts+np.roll(pts,-1,axis=0))/2
 l,r,b,t=rect
 if np.cross(pts[1]-pts[0],pts[2]-pts[0])[1]<0:
  pts=pts[::-1];edge=(pts+np.roll(pts,-1,axis=0))/2
 for j in range(3):
  P=np.stack([pts[j],edge[j],mid,edge[j-1]])
  uv=(P[:,[0,2]]-[l,t])/[r-l,b-t]
  groups[(o.zone+'__roof',key)].append(np.c_[P,uv])
def auditorium(h):
 pts=np.array(h['poly']);high=np.array(h['eaves']);floor=h['floor']
 o=Frame('Hall')
 tex('fabric','hall_lid','metal',.78,.09)
 atlas=h['roof'];rect=atlas['rect']
 # 3d crest and slopes using the measured roof height samples
 v=np.load(W/'hall.npy');x,y,z=v.T;k=(y>high.min()-.68)&(z>rect[2])&(z<rect[3])
 v=v[k];tree=cKDTree(v[:,[0,2]])
 bbox=np.vstack((pts.min(0),pts.max(0)))
 X,Z=np.mgrid[bbox[0,0]+1.:bbox[1,0]:2.,bbox[0,1]+1.:bbox[1,1]:2.]
 test=np.c_[X.ravel(),Z.ravel()]
 inside=np.array([cv2.pointPolygonTest(pts.astype('f'),tuple(u),True)>.75 for u in test])
 test=test[inside];dist,ids=tree.query(test,k=32)
 samples=np.c_[test[:,0],np.median(v[ids,1],axis=1),test[:,1]]
 P=np.vstack([np.c_[pts[:,0],high,pts[:,1]],samples])
 mesh=Delaunay(P[:,[0,2]])
 for tri in mesh.simplices:patterned_triangle(o,P[tri],rect,'fabric')
 for j in range(len(pts)):
  a=pts[j];b=pts[j-1]
  H1,H2=high[j],high[j-1]
  n=math.ceil(np.linalg.norm(b-a)/1.25)
  for i in range(n):
   u=(i/n);v0=((i+1)/n)
   X,Z=a*(1-u)+b*u;T,V=a*(1-v0)+b*v0
   top=H1*(1-u)+H2*u;t=H1*(1-v0)+H2*v0
   o.quad([(X,floor,Z),(T,floor,V),(T,t,V),(X,top,Z)],'inside',tag='perimeter')
   o.quad([(X,top-.18,Z),(T,t-.18,V),(T,t+.054,V),(X,top+.054,Z)],'trim',tag='eaves')
   o.cube(X-.036,X+.036,floor,top+.05,Z-.036,Z+.036,'alum','ribs')
 # Only replace the roof cap and supporting glazing; retain observed entry masonry.
 return [bbox[0,0]-1.5,bbox[1,0]+.9,floor+.03,T,bbox[0,1]-1.2,bbox[1,1]+1.2]
def solar(m):
 l,r,z,Z,h,H=[m[k] for k in ['l','r','z','Z','y','Y']]
 o=Frame('Annex');width=r-l
 # Discard projected occluders on the far end of the gable and use adjacent visible cladding.
 im=cv2.imread(str(W/'annex_best.jpg'));h0,w0=im.shape[:2];u=im[int(h0*.26):int(h0*.54),:w0//3]
 prof=np.percentile(im[:,:w0//3],65,axis=1);prof[round(h0*.7):]=np.roll(prof[:round(h0*.30)],round(h0*.04),axis=0)[:h0-round(h0*.7)]
 base=np.broadcast_to(prof[:,None,:],im.shape).copy();base[:,::max(2,int(w0/21))]*=.79
 pic('annexSkin',base.astype('uint8'));tex('annexSkin','annexSkin')
 tex('solarwindow','annex_side','glass',.42,0.);tex('sunfront','annex_best','glass',.39,0.)
 # Detect windows along the front from dark vertical components
 bw=im.mean(axis=2);mask=cv2.morphologyEx(np.uint8(bw<104),cv2.MORPH_CLOSE,np.ones((17,17),'uint8'))
 _,_,st,_=cv2.connectedComponentsWithStats(mask)
 apert=[]
 for a,b,w,hh,num in st[1:]:
  if w>.05*w0 and w<.28*w0 and hh>h0*.08 and hh<h0*.25 and b<h0*.67:
   apert.append([l+a/w0*width,l+(a+w)/w0*width,h-(b+hh)/h0*(h-G),h-b/h0*(h-G)])
 for a,b,y,Y in apert:o.face(a,b,y,Y,Z+.016,'sunfront',uv((l,r,G,h),a,b,y,Y),'windows')
 o.face(l,r,G,h,Z,'annexSkin',tag='wall')
 o.cube(l,r,G,h,z,Z-.02,'annexSkin','shell',top='rooftile',front=None)
 for s,p in [(-1,l),(1,r)]:
  side=Frame('Annex',0,s)
  # measured repeating projected window bands in the unobstructed half
  sideim=cv2.imread(str(W/'annex_side.jpg'));dark=sideim.mean(2)<122
  spans=runs(ndi.binary_closing(dark.mean(1)>.47,iterations=7))
  for a,b in spans:
   if b-a<.08*len(dark):continue
   y=h-b/len(dark)*(h-G);Y=h-a/len(dark)*(h-G)
   for u in np.linspace(z+.35,Z-.35,13)[:-1]:
    v=u+(Z-z-.7)/12
    side.face(u,v-.038,y,Y,s*p+.03,'solarwindow',(.34,.152,.47,.292),'windows')
  side.cube(z,Z,h-.32,h+.16,s*p-.07,s*p+.035,'red','trim')
 for x in [l,r-.2]:o.cube(x,x+.2,h,H,z,Z,'cladding','parapet')
 for d in [z,Z-.2]:o.cube(l,r,h,H,d,d+.2,'cladding','parapet')
 for d in (Z,-z):
  f=Frame('Annex',2,1 if d==Z else -1)
  f.face(l,r,h-.32,h+.16,d+.01,'red',tag='trim')
 arr=cv2.imread(str(W/'annex_roof.jpg'));bb,gg,rr=cv2.split(arr.astype('f'))
 runs0=runs(ndi.binary_closing(((bb-rr>17)&(bb>60)).mean(0)>.21,iterations=6))
 for j,k in runs0:
  if k-j<.018*len(bb[0]):continue
  x0=l+j/bb.shape[1]*(r-l);x1=l+k/bb.shape[1]*(r-l)
  for u,v in zip(np.linspace(z+.7,Z-.8,16)[:-1],np.linspace(z+.7,Z-.8,16)[1:]):
   o.quad([(x0,h+.26,v),(x1,h+1.02,v),(x1,h+1.02,u+.03),(x0,h+.26,u+.03)],'power',tag='solar')
   o.cube(x0,x1,h+.17,h+.23,u,u+.044,'iron','detail')
 return [l-.32,r+.32,G+.25,H+1,z-.3,Z+.22]
if __name__=='__main__':
 configure();mat('alum',(128,130,134),'metal',.52,.12)
 tex('rooftile','asset_pavers')
 meta=read(W/'annex.json')
 hall=auditorium(meta['hall']);hall[3]=max(meta['hall']['apex'][1]+1,1.)
 bounds={'hall':hall,'solar':solar(meta['solar'])}
 save(W/'extra_bounds.json',bounds);print(bounds);print(write_glb(W/'auxiliary.glb'))

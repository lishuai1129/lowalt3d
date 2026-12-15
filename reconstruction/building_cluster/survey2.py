from ..common.peaks import modes
import cv2
import math
import numpy as np
from ..common.base import G, L, Pts, R, T, Z0, Z1, cams, read, sf
from .base import W, pic
from ..common.photos import views
from ..common.ribs import runs
from ..paths import CAMPUS_WORK
wings=read(CAMPUS_WORK/'panels.json')
def section(name,points,axes,ranges,res=10):
 x,y,d=axes
 (a,b),(l,r),(i,j)=ranges
 sel=(points[:,x]>a)&(points[:,x]<b)&(points[:,y]>l)&(points[:,y]<r)&(points[:,d]>i)&(points[:,d]<j)
 v=points[sel]
 g=np.histogram2d(v[:,y],v[:,x],bins=[round(res*(r-l)),round(res*(b-a))],range=[(l,r),(a,b)])[0]
 im=cv2.applyColorMap(np.uint8(np.clip(75*np.log(1+g),0,255)),cv2.COLORMAP_BONE)
 for k in range(math.ceil(a),math.floor(b)+1):
  u=round((k-a)*res)
  if k%5==0:
   cv2.line(im,(u,0),(u,len(im)),(68,79,85),1)
   cv2.putText(im,str(k),(u,14),0,.46,(0,255,255),1,cv2.LINE_AA)
 for k in range(math.ceil(l),math.floor(r)+1):
  v=round((k-l)*res)
  if k%5==0:cv2.line(im,(0,v),(im.shape[1],v),(60,80,84),1);cv2.putText(im,str(k),(2,v),0,.45,(0,255,255),1,cv2.LINE_AA)
 pic(name,im,1400)
def path_data():
 p=Pts();x,y,z=p.T
 for key,m in wings.items():
  a,b=m['bounds'];Q=np.array(m['Q']);d=m['deck']
  pts=p[(x>a-5)&(x<b+5)&(z>Z0-9)&(z<Z1+8)]@Q
  np.save(W/(key+'_pc'),pts.astype('f'))
  X,Y,Z=pts.T
  section(key+'_plan',pts,[0,2,1],[(a-2,b+2),(Z0-2,Z1),(d+4,m['roof']-.5)],10)
  section(key+'_roof',pts,[0,2,1],[(a-2,b+2),(Z0-2,Z1),(m['roof']-.28,m['roof']+.40)],10)
  print(key,'heights',modes(Y,n=14).round(2))
  for sign in [1,-1]:
   edge=Z*sign
   mask=(X>a+1)&(X<b-1)&(Y>d+.4)&(Y<m['roof']-.45)&((Z-(Z0+Z1)/2)*sign>0)
   print('wall',sign,'major',modes(edge[mask],st=.035,minsep=.22,n=12).round(2))
   for q in np.arange(a,b,2.5):
    sg=(X>=q)&(X<q+2.5)&mask
    if sg.sum()>50:print(round(q,2),np.round(np.percentile(edge[sg],[20,80,97]),2),modes(edge[sg],st=.04,n=5).round(2))
   k='F' if sign==1 else 'B'
   cids=views(2,sign,a,b,G,m['roof'],np.percentile(edge[mask],95))[:12]
   sel=max(cids,key=lambda c:(c[4],c[0]))[1]
   im=cv2.imdecode(np.fromfile(sf/'images'/cams[sel]['filename'],np.uint8),1)
   pic(key+k+'source',im,1030)
   print('selected',key,k,sel)
  x0,x1=(b,L) if key=='left' else (R,a)
  section(key+'_link',p,[2,1,0],[(Z0-3,Z1),(G-1,T+1),(x0+1,x1-1)],10)
  v=p[(x>x0+1)&(x<x1-1)&(y>G+2)&(y<T)&(z>Z0-4)&(z<Z1)]
  np.save(W/(key+'_bridge'),v)
  print('link',key,'z',modes(v[:,2],n=12).round(2),'y',modes(v[:,1],n=12).round(2))
if __name__=='__main__':path_data()

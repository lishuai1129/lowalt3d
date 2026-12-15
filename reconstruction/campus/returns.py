"""Add interior surface returns to exposed, poorly observed undersides in wing podiums.
Geometry is intentionally in separate nodes, so inferred panels can be excluded from experiments.
"""
import numpy as np
from ..common.base import G, Pts, Z0, Z1, prev, read, save
from .base import W
from .wing import modes
from ..common.glyph import Frame,tex,mat,write_glb
def add():
 mat('shadow',(72,73,73));mat('jamb',(126,126,126));mat('ceiling',(103,101,97));mat('curtain',(47,52,55),'glass')
 tex('inside','tiles')
 import shutil
 shutil.copyfile(prev/'work/tiles.jpg',W/'tiles.jpg')
 pl=Pts();blocks=read(W/'panels.json');summary={}
 for key,wing in blocks.items():
  a,b=wing['bounds'];h=wing['deck'];Q=np.array(wing['Q'])
  subset=(pl[:,0]>a-1)&(pl[:,0]<b+1)&(pl[:,1]>=G-.32)&(pl[:,1]<=h+.22)&(pl[:,2]>Z0-6)&(pl[:,2]<Z1)
  p=pl[subset]@Q;X,Y,Z=p.T
  for wall in wing['parts']:
   sign=wall['s'];depth=wall['info'][4];z=Z*sign
   tag=key+('Front' if sign>0 else 'Rear')
   ob=Frame(tag,2,sign);ob.B=ob.B@Q.T
   sel=(X>a)&(X<b)&(abs(z-depth)<8.)
   heights=modes(Y[sel],st=.033,minsep=.35,n=6)
   deck=max([v for v in heights if G+2.0<v<h-2.0],key=lambda v:np.sum(abs(Y[sel]-v)<.09))
   op=wall['opening']
   stats=[]
   for i,(x0,x1,bot,top,d) in enumerate(wall['planes']):
    if bot>h+.3:continue
    q=sel&(X>x0)&(X<x1)
    z1=z[q&(abs(Y-deck)<.16)]
    if len(z1)<60:continue
    edge=np.percentile(z1,95)
    if sign>0:edge=min(d+2.55,edge)
    edge=max(d,edge)
    # support face behind photo surface. Leave open the measured passage.
    u=z[q&(abs(Y-(G+1.15))<.8)&(abs(z-d)<5.7)]
    u=modes(u,n=3)
    foundation=(u[0] if len(u) and abs(u[0]-edge)<4.3 else d)-.59
    foundation=min(foundation,d-.52) if sign==1 else min(foundation,edge-.54)
    inner=d-1.1
    stats.append([x0,x1,d,edge,foundation,deck])
    if edge>inner:ob.horizontal(x0,x1,min(foundation,inner)-.08,edge-.04,deck-.46,'ceiling','inferred',flip=True)
    ob.horizontal(x0,x1,inner-.1,d+.12,h-.19,'ceiling','inferred',flip=True)
    pieces=[(x0,x1)]
    if op:pieces=[(x0,min(op[0],x1)),(max(op[1],x0),x1)]
    for u,v in pieces:
     if v-u<.01:continue
     ob.face(u,v,G-.46,deck-.45,foundation,'jamb',tag='inferred')
     ob.face(u,v,deck-.5,h+.08,inner,'curtain',tag='inferred')
     ob.face(u,v,h-.15,h+.17,d-.11,'jamb',tag='inferred')
     ob.horizontal(u,v,inner-.06,d-.06,h+.074,'jamb','inferred')
     if edge>foundation+.04:
      ob.face(u,v,deck-.72,deck-.26,edge-.19,'jamb',tag='inferred')
      ob.horizontal(u,v,foundation,edge-.19,deck-.68,'ceiling','inferred',flip=True)
    if op:
     for ef in op[:2]:
      if x0<ef<x1:ob.quad([(ef,deck,inner),(ef,deck,d),(ef,op[2],d),(ef,op[2],inner)],'jamb',tag='inferred')
   summary[tag]=stats
   if op:
    u,v,_,_=op
    # shadowed soffit and floor in the visible passage; no transverse blocking face
    back=min(x[2] for x in stats);front=max(x[3] for x in stats)
    ob.horizontal(u,v,back-6,front-.12,deck-.06,'jamb','inferred')
    ob.horizontal(u,v,back-6,front-.12,deck-.51,'ceiling','inferred',flip=True)
    for j in (u,v):
     ob.quad([(j,deck,back-4),(j,deck,back),(j,op[2],back),(j,op[2],back-4)],'jamb',tag='inferred')
    # Back the soffit step with the same visible cladding pattern
    ob.face(u,v,deck-.92,deck-.48,front-.29,'jamb',tag='inferred')
    ob.horizontal(u,v,back-2,front-.29,deck-.9,'ceiling','inferred',flip=True)
 save(W/'returns.json',summary)
 print(write_glb(W/'backing.glb'))
if __name__=='__main__':add()

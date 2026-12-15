import cv2
import math
from scipy import ndimage as ndi
import numpy as np
from ..common.glyph import Frame, fill, hfill, mat, panel, screen, tex, uv, write_glb
from ..common.base import L, R, prev, read, save
from .base import W, pic

from ..common import glyph as gl

from ..common.peaks import modes
from ..common.ribs import runs
from .measure import largest
import shutil
wings=read(W/'layers.json');ext=read(W/'extras.json')
gl.trim=thick=np.median([e['grid']['width'] for w in wings.values() for e in [w['front'],w['end']]])
gl.typical=typ=np.median([np.median(np.diff(m['front']['grid']['shelves']))*.44 for m in wings.values()])
def configure():
 for k,rgb in [('cladding',(167,168,167)),('reveal',(96,100,103)),('edge',(195,193,190)),('stone',(125,120,115)),('tread',(117,115,115)),('joint',(75,73,70)),('base',(155,155,153)),('ceiling',(118,116,115)),('shadow',(63,68,70)),('roofedge',(148,147,140)),('skirt',(157,147,137))]:mat(k,rgb)
 for k,rgb in [('slat',(189,190,192)),('ribface',(213,215,218)),('ribside',(151,155,160)),('trim',(68,73,78)),('case',(209,202,193)),('iron',(106,106,107)),('rack',(82,79,73)),('pipe',(151,156,159)),('cap',(211,209,202)),('power',(47,59,80)),('red',(146,55,59))]:mat(k,rgb,'metal',.53,.13)
 for k,rgb in [('dark',(39,48,55)),('inside',(56,70,80)),('glass',(70,90,96))]:mat(k,rgb,'glass',.35,.04)
 for k in ['tiles','pavers','ledge']:
  shutil.copyfile(prev/'work'/(k+'.jpg'),W/('asset_'+k+'.jpg'))
  tex(k,'asset_'+k)
 # sample facade panels and a generic internal window repeat using a detected clear inner aperture
 for m in wings.values():
  tex(m['name']+'roof',m['roofphoto']['name'])
def plane(zone,matr,axis=2,s=1):
 o=Frame(zone,axis,s);o.B=o.B@matr.T;return o
def safeadd(f,k,tag):
 if f is None:return
 tex(k,f['name'],tag,.35 if tag=='glass' else .84,.04)
def annotate(m,side):
 f=m[side];sg=f['s'];surfaces=f['surfaces']+([f['lower']] if 'lower' in f else [])
 output=[]
 for meta,data in zip(surfaces,f['extracted']):
  name=meta['name'];a,b,l,h=meta['rect'];d=meta['z']
  lower=name.endswith('_base')
  rgb=cv2.imread(str(W/(name+'.jpg')))
  H,W0=rgb.shape[:2];grey=cv2.cvtColor(rgb,cv2.COLOR_BGR2GRAY)
  win=[];ac=[];mask=np.zeros_like(grey)
  def uvbox(box):
   x,X,j,J=box[:4];coords=uv(meta['rect'],x,X,j,J)
   return np.int32(np.rint(np.array(coords)*[W0,H,W0,H]))
  def overlap(x,r):return max(0,min(x[1],r[1])-max(x[0],r[0]))*max(0,min(x[3],r[3])-max(x[2],r[2]))
  for kind in ['win','ac']:
   for x0,y0,x1,y1,c in sorted(data.get(kind,[]),key=lambda v:-v[4]):
    grid=meta.get('screen')
    if c<(.315 if grid else .42) and kind=='win':continue
    if kind=='ac' and c<.29:continue
    x=a+np.clip(x0/W0,.004,.996)*(b-a);X=a+np.clip(x1/W0,.004,.996)*(b-a)
    j=h-np.clip(y1/H,.004,.996)*(h-l);J=h-np.clip(y0/H,.004,.996)*(h-l)
    u=X-x;v=J-j;box=[x,X,j,J]
    if u<.32*typ or v<.26*typ or v>typ*1.99 or u>typ*5.8:continue
    if kind=='win' and (u/v<.38 or u/v>6.0):continue
    if kind=='ac' and not (.39<u/v<1.63 and max(u,v)<typ*1.13):continue
    if any(overlap(z,box)>.12*min((z[1]-z[0])*(z[3]-z[2]),u*v) for z in win+ac):continue
    i0,k0,i1,k1=uvbox(box);cur=grey[k0:k1,i0:i1]
    if not cur.size:continue
    if kind=='win' and (np.median(cur)>155 or (np.mean(cur)>135 and c<.52)):continue
    if 'portal' in f:
     u0,u1,lintel,_=f['portal']
     if min(u1,X)>max(u0,x) and (j<lintel or (lower and side=='front')):continue
    if kind=='win':win.append(box+[c,thick*1.35])
    else:ac.append(box);mask[k0:k1,i0:i1]=255
  if lower:
   # project the photographed windows only; replace temporary vehicles and tree occlusion on wall by a row-wise colour prior
   prof=np.quantile(rgb,.69,axis=1);start=np.median([v[3] for v in win]) if win else .5*(l+h)
   n=int((h-start)/(h-l)*H)
   prof[:n]=np.median(prof,axis=0)
   wall=np.broadcast_to(prof[:,None,:],rgb.shape).copy()
   wall=np.clip(wall*.79+np.array([34,35,36]),0,255)
   wall[:,::max(5,int(W0*typ*.52/(b-a)))]*=.65
   rgb=np.uint8(wall)
  if mask.any():
   sm=cv2.resize(rgb,None,fx=.28,fy=.28)
   fill0=cv2.inpaint(sm,cv2.resize(mask,sm.shape[1::-1],interpolation=cv2.INTER_NEAREST),4,cv2.INPAINT_NS)
   rgb[mask>0]=cv2.resize(fill0,(W0,H))[mask>0]
  pic('new_'+name,rgb,4096)
  tex(name,'new_'+name);tex(name+'pane',name,'glass',.35,.04);tex(name+'device',name,'metal',.62,.1)
  out=dict(key=name,meta=meta,glass=win,units=[dict(box=p,photo=p,face=d+min((p[1]-p[0])*.50,typ*.32)) for p in ac])
  if lower:f['skirt']=out
  else:output.append(out)
 f['features']=output;f['opening']=f.get('portal');f['bottom']=m['deck']
 print(m['name'],side,'glazing',sum(len(e['glass']) for e in output),'equipment',sum(len(e['units']) for e in output))
def rail(o,a,b,y,z,height):
 if b-a<.08:return
 width=height*.051
 for x in np.linspace(a,b,math.ceil((b-a)/typ)+1):
  o.cube(x-width*.5,x+width*.5,y,y+height,z-width*.5,z+width*.5,'iron','rail')
 for u in (.14,.45,.75,1.):
  o.cube(a,b,y+u*height,y+u*height+width,z-width*.5,z+width*.5,'iron','rail')
def skin(m,name):
 f=m[name];s=f['s'];tag=m['name']+'_'+name
 Q=np.array(m['Q']);o=plane(tag,Q,0 if name=='end' else 2,s);op=f['opening']
 for e in f['features']:
  fill(o,e,op)
  # independent metal frames around panes
  for x,X,l,h,*_ in e['glass']:
   z=e['meta']['z'];t=thick*.34
   if X-x>typ*2:
    for x0 in np.linspace(x,X,1+round((X-x)/(typ*.88)))[1:-1]:
     o.cube(x0-.5*t,x0+.5*t,l,h,z-thick,z+.004,'trim','detail')
 if f['grid']:screen(o,f)
 if 'extra' in f:screen(o,{**f,'grid':f['extra']})
 if name=='end':return
 planes=f['planes'];top=m['top'];roof=m['roof'];deck=m['deck'];lobby=m['lobby'];landing=f['landing']
 # Vertical reveals and horizontal soffits at all panel depth changes.
 for a,b,y,Y,d in planes:
  for a1,b1,v,V,d1 in planes:
   if abs(d-d1)<.005:continue
   if abs(b-a1)<.012 and min(Y,V)>max(y,v):
    j=max(y,v);J=min(Y,V)
    o.quad([(b,j,d),(b,j,d1),(b,J,d1),(b,J,d)],'tiles',tag='stepwall',flip=d1<d)
   if abs(y-V)<.012 and min(b,b1)>max(a,a1):o.horizontal(max(a,a1),min(b,b1),min(d,d1),max(d,d1),y,'cladding','soffit',flip=True)
  if Y>roof:
   # parapet lining set behind any recessed glass
   o.face(a,b,roof,Y,d-3*thick,'edge',tag='roof',back=True);o.horizontal(a,b,d-3*thick,d,Y,'cap','roof')
 a,b,lintel,lo=op;d=f['plane'];g=f['grid'];step=g['step'];k=g['z']+step*.42
 x1,x2=f['bay'][:2]
 # entry is recessed, no wall polygons span the clear passage.
 o.cube(a-step,b+step,lintel,lintel+step,d-.09,k,'cladding','portal',front='ledge',top='stone')
 for x,X in [(a-step,a),(b,b+step)]:
  o.cube(x,X,lobby,lintel,d-.22,k,'edge','portal',sides='base')
  for j in np.arange(lobby+step,lintel,step):o.face(x,X,j,j+.012,k+.004,'stone',tag='detail')
 if name=='front':
  # glazed entry behind the framed opening visible from the apron
  safeadd(landing,tag+'door','glass')
  o.face(a,b,lobby,lintel,d-typ,tag+'door',(.035,.32,.966,.81),'door')
  for x in np.linspace(a,b,max(4,round((b-a)/1.25))):
   o.cube(x-.026,x+.026,lobby,lintel,d-typ+.001,d-typ+.062,'trim','detail')
  o.horizontal(a,b,d-typ,k,lintel,'ceiling','portal',flip=True)
  for x in [a,b]:o.quad([(x,lobby,d-typ),(x,lobby,d),(x,lintel,d),(x,lintel,d-typ)],'reveal',tag='portal')
 # complete podium and make the visor continuous under the entire wing
 l,r=m['a'],m['b'];front=name=='front';h=m['ground'];z=f['podium'];lip=f['lip']
 fill(o,f['skirt'],[a,b,lobby+.05,h] if front else None)
 width=step*.76
 o.cube(l,r,lobby-width,lobby,min(z,d)-typ,lip,'cladding','podium',front='ledge',top=None,back=None)
 hfill(o,l,r,min(z,d)-typ,lip,lobby)
 for j,J in [(l,a-step),(b+step,r)]:
  wall=min(d-.52*step,z)-.03
  o.face(j,J,lobby,deck-width,wall,'dark',tag='lowglass')
  for x in np.linspace(j,J,math.ceil((J-j)/(typ*.65))+1):
   o.cube(x-.019,x+.019,lobby,deck-width,wall,wall+.052,'trim','detail')
  depthmax=max([q[4] for q in planes if q[2]<=deck+.2 and min(q[1],J)>max(q[0],j)] or [wall])
  o.cube(j,J,deck-width,deck,wall-.04,max(depthmax+step*1.1,wall+.3),'cladding','podium',front='ledge',top='ledge')
  rail(o,j,J,lobby,lip-.135,step*1.38)
  for x in [j,J]:
   o.quad([(x,lobby,wall),(x,lobby,d),(x,deck,d),(x,deck,wall)],'base',tag='podium') if abs(wall-d)>.01 else None
 rail(o,a-step,b+step,lobby,lip-.13,step*1.38)
 # Continuous tiled bracket/skirts at the observed terrace edge
 for j0,j1 in ([(l,a),(b,r)] if front else [(l,r)]):
  if j1<=j0:continue
  for yj in (lobby-width-.16,h+1.18):
   o.cube(j0,j1,yj,yj+.084,z,z+.048,'edge','trimline')
  for x in np.linspace(j0,j1,1+round((j1-j0)/(step*1.33))):
   o.face(x,x+.018,h,lobby-width,z+.004,'joint',tag='detail')
  # below-grade return into the terrain
  o.face(j0,j1,h-.95,h,z,'base',tag='footing')
  hfill(o,j0,j1,z-1.0,lip+2.35,h-.17,'pavers','infill')
  o.cube(j0,j1,lobby-width-.07,lobby-width+.01,lip-.13,lip+.086,'stone','detail')

 for x in (l,r):
  o.quad([(x,h,z),(x,h,lip),(x,lobby,z+(lip-z)),(x,lobby,z)],'base',tag='edge') if abs(z-lip)>.01 else None
 if front:
  # Reconstruct the entry steps from the point-cloud height profile.
  P=np.load(W/(m['name']+'_pc.npy'));X,Y,Z=P.T
  keep=(X>a+.3)&(X<b-.3)&(Y>h-.26)&(Y<lobby-.35)&(Z>z-typ*4)&(Z<lip+typ*.35)
  arr=np.c_[Z[keep],Y[keep]];back=float(np.percentile(arr[:,0],3))
  rises=max(1,round((lobby-.75-h)/.16));forward=max(lip-.5,float(np.percentile(arr[:,0],90)))
  if forward-back<.1:back=forward-typ*2
  for v in range(rises):
   y=h+(lobby-h-.68)*v/rises;Y=h+(lobby-h-.68)*(v+1)/rises
   k1=forward-(forward-back)*v/rises;k2=forward-(forward-back)*(v+1)/rises
   o.face(a,b,y,Y,k1,'stone',tag='stairs');o.horizontal(a,b,k2,k1,Y,'pavers','stairs',(0,.15*(v%6),1,.15*(v%6)+.09))
   o.cube(a,b,Y-.024,Y+.012,k1,k1+.024,'edge','detail')
   for x in [a,b]:o.quad([(x,h-.1,k2),(x,h-.1,k1),(x,Y,k1),(x,Y,k2)],'base',tag='stairs')
  o.face(a,b,h,lobby-.68,back-.3,'dark',tag='door')
  for X in [a,b]:
   o.cube(X-.14,X+.14,h-.57,lobby-.54,back,forward,'base','jamb',front='tiles')
  hfill(o,a,b,forward-.18,forward+1.25,h-.12,'pavers','infill')
  for j in [a,b]:o.quad([(j,h,back-.34),(j,h,z),(j,lobby,z),(j,lobby,back-.34)],'base',tag='return')
 else:
  for j in [a,b]:o.quad([(j,lobby,d),(j,lobby,d-typ*4),(j,lintel,d-typ*4),(j,lintel,d)],'cladding',tag='portal')
  hfill(o,a,b,d-typ*5,lip,lobby)
  for X in np.linspace(a,b,max(4,round((b-a)/typ))):o.cube(X-.025,X+.025,lobby,lintel,d-typ*3.96,d-typ*3.86,'trim','detail')


def envelope(m):
 tag=m['name'];Q=np.array(m['Q']);o=plane(tag+'_roof',Q)
 l,r=m['a'],m['b'];h=m['roof'];top=m['top'];deck=m['deck'];lobby=m['lobby'];ground=m['ground']
 i,j,z,Z=m['atrium']
 f=m['front'];b=m['back'];u,v=f['bay'][:2];s,t=b['bay'][:2]
 def bounds(face,x,roof=True):
  return next((row[-1] for row in face['planes'] if row[0]-.00001<=x<=row[1]+.00001 and (row[3]>h if roof else row[2]<deck+.3)),face['plane'])
 rect=m['roofphoto']['rect'];TEX=tag+'roof'
 # Independent flat roofs around a through courtyard. Do not bake a black courtyard onto the roof.
 cols=np.unique([l,r,i,j,u,v,s,t]+[k for face in [f,b] for row in face['planes'] for k in row[:2]])
 for a,c in zip(cols,cols[1:]):
  if c-a<.0002:continue
  mid=(a+c)/2
  front=bounds(f,mid);rear=-bounds(b,mid)
  if u<mid<v:front=min(f['plane']-f['bay'][4],max(Z,f['plane']-f['bay'][4]))
  if s<mid<t:rear=-b['plane']+b['bay'][4]
  pieces=[(rear,front)] if not i<mid<j else [(rear,z),(Z,front)]
  for n,N in pieces:
   if N-n>.01:o.horizontal(a,c,n,N,h,TEX,'roof',uv(rect,a,c,n,N))
 for face in [f,b]:
  a,c,y,p,span=face['bay'];sg=face['s'];d=face['plane'];back=d-span
  v0=plane(tag+'_recess',Q,2,sg)
  v0.horizontal(a,c,back,d,p,'pavers','terrace')
  v0.face(a,c,p,y,d-.14,'cladding',tag='terrace',back=True)
  v0.horizontal(a,c,d-.14,d,y,'edge','terrace')
  # Deep recessed roof terraces, including side returns
  for x,g0 in [(a,-1),(c,1)]:
   nn=bounds(face,x+.05*g0)
   inner=plane(tag+'_recess',Q,0,-g0)
   lo,hi=sorted((sg*back,sg*nn))
   panel(inner,lo,hi,p,top,-g0*x,'tiles','terrace')
   inner.horizontal(lo,hi,-g0*x-.16,-g0*x,top,'cap','terrace')
  v0.face(a,c,p,h,back,'dark',tag='courtglass')
  v0.face(a,c,h,top,back,'tiles',tag='terrace')
  for x in np.linspace(a,c,math.ceil((c-a)/1.32)+1):v0.cube(x-.02,x+.02,p,h,back+.001,back+.062,'trim','detail')
  for left,right,bot,tip,dist in face['planes']:
   if tip>h and bot>deck+1:
    v0.face(left,right,bot,h,dist-.16,'base',tag='roof',back=True)
    # Limit cantilever cheeks to their actual lower panel, not the central bay depth.
    under=next((q[-1] for q in face['planes'] if abs(q[3]-bot)<.01 and min(q[1],right)-max(q[0],left)>.5*(right-left)),dist)
    if abs(under-dist)>.01:
     for x in [left,right]:
      if abs(x-l)<.02 or abs(x-r)<.02:
       v0.quad([(x,bot,under),(x,bot,dist),(x,tip,dist),(x,tip,under)],'edge',tag='return')
 # Sidewalls, base and an exposed gable with separate glazing
 for x,direction in [(l,-1),(r,1)]:
  end=(direction==m['end']['s'])
  e=plane(tag+'_side',Q,0,direction)
  a,c=-bounds(b,x,False),bounds(f,x,False);d=direction*x
  if not end:
   panel(e,a,c,deck,top,d,'tiles')
  else:
   q=m['end']['surfaces'][0];X0,X1=q['rect'][:2];D0=q['z']
   for edge,outer in [(X0,a),(X1,c)]:
    if abs(outer-edge)>.02:panel(e,min(edge,outer),max(edge,outer),deck,top,d,'tiles')
    if abs(d-D0)>.01:e.quad([(edge,deck,D0),(edge,deck,d),(edge,top,d),(edge,top,D0)],'edge',tag='return')
   e.horizontal(X0,X1,min(D0,d),max(D0,d),top,'edge','roof')
  rear=-b['lip'];fore=f['lip']
  e.face(rear,fore,lobby,deck-.5,d-.53,'dark',tag='lowglass')
  e.cube(rear,fore,deck-.5,deck,d-.8,d+.6,'cladding','podium',front='ledge',top='ledge')
  e.cube(rear,fore,lobby-.55,lobby,d-.85,d+1.15,'cladding','podium',front='ledge',top='pavers')
  rail(e,rear,fore,lobby,d+.97,1.)
  panel(e,rear,fore,ground,lobby-.55,d,'tiles','skirt')
  # close rear reveals at the end bays
  for zz in [rear,fore]:
   e.cube(zz-.052,zz+.052,ground,lobby,d-.15,d+.14,'edge','detail')
  e.face(rear,fore,ground-.8,ground,d,'base',tag='footing')
  hfill(e,rear-1.35,fore+1.8,d-1.25,d+2.9,ground-.16,'pavers','infill')
  for k,side in [(a,-1),(c,1)]:
   if abs(k-(rear if side==-1 else fore))>.08:
    edge=rear if side==-1 else fore
    panel(e,min(k,edge),max(k,edge),lobby,deck-.5,d-.56,'dark','return')
 hfill(o,l,r,-b['podium'],f['podium'],lobby-.055)
 # courtyard has independently generated floor bands and vision panels
 for a,c,p,sg,axis in [(i,j,z,1,2),(i,j,Z,-1,2),(z,Z,i,1,0),(z,Z,j,-1,0)]:
  e=plane(tag+'_atrium',Q,axis,sg);d=p*sg
  story=np.median(np.diff(f['grid']['shelves']))
  floors=np.linspace(lobby,h,max(3,round((h-lobby)/story)+1))
  for y,Y in zip(floors,floors[1:]):
   e.face(a,c,y,Y-.82,d,'inside',tag='windows')
   e.cube(a,c,Y-.82,Y,d-.07,d+.11,'cladding','spandrel',front='ledge')
   for x in np.linspace(a,c,math.ceil((c-a)/1.37)+1):e.cube(x-.027,x+.027,y,Y-.82,d,d+.05,'trim','detail')
  e.cube(a,c,h,h+.83,d-.21,d,'edge','roof',front='ledge')
 hfill(o,i,j,z,Z,lobby)
 # roof edge safety rails, cable channels and plant bases aligned to measured walls
 for x in [l,r]:
  a=-bounds(b,x);c=bounds(f,x);d=x+(.15 if x==l else -.15)
  o.cube(d-.085,d+.085,h,top,a,c,'edge','roof')
  o.cube(d-.12,d+.12,top,top+.052,a,c,'cap','roof')
 for k,sign in [(i,-1),(j,1)]:
  if min(abs(k-l),abs(k-r))<typ:continue
  o.cube(k+sign*typ-.057,k+sign*typ+.057,h+.014,h+.10,z-1,Z+1,'alum','equipment')
def bridge(name,m):
 s=ext[name];a,b=s['ends'];l,r=s['lo'],s['hi'];y,Y=s['floor'],s['cap'];q=np.array(m['Q'])
 target=m['b'] if name=='left' else m['a']
 join=lambda z:(target-q[2,0]*z)/q[0,0]
 key=name+'_Bridge';o=Frame(key)
 a,b=(min(join(l),join(r))-.035,L+.01) if name=='left' else (R-.01,max(join(l),join(r))+.035)
 roof=s['roof'];tex(key+'roof',roof['name'])
 o.horizontal(a,b,l,r,Y,key+'roof','roof')
 o.horizontal(a,b,l,r,y,'ceiling','soffit',flip=True)
 for dep,sg in [(r,1),(l,-1)]:
  v0=Frame(key,2,sg);meta=s[name+('_south' if sg>0 else '_north')]
  key1=meta['name'];tex(key1,key1);tex(key1+'pane',key1,'glass',.32,.05)
  im=cv2.imread(str(W/(key1+'.jpg')),0)
  lo,hi=largest(ndi.binary_closing(np.quantile(im,.5,axis=1)<100,iterations=4))
  bot=Y-(Y-y)*hi/len(im);top=Y-(Y-y)*lo/len(im)
  if top-bot<.35*(Y-y):bot=y+.14*(Y-y);top=Y-.10*(Y-y)
  d=dep*sg;rc=(a,b,y,Y)
  for j,k in [(y,bot),(top,Y)]:
   v0.face(a,b,j,k,d,key1,uv(rc,a,b,j,k),'fascia')
  v0.face(a,b,bot,top,d-.11,key1+'pane',uv(rc,a,b,bot,top),'glass')
  for level in [bot,top]:
   v0.horizontal(a,b,d-.11,d,level,'edge','return')
   v0.cube(a,b,level-.026,level+.026,d-.11,d+.018,'iron','frame')
  for x in np.linspace(a,b,round((b-a)/1.22)+1):
   v0.cube(x-.024,x+.024,bot,top,d-.105,d+.01,'trim','detail')
  for h in np.linspace(bot,top,6)[1:-1]:v0.cube(a,b,h-.018,h+.018,d-.10,d-.045,'trim','detail')
  v0.cube(a,b,Y,Y+.64,d-.21,d,'pale','roof',front='ledge')
  v0.cube(a,b,Y+.64,Y+.701,d-.255,d+.04,'cap','roof')
 # continuous deck across the base of the link with a recessed curtain wall
 floor=m['lobby'];q1=max(-m['back']['lip'],-m['back']['podium'])+.42;q2=m['front']['lip']-.6
 o.cube(a,b,floor-.46,floor,q1,q2,'edge','walkway',top='pavers')
 for face in (q1,q2):
  step=b-a
  for u in np.arange(a,b-1,step/4):
   o.cube(u,u+.33,m['ground']-.14,floor-.38,face-.15,face+.18,'edge','foundation')
  # plinth tie against the gable returns
  o.cube(a,b,floor-.75,floor-.46,face-.16,face+.19,'cladding','edge',front='ledge')
 for z,sg in [(q1,-1),(q2,1)]:
  v0=Frame(key,2,sg)
  v0.face(a,b,m['ground'],floor-.45,z*sg-.86,'dark',tag='groundglass')
  rail(v0,a,b,floor,z*sg-.17,1.)
 # two flights and an intermediate landing, generate steps with closed risers
 lowZ,highZ,low,high=s['stair']
 start=a if name=='left' else b;end=b if name=='left' else a
 for i in range(2):
  x0=start if i==0 else end;x1=end if i==0 else start
  y0=low-i*(high-low);y1=high-i*(high-low)
  z0=lowZ+i*(highZ-lowZ)*.5;z1=z0+.495*(highZ-lowZ)
  N=round((y1-y0)/.169);nx=N//2;mid=(a+b)/2;landing=.1*(b-a);ks=np.sign(x1-x0)
  xs=np.r_[np.linspace(x0,mid-landing*ks,nx+1),np.linspace(mid+landing*ks,x1,N-nx+1)]
  ys=np.r_[np.linspace(y0,(y0+y1)/2,nx+1),np.linspace((y0+y1)/2,y1,N-nx+1)]
  for x,X,lo,hi in zip(xs,xs[1:],ys,ys[1:]):
   o.horizontal(min(x,X),max(x,X),z0,z1,lo,'tread','stairs')
   if hi>lo+.001:o.quad([(X,lo,z0),(X,lo,z1),(X,hi,z1),(X,hi,z0)],'stone',tag='stairs')
   o.horizontal(min(x,X),max(x,X),z0,z1,lo-.28,'stone','stairs',flip=True)
   for z in [z0,z1]:
    o.quad([(x,lo-.32,z),(X,hi-.32,z),(X,hi+.14,z),(x,lo+.14,z)],'edge',tag='stairs')
    o.cube(min(x,X),min(x,X)+.034,lo+.10,lo+.96,z-.018,z+.018,'iron','detail')
    for offset in [.46,.94]:
     o.quad([(x,lo+offset,z),(X,hi+offset,z),(X,hi+offset+.053,z),(x,lo+offset+.053,z)],'iron',tag='rail')
 # Close only the band between the inclined landings. Keep the area above the lower flight open.
 for j in [lowZ,highZ]:
  for u,v in zip(np.linspace(a,b,13),np.linspace(a,b,13)[1:]):
   slope=lambda X: (low-(high-low)*(X-a)/(b-a)) if name=='left' else (low-(high-low)*(b-X)/(b-a))
   o.quad([(u,floor,j),(v,floor,j),(v,slope(v)-.35,j),(u,slope(u)-.35,j)],'inside',tag='glass')
   o.cube(u-.027,u+.027,floor,slope(u)-.35,j-.04,j+.04,'iron','frame')
  o.cube(a,b,floor+.35,floor+.81,j-.1,j+.1,'cladding','frame')
 # Mid-flight safety rails, wall stringers and upper sill.
 for ht in (low+.5,low+.93):
  o.cube(a,b,ht,ht+.045,lowZ+.01,lowZ+.045,'iron','rail')
 # Beneath the stepped walkway, add the steel supports at its two ends
 for x in (a+.15,b-.15):
  for z in [lowZ+.2,highZ-.2]:
   o.cube(x-.11,x+.11,floor,low-.18,z-.11,z+.11,'trim','posts')
 # Attach the podium to the adjacent survey, leaving the original tower coordinate unchanged
 hfill(o,a,b,q1-1.5,q2+2.,m['ground']-.19,'pavers','infill')
 for u in np.arange(a,b,1.25):
  for z in [q1+.88,q2-.88]:
   o.cube(u-.019,u+.019,m['ground'],floor-.40,z-.045,z+.045,'iron','detail')
 # Broad projecting weather lip and brushed mullions along bridge
 for z in [l,r]:
  o.cube(a,b,y-.063,y+.02,z-.08,z+.08,'trim','frame')


def rebuild():
 configure();mat('alum',(147,154,164),'metal',.64,.08);mat('pale',(196,193,190))
 for k,m in wings.items():
  for side in ['front','back','end']:annotate(m,side)
  for side in ['front','back','end']:skin(m,side)
  envelope(m)
  bridge(k,m)
 save(W/'resolved.json',wings)
 print(write_glb(W/'wings.glb'));print(write_glb(W/'wingsRF.glb',True))
if __name__=='__main__':rebuild()

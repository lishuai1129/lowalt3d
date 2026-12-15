from scipy.signal import find_peaks
from scipy import ndimage as ndi
import numpy as np
from .scene import W, save
from .locate import modes
from .layout import names, raster, side
def runs(mask):
 a=np.diff(np.r_[0,np.asarray(mask,'i'),0])
 return list(zip(np.flatnonzero(a==1),np.flatnonzero(a==-1)))
def gap(info,p):
 l,r,g,t,z,axis,s=info;step=.10
 a,b,c=raster(info,p,step)
 density=ndi.uniform_filter((c>0).astype(float),size=6)
 # largest unsupported rectangle bracketed by two high-support jambs, above the ground band
 h,w=c.shape
 cand=ndi.binary_opening(density<.115,structure=np.ones((8,8)))
 candidates=[]
 for row in range(h//3,9*h//10):
  for i,j in runs(cand[row]):
   if i<.05*w or j>.95*w or (j-i)<w*.055:continue
   xs=slice(i+(j-i)//6,j-(j-i)//6)
   for a0,b0 in runs(np.mean(density[:,xs]<.12,axis=1)>.75):
    if a0<=row<b0 and a0>h*.18 and b0-a0>h*.10:
     candidates.append(((j-i)*(b0-a0),i,j,a0,b0))
 if not candidates:return None
 _,i,j,a,b=max(candidates)
 # use raw visibility at central rows, to remove smoothing offset
 xs=(density[a+(b-a)//4:b-(b-a)//4]<.37).mean(0)>.5
 for i0,j0 in runs(xs):
  if i0<(i+j)//2<j0:i,j=i0,j0;break
 x0,x1=l+i*(r-l)/w,l+j*(r-l)/w
 yy=t-np.array([a,b])*(t-g)/h
 return [x0,x1,*yy]
def gridfit(info,p,verbose=False):
 l,r,g,t,z,axis,s=info;H=t-g
 X,Y,Z=p.T
 upper=(Y>g+.29*H)&(Y<t-.045*H)
 peaks=modes(Z[upper],st=.038,minsep=.24,n=15)
 # Test all depth modes for repeated narrow, tall vertical projections, not the main wall itself.
 opts=[]
 for depth in peaks:
  xl=X[upper&(abs(Z-depth)<.14)]
  if len(xl)<len(p)*.004:continue
  step=.023
  hist,e=np.histogram(xl,range=(l,r),bins=round((r-l)/step))
  curve=ndi.gaussian_filter1d(hist.astype(float),1.35)
  ids,props=find_peaks(curve,distance=.16/step,prominence=np.quantile(curve,.985)*.15)
  pos=(e[ids]+e[ids+1])*.5
  # hypothesize periods from observed spacings
  if len(ids)<5:continue
  for period in np.unique(np.round(np.diff(pos),2)):
   if period<.18 or period>H*.12:continue
   seq=[0]
   for j in range(1,len(ids)+1):
    if j<len(ids) and abs(pos[j]-pos[seq[-1]]-period)<period*.16:
     seq.append(j);continue
    if len(seq)>=5:
     u=pos[seq]
     spacing=np.median(np.diff(u))
     a0=max(0,ids[seq[0]]-2);a1=ids[seq[-1]]+3
     score=len(u)*(np.median(props['prominences'][seq])/max(np.median(curve[ids[seq]]),1))*np.log1p(np.median(curve[ids[seq]]))
     if (u[-1]-u[0])>.12*(r-l):opts.append((score,depth,u.copy(),spacing))
    seq=[j]
 if not opts:return None
 score,zf,u,spacing=max(opts,key=lambda v:v[0])
 if score<25:return None
 span=(X>=u[0]-spacing/2)&(X<=u[-1]+spacing/2)
 d=Z[span&upper]
 # high planar support behind the fin field in gaps between ribs
 nn=np.searchsorted((u[1:]+u[:-1])/2,X)
 ad=abs(X-u[nn]);q=Z[upper&span&(ad>spacing*.28)&(Z<zf-spacing*.5)]
 if len(q)<400:return None
 wall=modes(q,st=.037,minsep=.16,n=3)[0]
 if abs(zf-wall)>spacing*5:return None
 gr=span&(ad<spacing*.13)&(abs(Z-zf)<min(spacing*.3,.25))
 a1=np.bincount(nn[gr])
 if verbose:print('scores',[(round(s),round(float(z),3),len(q)) for s,z,q,dd in sorted(opts,key=lambda v:-v[0])[:3]])
 mids=[];yr=[]
 for i,ui in enumerate(u):
  mask=gr&(nn==i)&(Y>g+.20*H)
  ys=Y[mask]
  mids.append(float(np.median(X[mask])))
  yr.append(np.percentile(ys,[2,98]))
 yr=np.array(yr);bot=ndi.median_filter(yr[:,0],size=3);top=ndi.median_filter(yr[:,1],size=3)
 # estimate blade width and depth from dense support
 width=float(np.quantile(ad[gr],.56)*2)
 d=Z[span&(ad<width*.65)&upper&(Z>wall)]
 face=float(np.median(d[abs(d-zf)<width]))
 dd=modes(d[d<face-width*1.5],st=.023,minsep=.12)
 inner=next((q for q in dd if q>wall+.3*(face-wall)),np.percentile(d,30))
 wall=float(np.median(q[abs(q-wall)<.085]))
 # horizontal supports from density accumulation in clutter-free portions between fins
 shelf=(ad>spacing*.15)&span&(Z>wall+.1)&(Z<face-.10)&(Y>g+.18*H)&(Y<t)
 y=Y[shelf];edges=np.arange(g,t,.04)
 freq=ndi.gaussian_filter1d(np.histogram(y,edges)[0].astype(float),1.15)
 idx,info0=find_peaks(freq,prominence=np.percentile(freq,99)*.125,distance=max(3,round(spacing*2/.04)))
 shelves=edges[idx]+.02
 return dict(x=mids,z=face,wall=wall,width=width,inner=inner,step=spacing,bottom=bot,top=top,shelves=shelves,score=score)
def infer(name):
 info,p=side(name);l,r,g,t,z,axis,s=info;H=t-g
 X,Y,Z=p.T
 opening=gap(info,p)
 grid=gridfit(info,p,True)
 if opening and axis==0:opening=None
 print(name,'opening',np.around(opening,3) if opening else None)
 if grid: print('screen',len(grid['x']),np.round([grid[k] for k in ['z','wall','width','inner','step']],3),'x',np.round(grid['x'][::max(1,len(grid['x'])-1)],2),'shelves',np.round(grid['shelves'],2),'bottom',np.round(np.percentile(grid['bottom'],[5,50,95]),2))
 # Estimate dominant wall plane per column via geometric density independent of photo labels.
 m=(Y>g+.31*H)&(Y<t-.06*H)
 if grid:
  u=grid['x'];step=grid['step'];a=u[0]-step*.50;b=u[-1]+step*.50
  if axis==2:m&=(X<a)|(X>b)|(abs(Z-grid['wall'])<step*.28)
 dx=.16;xx=np.linspace(l,r,round((r-l)/dx)+1)
 zz=np.arange(z-.26*H,z+.10*H,.044)
 a=ndi.gaussian_filter(np.histogram2d(X[m],Z[m],bins=[xx,zz])[0],(1.45,1.7))
 d=zz[a.argmax(1)]+.022
 if grid and axis==2:d[(xx[1:]>u[0]-step*.45)&(xx[:-1]<u[-1]+step*.45)]=grid['wall']
 if axis==0:
  # use the continuous perimeter as conservative estimate for hidden contiguous sides
  d[:]=z
 d=ndi.median_filter(d,7)
 groups=np.split(np.arange(len(d)),np.flatnonzero(abs(np.diff(d))>.093)+1)
 good=[k for k in groups if len(k)>.028*len(d)]
 if not good:good=[np.arange(len(d))]
 ends=[l]+[(xx[k[-1]+1]+xx[n[0]])/2 for k,n in zip(good,good[1:])]+[r]
 walls=[]
 for i,grp in enumerate(good):
  left,right=ends[i:i+2]
  d0=float(np.median(d[grp]));inside=(X>left)&(X<right)
  if grid and axis==2 and min(right,u[-1])-max(left,u[0])>(right-left)*.5:d0=grid['wall']
  points=Y[inside&(abs(Z-d0)<.17)]
  bounds=np.arange(g,t,.12);ct=ndi.gaussian_filter1d(np.histogram(points,bounds)[0].astype(float),1.2)
  mask=ndi.binary_closing(ct>np.percentile(ct,85)*.064,iterations=6)
  spans=runs(mask)
  start=bounds[max(spans,key=lambda q:q[1]-q[0])[0]] if spans else g
  walls.append([left,right,d0,start])
 print('planes',np.round(walls,2).tolist())
 return dict(info=info,grid=grid,opening=opening,planes=walls)
if __name__=='__main__':save(W/'segments.json',{k:infer(k) for k in names})

from scipy.signal import find_peaks
from scipy import ndimage as ndi
import numpy as np
from .peaks import modes
def raster(info,p,step=.09):
 l,r,g,t,z,axis,s=info
 nx,ny=round((r-l)/step),round((t-g)/step)
 X,Y,Z=p.T
 xi=np.clip(((X-l)*nx/(r-l)).astype(int),0,nx-1);yi=np.clip(((t-Y)*ny/(t-g)).astype(int),0,ny-1)
 shape=(ny,nx)
 maxz=np.full(shape,-np.inf);np.maximum.at(maxz,(yi,xi),Z)
 minz=np.full(shape,np.inf);np.minimum.at(minz,(yi,xi),Z)
 count=np.bincount(yi*nx+xi,minlength=nx*ny).reshape(shape)
 return maxz,minz,count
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
 if score<24:return None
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

from scipy import ndimage as ndi
import numpy as np
from ..common.base import G, L, Pts, R, T, Z0, Z1
from ..common.peaks import modes
def detect():
 p=Pts();x,y,z=p.T
 around=(y>G+.63*(T-G))&(z>Z0-5)&(z<Z1+6)
 h=np.histogram(x[around],np.arange(-260,260,.5))[0]
 q=h>np.percentile(h,90)*.19
 ids=ndi.label(ndi.binary_closing(q,iterations=3))[0]
 print('buildings')
 found={}
 for i in np.unique(ids)[1:]:
  xx=np.nonzero(ids==i)[0]*.5-260
  if np.ptp(xx)<.32*(R-L):continue
  a,b=xx[0],xx[-1]+.5
  print('interval',a,b)
  ix=around&(x>a)&(x<b)
  X,Y,Z=p[ix].T
  print('xyz',modes(X,n=15).round(2),modes(Y,n=6).round(2),modes(Z,n=12).round(2))
  if a<L and b>R:
   for pa,pb in [(a,L),(R,b)]:
    sel=(X>pa+.01)&(X<pb-.01)
    print('side',pa,pb,modes(X[sel],n=15).round(2),modes(Y[sel],n=6).round(2),modes(Z[sel],n=12).round(2))
 ybase=modes(y[(z>Z0)&(z<Z1)&(y>G)&(y<G+.25*(T-G))])[0]
 print('ybase',ybase)
 # at mid height, separate wings by the main body already known from previous extraction
 for n,m in [('left',x<L),('right',x>R)]:
  pts=p[around&m];X,Y,Z=pts.T
  ro=modes(Y)[0]
  mask=(abs(Y-ro)<.29)
  qx=X[mask];xh=np.histogram(qx,np.arange(-260,260,.4))[0]
  ids=ndi.label(ndi.binary_closing(xh>np.percentile(xh[xh>0],70)*.32,iterations=4))[0]
  idx=np.argmax(np.bincount(ids)[1:])+1
  u=np.flatnonzero(ids==idx)*.4-260
  a,b=min(u),max(u)+.4
  print(n,'roof',ro,'range',a,b)
  inside=(X>a+.1)&(X<b-.1)
  print('levels',modes(Y[inside],n=5).round(2),'z',modes(Z[inside],n=10).round(2))
  print('walls',modes(X[abs(X-a)<4],n=4),modes(X[abs(X-b)<4],n=4))
  for j in np.arange(a,b,3):
   sel=(X>j)&(X<j+3)
   if sel.sum():print(round(j,1),np.percentile(Z[sel],[1,99]).round(2),modes(Z[sel],n=4).round(2))
if __name__=='__main__':detect()

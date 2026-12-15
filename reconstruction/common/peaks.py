import numpy as np
from scipy import ndimage as ndi
from scipy.signal import find_peaks
def modes(x,st=.046,minsep=.4,n=10):
 x=np.asarray(x);x=x[np.isfinite(x)]
 if not len(x):return np.array([])
 lo=x.min()-.25
 h=ndi.gaussian_filter1d(np.bincount(np.int32((x-lo)/st),minlength=round((x.max()-lo+.3)/st)).astype(float),1)
 p=find_peaks(h,distance=max(1,minsep/st))[0]
 p=p[np.argsort(-h[p])[:n]]
 return lo+(p+.5)*st

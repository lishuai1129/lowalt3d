import numpy as np
from scipy import ndimage as ndi
from scipy.signal import find_peaks


def modes(x, st=0.046, minsep=0.4, n=10):
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    if not len(x):
        return np.array([])
    lo = x.min() - 0.25
    h = ndi.gaussian_filter1d(
        np.bincount(np.int32((x - lo) / st), minlength=round((x.max() - lo + 0.3) / st)).astype(float), 1
    )
    p = find_peaks(h, distance=max(1, minsep / st))[0]
    p = p[np.argsort(-h[p])[:n]]
    return lo + (p + 0.5) * st

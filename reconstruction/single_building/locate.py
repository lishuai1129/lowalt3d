import math
from itertools import combinations

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import find_peaks

from .scene import W, cams, cloud, ray, read, save, unit


def locate():
    hits = read(W / "hits.json")
    valid = [
        h for h in hits if h["score"] >= 0.71 and h["name"] == max(hits, key=lambda t: t["score"])["name"]
    ]
    if len(valid) < 3:
        valid = [h for h in hits if h["score"] > 0.68]
    assert len(valid) >= 3, "insufficient text views"
    obs = [cams[h["index"]] for h in valid]
    b = np.array([h["bbox"] for h in valid], float)
    p = np.stack([c["p"] for c in obs])

    def intersect(frac):
        uv = b[:, :2] + (b[:, 2:] - b[:, :2]) * [frac, 0.5]
        ds = np.array([ray(c, q) for c, q in zip(obs, uv)])
        pr = np.eye(3) - ds[:, :, None] * ds[:, None, :]
        rhs = (pr @ p[:, :, None])[:, :, 0]

        def solve(sel):
            return np.linalg.lstsq(pr[sel].sum(0), rhs[sel].sum(0), rcond=None)[0]

        errs = lambda q: np.linalg.norm(pr @ q - rhs, axis=1)
        candidates = [
            solve([i, j])
            for i, j in combinations(range(len(obs)), 2)
            if np.linalg.norm(ds[i] - ds[j]) > 0.05
        ]
        q = min(candidates, key=lambda v: np.median(errs(v)))
        for _ in range(4):
            e = errs(q)
            sel = e <= max(0.20, np.median(e) * 2.5)
            q = solve(sel)
        return q, sel, errs(q)

    C, keep, E = intersect(0.5)
    a = intersect(0)[0]
    b = intersect(1)[0]
    width = np.linalg.norm(b - a)
    y = np.array([0.0, 0.0, 1.0])
    x = unit((b - a) * [1, 1, 0])
    z = unit(np.cross(x, y))
    assert np.median((p - C) @ z) > 0
    P = cloud()
    # Estimate a Manhattan frame by maximizing concentration of the two horizontal point projections.
    near = P[::13] - C
    near = near[np.linalg.norm(near, axis=1) < width * 1.65]
    u, v = near @ x, near @ z

    def energy(th):
        j = math.sin(th)
        k = math.cos(th)
        result = 0
        for t in [u * k + v * j, v * k - u * j]:
            a0 = ndi.gaussian_filter1d(np.bincount(((t - t.min()) / 0.04).astype("i")).astype("f"), 2)
            result += np.sum(a0**2)
        return result

    best = 0.0
    for r in [0.21, 0.009, 0.0004]:
        best = max(np.linspace(best - r, best + r, 51), key=energy)
    x = x * np.cos(best) + z * np.sin(best)
    z = unit(np.cross(x, y))
    B = np.stack([x, y, z], axis=1)
    q = near @ B
    # Vertical rotation refinement via robust local planar support.
    for dim in [0, 2]:

        def support(slope):
            d = q[:, dim] + q[:, 1] * slope
            a = ndi.gaussian_filter1d(np.bincount(((d - d.min()) / 0.035).astype("i")).astype("f"), 1.35)
            return (a * a).sum()

        sl = max(np.linspace(-0.055, 0.055, 59), key=support)
        v0 = B[:, dim].copy()
        B[:, dim] = unit(v0 + sl * B[:, 1])
        B[:, 1] = unit(B[:, 1] - sl * v0)
    print("text", C, "count", len(valid), keep.sum(), "width", width, "med err", np.median(E), "axes", B)
    A = np.lib.format.open_memmap(W / "local.npy", "w+", dtype="f", shape=P.shape)
    for i in range(0, len(P), 500000):
        A[i : i + 500000] = (P[i : i + 500000] - C) @ B
    A.flush()
    save(
        W / "sign.json",
        dict(
            origin=C,
            B=B,
            sign_span=width,
            ocr_hits=len(hits),
            sign_inliers=[valid[i] for i in np.flatnonzero(keep)],
            median_residual=np.median(E),
        ),
    )
    return A, width


def modes(x, st=0.05, minsep=0.4, n=10):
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


def roi(A, width):
    x, y, z = A.T
    d = width
    # Get roof and base levels from the high and low modes in the sign neighbourhood.
    v = y[(abs(x) < d) & (z > -d) & (z < d)]
    h = modes(v, n=30)
    hi = np.percentile(v, 99)
    ry = h[np.argmin(abs(h - hi))]
    by = h[np.argmin(abs(h - np.percentile(v, 1)))]
    print("Y", h[:14].round(2), "levels", ry, by, hi)
    # Connected roof ridges, selected by proximity to triangulated sign.
    P = A[abs(y - ry) < 0.34]
    res = 0.25
    lo = P[:, [0, 2]].min(0) - 2
    ix, iz = np.int32((P[:, [0, 2]] - lo) / res).T
    occ = np.zeros((iz.max() + 4, ix.max() + 4), "uint8")
    occ[iz, ix] = 1
    closed = cv2.dilate(
        cv2.morphologyEx(occ, cv2.MORPH_CLOSE, np.ones((5, 5), "uint8")), np.ones((3, 3), "uint8")
    )
    n, L, st, ct = cv2.connectedComponentsWithStats(closed)
    lab = L[iz, ix]
    sel = st[lab, 4] > st[1:, 4].max() * 0.015
    q = lab[sel][np.argmin(np.linalg.norm(P[sel][:, [0, 2]], axis=1))]
    P = P[lab == q]
    ext = np.percentile(P[:, [0, 2]], [0.35, 99.65], axis=0)
    print("ridge", len(P), ext)
    for dim in [0, 2]:
        print("peaks", dim, modes(P[:, dim], n=24).round(2))
    r = read(W / "sign.json")
    save(W / "roi.json", dict(**r, roof=ry, base=by, bounds=ext))


if __name__ == "__main__":
    roi(*locate())

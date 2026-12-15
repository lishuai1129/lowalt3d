import cv2
import numpy as np
from scipy import ndimage as ndi

from .locate import modes
from .scene import W, jpg, read, save, unit


def rfit(u, v, h, cut):
    a = np.c_[u, v, np.ones(len(h))]
    idx = np.ones(len(h), bool)
    for k in range(6):
        p = np.linalg.lstsq(a[idx], h[idx], rcond=None)[0]
        d = abs(a @ p - h)
        idx = d <= max(np.quantile(d, 0.57), cut)
    return p


def align():
    m = read(W / "roi.json")
    w = m["sign_span"]
    A = np.load(W / "local.npy", mmap_mode="r")
    (a, b), (u, v) = m["bounds"]
    t = m["roof"]
    g = m["base"]
    H = t - g
    X, Y, Z = A.T
    p = A[
        (X > a - 0.10 * w)
        & (X < u + 0.10 * w)
        & (Z > b - 0.15 * w)
        & (Z < v + 0.15 * w)
        & (Y > g - 0.15 * w)
        & (Y < t + 0.25 * w)
    ]
    x, y, z = p.T
    mask = (abs(y - t) < 0.25) & (x > a) & (x < u) & (z > b) & (z < v)
    p1 = rfit(x[mask], z[mask], y[mask], 0.032)
    up = unit(np.array([-p1[0], 1.0, -p1[1]]))
    # derive side slope from bins across both vertical returns
    slopes = []
    for d in (a, u):
        k = (abs(x - d) < 0.064 * w) & (y > g + 0.29 * H) & (y < t - 0.08 * H)
        M = modes(x[k], st=0.048)
        if len(M):
            k &= abs(x - M[0]) < 0.035 * w
            if k.sum() > 300:
                slopes.append(rfit(z[k], y[k], x[k], 0.046)[0])
    yaw = np.median(slopes) if slopes else 0.0
    xx = unit(np.array([1, 0, -yaw]))
    zz = unit(np.cross(xx, up))
    C = np.stack([np.cross(up, zz), up, zz], 1)
    p = (p @ C).astype("f")
    x, y, z = p.T
    t = modes(y[abs(y - t) < 0.65])[0]
    g = modes(y[abs(y - g) < 0.55])[0]
    hard = (y > g + 0.31 * H) & (y < t - 0.055 * H)
    lo, hi = [modes(x[hard & (abs(x - d) < 0.08 * w)])[0] for d in (a, u)]
    q = p[(abs(y - t) < 0.29) & (x >= lo - 0.3) & (x <= hi + 0.3)]
    z1, z2 = np.percentile(q[:, 2], [0.24, 99.76])
    meta = dict(
        **m,
        axes_enu=(np.array(m["B"]) @ C),
        center_enu=m["origin"],
        levels=[g, t],
        span=[lo, hi, z1, z2],
        point_count=len(p),
    )
    save(W / "frame.json", meta)
    np.save(W / "block", p)
    print("axes", C, "span", meta["span"], "ground roof", g, t, "points", len(p))


def inputs():
    A = read(W / "frame.json")
    return A, np.load(W / "block.npy", mmap_mode="r")


def side(name):
    m, p = inputs()
    l, r, b, f = m["span"]
    g, t = m["levels"]
    axis, s = {"front": (2, 1), "rear": (2, -1), "east": (0, 1), "west": (0, -1)}[name]
    if axis == 2:
        lo, hi, z = (l, r, f if s > 0 else -b)
    else:
        lo, hi, z = (b, f, r if s > 0 else -l)
    x, y, d = p[:, 2 - axis], p[:, 1], p[:, axis] * s
    q = (
        (d > z - 0.26 * (t - g))
        & (d < z + 0.10 * (t - g))
        & (x >= lo)
        & (x <= hi)
        & (y >= g - 0.1)
        & (y <= t + 0.1)
    )
    return (lo, hi, g, t, z, axis, s), np.stack([x[q], y[q], d[q]], 1)


def nearest(mat):
    k = ~np.isfinite(mat)
    if k.any():
        return mat[tuple(ndi.distance_transform_edt(k, return_distances=False, return_indices=True))]
    return mat


def raster(info, p, step=0.09):
    l, r, g, t, z, axis, s = info
    nx, ny = round((r - l) / step), round((t - g) / step)
    X, Y, Z = p.T
    xi = np.clip(((X - l) * nx / (r - l)).astype(int), 0, nx - 1)
    yi = np.clip(((t - Y) * ny / (t - g)).astype(int), 0, ny - 1)
    shape = (ny, nx)
    maxz = np.full(shape, -np.inf)
    np.maximum.at(maxz, (yi, xi), Z)
    minz = np.full(shape, np.inf)
    np.minimum.at(minz, (yi, xi), Z)
    count = np.bincount(yi * nx + xi, minlength=nx * ny).reshape(shape)
    return maxz, minz, count


names = ["front", "rear", "east", "west"]


def debug():
    for n in names:
        info, p = side(n)
        l, r, g, t, z, axis, s = info
        X, Y, Z = p.T
        print(
            n,
            len(p),
            "peaks",
            modes(Z[(Y > g + 0.30 * (t - g)) & (Y < t - 0.10 * (t - g))], minsep=0.27, n=10).round(3),
        )
        a, b, c = raster(info, p)
        im = cv2.applyColorMap(np.clip((a - z + 6) * 33, 0, 255).astype("uint8"), cv2.COLORMAP_TURBO)
        im[c == 0] = 10
        jpg("depth_" + n, im)


if __name__ == "__main__":
    align()
    debug()

from functools import lru_cache

import cv2
import numpy as np

from .layout import names, side
from .locate import modes
from .scene import W, cams, jpg, read, save, src, thumb

frame = read(W / "frame.json")
B = np.array(frame["axes_enu"])
O = np.array(frame["origin"])
walls = read(W / "segments.json")
for c in cams:
    c["q"] = (c["p"] - O) @ B
    c["rot"] = B.T @ c["r"]
    c["res"] = c["K"][0] * (1 if c["native"][0] == 1 else 1)
# Relative camera pixel scale from original JPEG headers, including high-resolution sources.
from PIL import Image

for c in cams:
    with Image.open(src / c["fn"]) as im:
        c["res"] = c["K"][0] * im.width / c["native"][2]


def views(axis, s, a, b, l, t, d):
    xs, ys = np.meshgrid(np.linspace(a, b, 8), np.linspace(l, t, 6))
    p = np.stack([xs, ys, np.full_like(xs, d * s)], axis=-1)
    p = p[:, :, [2, 1, 0] if axis == 0 else [0, 2, 1] if axis == 1 else [0, 1, 2]].reshape(-1, 3)
    mid = p.mean(0)
    results = []
    for c in cams:
        delta = c["q"] - mid
        ds = np.linalg.norm(delta)
        cs = s * delta[axis] / ds
        if cs < 0.22:
            continue
        zz = (p - c["q"]) @ c["rot"]
        uv = zz[:, :2] * c["K"] / np.maximum(zz[:, 2:], 0.01) / c["o"]
        fraction = np.mean((np.max(abs(uv), axis=1) < 0.985) & (zz[:, 2] > 0))
        if fraction < 0.15:
            continue
        score = (
            cs**2.3 * (c["res"] / ds) ** 0.69 * fraction**3.1 * np.exp(-0.22 * np.linalg.norm(uv.mean(0)))
        )
        results.append(
            (
                score,
                c["idx"],
                cs,
                c["res"] / ds,
                fraction,
                (delta[2 - axis] if axis != 1 else delta[0]) / ds,
            )
        )
    results.sort(reverse=True)
    return results


@lru_cache(4)
def full(i):
    return cv2.imdecode(np.fromfile(src / cams[i]["fn"], np.uint8), 1)


def sample(i, pts):
    c = cams[i]
    k = c["native"]
    im = full(i)
    p = (pts - c["q"]) @ c["rot"]
    u = p[..., 0] / p[..., 2]
    v = p[..., 1] / p[..., 2]
    a, b, d, e = k[8:]
    r = u * u + v * v
    f = 1 + (a + b * r) * r
    px = (k[4] * (u * f + 2 * d * u * v + e * (r + 2 * u * u)) + k[6]) * im.shape[1] / k[2] - 0.5
    py = (k[5] * (v * f + d * (r + 2 * v * v) + 2 * e * u * v) + k[7]) * im.shape[0] / k[3] - 0.5
    return cv2.remap(im, px.astype("f"), py.astype("f"), cv2.INTER_LINEAR)


def ortho(i, axis, s, a, b, l, t, d, w, h):
    buf = np.zeros((h, w, 3), np.uint8)
    for offset in range(0, h, 140):
        j, k = np.mgrid[offset : min(h, offset + 140), :w]
        x = a + (k + 0.5) / w * (b - a)
        y = t - (j + 0.5) / h * (t - l)
        z = np.broadcast_to(s * d, x.shape) if np.isscalar(d) else s * d[offset : offset + len(j)]
        xyz = np.stack([(x, y, z), (x, z, y), (z, y, x)][{2: 0, 1: 1, 0: 2}[axis]], -1)
        buf[offset : offset + len(j)] = sample(i, xyz)
    return buf


def choose(axis, s, a, b, l, t, d, number):
    vs = views(axis, s, a, b, l, t, d)
    result = []
    for x in vs:
        if x[0] < vs[0][0] * 0.2:
            break
        if any(abs(v[-1] - x[-1]) < 0.073 for v in result):
            continue
        result.append(x)
        if len(result) >= number:
            break
    return result


def bake(name, axis, s, l, r, b, t, d, grid=None, maxres=108):
    vs = choose(axis, s, l, r, b, t, d, 6 if grid else 2)
    if not vs:
        return None
    res = min(maxres, 3920 / max(r - l, t - b), max(28, vs[0][3] * vs[0][2]))
    w = round((r - l) * res)
    h = round((t - b) * res)
    agg = np.zeros((h, w, 3), np.float32)
    total = np.zeros((h, w, 1), "f")
    xs = l + (np.arange(w) + 0.5) * (r - l) / w
    for j, (score, i, cs, meter, frac, k) in enumerate(vs):
        if j > 0 and not grid and total.min() > 0.001:
            break
        im = ortho(i, axis, s, l, r, b, t, d, w, h)
        wt = np.ones(w)
        if grid:
            fins = np.array(grid["x"])
            q = cams[i]["q"]
            slope = (q[2 - axis] - xs) / (s * q[axis] - d)
            for depth in np.linspace(grid["z"], grid["inner"], 4):
                loc = xs + slope * (depth - d)
                sep = np.min(abs(loc[:, None] - fins), axis=1)
                wt = np.minimum(
                    wt, np.clip((sep - 0.77 * grid["width"]) / (grid["width"] + 0.015), 0.002, 1)
                )
            wt *= np.exp(-4 * slope * slope)
        mult = (score / vs[0][0]) * (1 if j == 0 else 0.28 if grid else 0.008)
        wt = ((wt[None, :, None] * mult) * (im.max(2, keepdims=True) > 0)).astype("f")
        agg += im * wt
        total += wt
    im = np.clip(agg / np.maximum(1e-9, total), 0, 255).astype("uint8")
    coverage = float((total > 0).mean())
    if coverage < 0.99:
        # side textures with missing data are not projected on an unseen wall
        pass
    im = cv2.addWeighted(im, 1.44, cv2.GaussianBlur(im, (0, 0), 1.4), -0.44, 0)
    jpg(name, im, 96)
    thumb("s_" + name, im, 590)
    print(name, im.shape, [c[1] for c in vs], round(coverage, 3))
    return dict(
        name=name,
        rect=[l, r, b, t],
        z=d,
        axis=axis,
        s=s,
        w=w,
        h=h,
        views=[int(v[1]) for v in vs],
        coverage=coverage,
    )


def build():
    db = {}
    for name in names:
        q = walls[name]
        z = q["grid"]
        l, r, g, t, d, axis, s = q["info"]
        ps = q["planes"]
        start = float(np.median([p[3] for p in ps if (t - p[3]) >= (t - g) * 0.57]))
        if not np.isfinite(start):
            start = min(p[3] for p in ps)
        q["bottom"] = start
        p, allpts = side(name)
        for i, (a, b, dp, y0) in enumerate(ps):
            screened = z and a < np.mean(z["x"]) < b
            if not screened and axis == 2 and y0 > start + (t - g) * 0.12:
                x, y, depth = allpts.T
                sub = depth[(x > a) & (x < b) & (y > start) & (y < y0) & (depth < dp - 0.16)]
                if len(sub) > 500:
                    more = modes(sub, minsep=0.32)
                    if len(more):
                        db[name + "Under"] = bake(
                            name + "Under", axis, s, a, b, start, y0, more[0], None, 94
                        )
            else:
                y0 = start
            tag = name + str(i)
            if axis == 2:
                db[tag] = bake(
                    tag, axis, s, a, b, y0, t, dp, z if screened else None, 138 if not screened else 109
                )
            elif screened:
                a = max(a, min(z["x"]) - z["step"])
                b = min(b, max(z["x"]) + z["step"])
                db[tag] = bake(tag, axis, s, a, b, start, t, dp, z, 83)
        save(W / "atlases.json", db)
    # rectified sign and estimated depth for image segmentation
    hs = frame["sign_inliers"]
    ar = np.median([(e["bbox"][3] - e["bbox"][1]) / (e["bbox"][2] - e["bbox"][0]) for e in hs])
    w = frame["sign_span"]
    h = w * ar * 1.45
    db["legend"] = bake("legend", 2, 1, -w * 0.56, w * 0.56, -h * 0.5, h * 0.5, 0, None, 172)
    save(W / "atlases.json", db)
    save(W / "walls.json", walls)


if __name__ == "__main__":
    build()

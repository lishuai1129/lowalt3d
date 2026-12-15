import numpy as np

from ..common.base import cams, read, save
from ..common.peaks import modes
from ..common.photos import ortho, views
from .base import W, pic
from .measure import fitgrid
from .photos import bake


def plan_cams(m=None):
    Q = np.array(m["Q"]) if m else np.eye(3)
    for c in cams:
        c["q"] = c["p"] @ Q
        c["rot"] = Q.T @ c["r"]


def roofphoto(tag, x, X, z, Z, h):
    vs = views(1, 1, x, X, z, Z, h)
    res = min(58, 3536 / max(Z - z, X - x))
    w = round((X - x) * res)
    j = round((Z - z) * res)
    im = np.zeros((j, w, 3), "uint8")
    q = np.zeros((j, w), "f")
    used = []
    for score, i, cos, meter, fr, _ in vs[:12]:
        if cos < 0.61:
            continue
        cur = ortho(i, 1, 1, x, X, z, Z, h, w, j)
        y0, x0 = np.ogrid[:j, :w]
        cx, cy, cz = cams[i]["q"]
        weight = meter * cos / (1 + ((x + x0 / res - cx) ** 2 + (Z - y0 / res - cz) ** 2) / (cy - h) ** 2)
        take = (cur.max(2) > 0) & (weight > q)
        if take.any():
            im[take] = cur[take]
            q[take] = weight[take]
            used.append(i)
        if np.mean(q > 0) > 0.999:
            break
    im[q == 0] = np.median(im[q > 0], axis=0)
    pic(tag, im, 4096)
    pic("s_" + tag, im, 480)
    return dict(name=tag, rect=[x, X, z, Z], views=used, coverage=float((q > 0).mean()))


def make():
    w = read(W / "fit2.json")
    for key, m in w.items():
        plan_cams(m)
        p = np.load(W / (key + "_pc.npy"))
        a, b = m["a"], m["b"]
        h = m["roof"]
        X, Y, Z = p.T
        fr = m["front"]
        re = m["back"]
        z0 = -max(u[-1] for u in re["planes"])
        z1 = max(u[-1] for u in fr["planes"])
        for k in ["front", "back"]:
            f = m[k]
            s = f["s"]
            g = f["grid"]
            seg = []
            for n, (lo, hi, y0, y1, d) in enumerate(f["planes"]):
                match = g and (max(g["x"]) > lo and min(g["x"]) < hi) and abs(g["wall"] - d) < 0.3
                item = bake(key + "_" + k + str(n), 2, s, lo, hi, y0, y1, d, g if match else None, 130)
                item["screen"] = bool(match)
                seg.append(item)
            f["surfaces"] = seg
            # extract the ground floor below the setback and a rectangular entrance landing
            f["lower"] = bake(
                key + "_" + k + "_base", 2, s, a, b, m["ground"], m["lobby"], f["podium"], None, 72
            )
            save(W / "stage.json", w)
        # side windows on exposed gables. Reject occluded opposite gables.
        sign = -1 if key == "left" else 1
        outer = a if sign < 0 else b
        ends = []
        for fc in [re, fr]:
            ends.append(
                fc["s"] * min(fc["planes"], key=lambda u: abs((u[0] + u[1]) / 2 - outer) + u[2] * 0.1)[-1]
            )
        D = X * sign
        q = (Z > min(ends)) & (Z < max(ends)) & (Y > m["deck"]) & (Y < h) & (abs(D - outer * sign) < 2.2)
        modes0 = modes(D[q], n=5)
        dep = min((u for u in modes0 if 0.5 < outer * sign - u < 1.9), default=outer * sign)
        grid = fitgrid(np.c_[Z[q], Y[q], D[q]], dep, min(ends), max(ends), m["deck"], h, fr["grid"])
        if grid is None:
            dep = outer * sign
        cap = bake(key + "_gable", 0, sign, min(ends), max(ends), m["deck"], m["top"], dep, grid, 104)
        cap["screen"] = bool(grid)
        m["end"] = dict(s=sign, grid=grid, surfaces=[cap], planes=[[*cap["rect"], dep]])
        m["roofphoto"] = roofphoto(key + "_roofphoto", a, b, z0, z1, h)
        save(W / "stage.json", w)
        print("end", key, dep, len(grid["x"]) if grid else 0)
    save(W / "surfaces.json", w)


if __name__ == "__main__":
    make()

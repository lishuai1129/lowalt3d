import numpy as np

from ..common.base import read, save
from ..common.peaks import modes
from .base import W
from .measure import fitgrid
from .photos import bake
from .textures import plan_cams


def improve():
    w = read(W / "surfaces.json")
    for key, m in w.items():
        plan_cams(m)
        p = np.load(W / (key + "_pc.npy"))
        x, y, z = p.T
        f = m["end"]
        sign = f["s"]
        g = f["grid"]
        x = x * sign
        a, b, l, h = f["surfaces"][0]["rect"]
        u = np.array(g["x"])
        e = np.searchsorted((u[:-1] + u[1:]) / 2, z)
        idx = (
            (y > l + 0.5)
            & (y < h - 0.7)
            & (z > a)
            & (z < b)
            & (abs(x - g["z"]) < 2.8)
            & (abs(u[e] - z) > 0.17)
        )
        modes0 = modes(x[idx], st=0.025, minsep=0.15, n=9)
        m0 = next((j for j in modes0 if 0.5 < g["z"] - j < 1.9), g["wall"])
        if abs(m0 - g["wall"]) < 0.12:
            continue
        gr = fitgrid(np.c_[z, y, x], m0, a, b, m["deck"], h, m["front"]["grid"])
        if not gr:
            continue
        f["grid"] = gr
        cap = bake(key + "_end2", 0, sign, a, b, l, h, m0, gr, 104)
        cap["screen"] = True
        f.update(surfaces=[cap], planes=[[*cap["rect"], m0]])
        print("refit", key, m0, len(gr["x"]))
    save(W / "bays.json", w)


if __name__ == "__main__":
    improve()

import numpy as np

from ..common.base import read, save
from .base import W
from .measure import fitgrid
from .photos import bake
from .textures import plan_cams


def process():
    config = read(W / "detections.json")
    for side, m in config.items():
        plan_cams(m)
        p = np.load(W / (side + "_pc.npy"))
        x, y, z = p.T
        f = m["back"]
        X, Y, Z = p.T
        Z = -Z
        for i, pl in enumerate(f["planes"]):
            a, b, l, h, d = pl
            if i == 0 or i == len(f["planes"]) - 1:
                continue
            others = [pl0[4] for pl0 in f["planes"] if abs(pl0[1] - a) < 0.1 or abs(pl0[0] - b) < 0.1]
            if len(others) < 2 or np.ptp(others) > 0.20:
                continue
            if d - np.mean(others) < 0.5:
                continue
            sel = (X > a - 1) & (X < b + 1) & (Y > l) & (Y < h)
            new = fitgrid(
                np.c_[X[sel], Y[sel], Z[sel]], np.mean(others), a - 0.8, b + 0.8, l, h, m["front"]["grid"]
            )
            if not new:
                continue
            print("new screen", side, i, len(new["x"]))
            f["extra"] = new
            pl[4] = new["wall"]
            q = bake(side + "_extra", 2, -1, a, b, l, h, pl[4], new, 120)
            q["screen"] = True
            f["surfaces"][i] = q
        # horizontal landing and forecourt views by visibility and angle
        for n in ["front", "back"]:
            j = m[n]
            l, r, y0, _ = j["portal"]
            s = j["s"]
            z = j["plane"]
            j["landing"] = bake(side + "_" + n + "_entry", 2, s, l, r, m["lobby"], y0, z - 1.8, None, 95)
        grid = m["end"]["grid"]
        print("end", np.round(grid["shelves"], 2))
    save(W / "layers.json", config)


if __name__ == "__main__":
    process()

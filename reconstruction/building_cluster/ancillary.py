import cv2
import numpy as np

from ..common.base import Z0, Z1, G, L, R, T, read, save
from ..common.peaks import modes
from .base import W
from .photos import bake
from .textures import roofphoto


def make():
    w = read(W / "detections.json")
    meta = {}
    for name, m in w.items():
        v = np.load(W / (name + "_bridge.npy"))
        X, Y, Z = v.T
        a, b, x, h = m["bridge"]
        l, r = (m["b"], L) if name == "left" else (R, m["a"])
        meta[name] = dict(ends=[l, r], lo=a, hi=b, floor=x, cap=h)
        for z, s in [(b, 1), (a, -1)]:
            ident = name + ("_south" if s == 1 else "_north")
            p = bake(ident, 2, s, l, r, x, h, z * s, None, 114)
            meta[name][ident] = p
        close = (Z > b + 2) if name == "left" else (Z < a - 2)
        samples = (Y > -0.6) & (Y < h * 0.5) & (Z > Z0) & (Z < Z1) & close
        zc = Z[samples]
        zs = modes(zc, n=2, minsep=2.5)
        center = np.mean(zs)
        h1 = (Y > -1.3) & (Y < h * 0.57) & (abs(Z - center) < 4) & (X < r - 0.4) & (X > l + 0.4)
        edges = np.percentile(Z[h1], [1.0, 99.0])
        ups = Y[h1 & ((X < l + 0.16 * (r - l)) | (X > r - 0.16 * (r - l)))]
        meta[name]["stair"] = list(edges) + list(np.percentile(ups, [18, 90]))
        print(name, meta[name]["stair"])
        meta[name]["roof"] = roofphoto(name + "_linkRoof", l, r, a, b, h)
    for kind in ["hall", "solar"]:
        q = np.load(W / (kind + ".npy"))
        x, y, z = q.T
        if kind == "hall":
            # polygonal outline of the faceted auditorium roof from occupancy
            top = modes(y, n=1)[0]
            u = q[y > top - 0.27]
            lo = np.floor(u[:, [0, 2]].min(0) - 2)
            ij = ((u[:, [0, 2]] - lo) * 8).astype("i")
            h = np.zeros(ij.max(0)[::-1] + 15, "uint8")
            h[ij[:, 1], ij[:, 0]] = 255
            h = cv2.morphologyEx(h, cv2.MORPH_CLOSE, np.ones((7, 7), "uint8"))
            contours = cv2.findContours(h, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
            hull = cv2.convexHull(max(contours, key=cv2.contourArea))
            ring = cv2.approxPolyDP(hull, 4.5, True).reshape(-1, 2) / 8 + lo
            print("ring", ring)
            xmin, xmax = ring[:, 0].min(), ring[:, 0].max()
            near, far = ring[:, 1].min(), ring[:, 1].max()

            # Height of each hip/edge and apex derived from the local high returns.
            def level(x0, z0):
                a = (abs(x - x0) < 0.64) & (abs(z - z0) < 0.64)
                return np.percentile(y[a], 93) if a.any() else top

            Y = [level(u, v) for u, v in ring]
            apex = np.median(q[y > np.percentile(y, 99.55)], 0)
            center = np.mean(ring, 0)
            roof = roofphoto("hall_lid", xmin, xmax, near, far, top + 1.9)
            podium = modes(y[y < top - 1.0])[0]
            floor = modes(y[y < top - 2.6])[0]
            print("edge", Y, "apex", apex, "H", top, podium, floor)
            meta[kind] = dict(ring=ring, heights=Y, apex=apex, roof=roof, floor=floor)
        else:
            surface = modes(y[y > G + H0()], n=3)
            ceiling = surface.max()
            deck = surface[0]
            mask = (abs(y - deck) < 0.23) | (abs(y - ceiling) < 0.20)
            l, r = np.percentile(x[mask], [1, 99])
            a, b = np.percentile(z[mask], [1, 99])
            # Bound one annex by the red trim plane and contiguous rooftop returns.
            wall = modes(z[(y < deck) & (y > G + 4)], n=1)[0]
            b = wall
            index = (z < b) & (abs(z - b) < (r - l) * 1.35) & mask
            a = np.percentile(z[index], 2)
            back = roofphoto("annex_roof", l, r, a, b, deck)
            meta[kind] = dict(l=l, r=r, z=a, Z=b, y=deck, Y=ceiling, roof=back)
            for s in (1, -1):
                if s == 1:
                    meta[kind]["front"] = bake("annex_front", 2, s, l, r, G + 0.1, deck, b, None, 88)
                else:
                    meta[kind]["side"] = bake("annex_side", 0, s, a, b, G + 0.1, deck, -l, None, 88)
            print("annex", l, r, a, b, deck, ceiling)
    save(W / "extras.json", meta)


def H0():
    return 0.35 * (T - G)


if __name__ == "__main__":
    make()

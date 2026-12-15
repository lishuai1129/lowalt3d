import numpy as np
from scipy import ndimage as ndi

from ..common.base import Z0, Z1, G, L, Pts, R, T, cams, read, save
from ..common.peaks import modes
from ..common.ribs import gap, gridfit, runs
from .base import W
from .photos import bake


def find_wing(p, sign):
    x, y, z = p.T
    inside = (x < L - 2) if sign < 0 else (x > R + 2)
    crop = inside & (y > G + 0.37 * (T - G)) & (y < T + 0.03 * (T - G)) & (z > Z0 - 3) & (z < Z1 + 2)
    X, Y, Z = p[crop].T
    roof = modes(Y)[0]
    mask = abs(Y - roof) < 0.24
    idx = X[mask]
    h, e = np.histogram(idx, np.arange(np.floor(idx.min()), np.ceil(idx.max()) + 1))
    active = max(
        runs(ndi.binary_closing(h > np.percentile(h, 75) * 0.06, iterations=2, border_value=1)),
        key=lambda a: a[1] - a[0],
    )
    a, b = e[active[0]], e[active[1]]
    interior = (X >= a - 1) & (X <= b + 1) & (Y < roof - 1.0)
    corners = modes(X[interior], minsep=0.8, n=10)
    print("candidate", sign, a, b, corners.round(2))
    a, b = [corners[np.argmin(abs(corners - f))] for f in [a, b]]
    mid = (a + b) * 0.5

    # refine dominant horizontal alignment using outer wall peaks on the two exterior elevations
    def energy(k):
        proj = zz - k * (xx - mid)
        vals = np.bincount(np.int32((proj - proj.min()) / 0.046))
        return np.square(ndi.gaussian_filter1d(vals.astype(float), 1)).sum()

    u = interior & (X > a) & (X < b)
    xx = X[u][::5]
    zz = Z[u][::5]
    k = max(np.linspace(-0.045, 0.045, 91), key=energy)
    Q = np.array([[1.0, 0.0, -k], [0, 1.0, 0], [k, 0, 1.0]])
    Q[:, [0, 2]] /= np.sqrt(1 + k * k)
    P = p[inside & (z > Z0 - 4) & (z < Z1 + 2) & (x > a - 5) & (x < b + 5)] @ Q
    x, y, z = P.T
    for j, old in enumerate([a, b]):
        ix = (abs(x - old) < 1.6) & (y > G + 0.39 * (T - G)) & (y < roof)
        peaks = modes(x[ix], n=2)
        if j == 0:
            a = peaks[0]
        else:
            b = peaks[0]
    body = (x >= a) & (x <= b)
    highs = modes(y[body & (y > roof - 0.3)], minsep=0.36, n=8)
    crest = max(highs[highs < np.percentile(y[body], 99.96) + 0.16])
    sub = y[body & (y > G + 0.21 * (T - G)) & (y < G + 0.39 * (T - G))]
    deck = modes(sub)[0]
    print("frame", k, "bounds", np.round([a, b, deck, roof, crest], 2))
    parts = []
    for s in [1, -1]:
        near = body & (y > G + 0.38 * (T - G)) & (y < roof) & ((z - (Z1 + Z0) / 2) * s > 0)
        q = z[near] * s
        d = np.percentile(q, 99.3)
        keep = (
            body
            & (y > G)
            & (y < crest + 0.4)
            & (z * s >= d - 0.36 * (T - G))
            & (z * s <= d + 0.07 * (T - G))
        )
        ar = np.stack([x[keep], y[keep], z[keep] * s], 1)
        X, Y, Z = ar.T
        info = (a, b, G, crest, d, 2, s)
        gr = gridfit(info, ar)
        if gr and (gr["inner"] <= gr["wall"] or gr["inner"] >= gr["z"] or gr["z"] < d - (T - G) * 0.2):
            gr = None
        gapbox = gap(info, ar)
        if not gapbox:
            gapbox = gap(info, ar[ar[:, 2] > d - 0.16 * (T - G)])
        print("side", s, "opening", None if not gapbox else np.round(gapbox, 2))
        if gr:
            u = np.array(gr["x"])
            print("fins", len(u), np.round([u[0], u[-1], gr["z"], gr["wall"], gr["width"], gr["inner"]], 3))

        # Recurrent planar peaks of the outer envelope per strip. Keep broad uninterrupted sections.
        def bands(y1, y2):
            cols = np.linspace(a, b, round((b - a) / 0.17) + 1)
            ds = np.arange(min(Z) - 0.1, max(Z) + 0.11, 0.044)
            sel = (Y >= y1) & (Y <= y2)
            if gr:
                sel &= (
                    (X < u[0] - gr["step"] * 0.45)
                    | (X > u[-1] + gr["step"] * 0.45)
                    | (abs(Z - gr["wall"]) < 0.19)
                )
            hist = ndi.gaussian_filter(np.histogram2d(X[sel], Z[sel], bins=(cols, ds))[0], (1.4, 1.45))
            v = ds[hist.argmax(1)] + 0.022
            vc = (cols[1:] + cols[:-1]) * 0.5
            if gr:
                v[(vc > u[0] - gr["step"] * 0.55) & (vc < u[-1] + gr["step"] * 0.55)] = gr["wall"]
            v = ndi.median_filter(v, 7)
            chunks = [
                c
                for c in np.split(np.arange(len(v)), np.flatnonzero(abs(np.diff(v)) > 0.12) + 1)
                if len(c) > 0.04 * len(v)
            ]
            edges = [a] + [(vc[i[-1]] + vc[j[0]]) / 2 for i, j in zip(chunks, chunks[1:])] + [b]
            return [(edges[i], edges[i + 1], np.median(v[z])) for i, z in enumerate(chunks)]

        planes = []
        for x0, x1, d0 in bands(deck + 1, roof):
            if d - d0 > (T - G) * 0.3:
                continue
            idx = (X > x0) & (X < x1)
            slab = idx & (abs(Z - d0) < 0.18)
            bins = np.arange(deck - 0.5, crest + 0.55, 0.10)
            cnt = ndi.gaussian_filter1d(np.histogram(Y[slab], bins)[0].astype(float), 1.65)
            mask = ndi.binary_closing(cnt > np.percentile(cnt, 85) * 0.035, iterations=6)
            rr = runs(mask)
            if not rr:
                continue
            lo, hi = max(rr, key=lambda a: a[1] - a[0])
            base = bins[lo]
            cap = bins[hi]
            if cap < roof - 1:
                continue
            if base < deck + 1:
                base = deck
            if gapbox and gapbox[0] <= x1 and gapbox[1] >= x0 and base < gapbox[2] + 1:
                base = deck
            planes.append([x0, x1, base, cap, d0])
            if base > deck + 1 and (not gapbox or min(gapbox[1], x1) < max(gapbox[0], x0)):
                target = Z[idx & (Y > deck) & (Y < base) & (Z < d0 - 0.32)]
                if len(target) > 500:
                    planes.append([x0, x1, deck, base, modes(target)[0]])
        # Respect stepped-down central roof bays. Obtain caps from returns in each strip, never raise a gap to the neighbouring roof.
        strips = []
        for x0, x1, y0, cap, d0 in planes:
            w = x1 - x0
            n = max(1, round(w / 0.18))
            sl = (X >= x0) & (X <= x1) & (abs(Z - d0) < 0.34) & (Y > y0) & (Y < cap + 0.25)
            mm = np.zeros(n) - np.inf
            np.maximum.at(mm, np.minimum(n - 1, ((X[sl] - x0) * n / w).astype(int)), Y[sl])
            mm = ndi.median_filter(ndi.maximum_filter1d(mm, 4), 5)
            low = ndi.binary_closing(mm < cap - 1.2, iterations=3)
            lo = np.zeros(n, dtype=bool)
            for i, j in runs(low):
                if (j - i) * w / n > 2.2:
                    lo[i:j] = True
            for i, j in sorted(runs(lo) + runs(~lo)):
                c = min(cap, np.median(mm[i:j])) if lo[i] else cap
                if c - y0 > 0.65 and (j - i) * w / n > 0.32:
                    strips.append([x0 + i * w / n, x0 + j * w / n, y0, c, d0])
        planes = strips
        print("panels", np.round(planes, 2).tolist())
        parts.append(dict(s=s, info=info, opening=gapbox, grid=gr, planes=planes))
    return dict(Q=Q, bounds=[a, b], deck=deck, roof=roof, crest=crest, parts=parts)


def detect_all():
    p = Pts()
    result = {k: find_wing(p, sg) for k, sg in [("left", -1), ("right", 1)]}
    save(W / "wings.json", result)


def project_all():
    db = read(W / "wings.json")
    for side, info in db.items():
        Q = np.array(info["Q"])
        for c in cams:
            c["q"] = c["p"] @ Q
            c["rot"] = Q.T @ c["r"]
        for block in info["parts"]:
            s = block["s"]
            z = block["grid"]
            for j, (x0, x1, y0, y1, dp) in enumerate(block["planes"]):
                gr = z if z and abs(dp - z["wall"]) < 0.14 else None
                name = side + ("F" if s == 1 else "B") + str(j)
                if y1 > y0:
                    item = bake(name, 2, s, x0, x1, y0, y1, dp, gr, maxres=98)
                    if item:
                        item["screen"] = bool(gr)
                        block.setdefault("images", []).append(item)
        save(W / "wingphotos.json", db)


if __name__ == "__main__":
    detect_all()
    project_all()

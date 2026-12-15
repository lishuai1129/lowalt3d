import numpy as np
from scipy import ndimage as ndi
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from ..common.base import Z0, Z1, G, T, read, save
from ..common.peaks import modes
from ..common.ribs import runs
from ..paths import CAMPUS_WORK
from .base import W


def largest(mask):
    return max(runs(mask), key=lambda ij: ij[1] - ij[0], default=(0, 0))


def fitgrid(pts, depth, a, b, ymin, ymax, prior):
    # find a second layer parallel to the wall using the bay's observed repetition
    X, Y, Z = pts.T
    k = (
        (X > a + 0.16)
        & (X < b - 0.16)
        & (Y > ymin + 0.16)
        & (Y < ymax - 0.42)
        & (Z > depth + 0.26)
        & (Z < depth + prior["step"] * 2.4)
    )
    if k.sum() < 1200:
        return
    xc = X[k]
    yc = Y[k]
    zc = Z[k]
    best = None
    for v in modes(zc, st=0.025, minsep=0.19, n=4):
        sel = abs(zc - v) < 0.115
        hist, e = np.histogram(xc[sel], range=(a, b), bins=round((b - a) / 0.024))
        curve = gaussian_filter1d(hist.astype(float), 1.34)
        ids, kw = find_peaks(curve, distance=0.31 / 0.024, prominence=np.quantile(curve, 0.96) * 0.18)
        vals = e[ids] + 0.012
        if len(vals) < 4:
            continue
        for spacing in np.unique(np.round(np.diff(vals), 2)):
            if not prior["step"] * 0.52 < spacing < prior["step"] * 1.6:
                continue
            for group in np.split(
                np.arange(len(vals)), 1 + np.where(abs(np.diff(vals) - spacing) > spacing * 0.135)[0]
            ):
                if len(group) < 5:
                    continue
                xx = vals[group]
                peaks = curve[ids[group]]
                if np.median(peaks) < 18:
                    continue
                conf = (
                    np.median(kw["prominences"][group] / np.maximum(1, peaks))
                    * len(xx)
                    * np.sqrt(np.median(peaks))
                )
                if best is None or conf > best[0]:
                    best = conf, xx, v
    if not best:
        return
    _, xx, v = best
    q = abs(zc - v) < 0.11
    mids = []
    bot = []
    top = []
    width = []
    for p in xx:
        mask = q & (abs(xc - p) < 0.1)
        if mask.sum() < 25:
            continue
        mids.append(np.median(xc[mask]))
        bot.append(np.percentile(yc[mask], 2))
        top.append(np.percentile(yc[mask], 98))
        width.append(np.percentile(abs(xc[mask] - mids[-1]), 58) * 2)
    if len(mids) < 5:
        return
    step = np.median(np.diff(mids))
    w = float(np.clip(np.median(width), prior["width"] * 0.72, prior["width"] * 1.26))
    zf = float(np.median(zc[q]))
    edges = np.arange(ymin, ymax, 0.045)
    freq = gaussian_filter1d(
        np.histogram(yc[(xc > mids[0]) & (xc < mids[-1]) & (zc < zf - w * 2.2)], edges)[0].astype(float),
        1.35,
    )
    ii = find_peaks(freq, prominence=np.max(freq) * 0.20, distance=step * 2.6 / 0.045)[0]
    shelves = edges[ii] + 0.0225
    return dict(
        x=mids,
        bottom=ndi.median_filter(bot, 3),
        top=ndi.median_filter(top, 3),
        z=zf,
        wall=depth,
        inner=zf - w * 2.8,
        width=w,
        step=step,
        shelves=shelves,
    )


def estimate():
    out = {}
    for name, srcwing in read(CAMPUS_WORK / "panels.json").items():
        P = np.load(W / (name + "_pc.npy"), mmap_mode="r")
        a, b = srcwing["bounds"]
        height = srcwing["roof"]
        deck = srcwing["deck"]
        H = height - deck
        x, y, z = P.T
        sel = (x > a) & (x < b) & (z > Z0 - 6) & (z < Z1)

        def yp(q, limits):
            v = modes(y[q & (y > limits[0]) & (y < limits[1])], st=0.029, minsep=0.14, n=6)
            return v[0] if len(v) else np.mean(limits)

        lid = yp(sel, (height + 0.52, height + 1.85))
        lobby = yp(sel, (G + 2.5, deck - 1.75))
        ground = yp(sel, (G - 0.78, G + 0.75))
        w = dict(
            name=name, Q=srcwing["Q"], a=a, b=b, roof=height, top=lid, deck=deck, ground=ground, lobby=lobby
        )
        for part in srcwing["parts"]:
            s = part["s"]
            front = s == 1
            op = part["opening"]
            d = z * s
            depths = [p[4] for p in part["planes"]]
            bound = part["info"][4]
            band = sel & (d > bound - H * 0.56) & (d < bound + 1.4)
            X, Y, Z = x[band], y[band], d[band]
            portal = (X > op[0]) & (X < op[1])
            # Fit local cladding that surrounds the opening and its lower terrace, bridging gaps in the earlier panel list.
            dp = (
                part["grid"]["wall"]
                if front
                else modes(Z[portal & (Y > op[2] + 0.7) & (Y < height - 0.5)], st=0.042, n=4)[0]
            )
            if not front:
                modes0 = modes(Z[portal & (Y > op[2] + 0.65) & (Y < height - 0.5)], st=0.042, n=4)
                close = [k for k in modes0 if np.min(np.abs(np.array(depths) - k)) < 0.29]
                if close:
                    dp = close[0]
            mid = (op[0] + op[1]) / 2
            e = np.arange(a, b + 0.12, 0.12)
            support = np.histogram(X[(abs(Z - dp) < 0.35) & (Y > height - 0.6) & (Y < lid + 0.26)], e)[0]
            void = ndi.binary_opening(
                ndi.maximum_filter1d(support, 4) < max(3, np.percentile(support, 80) * 0.018), iterations=3
            )
            raw = list(runs(void))
            cand = [
                (e[i], e[j])
                for i, j in raw
                if e[i] - 0.5 < mid < e[j] + 0.5 and (e[j] - e[i]) < 2 * (op[1] - op[0])
            ]
            u, v = (cand or [(op[0], op[1])])[0]
            local = portal & (abs(Z - dp) < 0.35)
            half = yp(
                sel & (x > u) & (x < v) & (d > dp - H * 0.49) & (d < dp - 0.23), (op[2] + 1, height - 1.0)
            )
            above = Y[local & (Y > op[2])]
            cutoff = np.percentile(above, 99.3) if len(above) else half
            if cutoff < height and cutoff > half:
                half = cutoff
            # ridge line from the topmost points of that bay
            selcap = (X > u + 0.45) & (X < v - 0.45) & (abs(Z - dp) < 0.28) & (Y < height - 0.6)
            if selcap.sum() > 90:
                half = np.percentile(Y[selcap], 99.5)
            capY = float(half)
            capFloor = yp(
                sel & (x > u) & (x < v) & (d > dp - H * 0.49) & (d < dp - 0.18), (capY - 2, capY - 0.3)
            )
            # Pocket depth from break in the neighboring roof slab
            zz = d[sel & (x > u + 0.6) & (x < v - 0.6) & (abs(y - height) < 0.2) & (d < dp - 0.45)]
            setback = dp - np.percentile(zz, 99) if len(zz) > 35 else v - u
            if not 1 < setback < 0.7 * H:
                setback = 0.85 * (v - u)
            ranges = []
            for i, j, lo, hi, Dp in part["planes"]:
                if hi < height - 1.5 and lo > deck + 0.85:
                    continue
                if hi < height - 1.5 and lo <= deck + 0.85 and abs(dp - Dp) < 0.24:
                    continue
                ranges.append((i, j, Dp))
            # build a continuous envelope from observed plane boundaries using the terrace as its own strip
            cuts = sorted(
                {
                    a,
                    b,
                    u,
                    v,
                    *[
                        j
                        for pair in ranges
                        for j in pair[:2]
                        if abs(j - u) > 0.9 and abs(j - v) > 0.9 and not u < j < v
                    ],
                }
            )
            planes = []
            for i, j in zip(cuts, cuts[1:]):
                if j - i < 0.02:
                    continue
                terrace = i >= u - 0.01 and j <= v + 0.01
                dep = dp if terrace else max(ranges, key=lambda x: min(j, x[1]) - max(i, x[0]))[-1]
                if not terrace and not any(x[0] < 0.5 * (i + j) < x[1] for x in ranges):
                    dep = dp
                if planes and abs(planes[-1][2] - dep) < 0.041 and not terrace and not planes[-1][3]:
                    planes[-1][1] = j
                else:
                    planes.append([i, j, dep, terrace])
            features = []
            for i, j, dep, terrace in planes:
                high = capY if terrace else lid
                inpanel = (X > i + 0.15) & (X < j - 0.15)
                pts = Y[inpanel & (abs(Z - dep) < 0.16)]
                # detect cantilever by discontinuity of cladding just above the deck.
                bottom = deck
                if not terrace and len(pts) > 500:
                    level = np.percentile(pts, 3)
                    if any(
                        min(j, b1) - max(i, a1) > 0.52 * (j - i) and abs(d1 - dep) < 0.12 and low > deck + 1
                        for a1, b1, low, high, d1 in part["planes"]
                    ):
                        level = max(
                            low
                            for a1, b1, low, high, d1 in part["planes"]
                            if min(j, b1) > max(i, a1) and abs(d1 - dep) < 0.12
                        )
                    if level - deck > 0.22 * H:
                        bottom = level
                features.append([i, j, bottom, high, dep])
                if bottom > deck + 0.15:
                    arr = Z[inpanel & (Y > deck) & (Y < bottom - 0.22) & (Z < dep - 0.3)]
                    below = modes(arr)[0] if len(arr) else dp
                    features.append([i, j, deck, bottom, below])
            grid = part["grid"]
            if not front:
                mask = band & (y > deck) & (y < lid)
                grid = fitgrid(
                    np.c_[x[mask], y[mask], d[mask]],
                    dp,
                    a,
                    b,
                    deck,
                    capY if capY > height - 0.5 else lid,
                    srcwing["parts"][0]["grid"],
                )
            # pod depths from samples near floor bands
            basez = modes(
                d[sel & (y > ground + 0.66) & (y < ground + 2.5) & (abs(d - bound) < H * 0.40)], n=5
            )
            basez = basez[0] if len(basez) else dp
            railing = d[sel & (abs(y - lobby) < 0.14) & (abs(d - bound) < H * 0.46)]
            outer = np.percentile(railing, 95) if len(railing) else basez + 0.6
            # front terraces behind trees must remain within the structural projection
            if front:
                outer = min(outer, dp + 0.155 * H)
            if front and abs(basez - dp) > H * 0.095:
                basez = dp
            if not front:
                basez = modes(
                    d[sel & (y > ground + 1.4) & (y < lobby - 0.8) & (d > bound - H * 0.08)], n=1
                )[0]
                outer = max(outer, basez + 0.44)
            w["front" if front else "back"] = dict(
                s=s,
                planes=features,
                portal=op,
                plane=dp,
                bay=[u, v, capY, capFloor, setback],
                grid=grid,
                podium=basez,
                lip=outer,
            )
            print(
                name,
                s,
                "bay",
                np.round(w["front" if front else "back"]["bay"], 2),
                "grid",
                None
                if grid is None
                else (
                    len(grid["x"]),
                    np.round([min(grid["x"]), max(grid["x"]), grid["z"], grid["wall"]], 2),
                ),
                "podium",
                np.round([basez, outer], 2),
            )
            print(np.round(features, 2))
        # Identify open courtyard size, rectangularity and adjoining walls in overhead density map
        roofsel = sel & (abs(y - height) < 0.24)
        h, e1, e2 = np.histogram2d(
            x[roofsel],
            z[roofsel],
            bins=[round((b - a) / 0.18), round((Z1 - Z0) / 0.18)],
            range=[[a, b], [Z0, Z1]],
        )
        free = ndi.binary_opening(ndi.uniform_filter((h > 0).astype("f"), 3) < 0.09, iterations=3)
        lab, count = ndi.label(free)
        cand = []
        for idx in range(1, count + 1):
            ix, iz = np.where(lab == idx)
            if (
                len(ix) > 100
                and ix.min() > 1
                and ix.max() < len(e1) - 3
                and iz.min() > 0
                and iz.max() < len(e2) - 4
            ):
                cand.append((len(ix), e1[ix.min()], e1[ix.max() + 1], e2[iz.min()], e2[iz.max() + 1]))
        # use side line support to refine cavity location, when a terrace shares an edge with the courtyard
        xx = sorted([w["front"]["bay"][0], w["front"]["bay"][1], w["back"]["bay"][0], w["back"]["bay"][1]])
        xi, xj = xx[0], xx[-1]
        inn = (
            (x > xi + 0.5)
            & (x < xj - 0.5)
            & (y > deck)
            & (y < height)
            & (z > w["back"]["bay"][4] - w["back"]["plane"])
            & (z < w["front"]["plane"] - w["front"]["bay"][4])
        )
        centers = modes(z[inn], minsep=2, n=4)
        if len(centers) > 1:
            zi, zj = sorted(centers[:2])
            if zj - zi < 4 or zj - zi > 0.62 * (Z1 - Z0):
                zi, zj = sorted(
                    [w["front"]["plane"] - w["front"]["bay"][4], -w["back"]["plane"] + w["back"]["bay"][4]]
                )
        else:
            zi, zj = sorted(
                [w["front"]["plane"] - w["front"]["bay"][4], -w["back"]["plane"] + w["back"]["bay"][4]]
            )
        if cand:
            _, i, j, k, n = max(cand)
            if i < xi + 2 and j > xj - 2 and n - k > 4:
                xi, xj, zi, zj = i, j, k, n
        cav = (
            (x > a + 0.14 * (b - a))
            & (x < b - 0.14 * (b - a))
            & (y > G + 0.36 * (T - G))
            & (y < height - 1.1)
        )
        corez = (w["front"]["plane"] - w["back"]["plane"]) / 2

        def strips(horizontal):
            k = cav & (abs(z - corez) < 0.28 * (w["front"]["plane"] + w["back"]["plane"]))
            if horizontal:
                k &= (x > (a + b) / 2 - (b - a) * 0.11) & (x < (a + b) / 2 + (b - a) * 0.11)
            else:
                k &= abs(z - corez) < 2.4
            return (z if horizontal else x)[k]

        for dim, vals, centre in [("z", strips(True), corez), ("x", strips(False), (a + b) / 2)]:
            cells = [modes(vals[(vals - centre) * sg > 1.0], n=3, st=0.038) for sg in (-1, 1)]
            if all(len(v) for v in cells):
                if dim == "z":
                    zi, zj = [u[0] for u in cells]
                else:
                    xi, xj = [u[0] for u in cells]
        w["atrium"] = [xi, xj, zi, zj]
        print(
            "courtyard", np.round(w["atrium"], 2), "levels", np.round([deck, lobby, ground, height, lid], 3)
        )
        brid = np.load(W / (name + "_bridge.npy"))
        X, Y, Z = brid.T
        high = Y > height - 0.3
        bm = modes(Z[high], minsep=3, n=2)
        w["bridge"] = [
            min(bm),
            max(bm),
            np.percentile(Y[(abs(Z - bm[0]) < 0.3) & (Y > 0)], 1.5),
            np.median(Y[abs(Y - height) < 0.22]),
        ]
        print("bridge", np.round(w["bridge"], 2))
        out[name] = w
    save(W / "fit2.json", out)


if __name__ == "__main__":
    estimate()

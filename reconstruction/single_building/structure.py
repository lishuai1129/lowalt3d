import cv2
import numpy as np
from scipy import ndimage as ndi

from .atlas import B, O, frame, ortho, views
from .locate import modes
from .scene import W, cams, cloud, jpg, read, save, thumb
from .segments import runs


def filled(mask, min_fraction):
    count, idx, stat, _ = cv2.connectedComponentsWithStats(mask.astype("uint8"))
    return (stat[idx, 4] > mask.size * min_fraction) & (idx > 0)


def rectangles(m):
    # Merge consecutive runs, with an exact pixel partition of the input mask.
    open_ = {}
    boxes = []
    for j, r in enumerate(np.vstack([m, np.zeros((1, m.shape[1]), bool)])):
        curr = runs(r)
        for pair in list(open_):
            if pair not in curr:
                boxes.append([*pair, open_.pop(pair), j])
        for pair in curr:
            open_.setdefault(pair, j)
    return boxes


def footprint():
    p = np.load(W / "block.npy", mmap_mode="r")
    l, r, b, f = frame["span"]
    g, t = frame["levels"]
    x, y, z = p.T
    H = t - g
    q = (x > l) & (x < r) & (z > b) & (z < f)
    roof = modes(y[q & (y < t - 0.05 * H) & (y > t - H * 0.45)], minsep=H * 0.05)[0]
    lobby = modes(y[q & (y < g + H * 0.26) & (y > g + H * 0.10)], minsep=0.3)[0]
    sl = read(W / "walls.json")
    plate = np.median([s["bottom"] for s in sl.values()])
    print("roof", roof, "lobby", lobby, "floor plate", plate)
    # Candidate courtyard: internal unsupported patch bounded by the visible roof.
    h = round((f - b) / 0.18)
    w = round((r - l) / 0.18)

    def mask(m):
        ix = np.int32((x[m] - l) / (r - l) * w).clip(0, w - 1)
        iz = np.int32((z[m] - b) / (f - b) * h).clip(0, h - 1)
        return np.bincount(iz * w + ix, minlength=h * w).reshape(h, w)

    high = mask(q & (y > roof - 0.5))
    sig = ndi.uniform_filter((high > 0).astype("f"), size=4)
    empty = ndi.binary_opening(sig < 0.09, iterations=2)
    count, idx, stat, _ = cv2.connectedComponentsWithStats(empty.astype("uint8"))
    best = 0
    atrium = None
    for s0, (a, k, ww, hh, area) in enumerate(stat[1:], 1):
        if a == 0 or k == 0 or a + ww >= w - 1 or k + hh >= h - 1 or area < 0.01 * w * h:
            continue
        if area > best:
            best = area
            atrium = [
                l + a / w * (r - l),
                l + (a + ww) / w * (r - l),
                b + k / h * (f - b),
                b + (k + hh) / h * (f - b),
            ]
    print("atrium", atrium)
    ridge = mask(q & (abs(y - t) < 0.21))
    beam = ndi.binary_closing(ridge > 0, np.ones((3, 3)))
    beam = filled(ndi.binary_opening(beam, np.ones((3, 3))), 0.0009)
    beam = ndi.median_filter(beam, size=3)
    boxes = rectangles(beam)
    # Fit candidate supports below intersections of long crest runs using the next depth peak.
    below = modes(y[q & (y > roof) & (y < t - 0.22)], st=0.035, minsep=0.24, n=3)
    deep = t - below[np.argmin(t - below)] if len(below) else 0.1 * (t - roof)
    mids = mask(q & (abs(y - roof) < 0.18))
    roofmap = cv2.merge(
        [
            (sig * 230).astype("uint8"),
            (beam * 235).astype("uint8"),
            np.clip(mids * 16, 0, 255).astype("uint8"),
        ]
    )
    if atrium:
        a, c, j, k = atrium
        cv2.rectangle(
            roofmap,
            (round((a - l) * w / (r - l)), round((j - b) * h / (f - b))),
            (round((c - l) * w / (r - l)), round((k - b) * h / (f - b))),
            (0, 0, 255),
            1,
        )
    jpg("roofmask", roofmap[::-1])
    # Orthophoto assembled from the calibrated nadir views, weighted by normal angle.
    vs = views(1, 1, l, r, b, f, roof)
    shapes = (round((f - b) * 43), round((r - l) * 43))
    photo = np.zeros((*shapes, 3), np.uint8)
    used = []
    best = np.zeros(shapes, "f")
    for score, i, cs, m, frac, yaw in vs[:12]:
        if cs < 0.65:
            continue
        im = ortho(i, 1, 1, l, r, b, f, roof, shapes[1], shapes[0])
        yy, xx = np.ogrid[: shapes[0], : shapes[1]]
        u, v, k = cams[i]["q"]
        weights = cs**2 * m / (1 + ((xx / 43 + l - u) ** 2 + (f - yy / 43 - k) ** 2) / (v - roof) ** 2)
        upd = (im.max(2) > 0) & (weights > best)
        if np.any(upd):
            photo[upd] = im[upd]
            best[upd] = weights[upd]
            used.append(i)
        if (best > 0).mean() > 0.999:
            break
    print("roof views", used, "support", round((best > 0).mean(), 3))
    photo[best == 0] = np.median(photo[best > 0], axis=0)
    jpg("roofRGB", photo)
    thumb("roof_preview", photo, 440)
    # Measure risers in entrance axis automatically.
    stair = None
    for name in ("front", "rear"):
        opening = sl[name]["opening"]
        if not opening:
            continue
        a, c, yh, yl = opening
        sgn = sl[name]["info"][-1]
        d = sl[name]["info"][4]
        mx = (a + c) / 2
        M = (x > a) & (x < c) & (y > yh) & (y < yh + 0.06 * H) & (abs(z * sgn - d) < 0.13 * H)
        lintel = modes(z[M] * sgn)[0] if M.sum() > 50 else d
        if name == "front":
            # Use all scene data in the corridor on the OCR side, including the external stairs
            A = cloud()
            samples = []
            for start in range(0, len(A), 500000):
                pts = (A[start : start + 500000] - O) @ B
                X, Y, Z = pts.T
                use = (
                    (abs(X - mx) < 0.27 * (c - a))
                    & (Y < yh - 0.05 * H)
                    & (Y > g - 0.12 * H)
                    & (Z > d - 0.46 * H)
                    & (Z < d + 0.46 * H)
                )
                samples.append(pts[use])
            pts = np.concatenate(samples)
            xx, yy, zz = pts.T
            step = 0.115
            j0 = d - 0.44 * H
            j1 = d + 0.41 * H
            levels = np.arange(j0, j1, step)
            zi = np.searchsorted(levels, zz)
            profile = np.array(
                [np.median(yy[zi == i]) if (zi == i).sum() > 5 else np.nan for i in range(len(levels))]
            )
            good = np.isfinite(profile) & (profile < lobby + 0.35) & (profile > g - 0.85)
            profile = np.interp(levels, levels[good], profile[good])
            profile = ndi.median_filter(profile, 3)
            profile = np.minimum.accumulate(np.clip(profile, lobby - H, lobby))
            # quantise by the detected rise period if present
            peak = modes(yy[(yy < lobby - 0.15) & (yy > g + 0.1)], st=0.021, minsep=0.115, n=60)
            delta = np.diff(np.sort(peak))
            height = np.median(delta[delta < np.quantile(delta, 0.8)]) if len(delta) else step
            idx = np.where((profile < lobby - 0.09) & (profile > g + 0.02))[0]
            if len(idx):
                elev = np.linspace(lobby, g, max(2, round((lobby - g) / height)) + 1)
                starts = [levels[np.argmin(abs(profile - v))] for v in (elev[1:] + elev[:-1]) / 2]
                stair = dict(elev=elev, z=starts, centroid=mx)
                print("stairs", len(starts), starts[0], starts[-1])
        sl[name]["lintel"] = lintel
    save(
        W / "structure.json",
        dict(
            roof=roof,
            lobby=lobby,
            plate=plate,
            atrium=atrium,
            roofgrid=[w, h],
            ridge=boxes,
            beam_h=deep,
            stairs=stair,
            facades=sl,
            roof_selected=used,
        ),
    )


if __name__ == "__main__":
    footprint()

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import find_peaks

from .atlas import ortho, sample, views
from .locate import modes
from .scene import W, cams, jpg, read, save, thumb


def main():
    # Fit a separate lower wall, using only the point support away from the detected entry.
    s = read(W / "result.json")
    p = np.load(W / "block.npy", mmap_mode="r")
    x, y, z = p.T
    report = {}
    for n, a in s["facades"].items():
        l, r, g, t, d, axis, sg = a["info"]
        gap = a["opening"]
        if not gap or axis != 2:
            continue
        h = s["lobby"]
        span = h - g
        use = (
            ((x < gap[0]) | (x > gap[1]))
            & (x > l)
            & (x < r)
            & (z * sg > d - 0.18 * (r - l))
            & (y > g + 0.07 * span)
            & (y < h - 0.07 * span)
        )
        D = modes(z[use] * sg)[0]
        vs = views(axis, sg, l, r, g, h, D)
        i = vs[0][1]
        sc = vs[0][3] * vs[0][2]
        w = round((r - l) * sc)
        height = round(span * sc)
        im = ortho(i, axis, sg, l, r, g, h, D, w, height)
        # Locate an occluding continuous coping or terrace edge; keep only the wall below.
        ok = np.linspace(l, r, w)
        side = (ok < gap[0]) | (ok > gap[1])
        lum = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(float)
        response = ndi.gaussian_filter1d(abs(ndi.sobel(lum, axis=0))[:, side].mean(1), 1.4)
        peaks = find_peaks(response, distance=height * 0.04)[0]
        dy = int(peaks[np.argmax(response[peaks] * (peaks < height * 0.60))])
        # Transfer trustworthy dark aperture boundaries on the visible wall band. Do not label unobserved regions as glass.
        strip = im[dy:]
        gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
        cutoff = cv2.threshold(gray[:, side], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
        mask = (gray < cutoff).astype("uint8")
        ker = cv2.getStructuringElement(
            cv2.MORPH_RECT, (max(2, round(height * 0.048)), max(2, round(height * 0.025)))
        )
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, ker)
        mask[:, ~side] = 0
        cnt, labels, st, c = cv2.connectedComponentsWithStats(mask)
        panes = []
        for xx, yy, ww, hh, num in st[1:]:
            if (
                hh < height * 0.11
                or hh > height * 0.54
                or ww < height * 0.18
                or ww > height * 0.86
                or num < 0.66 * ww * hh
                or hh > 1.7 * ww
                or yy + hh > strip.shape[0] * 0.96
            ):
                continue
            if np.std(gray[yy : yy + hh, xx : xx + ww]) < 4:
                continue
            panes.append(
                [
                    l + xx * (r - l) / w,
                    l + (xx + ww) * (r - l) / w,
                    h - (dy + yy + hh) * span / height,
                    h - (dy + yy) * span / height,
                ]
            )
        # Horizontal stripe profile for the occluded part, from the brighter cladding pixels
        profile = np.quantile(im[:, side], 0.70, axis=1)
        profile[:dy] = np.median(profile[dy:], axis=0)
        cladding = np.broadcast_to(profile[:, None, :], im.shape).copy() + np.random.default_rng(1).normal(
            0, 2, (*im.shape[:2], 1)
        )
        pitch = max(1, round(height * 0.19))
        cladding[:, ::pitch] *= 0.74
        jpg("plinth_" + n, np.clip(cladding, 0, 255).astype("uint8"))
        jpg("lower_" + n, im, 96)
        report[n] = dict(img=i, rect=[l, r, g, h], visible=h - span * dy / height, z=D, panes=panes)
        print(n, D, "edge", dy / height, "panes", len(panes))
        print("response peaks", [(round(j / height, 3), round(response[j], 1)) for j in peaks[:8]])
    # Auto-project stair surfaces with the most suitable camera for a sloped section.
    v = s["stairs"]
    side = s["facades"]["front"]
    l, r = side["opening"][:2]
    g = side["info"][2]
    a, b = min(v["z"]), max(v["z"])
    h = s["lobby"]
    cids = views(1, 1, l, r, a, b, (h + g) / 2)
    _, i, *_ = max(
        (c for c in cids if cams[c[1]]["q"][2] > b and c[-2] > 0.9),
        key=lambda c: c[0] * max(0, (cams[c[1]]["q"][2] - b) / (cams[c[1]]["q"][1] - g)) ** 3,
    )
    W0 = round((r - l) * 64)
    H0 = round((b - a) * 64)
    j, k = np.mgrid[:H0, :W0]
    X = l + (k + 0.5) / W0 * (r - l)
    Z = b - (j + 0.5) / H0 * (b - a)
    Y = np.interp(Z, v["z"], np.array(v["elev"][1:]))
    img = sample(i, np.stack([X, Y, Z], axis=2))
    # Discard rays which cross the wall above the portal. Use unobstructed tread samples as fill.
    eye = cams[i]["q"]
    cross = (side["lintel"] - Z) / (eye[2] - Z)
    ys = Y + cross * (eye[1] - Y)
    xs = X + cross * (eye[0] - X)
    bad = (cross > 0) & ((ys > side["opening"][2]) | (xs < l) | (xs > r))
    if bad.any():
        fallback = np.clip(
            np.median(img[~bad], axis=0) + np.random.default_rng(104).normal(0, 6, (*X.shape, 1)), 0, 255
        ).astype("uint8")
        img[bad] = fallback[bad]
    jpg("treads", img)
    thumb("treadtest", img, 380)
    report["treads"] = dict(img=i, rect=[l, r, a, b])
    save(W / "plinth.json", report)


if __name__ == "__main__":
    main()

import cv2
import numpy as np

from .atlas import cams
from .layout import side
from .locate import modes
from .scene import W, jpg, read, save, thumb

G = read(W / "structure.json")
db = read(W / "atlases.json")
dino = read(W / "objects.json")


def load(k):
    return cv2.imdecode(np.fromfile(W / (k + ".jpg"), np.uint8), 1)


def interval_overlap(a, b):
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


def filter_rects(raw, meta, kind):
    # Generic class confidence and aspect tests; dimensions come from detections.
    l, r, b, t = meta["rect"]
    w, h = meta["w"], meta["h"]
    out = []
    for x, y, u, v, score in sorted(raw, key=lambda a: -a[-1]):
        if score < (0.425 if kind == "window" else 0.25):
            continue
        if min(u - x, v - y) < 5 or (u - x) * (v - y) > w * h * 0.36:
            continue
        if kind == "unit" and (not 0.42 < (u - x) / (v - y) < 1.73 or (u - x) * (v - y) > w * h * 0.05):
            continue
        if kind == "window" and not 0.28 < (u - x) / (v - y) < 6:
            continue
        rect = [
            l + max(0.005, x / w) * (r - l),
            l + min(0.995, u / w) * (r - l),
            t - min(0.995, v / h) * (t - b),
            t - max(0.005, y / h) * (t - b),
        ]
        area = lambda a: (a[1] - a[0]) * (a[3] - a[2])
        if any(
            interval_overlap(a, rect) * interval_overlap(a[2:], rect[2:]) > 0.13 * min(area(a), area(rect))
            for a in out
        ):
            continue
        out.append([*rect, score])
    return out


def harmonize(rects):
    if not rects:
        return rects
    a = np.array(rects)
    for j in [0, 1, 2, 3]:
        vals = a[:, j]
        tol = np.median(a[:, (j // 2) * 2 + 1] - a[:, (j // 2) * 2]) * 0.083
        for ii in np.split(vals.argsort(), np.flatnonzero(np.diff(np.sort(vals)) > tol) + 1):
            vals[ii] = np.median(vals[ii])
    return [v.tolist() for v in a if v[0] < v[1] and v[2] < v[3]]


def sign():
    im = load("legend")
    b, g, r = cv2.split(im.astype("f"))
    delta = np.minimum(r - g, r - b)
    cut = max(12, float(np.percentile(delta, 96)) * 0.39)
    mask = (delta > cut) & (r > 90)
    s = max(1, round(im.shape[0] * 0.02))
    mask = cv2.morphologyEx(
        mask.astype("uint8"), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (s, s))
    )
    count, ix, stat, _ = cv2.connectedComponentsWithStats(mask)
    mask = np.uint8((ix > 0) & (stat[ix, 4] > im.shape[0] ** 2 * 0.0005))
    outer = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * s + 1, 2 * s + 1)))
    im[mask == 0] = [217, 219, 228]
    im[mask != 0] = np.clip(im[mask != 0] * [0.80, 0.82, 1.08], 0, 255)
    jpg("letterPaint", im, 98)
    cv2.imwrite(str(W / "characters.png"), 255 * outer)
    thumb("letterTest", im, 520)


def features():
    sign()
    for name, wall in G["facades"].items():
        info, p = side(name)
        x, y, z = p.T
        fin = wall["grid"]
        opening = wall["opening"]
        l, r, g, t, d, axis, s = info
        if opening:
            a, b, h, floor = opening
            # search centered on the screen itself in recessed portals
            ref = fin["z"] if fin else d
            vals = z[
                (x > a) & (x < b) & (y > h) & (y < h + 0.065 * (t - g)) & (abs(z - ref) < 0.09 * (t - g))
            ]
            if len(vals) > 100:
                wall["lintel"] = max(modes(vals, n=2))
        feats = []
        for key, meta in db.items():
            if not key.startswith(name):
                continue
            a, b, c, e = meta["rect"]
            depth = meta["z"]
            im = load(key)
            H, W0 = im.shape[:2]
            scl = meta["w"] / (b - a)
            wbox = harmonize(filter_rects(dino[key]["window"], meta, "window"))
            units = filter_rects(dino[key]["unit"], meta, "unit")
            # Reject low resolution / occluded facade images where the backprojection would duplicate a neighbouring building.
            cam = cams[meta["views"][0]]
            resRatio = scl / np.median([q["w"] / (q["rect"][1] - q["rect"][0]) for q in db.values() if q])
            valid = meta["coverage"] > 0.87 and resRatio > 0.4
            if not valid:
                wbox = []
                units = []
            fmatch = fin and a < np.mean(fin["x"]) < b
            cleaned = []
            glass = []
            mask = np.zeros((H, W0), "uint8")

            def bbox(rect):
                i, j, k, m = rect[:4]
                return np.rint(
                    [
                        (i - a) / (b - a) * W0,
                        (e - m) / (e - c) * H,
                        (j - a) / (b - a) * W0,
                        (e - k) / (e - c) * H,
                    ]
                ).astype(int)

            for rect in wbox:
                i, j, k, m, score = rect
                if opening and interval_overlap([i, j], opening) > 0 and k < opening[2]:
                    continue
                local = z[(y > k) & (y < m) & (x > i) & (x < j)]
                # Only use recesses backed by samples behind the cladding.
                values = local[(local < depth) & (local > depth - 0.22 * min(j - i, m - k))]
                recess = float(np.median(depth - values)) if len(values) > 20 else 0.0
                glass.append([*rect, recess])
            for rect in units:
                i, j, k, m, score = rect
                if any(
                    interval_overlap(w, rect) * interval_overlap(w[2:], rect[2:]) > 0.12 * (j - i) * (m - k)
                    for w in glass
                ):
                    continue
                if opening and interval_overlap(rect, opening) > 0 and k < opening[2]:
                    continue
                if not fmatch:
                    continue
                dz = fin["z"] - depth
                vals = z[
                    (x > i) & (x < j) & (y > k) & (y < m) & (z > depth + 0.13 * dz) & (z < fin["inner"])
                ]
                if len(vals) < 15:
                    continue
                face = modes(vals, st=0.027, minsep=0.08, n=1)[0]
                q = cam["q"]
                cp = q[2 - axis]
                cy = q[1]
                cd = q[axis] * s
                k0 = (face - depth) / (cd - depth)
                xyxy = np.array([i, j, k, m]) * (1 - k0) + np.array([cp, cp, cy, cy]) * k0
                # Refine front depth using the detected object's interior in the cloud.
                aa, bb, cc, dd = xyxy
                vals = z[
                    (x > aa) & (x < bb) & (y > cc) & (y < dd) & (z > depth + 0.12 * dz) & (z < fin["inner"])
                ]
                if len(vals) > 30:
                    face = modes(vals, st=0.025, minsep=0.1, n=1)[0]
                cleaned.append(dict(face=face, box=xyxy, photo=rect[:4], score=score))
                x0, y0, x1, y1 = bbox(rect)
                mask[y0:y1, x0:x1] = 255
            # Neutralise space occupied by protruding sign and AC before their own projection
            if fmatch and s > 0 and axis == 2:
                u, v, o, q = db["legend"]["rect"]
                cam0 = cam["q"]
                k0 = (depth - cam0[2]) / (-cam0[2])
                box = (np.array([u, v, o, q]) - cam0[[0, 0, 1, 1]]) * k0 + cam0[[0, 0, 1, 1]]
                x0, y0, x1, y1 = bbox(box)
                mask[max(0, y0) : min(y1, H), max(0, x0) : min(x1, W0)] = 255
            if fmatch:
                edges = fin["shelves"]
                for yv in edges:
                    pos = (e - yv) * scl
                    rr = (fin["z"] - depth) * scl
                    mask[max(0, round(pos - rr * 0.19)) : max(0, round(pos + rr * 0.79))] = 255
            for rect in glass:
                x0, y0, x1, y1 = bbox(rect)
                mask[y0:y1, x0:x1] = 0
            if mask.max() > 0:
                # Fill only in the wall backing. Preserve observation imagery for separate glass and equipment.
                sm = cv2.resize(im, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
                small = cv2.inpaint(
                    sm,
                    cv2.resize(mask, sm.shape[1::-1], interpolation=cv2.INTER_NEAREST),
                    4,
                    cv2.INPAINT_NS,
                )
                im[mask > 0] = cv2.resize(small, (W0, H))[mask > 0]
            jpg("base_" + key, im, 96)
            for rect in glass:
                x0, y0, x1, y1 = bbox(rect)
                cv2.rectangle(im, (x0, y0), (x1, y1), (50, 220, 142), 4)
            for ac in cleaned:
                x0, y0, x1, y1 = bbox(ac["photo"])
                cv2.rectangle(im, (x0, y0), (x1, y1), (8, 131, 255), 5)
            thumb("ok_" + key, im, 680)
            print(key, "use", valid, "windows", len(glass), "AC", len(cleaned))
            feats.append(dict(key=key, meta=meta, valid=valid, glass=glass, units=cleaned))
        wall["features"] = feats
    save(W / "result.json", G)


if __name__ == "__main__":
    features()

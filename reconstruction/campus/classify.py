import numpy as np
from PIL import Image

from ..common.base import read, save
from ..common.detector import detect
from .base import W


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


def extract():
    db = read(W / "wingphotos.json")
    for unit in db.values():
        for face in unit["parts"]:
            face["features"] = []
            for q in face["images"]:
                name = q["name"]
                im = Image.open(W / (name + ".jpg"))
                data = {}
                for kind, prompt in [("window", "window."), ("unit", "outdoor air conditioner unit.")]:
                    raw = detect(im, prompt) if min(im.size) >= 150 else []
                    data[kind] = filter_rects(raw, q, kind)
                rects = harmonize(data["window"])
                e = dict(key=name, meta=q, glass=[], units=[])
                for x, X, y, Y, score in rects:
                    if face["opening"]:
                        i, j, h, _ = face["opening"]
                        if interval_overlap([x, X], [i, j]) > 0 and y < h:
                            continue
                    e["glass"].append([x, X, y, Y, score, 0.0])
                for x, X, y, Y, score in data["unit"]:
                    if not q["screen"] or score < 0.29:
                        continue
                    if any(
                        interval_overlap([x, X], w) * interval_overlap([y, Y], w[2:])
                        > 0.2 * (X - x) * (Y - y)
                        for w in e["glass"]
                    ):
                        continue
                    e["units"].append(dict(photo=[x, X, y, Y], score=score))
                face["features"].append(e)
                print(name, len(e["glass"]), len(e["units"]))
            save(W / "features.json", db)


if __name__ == "__main__":
    extract()

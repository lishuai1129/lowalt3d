import cv2
import numpy as np

from ..common import glyph as g
from ..common.base import read, save
from ..common.glyph import Frame, fill, mat, screen, tex, uv, write_glb
from .base import W, pic


def export():
    data = read(W / "features.json")
    g.trim = np.median([s["grid"]["width"] for m in data.values() for s in m["parts"] if s["grid"]])
    g.typical = np.median(
        [z[3] - z[2] for m in data.values() for s in m["parts"] for e in s["features"] for z in e["glass"]]
    )
    for key, rgb in [
        ("cladding", (163, 163, 163)),
        ("reveal", (105, 105, 106)),
        ("edge", (197, 196, 192)),
        ("stone", (137, 135, 130)),
        ("base", (149, 149, 146)),
    ]:
        mat(key, rgb)
    for key, rgb in [
        ("slat", (187, 189, 191)),
        ("ribface", (210, 212, 210)),
        ("ribside", (146, 149, 151)),
        ("trim", (82, 85, 86)),
        ("case", (204, 202, 197)),
        ("iron", (113, 113, 112)),
    ]:
        mat(key, rgb, "metal", 0.54, 0.1)
    for side, m in data.items():
        Q = np.array(m["Q"])
        for block in m["parts"]:
            tag = side + ("Front" if block["s"] == 1 else "Back")
            o = Frame(tag, 2, block["s"])
            o.B = o.B @ Q.T
            op = block["opening"]
            gr = block["grid"]
            block["bottom"] = m["deck"]
            if gr:
                gr["bottom"] = np.maximum(gr["bottom"], m["deck"]).tolist()
            for e in block["features"]:
                meta = e["meta"]
                k = e["key"]
                a, b, l, r = meta["rect"]
                d = meta["z"]
                im = cv2.imread(str(W / (k + ".jpg")))
                h, w = im.shape[:2]
                mask = np.zeros((h, w), "uint8")
                filterglass = []
                for x, X, y, Y, sc, _ in e["glass"]:
                    # rule out bright decoration matched as glazing
                    u, v, U, V = uv(meta["rect"], x, X, y, Y)
                    area = im[round(v * h) : round(V * h), round(u * w) : round(U * w)]
                    if sc < 0.49 and area.mean() > 145:
                        continue
                    filterglass.append([x, X, y, Y, sc, 0.0])
                e["glass"] = filterglass
                units = []
                for unit in e["units"]:
                    x, X, y, Y = unit["photo"]
                    depth = d + 0.49 * (gr["z"] - d)
                    if max(X - x, Y - y) > g.typical * 1.25:
                        continue
                    u, v, U, V = uv(meta["rect"], x, X, y, Y)
                    mask[round(v * h) : round(V * h), round(u * w) : round(U * w)] = 255
                    units.append(dict(box=unit["photo"], photo=unit["photo"], face=depth))
                e["units"] = units
                if np.any(mask):
                    sm = cv2.resize(im, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
                    sm = cv2.inpaint(
                        sm,
                        cv2.resize(mask, sm.shape[1::-1], interpolation=cv2.INTER_NEAREST),
                        4,
                        cv2.INPAINT_NS,
                    )
                    im[mask > 0] = cv2.resize(sm, (w, h))[mask > 0]
                pic("base_" + k, im, 4000)
                tex(k, "base_" + k)
                tex(k + "pane", k, "glass", 0.35, 0.04)
                tex(k + "device", k, "metal", 0.63, 0.08)
                fill(o, e, op)
                # Inner returns seal replacement boundaries to the measured remnant.
                back = d - 0.51
                for x, rev in [(a, False), (b, True)]:
                    lo = op[2] if op and op[0] < x < op[1] and l < op[2] else l
                    if lo < r:
                        o.quad(
                            [(x, lo, back), (x, lo, d), (x, r, d), (x, r, back)],
                            "cladding",
                            tag="return",
                            flip=rev,
                        )
                o.horizontal(a, b, back, d, r, "edge", "return")
                ranges = [(a, b)] if not op or l >= op[2] else [(a, min(b, op[0])), (max(a, op[1]), b)]
                for x, X in ranges:
                    if X > x:
                        o.horizontal(x, X, back, d, l, "stone", "return", flip=True)
                for E in block["features"]:
                    q = E["meta"]
                    A0, b1, y, Y = q["rect"]
                    d2 = q["z"]
                    if abs(d - d2) < 0.01:
                        continue
                    if abs(A0 - b) < 0.012 and min(Y, r) > max(y, l):
                        j = max(y, l)
                        J = min(Y, r)
                        o.quad([(b, j, d), (b, j, d2), (b, J, d2), (b, J, d)], "cladding", tag="return")
                    if abs(l - Y) < 0.012 and min(b, b1) > max(a, A0):
                        o.horizontal(
                            max(a, A0), min(b, b1), min(d, d2), max(d, d2), l, "stone", "return", flip=True
                        )
            if gr:
                screen(o, block)
            if gr and op:
                a, b, y, Y = op
                th = gr["step"]
                o.cube(a - th, b + th, y, y + th, gr["wall"] - 0.33, gr["z"] + 0.05, "cladding", "portal")
                for j in [a - th, b]:
                    o.cube(j, j + th, m["deck"], y, gr["wall"] - 0.30, gr["z"] + 0.05, "cladding", "portal")
            print(
                tag,
                len(block["features"]),
                sum(len(q["glass"]) for q in block["features"]),
                sum(len(q["units"]) for q in block["features"]),
            )
    save(W / "panels.json", data)
    print(write_glb(W / "wings.glb"))


if __name__ == "__main__":
    export()

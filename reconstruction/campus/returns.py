"""Add interior surface returns to exposed, poorly observed undersides in wing podiums.
Geometry is intentionally in separate nodes, so inferred panels can be excluded from experiments.
"""

import numpy as np

from ..common.base import Z0, Z1, G, Pts, prev, read, save
from ..common.glyph import Frame, mat, tex, write_glb
from ..common.peaks import modes
from .base import W


def add():
    mat("shadow", (72, 73, 73))
    mat("jamb", (126, 126, 126))
    mat("ceiling", (103, 101, 97))
    mat("curtain", (47, 52, 55), "glass")
    tex("inside", "tiles")
    import shutil

    shutil.copyfile(prev / "work/tiles.jpg", W / "tiles.jpg")
    pl = Pts()
    blocks = read(W / "panels.json")
    summary = {}
    for key, wing in blocks.items():
        a, b = wing["bounds"]
        h = wing["deck"]
        Q = np.array(wing["Q"])
        subset = (
            (pl[:, 0] > a - 1)
            & (pl[:, 0] < b + 1)
            & (pl[:, 1] >= G - 0.32)
            & (pl[:, 1] <= h + 0.22)
            & (pl[:, 2] > Z0 - 6)
            & (pl[:, 2] < Z1)
        )
        p = pl[subset] @ Q
        X, Y, Z = p.T
        for wall in wing["parts"]:
            sign = wall["s"]
            depth = wall["info"][4]
            z = Z * sign
            tag = key + ("Front" if sign > 0 else "Rear")
            ob = Frame(tag, 2, sign)
            ob.B = ob.B @ Q.T
            sel = (X > a) & (X < b) & (abs(z - depth) < 8.0)
            heights = modes(Y[sel], st=0.033, minsep=0.35, n=6)
            deck = max(
                [v for v in heights if G + 2.0 < v < h - 2.0], key=lambda v: np.sum(abs(Y[sel] - v) < 0.09)
            )
            op = wall["opening"]
            stats = []
            for i, (x0, x1, bot, top, d) in enumerate(wall["planes"]):
                if bot > h + 0.3:
                    continue
                q = sel & (X > x0) & (X < x1)
                z1 = z[q & (abs(Y - deck) < 0.16)]
                if len(z1) < 60:
                    continue
                edge = np.percentile(z1, 95)
                if sign > 0:
                    edge = min(d + 2.55, edge)
                edge = max(d, edge)
                # support face behind photo surface. Leave open the measured passage.
                u = z[q & (abs(Y - (G + 1.15)) < 0.8) & (abs(z - d) < 5.7)]
                u = modes(u, n=3)
                foundation = (u[0] if len(u) and abs(u[0] - edge) < 4.3 else d) - 0.59
                foundation = min(foundation, d - 0.52) if sign == 1 else min(foundation, edge - 0.54)
                inner = d - 1.1
                stats.append([x0, x1, d, edge, foundation, deck])
                if edge > inner:
                    ob.horizontal(
                        x0,
                        x1,
                        min(foundation, inner) - 0.08,
                        edge - 0.04,
                        deck - 0.46,
                        "ceiling",
                        "inferred",
                        flip=True,
                    )
                ob.horizontal(x0, x1, inner - 0.1, d + 0.12, h - 0.19, "ceiling", "inferred", flip=True)
                pieces = [(x0, x1)]
                if op:
                    pieces = [(x0, min(op[0], x1)), (max(op[1], x0), x1)]
                for u, v in pieces:
                    if v - u < 0.01:
                        continue
                    ob.face(u, v, G - 0.46, deck - 0.45, foundation, "jamb", tag="inferred")
                    ob.face(u, v, deck - 0.5, h + 0.08, inner, "curtain", tag="inferred")
                    ob.face(u, v, h - 0.15, h + 0.17, d - 0.11, "jamb", tag="inferred")
                    ob.horizontal(u, v, inner - 0.06, d - 0.06, h + 0.074, "jamb", "inferred")
                    if edge > foundation + 0.04:
                        ob.face(u, v, deck - 0.72, deck - 0.26, edge - 0.19, "jamb", tag="inferred")
                        ob.horizontal(
                            u, v, foundation, edge - 0.19, deck - 0.68, "ceiling", "inferred", flip=True
                        )
                if op:
                    for ef in op[:2]:
                        if x0 < ef < x1:
                            ob.quad(
                                [(ef, deck, inner), (ef, deck, d), (ef, op[2], d), (ef, op[2], inner)],
                                "jamb",
                                tag="inferred",
                            )
            summary[tag] = stats
            if op:
                u, v, _, _ = op
                # shadowed soffit and floor in the visible passage; no transverse blocking face
                back = min(x[2] for x in stats)
                front = max(x[3] for x in stats)
                ob.horizontal(u, v, back - 6, front - 0.12, deck - 0.06, "jamb", "inferred")
                ob.horizontal(u, v, back - 6, front - 0.12, deck - 0.51, "ceiling", "inferred", flip=True)
                for j in (u, v):
                    ob.quad(
                        [(j, deck, back - 4), (j, deck, back), (j, op[2], back), (j, op[2], back - 4)],
                        "jamb",
                        tag="inferred",
                    )
                # Back the soffit step with the same visible cladding pattern
                ob.face(u, v, deck - 0.92, deck - 0.48, front - 0.29, "jamb", tag="inferred")
                ob.horizontal(u, v, back - 2, front - 0.29, deck - 0.9, "ceiling", "inferred", flip=True)
    save(W / "returns.json", summary)
    print(write_glb(W / "backing.glb"))


if __name__ == "__main__":
    add()

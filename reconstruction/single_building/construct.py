"""Turn detected surfaces and object masks into structured solids. All shape coordinates from saved extraction; no target template."""

import math

import cv2
import numpy as np
from scipy import ndimage as ndi

from .geometry import F, Frame, mat, tex, write_glb
from .scene import D, W, jpg, read, save
from .segments import runs
from .structure import rectangles

m = read(W / "result.json")
lower = read(W / "lower.json")
m["lower"] = lower
db = read(W / "atlases.json")
fac = m["facades"]
L, R, Z0, Z1 = F["span"]
bottom, top = F["levels"]
lobby = m["lobby"]
roof = m["roof"]
plate = m["plate"]
front = Frame("front")
shell = Frame("structure")
court = Frame("court")
# The scale unit for narrow trim and joints comes from recovered screen widths.
trim = (
    np.median([v["grid"]["width"] for v in fac.values() if v["grid"]])
    if any(a.get("grid") for a in fac.values())
    else (top - bottom) / 400
)
typical = np.median([x[3] - x[2] for f in fac.values() for a in f["features"] for x in a["glass"]])


def uv(rect, x, X, y, Y):
    a, b, c, e = rect
    return ((x - a) / (b - a), (e - Y) / (e - c), (X - a) / (b - a), (e - y) / (e - c))


def materials():
    for k, rgb in [
        ("cladding", (163, 163, 163)),
        ("reveal", (105, 105, 106)),
        ("edge", (197, 196, 192)),
        ("stone", (137, 135, 130)),
        ("tread", (111, 108, 104)),
        ("joint", (91, 90, 87)),
        ("base", (149, 149, 146)),
        ("ceiling", (117, 120, 123)),
        ("shadow", (70, 76, 79)),
    ]:
        mat(k, rgb)
    for k, rgb in [
        ("slat", (187, 189, 191)),
        ("ribface", (210, 212, 210)),
        ("ribside", (146, 149, 151)),
        ("trim", (82, 85, 86)),
        ("case", (204, 202, 197)),
        ("iron", (113, 113, 112)),
        ("rack", (91, 84, 83)),
        ("backing", (88, 59, 55)),
    ]:
        mat(k, rgb, "metal", 0.55, 0.11)
    tex("letters", "letterPaint", "metal", 0.52, 0.09)
    tex("roof", "roofRGB")
    tex("treads")
    for key, info in lower.items():
        if key == "treads":
            continue
        tex(key + "Skirt", "plinth_" + key)
        tex(key + "Skirtpane", "lower_" + key, "glass", 0.36, 0.04)
    for name, f in fac.items():
        for e in f["features"]:
            k = e["key"]
            tex(k, "base_" + k)
            tex(k + "pane", k, "glass", 0.32, 0.043)
            tex(k + "device", k, "metal", 0.6, 0.08)
    mat("dark", (53, 62, 68), "glass", 0.27, 0.06)
    # Panel cladding from detected base colour statistics and a procedural seam pattern
    rng = np.random.default_rng(208)
    for k, clr in [("tiles", [164, 164, 164]), ("pavers", [120, 118, 114]), ("ledge", [190, 189, 185])]:
        y, x = np.mgrid[:768, :768]
        dd = np.minimum(np.minimum(x % 96, 96 - x % 96), np.minimum(y % 128, 128 - y % 128))
        V = (
            rng.normal(0, 2.2, x.shape)
            + cv2.resize(rng.normal(0, 2, (36, 36)), (768, 768))
            + rng.normal(0, 2.6, (6, 8))[y // 128, x // 96]
        )
        V -= 52 * np.exp(-(dd**2) / 1.3) + 10 * np.exp(-dd * 0.16)
        jpg(k, np.clip(V[..., None] + np.array(clr)[::-1], 0, 255).astype("uint8"), 95)
        tex(k)


def panel(o, a, b, l, r, d, k="tiles", tag="wall", rect=None):
    if b <= a or r <= l:
        return
    if rect is not None:
        o.face(a, b, l, r, d, k, uv(rect, a, b, l, r), tag)
        return
    xx = np.linspace(a, b, 1 + math.ceil((b - a) / (typical * 3.5)))
    yy = np.linspace(l, r, 1 + math.ceil((r - l) / (typical * 3.8)))
    for x, X in zip(xx, xx[1:]):
        for y, Y in zip(yy, yy[1:]):
            o.face(x, X, y, Y, d, k, tag=tag)


def hfill(o, l, r, z0, z1, h, key="pavers", tag="slab", flip=False):
    if min(r - l, z1 - z0) <= 0:
        return
    xs = np.linspace(l, r, 1 + math.ceil((r - l) / (4 * typical)))
    zs = np.linspace(z0, z1, 1 + math.ceil((z1 - z0) / (4 * typical)))
    for a, b in zip(xs, xs[1:]):
        for i, j in zip(zs, zs[1:]):
            o.horizontal(a, b, i, j, h, key, tag, flip=flip)


def pane(o, e, a, b, l, r, recess):
    k = e["key"]
    d = e["meta"]["z"]
    d0 = d - recess
    o.face(a, b, l, r, d0, k + "pane", uv(e["meta"]["rect"], a, b, l, r), "glass")
    for y, flip in [(l, False), (r, True)]:
        if recess > 0.0002:
            o.horizontal(a, b, d0, d, y, "reveal", "return", flip=flip)
    for x, flip in [(a, True), (b, False)]:
        if recess > 0.0002:
            o.quad([(x, l, d0), (x, l, d), (x, r, d), (x, r, d0)], "reveal", tag="return", flip=flip)
    # use inset trim at perimeter, do not duplicate photographed interior mullions
    w = min(trim * 0.46, (b - a) * 0.08, (r - l) * 0.08)
    if w > 0.001:
        for x in (a, b - w):
            o.cube(x, x + w, l, r, d0 + 0.001, d + w * 0.36, "trim", "detail")
        for y in (l, r - w):
            o.cube(a + w, b - w, y, y + w, d0 + 0.001, d + w * 0.36, "trim", "detail")


def fill(o, e, opening):
    k = e["key"]
    a, b, l, r = e["meta"]["rect"]
    d = e["meta"]["z"]
    win = e["glass"]
    cuts = [l, r]
    gaps = []
    for x, X, y, Y, score, depth in win:
        pane(o, e, x, X, y, Y, depth)
        gaps.append((x, X, y, Y))
        cuts.extend([y, Y])
    if opening:
        i, j, h, _ = opening
        if h > l and min(b, j) > max(a, i):
            gaps.append((max(a, i), min(b, j), l, min(h, r)))
            cuts.append(min(h, r))
    cuts = sorted(set(cuts))
    for y, Y in zip(cuts, cuts[1:]):
        left = a
        for x, X in sorted((i, j) for i, j, v, V in gaps if V > y and v < Y):
            panel(o, left, x, y, Y, d, k, "wall", e["meta"]["rect"])
            left = max(left, X)
        panel(o, left, b, y, Y, d, k, "wall", e["meta"]["rect"])
    for unit in e["units"]:
        x, X, y, Y = unit["box"]
        fr = unit["face"]
        if fr <= d:
            continue
        o.cube(
            x,
            X,
            y,
            Y,
            d + 0.001,
            fr,
            "case",
            "units",
            front=k + "device",
            uv=uv(e["meta"]["rect"], *unit["photo"]),
        )
        for u in (x, X):
            for v in np.linspace(y + (Y - y) * 0.18, y + (Y - y) * 0.55, 6):
                o.cube(
                    u - trim * 0.08,
                    u + trim * 0.08,
                    v,
                    v + trim * 0.18,
                    d + (fr - d) * 0.25,
                    d + (fr - d) * 0.82,
                    "iron",
                    "detail",
                )


def screen(o, info):
    q = info["grid"]
    if not q:
        return
    k = q["z"]
    w = q["width"]
    op = info["opening"]
    z = q["inner"]
    a, b = q["x"][0] - q["step"] / 2, q["x"][-1] + q["step"] / 2
    gl = [v for e in info["features"] for v in e["glass"] if a < v[0] < b]
    for i, x in enumerate(q["x"]):
        l = q["bottom"][i]
        r = q["top"][i]
        if op and op[0] < x < op[1]:
            l = max(l, op[2])
        if l >= r:
            continue
        o.cube(x - w / 2, x + w / 2, l, r, z, k, "slat", "screen", front="ribface", sides="ribside")
    for y in q["shelves"]:
        if y < info["bottom"] - trim or y > max(q["top"]):
            continue
        if sum(v[2] + trim < y < v[3] - trim for v in gl) > 0:
            continue
        spans = [(a, b)]
        if op and y < op[2]:
            spans = [(a, min(op[0], b)), (max(a, op[1]), b)]
        for x, X in spans:
            if X - x > 0.02 and z > q["wall"]:
                o.cube(x, X, y - w * 1.55, y, q["wall"] + 0.002, z, "stone", "shelves", top="base")


def sign():
    mask = cv2.imread(str(W / "characters.png"), 0)
    w = mask.shape[1]
    h = mask.shape[0]
    a, b, l, r = db["legend"]["rect"]
    d = db["legend"]["z"]

    # Export the silhouette with a physical edge. Compress axis-aligned runs.
    def u(i):
        return a + (b - a) * i / w

    def v(j):
        return r - (r - l) * j / h

    for i, I, j, J in rectangles(mask > 0):
        front.face(u(i), u(I), v(J), v(j), d, "letters", (i / w, j / h, I / w, J / h), "letters")
    for axis in [0, 1]:
        edges = np.diff(
            np.pad((mask > 0).astype("i"), [(1, 1) if n == axis else (0, 0) for n in range(2)]), axis=axis
        )
        if axis == 1:
            edges = edges.T
        for j, row in enumerate(edges):
            for s in [-1, 1]:
                for p, q in runs(row == s):
                    if axis == 0:
                        front.horizontal(u(p), u(q), d - trim, d, v(j), "backing", "letters", flip=s < 0)
                    else:
                        front.quad(
                            [
                                (u(j), v(q), d - trim),
                                (u(j), v(q), d),
                                (u(j), v(p), d),
                                (u(j), v(p), d - trim),
                            ],
                            "backing",
                            tag="letters",
                            flip=s < 0,
                        )
    for y in np.linspace(l, r, 4)[1:-1]:
        front.cube(a, b, y, y + trim * 0.48, d - trim * 1.5, d - trim, "rack", "detail")


def elevations():
    for name, f in fac.items():
        a, b, g, t, d, axis, s = f["info"]
        o = Frame(name, axis, s)
        op = f["opening"]
        parts = [e for e in f["features"] if e["valid"]]
        if axis == 2:
            for e in parts:
                fill(o, e, op)
                x, X, l, r = e["meta"]["rect"]
                z = e["meta"]["z"]

                # Cap depth gaps between adjacent planes or cantilevers
                for other in parts:
                    u, U, y, Y = other["meta"]["rect"]
                    z1 = other["meta"]["z"]
                    if abs(z - z1) < 0.003:
                        continue
                    if abs(X - u) < 0.01 and min(r, Y) > max(l, y):
                        v = max(l, y)
                        V = min(r, Y)
                        o.quad([(X, v, z), (X, v, z1), (X, V, z1), (X, V, z)], "edge", tag="return")
                    if abs(l - Y) < 0.01:
                        o.horizontal(
                            max(x, u), min(X, U), min(z, z1), max(z, z1), l, "cladding", "return", flip=True
                        ) if min(X, U) > max(x, u) else None
                if l > plate + trim * 6 and z > np.median(np.array(f["planes"])[:, 2]):
                    o.face(x, X, l, r, z - trim, "cladding", tag="backboard", back=True)
                if plate < l < plate + trim * 5:
                    for v, V in [(x, min(X, op[0])), (max(x, op[1]), X)] if op else [(x, X)]:
                        panel(o, v, V, plate, l, z, "edge")
        else:
            # close sides according to actual adjacent facade depths
            ends = []
            for end in ["rear", "front"]:
                planar = fac[end]["features"]
                sel = (
                    min(planar, key=lambda e: e["meta"]["rect"][0])
                    if s < 0
                    else max(planar, key=lambda e: e["meta"]["rect"][1])
                )
                ends.append(sel["meta"]["z"] * fac[end]["info"][-1])
            a, b = ends
            if parts:
                e = parts[0]
                x, X, l, r = e["meta"]["rect"]
                fill(o, e, None)
                panel(o, a, x, plate, t, d)
                panel(o, X, b, plate, t, d)
            else:
                panel(o, a, b, plate, t, d)
            for end in ["front", "rear"]:
                ef = fac[end]
                sg = ef["info"][-1]
                adjacent = [
                    e
                    for e in ef["features"]
                    if abs(e["meta"]["rect"][0 if s < 0 else 1] - (L if s < 0 else R)) < 0.02
                ]
                for e in adjacent:
                    q = e["meta"]
                    z = q["z"] * sg
                    z2 = b if sg > 0 else a
                    if abs(z - z2) > 0.01:
                        panel(o, min(z, z2), max(z, z2), q["rect"][2], q["rect"][3], d)
        screen(o, f)
    sign()


def build_roof():
    # Convert skyline mask to a raised beam network. No manual placement.
    rect = [L, R, Z0, Z1]
    w, h = m["roofgrid"]
    relief = m["beam_h"]
    # Regularise the roof by retaining only continuously supported runs in each direction.
    raw = np.zeros((h, w), "uint8")
    for i, I, j, J in m["ridge"]:
        raw[j:J, i:I] = 1
    # Recompute at full density to separate close ridges connected by sparse points.
    x, y, z = np.load(W / "block.npy", mmap_mode="r").T
    use = (abs(y - top) < relief * 0.41) & (x > L) & (x < R) & (z > Z0) & (z < Z1)
    a0 = np.histogram2d(z[use], x[use], bins=[h, w], range=[[Z0, Z1], [L, R]])[0]

    def beams(mat, axis):
        H, W0 = mat.shape
        non = mat[mat > 0]
        sup = ndi.uniform_filter1d(np.minimum(mat, np.percentile(non, 76)), 3, axis=1)
        ok = sup > np.percentile(non, 50) * 0.57
        support = ndi.uniform_filter1d(ok.astype(float), max(3, W0 // 9), axis=1)
        skyline = (support > 0.7).sum(1)
        ext = runs(skyline > W0 * 0.23)
        for i, I in ext:
            if I - i > H * 0.085:
                continue
            line = np.mean(ok[i:I], axis=0)
            q = ndi.maximum_filter1d(ndi.uniform_filter1d(line, 4) > 0.36, 3)
            for j, J in runs(q):
                if J - j < W0 * 0.072:
                    continue
                ra, rb = (i, I) if axis else (j, J)
                rz, rZ = (j, J) if axis else (i, I)
                a, b = L + (R - L) * np.array([ra, rb]) / w
                z, Z = Z0 + (Z1 - Z0) * np.array([rz, rZ]) / h
                shell.cube(a, b, top - relief, top + axis * trim * 0.04, z, Z, "edge", "crest", top="ledge")

    beams(a0, 0)
    beams(a0.T, 1)
    hole = m["atrium"]
    strips = [rect]
    if hole:
        x, X, z, Z = hole
        strips = [(L, x, Z0, Z1), (X, R, Z0, Z1), (x, X, Z0, z), (x, X, Z, Z1)]
        for i, (s, D) in enumerate([(1, x), (-1, -X)]):
            side = Frame("court", 0, s)
            panel(side, z, Z, lobby, roof, D)
        hfill(court, x, X, z, Z, lobby + 0.01)
    for x, X, z, Z in strips:
        if min(X - x, Z - z) > 0.03:
            # Clip horizontal roof slabs at each facade, avoiding geometry across upper window openings.
            near = fac["front"]["planes"]
            far = fac["rear"]["planes"]
            cuts = np.unique(np.clip([x, X] + [a for a, *_ in near + far], x, X))
            for j, k in zip(cuts, cuts[1:]):
                mid = (j + k) / 2
                zlo = max(z, -next(q[2] for q in far if q[0] <= mid <= q[1]) + trim)
                zhi = min(Z, next(q[2] for q in near if q[0] <= mid <= q[1]) - trim)
                if zhi > zlo:
                    shell.horizontal(j, k, zlo, zhi, roof, "roof", "deck", uv(rect, j, k, zlo, zhi))
    for name, f in fac.items():
        l, r, g, t, d, axis, s = f["info"]
        o = Frame("roof", axis, s)
        for x, X, dep, y in f["planes"]:
            inner = max([v[-1] for e in f["features"] for v in e["glass"]] + [trim]) + trim
            if axis == 0:
                x = -np.median(np.array(fac["rear"]["planes"])[:, 2])
                X = np.median(np.array(fac["front"]["planes"])[:, 2])
            o.face(x, X, roof, t, dep - inner, "edge", tag="parapet", back=True)
            o.horizontal(x, X, dep - inner, dep, t, "edge", "parapet")
        if f["grid"]:
            sz = f["grid"]["step"]
            # Perimeter supports from the extracted ridge pitch, no user coordinates.
            verts = np.array(m["ridge"])
            edges = np.unique(verts[:, 0 if axis == 2 else 2])
            counts = np.array(
                [
                    (
                        (verts[:, 0 if axis == 2 else 2] == k)
                        * (verts[:, 3 if axis == 2 else 1] - verts[:, 2 if axis == 2 else 0])
                    ).sum()
                    for k in edges
                ]
            )
            for v in edges[counts > max(counts) * 0.5]:
                u = l + (r - l) * v / (w if axis == 2 else h)
                if l + sz < u < r - sz:
                    o.cube(
                        u, u + sz * 0.51, roof, top - relief, d - sz * 1.4, d - sz * 0.95, "edge", "posts"
                    )


def foundations():
    for name, f in fac.items():
        l, r, g, t, d, axis, s = f["info"]
        o = Frame(name, axis, s)
        opening = f["opening"]
        grid = f["grid"]
        inset = grid["step"] if grid else trim * 8
        wall0 = float(np.median(np.array(f["planes"])[:, 2]))
        outer = max(d, wall0) + inset
        spans = [(l, r)]
        if opening:
            x, X, y, Y = opening
            spans = [(l, x), (X, r)]
            hd = f.get("lintel") or d
            thickness = min((y - Y) * 0.14, inset * 1.35)
            inside = min(grid["wall"] if grid else wall0, hd - inset)
            for j, k in [(x - thickness, x), (X, X + thickness)]:
                o.cube(j, k, min(lobby, Y), y, inside - trim, hd, "cladding", "entry", front="ledge")
            o.cube(
                x - thickness,
                X + thickness,
                y,
                y + thickness,
                inside - trim,
                hd,
                "base",
                "entry",
                front="ledge",
                top="stone",
            )
            if name == "front":
                # sign is localized separately using OCR; the detected lintel supports it
                vmax = db["legend"]["rect"][3]
                for a in [x + inset, X - inset]:
                    o.cube(
                        a,
                        a + trim * 0.55,
                        y + thickness,
                        max(y + thickness + trim, vmax * 0.55),
                        -trim * 2,
                        -trim,
                        "rack",
                        "detail",
                    )
            if m["atrium"]:
                u, U, z, Z = m["atrium"]
                bound = Z if s > 0 else -z
                if bound < inside:
                    for j, n in [(x, 1), (X, -1)]:
                        side = Frame("tunnel", 0, n)
                        panel(
                            side,
                            min(bound * s, inside * s),
                            max(bound * s, inside * s),
                            bottom,
                            y,
                            j * n + 0.02 * trim,
                            "tiles",
                            "passage",
                        )
                    o.horizontal(x, X, bound, inside, y, "ceiling", "passage", flip=True)
                    panel(o, u, U, y, roof, bound, "tiles", "court")
        if axis == 0:
            leftEnd = -float(np.median(np.array(fac["rear"]["planes"])[:, 2]))
            rightEnd = float(np.median(np.array(fac["front"]["planes"])[:, 2]))
            spans = [(leftEnd, rightEnd)]
        for x, X in spans:
            if X - x < 0.1:
                continue
            band = trim * 6
            if name in lower:
                sk = lower[name]
                dep = sk["z"]
                atlas = sk["rect"]
                wins = [
                    u
                    for u in sk["panes"]
                    if u[0] > x and u[1] < X and u[2] > bottom and u[3] < lobby - band
                ]
                stops = sorted({bottom, lobby - band, *[k for u in wins for k in u[2:4]]})
                for u, v in zip(stops, stops[1:]):
                    a = x
                    for j, k, i, I in sorted(wins):
                        if i >= v or I <= u:
                            continue
                        panel(o, a, j, u, v, dep, name + "Skirt", "podium", atlas)
                        a = k
                    panel(o, a, X, u, v, dep, name + "Skirt", "podium", atlas)
                for j, k, i, I in wins:
                    pane(o, dict(key=name + "Skirt", meta=dict(rect=atlas, z=dep)), j, k, i, I, trim)
                for j in [x, X]:
                    if abs(dep - wall0) > trim:
                        o.quad(
                            [
                                (j, bottom, wall0),
                                (j, bottom, dep),
                                (j, lobby - band, dep),
                                (j, lobby - band, wall0),
                            ],
                            "base",
                            tag="podium",
                        )
                if abs(dep - outer) > 0.001:
                    o.horizontal(
                        x, X, min(dep, outer), max(dep, outer), lobby - band, "ceiling", "podium", flip=True
                    )
            else:
                panel(o, x, X, bottom, lobby - band, wall0, "tiles", "podium")
            panel(o, x, X, lobby - band, lobby, outer, "edge", "podium")
            hfill(o, x, X, wall0 - inset, outer, lobby)
            panel(o, x, X, lobby, plate - band, wall0 - inset, "dark", "podium")
            n = max(1, round((X - x) / typical))
            for v in np.linspace(x, X, n + 1)[1:-1]:
                o.cube(
                    v - 0.25 * trim,
                    v + 0.25 * trim,
                    lobby,
                    plate - band,
                    wall0 - inset,
                    wall0 - inset + trim,
                    "iron",
                    "detail",
                )
            hfill(o, x, X, wall0 - inset, outer, plate - band, "ceiling", "podium", True)
            panel(o, x, X, plate - band, plate, outer, "edge", "podium")
            hfill(o, x, X, min(wall0 - inset, min([p[2] for p in f["planes"]])), outer, plate, "ledge")
            if axis == 2:
                for y0 in (lobby + inset * 0.4, lobby + inset * 1.22):
                    o.cube(x, X, y0, y0 + trim * 0.41, outer - trim, outer - trim * 0.5, "iron", "detail")
                for v in np.linspace(x + trim, X - trim, n + 1):
                    o.cube(
                        v,
                        v + trim * 0.36,
                        lobby,
                        lobby + inset * 1.22,
                        outer - trim,
                        outer - trim * 0.5,
                        "iron",
                        "detail",
                    )
            for j, swap in [(x, False), (X, True)] if axis == 2 else []:
                for y0, y1, Z in [(bottom, lobby, wall0), (lobby, plate, wall0 - inset)]:
                    o.quad(
                        [(j, y0, Z), (j, y0, outer), (j, y1, outer), (j, y1, Z)],
                        "base",
                        tag="podium",
                        flip=swap,
                    )
    if m["stairs"]:
        stairs = m["stairs"]
        a, b = fac["front"]["opening"][:2]
        last = None
        for i, (y, Y, z) in enumerate(zip(stairs["elev"], stairs["elev"][1:], stairs["z"])):
            if last is not None and z > last:
                front.horizontal(
                    a, b, last, z, y, "treads", "stairs", uv(lower["treads"]["rect"], a, b, last, z)
                )
                for x, flip in [(a, False), (b, True)]:
                    if y > bottom:
                        front.quad(
                            [(x, bottom, last), (x, bottom, z), (x, y, z), (x, y, last)],
                            "base",
                            tag="stairs",
                            flip=flip,
                        )
            front.face(a, b, Y, y, z, "tread", tag="stairs")
            front.cube(a, b, y - trim * 0.17, y + 0.004, z, z + trim * 0.29, "base", "detail")
            last = z
        hfill(front, a, b, m["atrium"][3] if m["atrium"] else Z0, stairs["z"][0], lobby)
        # Close jamb returns between the lower terrace, stairs and the measured wall
        for n, sgn in [("front", 1), ("rear", -1)]:
            opening = fac[n]["opening"]
            if not opening:
                continue
            for edge, side in zip(opening[:2], [1, -1]):
                x = Frame("return", 0, side)
                d1 = fac[n]["grid"]["wall"] * sgn
                d2 = fac[n]["lintel"] * sgn
                panel(
                    x,
                    min(d1, d2) - trim,
                    max(d1, d2),
                    bottom,
                    opening[2],
                    side * edge + 0.013,
                    "tiles",
                    "jamb",
                )
        if m["atrium"] and fac["rear"]["opening"]:
            c, d = fac["rear"]["opening"][:2]
            hfill(front, c, d, Z0, m["atrium"][2], lobby)
            back = Frame("courtyard", 2, -1)
            panel(back, c, d, bottom, lobby, -Z0, "stone")


def main():
    materials()
    elevations()
    build_roof()
    foundations()
    v = write_glb("DJI_01_Auto.glb")
    rf = write_glb("DJI_01_Auto_RF.glb", True)
    print("meshes", v, rf)
    save(
        D / "analysis.json",
        dict(
            visual=v,
            rf=rf,
            local_frame=F,
            source="DJI_01 via calibrated photos and existing COLMAP StereoFusion",
            derived=m,
        ),
    )


if __name__ == "__main__":
    main()

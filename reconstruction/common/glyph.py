import json
import math
import struct
from collections import defaultdict
from pathlib import Path

import numpy as np

from .base import frame, geo

# These are set from the measured facade before emitting a building.
trim: float | None = None
typical: float | None = None
groups = defaultdict(list)
mats = {}


def mat(key, rgb, kind="concrete", rough=0.79, metal=0.0, image=None):
    mats[key] = (rgb, kind, rough, metal, image)


def tex(key, name=None, kind="concrete", rough=0.82, metal=0.0, tint=(255, 255, 255)):
    mat(key, tint, kind, rough, metal, name or key)


ZERO = np.array([0.0, 0.0, 0.0])
E = np.eye(3)


class Frame:
    def __init__(self, zone, axis=2, sign=1, offset=0):
        self.zone = zone
        self.B = E.copy()
        self.B[[axis, 2]] = self.B[[2, axis]]
        self.B[2] *= sign
        self.shift = E[axis] * offset
        self.reverse = np.linalg.det(self.B) < 0

    def quad(self, xyz, key, uv=(0, 0, 1, 1), tag="body", flip=False):
        if key is None:
            return
        l, t, r, b = uv
        p = np.asarray(xyz) @ self.B + self.shift
        st = np.array([[l, b], [r, b], [r, t], [l, t]])
        if self.reverse != flip:
            p = p[::-1]
            st = st[::-1]
        groups[(self.zone + "__" + tag, key)].append(np.c_[p, st])

    def face(self, a, b, l, r, z, key, uv=(0, 0, 1, 1), tag="body", back=False):
        if b - a < 0.0001 or r - l < 0.0001:
            return
        self.quad([[a, l, z], [b, l, z], [b, r, z], [a, r, z]], key, uv, tag, back)

    def cube(
        self,
        a,
        b,
        l,
        r,
        z,
        k,
        key,
        tag="body",
        front="",
        uv=(0, 0, 1, 1),
        top="",
        topuv=(0, 0, 1, 1),
        sides="",
        back="",
    ):
        if min(b - a, r - l, k - z) < 0.0001:
            raise ValueError((a, b, l, r, z, k, key))
        self.face(a, b, l, r, k, key if front == "" else front, uv, tag)
        self.face(a, b, l, r, z, key if back == "" else back, tag=tag, back=True)
        self.quad([(a, r, k), (b, r, k), (b, r, z), (a, r, z)], key if top == "" else top, topuv, tag)
        self.quad([(a, l, z), (b, l, z), (b, l, k), (a, l, k)], key, tag=tag)
        v = key if sides == "" else sides
        for x, flip in ((a, False), (b, True)):
            self.quad([(x, l, z), (x, l, k), (x, r, k), (x, r, z)], v, tag=tag, flip=flip)

    def horizontal(self, x1, x2, z1, z2, y, key, tag="body", uv=(0, 0, 1, 1), flip=False):
        self.quad([(x1, y, z2), (x2, y, z2), (x2, y, z1), (x1, y, z1)], key, uv, tag, flip)


def write_glb(path, rf=False):
    blob = bytearray()
    views = []
    acc = []
    nodes = []
    meshes = []
    materials = []
    imgs = []
    textures = []
    tm = {}
    mt = {}

    def chunk(v, target=None):
        while len(blob) % 4:
            blob.append(0)
        a = dict(buffer=0, byteLength=len(v), byteOffset=len(blob))
        blob.extend(v)
        if target:
            a["target"] = target
        views.append(a)
        return len(views) - 1

    def access(arr, indices=False, pos=False):
        a = np.ascontiguousarray(arr, dtype="<u4" if indices else "<f4")
        item = dict(
            bufferView=chunk(a.tobytes(), 34963 if indices else 34962),
            componentType=5125 if indices else 5126,
            count=len(a),
            type="SCALAR" if indices else ("VEC2" if a.shape[1] == 2 else "VEC3"),
        )
        if pos:
            item.update(min=a.min(axis=0).tolist(), max=a.max(axis=0).tolist())
        acc.append(item)
        return len(acc) - 1

    def material(k):
        rgb, kind, rough, metal, img = mats[k]
        name = "EM_" + kind + ("" if rf else "_" + k)
        if name in mt:
            return mt[name]
        if rf:
            rgb = {
                "concrete": [202, 203, 199],
                "glass": [56, 154, 202],
                "metal": [215, 131, 58],
                "vegetation": [78, 137, 86],
                "asphalt": [82, 84, 97],
            }[kind]
            img = None
            rough = 0.73
            metal = 0.0
        pbr = dict(
            baseColorFactor=[float((v / 255) ** 2.2) for v in rgb] + [1.0],
            roughnessFactor=rough,
            metallicFactor=metal,
        )
        if img:
            if img not in tm:
                buf = (Path(path).parent / (img + ".jpg")).read_bytes()
                imgs.append(dict(name=img, bufferView=chunk(buf), mimeType="image/jpeg"))
                tm[img] = len(textures)
                textures.append(dict(source=len(imgs) - 1, sampler=0))
            pbr["baseColorTexture"] = dict(index=tm[img])
        mt[name] = len(materials)
        materials.append(
            dict(
                name=name,
                pbrMetallicRoughness=pbr,
                doubleSided=True,
                extras={"rf_class": kind, "assignment": "assumed_for_testing", "measured": False},
            )
        )
        return mt[name]

    outgroups = defaultdict(list)
    for (group, key), L in groups.items():
        if rf and group.split("__")[-1] in ("detail", "letters", "fillet", "equipment_detail", "edges"):
            continue
        outgroups[(group, material(key))].extend(L)
    index = {}
    faces = 0
    for (group, matid), L in outgroups.items():
        if group not in index:
            index[group] = len(meshes)
            nodes.append(dict(mesh=len(meshes), name=group))
            meshes.append(dict(name=group, primitives=[]))
        q = np.asarray(L, dtype=float)
        pos = q[:, :, :3]
        n = np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0])
        z = np.linalg.norm(n, axis=1)
        if not (z > 1e-9).all():
            raise ValueError((group, matid, pos[z < 1e-9][:1]))
        idx = (np.arange(len(L))[:, None] * 4 + np.array([0, 1, 2, 0, 2, 3])).ravel()
        faces += len(idx) // 3
        att = dict(
            POSITION=access(pos.reshape(-1, 3), pos=True),
            NORMAL=access(np.repeat(n / z[:, None], 4, axis=0)),
        )
        if not rf:
            att["TEXCOORD_0"] = access(q[:, :, 3:].reshape(-1, 2))
        meshes[index[group]]["primitives"].append(
            dict(attributes=att, indices=access(idx, True), material=matid, mode=4)
        )
    while len(blob) % 4:
        blob.append(0)
    origin = frame["center_enu"]
    doc = dict(
        asset=dict(
            version="2.0",
            generator="lowalt3d / DJI_01 / automatic facade extraction",
            extras=dict(
                origin_enu_m=origin,
                local_to_enu_rotation=frame["axes_enu"],
                anchor=[geo["ref_lat"], geo["ref_lon"], geo["ref_alt"]],
                units="metres",
                rf_values="Uncalibrated class assumptions, not material measurements",
            ),
        ),
        scene=0,
        scenes=[dict(name="DJI_01_Wings", nodes=list(range(len(nodes))))],
        nodes=nodes,
        meshes=meshes,
        accessors=acc,
        materials=materials,
        bufferViews=views,
        buffers=[dict(byteLength=len(blob))],
    )
    if imgs:
        doc.update(
            images=imgs,
            textures=textures,
            samplers=[dict(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071)],
        )
    js = json.dumps(doc, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<4s4I", b"glTF", 2, 28 + len(js) + len(blob), len(js), 0x4E4F534A))
        f.write(js)
        f.write(struct.pack("<II", len(blob), 0x004E4942))
        f.write(blob)
    return dict(
        file=str(path),
        faces=faces,
        nodes=len(nodes),
        materials=len(materials),
        maps=len(imgs),
        bytes=Path(path).stat().st_size,
    )


def uv(rect, x, X, y, Y):
    a, b, c, e = rect
    return ((x - a) / (b - a), (e - Y) / (e - c), (X - a) / (b - a), (e - y) / (e - c))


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

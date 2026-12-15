"""Native GLB 2.0 with baked base color and hard-edge normals. Local model space is right-handed, metres, Y up."""

import json
import struct

import numpy as np

from .scene import D, W, geo, read

F = read(W / "frame.json")
from collections import defaultdict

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
                buf = (W / (img + ".jpg")).read_bytes()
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
    origin = F["center_enu"]
    doc = dict(
        asset=dict(
            version="2.0",
            generator="lowalt3d / DJI_01 / automatic facade extraction",
            extras=dict(
                origin_enu_m=origin,
                local_to_enu_rotation=F["axes_enu"],
                anchor=[geo["ref_lat"], geo["ref_lon"], geo["ref_alt"]],
                units="metres",
                rf_values="Uncalibrated class assumptions, not material measurements",
            ),
        ),
        scene=0,
        scenes=[dict(name="DJI_01_Auto", nodes=list(range(len(nodes))))],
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
    with (D / path).open("wb") as f:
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
        bytes=(D / path).stat().st_size,
    )

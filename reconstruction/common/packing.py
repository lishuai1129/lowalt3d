import hashlib
import json
import struct
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

from ..paths import CAMPUS_WORK
from .base import Asset, B, O, cams, geo, model, norm, prev, save


class GLB:
    def __init__(self, directory):
        self.directory = directory
        self.blob = bytearray()
        self.views = []
        self.acc = []
        self.img = []
        self.mats = []
        self.mt = {}
        self.tx = {}
        self.parts = defaultdict(list)
        self.count = Counter()

    def chunk(self, b, mode=0):
        self.blob += b"\0" * (-len(self.blob) % 4)
        i = len(self.views)
        d = dict(buffer=0, byteOffset=len(self.blob), byteLength=len(b))
        if mode:
            d["target"] = mode
        self.views.append(d)
        self.blob.extend(b)
        return i

    def array(self, v, kind="VEC3", pos=False):
        ind = kind == "SCALAR"
        g = np.ascontiguousarray(v, dtype="<u4" if ind else "<f4")
        assert np.isfinite(g).all()
        d = dict(
            bufferView=self.chunk(g.tobytes(), 34963 if ind else 34962),
            componentType=5125 if ind else 5126,
            type=kind,
            count=g.size if ind else len(g),
        )
        if pos:
            d.update(min=g.min(0).tolist(), max=g.max(0).tolist())
        self.acc.append(d)
        return len(self.acc) - 1

    def material(self, key, name, kind, texture=None, props=None):
        if key in self.mt:
            return self.mt[key]
        if props is None:
            props = dict(
                roughnessFactor={"glass": 0.39, "metal": 0.58}.get(kind, 0.92),
                metallicFactor=0.17 if kind == "metal" else 0.0,
            )
        else:
            props = {k: v for k, v in props.items() if not k.endswith("Texture")}
        if texture is not None:
            b = texture()
            sha = hashlib.sha1(b).hexdigest()
            if sha not in self.tx:
                self.tx[sha] = len(self.img)
                self.img.append(
                    dict(
                        name="image_" + sha[:10],
                        bufferView=self.chunk(b),
                        mimeType="image/png" if b[0] == 137 else "image/jpeg",
                    )
                )
            props["baseColorTexture"] = dict(index=self.tx[sha])
        self.mt[key] = len(self.mats)
        self.mats.append(
            dict(
                name=name,
                pbrMetallicRoughness=props,
                doubleSided=True,
                extras=dict(class_name=kind, measured=False),
            )
        )
        return self.mt[key]

    def add(self, group, k, V, N, F, U=None, C=None):
        if len(F) == 0:
            return
        assert F.max() < len(V) and F.min() >= 0 and len(N) == len(V)
        a = dict(POSITION=self.array(V, pos=True), NORMAL=self.array(norm(N)))
        if U is not None:
            a["TEXCOORD_0"] = self.array(U, "VEC2")
        if C is not None:
            a["COLOR_0"] = self.array(C, "VEC3")
        self.parts[group].append(dict(mode=4, attributes=a, indices=self.array(F, "SCALAR"), material=k))
        self.count[group] += len(F)

    def include(self, asset, prefix):
        a = Asset(asset)
        for name, V, N, F, U, mat, tx in a.parts():
            kind = mat["name"].split("_")[1]
            k = self.material(
                prefix + mat["name"],
                mat["name"] + "_" + prefix,
                kind,
                (lambda: a.texture(tx)) if tx is not None else None,
                mat["pbrMetallicRoughness"],
            )
            self.add(prefix + "_" + name, k, V, N, F, U)

    def write(self, path):
        self.blob += b"\0" * (-len(self.blob) % 4)
        nodes = []
        meshes = []
        for name, parts in self.parts.items():
            meshes.append(dict(name=name, primitives=parts))
            nodes.append(dict(name=name, mesh=len(nodes)))
        a = dict(
            version="2.0",
            generator="lowalt3d campus hybrid",
            extras=dict(
                source="DJI_01",
                camera_count=len(cams),
                origin_enu_m=O.tolist(),
                local_to_enu_rotation=B.tolist(),
                anchor=[geo["ref_lat"], geo["ref_lon"], geo["ref_alt"]],
                units="metres Y-up",
                materials="estimated from imagery, not measured",
            ),
        )
        doc = dict(
            asset=a,
            scene=0,
            scenes=[dict(name="DJI_01_Campus", nodes=list(range(len(nodes))))],
            nodes=nodes,
            meshes=meshes,
            buffers=[dict(byteLength=len(self.blob))],
            bufferViews=self.views,
            accessors=self.acc,
            materials=self.mats,
        )
        if self.img:
            doc.update(
                images=self.img,
                textures=[dict(source=i, sampler=0) for i in range(len(self.img))],
                samplers=[dict(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071)],
            )
        js = json.dumps(doc, separators=(",", ":")).encode()
        js += b" " * (-len(js) % 4)
        with (self.directory / path).open("wb") as fp:
            fp.write(struct.pack("<4s4I", b"glTF", 2, 28 + len(js) + len(self.blob), len(js), 0x4E4F534A))
            fp.write(js)
            fp.write(struct.pack("<II", len(self.blob), 0x004E4942))
            fp.write(self.blob)
        s = dict(
            file=path,
            faces=sum(self.count.values()),
            nodes=len(nodes),
            images=len(self.img),
            materials=len(self.mats),
            bytes=(self.directory / path).stat().st_size,
            layers=dict(self.count),
        )
        save(self.directory / "work" / (Path(path).stem + ".json"), s)
        print(path, s["faces"], s["images"], s["bytes"])


@lru_cache(10)
def tile(u, v):
    p = CAMPUS_WORK / f"pavement_{u}_{v}.jpg"
    return cv2.imread(str(p)) if p.is_file() else None


def padded(key):
    u, v = divmod(key, 100)
    im = tile(u, v)
    h = len(im)
    m = 96
    big = cv2.copyMakeBorder(im, m, m, m, m, cv2.BORDER_REPLICATE)
    for i in [-1, 0, 1]:
        for j in [-1, 0, 1]:
            if i == 0 and j == 0:
                continue
            q = tile(u + i, v + j)
            if q is None:
                continue
            a, b, c, d = (
                max(0, m + i * h),
                min(h + 2 * m, m + (i + 1) * h),
                max(0, m + j * h),
                min(h + 2 * m, m + (j + 1) * h),
            )
            big[c:d, a:b] = q[c - m - j * h : d - m - j * h, a - m - i * h : b - m - i * h]
    return cv2.imencode(".jpg", big, [1, 96])[1].tobytes()


def assemble(output, *, detailed=False):
    W = output / "work"
    a = Asset(model())
    raw = np.load(CAMPUS_WORK / "selection.npz")
    V, N, F, U, tex, types, core, keep, terrain, tiles = [
        raw[k] for k in ["V", "N", "F", "U", "tex", "types", "core", "keep", "terrain", "tiles"]
    ]
    if detailed:
        keep = np.load(W / "retained.npy")
    if (CAMPUS_WORK / "focus.npy").exists():
        core = np.load(CAMPUS_WORK / "focus.npy")
        terrain &= core & keep
    d = np.load(CAMPUS_WORK / "terrain.npz")
    l, r, b, t = d["box"]
    res = int(d["resolution"])
    g = GLB(output)
    g.include(prev / "DJI_01_Auto.glb", "Tongding")
    g.include(W / "wings.glb", "Wings")
    if detailed:
        g.write("DJI_01_Buildings.glb")
        if (W / "auxiliary.glb").exists():
            g.include(W / "auxiliary.glb", "Annex")
    else:
        g.include(W / "backing.glb", "Inferred")
    print("building layers", sum(g.count.values()))

    def add(mask, layer, terrainFlag=False):
        ids = np.flatnonzero(mask)
        if not len(ids):
            return
        kn = tiles if terrainFlag else tex
        cl, ck = np.unique(types[ids], return_inverse=True)
        index = kn[ids] * 100 + ck
        order = index.argsort()
        ordered = index[order]
        batches = np.split(order, np.flatnonzero(ordered[1:] != ordered[:-1]) + 1)
        for bx in batches:
            ii = ids[bx]
            vid, idx = np.unique(F[ii].ravel(), return_inverse=True)
            k = int(kn[ii[0]])
            kind = str(types[ii[0]])
            cls = "EM_" + kind if kind not in ("unknown", "ground") else "Survey_" + kind
            if terrainFlag:
                x, z = divmod(k, 100)
                coords = ((V[vid][:, [0, 2]] - [l + x * 40, b + z * 40]) * res + 96) / (40 * res + 192)
                mat = g.material(("p", k, kind), cls + "_road_" + str(k), kind, lambda: padded(k))
            else:
                coords = U[vid]
                mat = g.material(("s", k, kind), cls + "_scan_" + str(k), kind, lambda: a.texture(k))
            g.add(layer + "_" + kind, mat, V[vid], N[vid], idx.reshape(-1, 3), coords)

    add(keep & core & ~terrain, "Survey")
    add(terrain, "Terrain", True)
    if (CAMPUS_WORK / "enhance.npz").exists():
        en = np.load(CAMPUS_WORK / "enhance.npz")
        g.add(
            "Canopy_vegetation",
            g.material("trees", "EM_vegetation_canopy", "vegetation"),
            en["V"],
            en["N"],
            en["F"],
            None,
            en["C"],
        )
    if (CAMPUS_WORK / "crowns.npz").exists():
        en = np.load(CAMPUS_WORK / "crowns.npz")
        g.add(
            "Canopy_stems_vegetation",
            g.material(
                "stems",
                "EM_vegetation_stems",
                "vegetation",
                lambda: (CAMPUS_WORK / "leaves.jpg").read_bytes(),
            ),
            en["V"],
            en["N"],
            en["F"],
            en["UV"],
            en["C"],
        )
    if (CAMPUS_WORK / "infill.npz").exists():
        m = np.load(CAMPUS_WORK / "infill.npz")
        S = 2
        P = m["V"][::S, ::S]
        Cc = m["C"][::S, ::S]
        M = ndi.maximum_filter(m["mask"], S + 1)[::S, ::S]
        h, w = M.shape
        z, x = np.where(M[:-1, :-1])
        ii = (z * w + x)[:, None] + [0, w, 1, 1, w, w + 1]
        v, back = np.unique(ii.ravel(), return_inverse=True)
        g.add(
            "Ground_inferred",
            g.material("fill", "Survey_ground_fill", "ground"),
            P.reshape(-1, 3)[v],
            np.tile([0.0, 1.0, 0.0], (len(v), 1)),
            back.reshape(-1, 3),
            None,
            Cc.reshape(-1, 3)[v],
        )
    print("ready main")
    g.write("DJI_01_Campus.glb")
    add(keep & ~core, "Outer")
    g.write("DJI_01_Full.glb")

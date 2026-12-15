import json
import math
import struct
from pathlib import Path

import cv2
import numpy as np

from ..paths import COLMAP as sf
from ..paths import PGSR, SURVEY
from ..paths import PHOTOS as src
from ..paths import SINGLE_BUILDING as prev


def read(f):
    return json.loads(Path(f).read_bytes())


def save(f, d):
    Path(f).write_text(
        json.dumps(d, indent=1, ensure_ascii=False, default=lambda a: a.tolist()), encoding="utf8"
    )


def write_pic(work, k, im, mw=1536):
    if im.shape[1] > mw:
        im = cv2.resize(im, (mw, round(mw * im.shape[0] / im.shape[1])), interpolation=cv2.INTER_AREA)
    cv2.imencode(".jpg", im, [1, 94])[1].tofile(work / (k + ".jpg"))


cv2.setNumThreads(4)
frame = read(prev / "work/frame.json")
B = np.array(frame["axes_enu"])
O = np.array(frame["origin"])
L, R, Z0, Z1 = frame["span"]
G, T = frame["levels"]
A = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
geo = read(SURVEY / "geo_transform.json")
cams = read(SURVEY / "cameras.json")
param = (sf / "sfm_native/cameras.bin").read_bytes()
ks = [struct.unpack_from("<iiQQ8d", param, 8 + 88 * i) for i in range(struct.unpack_from("<Q", param)[0])]
for i, c in enumerate(cams):
    c["i"] = i
    c["filename"] = c["img_name"] + ".JPG"
    c["p"] = (geo["scale"] * np.array(geo["R"]) @ c["position"] + geo["t"] - O) @ B
    c["r"] = B.T @ np.array(geo["R"]) @ c["rotation"]
    c["K"] = np.array([c["fx"], c["fy"]])
    c["o"] = np.array([c["cx"], c["cy"]])
    c["native"] = min(ks, key=lambda k: abs(k[4] - c["fx"]))
assert {c["filename"].lower() for c in cams} == {f.name.lower() for f in src.glob("*.JPG")}
folder = PGSR


def model(k="hi"):
    return (
        folder / ("sharp_v3_solid_250w" if k == "hi" else "sharp_v3_solid") / "model/scene_dms_textured.glb"
    )


def Pts():
    return np.load(prev / "work/local.npy", mmap_mode="r")


def Vlocal(P):
    return (P @ np.array(geo["R"]).T * geo["scale"] + geo["t"] - O) @ B


def norm(p):
    return p / np.maximum(np.linalg.norm(p, axis=-1, keepdims=True), 1e-20)


class Asset:
    def __init__(self, f):
        self.f = Path(f)
        raw = self.f.read_bytes()
        magic, ver, size, n, kind = struct.unpack_from("<4s4I", raw)
        assert magic == b"glTF" and ver == 2 and size == len(raw)
        self.doc = d = json.loads(raw[20 : 20 + n])
        self.buf = memoryview(raw)[28 + n :]
        assert all(
            not any(k in node for k in ["matrix", "translation", "rotation", "scale"])
            for node in d["nodes"]
        )

    def data(self, k):
        a = self.doc["bufferViews"][k]
        off = a.get("byteOffset", 0)
        return self.buf[off : off + a["byteLength"]]

    def array(self, k):
        a = self.doc["accessors"][k]
        return np.frombuffer(
            self.data(a["bufferView"]),
            {5126: "f", 5125: "I", 5123: "H"}[a["componentType"]],
            offset=a.get("byteOffset", 0),
        ).reshape(a["count"], -1)

    def texture(self, i):
        img = self.doc["images"][i]
        return self.data(img["bufferView"])

    def parts(self):
        for mesh in self.doc["meshes"]:
            for p in mesh["primitives"]:
                a = p["attributes"]
                v = self.array(a["POSITION"])
                n = self.array(a["NORMAL"])
                idx = self.array(p["indices"]).reshape(-1, 3).astype("i")
                uv = self.array(a["TEXCOORD_0"]) if "TEXCOORD_0" in a else None
                mat = self.doc["materials"][p["material"]]
                tex = mat["pbrMetallicRoughness"].get("baseColorTexture")
                yield (
                    mesh.get("name", ""),
                    v,
                    n,
                    idx,
                    uv,
                    mat,
                    self.doc["textures"][tex["index"]]["source"] if tex else None,
                )


def merged(k="hi"):
    src0 = Asset(model(k))
    origin = np.array(read(src0.f.with_name("dms_model.json"))["origin_enu_m"])
    vs = []
    ns = []
    fs = []
    uvs = []
    ts = []
    cls = []
    off = 0
    for _, v, n, idx, uv, mat, tex in src0.parts():
        vs.append(((v @ A + origin - O) @ B).astype("f"))
        ns.append((n @ A @ B).astype("f"))
        uvs.append(uv)
        fs.append(idx + off)
        ts.append(np.full(len(idx), tex, "i"))
        cls.append(np.full(len(idx), mat["name"].split("_")[1], "U16"))
        off += len(v)
    return src0, *[np.concatenate(q) for q in [vs, ns, fs, uvs, ts, cls]]


def grid(img, box, s, step):
    l, r, z0, z1 = box
    h, w = img.shape[:2]
    for i in range(math.ceil(l / step) * step, int(r), step):
        u = round((i - l) * s)
        cv2.line(img, (u, 0), (u, h - 1), (70, 90, 107), 1)
        for v in [17, h - 7]:
            cv2.putText(img, str(i), (u + 1, v), 0, 0.51, (0, 255, 255), 1, cv2.LINE_AA)
    for i in range(math.ceil(z0 / step) * step, int(z1), step):
        v = round((i - z0) * s)
        cv2.line(img, (0, v), (w - 1, v), (70, 90, 107), 1)
        cv2.putText(img, str(i), (1, v - 1), 0, 0.51, (0, 255, 255), 1, cv2.LINE_AA)
    return img

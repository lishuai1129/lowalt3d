"""Stage 1. No asset or coordinates from the template reconstruction."""

import json
import struct
from pathlib import Path

import cv2
import numpy as np

from ..paths import COLMAP as sf
from ..paths import FUSED as ply
from ..paths import PHOTOS as src
from ..paths import SINGLE_BUILDING as D
from ..paths import SURVEY as run
from ..paths import workdir

W = workdir(D)
cv2.setNumThreads(3)


def read(f):
    return json.loads(Path(f).read_bytes())


def save(f, o):
    Path(f).write_text(
        json.dumps(o, ensure_ascii=False, indent=1, default=lambda x: x.tolist()), encoding="utf8"
    )


def jpg(f, a, q=94):
    cv2.imencode(".jpg", a, [1, q])[1].tofile(W / (f + ".jpg"))


def thumb(f, a, w=980):
    if a.shape[1] > w:
        a = cv2.resize(a, (w, round(a.shape[0] / a.shape[1] * w)), interpolation=cv2.INTER_AREA)
    jpg(f, a)


geo = read(run / "geo_transform.json")
cams = read(run / "cameras.json")
intr = (sf / "sfm_native/cameras.bin").read_bytes()
ks = [struct.unpack_from("<iiQQ8d", intr, 8 + 88 * i) for i in range(struct.unpack_from("<Q", intr)[0])]
for i, c in enumerate(cams):
    c["idx"] = i
    c["fn"] = c["img_name"] + ".JPG"
    c["K"] = np.array([c["fx"], c["fy"]])
    c["o"] = np.array([c["cx"], c["cy"]])
    c["p"] = geo["scale"] * np.array(geo["R"]) @ c["position"] + geo["t"]
    c["r"] = np.array(geo["R"]) @ c["rotation"]
    c["native"] = min(ks, key=lambda m: abs(m[4] - c["fx"]))
    assert (src / c["fn"]).is_file() and abs(c["native"][4] - c["fx"]) < 0.0001


def shot(c):
    return cv2.imdecode(np.fromfile(sf / "images" / c["fn"], np.uint8), 1)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)


def ray(c, xy):
    return unit(c["r"] @ np.r_[(np.array(xy) - c["o"]) / c["K"], 1])


def project(c, P):
    p = (P - c["p"]) @ c["r"]
    return p[..., :2] * c["K"] / p[..., 2:] + c["o"], p[..., 2]


def cloud():
    return np.load(W / "enu.npy", mmap_mode="r")


def prepare():
    with ply.open("rb") as f:
        n = None
        for j in range(30):
            t = f.readline()
            if t.startswith(b"element vertex"):
                n = int(t.split()[-1])
            if t.startswith(b"end_header"):
                break
        assert n and n * 27 + f.tell() == ply.stat().st_size
        a = np.lib.format.open_memmap(W / "enu.npy", "w+", dtype="f", shape=(n, 3))
        for lo in range(0, n, 500000):
            b = np.fromfile(f, [("p", "3f4"), ("n", "3f4"), ("rgb", "3u1")], min(n - lo, 500000))
            a[lo : lo + len(b)] = b["p"] @ (np.array(geo["R"]).T * geo["scale"]) + geo["t"]
        a.flush()
    print(n, len(cams), "ENU", np.percentile(a[::32], [0.5, 99.5], axis=0))


if __name__ == "__main__":
    prepare()

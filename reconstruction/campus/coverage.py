import cv2
import numpy as np
from scipy import ndimage as ndi

from ..common.base import Z0, Z1, Pts, cams, grid
from ..paths import FUSED
from .base import W, pic


def probe():
    q = Pts()
    x, y, z = q.T
    assert np.isfinite(q).all()
    l, r, b, t = -280, 230, -245, 215
    step = 1
    cells = np.int32((z - b) // step) * (r - l) + np.int32((x - l) // step)
    ok = (x >= l) & (z >= b) & (x < r) & (z < t)
    H = np.bincount(cells[ok], minlength=(r - l) * (t - b)).reshape(t - b, r - l)
    top = np.full(H.size, -99, "f")
    np.maximum.at(top, cells[ok], y[ok])
    top = top.reshape(H.shape)
    np.savez(W / "density.npz", H=H, bounds=[l, r, b, t], top=top)
    img = cv2.applyColorMap(np.uint8(np.clip(np.log10(H + 1) * 69, 0, 255)), cv2.COLORMAP_VIRIDIS)
    img[H == 0] = 10
    pic(
        "density",
        grid(cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST), (l, r, b, t), 2, 40),
    )
    for i in [1, 5, 10, 20, 40, 80, 120]:
        yy, xx = np.where(ndi.gaussian_filter(H.astype(float), 2) > i)
        print(
            i,
            len(xx),
            np.percentile(xx + l, [0, 0.25, 1, 99, 99.75, 100]).round(1),
            np.percentile(yy + b, [0, 0.25, 1, 99, 99.75, 100]).round(1),
        )
    print("centers", np.percentile([c["p"] for c in cams], [0, 5, 95, 100], axis=0))


def overview():
    p = Pts()
    X, Y, Z = p.T
    for sign, k in [(1, "front"), (-1, "rear")]:
        ok = (
            (sign * Z > np.median([Z1, Z0]) * sign)
            & (Y > -16)
            & (Y < 22)
            & (X > -145)
            & (X < 112)
            & (Z > -59)
            & (Z < 6)
        )
        q = p[ok]
        src0 = FUSED
        with open(src0, "rb") as f:
            while not f.readline().startswith(b"end_header"):
                pass
            C = np.memmap(src0, "uint8", "r", offset=f.tell(), shape=(len(p), 27))[ok, 26:23:-1]
        ix = np.argsort(q[:, 2] * sign)
        i = np.int32((q[ix, 0] + 145) * 8)
        j = np.int32((22 - q[ix, 1]) * 8)
        a = np.zeros((305, 2057, 3), "uint8")
        a[j, i] = C[ix]
        pic("cloud_" + k, grid(a, (-145, 112, 0, 38), 8, 10), 1640)


if __name__ == "__main__":
    probe()
    overview()

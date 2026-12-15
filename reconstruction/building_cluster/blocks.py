import cv2
import numpy as np

from ..common.base import Z0, Z1, G, Pts, read, sf
from ..common.peaks import modes
from ..common.photos import cams
from .base import W, pic


def survey():
    p = Pts()
    # Legacy local-coordinate survey windows for the two auxiliary structures, specific to DJI_01.
    x, y, z = p.T
    np.save(W / "hall.npy", p[(x < -83) & (x > -130) & (z > -58) & (z < -22) & (y > -12)])
    np.save(W / "solar.npy", p[(x > 100) & (x < 130) & (z > -106) & (z < -62) & (y > -10)])
    for key, m in read(W / "detections.json").items():
        sign = m["end"]["s"]
        x, y, z = p.T
        l, r = m["a"], m["b"]
        # neighboring block beyond the exposed gable
        width = r - l
        bound = l if sign == -1 else r
        ok = (
            ((x - bound) * sign > 2)
            & ((x - bound) * sign < width * 1.25)
            & (z > Z0 - 1.32 * (Z1 - Z0))
            & (z < Z1)
            & (y > G + 3.5)
        )
        pp = p[ok]
        X, Y, Z = pp.T
        sel = Y > G + 7
        if key == "left":
            sel &= Z > Z0 - 0.35 * (Z1 - Z0)
        else:
            sel &= Z < Z0
        mm = pp[sel]
        print(key, len(mm), "limits", np.percentile(mm, [1, 99], axis=0))
        for u in mm.T:
            print("peaks", modes(u, st=0.055, n=11).round(2))
        focus = np.median(mm, axis=0)
        results = []
        for c in cams:
            r = focus - c["p"]
            rot = r @ c["r"]
            s = rot[2] / np.linalg.norm(r)
            if s < 0.84:
                continue
            score = s**4 * c["res"] / np.linalg.norm(r)
            results.append((score, c["i"]))
        results.sort(reverse=True)
        select = []
        for sc, i in results:
            if all(np.linalg.norm(cams[k]["p"] - cams[i]["p"]) > 22 for k in select):
                select.append(i)
            if len(select) == 6:
                break
        print(select)
        coll = np.zeros((2 * 238, 3 * 318, 3), "uint8")
        for j, i in enumerate(select):
            c = cams[i]
            im = cv2.imdecode(np.fromfile(sf / "images" / c["filename"], np.uint8), 1)
            im = cv2.resize(im, (318, 238), interpolation=cv2.INTER_AREA)
            cv2.putText(im, str(i), (8, 18), 0, 0.62, (0, 242, 255), 2)
            coll[j // 3 * 238 : j // 3 * 238 + 238, j % 3 * 318 : j % 3 * 318 + 318] = im
        pic("extra" + key, coll)


if __name__ == "__main__":
    survey()

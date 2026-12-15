from functools import partial

import cv2
import numpy as np

from ..common.base import Pts, cams, grid, merged, write_pic
from ..paths import CAMPUS as D
from ..paths import workdir

W = workdir(D)
pic = partial(write_pic, W)


def render_overview(k):
    import open3d as o

    a, v, n, f, uv, tx, cl = merged(k)
    print(
        k,
        "models",
        len(cams),
        "points",
        len(Pts()),
        "V/F",
        len(v),
        len(f),
        "ranges",
        np.percentile(v, [0, 0.5, 50, 99.5, 100], axis=0),
    )
    print("pts range", np.percentile(Pts()[::23], [0.5, 99.5], axis=0))
    scene = o.t.geometry.RaycastingScene()
    scene.add_triangles(o.core.Tensor(v), o.core.Tensor(f.astype("uint32")))
    box = (-200, 220, -230, 170)
    l, r, b, t = box
    s = 5
    img = np.full(((t - b) * s, (r - l) * s, 3), [32, 30, 29], np.uint8)
    h, w = img.shape[:2]
    j, i = np.mgrid[0:h, 0:w]
    rays = np.stack([i / s + l, i * 0 + 100, j / s + b, i * 0, i * 0 - 1, i * 0], axis=2)
    hit = scene.cast_rays(o.core.Tensor(rays.astype("f")))
    idx = hit["primitive_ids"].numpy()
    ok = idx < len(f)
    dep = 100 - hit["t_hit"].numpy()
    np.save(W / ("height_" + k), dep)
    pu = hit["primitive_uvs"].numpy()[ok]
    tr = f[idx[ok]]
    tuv = uv[tr]
    U = tuv[:, 0] * (1 - pu.sum(1, keepdims=True)) + tuv[:, 1] * pu[:, :1] + tuv[:, 2] * pu[:, 1:]
    pix = img[ok]
    tt = tx[idx[ok]]
    for j in np.unique(tt):
        im = cv2.imdecode(np.frombuffer(a.texture(j), "uint8"), 1)
        m = tt == j
        xy = np.int32(U[m] * im.shape[1::-1]).clip(0, np.array(im.shape[1::-1]) - 1)
        pix[m] = im[xy[:, 1], xy[:, 0]]
    img[ok] = pix
    pic("full_" + k, img, 2300)
    pic("map_" + k, grid(img, box, s, 20), 1400)
    hmap = cv2.applyColorMap(np.uint8(np.clip((dep + 23) * 5, 0, 255)), cv2.COLORMAP_TURBO)
    hmap[~ok] = 10
    pic("el_" + k, grid(hmap, box, s, 20), 1000)


if __name__ == "__main__":
    render_overview("hi")

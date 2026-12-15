import cv2
import numpy as np
import open3d as o
from PIL import Image
from scipy import ndimage as ndi

from ..common.base import G, Vlocal, cams, folder, save, src
from .base import W, pic


def main():
    height = np.load(W / "height_hi.npy")
    # Determine planimetric bounds of the continuously sampled terrain around the primary site
    density = np.load(W / "density.npz")
    bounds = density["bounds"]
    support = ndi.gaussian_filter(density["H"].astype("f"), 2) > 42
    lab = ndi.label(ndi.binary_closing(support, iterations=6))[0]
    idx = lab == np.bincount(lab.ravel())[1:].argmax() + 1
    v, u = np.nonzero(idx)
    l, r = np.percentile(u + bounds[0], [0.2, 99.8])
    b, t = np.percentile(v + bounds[2], [0.2, 99.8])
    # align terrain panels to 40 m boundaries
    x0, z0 = np.floor([l / 40, b / 40]).astype(int) * 40
    x1, z1 = np.ceil([r / 40, t / 40]).astype(int) * 40
    print("terrain", x0, z0, x1, z1)
    dz, dx = np.mgrid[z0 * 5 : z1 * 5, x0 * 5 : x1 * 5]
    yy = height[dz + 1150, dx + 1000]
    seen = np.isfinite(yy) & (abs(yy - G) < 2.9)
    sm = lambda a: ndi.gaussian_filter(a.astype("f"), 5)
    surf = sm(np.where(seen, yy, 0)) / np.maximum(sm(seen), 1e-6)
    ok = sm(seen) > 0.18
    surf = surf[tuple(ndi.distance_transform_edt(~ok, return_indices=True, return_distances=False))]
    same = seen & (abs(yy - surf) < 0.37)
    surf = np.where(same, yy, surf).astype("f")
    scene = o.t.geometry.RaycastingScene()
    model0 = folder / "sharp_v3_solid_250w/mesh_for_dms.ply"
    mesh = o.io.read_triangle_mesh(str(model0))
    points = Vlocal(np.asarray(mesh.vertices)).astype("f")
    scene.add_triangles(o.core.Tensor(points), o.core.Tensor(np.asarray(mesh.triangles).astype("uint32")))
    stride = 2
    take = lambda x: x[::stride, ::stride].ravel()
    loc = np.c_[take(dx) / 5, take(surf), take(dz) / 5].astype("f")
    Z = take(ndi.maximum_filter(same, size=12))
    ids = np.where(Z)[0]
    query = loc[ids]
    # score all images by geometric visibility, projected scale and distance to the photo border
    S = np.zeros((len(loc), 3), "f")
    I = np.full_like(S, -1, dtype="i")
    count = 0
    used = {}
    for i, c in enumerate(cams):
        n = (query - c["p"]).astype("f")
        p = n @ c["r"].astype("f")
        uv = p[:, :2] * c["K"] / np.maximum(p[:, 2:], 0.001) / c["o"]
        border = 1 - np.max(abs(uv), axis=1)
        vid = np.flatnonzero((border > 0.015) & (n[:, 1] < -1))
        if len(vid) == 0:
            continue
        m = n[vid]
        ds = np.linalg.norm(m, axis=1)
        cos = -m[:, 1] / ds
        # Ray origin just above the estimated ground towards camera
        rays = np.c_[query[vid] + [0, 0.35, 0], -m / ds[:, None]]
        hit = scene.cast_rays(o.core.Tensor(rays.astype("f")))["t_hit"].numpy()
        with Image.open(src / c["filename"]) as im:
            ps = c["K"][0] * im.width / c["native"][2]
        w = cos**2.6 * np.minimum(ps / ds, 140) ** 0.78 * np.minimum(border[vid] / 0.14, 1.0) ** 1.1
        valid = (hit > ds - 0.5) & (cos > 0.34)
        count += valid.sum()
        jj = ids[vid[valid]]
        v = w[valid]
        if not len(jj):
            continue
        k = S[jj].argmin(1)
        q = S[jj, k] < v
        S[jj[q], k[q]] = v[q]
        I[jj[q], k[q]] = i
        if i % 50 == 0:
            print("checking views", i, flush=True)
    print("visible", count)
    # Choose a compact subset of calibrated images, reuse original multi-view atlas at weakly observed margins
    active = S > 0.0
    cnt = np.bincount(I[active], minlength=len(cams))
    keep = np.where(cnt > max(100, len(ids) * 0.0015))[0]
    S[~np.isin(I, keep)] = 0
    print("bake", len(keep), "views", round((S.max(1)[ids] > 0).mean(), 3))
    step = 32
    w = (x1 - x0) * step
    h = (z1 - z0) * step
    # accumulate colours in memory-mapped stripes
    sh = surf[::stride, ::stride].shape
    maxw = S.max(1)
    mask = (maxw > 0).reshape(sh)
    acc = np.zeros((h, w, 4), "f")
    ground = cv2.resize(surf, (w, h), interpolation=cv2.INTER_LINEAR)
    for it, i in enumerate(keep):
        weight = (((S / np.maximum(maxw[:, None], 1e-6)) ** 5) * (I == i)).sum(1).reshape(sh)
        weight = ndi.gaussian_filter(weight, 0.77)
        j, k = np.nonzero(weight > 0.035)
        if not len(j):
            continue
        c = cams[i]
        im = cv2.imdecode(np.fromfile(src / c["filename"], np.uint8), 1)
        cam = c["native"]
        a, bb, vv, uu = cam[8:]
        ih, iw = weight.shape
        # coarse-to-dense sampling using the same pixel-centre convention on all adjacent panels
        for start in range(int(j.min() * h / ih), min(h, int((j.max() + 1) * h / ih) + 1), 192):
            sub = (j >= start * ih / h - 1) & (j <= (start + 192) * ih / h + 1)
            if not sub.any():
                continue
            c0 = max(0, int(k[sub].min() * w / iw) - 1)
            c1 = min(w, int((k[sub].max() + 1) * w / iw) + 1)
            end = min(h, start + 192)
            y, x = np.mgrid[start:end, c0:c1].astype("f")
            wt = cv2.remap(weight, np.float32((x + 0.5) * (iw / w)), np.float32((y + 0.5) * (ih / h)), 1)
            pts = np.stack([x0 + (x + 0.5) / step, ground[start:end, c0:c1], z0 + (y + 0.5) / step], 2)
            p = (pts - c["p"].astype("f")) @ c["r"].astype("f")
            u = p[:, :, 0] / np.maximum(p[:, :, 2], 0.01)
            v = p[:, :, 1] / np.maximum(p[:, :, 2], 0.01)
            rad = u * u + v * v
            f = 1 + rad * (a + bb * rad)
            px = (cam[4] * (u * f + 2 * vv * u * v + uu * (rad + 2 * u * u)) + cam[6]) * im.shape[1] / cam[
                2
            ] - 0.5
            py = (cam[5] * (v * f + vv * (rad + 2 * v * v) + 2 * uu * u * v) + cam[7]) * im.shape[0] / cam[
                3
            ] - 0.5
            rgb = cv2.remap(im, px.astype("f"), py.astype("f"), cv2.INTER_LINEAR)
            wt *= rgb.max(2) > 0
            acc[start:end, c0:c1, :3] += rgb * wt[:, :, None]
            acc[start:end, c0:c1, 3] += wt
        used[c["filename"]] = int(cnt[i])
        if it % 15 == 0:
            print("render", it, flush=True)
        del im
    np.savez(W / "terrain.npz", surf=surf, eligible=ok, mask=mask, box=[x0, x1, z0, z1], resolution=step)
    for y in range(0, h, step * 40):
        for x in range(0, w, step * 40):
            patch = acc[y : y + step * 40, x : x + step * 40]
            s0 = patch[:, :, 3]
            if np.count_nonzero(s0) < 100:
                continue
            val = np.clip(patch[:, :, :3] / np.maximum(0.0001, s0[:, :, None]), 0, 255).astype("uint8")
            void = s0 < 0.001
            if void.any():
                val = val[
                    tuple(ndi.distance_transform_edt(void, return_indices=True, return_distances=False))
                ]
            val = cv2.addWeighted(val, 1.35, cv2.GaussianBlur(val, (0, 0), 1.0), -0.35, 0)
            pic("pavement_%d_%d" % (x // (step * 40), y // (step * 40)), val)
    save(W / "terrain_sources.json", dict(scored=len(cams), used=used))
    print("done")


if __name__ == "__main__":
    main()

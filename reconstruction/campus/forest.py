"""Foliage proxy for hollow tree crowns. Derive lobes and stem locations only from clusters confirmed by texture and DMS."""

import math

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull, cKDTree

from ..common.base import Z0, Z1, G, L, R, T, norm, save
from .base import W, pic


def main():
    a = np.load(W / "selection.npz")
    k = a["keep"] & np.load(W / "focus.npy") & (a["types"] == "vegetation")
    v = a["V"][a["F"][k]].mean(axis=1)
    rgb = a["colors"][k, ::-1].astype("f")
    x, y, z = v.T
    # Restrict this to open spaces with evidence of tree canopies. Keep buildings clear.
    m = (
        ((z < Z0 - 6) | (z > Z1 + 1.5) | (x < L - 9) | (x > R + 11))
        & ((z < Z0 - 5) | (z > Z1 - 10))
        & (y > G + 2.2)
        & (y < G + 19)
        & (rgb[:, 1] > rgb[:, 2] * 1.09)
        & (rgb[:, 1] > rgb[:, 0] * 0.89)
        & (rgb[:, 1] > 25)
    )
    v = v[m]
    rgb = rgb[m]
    x, y, z = v.T
    scale = 0.5
    lo = np.floor(v[:, [0, 2]].min(0)) - 3.0
    d = np.int32((v[:, [0, 2]] - lo) / scale)
    h = np.zeros(d.max(0) + 6, "f")
    top = np.zeros_like(h)
    np.maximum.at(top, tuple(d.T), y - G)
    np.add.at(h, tuple(d.T), 1)
    mass = ndi.gaussian_filter((h > 0).astype(float), 2)
    surface = ndi.gaussian_filter(top, 2)
    peak = (surface == ndi.maximum_filter(surface, 11)) & (mass > 0.55) & (surface > 2.7)
    near = cKDTree(v[:, [0, 2]])
    positions = np.stack(np.where(peak), 1) * scale + lo + 0.5 * scale
    inferred = ndi.minimum_filter(np.load(W / "infill.npz")["mask"], size=7)
    ground = np.load(W / "terrain.npz")
    x0, x1, z0, z1 = ground["box"]
    elev = ground["surf"]
    rng = np.random.default_rng(1953)
    rng_uv = np.random.default_rng(538)
    verts = []
    uv = []
    colors = []
    normals = []
    faces = []
    log = []
    size = 0

    def add(p, t, f, c):
        nonlocal size
        if len(p) > 20:
            uv.append(
                np.stack(
                    [
                        np.arctan2(t[:, 2], t[:, 0]) / (2 * np.pi) + 0.5,
                        np.arccos(t[:, 1].clip(-1, 1)) / np.pi,
                    ],
                    axis=1,
                )
                * 0.78
                + rng_uv.uniform(0.01, 0.2, 2)
            )
        else:
            uv.append(np.full((len(p), 2), 0.5))
        verts.append(p)
        colors.append(c)
        normals.append(t)
        faces.append(f + size)
        size += len(p)

    def wood(p, q, rad):
        axis = norm(q - p)
        u = norm(np.cross(axis, [1, 0.1, 0.03]))
        w = np.cross(axis, u)
        a = np.arange(7) * math.tau / 7
        N = np.cos(a)[:, None] * u + np.sin(a)[:, None] * w
        side = np.vstack([p + N * rad, q + N * rad * 0.63])
        k = np.arange(7)
        n = (k + 1) % 7
        t = np.c_[k, n, k + 7, k + 7, n, n + 7].reshape(-1, 3)
        c = np.tile([0.096, 0.069, 0.048], (len(side), 1))
        add(side, np.vstack([N, N]), t, c)

    # Deterministic irregular convex crown subvolumes
    j = np.arange(50)
    u = (j + 0.5) / len(j) * 2 - 1
    theta = j * 2.39996
    unitball = np.c_[np.sqrt(1 - u * u) * np.cos(theta), u, np.sqrt(1 - u * u) * np.sin(theta)]
    hull = ConvexHull(unitball).simplices.copy()
    P = unitball[hull]
    flip = (np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]) * P[:, 0]).sum(1) < 0
    hull[flip] = hull[flip, ::-1]
    for pos in positions:
        i, j = np.int32((pos - [x0, z0]) * 5)
        if not (0 <= i < elev.shape[1] and 0 <= j < elev.shape[0]):
            continue
        if not inferred[j, i] and pos[1] < Z0 - (T - G) * 0.95:
            continue
        groundY = elev[j, i] - 0.12
        local = near.query_ball_point(pos, 2.3)
        p = v[local]
        if len(p) < 85:
            continue
        hi = np.percentile(p[:, 1], 90)
        Ht = hi - groundY
        if Ht < 3.3 or Ht > 19:
            continue
        radius = min(4.15, Ht * 0.35)
        idx = np.array(near.query_ball_point(pos, radius))
        idx = idx[v[idx, 1] > hi - Ht * 0.48]
        if len(idx) < 80:
            continue
        box = np.ptp(v[idx][:, [0, 2]], axis=0)
        if min(box) < radius * 1.25:
            continue
        origin = np.array([pos[0], groundY, pos[1]])
        core = origin + [0, Ht * 0.58, 0]
        wood(origin, core, min(0.22, Ht * 0.016))
        cells = np.int32((v[idx] - v[idx].min(0)) / max(0.73, radius * 0.35))
        _, group = np.unique(cells, axis=0, return_inverse=True)
        log.append([*pos, groundY, hi, len(idx)])
        n = 0
        for g in np.unique(group):
            loc = idx[group == g]
            if len(loc) < 5:
                continue
            c = np.mean(v[loc], 0)
            c = c * 0.76 + core * 0.24
            rad = min(0.88, radius * 0.25) * rng.uniform(0.77, 1.12)
            if n % 7 == 0:
                wood(core, c, rad * 0.065)
            n += 1
            coords = c + (unitball * rng.uniform(0.72, 1.25, (len(unitball), 1))) * [rad, rad * 1.2, rad]
            observed = np.median(rgb[loc], 0)
            color = (
                observed
                / 255
                * np.array([1.10, 1.15, 1.11])
                * rng.uniform(0.80, 1.20, (len(unitball), 1))
                * (0.96 + 0.18 * u[:, None])
            )
            add(coords, unitball, hull, np.minimum(1.0, color) ** 2.2)
    print("tree groups", len(log), "v", size)
    if size:
        cover = cv2.imread(str(W / "full_hi.jpg"))
        hmap = np.load(W / "height_hi.npy")
        b, g, r = cv2.split(cover.astype("f"))
        q = (g > b * 1.12) & (g > r * 1.02) & (hmap > G + 2) & (hmap < G + 19)
        yy, xx = np.unravel_index(ndi.gaussian_filter(q.astype("f"), 10).argmax(), q.shape)
        chip = cv2.cvtColor(cover[yy - 15 : yy + 15, xx - 15 : xx + 15], cv2.COLOR_BGR2GRAY).astype("f")

        def noise(m):
            return cv2.resize(rng.normal(0, 1, (m, m)), (384, 384), interpolation=cv2.INTER_CUBIC)

        field = cv2.resize(
            (chip - chip.mean()) / (chip.std() + 0.01), (384, 384), interpolation=cv2.INTER_CUBIC
        )
        field = 207 + field * 22 + noise(117) * 23 + noise(191) * 19 + noise(50) * 18 + noise(260) * 15
        pic("leaves", np.repeat(np.uint8(np.clip(field, 75, 255))[:, :, None], 3, axis=2))
        np.savez(
            W / "crowns.npz",
            UV=np.vstack(uv).astype("f"),
            V=np.vstack(verts).astype("f"),
            N=np.vstack(normals).astype("f"),
            F=np.vstack(faces).astype("i"),
            C=np.vstack(colors).astype("f"),
        )
    save(W / "canopies.json", log)


if __name__ == "__main__":
    main()

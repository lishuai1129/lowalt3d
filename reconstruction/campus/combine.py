"""Build connected DJI_01 surroundings in the same metres/Y-up frame as the auto tower."""

from collections import Counter

import cv2
import numpy as np
from scipy import ndimage as ndi

from ..common.base import Z0, Z1, G, L, R, T, merged, norm, prev, read, save
from .base import W


def core_lookup():
    d = np.load(W / "density.npz")
    h = d["H"]
    b = d["bounds"]
    density = ndi.gaussian_filter(h.astype("f"), 3)
    lab = ndi.label(ndi.binary_fill_holes(ndi.binary_closing(density > 50, iterations=7)))[0]
    q = lab == np.bincount(lab.ravel())[1:].argmax() + 1
    q = ndi.binary_opening(q, iterations=4)
    q = ndi.gaussian_filter(q.astype("f"), 3) > 0.18
    # Include surveyed continuations immediately beyond the central continuous block.
    q = ndi.binary_dilation(q, iterations=5)

    def lookup(v):
        x = np.int32(np.floor(v[:, 0] - b[0]))
        z = np.int32(np.floor(v[:, 2] - b[2]))
        inside = (x >= 0) & (x < h.shape[1]) & (z >= 0) & (z < h.shape[0])
        x = x.clip(0, h.shape[1] - 1)
        z = z.clip(0, h.shape[0] - 1)
        return q[z, x] & inside, density[z, x]

    return lookup


def maskxyz(t, box):
    x, y, z = t.T
    l, r, g, h, a, b = box
    return (x >= l) & (x <= r) & (y >= g) & (y <= h) & (z >= a) & (z <= b)


def replace(V, F):
    # Remove the earlier scene representation in the exact local frame before adding the new buildings.
    old = read(prev / "analysis.json")["derived"]
    C = V[F].mean(1)
    x, y, z = C.T
    o = old["facades"]["front"]["opening"]
    end = old["stairs"]["z"][-1]
    keep = ~maskxyz(C, [L - 0.09, R + 0.09, G - 0.9, T + 3, Z0 - 0.55, Z1 + 0.32])
    keep &= ~maskxyz(C, [o[0] - 0.01, o[1] + 0.01, G - 0.8, old["plate"], Z1 - 0.3, end + 0.12])
    keep &= ~maskxyz(C, [L - 0.2, R + 0.2, G + 0.68, old["lobby"] + 3, Z0 - 2.72, Z1 + 0.98])
    print("removed central", int((~keep).sum()))
    info = read(W / "panels.json")
    for name, wing in info.items():
        H = keep.sum()
        Q = np.array(wing["Q"])
        ids = np.flatnonzero(
            keep
            & (x > wing["bounds"][0] - 2)
            & (x < wing["bounds"][1] + 2)
            & (y > wing["deck"] - 0.48)
            & (y < wing["crest"] + 0.5)
            & (z > Z0 - 3)
            & (z < Z1 + 1)
        )
        cc = C[ids] @ Q
        u, v, k = cc.T
        for block in wing["parts"]:
            side = block["s"]
            op = block["opening"]
            for a, b, l, r, d in block["planes"]:
                inside = (
                    (u > a - 0.025)
                    & (u < b + 0.025)
                    & (v > l - 0.025)
                    & (v < r + 0.02)
                    & (k * side > d - 0.32)
                    & (k * side < d + 1.48)
                )
                if op:
                    # Keep measured recesses and the original stair runs below the lintel
                    inside &= ~((u > op[0]) & (u < op[1]) & (v < op[2]))
                keep[ids[inside]] = False
        print("removed", name, H - keep.sum())
    return keep


def prepare():
    src0, V, N, F, U, tex, cls = merged()
    center = V[F].mean(1)
    area = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    valid = np.linalg.norm(area, axis=1) > 2e-8
    normal = norm(area)
    keep = replace(V, F) & valid
    print("retained", keep.sum(), flush=True)
    x, y, z = center.T
    core, density = core_lookup()(center)
    core &= (y < T + 3.6) & (y > G - 4.0)
    # Preserve real relief in the periphery, excluding extended vertical streaks from the primary presentation.
    d = np.load(W / "terrain.npz")
    l, r, b, t = d["box"]
    surf = d["surf"]
    mask = d["mask"]
    res = d["resolution"]

    def ix(u, s, n):
        return np.rint(u * s).astype("i").clip(0, n - 1)

    within = (x > l) & (x < r) & (z > b) & (z < t)
    groundY = surf[ix(z - b, 5, len(surf)), ix(x - l, 5, surf.shape[1])]
    low = within & (abs(y - groundY) < 0.27) & (abs(normal[:, 1]) > 0.79)
    # Mark confident, directly reprojected faces; retain the original UV atlas elsewhere.
    terrain = low & core & keep & mask[ix(z - b, 2.5, len(mask)), ix(x - l, 2.5, mask.shape[1])]
    slope = np.max(abs(V[F, 1] - groundY[:, None]), axis=1)
    terrain &= slope < 0.43
    tileX = ((x - l) // 40).astype("i")
    tileZ = ((z - b) // 40).astype("i")
    tiles = tileX * 100 + tileZ
    tile = tiles.copy()
    good = {}
    margin = 96
    for a0 in W.glob("pavement_*_*.jpg"):
        _, u, v = a0.stem.split("_")
        if u.isdigit() and v.isdigit():
            good[int(u) * 100 + int(v)] = a0
    for k in np.unique(tile[terrain]):
        ii = np.flatnonzero(terrain & (tile == k))
        if k not in good:
            terrain[ii] = False
            continue
        xx = V[F[ii], 0]
        zz = V[F[ii], 2]
        a = l + k // 100 * 40
        h = b + k % 100 * 40
        ok = (np.maximum(abs(xx - a - 20), abs(zz - h - 20)) < (20 + margin / res - 1 / res)).all(1)
        for j in range(3):
            ok &= mask[ix(zz[:, j] - b, 2.5, len(mask)), ix(xx[:, j] - l, 2.5, mask.shape[1])]
        terrain[ii[~ok]] = False
    print("core", int((core & keep).sum()), "recorded pavement/ground", terrain.sum(), flush=True)
    # Local appearance used for differentiating foliage, grass and dark pavement
    rgb = np.zeros((len(F), 3), "uint8")
    for k in np.unique(tex[keep]):
        img = cv2.imdecode(np.frombuffer(src0.texture(k), "uint8"), 1)
        inds = np.flatnonzero(keep & (tex == k))
        uu = U[F[inds]].mean(1)
        xy = (uu * img.shape[1::-1]).astype("i").clip(0, np.array(img.shape[1::-1]) - 1)
        rgb[inds] = img[xy[:, 1], xy[:, 0]]
    bb, gg, rr = rgb.astype("f").T
    green = (gg > bb * 1.13) & (gg > rr * 0.943) & (rr > bb * 1.03)
    leaf = np.isin(cls, ["foliage", "treewood", "wood"]) | green
    types = np.full(len(F), "unknown", "U14")
    types[
        np.isin(cls, ["concrete", "brick", "engineeredstone", "stone", "ceramic", "tile", "polishedstone"])
    ] = "concrete"
    types[np.isin(cls, ["metal"])] = "metal"
    types[np.isin(cls, ["glass", "mirror"])] = "glass"
    types[np.isin(cls, ["asphalt"])] = "asphalt"
    types[leaf] = "vegetation"
    types[low & ~leaf & (types == "unknown")] = "ground"
    # Separate asphalt-like dark horizontal surfaces for visual inspection; not measured EM data.
    types[low & ~leaf & (gg < 126) & (abs(rr - bb) < 29) & (gg > 47)] = "asphalt"
    types[low & leaf & (gg > 136) & (np.maximum(rr, gg) - bb < 20)] = "ground"
    # Bridge missing small wet/noisy holes only in the observed low-level surface, never building voids.
    stats = dict(
        base_faces=len(F),
        removed_replaced=int((~keep).sum()),
        core_existing=int((keep & core).sum()),
        outer_existing=int((keep & ~core).sum()),
        projected_ground=int(terrain.sum()),
        categories={k: int(v) for k, v in Counter(types[core & keep]).items()},
    )
    save(W / "stats.json", stats)
    np.savez(
        W / "selection.npz",
        V=V,
        N=N,
        F=F,
        U=U,
        tex=tex,
        types=types,
        core=core,
        keep=keep,
        terrain=terrain,
        tiles=tile,
        colors=rgb,
    )
    print(stats)


if __name__ == "__main__":
    prepare()

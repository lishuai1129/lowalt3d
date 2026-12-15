import numpy as np
import open3d as o
from scipy import ndimage as ndi

from ..common.base import Z0, Z1, G, L, R, T, norm, read
from .base import W


def world():
    q = np.load(W / "selection.npz")
    V, F, core, keep, cls, rgb = [q[k] for k in ["V", "F", "core", "keep", "types", "colors"]]
    C = V[F].mean(1)
    X, Y, Z = C.T
    conf = np.load(W / "density.npz")
    den = ndi.gaussian_filter(conf["H"].astype("f"), 4)
    dens = den[
        np.clip(np.int32(Z - conf["bounds"][2]), 0, len(den) - 1),
        np.clip(np.int32(X - conf["bounds"][0]), 0, den.shape[1] - 1),
    ]
    # Large nearly vertical distant veils and truncated edge buildings are available only with surrounding context
    wng = read(W / "panels.json")
    ext = [i["bounds"] for i in wng.values()]
    ax0, ax1 = np.min(ext), np.max(ext)
    xmid = 0.5 * (ax0 + ax1)
    sz = ax1 - ax0
    l, r, b, t = np.load(W / "terrain.npz")["box"]
    H = T - G
    # infer main site's outer road boundary from visible and flat ground support
    terrain = np.load(W / "terrain.npz")
    h0 = terrain["surf"]
    mask = terrain["mask"]
    v0, v1 = np.percentile(np.where(mask)[0] * 0.4 + b, [1, 99])
    print("support", v0, v1)
    outer = (Z < Z0 - H * 0.97) & (Y > G + 1) & (X < 0)
    far = (Z < Z0 - H * 1.23) & (Y > G + 1)
    N = norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]))
    high = (Y > G + H * 0.53) & ((Z < Z0 - 0.51 * H) | (Z > Z1 + 0.32 * H))
    sky = (np.maximum(rgb[:, 2], rgb[:, 0]) > rgb[:, 1] * 1.04) & (Y > G + H * 0.46) & (Z < Z0 - 0.9 * H)
    # remove isolated unsupported edge pieces from the default view only; no geometry discarded from Full
    core &= ~(
        outer
        | far
        | high
        | sky
        | (
            (dens < 20)
            & (Y > G + 3)
            & ((Z > Z1 + H * 0.35) | (Z < Z0 - H * 0.8) | (abs(X - xmid) > sz * 0.77))
        )
    )
    core &= ~((abs(X - xmid) > sz * 0.80) & (Y > G + 1.15) & (dens < 100))
    # connected island filter, voxels link UV seams
    ids = np.flatnonzero(core & keep)
    P = C[ids]
    scale = 0.60
    m0 = P.min(0) - 1
    idx = np.int32((P - m0) / scale)
    vol = np.zeros(idx.max(0) + 3, "uint8")
    vol[tuple(idx.T)] = 1
    label, num = ndi.label(ndi.maximum_filter(vol, 3))
    lab = label[tuple(idx.T)]
    count = np.bincount(lab)
    core[ids[count[lab] < 205]] = False
    np.save(W / "focus", core)
    print("core", int((core & keep).sum()))
    # Height field backing only at gaps and along open edges of the otherwise connected street surface
    z, x = np.mgrid[b * 5 : t * 5, l * 5 : r * 5]
    x = x / 5
    z = z / 5
    vox = np.zeros(len(x) * x.shape[1], bool)
    sel = core & keep & (abs(Y - G) < 3.0)
    i = np.int32((X[sel] - l) * 5)
    j = np.int32((Z[sel] - b) * 5)
    ok = (i >= 0) & (i < x.shape[1]) & (j >= 0) & (j < len(x))
    vox[j[ok] * x.shape[1] + i[ok]] = True
    valid = ndi.gaussian_filter(vox.reshape(x.shape).astype("f"), 7) > 0.03
    dense = ndi.binary_fill_holes(ndi.binary_closing(valid, iterations=16))
    dense = ndi.gaussian_filter(dense.astype("f"), 6) > 0.38
    # locate missing cover from the actual triangle projections
    scene = o.t.geometry.RaycastingScene()
    registered = F[core & keep]
    scene.add_triangles(o.core.Tensor(V), o.core.Tensor(registered.astype("uint32")))
    rays = np.stack([x, x * 0 + G + 2.2, z, x * 0, x * 0 - 1, x * 0], axis=2)
    hit = scene.cast_rays(o.core.Tensor(rays.astype("f")))
    near = hit["t_hit"].numpy()
    valid2 = near < 5
    holes = ndi.maximum_filter((~valid2).astype("uint8"), 5) > 0
    contact = (x > L - 1.0) & (x < R + 1) & (z > Z0 - 3) & (z < Z1 + 3)
    needed = (dense & holes) | contact
    # Exclude inside of main tower, leave small foundation band and the edge outside the stairs
    needed &= ~((x > L + 0.5) & (x < R - 0.5) & (z > Z0 + 1.5) & (z < Z1 - 3))
    needed &= ~((x > ax0 + 1) & (x < ax1 - 1) & (z > Z0 + 4) & (z < Z1 - 13) & ~contact)
    underlying = ndi.gaussian_filter(h0, 4) - 0.105
    # keep below supported ground and touch the foundation
    underlying[contact] = np.minimum(G - 0.08, underlying[contact])
    # Make small camera-unobserved fills from local neighbouring pavement colour, not inferred buildings.
    cols = np.zeros((*x.shape, 3), np.float32)
    valid3 = (abs(Y - G) < 2.0) & core & keep & (abs(N[:, 1]) > 0.69)
    xi = np.int32((X[valid3] - l) * 5).clip(0, x.shape[1] - 1)
    zi = np.int32((Z[valid3] - b) * 5).clip(0, len(x) - 1)
    cols[zi, xi] = rgb[valid3]
    density = ndi.gaussian_filter((cols.max(2) > 0).astype("f"), 4)
    col = ndi.gaussian_filter(cols, (4, 4, 0)) / np.maximum(density[..., None], 0.0001)
    absent = density < 0.035
    col[absent] = col[
        tuple(ndi.distance_transform_edt(absent, return_indices=True, return_distances=False)[:, absent])
    ]
    col = np.clip(col + np.random.default_rng(314).normal(0, 3.3, (*x.shape, 1)), 0, 255)
    np.savez(
        W / "infill.npz",
        mask=needed,
        V=np.stack([x, underlying, z], 2).astype("f"),
        C=(col[:, :, ::-1] / 255.0) ** 2.2,
    )
    print("terrain backing m2", needed.sum() / 25)
    # Generate a sampled layer of small opaque leaf clusters on top of actual elevated vegetation.
    sel = (
        core
        & keep
        & (cls == "vegetation")
        & (Y > G + 1.0)
        & (Y < T - 2.0)
        & (rgb[:, 1] > rgb[:, 0] * 1.09)
        & (rgb[:, 1] > rgb[:, 2] * 0.87)
        & (rgb[:, 1] > 34)
    )
    sel &= ~((X > ax0) & (X < ax1) & (Z > Z0) & (Z < Z1 - 11) & (Y > G + 5))
    # prefer vertical plume and crown regions instead of lone material classifications.
    h, w = mask.shape
    ix = np.int32((X - l) / 0.4).clip(0, w - 1)
    iz = np.int32((Z - b) / 0.4).clip(0, h - 1)
    density = ndi.gaussian_filter(
        np.bincount((iz[sel] * w + ix[sel]), minlength=w * h).reshape(h, w).astype("f"), 1.7
    )
    ok = sel & (density[iz, ix] > 1.4)
    ids = np.flatnonzero(ok)
    rng = np.random.default_rng(8293)
    ix = ids[rng.permutation(len(ids))[:68000]]
    tri = V[F[ix]]
    bc = rng.dirichlet(np.ones(3), size=len(ix))
    p = (bc[:, :, None] * tri).sum(1)
    # damp normal bias and randomly vary scale, in metres
    nn = norm(N[ix] * np.where(N[ix, 1:] < 0, -1, 1)[:, :1] + rng.normal(0, 0.55, (len(ix), 3)))
    nn[:, 1] = np.abs(nn[:, 1])
    rr = rng.uniform(0.07, 0.24, (len(ix), 1))
    u = norm(np.cross(nn, rng.normal(size=p.shape))) * rr
    v = norm(np.cross(nn, u)) * rr * 0.72
    p = p + nn * 0.055
    a = np.stack([p - u, p - v, p + u, p + v], 1).astype("f")
    vcol = np.clip(rgb[ix, ::-1] * rng.uniform(0.80, 1.34, (len(ix), 1)) * [1.01, 1.06, 0.92], 0, 255) / 255
    f = np.int32((np.arange(len(ix)) * 4)[:, None] + [0, 1, 2, 0, 2, 3]).reshape(-1, 3)
    print("leaf clusters", len(ix))
    np.savez(
        W / "enhance.npz",
        V=a.reshape(-1, 3),
        F=f,
        N=nn.repeat(4, 0).astype("f"),
        C=(vcol**2.2).repeat(4, 0).astype("f"),
    )


if __name__ == "__main__":
    world()

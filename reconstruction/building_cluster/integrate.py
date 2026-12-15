import numpy as np

from ..common.base import Z0, Z1, L, R, T, read, save
from ..paths import CAMPUS_WORK
from .base import W


def remove_old():
    data = np.load(CAMPUS_WORK / "selection.npz")
    V, F, keep, cl = data["V"], data["F"], data["keep"], data["types"]
    P = V[F].mean(1)
    X, Y, Z = P.T
    stats = {}
    changes = np.zeros(len(F), bool)
    for name, m in read(W / "resolved.json").items():
        Q = np.array(m["Q"])
        a, b = m["a"], m["b"]
        g = m["ground"]
        h = m["lobby"]
        ids = np.flatnonzero((X > a - 5) & (X < b + 5) & (Z > Z0 - 8) & (Z < Z1 + 1))
        x, y, z = (P[ids] @ Q).T
        mask = (
            (x > a - 1.20)
            & (x < b + 1.20)
            & (z > -m["back"]["lip"] - 0.9)
            & (z < m["front"]["lip"] + 1.27)
            & (y > g + 0.19)
            & (y < T + 2)
        )
        for side in ["front", "back"]:
            w = m[side]
            dd = w["s"] * z
            depth = w["lip"]
            mask &= ~((dd > depth - 0.25) & (cl[ids] == "vegetation") & (y < h - 1.2))
        # Remove old cantilevers hanging beyond this wing's outermost projection.
        depth = max(z0[4] for z0 in m["front"]["planes"])
        mask |= (
            (x > a - 2.35)
            & (x < b + 2.4)
            & (y > h - 1.25)
            & (y < m["deck"] + 1.0)
            & (z > m["front"]["podium"] - 1.0)
            & (z < depth + 3.0)
            & (cl[ids] != "vegetation")
        )
        changes[ids[mask]] = True
        left, right = (b - 0.7, L + 0.06) if name == "left" else (R - 0.06, a + 0.7)
        lo, hi = min(-m["back"]["lip"], Z0), m["front"]["lip"]
        conn = (X > left) & (X < right) & (Y > g + 0.22) & (Z > lo - 1.0) & (Z < hi + 4.6)
        changes[conn] = True
        stats[name] = [int(mask.sum()), int(conn.sum())]
    if (W / "extra_bounds.json").exists():
        options = read(W / "extra_bounds.json")
        for name, j in options.items():
            x1, x2, y0, y1, z1, z2 = j
            idx = (X > x1) & (X < x2) & (Y > y0) & (Y < y1) & (Z > z1) & (Z < z2)
            if name == "hall":
                idx &= cl != "vegetation"
            stats[name] = int(idx.sum())
            changes |= idx
    stats["removed_existing"] = int((keep & changes).sum())
    np.save(W / "retained.npy", keep & ~changes)
    print(stats)
    save(W / "clipping.json", stats)


if __name__ == "__main__":
    remove_old()

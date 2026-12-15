import collections


def probe(file):
    import numpy as np
    import open3d as o

    from ..common.base import Asset, read
    from .base import D, W

    obj = Asset(D / file)
    idx = {}
    scene = o.t.geometry.RaycastingScene()
    for name, v, n, tri, uv, mat, tx in obj.parts():
        ident = scene.add_triangles(o.core.Tensor(v.copy()), o.core.Tensor(tri.astype("uint32")))
        idx[ident] = (name, mat["name"].split("_")[1])
    results = {}
    probes = []
    for name, m in read(W / "resolved.json").items():
        Q = np.array(m["Q"])
        for side in ["front", "back", "end"]:
            ff = m[side]
            sg = ff["s"]
            axis = 0 if side == "end" else 2
            basis = np.eye(3)
            basis[[2, axis]] = basis[[axis, 2]]
            basis[2] *= sg
            basis = basis @ Q.T
            rays = []
            want = []

            def shoot(x, y, z, k):
                rays.append([*([x, y, z] @ basis), *(-basis[2])])
                want.append(k)

            grids = [ff["grid"]] + ([ff["extra"]] if "extra" in ff else [])
            for gr in grids:
                for x, b, c in zip(gr["x"], gr["bottom"], gr["top"]):
                    shoot(x, (b + c) / 2, gr["z"] + 2.0, "metal")
            for p in ff["features"]:
                d = p["meta"]["z"]
                for a, b, l, h, *_ in p["glass"]:
                    # per-window center near a gap in the nearest projected screen
                    vals = np.linspace(a + 0.17 * (b - a), b - 0.17 * (b - a), 19)
                    xs = np.concatenate([q["x"] for q in grids])
                    clear = abs(vals[:, None] - xs[None, :]).min(1)
                    x = vals[np.argmax(np.minimum(clear, 0.25) - abs(vals - (a + b) / 2) * 0.05)]
                    shoot(x, l + 0.49 * (h - l), d + 2.0, "glass")
            hits = scene.cast_rays(o.core.Tensor(np.array(rays, "f")))
            counts = {}
            for k, r, i, t in zip(want, rays, hits["geometry_ids"].numpy(), hits["t_hit"].numpy()):
                actual = idx.get(i, ("none", "miss")) if t <= 4 else ("none", "miss")
                counts.setdefault(k, collections.Counter())[actual[1]] += 1
                probes.append(
                    dict(wing=name, side=side, expected=k, first_hit=actual, origin=r[:3], direction=r[3:])
                )
            results[name + "_" + side] = counts
    print(file, results)
    return dict(file=file, results=results, rays=probes)


def main():
    from ..common.base import save
    from .base import D

    save(D / "wing_tests.json", [probe(k) for k in ["DJI_01_Campus.glb", "DJI_01_RF.glb"]])


if __name__ == "__main__":
    main()

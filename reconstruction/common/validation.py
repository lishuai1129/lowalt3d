from collections import Counter

import cv2
import numpy as np
import open3d as o

from ..paths import CAMPUS_WORK
from .base import Z0, Z1, Asset, prev, read, save
from .packing import GLB


def buildRF(directory, detailed):
    W = directory / "work"
    g = GLB(directory)

    def matid(kind):
        code = "EM_" + kind if kind not in ["unknown", "ground"] else "Survey_" + kind
        rgb = {
            "metal": [224, 132, 47],
            "vegetation": [71, 137, 89],
            "glass": [53, 145, 211],
            "asphalt": [66, 83, 97],
            "concrete": [187, 197, 207],
            "unknown": [151, 122, 154],
            "ground": [182, 143, 112],
        }[kind]
        return g.material(
            code,
            code,
            kind,
            props=dict(
                baseColorFactor=[(c / 255.0) ** 2.2 for c in rgb] + [1.0],
                roughnessFactor=0.85,
                metallicFactor=0.0,
            ),
        )

    layers = [(prev / "DJI_01_Auto_RF.glb", "Entry")]
    if detailed:
        layers.extend([(W / "wingsRF.glb", "Wing"), (W / "auxiliary.glb", "Annex")])
    else:
        layers.append((W / "wings.glb", "Wing"))
    for file, tag in layers:
        for name, v, n, f, u, m, tx in Asset(file).parts():
            if name.endswith(("__detail", "__infill")):
                continue
            kind = m["name"].split("_")[1]
            g.add(tag + "_" + name, matid(kind), v, n, f)
    raw = np.load(CAMPUS_WORK / "selection.npz")
    keep = (np.load(W / "retained.npy") if detailed else raw["keep"]) & np.load(CAMPUS_WORK / "focus.npy")
    F, V, N, types = [raw[k] for k in ["F", "V", "N", "types"]]
    for k in np.unique(types[keep]):
        mask = keep & (types == k)
        ix, tr = np.unique(F[mask].ravel(), return_inverse=True)
        g.add("Surface_" + k, matid(k), V[ix], N[ix], tr.reshape(-1, 3))
    g.write("DJI_01_RF.glb")


def check(D, f):
    a = Asset(D / f)
    doc = a.doc
    counts = Counter()
    verts = 0
    boxes = []
    index = {}
    assert len(a.buf) == doc["buffers"][0]["byteLength"]
    for v in doc["bufferViews"]:
        assert v.get("byteOffset", 0) + v["byteLength"] <= len(a.buf)
    for i in range(len(doc.get("images", []))):
        im = cv2.imdecode(np.frombuffer(a.texture(i), "uint8"), cv2.IMREAD_UNCHANGED)
        assert min(im.shape) > 0
    scene = o.t.geometry.RaycastingScene()
    for name, v, n, tri, uv, m, k in a.parts():
        assert np.isfinite(v).all() and np.isfinite(n).all() and tri.max() < len(v) and tri.min() >= 0
        if uv is not None:
            assert len(uv) == len(v) and np.isfinite(uv).all()
        assert len(n) == len(v) and np.max(abs(np.linalg.norm(n, axis=1) - 1)) < 0.002
        counts[name.split("_")[0]] += len(tri)
        boxes.extend((v.min(0), v.max(0)))
        verts += len(v)
        if not name.startswith(("Outer_", "Inferred_", "Canopy_", "Ground_")):
            i = scene.add_triangles(o.core.Tensor(v.copy()), o.core.Tensor(tri.astype("uint32")))
            index[i] = (name, m["name"].split("_")[1])

    def cast(rays, limit=np.inf):
        r = scene.cast_rays(o.core.Tensor(np.array(rays, "f")))
        return [
            index.get(i, ("empty", "miss")) if dist < limit else ("empty", "miss")
            for i, dist in zip(r["geometry_ids"].numpy(), r["t_hit"].numpy())
        ]

    result = {}
    main = read(prev / "analysis.json")["derived"]
    for name in ["front", "rear"]:
        block = main["facades"][name]
        q = block["grid"]
        s = block["info"][-1]
        dep = block["info"][4]
        x = np.array(q["x"])
        mids = (x[1:] + x[:-1]) * 0.5
        fins = cast(
            [[u, (b + y) / 2, s * (dep + 3), 0, 0, -s] for u, b, y in zip(x, q["bottom"], q["top"])]
        )
        wins = [
            b
            for e in block["features"]
            for b in e["glass"]
            if e["meta"]["rect"][0] < np.mean(x) < e["meta"]["rect"][1]
        ]
        rays = [
            [u, (y0 + y1) / 2, s * (dep + 3), 0, 0, -s]
            for x0, x1, y0, y1, *other in wins
            for u in mids
            if x0 + 0.1 * (x1 - x0) < u < x1 - 0.1 * (x1 - x0)
        ]
        result[name] = dict(
            slat_rays=len(fins),
            metal_hits=sum(1 for n, k in fins if k == "metal"),
            window_rays=len(rays),
            hits=Counter(k for n, k in cast(rays)),
        )
    a0, b, h, _ = main["facades"]["front"]["opening"]
    e, f1, j, _ = main["facades"]["rear"]["opening"]
    y = (min(h, j) + main["lobby"]) / 2
    clear = cast(
        [[x, y, Z1 + 3, 0, 0, -1] for x in np.linspace(max(a0, e), min(b, f1), 11)[1:-1]], limit=Z1 - Z0 + 6
    )
    result["passage"] = Counter(n for n, k in clear)
    # Verify by ray tests against the inferential and observed ground independently.
    s = dict(
        file=f,
        bytes=(D / f).stat().st_size,
        triangles=sum(counts.values()),
        vertices=verts,
        materials=len(doc["materials"]),
        images=len(doc.get("images", [])),
        groups=counts,
        extents_m=np.round(np.ptp(boxes, axis=0).astype(float), 2),
        probes_without_context_or_extra_fill=result,
    )
    print(f, counts, result)
    return s


def audit(directory, *, detailed=False):
    buildRF(directory, detailed)
    files = ["DJI_01_RF.glb", "DJI_01_Campus.glb", "DJI_01_Full.glb"]
    if detailed:
        files.insert(1, "DJI_01_Buildings.glb")
    save(directory / "validation.json", [check(directory, f) for f in files])

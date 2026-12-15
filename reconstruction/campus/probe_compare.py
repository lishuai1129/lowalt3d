"""Reproduce the paired diagnostic in the DJI_01 technical experiment plan.
Run with python -m reconstruction.campus.probe_compare. Reads existing GLBs only.
No survey reference: all targets come from the automatic model, not independent labels.
"""

import collections
import csv
import hashlib
import json

import numpy as np
import open3d as o3d

from ..paths import CAMPUS

HERE = CAMPUS / "技术实验方案"
from ..common.base import Z0, Z1, A, Asset, B, O, model, prev, read

D = CAMPUS
from collections import Counter

record = read(prev / "analysis.json")["derived"]
rows = []


def add(name, desired, x, y, z, dz, dist):
    rows.append(
        dict(
            probe_id="D%03d" % (len(rows) + 1),
            group=name,
            design_target=desired,
            ox_m=x,
            oy_m=y,
            oz_m=z,
            dx=0,
            dy=0,
            dz=dz,
            max_m=dist,
        )
    )


for name in ["front", "rear"]:
    block = record["facades"][name]
    grid = block["grid"]
    sg = block["info"][-1]
    dep = block["info"][4]
    x = np.array(grid["x"])
    mids = (x[1:] + x[:-1]) / 2
    wins = [
        b
        for e in block["features"]
        for b in e["glass"]
        if e["meta"]["rect"][0] < np.mean(x) < e["meta"]["rect"][1]
    ]
    for u, b, y in zip(x, grid["bottom"], grid["top"]):
        add(name + "_fin", "metal", u, (b + y) / 2, sg * (dep + 3), -sg, 12.0)
    for x0, x1, y0, y1, *other in wins:
        for u in mids:
            if x0 + 0.1 * (x1 - x0) < u < x1 - 0.1 * (x1 - x0):
                add(name + "_window", "glass", u, (y0 + y1) / 2, sg * (dep + 3), -sg, 12.0)
a, b, h, _ = record["facades"]["front"]["opening"]
e, f, j, _ = record["facades"]["rear"]["opening"]
y = (min(h, j) + record["lobby"]) / 2
for x in np.linspace(max(a, e), min(b, f), 11)[1:-1]:
    add("passage", "clear", x, y, Z1 + 3, -1, Z1 - Z0 + 6)
assert len(rows) == 203
rays = np.array([[r[k] for k in ("ox_m", "oy_m", "oz_m", "dx", "dy", "dz")] for r in rows], dtype="f")


def test(file, label):
    asset = Asset(file)
    scene = o3d.t.geometry.RaycastingScene()
    baseline = label == "base"
    if baseline:
        origin = np.array(read(file.with_name("dms_model.json"))["origin_enu_m"])
    classes = {}
    areas = Counter()
    counts = Counter()
    for part, v, n, idx, uv, mat, tx in asset.parts():
        points = ((v @ A + origin - O) @ B).astype("f") if baseline else v.copy()
        k = scene.add_triangles(o3d.core.Tensor(points), o3d.core.Tensor(idx.astype("uint32")))
        tag = mat["name"].split("_")[1]
        classes[k] = tag
        counts[tag] += len(idx)
        if not baseline:
            p = points[idx].astype("d")
            areas[tag] += float(
                np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1).sum() / 2
            )
    ans = scene.cast_rays(o3d.core.Tensor(rays))
    by = collections.defaultdict(Counter)
    matches = Counter()
    medians = collections.defaultdict(list)
    for row, ix, dist in zip(rows, ans["geometry_ids"].numpy(), ans["t_hit"].numpy()):
        cl = classes[ix] if dist < row["max_m"] else "clear"
        row[label + "_label"] = cl
        row[label + "_hit_m"] = float(dist) if cl != "clear" else ""
        by[row["group"]][cl] += 1
        if cl == row["design_target"]:
            matches[row["group"]] += 1
        if cl != "clear":
            medians[row["group"]].append(float(dist))
    print(label, dict(by), matches)
    print("median distances", {k: round(float(np.median(t)), 4) for k, t in medians.items()})
    if areas:
        print("RF triangles", counts, sum(counts.values()))
        print(
            "RF area", [(k, round(t, 2), round(t / sum(areas.values()) * 100, 3)) for k, t in areas.items()]
        )
    return dict(
        name=file.name,
        sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
        triangle_counts=counts,
        areas_m2=areas,
        by_group=by,
        medians_m={k: float(np.median(t)) for k, t in medians.items()},
    )


def main():
    res = [test(model(), "base"), test(D / "DJI_01_RF.glb", "rf")]
    HERE.mkdir(parents=True, exist_ok=True)
    with open(HERE / "DJI_01_203条射线对照.csv", "w", encoding="utf-8-sig", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]) + ["ue_label", "ue_hit_m", "notes"])
        w.writeheader()
        for row in rows:
            w.writerow(
                {
                    k: (round(float(v), 7) if isinstance(v, (float, np.floating)) else v)
                    for k, v in row.items()
                }
            )
    (HERE / "work").mkdir(exist_ok=True)
    (HERE / "work/probes.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()

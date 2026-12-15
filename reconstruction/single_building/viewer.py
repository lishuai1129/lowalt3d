import json
from pathlib import Path

import numpy as np

from ..common.viewer import b64, imports_and_license
from ..paths import OUTPUTS
from .atlas import B, O, frame, views, walls
from .scene import D, W, cams, jpg, read, save, shot


def main():
    imports, license_text = imports_and_license()
    # Only the comparison stage reads the previous result.
    prev = OUTPUTS / "DJI_01_Tongding_20261214"
    p = read(prev / "model.json")["coordinate"]
    M = np.eye(4)
    M[:3, :3] = B.T @ p["axes_enu"]
    M[:3, 3] = B.T @ (np.array(p["center_enu"]) - O)
    used = {i for t in read(W / "atlases.json").values() for i in t["views"]}
    l, r, b, f = frame["span"]
    g, t = frame["levels"]
    c = next(
        cams[i]
        for score, i, *z in views(2, 1, l, r, g, t, np.mean([q[2] for q in walls["front"]["planes"]]))
        if i not in used
    )
    print("comparison", c["fn"])
    jpg("ref", shot(c), 98)
    info = dict(
        matrix=M.ravel(),
        eye=c["q"],
        up=-c["rot"][:, 1],
        look=c["rot"][:, 2],
        filename=c["img_name"],
        focus=c["K"],
        w=c["width"],
        h=c["height"],
        bounds=[l, r, b, f, g, t],
        sign=frame["sign_span"],
    )
    save(W / "display.json", info)
    src = (
        Path(__file__)
        .with_name("ui.html")
        .read_text("utf-8-sig")
        .replace("__MAP__", json.dumps({"imports": imports}))
        .replace("__NEW__", b64((D / "DJI_01_Auto.glb").read_bytes()))
        .replace("__OLD__", b64((prev / "DJI_01_Tongding.glb").read_bytes()))
        .replace("__INFO__", (W / "display.json").read_text())
        .replace("__PHOTO__", b64((W / "ref.jpg").read_bytes()))
    )
    (D / "Auto_Compare.html").write_text(
        src + "\n<!-- Third party MIT license\n" + license_text + "\n-->", encoding="utf-8"
    )
    print("Standalone offline viewer", len(src))


if __name__ == "__main__":
    main()

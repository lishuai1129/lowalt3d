import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..common.base import B, O, Pts, cams, geo, read, save
from .base import D, W, pic


def txt(sz, b=False):
    return ImageFont.truetype("C:/Windows/Fonts/msyh" + ("bd" if b else "") + ".ttc", sz)


def write_manifest():
    assets = read(D / "validation.json")
    wing = read(W / "panels.json")
    stats = {}
    for name, info in wing.items():
        stats[name] = [
            dict(
                panels=len(s["features"]),
                fins=len(s["grid"]["x"]) if s["grid"] else 0,
                window_groups=len([g for a in s["features"] for g in a["glass"]]),
                detected_units=sum(len(a["units"]) for a in s["features"]),
            )
            for s in info["parts"]
        ]
    record = dict(
        dataset="DJI_01",
        input_count=len(cams),
        registered_images=[c["filename"] for c in cams],
        cloud_size=len(Pts()),
        origin_enu_m=O,
        local_to_enu_rotation=B,
        ref_wgs84={k: geo[k] for k in ["ref_lat", "ref_lon", "ref_alt"]},
        base="DJI_01_pgsr_geoprior_20261207/sharp_v3_solid_250w",
        central_tower="DJI_01_AutoStage1/DJI_01_Auto.glb",
        wings=stats,
        terrain=read(W / "terrain_sources.json"),
        canopy_proxy_clusters=len(read(W / "canopies.json")),
        assets=assets,
    )
    save(D / "scene.json", record)
    print(stats)


def main():
    write_manifest()
    img = Image.new("RGB", (1800, 1242), "#102433")
    pen = ImageDraw.Draw(img)
    pen.text((26, 14), "DJI_01    /    校园航拍实景重建", font=txt(32, True), fill="#f7fcff")
    pen.text(
        (1774, 24), "343 张影像     ·     立面分层与道路纹理", anchor="ra", font=txt(21), fill="#8ce5cb"
    )
    v = Image.open(W / "look0.jpg")
    img.paste(v.crop((0, 254, 1800, 918)), (0, 68))
    for j, (i, t) in enumerate(
        [(2, "主楼  /  格栅与窗墙"), (5, "道路  /  斑马线与广场"), (6, "植被  /  林荫停车区")]
    ):
        a = Image.open(W / ("look%d.jpg" % i))
        u = j * 591 + 19
        pen.text((u, 756), t, font=txt(23, True), fill="#eef4f9")
        img.paste(a.crop((140, 0, 1660, 1098)).resize((577, 416), Image.Resampling.LANCZOS), (u, 800))
    img.save(D / "校园全景.jpg", quality=96, subsampling=0)
    pic("sheet", np.array(img)[:, :, ::-1], 832)
    files = [
        "DJI_01_Campus.glb",
        "DJI_01_Full.glb",
        "DJI_01_RF.glb",
        "DJI_01_Viewer.html",
        "校园全景.jpg",
        "说明.md",
        "scene.json",
        "validation.json",
    ]
    with zipfile.ZipFile(D / "DJI_01_场景模型.zip", "w", zipfile.ZIP_STORED, allowZip64=True) as f:
        for fn in files:
            source = D / fn if (D / fn).is_file() else Path(__file__).with_name(fn)
            f.write(source, fn)
        for k in ["0", "1", "2", "3", "4", "5", "6", "7", "8"]:
            f.write(W / ("look" + k + ".jpg"), "views/" + k + ".jpg")
    with zipfile.ZipFile(D / "DJI_01_场景模型.zip") as f:
        assert f.testzip() is None
    print("ZIP checked")


if __name__ == "__main__":
    main()

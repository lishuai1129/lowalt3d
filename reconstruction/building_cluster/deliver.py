import base64
import json
import subprocess
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from ..paths import BUILDING_CLUSTER as D

W = D / "work"


def load(f):
    return json.loads((D / f).read_bytes())


def check_preview():
    subprocess.run(["node", str(Path(__file__).with_name("check_building.cjs"))], check=True, timeout=115)


def font(n, b=False):
    return ImageFont.truetype("C:/Windows/Fonts/msyh" + ("bd" if b else "") + ".ttc", n)


def main():
    check_preview()
    plate = Image.new("RGB", (1940, 1240), "#10212c")
    p = ImageDraw.Draw(plate)
    p.text((22, 16), "DJI_01    两翼与连廊同机位对比", font=font(32, True), fill="white")
    for j, t in enumerate(["原场景", "分层重建后"]):
        p.text((22 + 959 * j, 77), t, font=font(24, True), fill="#8de4d1" if j else "#d1dde5")
    for i, (v, t) in enumerate([(9, "主楼背面与连廊"), (4, "另一侧楼体与入口")]):
        for j, k in enumerate(["before", "after"]):
            a = Image.open(W / (k + str(v) + ".jpg")).convert("RGB")
            plate.paste(a.resize((938, 502), Image.Resampling.LANCZOS), (22 + 959 * j, 121 + i * 553))
        p.text((22, 630 + i * 553), t, font=font(21), fill="#c4d3e0")
    plate.save(D / "两翼与连廊对比.jpg", quality=96, subsampling=0)
    plate.resize((640, 409)).save(W / "compThumb.jpg", quality=94)
    Image.open(W / "standalone.jpg").resize((488, 310)).save(W / "testThumb.jpg", quality=94)
    assets = ["DJI_01_Buildings.glb", "DJI_01_Campus.glb", "DJI_01_Full.glb", "DJI_01_RF.glb"]
    for f in assets:
        r = next(t for t in load("validation.json") if t["file"] == f)
        assert r["bytes"] == (D / f).stat().st_size
    for check in load("wing_tests.json"):
        assert len(check["rays"]) == 278 and all(q["first_hit"][1] == q["expected"] for q in check["rays"])
    for f, h in [("DJI_01_Buildings.glb", "楼群独立预览.html"), ("DJI_01_Full.glb", "DJI_01_Offline.html")]:
        with open(D / f, "rb") as a:
            test = base64.b64encode(a.read(36 * 1024))
        with open(D / h, "rb") as a:
            assert test in a.read(6000000)
    building_faces = next(t["triangles"] for t in load("validation.json") if t["file"] == assets[0])
    (D / "交付说明.md").write_text(
        f"""# DJI_01 楼群分层重建版

    打开“楼群独立预览.html”先看与截图相近的背面连廊。选择“正面全景”“左翼背面”“右翼背面”或侧面按钮查看不同楼体。可隐藏格栅、查看白模或材质分区。左键旋转，滚轮缩放，右键平移，H 隐藏控件。

    - DJI_01_Buildings.glb 单独保留通鼎主楼、两翼和连接结构，{building_faces:,} 个三角面。
    - DJI_01_Campus.glb 包含周边路面、植被、附属楼和多边形屋顶。建议作为日常查看及 UE5 视觉导入版本。
    - DJI_01_Full.glb 保留更远的背景观测，外围有碎片和缺面。用 DJI_01_Viewer.html 打开任选一份 GLB，加载完整范围版后可切换外围。三个视觉文件相互重叠，选择其中之一即可。
    - DJI_01_RF.glb 用于材质与首击联调，未包含附加冠层，未知类与地面需额外映射。标称单位米，Y 向上。各文件共享同一原点。UE 实验中只让射线层阻挡实验通道，检查导入单位、双面碰撞和材质重命名。

    本次沿用主楼、道路、植被和远景。依据两翼各自的深度峰、立面照片及构件检测结果重建两侧窗墙、外格栅、台阶、基座、天井和连廊。更新了礼堂侧折面屋盖和球场侧附属楼。受遮挡的连接、屋顶、台阶、基座、附属楼背面及内院包含推断，部分接缝和贴图可能仍有误差。模型不含完整室内，不能替代测绘。测试射线按已生成构件定点，反映内部一致性，尚未在 UE 内测试，也未标定电磁参数。
    """.replace("\n    ", "\n"),
        encoding="utf8",
    )
    for fn, items in [
        (
            "DJI_01_新版模型包.zip",
            assets
            + [
                "楼群独立预览.html",
                "DJI_01_Viewer.html",
                "两翼与连廊对比.jpg",
                "交付说明.md",
                "validation.json",
                "wing_tests.json",
            ],
        )
    ]:
        with zipfile.ZipFile(D / fn, "w", zipfile.ZIP_STORED) as z:
            for t in items:
                z.write(D / t, t)
            for k, n in [
                (0, "正面全景"),
                (3, "左翼正面"),
                (4, "右翼正面"),
                (7, "背面全景"),
                (9, "连廊近景"),
                (10, "左翼背面"),
                (11, "右翼背面"),
                (12, "屋顶"),
                (13, "礼堂侧"),
                (14, "球场侧"),
            ]:
                z.write(W / f"after{k}.jpg", "效果图/" + n + ".jpg")
        with zipfile.ZipFile(D / fn) as z:
            assert z.testzip() == None
        print("checked", fn, (D / fn).stat().st_size)


if __name__ == "__main__":
    main()

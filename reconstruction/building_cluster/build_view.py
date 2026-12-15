from base64 import b64encode

from ..paths import BUILDING_CLUSTER as D


def main():
    v = (D / "DJI_01_Viewer.html").read_text("utf8")
    v = (
        v.replace("DJI_01 · 楼群精细重建", "通鼎主楼、两翼与连廊")
        .replace("DJI_01　楼群精细重建", "DJI_01　建筑群")
        .replace("343 张航拍影像", "三栋主楼与连廊")
    )
    v = v.replace("#pick{display:none}", "#pick,#green,#fill,#outer{display:none}")
    v = (
        v[: v.index("<footer>")]
        + "<footer>"
        + "".join(
            f'<button data-i="{i}">{n}</button>'
            for i, n in [
                (0, "正面全景"),
                (7, "背面全景"),
                (9, "连廊近景"),
                (10, "左翼背面"),
                (11, "右翼背面"),
                (3, "左翼正面"),
                (4, "右翼正面"),
                (12, "屋顶天井"),
                (15, "左侧山墙"),
                (16, "右侧山墙"),
            ]
        )
        + "</footer>"
        + v[v.index("</footer>") + 9 :]
    )
    floor = (
        "const floor=new T.Mesh(new T.PlaneGeometry(550,550),new T.ShadowMaterial({opacity:.11,color:0x405059}));"
        "floor.rotation.x=-Math.PI/2;floor.receiveShadow=true;floor.position.y=-16.4;scene.add(floor);\n"
    )
    v = v.replace("const poses=", floor + "const poses=").replace(
        "[[163,27,10],[102,-3,-42]]];",
        "[[163,27,10],[102,-3,-42]],[[-123,7,-22],[-79,1,-31]],[[149,7,-12],[99,1,-31]]];",
    )
    v = v.replace("layout();pose(0);window.ready=true", "layout();pose(9);window.ready=true").replace(
        "[[-15,14,-125],[-27,0,-47]]", "[[-21,16,-123],[-29,0,-47]]"
    )
    script = (
        "const val=atob(document.getElementById('asset').textContent);\n"
        "const bytes=new Uint8Array(val.length);for(let i=0;i<val.length;i++)bytes[i]=val.charCodeAt(i);"
        "await openFile(bytes.buffer);\n"
    )
    v = v[: v.index("if(location.protocol===")] + script + v[v.index("}catch(e){console.error(e)") :]
    v = v.replace(
        "</body>",
        '<script type="application/octet-stream" id="asset">'
        + b64encode((D / "DJI_01_Buildings.glb").read_bytes()).decode()
        + "</script></body>",
    )
    (D / "楼群独立预览.html").write_text(v, encoding="utf8")


if __name__ == "__main__":
    main()

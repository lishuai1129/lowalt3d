"""Build the local Three.js viewers from tracked templates and generated GLBs."""

import base64
import json
import os
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from ..paths import OUTPUTS, ROOT


def b64(data):
    return base64.b64encode(data).decode("ascii")


def imports_and_license():
    # Either point at an installed Three.js package or reuse the pre-existing local bundle.
    modules = {
        "three": "build/three.module.js",
        "three/core": "build/three.core.js",
        **{
            "three/addons/" + m: "examples/jsm/" + m
            for m in ("controls/OrbitControls.js", "loaders/GLTFLoader.js", "utils/BufferGeometryUtils.js")
        },
    }
    path = os.environ.get("THREE_DIR")
    candidates = (
        [Path(path).expanduser()]
        if path
        else [
            OUTPUTS / "DJI_002_all582_20261127/pgsr_r4/model/material_tiles/vendor",
            ROOT / "node_modules/three",
        ]
    )
    for vendor in candidates:
        if all((vendor / p).is_file() for p in [*modules.values(), "LICENSE"]):
            break
    else:
        raise FileNotFoundError("Three.js library missing. Set THREE_DIR to the unpacked package root.")

    def embed(name):
        js = (vendor / name).read_text(encoding="utf-8")
        js = js.replace("./three.core.js", "three/core").replace(
            "../utils/BufferGeometryUtils.js", "three/addons/utils/BufferGeometryUtils.js"
        )
        return "data:text/javascript;base64," + b64(js.encode())

    return {key: embed(mod) for key, mod in modules.items()}, (vendor / "LICENSE").read_text("utf8")


def build_viewer(template, output, offline=False):
    modules, license_text = imports_and_license()
    src = template.read_text("utf-8-sig").replace("__MAP__", json.dumps({"imports": modules}))
    html = src + "\n<!-- Third party license\n" + license_text + "\n-->"
    output.mkdir(parents=True, exist_ok=True)
    (output / "DJI_01_Viewer.html").write_text(html, encoding="utf8")
    if not offline:
        return
    # Avoid buffering the entire scene in Python while encoding the standalone page.
    script = """let a64=document.querySelector('#sceneData').textContent.trim();
const dest=new Uint8Array(a64.length*3/4);let n=0;
for(let start=0;start<a64.length;start+=2097152){const chunk=atob(a64.slice(start,start+2097152));for(let i=0;i<chunk.length;i++)dest[n++]=chunk.charCodeAt(i);}
document.getElementById('sceneData').remove();a64=null;
await openFile(dest.buffer.byteLength===n?dest.buffer:dest.buffer.slice(0,n));
"""
    html = (
        html[: html.index("if(location.protocol===")]
        + script
        + html[html.index("}catch(e){console.error(e)") :]
    )
    a, b = html.split("</body>")
    with (
        (output / "DJI_01_Full.glb").open("rb") as source,
        (output / "DJI_01_Offline.html").open("wb") as fp,
    ):
        fp.write((a + '<script id="sceneData" type="application/octet-stream">').encode())
        while buf := source.read(3 * 1024**2):
            fp.write(base64.b64encode(buf))
        fp.write(("</script></body>" + b).encode())
    print("Offline viewer ready")


def serve(template, output):
    build_viewer(template, output)

    class Handler(SimpleHTTPRequestHandler):
        extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".glb": "model/gltf-binary"}

        def translate_path(self, p):
            name = unquote(urlsplit(p).path).lstrip("/") or "DJI_01_Viewer.html"
            return str(
                output
                / (
                    name
                    if name in ["DJI_01_Viewer.html", "DJI_01_Campus.glb", "DJI_01_Full.glb"]
                    else "missing"
                )
            )

        def end_headers(self):
            self.send_header("Cache-Control", "no-store")
            super().end_headers()

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as srv:
        url = f"http://127.0.0.1:{srv.server_port}/"
        (output / "work").mkdir(exist_ok=True)
        (output / "work/serve.log").write_text(url + "\n", encoding="utf-8")
        print(url, flush=True)
        srv.serve_forever()

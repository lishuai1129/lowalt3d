from PIL import Image

from ..common.detector import detect
from .features import filter_rects
from .scene import W, read, save


def main():
    z = read(W / "plinth.json")
    for k in ["front", "rear"]:
        m = z[k]
        im = Image.open(W / ("lower_" + k + ".jpg"))
        w, h = im.size
        det = []
        for l in range(0, w - h, h * 2):
            tmp = im.crop((l, 0, min(w, l + h * 3), h))
            boxes = detect(tmp, "window.")
            for a, y, b, Y, sc in boxes:
                if (
                    (b - a) < h * 0.10
                    or (b - a) > h
                    or Y - y < h * 0.08
                    or Y - y > h * 0.65
                    or y < h * 0.2
                    or sc < 0.40
                ):
                    continue
                det.append([a + l, y, b + l, Y, sc])
        panes = filter_rects(det, dict(rect=m["rect"], w=w, h=h), "window")
        m["panes"] = [a[:4] for a in panes if a[3] < m["rect"][3]]
        print(k, m["panes"])
    save(W / "lower.json", z)


if __name__ == "__main__":
    main()

from PIL import Image

from ..common.base import read, save
from ..common.detector import detect
from .base import W


def main():
    db = read(W / "bays.json")
    for name, m in db.items():
        for side in ("front", "back", "end"):
            f = m[side]
            f["extracted"] = []
            for q in f["surfaces"] + ([f["lower"]] if "lower" in f else []):
                k = q["name"]
                a, b, l, h = q["rect"]
                im = Image.open(W / (k + ".jpg"))
                w, v = im.size
                out = {}
                for kind, prompt in [("win", "window."), ("ac", "air conditioner outdoor unit.")]:
                    boxes = []
                    if kind == "ac" and (not q.get("screen") or w < 100):
                        continue
                    if min(im.size) > 105:
                        for start in (
                            [None] + list(range(0, max(w - v // 2, 1), round(v * 1.02)))
                            if w > v * 1.5
                            else [None]
                        ):
                            sub = (
                                im
                                if start is None
                                else im.crop((start, 0, min(w, start + round(v * 1.49)), v))
                            )
                            if sub.width < 96:
                                continue
                            pred = detect(sub, prompt)
                            if start is not None:
                                pred[:, [0, 2]] += start
                            boxes.extend(pred.tolist())
                    out[kind] = boxes
                f["extracted"].append(out)
                print(k, [(name, sum(1 for v in obj if v[-1] > 0.43)) for name, obj in out.items()])
        save(W / "detections.json", db)


if __name__ == "__main__":
    main()

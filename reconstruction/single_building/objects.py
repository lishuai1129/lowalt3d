import cv2
import numpy as np
from PIL import Image

from ..common.detector import detect
from .scene import W, read, save, thumb


def main():
    db = read(W / "atlases.json")
    data = {}
    for key, a in db.items():
        if not a or key == "legend":
            continue
        pil = Image.open(W / (key + ".jpg"))
        w, h = pil.size
        im = np.array(pil)[:, :, ::-1].copy()
        result = {}
        for label, prompt, col in [
            ("window", "window.", (245, 30, 20)),
            ("unit", "outdoor air conditioner unit.", (40, 0, 230)),
        ]:
            raw = detect(pil, prompt)
            result[label] = raw.tolist()
            for l, t, r, b, s in raw:
                if s > 0.28:
                    cv2.rectangle(im, (round(l), round(t)), (round(r), round(b)), col, 4)
            print(key, label, len(raw), max(raw[:, -1], default=0))
        thumb("det_" + key, im, 600)
        data[key] = result
        save(W / "objects.json", data)


if __name__ == "__main__":
    main()

import sys

import numpy as np

from ..paths import OCR_PACKAGES
from .scene import W, cams, save, shot

if OCR_PACKAGES.is_dir():
    sys.path.insert(0, str(OCR_PACKAGES))
from difflib import SequenceMatcher

from rapidocr_onnxruntime import RapidOCR

target = sys.argv[1] if len(sys.argv) > 1 else "通鼎实验大楼"
engine = RapidOCR(
    intra_op_num_threads=3,
    inter_op_num_threads=1,
    det_limit_side_len=1900,
    det_limit_type="max",
    det_box_thresh=0.27,
    text_score=0.24,
)


def runall():
    hits = []
    for i, c in enumerate(cams):
        # Avoid nadir views only when they cannot contain a vertically mounted sign.
        if abs(c["r"][2, 2]) > 0.96:
            continue
        im = shot(c)
        result, _ = engine(im, use_cls=False)
        if result:
            for bbox, name, conf in result:
                name = name.replace(" ", "")
                sim = SequenceMatcher(None, target, name).ratio()
                if sim >= 0.58 and len(name) >= len(target) * 0.60:
                    xy = np.array(bbox)
                    print(i, name, round(conf, 3), np.int32(xy.mean(0)))
                    hits.append(
                        dict(
                            index=i,
                            file=c["fn"],
                            name=name,
                            score=float(sim * conf),
                            bbox=[*xy.min(0), *xy.max(0)],
                            quad=xy,
                            sim=sim,
                        )
                    )
        if i % 15 == 0:
            print("scan", i)
            save(W / "text.json", hits)
    save(W / "text.json", hits)


if __name__ == "__main__":
    runall()

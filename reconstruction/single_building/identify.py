import sys

import cv2
import numpy as np

from ..paths import OCR_PACKAGES
from .scene import W, cams, save, shot

if OCR_PACKAGES.is_dir():
    sys.path.insert(0, str(OCR_PACKAGES))
from difflib import SequenceMatcher

from rapidocr_onnxruntime import RapidOCR

target = sys.argv[1] if len(sys.argv) > 1 else "通鼎实验大楼"
engine = RapidOCR(
    intra_op_num_threads=4,
    inter_op_num_threads=1,
    det_limit_side_len=1600,
    det_limit_type="max",
    det_box_thresh=0.34,
    text_score=0.2,
)


def scan():
    hits = []
    log = []
    # Prioritise horizontal sign candidates. Read every registered photo; no camera list.
    for i, c in enumerate(cams):
        im = shot(c)
        B, G, R = cv2.split(im)
        M = ((cv2.subtract(R, G) > 13) & (cv2.subtract(R, B) > 5) & (R > 110)).astype(np.uint8)
        candidates = []
        for size in [9, 19, 39]:
            d = cv2.dilate(M, cv2.getStructuringElement(cv2.MORPH_RECT, (size, int(size * 0.35))))
            for con in cv2.findContours(d, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                x, y, w, h = cv2.boundingRect(con)
                l = x + size // 2
                r = x + w - size // 2
                if h < 10 or w < 70 or not 3 < w / h < 14 or h > im.shape[0] * 0.2:
                    continue
                m = M[y : y + h, l:r]
                if m.mean() < 0.064 or m.mean() > 0.52 or (m.any(axis=0)).mean() < 0.50:
                    continue
                score = w * (1 - abs(1 - w / h / len(target)) * 0.6) * m.mean() ** 0.5
                candidates.append((score, l, r, y, y + h))
        candidates.sort(reverse=True)
        used = []
        result = []
        for sc, l, r, y, t in candidates:
            if any(abs(a - l) + abs(b - y) < (r - l) * 0.2 for a, b in used):
                continue
            if len(used) >= 6:
                break
            used.append((l, y))
            pad = round((t - y) * 0.12)
            a = max(0, y - pad)
            b = min(im.shape[0], t + pad)
            j = max(0, l - pad)
            k = min(im.shape[1], r + pad)
            crops = [im[a:b, j:k], cv2.cvtColor((1 - M[a:b, j:k]) * 255, cv2.COLOR_GRAY2BGR)]
            for crop in crops:
                words, tm = engine(crop, use_det=False, use_cls=False)
                if not words:
                    continue
                name, conf = words[0][:2]
                name = name.replace(" ", "")
                sim = SequenceMatcher(None, target, name).ratio()
                if sim > 0.22:
                    log.append([i, name, float(conf), [l, y, r, t]])
                if sim >= 0.60 and len(name) >= len(target) * 0.55:
                    result.append((sim * float(conf), name, [l, y, r, t]))
                    break
        if result:
            best = max(result)
            hits.append(dict(index=i, file=c["fn"], name=best[1], score=best[0], bbox=best[2]))
            print(i, best)
        if i % 30 == 0:
            print("scanned", i)
            save(W / "candidates.json", log)
    save(W / "candidates.json", log)
    save(W / "hits.json", hits)
    print("matched", len(hits))


if __name__ == "__main__":
    scan()

import cv2
import numpy as np

from ..common.base import G, read, save
from ..common.peaks import modes
from ..common.photos import ortho, views
from .base import W, pic
from .textures import plan_cams


def compute():
    plan_cams()
    data = read(W / "extras.json")
    hall = data["hall"]
    pic0 = cv2.imread(str(W / "hall_lid.jpg"))
    H, W0 = pic0.shape[:2]
    a, b, c, d = hall["roof"]["rect"]
    src = np.uint8((cv2.cvtColor(pic0, cv2.COLOR_BGR2GRAY) > 160)) * 255
    src = cv2.morphologyEx(src, cv2.MORPH_OPEN, np.ones((5, 5), "uint8"))
    mask = cv2.morphologyEx(src, cv2.MORPH_CLOSE, np.ones((9, 9), "uint8"))
    cnt = max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
    p = cv2.approxPolyDP(cv2.convexHull(cnt), 0.004 * cv2.arcLength(cnt, True), True).reshape(-1, 2)
    xy = np.c_[a + p[:, 0] * (b - a) / W0, d - p[:, 1] * (d - c) / H]
    pts = np.load(W / "hall.npy")
    x, y, z = pts.T
    from scipy.spatial import cKDTree

    known = (y > np.percentile(y, 37)) & (z > c) & (z < d)
    support = pts[known]
    tree = cKDTree(support[:, [0, 2]])

    def height(u):
        dd, ii = tree.query(u, k=28)
        return np.median(support[ii, 1], axis=1)

    v = height(xy)
    print("outline", np.round(np.c_[xy, v], 2))
    hall["poly"] = xy
    hall["eaves"] = v
    yy = pts[:, 1]
    ground = modes(yy[yy < np.percentile(yy, 25)], n=3)
    hall["deck"] = float(ground[0])
    # Use perspective rectification on the best oriented camera; no changes to field photos
    m = data["solar"]
    l, r = m["l"], m["r"]
    hi = m["Z"]
    h = m["y"]
    candidates = views(2, 1, l, r, G, h, hi)
    rows = []
    for sc, i, co, mm, fr, _ in candidates[:36]:
        im = ortho(i, 2, 1, l, r, G, h, hi, 216, 220)
        std = im.std()
        K = np.abs(cv2.Sobel(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.CV_32F, 0, 1))
        coherence = np.mean(np.sort(np.mean(K, axis=1))[-24:])
        quality = co**0.6 * fr**3 * (0.3 * std + coherence) * ((im.max(2) > 1).mean() ** 4)
        rows.append((float(quality), i, im))
    rows = sorted(rows, key=lambda u: -np.median(u[2].mean(2)) * np.mean(u[2].mean(2) > 148))
    table = np.zeros((440, 864, 3), "uint8")
    for j, (_, i, im) in enumerate(rows[:8]):
        xx = j % 4 * 216
        yy = j // 4 * 220
        table[yy : yy + 220, xx : xx + 216] = im
        cv2.putText(table, str(i), (xx + 2, yy + 16), 0, 0.5, (0, 255, 255), 1)
    pic("candidates", table)
    img = ortho(rows[0][1], 2, 1, l, r, G, h, hi, 1030, 1050)
    pic("annex_best", img)
    pic("s_annex_best", img, 270)
    data["solar"]["front_view"] = rows[0][1]
    save(W / "annex.json", data)


if __name__ == "__main__":
    compute()

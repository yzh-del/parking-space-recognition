"""
模型3：颜色直方图 + 纹理
  综合HSV直方图熵 + 边缘密度 + 纹理标准差。
  每张图内与中位数比较，高分=有车。
"""

import cv2
import numpy as np
from .base import BaseModel


class HistModel(BaseModel):
    def __init__(self, spots_config="point/point.json"):
        super().__init__(spots_config, name="颜色直方图")

    def analyze(self, image) -> list[dict]:
        img = self._load(image)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        scores = []
        geos = []
        for spot in self.spots:
            roi, mask, x, y, w, h, pts = self._roi(gray, spot)
            roi_hsv = hsv[y:y + h, x:x + w]
            mg = roi[mask > 0]
            if len(mg) < 10:
                scores.append(0)
                geos.append((spot["id"], [x, y, w, h], spot["points"]))
                continue

            # 边缘密度
            e = cv2.Canny(roi, 35, 110)
            edge_den = np.count_nonzero(e[mask > 0]) / len(mg)
            std_v = float(np.std(mg))

            # HSV直方图
            hist_h = cv2.calcHist([roi_hsv], [0], mask, [16], [0, 180])
            hist_s = cv2.calcHist([roi_hsv], [1], mask, [16], [0, 256])
            cv2.normalize(hist_h, hist_h)
            cv2.normalize(hist_s, hist_s)
            h_ent = float(-np.sum(hist_h * np.log(hist_h + 1e-6)))
            s_ent = float(-np.sum(hist_s * np.log(hist_s + 1e-6)))

            score = edge_den * 2.0 + std_v / 40.0 + h_ent * 0.3 + s_ent * 0.2
            scores.append(score)
            geos.append((spot["id"], [x, y, w, h], spot["points"]))

        scores = np.array(scores)
        median_s = np.median(scores)
        mad = np.median(np.abs(scores - median_s)) + 1e-6

        results = []
        for i, (sid, bbox, poly) in enumerate(geos):
            z = (scores[i] - median_s) / mad
            if z > 0.6:
                s, c = "occupied", min(0.85, 0.55 + z * 0.2)
            elif z < -0.4:
                s, c = "empty", min(0.85, 0.55 + abs(z) * 0.2)
            else:
                s, c = "empty", 0.50
            results.append(self._result(sid, s, c, bbox, poly))
        return results

"""
模型2：边缘密度 + 纹理统计
  Canny边缘密度 + Sobel梯度 + 标准差 → 综合分数。
  高分=有车（边缘多/纹理丰富），低分=空位。
  自适应阈值：每个车位的分数与全图中位数比较。
"""

import cv2
import numpy as np
from .base import BaseModel


class EdgeModel(BaseModel):
    def __init__(self, spots_config="point/point.json"):
        super().__init__(spots_config, name="边缘纹理统计")

    def analyze(self, image) -> list[dict]:
        img = self._load(image)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        scores = []
        geos = []
        for spot in self.spots:
            roi, mask, x, y, w, h, pts = self._roi(gray, spot)
            mg = roi[mask > 0]
            if len(mg) < 10:
                scores.append(0)
                geos.append((spot["id"], [x, y, w, h], spot["points"]))
                continue

            # Canny边缘密度
            e = cv2.Canny(roi, 40, 120)
            edge_den = np.count_nonzero(e[mask > 0]) / len(mg)

            # Sobel梯度均值
            gx = cv2.Sobel(roi, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(roi, cv2.CV_32F, 0, 1, ksize=3)
            gm = np.sqrt(gx ** 2 + gy ** 2)
            grad_v = float(gm[mask > 0].mean())

            # 纹理标准差
            std_v = float(np.std(mg))

            # 综合分
            score = edge_den * 2.5 + grad_v / 25.0 * 1.5 + std_v / 40.0 * 1.0
            scores.append(score)
            geos.append((spot["id"], [x, y, w, h], spot["points"]))

        scores = np.array(scores)
        median_s = np.median(scores)
        mad = np.median(np.abs(scores - median_s)) + 1e-6

        results = []
        for i, (sid, bbox, poly) in enumerate(geos):
            z = (scores[i] - median_s) / mad
            if z > 0.8:
                s, c = "occupied", min(0.90, 0.55 + z * 0.2)
            elif z < -0.6:
                s, c = "empty", min(0.90, 0.55 + abs(z) * 0.2)
            else:
                s, c = "empty" if z < 0 else "occupied", 0.50
            results.append(self._result(sid, s, c, bbox, poly))
        return results

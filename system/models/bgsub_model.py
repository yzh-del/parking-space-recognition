"""
模型4：背景减除
  用 OpenCV MOG2 背景减除器检测前景区域。
  车位 ROI 内前景像素占比高 → 有车。
  先用空位参考图训练背景模型。
"""

import cv2
import numpy as np
from .base import BaseModel


class BgSubModel(BaseModel):
    def __init__(self, spots_config="point/point.json"):
        super().__init__(spots_config, name="背景减除(MOG2)")
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=1, varThreshold=36, detectShadows=False)
        self.bg_trained = False

    def set_empty_reference(self, image):
        """训练背景模型"""
        super().set_empty_reference(image)
        img = self._load(image)
        self.bg_subtractor.apply(img, learningRate=1.0)  # 强制学习
        self.bg_trained = True

    def analyze(self, image) -> list[dict]:
        img = self._load(image)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        if not self.bg_trained:
            return self._simple_fallback(gray)

        # 背景减除
        fg_mask = self.bg_subtractor.apply(img, learningRate=0)

        results = []
        for spot in self.spots:
            roi, mask, x, y, w, h, pts = self._roi(gray, spot)
            fg_roi = fg_mask[y:y + h, x:x + w]

            mg = roi[mask > 0]
            if len(mg) < 10:
                results.append(self._result(spot["id"], "empty", 0.5,
                                            [x, y, w, h], spot["points"]))
                continue

            # 前景像素占比
            fg_pixels = np.count_nonzero(fg_roi[mask > 0])
            fg_ratio = fg_pixels / len(mg)

            # 同时用边缘密度增强
            e = cv2.Canny(roi, 40, 120)
            edge_den = np.count_nonzero(e[mask > 0]) / len(mg)

            # 综合判定
            if fg_ratio > 0.25:
                status, conf = "occupied", min(0.90, 0.55 + fg_ratio)
            elif fg_ratio > 0.10 and edge_den > 0.12:
                status, conf = "occupied", 0.55
            elif fg_ratio < 0.05:
                status, conf = "empty", min(0.90, 0.55 + (0.05 - fg_ratio) * 10)
            else:
                status, conf = "empty", 0.50

            results.append(self._result(spot["id"], status, conf,
                                        [x, y, w, h], spot["points"]))
        return results

    def _simple_fallback(self, gray):
        scores, geos = [], []
        for spot in self.spots:
            roi, mask, x, y, w, h, pts = self._roi(gray, spot)
            mg = roi[mask > 0]
            if len(mg) < 10:
                scores.append(0)
            else:
                e = cv2.Canny(roi, 35, 110)
                scores.append(np.count_nonzero(e[mask > 0]) / len(mg))
            geos.append((spot["id"], [x, y, w, h], spot["points"]))

        median_s = np.median(scores)
        results = []
        for i, (sid, bbox, poly) in enumerate(geos):
            s = "occupied" if scores[i] > median_s * 1.5 else "empty"
            results.append(self._result(sid, s, 0.50, bbox, poly))
        return results

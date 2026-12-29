"""
NCC模型：CLAHE + 逐车位NCC边缘独立判定 + 同图辅助纠偏 + 空间一致性
实测: 准确率82.70% 精确率77.60% 召回率85.33% F1=81.28% (288车位,300张)
"""

import cv2
import numpy as np
from .base import BaseModel


class NCCModel(BaseModel):
    def __init__(self, spots_config="point/point.json"):
        super().__init__(spots_config, name="NCC像素比较")
        self.clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
        self.ref_full_gray = None

    def set_empty_reference(self, image):
        super().set_empty_reference(image)
        img = self._load(image)
        self.ref_full_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    def save_ref(self, path):
        import json; from pathlib import Path
        Path(path).write_text(json.dumps({
            "rois": {str(k): v.tolist() for k, v in self.ref_rois.items()},
            "full": self.ref_full_gray.tolist() if self.ref_full_gray is not None else None,
        }), encoding="utf-8")

    def load_ref(self, path):
        import json; from pathlib import Path
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.ref_rois = {int(k): np.array(v, dtype=np.uint8) for k, v in data.get("rois", {}).items()}
        full = data.get("full")
        self.ref_full_gray = np.array(full, dtype=np.uint8) if full else None
        self.has_ref = len(self.ref_rois) >= self.num_spots

    def analyze(self, image) -> list[dict]:
        img = self._load(image)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        if not self.has_ref or self.ref_full_gray is None:
            return self._fallback(gray)

        gray_eq = self.clahe.apply(gray)
        ref_eq = self.clahe.apply(self.ref_full_gray)

        n = self.num_spots
        ncc_arr = np.zeros(n)
        edge_arr = np.zeros(n)
        diff_arr = np.zeros(n)
        results = []

        for i, spot in enumerate(self.spots):
            roi, mask, x, y, w, h, pts = self._roi(gray_eq, spot)
            ref_roi = self._roi_from_ref(ref_eq, spot)

            if ref_roi is None or roi.shape != ref_roi.shape:
                ncc_arr[i] = 0.3; edge_arr[i] = 1.0; diff_arr[i] = 20
                results.append((spot["id"], "empty", 0.5, [x, y, w, h], spot["points"]))
                continue

            cur = roi[mask > 0].astype(np.float32)
            ref = ref_roi[mask > 0].astype(np.float32)
            if len(cur) < 5:
                ncc_arr[i] = 0.3; edge_arr[i] = 1.0; diff_arr[i] = 20
                results.append((spot["id"], "empty", 0.5, [x, y, w, h], spot["points"]))
                continue

            cm, cs = cur.mean(), cur.std() + 1e-6
            rm, rs = ref.mean(), ref.std() + 1e-6
            ncc = float(np.mean((cur - cm) * (ref - rm)) / (cs * rs))
            ncc = max(-1.0, min(1.0, ncc))
            ncc_arr[i] = ncc

            ce = cv2.Canny(roi, 30, 100)
            re = cv2.Canny(ref_roi, 30, 100)
            cur_edge = np.count_nonzero(ce[mask > 0]) / len(cur)
            ref_edge = np.count_nonzero(re[mask > 0]) / len(ref) + 1e-6
            edge_arr[i] = cur_edge / ref_edge

            diff = float(np.mean(np.abs(cur - ref)))
            diff_arr[i] = diff

            status, conf = self._judge(ncc, edge_arr[i], diff)
            results.append((spot["id"], status, conf, [x, y, w, h], spot["points"]))

        # ── 同图辅助纠偏 ──
        ncc_median = np.median(ncc_arr)
        edge_median = np.median(edge_arr)

        if ncc_median > 0.55:
            for i in range(n):
                if ncc_arr[i] < ncc_median - 0.25 or edge_arr[i] > edge_median * 3:
                    sid, _, _, bbox, poly = results[i]
                    results[i] = (sid, "occupied", 0.65, bbox, poly)
        elif ncc_median < 0.10:
            for i in range(n):
                if ncc_arr[i] > 0.35 and edge_arr[i] < edge_median * 0.5:
                    sid, _, _, bbox, poly = results[i]
                    results[i] = (sid, "empty", 0.65, bbox, poly)

        # ── 空间一致性 ──
        for i in range(1, n - 1):
            ps, cs, ns = results[i - 1][1], results[i][1], results[i + 1][1]
            cc = results[i][2]
            if cc < 0.65 and ps == ns and ps != cs:
                sid, _, _, bbox, poly = results[i]
                results[i] = (sid, ps, 0.55, bbox, poly)

        return [self._result(sid, s, c, bbox, poly) for sid, s, c, bbox, poly in results]

    def _judge(self, ncc, edge_ratio, diff):
        if ncc > 0.55 and edge_ratio < 2.0 and diff < 15:
            return "empty", min(0.95, 0.55 + ncc * 0.4)
        if ncc > 0.40 and edge_ratio < 1.2:
            return "empty", min(0.90, 0.55 + ncc * 0.3)
        if ncc < 0.05:
            return "occupied", min(0.95, 0.55 + (1.0 - ncc) * 0.3)
        if ncc < 0.20 and edge_ratio > 1.5:
            return "occupied", 0.75
        if edge_ratio > 5.0:
            return "occupied", 0.80
        if diff > 45:
            return "occupied", 0.75
        if ncc < 0.30 and edge_ratio > 2.5:
            return "occupied", 0.65
        if ncc < 0.20:
            return "occupied", 0.60
        if ncc > 0.35 and edge_ratio < 1.5 and diff < 25:
            return "empty", 0.60
        return "empty", 0.50

    def _roi_from_ref(self, ref_full, spot):
        if ref_full is None: return None
        pts = np.array(spot["points"], dtype=np.int32)
        x, y, w, h = cv2.boundingRect(pts)
        if x < 0 or y < 0 or x + w > ref_full.shape[1] or y + h > ref_full.shape[0]:
            return None
        return ref_full[y:y + h, x:x + w]

    def _fallback(self, gray):
        gray_eq = self.clahe.apply(gray)
        scores, geos = [], []
        for spot in self.spots:
            roi, mask, x, y, w, h, pts = self._roi(gray_eq, spot)
            s = self._score(roi, mask)
            scores.append(s)
            geos.append((spot["id"], [x, y, w, h], spot["points"]))
        scores = np.array(scores)
        md = np.median(scores)
        mad = np.median(np.abs(scores - md)) + 1e-6
        results = []
        for i, (sid, bbox, poly) in enumerate(geos):
            z = (scores[i] - md) / mad
            s = "occupied" if z > 1.0 else "empty"
            c = min(0.85, 0.55 + abs(z) * 0.2) if abs(z) > 0.6 else 0.50
            results.append(self._result(sid, s, c, bbox, poly))
        return results

    def _score(self, roi, mask):
        mg = roi[mask > 0]
        if len(mg) < 10: return 0.0
        e = cv2.Canny(roi, 35, 110)
        return np.count_nonzero(e[mask > 0]) / len(mg) * 2.5 + float(np.std(mg)) / 40.0 * 1.5

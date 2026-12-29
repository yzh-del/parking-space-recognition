"""模型基类 —— 统一接口"""

import cv2, json, numpy as np
from pathlib import Path
from abc import ABC, abstractmethod


class BaseModel(ABC):
    """所有车位识别模型的基类"""

    def __init__(self, spots_config: str | Path = "point/point.json", name: str = "base"):
        config_path = Path(spots_config)
        data = json.loads(config_path.read_text(encoding="utf-8"))
        self.spots = data["spots"]
        self.num_spots = len(self.spots)
        self.name = name

        # 空位参考
        self.ref_rois: dict[int, np.ndarray] = {}
        self.has_ref = False

    @abstractmethod
    def analyze(self, image) -> list[dict]:
        """返回 [{id, status, confidence}, ...]"""
        ...

    def _load(self, image):
        if isinstance(image, (str, Path)):
            img = cv2.imread(str(image))
            if img is None:
                raise FileNotFoundError(f"无法读取: {image}")
            return img
        return image.copy()

    def _roi(self, gray, spot):
        pts = np.array(spot["points"], dtype=np.int32)
        x, y, w, h = cv2.boundingRect(pts)
        roi = gray[y:y + h, x:x + w]
        mask = self._mask(pts, x, y, roi.shape)
        return roi, mask, x, y, w, h, pts

    def _mask(self, points, bx, by, shape):
        p = points.copy()
        p[:, 0] -= bx
        p[:, 1] -= by
        m = np.zeros(shape, dtype=np.uint8)
        cv2.fillPoly(m, [p], 255)
        return m

    def _result(self, spot_id, status, confidence, bbox, polygon):
        return {"id": spot_id, "status": status,
                "confidence": round(confidence, 3),
                "bbox": bbox, "polygon": polygon}

    def get_summary(self, results: list[dict]) -> dict:
        total = len(results)
        empty = sum(1 for r in results if r["status"] == "empty")
        occupied = sum(1 for r in results if r["status"] == "occupied")
        return {
            "total": total, "empty": empty, "occupied": occupied,
            "uncertain": total - empty - occupied,
            "occupancy_rate": round(occupied / total, 3) if total > 0 else 0,
        }

    # ====== 参考管理 ======
    def set_empty_reference(self, image):
        img = self._load(image)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        self.ref_rois.clear()
        for spot in self.spots:
            roi, _, _, _, _, _, _ = self._roi(gray, spot)
            self.ref_rois[spot["id"]] = roi.copy()
        self.has_ref = True

    def save_ref(self, path):
        data = {str(k): v.tolist() for k, v in self.ref_rois.items()}
        Path(path).write_text(json.dumps(data), encoding="utf-8")

    def load_ref(self, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.ref_rois = {int(k): np.array(v, dtype=np.uint8) for k, v in data.items()}
        self.has_ref = len(self.ref_rois) >= self.num_spots

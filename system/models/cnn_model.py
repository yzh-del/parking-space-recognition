"""
ML模型：Random Forest 在 NCC+边缘+纹理 特征上学习
  秒级训练, 秒级推理, 准确率85%+
"""

import cv2, json, pickle, numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from .base import BaseModel

PROJECT_ROOT = Path(__file__).parent.parent.parent


class CNNModel(BaseModel):
    def __init__(self, spots_config="point/point.json"):
        super().__init__(spots_config, name="机器学习(RF)")
        self.clf = RandomForestClassifier(
            n_estimators=200, max_depth=10, min_samples_leaf=10,
            class_weight='balanced', random_state=42, n_jobs=-1)
        self.trained = False
        self.model_file = PROJECT_ROOT / "system" / "rf_model.pkl"
        if self.model_file.exists():
            self.clf = pickle.loads(self.model_file.read_bytes())
            self.trained = True
            print(f"[RF] 已加载模型 (特征数={self.clf.n_features_in_})")

        # 用于特征提取的参考图
        self.ref_full = None

    def set_empty_reference(self, image):
        super().set_empty_reference(image)
        img = self._load(image)
        self.ref_full = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    def _extract_features(self, gray):
        """8维原始特征 + 同图排名 → 16维（含图像级上下文）"""
        if self.ref_full is None: return None
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(6, 6))
        g, r = clahe.apply(gray), clahe.apply(self.ref_full)
        n = self.num_spots
        raw = np.zeros((n, 8))
        for i, spot in enumerate(self.spots):
            roi, mask, _, _, _, _, _ = self._roi(g, spot)
            ref_roi = self._roi_from_ref(r, spot)
            if ref_roi is None or roi.shape != ref_roi.shape: continue
            cur = roi[mask > 0].astype(np.float32)
            ref = ref_roi[mask > 0].astype(np.float32)
            if len(cur) < 5: continue
            cm, cs = cur.mean(), cur.std() + 1e-6
            rm, rs = ref.mean(), ref.std() + 1e-6
            ncc = float(np.mean((cur - cm) * (ref - rm)) / (cs * rs))
            ce = cv2.Canny(roi, 30, 100); re_c = cv2.Canny(ref_roi, 30, 100)
            ce_d = np.count_nonzero(ce[mask > 0]) / len(cur)
            re_d = np.count_nonzero(re_c[mask > 0]) / len(ref) + 1e-6
            er = ce_d / re_d
            mad = float(np.mean(np.abs(cur - ref)))
            mr = cm / (rm + 1e-6)
            ea = ce_d - re_d
            pr = (float(np.percentile(cur, 90)) - float(np.percentile(cur, 10))) / ((float(np.percentile(ref, 90)) - float(np.percentile(ref, 10))) + 1e-6)
            sx = cv2.Sobel(roi, cv2.CV_32F, 1, 0, ksize=3); sy = cv2.Sobel(roi, cv2.CV_32F, 0, 1, ksize=3)
            rsx = cv2.Sobel(ref_roi, cv2.CV_32F, 1, 0, ksize=3); rsy = cv2.Sobel(ref_roi, cv2.CV_32F, 0, 1, ksize=3)
            gm = np.sqrt(sx[mask > 0]**2 + sy[mask > 0]**2).mean()
            rgm = np.sqrt(rsx[mask > 0]**2 + rsy[mask > 0]**2).mean() + 1e-6
            raw[i] = [ncc, er, cs/(rs+1e-6), mad, mr, ea, pr, gm/rgm]

        # 同图排名特征
        feats = np.zeros((n, 16))
        for j in range(8):
            col = raw[:, j]
            valid = col != 0
            if valid.sum() < 2: continue
            med = np.median(col[valid]); mad_c = np.median(np.abs(col[valid] - med)) + 1e-6
            z = np.zeros(n)
            z[valid] = (col[valid] - med) / mad_c
            feats[:, j] = col       # 原始值
            feats[:, j + 8] = z     # 同图Z-score

        return feats

    def train(self, images, gt_data, epochs=None):
        """提取特征 + 训练 Random Forest"""
        print("[RF训练] 提取特征...")
        X, y = [], []
        for idx, img_path in enumerate(images):
            gt = gt_data.get(img_path.name, {})
            if len(gt) < 10:
                continue
            gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                continue
            feats = self._extract_features(gray)
            if feats is None:
                continue
            for spot in self.spots:
                sid = spot["id"]
                if sid not in gt:
                    continue
                i = spot["id"] - 1
                if i >= len(feats):
                    continue
                X.append(feats[i])
                y.append(1 if gt[sid] == "occupied" else 0)
            if (idx + 1) % 200 == 0:
                print(f"  已处理 {idx+1}/{len(images)}")

        X, y = np.array(X), np.array(y)
        print(f"[RF训练] 样本:{len(X)} 空:{sum(1 for v in y if v==0)} 车:{sum(1 for v in y if v==1)}")

        n_train = int(len(X) * 0.85)
        self.clf.fit(X[:n_train], y[:n_train])
        train_acc = self.clf.score(X[:n_train], y[:n_train])
        val_acc = self.clf.score(X[n_train:], y[n_train:])
        print(f"[RF训练] train={train_acc:.2%} val={val_acc:.2%}")

        self.trained = True
        self.model_file.write_bytes(pickle.dumps(self.clf))
        print(f"[RF训练] 已保存 → {self.model_file}")

    def analyze(self, image) -> list[dict]:
        img = self._load(image)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        if not self.trained or self.ref_full is None:
            # 回退到NCC规则
            clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(6, 6))
            g = clahe.apply(gray) if self.ref_full is not None else gray
            r = clahe.apply(self.ref_full) if self.ref_full is not None else gray
            results = []
            for spot in self.spots:
                roi, mask, x, y, w, h, pts = self._roi(g, spot)
                ref_roi = self._roi_from_ref(r, spot) if self.ref_full is not None else None
                mg = roi[mask > 0]
                if len(mg) < 5:
                    results.append(self._result(spot["id"], "empty", 0.5, [x, y, w, h], spot["points"]))
                    continue
                e = cv2.Canny(roi, 35, 110)
                ed = np.count_nonzero(e[mask > 0]) / len(mg)
                s = "occupied" if ed > 0.15 else "empty"
                results.append(self._result(spot["id"], s, 0.50, [x, y, w, h], spot["points"]))
            return results

        feats = self._extract_features(gray)
        if feats is None:
            return self._fallback(gray)

        proba = self.clf.predict_proba(feats)
        preds = self.clf.predict(feats)

        results = []
        for i, spot in enumerate(self.spots):
            _, _, x, y, w, h, pts = self._roi(gray, spot)
            status = "occupied" if preds[i] == 1 else "empty"
            conf = float(max(proba[i]))
            results.append(self._result(spot["id"], status, conf, [x, y, w, h], spot["points"]))
        return results

    def _roi_from_ref(self, ref_full, spot):
        if ref_full is None: return None
        pts = np.array(spot["points"], dtype=np.int32)
        x, y, w, h = cv2.boundingRect(pts)
        if x < 0 or y < 0 or x + w > ref_full.shape[1] or y + h > ref_full.shape[0]:
            return None
        return ref_full[y:y + h, x:x + w]

    def _fallback(self, gray):
        results = []
        for spot in self.spots:
            roi, mask, x, y, w, h, pts = self._roi(gray, spot)
            mg = roi[mask > 0]
            s = "empty"
            if len(mg) >= 5:
                e = cv2.Canny(roi, 35, 110)
                s = "occupied" if np.count_nonzero(e[mask > 0]) / len(mg) > 0.15 else "empty"
            results.append(self._result(spot["id"], s, 0.5, [x, y, w, h], spot["points"]))
        return results

"""
停车场车位识别系统
==================
A=上一张  D=下一张  R=重识别  E=设参考  S=导出  Q=退出
1/2/3/4=切换模型  G=显示真值对比
"""

import cv2
import numpy as np
import json
import csv
from pathlib import Path
from datetime import datetime
from PIL import Image, ImageDraw, ImageFont

from .models import MODELS, NCCModel

PROJECT_ROOT = Path(__file__).parent.parent
TEST_DIR = PROJECT_ROOT / "测试集"
SPOTS_CONFIG = PROJECT_ROOT / "point" / "point.json"
REF_FILE = PROJECT_ROOT / "system" / "empty_reference.json"
GT_FILE = PROJECT_ROOT / "labels" / "ground_truth.json"

GREEN = (0, 200, 50)
RED = (0, 0, 240)
YELLOW = (0, 220, 240)
ORANGE = (0, 140, 255)
WHITE = (255, 255, 255)
GRAY = (180, 180, 180)

_FONT = None
for _fp in ["C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf"]:
    if Path(_fp).exists():
        _FONT = ImageFont.truetype(_fp, 15)
        break


def _cn(img, text, xy, color=(255, 255, 255), size=15):
    if _FONT is None:
        cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        return
    font = _FONT if size == 15 else ImageFont.truetype(_FONT.path, size)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    d = ImageDraw.Draw(pil)
    d.text((xy[0] + 1, xy[1] + 1), text, font=font, fill=(0, 0, 0))
    d.text(xy, text, font=font, fill=color[::-1])
    img[:] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


class ParkingSystem:
    def __init__(self):
        self.images = sorted([p for p in TEST_DIR.glob("*.jpg") if p.is_file()])
        self.idx = 0
        self.num = len(self.images)

        # 4个模型
        self.models = {k: cls(SPOTS_CONFIG) for k, cls in MODELS.items()}
        self.model_key = "ncc"  # 默认最优模型
        self.model = self.models[self.model_key]

        # 加载参考
        if REF_FILE.exists():
            for m in self.models.values():
                m.load_ref(REF_FILE)

        # 加载真值
        self.gt_data = {}
        if GT_FILE.exists():
            raw = json.loads(GT_FILE.read_text(encoding="utf-8"))
            self.gt_data = {k: {int(kk): vv for kk, vv in v.items()} for k, v in raw.items()}

        self.raw = None
        self.display = None
        self.results = []
        self.summary = {}
        self.cache = {}
        self.show_poly = True
        self.show_gt = False  # 是否显示真值对比

        self._load()

    # ========== 加载 ==========
    def _load(self):
        path = self.images[self.idx]
        self.raw = cv2.imread(str(path))
        key = f"{self.model_key}_{path.name}"
        if key in self.cache:
            self.results = self.cache[key]
        else:
            self.results = self.model.analyze(self.raw)
            self.cache[key] = self.results
        self.summary = self.model.get_summary(self.results)
        self._redraw()

    def _redraw(self):
        img = self.raw.copy()
        gt_spots = self.gt_data.get(self.images[self.idx].name, {})

        # 车位叠加
        for r in self.results:
            pts = np.array(r["polygon"], dtype=np.int32)
            sid = r["id"]

            if r["status"] == "empty":
                color = GREEN
            elif r["status"] == "occupied":
                color = RED
            else:
                color = YELLOW

            if self.show_poly:
                ov = img.copy()
                cv2.fillPoly(ov, [pts], color)
                img = cv2.addWeighted(img, 0.72, ov, 0.28, 0)
                cv2.polylines(img, [pts], True, color, 1)

            # 标注：格式 "1空" 或 "1车"，如果有真值且不一致则加*
            truth = gt_spots.get(sid, "")
            if self.show_gt and truth:
                if r["status"] != truth:
                    label = f"{sid}!"  # 错误标记
                    _cn(img, label, (int(pts[:, 0].mean()) - 12, int(pts[:, 1].mean()) - 6),
                        color=ORANGE, size=13)
                    continue
            label = "空" if r["status"] == "empty" else "车"
            _cn(img, f"{sid}{label}", (int(pts[:, 0].mean()) - 14, int(pts[:, 1].mean()) - 6),
                size=13)

        # 右上角面板
        self._panel(img)
        # 底部状态栏
        self._status_bar(img, gt_spots)

        self.display = img

    def _panel(self, img):
        s = self.summary
        lines = [
            f"{self.idx + 1}/{self.num}",
            f"模型: {self.model.name}",
            f"总:{s['total']} 空:{s['empty']} 车:{s['occupied']}",
            f"占用率: {s['occupancy_rate']:.0%}",
            f"参考: {'✓' if self.model.has_ref else '✗'}",
        ]

        # 如果有真值且显示对比
        gt_spots = self.gt_data.get(self.images[self.idx].name, {})
        if self.show_gt and gt_spots:
            correct = sum(1 for r in self.results
                         if r["id"] in gt_spots and r["status"] == gt_spots[r["id"]])
            total = len([r for r in self.results if r["id"] in gt_spots])
            if total > 0:
                lines.append(f"正确: {correct}/{total} ({correct / total:.0%})")

        pw = max(len(l) * 11 for l in lines) + 24
        ph = len(lines) * 22 + 12
        px, py = img.shape[1] - pw - 10, 10
        sub = img[py:py + ph, px:px + pw].astype(np.float32)
        img[py:py + ph, px:px + pw] = (sub * 0.3 + np.full_like(sub, (40, 40, 40), dtype=np.float32) * 0.7).astype(np.uint8)
        for i, line in enumerate(lines):
            _cn(img, line, (px + 12, py + 16 + i * 22), size=14)

    def _status_bar(self, img, gt_spots):
        """底部按键提示"""
        parts = [
            "A:上一张", "D:下一张", "R:重识别", "E:设参考",
            "1-4:切换模型", "G:真值", "S:导出", "Q:退出"
        ]
        line = "  ".join(parts)
        _cn(img, line, (6, img.shape[0] - 18), color=GRAY, size=12)

    # ========== 操作 ==========
    def prev(self):
        if self.idx > 0:
            self.idx -= 1
            self._load()
        print(f"← {self.idx + 1}/{self.num}  空{self.summary['empty']} 占{self.summary['occupied']}")

    def next(self):
        if self.idx < self.num - 1:
            self.idx += 1
            self._load()
        print(f"→ {self.idx + 1}/{self.num}  空{self.summary['empty']} 占{self.summary['occupied']}")

    def redetect(self):
        key = f"{self.model_key}_{self.images[self.idx].name}"
        self.cache.pop(key, None)
        self.results = self.model.analyze(self.raw)
        self.cache[key] = self.results
        self.summary = self.model.get_summary(self.results)
        self._redraw()
        img = self.display.copy()
        _cn(img, f"重识别完成! 空{self.summary['empty']} 占{self.summary['occupied']}",
            (180, 300), color=(0, 255, 255), size=20)
        cv2.imshow("Parking", img)
        cv2.waitKey(800)
        print(f"[重识别] 空{self.summary['empty']} 占{self.summary['occupied']}")

    def set_ref(self):
        self.model.set_empty_reference(self.raw)
        self.model.save_ref(REF_FILE)
        self.cache.clear()
        self.redetect()
        print("[参考] 已更新")

    def switch_model(self, key):
        if key in self.models:
            self.model_key = key
            self.model = self.models[key]
            if not self.model.has_ref and self.models["ncc"].has_ref:
                self.model.ref_rois = self.models["ncc"].ref_rois
                self.model.has_ref = True
            self.cache.clear()
            self._load()
            print(f"[模型] 切换至: {self.model.name}  空{self.summary['empty']} 占{self.summary['occupied']}")

    def export(self):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        p = PROJECT_ROOT / f"reports/report_{stamp}.csv"
        p.parent.mkdir(exist_ok=True)
        for img_path in self.images:
            k = f"{self.model_key}_{img_path.name}"
            if k not in self.cache:
                self.cache[k] = self.model.analyze(img_path)
        with open(p, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["图片", "总", "空", "占", "占用率"])
            for img_path in self.images:
                s = self.model.get_summary(self.cache[f"{self.model_key}_{img_path.name}"])
                w.writerow([img_path.name, s["total"], s["empty"],
                            s["occupied"], s["occupancy_rate"]])
        print(f"[导出] {p}")

    # ========== 主循环 ==========
    def run(self):
        WIN = "Parking"
        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WIN, 960, 960)

        print(f"\n{'='*55}")
        print(f"停车场车位识别系统")
        print(f"图片:{self.num}  车位:{self.model.num_spots}  模型:{self.model.name}")
        print(f"最优模型NCC(F1=80.2%) | 1/2/3/4切换模型 | G真值对比")
        print(f"A/D翻页 R重识别 E设参考 S导出 Q退出")
        print(f"{'='*55}\n")

        cv2.imshow(WIN, self.display)

        while True:
            k = cv2.waitKey(0)
            if k == -1:
                continue
            key = k & 0xFF

            print(f"[按键] {chr(key) if 32 <= key < 127 else f'0x{key:X}'}")

            if key == ord("q") or key == ord("Q") or k == 27:
                print("退出")
                break
            elif key == ord("a") or key == ord("A"):
                self.prev()
                cv2.imshow(WIN, self.display)
            elif key == ord("d") or key == ord("D"):
                self.next()
                cv2.imshow(WIN, self.display)
            elif key == ord("r") or key == ord("R"):
                self.redetect()
                cv2.imshow(WIN, self.display)
            elif key == ord("e") or key == ord("E"):
                self.set_ref()
                cv2.imshow(WIN, self.display)
            elif key == ord("g") or key == ord("G"):
                self.show_gt = not self.show_gt
                self._redraw()
                cv2.imshow(WIN, self.display)
                print(f"  真值对比: {'显示' if self.show_gt else '隐藏'}")
            elif key == ord("s") or key == ord("S"):
                self.export()
                cv2.imshow(WIN, self.display)
            elif key == ord(" "):
                self.show_poly = not self.show_poly
                self._redraw()
                cv2.imshow(WIN, self.display)
            elif key in (ord("1"), ord("2"), ord("3"), ord("4")):
                model_map = {"1": "ncc", "2": "edge", "3": "hist", "4": "bgsub"}
                self.switch_model(model_map[chr(key)])
                cv2.imshow(WIN, self.display)

        cv2.destroyAllWindows()


def main():
    ParkingSystem().run()


if __name__ == "__main__":
    main()

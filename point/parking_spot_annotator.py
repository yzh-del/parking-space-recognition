"""
停车场车位标注工具 - Parking Spot Annotator
============================================
功能：
  - 在固定模板图上用鼠标点击四个角点框选停车位
  - 坐标保存到 JSON，后续所有同视角图片直接复用
  - 支持多车位标注、撤销、删除、平移微调

操作说明：
  鼠标左键点击  - 依次放置车位的四个角点（左上→右上→右下→左下）
  鼠标右键点击  - 平移最近的车位到点击位置
  鼠标滚轮      - 缩放图片（以鼠标为中心）
  按键  N       - 确认当前车位（4个点），开始标注下一个
  按键  Q       - 撤销上一个标注的坐标点
  按键  D       - 删除上一个已确认的车位
  按键  S       - 保存坐标到 JSON
  按键  ESC     - 退出程序
  按键  H       - 显示/隐藏帮助面板
"""

import cv2
import numpy as np
import json
from pathlib import Path

# ===================== 配置 =====================
TEST_DIR = Path(__file__).parent.parent / "测试集"
TEMPLATE_IMAGE = "2012-09-11_15_53_00_jpg.rf.8282544a640a23df05bd245a9210e663.jpg"
OUTPUT_JSON = Path(__file__).parent / "point.json"

# 颜色定义 (BGR)
COLORS = {
    "current_polygon": (0, 255, 0),      # 绿色 - 正在标注的车位
    "saved_polygon": (0, 200, 200),       # 黄色 - 已保存的车位
    "current_point": (0, 0, 255),         # 红色 - 当前最新点
    "placed_point": (255, 0, 0),          # 蓝色 - 已放置的点
}


class ParkingSpotAnnotator:
    def __init__(self, image_path: Path, output_json: Path):
        self.image_path = Path(image_path)
        self.output_json = Path(output_json)

        self.spots: list[dict] = []           # 已确认的车位
        self.current_points: list[tuple] = []  # 当前正在标的 0~4 个点
        self.show_help = True
        self.scale = 1.0
        self.offset = np.array([0, 0], dtype=np.float32)

        self._load_spots()
        self._load_image()

    # ---------- 持久化 ----------
    def _load_spots(self):
        if self.output_json.exists():
            try:
                data = json.loads(self.output_json.read_text(encoding="utf-8"))
                self.spots = data.get("spots", [])
                print(f"[加载] 已有 {len(self.spots)} 个车位")
            except Exception as e:
                print(f"[警告] 加载 JSON 失败: {e}")
                self.spots = []
        else:
            self.spots = []

    def save_spots(self):
        self.output_json.write_text(
            json.dumps({"spots": self.spots}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"[保存] {len(self.spots)} 个车位 → {self.output_json}")

    # ---------- 图像 ----------
    def _load_image(self):
        self.raw_img = cv2.imread(str(self.image_path))
        if self.raw_img is None:
            raise FileNotFoundError(f"无法读取图片: {self.image_path}")
        self._rebuild_display()

    def _rebuild_display(self):
        h, w = self.raw_img.shape[:2]
        new_w = int(w * self.scale)
        new_h = int(h * self.scale)
        resized = cv2.resize(self.raw_img, (new_w, new_h))

        M = np.float32([[1, 0, self.offset[0]], [0, 1, self.offset[1]]])
        self.display_img = cv2.warpAffine(
            resized, M, (new_w, new_h), borderValue=(128, 128, 128)
        )
        self._draw_all()

    def _img_to_original(self, pt: tuple) -> tuple:
        x = (pt[0] - self.offset[0]) / self.scale
        y = (pt[1] - self.offset[1]) / self.scale
        return (int(round(x)), int(round(y)))

    def _original_to_display(self, pt: tuple) -> tuple:
        x = pt[0] * self.scale + self.offset[0]
        y = pt[1] * self.scale + self.offset[1]
        return (int(round(x)), int(round(y)))

    # ---------- 绘制 ----------
    def _draw_all(self):
        # 已保存的车位
        for i, spot in enumerate(self.spots):
            pts = spot["points"]
            self._draw_polygon(pts, COLORS["saved_polygon"], thickness=1)

        # 正在标的车位（线段 + 点）
        if len(self.current_points) >= 2:
            self._draw_polygon(self.current_points, COLORS["current_polygon"], thickness=1)
        for i, pt in enumerate(self.current_points):
            color = COLORS["current_point"] if i == len(self.current_points) - 1 else COLORS["placed_point"]
            self._draw_point(pt, color)

        self._draw_status()

        if self.show_help:
            self._draw_help()

    def _draw_polygon(self, pts, color, thickness=1):
        dps = [self._original_to_display(p) for p in pts]
        for i in range(len(dps)):
            cv2.line(self.display_img, dps[i], dps[(i + 1) % len(dps)], color, thickness)

    def _draw_point(self, pt, color, radius=3):
        dp = self._original_to_display(pt)
        cv2.circle(self.display_img, dp, radius + 1, (255, 255, 255), -1)  # 白边
        cv2.circle(self.display_img, dp, radius, color, -1)

    def _draw_spot_label(self, pts, idx):
        cx = int(sum(p[0] for p in pts) / len(pts))
        cy = int(sum(p[1] for p in pts) / len(pts))
        dp = self._original_to_display((cx, cy))
        cv2.putText(self.display_img, str(idx + 1), dp,
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        cv2.putText(self.display_img, str(idx + 1), dp,
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS["saved_polygon"], 1)

    def _draw_status(self):
        h = self.display_img.shape[0]
        text = (
            f"模板: {self.image_path.name}  |  "
            f"缩放: {self.scale:.1f}x  |  "
            f"已标注: {len(self.spots)} 个车位  |  "
            f"当前点: {len(self.current_points)}/4"
        )
        cv2.rectangle(self.display_img, (0, h - 26), (self.display_img.shape[1], h), (35, 35, 35), -1)
        cv2.putText(self.display_img, text, (8, h - 7),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

    def _draw_help(self):
        lines = [
            "L-click: place corner  |  R-click: move nearest spot  |  Wheel: zoom",
            "N: confirm spot  |  Q: undo point  |  D: delete spot  |  S: save  |  ESC: quit",
        ]
        y0 = 22
        for i, line in enumerate(lines):
            y = y0 + i * 20
            cv2.putText(self.display_img, line, (11, y + 1),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 2)
            cv2.putText(self.display_img, line, (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 220, 220), 1)

    # ---------- 交互 ----------
    def add_point(self, sx: int, sy: int):
        if len(self.current_points) >= 4:
            return
        self.current_points.append(self._img_to_original((sx, sy)))
        self._rebuild_display()

    def commit_spot(self):
        if len(self.current_points) != 4:
            print(f"[提示] 需要 4 个点，当前 {len(self.current_points)} 个")
            return
        self.spots.append({
            "id": len(self.spots) + 1,
            "points": [list(p) for p in self.current_points],
        })
        self.current_points = []
        self._rebuild_display()
        print(f"[确认] 车位 #{len(self.spots)} 已添加")

    def undo_point(self):
        if self.current_points:
            self.current_points.pop()
            self._rebuild_display()

    def reset_current(self):
        if self.current_points:
            self.current_points = []
            self._rebuild_display()

    def delete_last_spot(self):
        if self.spots:
            removed = self.spots.pop()
            self._rebuild_display()
            print(f"[删除] 车位 #{removed['id']} 已移除")

    def move_spot(self, sx: int, sy: int):
        """右键点击：将最近的车位平移到鼠标位置"""
        orig = self._img_to_original((sx, sy))
        target = self._find_nearest_spot(orig)
        if target is None:
            return
        cx = sum(p[0] for p in target["points"]) / 4
        cy = sum(p[1] for p in target["points"]) / 4
        dx, dy = orig[0] - cx, orig[1] - cy
        target["points"] = [
            [p[0] + int(round(dx)), p[1] + int(round(dy))] for p in target["points"]
        ]
        self._rebuild_display()

    def _find_nearest_spot(self, orig_pt: tuple) -> dict | None:
        if not self.spots:
            return None
        best, best_d = None, float("inf")
        for s in self.spots:
            cx = sum(p[0] for p in s["points"]) / 4
            cy = sum(p[1] for p in s["points"]) / 4
            d = (orig_pt[0] - cx) ** 2 + (orig_pt[1] - cy) ** 2
            if d < best_d:
                best_d, best = d, s
        return best

    def zoom(self, sx: int, sy: int, factor: float):
        new_scale = max(0.3, min(5.0, self.scale * factor))
        if new_scale == self.scale:
            return
        orig = self._img_to_original((sx, sy))
        self.scale = new_scale
        self.offset[0] = sx - orig[0] * self.scale
        self.offset[1] = sy - orig[1] * self.scale
        self._rebuild_display()

    # ---------- 主循环 ----------
    def run(self):
        win = "Parking Spot Annotator"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)

        # -------- 鼠标回调 --------
        def on_mouse(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN and not flags & cv2.EVENT_FLAG_RBUTTON:
                self.add_point(x, y)
            elif event == cv2.EVENT_RBUTTONDOWN:
                self.move_spot(x, y)
            elif event == cv2.EVENT_MOUSEWHEEL:
                self.zoom(x, y, 1.1 if flags > 0 else 0.9)

        cv2.setMouseCallback(win, on_mouse)

        print(f"\n{'='*50}")
        print("停车场车位标注工具")
        print(f"模板图: {self.image_path.name}")
        print("⚠ 请确保 OpenCV 窗口在最前（点击标题栏），否则按键不会生效！")
        print("左键标注 | N 确认车位 | Q 撤销上一个点 | S 保存 | ESC 退出")
        print(f"{'='*50}\n")

        while cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) >= 0:
            cv2.imshow(win, self.display_img)

            # waitKeyEx: Windows 下对非英文键盘更友好
            raw = cv2.waitKeyEx(50)  # 50ms 足够捕获且不卡
            if raw == -1:
                continue

            key = raw & 0xFF

            if key == 27:                          # ESC
                print("ESC → 退出")
                self.save_spots()
                break
            elif key == ord("n") or key == ord("N"):  # N
                print("N → 确认车位")
                self.commit_spot()
            elif key == ord("q") or key == ord("Q"):  # Q
                print("Q → 撤销上一个点")
                self.undo_point()
            elif key == ord("d") or key == ord("D"):  # D
                print("D → 删除车位")
                self.delete_last_spot()
            elif key == ord("s") or key == ord("S"):  # S
                print("S → 保存")
                self.save_spots()
            elif key == ord("h") or key == ord("H"):  # H
                print("H → 切换帮助")
                self.show_help = not self.show_help
                self._rebuild_display()
            else:
                # 只打印非平凡的按键
                print(f"[调试] 未绑定按键: code={raw} (0x{raw:X})")

        cv2.destroyAllWindows()
        print("退出。")


# ===================== 入口 =====================
if __name__ == "__main__":
    image_path = TEST_DIR / TEMPLATE_IMAGE
    if not image_path.exists():
        raise FileNotFoundError(f"模板图片不存在: {image_path}")
    annotator = ParkingSpotAnnotator(image_path, OUTPUT_JSON)
    annotator.run()

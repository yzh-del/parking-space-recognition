"""
停车场车位识别系统 —— 桌面应用主窗口
====================================
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog
import cv2, numpy as np, json, csv, threading, shutil
from pathlib import Path
from datetime import datetime
from PIL import Image, ImageDraw, ImageFont, ImageTk
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from system.models import MODELS

PROJECT_ROOT = Path(__file__).parent.parent
TEST_DIR = PROJECT_ROOT / "测试集"
SPOTS_DIR = PROJECT_ROOT / "point"
DEFAULT_SPOTS = SPOTS_DIR / "point.json"
SPOTS_CONFIG_FILE = PROJECT_ROOT / "app" / "spots_config.txt"  # 记录当前使用的坐标文件
REF_FILE = PROJECT_ROOT / "system" / "empty_reference.json"
GT_FILE = PROJECT_ROOT / "labels" / "ground_truth.json"

def _load_spots_config() -> Path:
    """加载当前使用的坐标文件路径（持久化记录）"""
    if SPOTS_CONFIG_FILE.exists():
        saved = SPOTS_CONFIG_FILE.read_text().strip()
        p = Path(saved)
        if p.exists():
            return p
    return DEFAULT_SPOTS

def _save_spots_config(path: Path):
    SPOTS_CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    SPOTS_CONFIG_FILE.write_text(str(path))

# ── 配色方案 (暗色主题) ──
C = {
    "bg":        "#1a1a2e",
    "panel":     "#16213e",
    "card":      "#0f3460",
    "accent":    "#e94560",
    "accent2":   "#00b4d8",
    "text":      "#e0e0e0",
    "text_dim":  "#a0a0b0",
    "success":   "#2ecc71",
    "danger":    "#e74c3c",
    "warning":   "#f39c12",
    "btn":       "#1a3a5c",
    "btn_hover": "#234b75",
    "input":     "#1a2a3a",
    "border":    "#2a3a4a",
}

GREEN = (0, 200, 50)   # BGR: 纯绿
RED = (0, 0, 240)       # BGR: 纯红
YELLOW = (0, 220, 240)  # BGR: 黄
WHITE = (255, 255, 255)

_FONT_PATH = None
for _fp in ["C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf"]:
    if Path(_fp).exists():
        _FONT_PATH = _fp
        break


class ParkingApp:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("停车场车位识别系统  v1.0")
        self.root.geometry("1200x780")
        self.root.configure(bg=C["bg"])
        self.root.minsize(950, 600)

        # 设置 ttk 风格
        self._setup_style()

        # ── 数据 ──
        self.images = sorted([p for p in TEST_DIR.glob("*.jpg") if p.is_file()])
        self.idx = 0
        # ★ 启动时弹出坐标文件选择窗口
        self.spots_config = self._startup_select_spots()
        self.models = {k: cls(self.spots_config) for k, cls in MODELS.items()}
        self.model_key = "ncc"
        self.model = self.models[self.model_key]
        if REF_FILE.exists():
            for m in self.models.values():
                try: m.load_ref(REF_FILE)
                except: pass
        self.gt_data = {}
        if GT_FILE.exists():
            raw = json.loads(GT_FILE.read_text(encoding="utf-8"))
            self.gt_data = {k: {int(kk): vv for kk, vv in v.items()} for k, v in raw.items()}
        self.results, self.summary, self.cache = [], {}, {}
        self.show_gt = tk.BooleanVar(value=False)
        self.raw_img = None

        # ── 构建界面 ──
        self._build_menu()
        self._build_toolbar()
        self._build_main()
        self._build_statusbar()

        self._load_image()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ═══════════ 样式 ═══════════
    def _setup_style(self):
        s = ttk.Style()
        s.theme_use("clam")
        s.configure(".", background=C["bg"], foreground=C["text"], font=("Microsoft YaHei", 9))
        s.configure("TFrame", background=C["bg"])
        s.configure("TLabelframe", background=C["bg"], foreground=C["text"], borderwidth=1, relief="solid")
        s.configure("TLabelframe.Label", background=C["bg"], foreground=C["accent2"], font=("Microsoft YaHei", 10, "bold"))
        s.configure("TButton", background=C["btn"], foreground=C["text"], borderwidth=0, padding=(12, 5))
        s.map("TButton", background=[("active", C["btn_hover"])])
        s.configure("Accent.TButton", background=C["accent"], foreground="white")
        s.map("Accent.TButton", background=[("active", "#d13450")])
        s.configure("TCombobox", fieldbackground=C["input"], background=C["input"], foreground=C["text"])
        s.configure("TProgressbar", background=C["accent2"], troughcolor=C["panel"])
        s.configure("TSeparator", background=C["border"])
        s.configure("Card.TFrame", background=C["card"], relief="flat", borderwidth=0)

    # ═══════════ 菜单 ═══════════
    def _build_menu(self):
        mb = tk.Menu(self.root, bg=C["panel"], fg=C["text"], activebackground=C["accent"],
                     activeforeground="white", font=("Microsoft YaHei", 9))
        m = tk.Menu(mb, tearoff=0, bg=C["panel"], fg=C["text"], activebackground=C["accent"])
        m.add_command(label="📊 导出统计报告 (CSV)", command=self._export)
        m.add_command(label="🔄 批量分析...", command=self._batch)
        m.add_separator()
        m.add_command(label="❌ 退出", command=self._on_close)
        mb.add_cascade(label="文件", menu=m)

        m = tk.Menu(mb, tearoff=0, bg=C["panel"], fg=C["text"], activebackground=C["accent"])
        m.add_checkbutton(label="📋 显示真值对比", variable=self.show_gt, command=self._refresh)
        m.add_separator()
        m.add_command(label="◀ 上一张 (A)", command=self._prev)
        m.add_command(label="下一张 ▶ (D)", command=self._next)
        m.add_command(label="🔍 跳转到...", command=self._goto)
        mb.add_cascade(label="视图", menu=m)

        m = tk.Menu(mb, tearoff=0, bg=C["panel"], fg=C["text"], activebackground=C["accent"])
        self.model_var = tk.StringVar(value="ncc")
        names = {"ncc": "NCC像素比较 (最优 F1=82.6%)", "rf": "RF机器学习 (F1=71.3%)"}
        for k, label in names.items():
            m.add_radiobutton(label=label, variable=self.model_var, value=k, command=self._switch_model)
        mb.add_cascade(label="模型", menu=m)

        m = tk.Menu(mb, tearoff=0, bg=C["panel"], fg=C["text"], activebackground=C["accent"])
        m.add_command(label="📸 设当前图为空位参考", command=self._set_ref)
        m.add_command(label="🔄 重新识别当前图", command=self._redetect)
        mb.add_cascade(label="参考", menu=m)

        m = tk.Menu(mb, tearoff=0, bg=C["panel"], fg=C["text"], activebackground=C["accent"])
        m.add_command(label="📍 更新车位坐标(标注)", command=self._update_spots)
        m.add_command(label="📂 选择坐标文件...", command=self._select_spots)
        mb.add_cascade(label="工具", menu=m)

        m = tk.Menu(mb, tearoff=0, bg=C["panel"], fg=C["text"], activebackground=C["accent"])
        m.add_command(label="📖 操作说明", command=self._show_guide)
        m.add_command(label="ℹ 关于本系统", command=self._about)
        mb.add_cascade(label="帮助", menu=m)
        self.root.config(menu=mb)

    # ═══════════ 工具栏 ═══════════
    def _build_toolbar(self):
        tb = tk.Frame(self.root, bg=C["panel"], height=40)
        tb.pack(side=tk.TOP, fill=tk.X)
        tb.pack_propagate(False)
        bs = {"bg": C["btn"], "fg": C["text"], "relief": tk.FLAT, "activebackground": C["btn_hover"],
              "activeforeground": "white", "font": ("Microsoft YaHei", 9), "padx": 10, "pady": 3, "cursor": "hand2"}

        for text, cmd in [("◀  上一张", self._prev), ("下一张  ▶", self._next)]:
            tk.Button(tb, text=text, command=cmd, **bs).pack(side=tk.LEFT, padx=1, pady=5)
        tk.Label(tb, text="│", bg=C["panel"], fg=C["border"]).pack(side=tk.LEFT, padx=4)

        for text, cmd in [("🔄 重识别", self._redetect), ("📸 设参考", self._set_ref)]:
            tk.Button(tb, text=text, command=cmd, **bs).pack(side=tk.LEFT, padx=1, pady=5)
        tk.Label(tb, text="│", bg=C["panel"], fg=C["border"]).pack(side=tk.LEFT, padx=4)

        tk.Button(tb, text="📊 导出CSV", command=self._export, **bs).pack(side=tk.LEFT, padx=1, pady=5)
        tk.Button(tb, text="📖 操作说明", command=self._show_guide, **bs).pack(side=tk.LEFT, padx=1, pady=5)

        # 右侧：模型选择
        tk.Label(tb, text="模型:", bg=C["panel"], fg=C["text_dim"], font=("Microsoft YaHei", 9)).pack(side=tk.RIGHT, padx=(0, 4))
        cb = ttk.Combobox(tb, textvariable=self.model_var, width=22, state="readonly",
                          font=("Microsoft YaHei", 9))
        cb["values"] = list(MODELS.keys())
        cb.bind("<<ComboboxSelected>>", lambda e: self._switch_model())
        cb.pack(side=tk.RIGHT, padx=(0, 8), pady=8)
        tk.Label(tb, text="🏷", bg=C["panel"], fg=C["accent2"]).pack(side=tk.RIGHT, padx=(0, 0))

    # ═══════════ 主区域 ═══════════
    def _build_main(self):
        main = tk.Frame(self.root, bg=C["bg"])
        main.pack(fill=tk.BOTH, expand=True, padx=8, pady=(4, 0))

        # 左侧：图像
        left = tk.Frame(main, bg=C["bg"])
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.img_canvas = tk.Canvas(left, bg="#0a0a1a", cursor="hand2", highlightthickness=1,
                                    highlightbackground=C["border"])
        self.img_canvas.pack(fill=tk.BOTH, expand=True)
        self.img_canvas.bind("<Button-1>", self._on_click)
        self.img_canvas.bind("<Configure>", lambda e: self._refresh() if self.raw_img is not None else None)

        # 图片缩略图导航条
        nav = tk.Frame(left, bg=C["panel"], height=28)
        nav.pack(fill=tk.X, pady=(4, 0))
        nav.pack_propagate(False)
        self.lbl_nav = tk.Label(nav, text="", bg=C["panel"], fg=C["text_dim"], font=("Microsoft YaHei", 8))
        self.lbl_nav.pack(side=tk.LEFT, padx=8)

        # 右侧面板
        right = tk.Frame(main, bg=C["bg"], width=250)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=(8, 0))
        right.pack_propagate(False)

        # 信息卡片
        for title, attr in [("📷 图片信息", "info"), ("📊 识别统计", "stats"),
                            ("📋 真值对比", "gt"), ("🧠 模型状态", "model")]:
            f = tk.LabelFrame(right, text=f"  {title}  ", bg=C["panel"], fg=C["text"],
                              font=("Microsoft YaHei", 10, "bold"), padx=6, pady=6,
                              relief="solid", bd=1)
            f.pack(fill=tk.X, padx=0, pady=(0, 6))
            lbl = tk.Label(f, text="", bg=C["panel"], fg=C["text"], font=("Microsoft YaHei", 9),
                           justify=tk.LEFT, anchor="w")
            lbl.pack(fill=tk.X)
            setattr(self, f"lbl_{attr}", lbl)

        # 占用率进度条
        pf = tk.LabelFrame(right, text="  📈 占用率  ", bg=C["panel"], fg=C["text"],
                           font=("Microsoft YaHei", 10, "bold"), padx=6, pady=6, bd=1, relief="solid")
        pf.pack(fill=tk.X, padx=0, pady=(0, 6))
        self.progress = ttk.Progressbar(pf, orient=tk.HORIZONTAL, mode="determinate")
        self.progress.pack(fill=tk.X, pady=2)
        self.lbl_rate = tk.Label(pf, text="0%", bg=C["panel"], fg=C["accent2"],
                                 font=("Microsoft YaHei", 14, "bold"))
        self.lbl_rate.pack()

        # 快捷键提示
        kf = tk.LabelFrame(right, text="  ⌨ 快捷键  ", bg=C["panel"], fg=C["text"],
                           font=("Microsoft YaHei", 10, "bold"), padx=6, pady=6, bd=1, relief="solid")
        kf.pack(fill=tk.X, padx=0, pady=(0, 6))
        shortcuts = "A:上一张  D:下一张  R:重识别\nE:设参考  G:真值  Q:退出\n1-4:切换模型  空格:切换标注"
        tk.Label(kf, text=shortcuts, bg=C["panel"], fg=C["text_dim"], font=("Consolas", 8),
                 justify=tk.LEFT).pack(fill=tk.X)

    # ═══════════ 状态栏 ═══════════
    def _build_statusbar(self):
        sb = tk.Frame(self.root, bg=C["accent2"], height=26)
        sb.pack(side=tk.BOTTOM, fill=tk.X)
        sb.pack_propagate(False)
        self.statusbar = tk.Label(sb, text="就绪", bg=C["accent2"], fg="white",
                                  font=("Microsoft YaHei", 9), anchor=tk.W, padx=10)
        self.statusbar.pack(fill=tk.X)

    # ═══════════ 图像 + 渲染 ═══════════
    def _load_image(self):
        self.statusbar.config(text="⏳ 识别中...")
        self.root.update_idletasks()
        path = self.images[self.idx]
        img = cv2.imread(str(path))
        if img is None:
            return
        self.raw_img = img
        k = f"{self.model_key}_{path.name}"
        if k in self.cache:
            self.results = self.cache[k]
        else:
            self.results = self.model.analyze(img)
            self.cache[k] = self.results
        self.summary = self.model.get_summary(self.results)
        self._render()
        self._update_panel()

    def _render(self):
        img = self.raw_img.copy()
        h, w = img.shape[:2]
        gt_spots = self.gt_data.get(self.images[self.idx].name, {})

        for r in self.results:
            pts = np.array(r["polygon"], dtype=np.int32)
            color = GREEN if r["status"] == "empty" else (RED if r["status"] == "occupied" else YELLOW)
            ov = img.copy()
            cv2.fillPoly(ov, [pts], color)
            img = cv2.addWeighted(img, 0.70, ov, 0.30, 0)
            cv2.polylines(img, [pts], True, color, 2)

            sid = r["id"]
            truth = gt_spots.get(sid)
            cx, cy = int(pts[:, 0].mean()), int(pts[:, 1].mean())
            label = "空" if r["status"] == "empty" else "车"
            label_color = WHITE
            if self.show_gt.get() and truth and r["status"] != truth:
                label = "!"
                label_color = (0, 200, 255)
            self._put_text(img, f"{sid}{label}", (cx - 14, cy - 7), color=label_color)

        # 图片 → tk
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        cw, ch = self.img_canvas.winfo_width(), self.img_canvas.winfo_height()
        if cw > 50 and ch > 50:
            scale = min(cw / w, ch / h) * 0.96
            nw, nh = int(w * scale), int(h * scale)
            if nw > 0 and nh > 0:
                rgb = cv2.resize(rgb, (nw, nh))
        self._tk_img = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.img_canvas.delete("all")
        self.img_canvas.create_image(cw // 2, ch // 2, image=self._tk_img, anchor=tk.CENTER)

    def _put_text(self, img, text, pos, color=WHITE):
        if _FONT_PATH:
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(rgb)
            d = ImageDraw.Draw(pil)
            f = ImageFont.truetype(_FONT_PATH, 14)
            d.text((pos[0] + 1, pos[1] + 1), text, font=f, fill=(0, 0, 0))
            d.text(pos, text, font=f, fill=color[::-1])
            img[:] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

    def _update_panel(self):
        s = self.summary
        p = self.images[self.idx]
        self.lbl_nav.config(text=f"◀  第 {self.idx + 1} / {len(self.images)} 张  ▶    点击图像左侧=上一张  右侧=下一张")

        self.lbl_info.config(text=f"文件: {p.name}\n序号: {self.idx + 1} / {len(self.images)}\n"
                                  f"日期: {p.stem[:10]}\n时间: {p.stem[11:19].replace('_', ':')}")

        empty_color = "#2ecc71" if s["empty"] > 0 else C["text_dim"]
        occ_color = "#e74c3c" if s["occupied"] > 0 else C["text_dim"]
        self.lbl_stats.config(
            text=f"总车位: {s['total']} 个\n"
                 f"空车位: {s['empty']} 个  (绿色)\n"
                 f"有  车: {s['occupied']} 个  (红色)\n"
                 f"占用率: {s['occupancy_rate']:.1%}",
            fg=C["text"])

        gt_spots = self.gt_data.get(p.name, {})
        if gt_spots:
            correct = sum(1 for r in self.results if r["id"] in gt_spots and r["status"] == gt_spots[r["id"]])
            total = len([r for r in self.results if r["id"] in gt_spots])
            acc = correct / max(total, 1)
            acc_color = "#2ecc71" if acc > 0.7 else ("#f39c12" if acc > 0.5 else "#e74c3c")
            self.lbl_gt.config(text=f"当前正确: {correct}/{total} = {acc:.0%}", fg=acc_color)
        else:
            self.lbl_gt.config(text="(当前图无真值)", fg=C["text_dim"])

        self.lbl_model.config(text=f"算法: {self.model.name}\n"
                                   f"坐标: {self.spots_config.name} ({self.model.num_spots}个)\n"
                                   f"参考: {'✓ 已加载' if self.model.has_ref else '✗ 未设置'}\n"
                                   f"真值库: {len(self.gt_data)} 张图像",
                              fg=C["accent2"])

        self.progress["value"] = s["occupancy_rate"] * 100
        self.lbl_rate.config(text=f"{s['occupancy_rate']:.0%}")

    def _refresh(self):
        if self.raw_img is not None:
            self._render()

    # ═══════════ 操作 ═══════════
    def _prev(self):
        if self.idx > 0:
            self.idx -= 1
            self._load_image()

    def _next(self):
        if self.idx < len(self.images) - 1:
            self.idx += 1
            self._load_image()

    def _goto(self):
        n = simpledialog.askinteger("跳转", f"输入图片序号 (1-{len(self.images)}):",
                                    minvalue=1, maxvalue=len(self.images),
                                    parent=self.root)
        if n:
            self.idx = n - 1
            self._load_image()

    def _redetect(self):
        k = f"{self.model_key}_{self.images[self.idx].name}"
        self.cache.pop(k, None)
        self._load_image()
        self.statusbar.config(text="✅ 重识别完成")

    def _set_ref(self):
        if messagebox.askyesno("确认", "将当前图片设为空位参考？\n\n这会清除所有识别缓存。\n请确保当前图片中所有车位都是空的。",
                               parent=self.root):
            self.model.set_empty_reference(self.raw_img)
            self.model.save_ref(REF_FILE)
            self.cache.clear()
            self._load_image()
            self.statusbar.config(text="✅ 空位参考已更新")

    def _switch_model(self):
        k = self.model_var.get()
        if k in self.models:
            self.model_key = k
            self.model = self.models[k]
            if not self.model.has_ref and "ncc" in self.models and self.models["ncc"].has_ref:
                self.model.ref_rois = self.models["ncc"].ref_rois
                self.model.has_ref = True
                if hasattr(self.models["ncc"], "ref_full_gray"):
                    self.model.ref_full_gray = self.models["ncc"].ref_full_gray
            self.cache.clear()
            self._load_image()

    def _batch(self):
        """批量分析——选择范围后异步执行"""
        # 弹出范围选择框
        win = tk.Toplevel(self.root)
        win.title("选择分析范围")
        win.geometry("340x180")
        win.configure(bg=C["panel"])
        win.resizable(False, False)
        win.transient(self.root)
        win.grab_set()

        tk.Label(win, text=f"共有 {len(self.images)} 张图片", font=("Microsoft YaHei", 10),
                 bg=C["panel"], fg=C["text"]).pack(pady=(12, 8))

        frm = tk.Frame(win, bg=C["panel"])
        frm.pack()
        tk.Label(frm, text="起始:", bg=C["panel"], fg=C["text"], font=("Microsoft YaHei", 9)).pack(side=tk.LEFT)
        e1 = tk.Entry(frm, width=6, bg=C["input"], fg=C["text"], font=("Consolas", 11), insertbackground=C["text"])
        e1.insert(0, "1"); e1.pack(side=tk.LEFT, padx=4)
        tk.Label(frm, text="  结束:", bg=C["panel"], fg=C["text"], font=("Microsoft YaHei", 9)).pack(side=tk.LEFT)
        e2 = tk.Entry(frm, width=6, bg=C["input"], fg=C["text"], font=("Consolas", 11), insertbackground=C["text"])
        e2.insert(0, str(len(self.images))); e2.pack(side=tk.LEFT, padx=4)

        result = {"start": 0, "end": len(self.images)}

        def go():
            try:
                result["start"] = max(0, int(e1.get()) - 1)
                result["end"] = min(len(self.images), int(e2.get()))
            except:
                pass
            win.destroy()

        btn_frm = tk.Frame(win, bg=C["panel"])
        btn_frm.pack(pady=12)
        tk.Button(btn_frm, text="开始分析", command=go, bg=C["accent2"], fg="white",
                  font=("Microsoft YaHei", 10), relief=tk.FLAT, padx=20, pady=5, cursor="hand2").pack()

        self.root.wait_window(win)

        s, e = result["start"], result["end"]
        if s >= e:
            return

        self.statusbar.config(text=f"⏳ 分析中 ({e-s}张)...")
        self.root.update_idletasks()

        def work():
            for i in range(s, e):
                p = self.images[i]
                k = f"{self.model_key}_{p.name}"
                if k not in self.cache:
                    self.cache[k] = self.model.analyze(p)
                if (i - s + 1) % 50 == 0:
                    self.root.after(0, lambda c=i-s+1: self.statusbar.config(
                        text=f"⏳ 分析中: {c}/{e-s}"))
            self.root.after(0, lambda: [self._load_image(),
                            self.statusbar.config(text=f"✅ 完成 ({e-s}张)")])

        threading.Thread(target=work, daemon=True).start()

    def _export(self):
        """导出当前图片的识别报告"""
        img_name = self.images[self.idx].name
        p = filedialog.asksaveasfilename(
            defaultextension=".csv", filetypes=[("CSV", "*.csv")],
            initialfile=f"report_{img_name.rsplit('.',1)[0]}.csv", parent=self.root)
        if not p:
            return

        s = self.summary
        with open(p, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["车位ID", "状态", "置信度"])
            for r in self.results:
                w.writerow([r["id"], r["status"], r["confidence"]])
            w.writerow([])
            w.writerow(["总计", s["total"]])
            w.writerow(["空位", s["empty"]])
            w.writerow(["有车", s["occupied"]])
            w.writerow(["占用率", f"{s['occupancy_rate']:.1%}"])
            w.writerow(["图片", img_name])

        self.statusbar.config(text=f"✅ 已导出: {Path(p).name}")

    def _on_click(self, e):
        if e.x < self.img_canvas.winfo_width() // 4:
            self._prev()
        elif e.x > self.img_canvas.winfo_width() * 3 // 4:
            self._next()

    # ═══════════ 操作说明 ═══════════
    def _show_guide(self):
        """显示操作说明窗口"""
        win = tk.Toplevel(self.root)
        win.title("操作说明")
        win.geometry("600x580")
        win.configure(bg=C["panel"])
        win.resizable(False, False)
        win.transient(self.root)

        # 标题
        tk.Label(win, text="📖 停车场车位识别系统 — 操作说明", font=("Microsoft YaHei", 14, "bold"),
                 bg=C["panel"], fg=C["accent2"]).pack(pady=(16, 12))

        # 内容框架
        frame = tk.Frame(win, bg=C["bg"], padx=16, pady=12)
        frame.pack(fill=tk.BOTH, expand=True, padx=16, pady=(0, 12))

        sections = [
            ("🖱 鼠标操作", [
                "点击图像左侧 1/4 区域 → 上一张图片",
                "点击图像右侧 1/4 区域 → 下一张图片",
                "点击工具栏按钮 → 对应功能",
            ]),
            ("⌨ 键盘快捷键", [
                "A / ←   上一张图片",
                "D / →   下一张图片",
                "R       重新识别当前图像",
                "E       设当前图为空位参考",
                "G       显示/隐藏真值对比",
                "S       导出全部数据到CSV",
                "Q       退出程序",
                "1-4     切换识别模型",
            ]),
            ("🔧 功能说明", [
                "NCC像素比较 (1): CLAHE+NCC+边缘联合判定，准确率82.6%",
                "RF机器学习 (2): 16维特征+Random Forest，高精确率87.6%",
            ]),
            ("📋 真值对比", [
                "勾选「视图→显示真值对比」可查看识别是否正确",
                "正确识别的车位正常显示绿色/红色",
                "识别错误的车位标记为橙色感叹号 ✱",
                "右侧面板显示当前图像的识别正确率",
            ]),
            ("💡 使用建议", [
                "1. 先找一张停车场全空的图像，按 E 设为参考",
                "2. 参考图建议选光照均匀的时段（如正午）",
                "3. 用 1-4 键切换模型对比不同算法效果",
                "4. 按 G 开启真值对比查看识别准确度",
                "5. 确认效果满意后按 S 导出全部统计结果",
            ]),
        ]

        for title, lines in sections:
            tk.Label(frame, text=title, font=("Microsoft YaHei", 11, "bold"),
                     bg=C["bg"], fg=C["accent2"]).pack(anchor=tk.W, pady=(10, 4))
            for line in lines:
                tk.Label(frame, text=f"  {line}", font=("Microsoft YaHei", 9),
                         bg=C["bg"], fg=C["text"], justify=tk.LEFT, anchor=tk.W).pack(fill=tk.X)

        tk.Button(win, text="关闭", command=win.destroy, font=("Microsoft YaHei", 10),
                  bg=C["accent2"], fg="white", relief=tk.FLAT, padx=20, pady=6,
                  activebackground="#0099c0", cursor="hand2").pack(pady=(0, 16))

    def _update_spots(self):
        """启动车位坐标标注工具，完成后自动加载新坐标"""
        if not messagebox.askyesno("更新车位坐标",
                                   "将在当前图像上标注新车位坐标。\n\n"
                                   "操作说明：\n"
                                   "  左键点击 → 放置车位4个角点\n"
                                   "  右键点击 → 平移最近的车位\n"
                                   "  N → 确认当前车位\n"
                                   "  Q → 撤销上一个点\n"
                                   "  D → 删除上一个车位\n"
                                   "  S → 手动保存\n"
                                   "  ESC → 退出标注\n\n"
                                   "标注完成后按ESC退出，坐标自动保存。\n继续？",
                                   parent=self.root):
            return

        # 导入标注器
        sys.path.insert(0, str(PROJECT_ROOT / "point"))
        from parking_spot_annotator import ParkingSpotAnnotator

        # 保存当前图像为临时文件，供标注器使用
        tmp_img = PROJECT_ROOT / "point" / "_current_template.jpg"
        cv2.imwrite(str(tmp_img), self.raw_img)

        # 临时输出
        tmp_out = PROJECT_ROOT / "point" / "_temp_spots.json"

        # 最小化主窗口
        self.root.iconify()
        self.root.update()

        try:
            annotator = ParkingSpotAnnotator(tmp_img, tmp_out)
            annotator.run()
        except Exception as e:
            messagebox.showerror("错误", f"标注工具异常: {e}", parent=self.root)

        # 恢复主窗口
        self.root.deiconify()
        self.root.lift()

        # 处理结果
        if tmp_out.exists():
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            final_path = PROJECT_ROOT / "point" / f"point_{stamp}.json"
            shutil.copy(tmp_out, final_path)
            # 设置当前使用的坐标（不覆盖任何已有文件）
            self.spots_config = final_path
            _save_spots_config(final_path)
            tmp_out.unlink()
            tmp_img.unlink()

            # 重新加载
            data = json.loads(final_path.read_text(encoding="utf-8"))
            n_spots = len(data.get("spots", []))
            self._reload_models()

            messagebox.showinfo("完成", f"✅ 车位坐标已更新！\n\n"
                                f"新车位数量: {n_spots} 个\n"
                                f"保存至: {final_path.name}\n"
                                f"当前使用: {SPOTS_CONFIG.name}\n\n"
                                f"请重新设置空位参考图（按E键）。", parent=self.root)
            self.statusbar.config(text=f"✅ 坐标已更新: {final_path.name} ({n_spots}个车位)")
        else:
            tmp_img.unlink()
            self.statusbar.config(text="坐标更新已取消")

    def _select_spots(self):
        """选择已有的坐标文件来识别车位"""
        # 列出 point/ 下所有 json 文件
        json_files = sorted(SPOTS_DIR.glob("*.json"), reverse=True)
        if not json_files:
            messagebox.showwarning("提示", f"未找到坐标文件\n请先使用「更新车位坐标」标注车位。", parent=self.root)
            return

        # 弹出选择窗口
        win = tk.Toplevel(self.root)
        win.title("选择车位坐标文件")
        win.geometry("420x350")
        win.configure(bg=C["panel"])
        win.resizable(False, False)
        win.transient(self.root)

        tk.Label(win, text="📂 选择车位坐标文件", font=("Microsoft YaHei", 12, "bold"),
                 bg=C["panel"], fg=C["accent2"]).pack(pady=(12, 8))
        tk.Label(win, text=f"当前: {self.spots_config.name}", bg=C["panel"], fg=C["text_dim"],
                 font=("Microsoft YaHei", 9)).pack()

        # 列表
        frame = tk.Frame(win, bg=C["bg"])
        frame.pack(fill=tk.BOTH, expand=True, padx=16, pady=8)

        lb = tk.Listbox(frame, bg=C["input"], fg=C["text"], font=("Consolas", 9),
                        selectbackground=C["accent2"], selectforeground="white",
                        activestyle="none", relief="flat", bd=0)
        lb.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        scroll = tk.Scrollbar(frame, command=lb.yview, bg=C["bg"], troughcolor=C["panel"])
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        lb.config(yscrollcommand=scroll.set)

        for f in json_files:
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                n = len(data.get("spots", []))
                lb.insert(tk.END, f"{f.name}  ({n}个车位)")
            except:
                lb.insert(tk.END, f"{f.name}  (解析失败)")

        # 选中当前使用的
        for i, f in enumerate(json_files):
            if f == self.spots_config:
                lb.selection_set(i)
                lb.see(i)
                break

        def on_select():
            sel = lb.curselection()
            if not sel:
                return
            f = json_files[sel[0]]
            win.destroy()

            if f == self.spots_config:
                return

            # 切换坐标文件
            self.spots_config = f
            _save_spots_config(f)
            self._reload_models()
            self.statusbar.config(text=f"✅ 已切换: {f.name}")
            messagebox.showinfo("完成", f"已切换到: {f.name}\n\n"
                                f"车位数量: {self.model.num_spots} 个\n"
                                f"请重新设置空位参考图（按E键）。", parent=self.root)

        tk.Button(win, text="确认选择", command=on_select,
                  bg=C["accent2"], fg="white", font=("Microsoft YaHei", 10),
                  relief=tk.FLAT, padx=20, pady=6, cursor="hand2").pack(pady=(0, 12))

    def _reload_models(self):
        """用当前坐标文件重建所有模型"""
        self.models = {k: cls(self.spots_config) for k, cls in MODELS.items()}
        self.model_key = "ncc"
        self.model = self.models[self.model_key]
        if REF_FILE.exists():
            try:
                self.model.load_ref(REF_FILE)
            except:
                pass
        self.cache.clear()
        self._load_image()

    def _startup_select_spots(self):
        """启动时弹出坐标文件选择窗口"""
        json_files = sorted(SPOTS_DIR.glob("*.json"), reverse=True)
        last = _load_spots_config()

        if not json_files:
            messagebox.showwarning("提示", f"point/ 目录下未找到坐标文件，请先标注车位。")
            return last

        # 创建选择窗口
        win = tk.Toplevel(self.root)
        win.title("选择车位坐标文件")
        win.geometry("460x380")
        win.configure(bg=C["panel"])
        win.resizable(False, False)
        win.transient(self.root)
        win.grab_set()  # 模态

        result = {"path": last}  # 默认上次选择

        tk.Label(win, text="📂 请选择车位坐标文件", font=("Microsoft YaHei", 13, "bold"),
                 bg=C["panel"], fg=C["accent2"]).pack(pady=(14, 4))
        tk.Label(win, text=f"上次使用: {last.name}", bg=C["panel"], fg=C["text_dim"],
                 font=("Microsoft YaHei", 9)).pack()

        # 列表
        frame = tk.Frame(win, bg=C["bg"])
        frame.pack(fill=tk.BOTH, expand=True, padx=16, pady=10)

        lb = tk.Listbox(frame, bg=C["input"], fg=C["text"], font=("Consolas", 10),
                        selectbackground=C["accent2"], selectforeground="white",
                        activestyle="none", relief="flat", bd=0, height=12)
        lb.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        scroll = tk.Scrollbar(frame, command=lb.yview, bg=C["bg"], troughcolor=C["panel"])
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        lb.config(yscrollcommand=scroll.set)

        for f in json_files:
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                n = len(data.get("spots", []))
                size = f.stat().st_size
                ts = datetime.fromtimestamp(f.stat().st_mtime).strftime("%m-%d %H:%M")
                lb.insert(tk.END, f"  {f.name}  │  {n:3d}个车位  │  {ts}")
            except:
                lb.insert(tk.END, f"  {f.name}  │  解析失败")

        # 默认选中上次使用的
        for i, f in enumerate(json_files):
            if f == last:
                lb.selection_set(i)
                lb.see(i)
                break

        def on_confirm():
            sel = lb.curselection()
            if sel:
                result["path"] = json_files[sel[0]]
            win.destroy()

        def on_skip():
            win.destroy()

        btn_frame = tk.Frame(win, bg=C["panel"])
        btn_frame.pack(pady=(0, 14))
        tk.Button(btn_frame, text="✓  确认选择", command=on_confirm,
                  bg=C["accent2"], fg="white", font=("Microsoft YaHei", 10),
                  relief=tk.FLAT, padx=18, pady=6, cursor="hand2").pack(side=tk.LEFT, padx=6)
        tk.Button(btn_frame, text="使用上次", command=on_skip,
                  bg=C["btn"], fg=C["text"], font=("Microsoft YaHei", 10),
                  relief=tk.FLAT, padx=18, pady=6, cursor="hand2").pack(side=tk.LEFT, padx=6)

        self.root.wait_window(win)

        chosen = result["path"]
        _save_spots_config(chosen)
        print(f"[启动] 坐标文件: {chosen.name}")
        return chosen

    def _about(self):
        messagebox.showinfo("关于", "停车场车位识别系统  v1.0\n\n"
                            "基于计算机视觉的停车场车位占用识别软件\n\n"
                            "核心技术: CLAHE光照归一化 + NCC像素比较\n"
                            "数据集: PKLot (1242张, 70684条标注)\n"
                            f"最优模型: NCC像素比较 准确率82.6%\n\n"
                            "计算机图像处理 & 软件工程 课程项目")

    def _on_close(self):
        self.root.destroy()

    def run(self):
        self.root.update_idletasks()
        self.root.after(100, self._refresh)
        self.root.mainloop()

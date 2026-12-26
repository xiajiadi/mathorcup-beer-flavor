"""
tiny_plot.py —— 只用 Pillow 的画图工具（不需要 matplotlib）
============================================================

为什么要有它：这台机器上没有 matplotlib，也装不上。
但论文要图，而且要求"清晰"。所以这里用 Pillow 直接画 PNG——
Word 能直接插入，分辨率够（内部 2 倍超采样再缩小，边缘干净）。

你会用到的四个函数
------------------
    bar_chart(...)       条形图（支持多组并排，比如三种模型的 R² 对比）
    hbar_chart(...)      横向条形图（46 个维度排名最好用这个）
    scatter_chart(...)   散点图（预测 vs 真实，带 45° 参考线）
    heatmap(...)         热图（相关矩阵、7×7 混淆矩阵）

用法：见文件末尾的 __main__ 示例（直接 `python code/tiny_plot.py` 会画四张示范图到 临时输出/）

约定：
    - 所有文字默认用微软雅黑（含中文）；找不到就退回黑体/宋体/内置字体
    - 保存路径自己给；文件名用英文，避免某些查看器乱码
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------- 字体
_FONT_CANDIDATES = [
    (r"C:\Windows\Fonts\msyhbd.ttc", r"C:\Windows\Fonts\msyh.ttc"),   # 微软雅黑 粗/常规
    (r"C:\Windows\Fonts\simhei.ttf", r"C:\Windows\Fonts\simhei.ttf"),  # 黑体
    (r"C:\Windows\Fonts\simsun.ttc", r"C:\Windows\Fonts\simsun.ttc"),  # 宋体
]


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    for bold_path, normal_path in _FONT_CANDIDATES:
        p = bold_path if bold else normal_path
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                continue
    return ImageFont.load_default()


# ---------------------------------------------------------------- 配色
PALETTE = [
    (68, 114, 196), (237, 125, 49), (112, 173, 71), (192, 80, 77),
    (112, 48, 160), (255, 192, 0), (91, 155, 213), (165, 165, 165),
]


def _lerp(c1, c2, t):
    return tuple(int(round(c1[i] + (c2[i] - c1[i]) * t)) for i in range(3))


_DIV_STOPS = [((49, 77, 155), 0.0), ((255, 255, 255), 0.5), ((178, 40, 40), 1.0)]
_SEQ_STOPS = [((245, 246, 250), 0.0), ((150, 180, 220), 0.5), ((40, 70, 130), 1.0)]


def _map_color(t: float, stops) -> tuple:
    """t∈[0,1] 在色带上取色。"""
    t = min(max(t, 0.0), 1.0)
    for (c1, t1), (c2, t2) in zip(stops, stops[1:]):
        if t <= t2:
            w = 0 if t2 == t1 else (t - t1) / (t2 - t1)
            return _lerp(c1, c2, w)
    return stops[-1][0]


# ---------------------------------------------------------------- 刻度
def nice_ticks(lo: float, hi: float, n: int = 6) -> list:
    """给出"好看"的刻度值（1/2/2.5/5 的整数倍）。"""
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return [lo]
    raw = (hi - lo) / max(n, 1)
    mag = 10.0 ** np.floor(np.log10(raw))
    step = mag * 10
    for m in (1, 2, 2.5, 5, 10):
        if raw <= m * mag:
            step = m * mag
            break
    start = np.ceil(lo / step) * step
    out, v = [], start
    while v <= hi + step * 1e-9:
        out.append(round(float(v), 10))
        v += step
    return out


def _fmt(v: float, nd: int | None = None) -> str:
    if nd is None:
        nd = 0 if abs(v) >= 100 else (1 if abs(v) >= 10 else (2 if abs(v) >= 1 else 3))
    s = f"{v:.{nd}f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


# ---------------------------------------------------------------- 基类
class _Chart:
    """统一处理：画布、边距、坐标映射、坐标轴、标题、刻度。"""

    def __init__(self, w=1200, h=760, s=2, margins=(110, 40, 70, 95)):
        self.w, self.h, self.s = w, h, s
        self.img = Image.new("RGB", (w * s, h * s), "white")
        self.d = ImageDraw.Draw(self.img)
        self.L, self.R, self.T, self.B = margins
        self.x0, self.y0 = self.L * s, self.T * s
        self.x1, self.y1 = (w - self.R) * s, (h - self.B) * s

    # -- 坐标变换 --------------------------------------------------
    def sx(self, v, lo, hi):
        if hi == lo:
            return (self.x0 + self.x1) / 2
        return self.x0 + (v - lo) / (hi - lo) * (self.x1 - self.x0)

    def sy(self, v, lo, hi):
        if hi == lo:
            return (self.y0 + self.y1) / 2
        return self.y1 - (v - lo) / (hi - lo) * (self.y1 - self.y0)

    # -- 文字 ------------------------------------------------------
    def text(self, xy, s, size=22, bold=False, fill=(40, 40, 40), anchor="mm"):
        self.d.text(xy, str(s), font=_font(int(size * self.s), bold), fill=fill, anchor=anchor)

    def vtext(self, xy, s, size=20, fill=(60, 60, 60)):
        """竖排/旋转文字：整体旋转 90°，适合做纵轴标题。"""
        f = _font(int(size * self.s), False)
        bbox = self.d.textbbox((0, 0), str(s), font=f)
        tw, th = max(bbox[2] - bbox[0], 1), max(bbox[3] - bbox[1], 1)
        pad = 6
        tmp = Image.new("RGBA", (tw + 2 * pad, th + 2 * pad), (0, 0, 0, 0))
        ImageDraw.Draw(tmp).text((pad - bbox[0], pad - bbox[1]), str(s), font=f,
                                 fill=tuple(fill) + (255,))
        tmp = tmp.rotate(90, expand=True)
        x, y = xy
        self.img.paste(tmp, (int(x - tmp.width / 2), int(y - tmp.height / 2)), tmp)

    def text_width(self, s, size=20, bold=False):
        return self.d.textlength(str(s), font=_font(int(size * self.s), bold))

    # -- 坐标轴 ----------------------------------------------------
    def frame(self, title="", xlabel="", ylabel="", grid_y=True, grid_x=False):
        s = self.s
        if title:
            self.text(((self.x0 + self.x1) / 2, 34 * s), title, 30, True)
        # 边框
        self.d.rectangle([self.x0, self.y0, self.x1, self.y1], outline=(90, 90, 90), width=2)
        if grid_y:
            for t in self._yticks:
                y = self.sy(t, self._ylo, self._yhi)
                self.d.line([self.x0, y, self.x1, y], fill=(225, 225, 225), width=1)
        if grid_x:
            for t in self._xticks:
                x = self.sx(t, self._xlo, self._xhi)
                self.d.line([x, self.y0, x, self.y1], fill=(235, 235, 235), width=1)
        # 刻度与数字
        for t in self._yticks:
            y = self.sy(t, self._ylo, self._yhi)
            self.d.line([self.x0 - 5 * s, y, self.x0, y], fill=(90, 90, 90), width=1)
            self.text((self.x0 - 12 * s, y), _fmt(t), 20, anchor="rm")
        for t in self._xticks:
            x = self.sx(t, self._xlo, self._xhi)
            self.d.line([x, self.y1, x, self.y1 + 5 * s], fill=(90, 90, 90), width=1)
            self.text((x, self.y1 + 22 * s), _fmt(t), 20, anchor="mm")
        if xlabel:
            self.text(((self.x0 + self.x1) / 2, self.h * s - 24 * s), xlabel, 22)
        if ylabel:
            self.vtext((26 * s, (self.y0 + self.y1) / 2), ylabel, 22)

    def save(self, path):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        out = self.img.resize((self.w, self.h), Image.LANCZOS)
        out.save(p, "PNG")
        return p


# ---------------------------------------------------------------- 条形图
def bar_chart(labels, series, path, title="", xlabel="", ylabel="",
              w=1200, h=760, bar_labels=None, note=""):
    """(分组) 竖向条形图。

    labels : 类目名列表，如 4 个指标名
    series : [(系列名, 数值列表), ...]，如 [("基线", [...]), ("树模型", [...])]
    """
    series = [(n, list(v)) for n, v in series]
    values = [v for _, vs in series for v in vs]
    lo, hi = min(0, min(values)), max(values)
    pad = (hi - lo) * 0.12 or 1
    c = _Chart(w, h, margins=(110, 40, 70, 175))
    c._xlo, c._xhi = -0.5, len(labels) - 0.5
    c._ylo, c._yhi = lo - (pad if lo < 0 else 0), hi + pad
    c._xticks, c._yticks = [], nice_ticks(c._ylo, c._yhi, 6)
    c.frame(title, xlabel, ylabel, grid_y=True)

    k = len(series)
    slot = (c.x1 - c.x0) / len(labels)
    bw = slot * 0.8 / k
    base_y = c.sy(0, c._ylo, c._yhi)
    for i, lab in enumerate(labels):
        cx = c.x0 + slot * (i + 0.5)
        for j, (name, vs) in enumerate(series):
            v = vs[i]
            x_l = cx - slot * 0.4 + bw * j
            x_r = x_l + bw * 0.86
            y_v = c.sy(v, c._ylo, c._yhi)
            c.d.rectangle([x_l, min(y_v, base_y), x_r, max(y_v, base_y)],
                          fill=PALETTE[j % len(PALETTE)], outline=(255, 255, 255))
            if bar_labels:
                c.text(((x_l + x_r) / 2, y_v - 14 * c.s if v >= 0 else y_v + 14 * c.s),
                       _fmt(v), 17, anchor="mm")
        c.text((cx, c.y1 + 26 * c.s), lab, 19)
    c.d.line([c.x0, base_y, c.x1, base_y], fill=(90, 90, 90), width=2)

    if k > 1:  # 图例：先量总宽度再居中，避免中文互相压住
        items = []
        for j, (name, _) in enumerate(series):
            items.append((name, PALETTE[j % len(PALETTE)], c.text_width(name, 19) + 34 * c.s))
        total = sum(wd for _, _, wd in items)
        x = (c.x0 + c.x1) / 2 - total / 2
        y = c.y1 + 76 * c.s
        for name, col, wd in items:
            c.d.rectangle([x, y - 9 * c.s, x + 18 * c.s, y + 9 * c.s], fill=col)
            c.text((x + 26 * c.s, y), name, 19, anchor="lm")
            x += wd
    if note:
        c.text(((c.x0 + c.x1) / 2, c.h * c.s - 22 * c.s), note, 17, fill=(110, 110, 110))
    return c.save(path)


def hbar_chart(labels, values, path, title="", xlabel="", w=1200, h=None,
               color=(68, 114, 196), value_fmt=None, note=""):
    """横向条形图：46 个维度排名用它，比竖着清爽得多。"""
    n = len(labels)
    h = h or max(420, 46 * n + 150)
    vmin, vmax = min(0, min(values)), max(values)
    c = _Chart(w, h, margins=(230, 90, 70, 80))
    c._ylo, c._yhi = -0.6, n - 0.4
    c._xlo, c._xhi = vmin, vmax if vmax > vmin else vmin + 1
    c._yticks = []
    c._xticks = nice_ticks(c._xlo, c._xhi, 6)
    c.frame(title, xlabel, "", grid_x=True, grid_y=False)

    slot = (c.y1 - c.y0) / n
    bh = slot * 0.74
    zero_x = c.sx(0, c._xlo, c._xhi)
    for i, (lab, v) in enumerate(zip(labels, values)):
        cy = c.y0 + slot * (i + 0.5)
        xx = c.sx(v, c._xlo, c._xhi)
        c.d.rectangle([min(zero_x, xx), cy - bh / 2, max(zero_x, xx), cy + bh / 2],
                      fill=color, outline=(255, 255, 255))
        c.text((c.x0 - 12 * c.s, cy), lab, 18, anchor="rm")
        txt = value_fmt(v) if value_fmt else _fmt(v)
        c.text((xx + (8 * c.s if v >= 0 else -8 * c.s), cy), txt, 17,
               anchor="lm" if v >= 0 else "rm")
    c.d.line([zero_x, c.y0, zero_x, c.y1], fill=(90, 90, 90), width=2)
    if note:
        c.text(((c.x0 + c.x1) / 2, c.h * c.s - 22 * c.s), note, 17, fill=(110, 110, 110))
    return c.save(path)


# ---------------------------------------------------------------- 散点图
def scatter_chart(x, y, path, title="", xlabel="", ylabel="",
                  identity=True, w=900, h=780, groups=None, note=""):
    """散点图。identity=True 时画 45° 参考线（预测 vs 真实必用）。"""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    lo = min(x.min(), y.min())
    hi = max(x.max(), y.max())
    pad = (hi - lo) * 0.06 or 1
    lim = (lo - pad, hi + pad)

    c = _Chart(w, h, margins=(110, 40, 70, 100))
    c._xlo, c._xhi = lim
    c._ylo, c._yhi = lim
    c._xticks = nice_ticks(*lim, 6)
    c._yticks = nice_ticks(*lim, 6)
    c.frame(title, xlabel, ylabel, grid_y=True, grid_x=True)

    if identity:
        c.d.line([c.sx(lim[0], *lim), c.sy(lim[0], *lim),
                  c.sx(lim[1], *lim), c.sy(lim[1], *lim)],
                 fill=(150, 150, 150), width=2)
    cols = PALETTE if groups is None else [PALETTE[g % len(PALETTE)] for g in groups]
    r = 5 * c.s
    for xi, yi, col in zip(x, y, cols if groups is not None else PALETTE[:1] * len(x)):
        px, py = c.sx(xi, *lim), c.sy(yi, *lim)
        c.d.ellipse([px - r, py - r, px + r, py + r], fill=col, outline=None)
    if note:
        c.text((c.x0 + 14 * c.s, c.y0 + 22 * c.s), note, 18, fill=(80, 80, 80), anchor="lm")
    return c.save(path)


# ---------------------------------------------------------------- 热图
def heatmap(mat, path, row_labels=None, col_labels=None, title="",
            cmap="diverging", vmin=None, vmax=None, w=None, h=None,
            cell_text=True, note="", label_every=1):
    """热图：相关矩阵用 cmap="diverging"，混淆矩阵用 cmap="sequential"。"""
    m = np.asarray(mat, float)
    nr, nc = m.shape
    w = w or max(560, 46 * nc + 260)
    h = h or max(460, 40 * nr + 220)
    if vmin is None:
        vmin = np.nanmin(m)
    if vmax is None:
        vmax = np.nanmax(m)
    if cmap == "diverging":
        vmax = max(abs(vmin), abs(vmax)) if vmin < 0 else vmax
        vmin = -vmax if (vmin < 0) else vmin
    stops = _DIV_STOPS if cmap == "diverging" else _SEQ_STOPS

    c = _Chart(w, h, margins=(150, 120, 80, 120))
    cw = (c.x1 - c.x0) / nc
    ch = (c.y1 - c.y0) / nr
    for i in range(nr):
        for j in range(nc):
            v = m[i, j]
            t = 0.5 if not np.isfinite(v) else (v - vmin) / (vmax - vmin)
            col = _map_color(t, stops)
            x_l, y_t = c.x0 + j * cw, c.y0 + i * ch
            c.d.rectangle([x_l, y_t, x_l + cw + 1, y_t + ch + 1], fill=col, outline=(255, 255, 255))
            if cell_text and cw > 22 * c.s and ch > 16 * c.s:
                bright = (col[0] * 0.299 + col[1] * 0.587 + col[2] * 0.114) > 150
                c.text((x_l + cw / 2, y_t + ch / 2), _fmt(v, 2 if abs(v) < 10 else 0), 15,
                       fill=(30, 30, 30) if bright else (250, 250, 250))
    if col_labels is not None:
        for j, lab in enumerate(col_labels):
            if j % label_every:
                continue
            c.text((c.x0 + (j + 0.5) * cw, c.y1 + 22 * c.s), lab, 17, anchor="mm")
    if row_labels is not None:
        for i, lab in enumerate(row_labels):
            if i % label_every:
                continue
            c.text((c.x0 - 12 * c.s, c.y0 + (i + 0.5) * ch), lab, 17, anchor="rm")
    # 色标
    bar_w = 18 * c.s
    bx = c.x1 + 28 * c.s
    for k in range(101):
        t = 1 - k / 100
        yy0 = c.y0 + (c.y1 - c.y0) * k / 100
        c.d.rectangle([bx, yy0, bx + bar_w, yy0 + (c.y1 - c.y0) / 100 + 1],
                      fill=_map_color(t, stops))
    c.d.rectangle([bx, c.y0, bx + bar_w, c.y1], outline=(120, 120, 120))
    for t in (0.0, 0.5, 1.0):
        v = vmin + t * (vmax - vmin)
        yy = c.y1 - t * (c.y1 - c.y0)
        c.text((bx + bar_w + 8 * c.s, yy), _fmt(v), 16, anchor="lm")
    if title:
        c.text(((c.x0 + c.x1) / 2, 36 * c.s), title, 28, True)
    if note:
        c.text((c.x0, c.h * c.s - 20 * c.s), note, 16, fill=(110, 110, 110), anchor="lm")
    return c.save(path)


# ---------------------------------------------------------------- 示范
if __name__ == "__main__":
    from _paths import TMP

    rng = np.random.default_rng(0)
    out = TMP / "demo_figs"
    print("画四张示范图到：", out)

    bar_chart(
        ["Malt", "Hops", "Esters", "Faults"],
        [("基线", [-0.01, 0.00, -0.02, -0.01]), ("线性", [0.02, -0.01, 0.05, 0.01]),
         ("树模型", [0.31, 0.24, 0.28, 0.12])],
        out / "demo_bar.png", title="各板块平均 R²（示范数据）", ylabel="R²",
    )
    labels = [f"dim_{i:02d}" for i in range(12)]
    vals = sorted(rng.normal(0.2, 0.15, 12), reverse=True)
    hbar_chart(labels, vals, out / "demo_hbar.png",
               title="46 个维度的 R² 排名（示范）", xlabel="R²")
    xs = rng.normal(0, 1, 120)
    scatter_chart(xs, xs * 0.6 + rng.normal(0, 0.6, 120), out / "demo_scatter.png",
                  title="预测 vs 真实（示范）", xlabel="真实值", ylabel="预测值",
                  note=f"Spearman ρ = 0.61")
    corr = np.corrcoef(rng.normal(size=(5, 200)))
    heatmap(corr, out / "demo_heatmap.png",
            row_labels=list("ABCDE"), col_labels=list("ABCDE"),
            title="相关矩阵（示范）", cmap="diverging")
    print("完成。")

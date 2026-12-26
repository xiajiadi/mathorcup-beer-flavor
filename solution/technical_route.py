"""Editable, evidence-bound technical route, drawn exclusively with Python.

Run after the frozen numerical outputs exist. This script only reads results
and writes fig36_technical_route.png/.pdf/.svg; no numerical result is changed.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd

from common import ARTIFACTS, FIGURES, ROOT, TABLES, set_style

BLUE = "#24557A"
TEAL = "#299C95"
GOLD = "#B98921"
INK = "#263944"
GRAY = "#7E8B93"


def confirmed_counts():
    """Read every displayed count from completed artifacts and assert its scope."""
    with np.load(ARTIFACTS / "data_bundle.npz", allow_pickle=False) as stored:
        data = {key: stored[key] for key in stored.files}
    n, p = data["X_raw"].shape
    m = data["y_z"].shape[1]
    ratings = int(pd.read_csv(TABLES / "raw_beer_rating_support.csv").rating_rows.sum())
    dictionary = pd.read_csv(TABLES / "feature_dictionary.csv")
    candidates = int(dictionary.top3_eligible.astype(str).str.lower().eq("true").sum())
    top3 = pd.read_csv(TABLES / "q2" / "q2_top3_50x3.csv")
    progress = json.loads(
        (TABLES / "q2" / "q2_bootstrap_progress.json").read_text("utf-8")
    )
    repetitions = len(progress["completed_replicates"])
    generated = pd.read_csv(ARTIFACTS / "q3_generated.csv")
    main = pd.read_csv(ARTIFACTS / "q3_migration.csv")
    medians = np.nanmedian(data["X_raw"], axis=0)
    complete_x = np.where(np.isfinite(data["X_raw"]), data["X_raw"], medians)
    lookup = {int(beer): i for i, beer in enumerate(data["beers"])}
    main_source = complete_x[[lookup[int(beer)] for beer in main.beer]]
    assert np.allclose(
        main[data["feature_names"]].to_numpy(float), main_source, atol=1e-10, rtol=1e-10
    )
    extension = json.loads(
        (ARTIFACTS / "q3_feasible_design_metadata.json").read_text("utf-8")
    )
    designs = pd.read_csv(ARTIFACTS / "q3_feasible_design.csv")
    source = complete_x[[lookup[int(beer)] for beer in designs.beer]]
    changed = (
        np.max(np.abs(designs[data["feature_names"]].to_numpy(float) - source), axis=1)
        > 1e-10
    )
    assert (n, p, m, ratings, candidates, repetitions) == (250, 231, 50, 2197, 217, 100)
    assert len(top3) == 150 and top3.groupby("target").size().eq(3).all()
    assert generated.groupby("style").size().to_dict() == {
        "Kriek": 120,
        "Lambic": 120,
        "Tripel": 120,
    }
    assert len(main) == 66 and len(designs) == 11 and int(changed.sum()) == 3
    assert (
        extension["total_candidates"] == 6600 and extension["n_feasible_sources"] == 3
    )
    assert (
        not extension["outer_validation_modified"]
        and not extension["main_q3_outputs_modified"]
    )
    return dict(
        n=n,
        p=p,
        m=m,
        ratings=ratings,
        candidates=candidates,
        repetitions=repetitions,
        top3=len(top3),
        generated=len(generated),
        main=len(main),
        explored=len(designs),
        searched=extension["total_candidates"],
        feasible=int(changed.sum()),
    )


def render():
    counts = confirmed_counts()
    set_style()
    plt.rcParams["savefig.bbox"] = None
    fig = plt.figure(figsize=(6.5, 9.1), dpi=120)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 100), ylim=(0, 140))
    ax.set_aspect("equal")
    ax.axis("off")

    def text(x, y, label, size=8.7, color=INK, weight="normal", **kwargs):
        kwargs.setdefault("ha", "center")
        kwargs.setdefault("va", "center")
        return ax.text(
            x,
            y,
            label,
            fontsize=size,
            color={TEAL: "#227E79", GOLD: "#916B19"}.get(color, color),
            fontweight=weight,
            linespacing=1.28,
            zorder=6,
            **kwargs,
        )

    def rectangle(x, y, w, h, edge=GRAY, fill="white", lw=0.8, radius=1.0, z=3):
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0,rounding_size={radius}",
            ec=edge,
            fc=fill,
            lw=lw,
            zorder=z,
        )
        ax.add_patch(patch)
        return patch

    def node(x, y, w, h, label, color, size=8.7, weight="normal", fill="white"):
        rectangle(x, y, w, h, edge=color, fill=fill)
        text(x + w / 2, y + h / 2, label, size=size, weight=weight)

    def panel(x, y, w, h, title, color):
        rectangle(
            x,
            y,
            w,
            h,
            edge=color,
            fill=colors.to_rgba(color, 0.065),
            lw=1.0,
            radius=1.3,
            z=0,
        )
        text(
            x + 2.1,
            y + h - 3.1,
            title,
            size=10.7,
            color=color,
            weight="bold",
            ha="left",
        )

    def arrow(points, color=GRAY, lw=0.9, dashed=False, head=8):
        xs, ys = zip(*points)
        ax.plot(xs, ys, color=color, lw=lw, ls=(0, (3, 2)) if dashed else "-", zorder=2)
        if head == 0:
            return
        ax.add_patch(
            FancyArrowPatch(
                points[-2],
                points[-1],
                arrowstyle="-|>",
                mutation_scale=head,
                lw=lw,
                ls=(0, (3, 2)) if dashed else "-",
                color=color,
                shrinkA=0,
                shrinkB=1.0,
                zorder=2,
            )
        )

    text(4, 138, "全文技术路线", size=13.5, weight="bold", ha="left")
    # Inputs remain distinct: standardized targets are not reverse-inferred raw ratings.
    for x, title, number in [
        (4, "化学 / 理化字段", f"{counts['n']} × {counts['p']}"),
        (35.5, "专家标准化属性", f"{counts['n']} × {counts['m']}"),
        (67, "原始 0–6 品评", f"{counts['ratings']:,} 条记录"),
    ]:
        rectangle(x, 125.5, 29, 8.5, edge="#A7B4BC", fill="#F7F9FA")
        text(x + 14.5, 131.4, title, size=8.6, color="#657780")
        text(x + 14.5, 127.8, number, size=10.8, weight="bold")
    arrow([(18.5, 125.5), (18.5, 124), (81.5, 124)], head=0)
    ax.plot([50, 50], [125.5, 124], color=GRAY, lw=0.9, zorder=2)
    ax.plot([81.5, 81.5], [125.5, 124], color=GRAY, lw=0.9, zorder=2)
    arrow([(40, 124), (40, 122)], head=7)
    rectangle(4, 113.3, 72, 8.7, edge="#81949F", fill="#F1F5F7", radius=1.1)
    text(40, 120.1, "同酒对齐 · 按酒划分 · 风格分层", size=9.1, weight="bold")
    text(40, 117.2, "外层 3 折评价 / 内层 3 折选择", size=8.5)
    text(40, 114.6, "预处理与增强仅在训练内拟合；评估 / 全量设计分轨", size=8.0)

    panel(4, 67, 34, 43, "问题 1｜联合评分", BLUE)
    panel(42, 67, 34, 43, "问题 2｜稳定归因", TEAL)
    panel(4, 14, 72, 46, "问题 3｜风格生成与受约束迁移", GOLD)
    arrow([(33, 113.3), (33, 104)], BLUE)
    arrow([(71, 113.3), (71, 104)], TEAL)

    node(7, 98, 28, 6, "训练内插补 / 变换", BLUE, size=9)
    node(7, 87, 28, 7, "联合 z / 原始均值\n内层选择＋收缩凸集成", BLUE)
    node(7, 75, 13, 7, "原始 0–6\n共识等级", BLUE, size=8.5)
    node(22, 75, 13, 7, "独立保形\n预测区间", BLUE, size=8.5)
    node(
        7,
        68.3,
        28,
        3.7,
        "50维：评分 · 等级 · 区间",
        BLUE,
        size=8.0,
        weight="bold",
        fill="#E9F0F5",
    )
    arrow([(21, 98), (21, 94)], BLUE)
    arrow([(21, 87), (21, 84.5), (13.5, 84.5), (13.5, 82)], BLUE)
    arrow([(35, 101), (36.7, 101), (36.7, 78.5), (35, 78.5)], BLUE, head=7)
    arrow([(13.5, 75), (13.5, 72)], BLUE, head=7)
    arrow([(28.5, 75), (28.5, 72)], BLUE, head=7)

    node(45, 97, 28, 7, "秩网络 / TOM\n全数据描述 · 训练折复建", TEAL, size=8.5)
    node(45, 86, 28, 7, "训练折拟合 · 留出归因\nSHAP＋整模块置换", TEAL, size=8.5)
    node(
        45,
        75,
        28,
        7,
        f"{counts['candidates']} 个审定化学实体\n{counts['repetitions']} 轮分层 Bootstrap",
        TEAL,
        size=8.5,
    )
    node(
        45,
        68.3,
        28,
        3.7,
        f"50属性 × Top-3＝{counts['top3']}条",
        TEAL,
        size=8.0,
        weight="bold",
        fill="#E9F5F3",
    )
    arrow([(59, 97), (59, 93)], TEAL)
    arrow([(59, 86), (59, 82)], TEAL)
    arrow([(59, 75), (59, 72)], TEAL, head=7)

    # The Q3 generator and source-to-target transport are separate X-driven paths.
    arrow([(4, 117.7), (2, 117.7), (2, 52.2), (55.5, 52.2)], lw=0.9, head=0)
    text(0.9, 80, "折内训练 / 最终全量", size=7.8, color="#6F8089", rotation=90)
    arrow([(19.5, 52.2), (19.5, 50)], GOLD, head=7)
    arrow([(55.5, 52.2), (55.5, 50)], GOLD, head=7)
    node(7, 43, 25, 7, "经验边缘 Copula\n风格均值 / 协方差收缩", GOLD, size=8.3)
    node(
        7,
        30,
        25,
        9,
        f"Tripel / Kriek / Lambic\n3 × 120＝{counts['generated']} 个完整谱\n及 Q1 预测感官画像",
        GOLD,
        size=8.0,
    )
    arrow([(19.5, 43), (19.5, 39)], GOLD)
    node(38, 43, 35, 7, "Pils/Lager → Tripel\n高斯 OT＋L1 稀疏调整", GOLD, size=8.7)
    node(38, 31, 35, 7, "化学逐项约束\nQ1 均值与区间上界不增", GOLD, size=8.7)
    arrow([(55.5, 43), (55.5, 38)], GOLD)
    node(
        38,
        19,
        16,
        8.5,
        f"正式主搜索\n{counts['main']}/{counts['main']} 回退源谱",
        GOLD,
        size=8.2,
        weight="bold",
        fill="#FBF5E8",
    )
    node(
        57,
        19,
        16,
        8.5,
        f"独立全数据探索\n{counts['searched']} 候选\n{counts['feasible']}/{counts['explored']} 非零设计",
        GOLD,
        size=8.0,
        fill="#FBF5E8",
    )
    arrow([(55.5, 31), (55.5, 29.5), (46, 29.5), (46, 27.5)], GOLD, head=7)
    arrow([(55.5, 31), (55.5, 29.5), (65, 29.5), (65, 27.5)], GOLD, head=7)

    # Cross-question arrows distinguish model scoring from post-hoc interpretation.
    arrow([(21, 68.3), (21, 60)], BLUE, lw=1.4, head=9)
    text(
        21,
        63.9,
        "Q1 代理评分",
        size=8.0,
        color=BLUE,
        bbox=dict(fc="white", ec="none", pad=1.5),
    )
    arrow(
        [(73, 70.1), (78, 70.1), (78, 8), (76, 8)], TEAL, lw=0.95, dashed=True, head=7
    )
    text(
        78,
        42.5,
        "仅用于最终解释联表",
        size=7.6,
        color=TEAL,
        rotation=90,
        bbox=dict(fc="white", ec="none", pad=1),
    )

    rectangle(
        80.7, 14, 15.3, 108, edge="#AFBBC2", fill="#F7F9FA", lw=0.9, radius=1.2, z=0
    )
    text(88.35, 118.3, "统一检验", size=9.6, weight="bold", color="#5F737E")
    arrow([(76, 117.7), (80.7, 117.7)], head=7)
    for y, title, detail in [
        (108, "外层评价", "误差与覆盖\nW1 / 相关"),
        (91, "鲁棒性", "缺失与噪声"),
        (74, "敏感性", "λ / κ / 种子"),
        (57, "稳定性", "重采样\n相关替代性"),
        (40, "生成核验", "多样性 / 近邻\n逐项约束"),
        (23, "效率与审计", "运行与推断"),
    ]:
        text(88.35, y + 3.0, title, size=8.8, weight="bold", color="#5F737E")
        text(88.35, y - 1.8, detail, size=7.9, color="#657780")
        if y > 23:
            ax.plot([82.7, 94], [y - 8.8, y - 8.8], color="#DCE4E8", lw=0.6, zorder=1)

    node(
        4,
        3,
        92,
        8,
        "可追溯交付：评分卡 · Top-3 · 化学/感官画像 · 源代码与图表\n折外评价、全量设计评分、探索候选分别记录",
        BLUE,
        size=8.4,
        fill="#F1F5F7",
    )
    arrow([(19.5, 30), (19.5, 16), (40, 16), (40, 11)], GOLD, head=8)
    arrow([(46, 19), (46, 16), (40, 16)], GOLD, head=0)
    arrow([(65, 19), (65, 16), (40, 16)], GOLD, head=0)
    arrow([(88.35, 14), (88.35, 11)], head=7)
    FIGURES.mkdir(exist_ok=True, parents=True)
    stem = FIGURES / "fig36_technical_route"
    for extension in ("png", "pdf", "svg"):
        fig.savefig(
            stem.with_suffix(f".{extension}"),
            dpi=360,
            bbox_inches=None,
            metadata={"Title": "全文技术路线"} if extension != "png" else None,
        )
    plt.close(fig)
    from PIL import Image

    with Image.open(stem.with_suffix(".png")) as png:
        assert png.size == (2340, 3276) and all(
            abs(v - 360) < 0.01 for v in png.info["dpi"]
        )
    assert "<text" in stem.with_suffix(".svg").read_text("utf-8")
    print(
        "fig36_technical_route: PNG 2340×3276 at 360 dpi; PDF/SVG vector text; inputs",
        counts,
    )


if __name__ == "__main__":
    render()

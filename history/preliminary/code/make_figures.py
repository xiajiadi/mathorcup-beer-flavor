"""
make_figures.py —— 生成论文用图
================================
输出到 论文/图/，全部为 PNG（Word 直接可插）。

图 1  四模型平均 R² 对比（含基线）
图 2  46 个维度 R² 排名
图 3  苦度的 7×7 等级混淆矩阵
图 4  感官维度 × 化合物模块 热图
图 5  迁移前后感官画像对比
图 6  建图方式的稳健性（Q 与模块数）
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import ART, PKG  # noqa: E402
from tiny_plot import bar_chart, hbar_chart, heatmap, scatter_chart  # noqa: E402

FIG = PKG / "论文" / "图"


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    m = pd.read_csv(ART / "q1_metrics.csv")
    Y = pd.read_csv(ART / "Y_clean.csv")
    P = pd.read_csv(ART / "q1_pred.csv")

    # 图 1：四模型对比
    vals = [m.r2_baseline.mean(), m.r2_ridge.mean(), m.r2_tree.mean(), m.r2_gb.mean()]
    bar_chart(["均值基线", "岭回归", "随机森林", "梯度提升"],
              [("平均 R²", vals)], str(FIG / "fig1_models.png"),
              title="四种模型的平均 R²（5 折交叉验证，嵌套调参）", ylabel="R²",
              w=1000, h=640, bar_labels=True)

    # 图 2：维度排名
    s = m.sort_values("r2_gb", ascending=False)
    hbar_chart(s["target"].tolist(), s["r2_gb"].round(3).tolist(),
               str(FIG / "fig2_r2_rank.png"),
               title="46 个感官维度的预测 R²（梯度提升）", xlabel="R²",
               color=(68, 114, 192))

    # 图 3：混淆矩阵（苦度）
    c = "bitternes"
    y = Y[c].to_numpy(float)
    p = P[c + "__pred"].to_numpy(float)
    lo, hi = np.nanmin(y), np.nanmax(y)
    g1 = np.clip(np.rint((y - lo) / (hi - lo) * 6), 0, 6).astype(int)
    g2 = np.clip(np.rint((p - lo) / (hi - lo) * 6), 0, 6).astype(int)
    cm = np.zeros((7, 7), int)
    for a, b in zip(g1, g2):
        cm[a, b] += 1
    heatmap(cm, str(FIG / "fig3_confusion.png"),
            row_labels=[str(i) for i in range(7)],
            col_labels=[str(i) for i in range(7)],
            title="苦度：真实等级 × 预测等级", cmap="sequential", cell_text=True)

    # 图 4：模块 × 感官
    ms = pd.read_csv(ART / "q2_module_scores.csv")
    mat = ms.drop(columns=["module", "size"]).to_numpy()
    mods = [f"M{int(x)}" for x in ms["module"]]
    dims = list(ms.columns[2:])
    heatmap(mat.T, str(FIG / "fig4_module_sensory.png"),
            row_labels=dims, col_labels=mods,
            title="感官维度 × 化合物模块 的平均 |ρ|", cmap="sequential",
            cell_text=False, w=760)

    # 图 5：迁移前后感官画像
    pr = pd.read_csv(ART / "q3_sensory_profile.csv")
    top = pr.reindex(pr["delta"].abs().sort_values(ascending=False).index).head(12)
    bar_chart(top["target"].tolist(),
              [("迁移前", top["sensory_src"].tolist()),
               ("迁移后", top["sensory_after"].tolist())],
              str(FIG / "fig5_profile.png"),
              title="Pils/Lager→Tripel 迁移前后感官画像（变化最大的 12 维）",
              ylabel="预测感官分", w=1200, h=680)

    # 图 6：建图稳健性
    rb = pd.read_csv(ART / "x2_graph_robust.csv")
    bar_chart(rb["建图方式"].tolist(),
              [("模块度 Q", rb["Q"].tolist()),
               ("有效模块数/20", (rb["有效模块数"] / 20).round(3).tolist())],
              str(FIG / "fig6_graph_robust.png"),
              title="不同建图方式下的模块度与模块数（模块数已按 1/20 缩放）",
              ylabel="数值", w=1100, h=640)

    for f in sorted(FIG.glob("*.png")):
        print("生成:", f.name, f"{f.stat().st_size/1024:.0f} KB")


if __name__ == "__main__":
    main()

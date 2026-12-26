# AI辅助：OpenAI Codex（GPT-6.1-sol，OpenAI，2026-10-27）；详情由队伍自行汇总。
"""Publication figures from completed, immutable result files.

Run after q1/q2/q3 plotting, since their original plots use the same stems.
No predictive estimator is retrained. Descriptive PCA and an exact replay of
the documented target-distance statistics use the observed reference data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import colors as mc
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Ellipse, Rectangle
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from common import ARTIFACTS, TABLES, FIGURES, ROOT, savefig, set_style, write_json

SOURCES = TABLES / "publication_sources"
REVIEW = ROOT / "verification" / "publication_before"
MOD_COLORS = ["#24557A", "#299C95", "#D9A441", "#C46A5A", "#806BA6", "#6A858C"]
ORIGIN_COLORS = {
    "Hops": "#168D88",
    "Yeast": "#D5A337",
    "Malt": "#925C3B",
    "Wild flora": "#7568A5",
    "Spices": "#D56F52",
    "Others": "#6D8791",
    "unknown": "#B4BAC0",
    "Internal standard solution": "#383C42",
}
STYLE_COLORS = {
    "Tripel": "#D5A337",
    "Kriek": "#AE5264",
    "Lambic": "#7568A5",
    "Pils/Lager": "#3577A5",
}
GEN_STYLES = ("Tripel", "Kriek", "Lambic")
STYLE_MARKERS = {"Tripel": "o", "Kriek": "D", "Lambic": "^"}
MANIFEST = {}


def source_csv(frame, name):
    SOURCES.mkdir(parents=True, exist_ok=True)
    frame.to_csv(SOURCES / f"{name}.csv", index=False)


def export(fig, stem, inputs, semantics):
    REVIEW.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        old = FIGURES / f"{stem}.{ext}"
        dest = REVIEW / old.name
        if old.exists() and not dest.exists():
            shutil.copy2(old, dest)
    savefig(fig, stem)
    MANIFEST[stem] = {
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "inputs": {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in inputs
        },
        "semantics": semantics,
        "png_dpi": 300,
        "formats": ["png", "pdf", "svg"],
    }


def note(fig, text, y=0.025):
    fig.text(0.055, y, text, fontsize=8, ha="left", va="bottom", color="#54656E")


def q2_network():
    q2 = TABLES / "q2"
    modules = pd.read_csv(q2 / "q2_network_modules.csv")
    dictionary = pd.read_csv(TABLES / "feature_dictionary.csv")
    modules = modules.merge(
        dictionary[["field_name", "origin"]],
        left_on="feature",
        right_on="field_name",
        validate="one_to_one",
    )
    tom = (
        pd.read_csv(q2 / "q2_tom_beta6.csv", index_col=0)
        .loc[modules.feature, modules.feature]
        .to_numpy()
    )
    assert len(modules) == 231 and modules.module.nunique() == 29
    groups = list(modules.groupby("module", sort=True))
    cmap = {m: MOD_COLORS[i] if i < 6 else "#AEB8BE" for i, (m, _) in enumerate(groups)}
    pos = np.zeros((231, 2))
    fig, ax = plt.subplots(figsize=(8.2, 8.1))
    centers = []
    # Separate module discs; a deterministic sunflower layout keeps all nodes visible.
    for k, (module, group) in enumerate(groups[:6]):
        theta = np.deg2rad(100 - 60 * k)
        center = 3.05 * np.array([np.cos(theta), np.sin(theta)])
        radius = 0.43 + 0.11 * np.sqrt(len(group))
        centers.append((center, radius))
        ax.add_patch(
            Circle(
                center,
                radius + 0.13,
                fc=cmap[module],
                ec=cmap[module],
                alpha=0.065,
                lw=1.3,
            )
        )
        ix = group.sort_values("degree", ascending=False).index.to_numpy()
        angle = np.arange(len(ix)) * np.pi * (3 - np.sqrt(5)) + theta
        rad = radius * 0.92 * np.sqrt(np.arange(len(ix)) / max(len(ix) - 1, 1))
        pos[ix] = center + np.column_stack((rad * np.cos(angle), rad * np.sin(angle)))
        ax.text(
            center[0],
            center[1] + radius + 0.26,
            f"{module}  ·  n={len(group)}",
            color=cmap[module],
            fontsize=10.2,
            fontweight="bold",
            ha="center",
            va="bottom",
        )
    singletons = (
        modules[modules.module.isin([m for m, _ in groups[6:]])]
        .sort_values("module")
        .index.to_numpy()
    )
    for k, ix in enumerate(singletons):
        row, col = divmod(k, 5)
        pos[ix] = [(col - 2) * 0.27, 0.70 - row * 0.32]
        ax.text(
            pos[ix, 0],
            pos[ix, 1] - 0.11,
            str(modules.loc[ix, "module"])[1:],
            ha="center",
            va="top",
            fontsize=7.5,
            color="#677780",
        )
    ax.text(0, 1.03, "M07–M29", ha="center", fontsize=9, fontweight="bold")
    ax.text(
        0,
        -1.04,
        "23 个独立单点模块",
        ha="center",
        va="top",
        fontsize=8,
        color="#677780",
    )
    # Every node's three strongest links, union global top 3%; visual selection only.
    tri = np.triu_indices(231, 1)
    cutoff = np.quantile(tom[tri], 0.97)
    chosen = set(zip(tri[0][tom[tri] >= cutoff], tri[1][tom[tri] >= cutoff]))
    for i in range(231):
        js = np.argsort(np.where(np.arange(231) == i, -np.inf, tom[i]))[-3:]
        chosen.update((min(i, int(j)), max(i, int(j))) for j in js if tom[i, j] > 0)
    rows = []
    for i, j in sorted(chosen):
        same = modules.module.iloc[i] == modules.module.iloc[j]
        rows.append(
            {
                "source": modules.feature.iloc[i],
                "target": modules.feature.iloc[j],
                "tom": tom[i, j],
                "within_module": same,
            }
        )
    for same in (False, True):
        edge_rows = [
            (i, j)
            for i, j in sorted(chosen)
            if (modules.module.iloc[i] == modules.module.iloc[j]) == same
        ]
        segments = [[pos[i], pos[j]] for i, j in edge_rows]
        weights = np.array([tom[i, j] for i, j in edge_rows])
        if same:
            colors = [
                mc.to_rgba(
                    cmap[modules.module.iloc[i]], 0.11 + 0.34 * np.sqrt(tom[i, j])
                )
                for i, j in edge_rows
            ]
        else:
            colors = [mc.to_rgba("#8B999F", 0.025 + 0.10 * np.sqrt(w)) for w in weights]
        ax.add_collection(
            LineCollection(
                segments,
                colors=colors,
                linewidths=0.25 + 1.2 * np.sqrt(weights),
                zorder=1,
            )
        )
    sizes = 18 + 125 * (modules.degree.to_numpy() / modules.degree.max()) ** 0.7
    for module, group in groups:
        ix = group.index.to_numpy()
        ax.scatter(
            pos[ix, 0],
            pos[ix, 1],
            s=sizes[ix],
            c=cmap[module],
            edgecolors=[ORIGIN_COLORS.get(o, "#AEB8BE") for o in group.origin],
            linewidths=1.1,
            zorder=3,
        )
    for k, (module, group) in enumerate(groups[:6]):
        hub = group.degree.idxmax()
        center, radius = centers[k]
        # Hub is at each disc's centre by construction, with a white-backed label.
        label = str(modules.loc[hub, "display_name"])
        if len(label) > 26:
            label = label.replace(" ", "\n", 1)
        ax.annotate(
            label,
            pos[hub],
            xytext=(0, -20),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=8,
            bbox=dict(fc="white", ec="none", alpha=0.91, pad=1.7),
            zorder=5,
        )
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            ls="",
            mfc="white",
            mec=c,
            mew=1.4,
            label=o,
            markersize=6,
        )
        for o, c in ORIGIN_COLORS.items()
    ]
    fig.legend(
        handles=handles,
        title="节点描边：官方来源",
        loc="lower center",
        bbox_to_anchor=(0.5, 0.057),
        ncol=4,
        fontsize=7.8,
        title_fontsize=8.5,
        frameon=False,
        columnspacing=1.3,
    )
    ax.set(xlim=(-5, 5), ylim=(-4.7, 5))
    ax.set_aspect("equal")
    ax.axis("off")
    fig.suptitle(
        "231 项理化字段的共变网络",
        x=0.06,
        y=0.98,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )
    fig.text(
        0.06,
        0.928,
        "29 个原始模块  |  填充＝模块；大小随连接度增大；描边＝来源",
        fontsize=9,
    )
    note(
        fig,
        "边＝每节点最强 3 条 ∪ 全局 TOM 前 3%；β=6。单点属于模块划分结果，并非无相关。\n布局仅服务可读性，不代表化学距离；共变关系不等同于因果。",
        y=0.006,
    )
    fig.subplots_adjust(left=0.035, right=0.98, top=0.91, bottom=0.15)
    out = modules.copy()
    out["x"] = pos[:, 0]
    out["y"] = pos[:, 1]
    out["node_area_pt2"] = sizes
    source_csv(out, "fig14_nodes")
    source_csv(pd.DataFrame(rows), "fig14_displayed_edges")
    export(
        fig,
        "fig14_q2_network",
        [
            q2 / "q2_network_modules.csv",
            q2 / "q2_tom_beta6.csv",
            TABLES / "feature_dictionary.csv",
        ],
        "All 231 nodes, all 29 modules. Display edge sparsification does not alter modules or modelling. Area is full weighted degree; edge strength is TOM.",
    )


def q2_tom():
    q2 = TABLES / "q2"
    modules = pd.read_csv(q2 / "q2_network_modules.csv")
    dictionary = pd.read_csv(TABLES / "feature_dictionary.csv").set_index("field_name")
    tom = pd.read_csv(q2 / "q2_tom_beta6.csv", index_col=0)
    order = []
    bounds = []
    for mod, g in modules.groupby("module", sort=True):
        names = g.feature.tolist()
        if len(names) > 2:
            sub = tom.loc[names, names].to_numpy()
            dist = np.clip(1 - sub, 0, 1)
            np.fill_diagonal(dist, 0)
            names = [
                names[i]
                for i in leaves_list(
                    linkage(
                        squareform(dist, checks=False),
                        method="average",
                        optimal_ordering=True,
                    )
                )
            ]
        bounds.append((mod, len(order), len(names)))
        order.extend(names)
    lut = modules.set_index("feature").module
    group_colors = {
        m: MOD_COLORS[i] if i < 6 else "#ADB7BD" for i, (m, _, _) in enumerate(bounds)
    }
    fig = plt.figure(figsize=(7.2, 7.7))
    gs = fig.add_gridspec(
        3,
        2,
        width_ratios=[1, 0.035],
        height_ratios=[0.025, 0.025, 1],
        left=0.08,
        right=0.88,
        top=0.865,
        bottom=0.16,
        hspace=0.015,
        wspace=0.065,
    )
    for row, kind in [(0, "module"), (1, "origin")]:
        ax = fig.add_subplot(gs[row, 0])
        cs = [
            group_colors[lut[n]]
            if kind == "module"
            else ORIGIN_COLORS.get(dictionary.loc[n, "origin"], "#ADB7BD")
            for n in order
        ]
        ax.imshow(np.array([mc.to_rgba(c) for c in cs])[None, :, :], aspect="auto")
        ax.set_axis_off()
        ax.text(
            -0.015,
            0.5,
            "模块" if row == 0 else "来源",
            ha="right",
            va="center",
            transform=ax.transAxes,
            fontsize=8,
        )
    ax = fig.add_subplot(gs[2, 0])
    image = ax.imshow(
        tom.loc[order, order],
        cmap="YlOrBr",
        norm=mc.PowerNorm(gamma=0.5, vmin=0, vmax=1),
        interpolation="nearest",
        rasterized=True,
    )
    for mod, start, n in bounds:
        if n > 1:
            ax.add_patch(
                Rectangle(
                    (start - 0.5, start - 0.5),
                    n,
                    n,
                    fill=False,
                    lw=1.15,
                    ec=group_colors[mod],
                )
            )
            if n >= 15:
                ax.text(
                    start + n * 0.5,
                    start + n * 0.5,
                    f"{mod}\nn={n}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white",
                    bbox=dict(fc=group_colors[mod], ec="none", pad=2, alpha=0.9),
                )
    major = [(m, s, n) for m, s, n in bounds if n > 2]
    ax.set_xticks(
        [s + (n - 1) / 2 for _, s, n in major], [m for m, _, _ in major], fontsize=8
    )
    ax.set_yticks(
        [s + (n - 1) / 2 for _, s, n in major], [m for m, _, _ in major], fontsize=8
    )
    ax.set_xlabel("同一字段顺序：模块分块，模块内平均连接聚类", fontsize=9)
    cax = fig.add_subplot(gs[2, 1])
    cb = fig.colorbar(image, cax=cax, ticks=[0, 0.01, 0.05, 0.1, 0.25, 0.5, 1])
    cb.ax.tick_params(labelsize=8)
    cb.set_label("TOM（原始数值）", fontsize=9)
    fig.suptitle(
        "拓扑重叠与模块边界", x=0.08, y=0.97, ha="left", fontsize=15, fontweight="bold"
    )
    fig.text(0.08, 0.927, "全 231×231 矩阵 · β=6 · 29 个模块原样保留", fontsize=9)
    handles = [
        Line2D([], [], marker="s", ls="", color=c, label=o, markersize=5)
        for o, c in ORIGIN_COLORS.items()
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.49, 0.055),
        ncol=4,
        frameon=False,
        fontsize=7.2,
        columnspacing=1,
    )
    note(
        fig,
        "颜色采用平方根归一化以显示弱连接；色标仍为原始 TOM。M07–M29 为右下角 23 个单点模块。",
        y=0.014,
    )
    source_csv(
        pd.DataFrame(
            {
                "order": np.arange(1, 232),
                "feature": order,
                "module": [lut[n] for n in order],
                "origin": [dictionary.loc[n, "origin"] for n in order],
            }
        ),
        "fig15_order",
    )
    export(
        fig,
        "fig15_q2_corr_heatmap",
        [
            q2 / "q2_network_modules.csv",
            q2 / "q2_tom_beta6.csv",
            TABLES / "feature_dictionary.csv",
        ],
        "Raw TOM matrix, PowerNorm gamma=.5. Two annotation strips: module and official origin. Ordering changes display only.",
    )


def load_context():
    with np.load(ARTIFACTS / "data_bundle.npz", allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    imp = SimpleImputer(strategy="median")
    x = imp.fit_transform(d["X_raw"])
    scaler = StandardScaler()
    scaled = scaler.fit_transform(x)
    pca = PCA(n_components=2, svd_solver="full").fit(scaled)
    return d, x, imp, scaler, pca


def distribution_ellipse(ax, xy, color, dashed=False):
    if len(xy) < 3:
        return
    cov = np.cov(xy, rowvar=False)
    vals, vecs = np.linalg.eigh(cov)
    ix = np.argsort(vals)[::-1]
    vals = vals[ix]
    vecs = vecs[:, ix]
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    w, h = 2 * np.sqrt(np.maximum(vals, 0) * 5.991464547)
    ax.add_patch(
        Ellipse(
            xy.mean(axis=0),
            w,
            h,
            angle=angle,
            fc="none" if dashed else color,
            ec=color,
            alpha=0.7 if dashed else 0.075,
            lw=1.3,
            ls="--" if dashed else "-",
            zorder=0,
        )
    )


def landscape(ctx):
    d, x, imp, scaler, pca = ctx
    generated = pd.read_csv(ARTIFACTS / "q3_generated.csv")
    real = pca.transform(scaler.transform(x))
    gen = pca.transform(
        scaler.transform(imp.transform(generated[d["feature_names"]].to_numpy(float)))
    )
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    other_styles = ~np.isin(d["styles"], GEN_STYLES)
    ax.scatter(
        real[other_styles, 0],
        real[other_styles, 1],
        s=13,
        color="#B3BBC1",
        alpha=0.4,
        linewidths=0,
        label=f"其他风格实测（n={other_styles.sum()}）",
    )
    rows = []
    for style in GEN_STYLES:
        mask = d["styles"] == style
        gm = generated["style"].eq(style).to_numpy()
        color = STYLE_COLORS[style]
        distribution_ellipse(ax, real[mask], color)
        distribution_ellipse(ax, gen[gm], color, True)
        ax.scatter(
            gen[gm, 0],
            gen[gm, 1],
            s=23,
            facecolors="none",
            edgecolors=color,
            marker=STYLE_MARKERS[style],
            alpha=0.5,
            lw=0.7,
            label=f"{style} 生成（n={gm.sum()}）",
        )
        ax.scatter(
            real[mask, 0],
            real[mask, 1],
            s=37,
            color=color,
            marker=STYLE_MARKERS[style],
            ec="white",
            lw=0.5,
            label=f"{style} 实测（n={mask.sum()}）",
            zorder=3,
        )
    for source, coords, styles, ids in [
        ("observed", real, d["styles"], d["beers"]),
        ("generated", gen, generated["style"], generated["sample"]),
    ]:
        rows.extend(
            {"kind": source, "style": s, "sample": i, "PC1": c[0], "PC2": c[1]}
            for c, s, i in zip(coords, styles, ids)
        )
    ax.set_xlabel(f"化学 PC1（解释方差 {pca.explained_variance_ratio_[0]:.1%}）")
    ax.set_ylabel(f"化学 PC2（解释方差 {pca.explained_variance_ratio_[1]:.1%}）")
    ax.axhline(0, color="#DCE3E7", lw=0.5, zorder=0)
    ax.axvline(0, color="#DCE3E7", lw=0.5, zorder=0)
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(0.04, -0.18),
        ncol=3,
        fontsize=7.2,
        frameon=False,
        labelspacing=0.6,
        columnspacing=1.0,
    )
    fig.suptitle(
        "真实与生成啤酒的化学风格景观",
        x=0.09,
        y=0.97,
        ha="left",
        fontsize=14,
        fontweight="bold",
    )
    note(
        fig,
        "PCA 仅在 250 条真实化学数据上拟合，231 字段中位数插补后标准化；生成样本只做变换。\n椭圆＝χ²(df=2, .95)×样本协方差的描述性分布轮廓，非均值置信区间；不证明风格可判别。",
        y=0.015,
    )
    fig.subplots_adjust(left=0.12, right=0.98, top=0.9, bottom=0.30)
    source_csv(pd.DataFrame(rows), "fig26_coordinates")
    source_csv(
        pd.DataFrame(
            {
                "feature": d["feature_names"],
                "imputation_median": imp.statistics_,
                "standard_mean": scaler.mean_,
                "standard_sd": scaler.scale_,
                "PC1_loading": pca.components_[0],
                "PC2_loading": pca.components_[1],
            }
        ),
        "fig26_pca_transform",
    )
    export(
        fig,
        "fig26_q3_style_comparison",
        [ARTIFACTS / "data_bundle.npz", ARTIFACTS / "q3_generated.csv"],
        "Descriptive unsupervised PCA fitted to real X only. Solid observed, open generated. Ellipses are covariance distribution contours, not confidence intervals.",
    )


def chemical_fingerprints(ctx):
    d, x, imp, scaler, pca = ctx
    gen = pd.read_csv(ARTIFACTS / "q3_generated.csv")
    dictionary = (
        pd.read_csv(TABLES / "feature_dictionary.csv")
        .set_index("field_name")
        .loc[d["feature_names"]]
        .reset_index()
    )
    rank = {name: i for i, name in enumerate(ORIGIN_COLORS)}
    dictionary["origin_order"] = dictionary.origin.map(rank)
    dictionary = dictionary.sort_values(
        ["origin_order", "display_name", "field_name"]
    ).reset_index(drop=True)
    dictionary["fingerprint_index"] = np.arange(1, 232)
    order = [list(d["feature_names"]).index(n) for n in dictionary.field_name]
    observed_z = scaler.transform(x)[:, order]
    generated_z = scaler.transform(
        imp.transform(gen[d["feature_names"]].to_numpy(float))
    )[:, order]
    angles = np.arange(231) * 2 * np.pi / 231
    width = 2 * np.pi / 231 * 0.98
    fig = plt.figure(figsize=(6.9, 7.8))
    gs = fig.add_gridspec(
        2, 2, left=0.045, right=0.965, top=0.87, bottom=0.18, hspace=0.24, wspace=0.10
    )
    axes = [fig.add_subplot(gs[i // 2, i % 2], projection="polar") for i in range(3)]
    divergent = plt.get_cmap("RdBu_r")
    teal = plt.get_cmap("GnBu")
    normal = mc.Normalize(-2, 2)
    sdnormal = mc.Normalize(0, 2)
    rows = []
    for ax, style in zip(axes, GEN_STYLES):
        mask = d["styles"] == style
        gm = gen["style"].eq(style).to_numpy()
        mean_real = observed_z[mask].mean(axis=0)
        mean_gen = generated_z[gm].mean(axis=0)
        obs_sd = np.std(x[:, order], axis=0, ddof=1)
        gsd = np.std(
            imp.transform(gen.loc[gm, d["feature_names"]].to_numpy(float))[:, order],
            axis=0,
            ddof=1,
        )
        ratio = np.divide(gsd, obs_sd, out=np.full(231, np.nan), where=obs_sd > 1e-12)
        for bottom, values, cmap, norm in [
            (1.26, mean_real, divergent, normal),
            (0.95, mean_gen, divergent, normal),
            (0.64, ratio, teal, sdnormal),
        ]:
            colors = [cmap(norm(v)) if np.isfinite(v) else "#DDE2E5" for v in values]
            ax.bar(
                angles,
                np.repeat(0.29, 231),
                bottom=bottom,
                width=width,
                color=colors,
                ec="none",
                align="edge",
            )
        for origin, group in dictionary.groupby("origin", sort=False):
            start = int(group.index.min())
            n = len(group)
            center = (start + n / 2) * 2 * np.pi / 231
            ax.bar(
                start * 2 * np.pi / 231,
                0.035,
                bottom=1.59,
                width=n * 2 * np.pi / 231,
                align="edge",
                color=ORIGIN_COLORS[origin],
                ec="none",
            )
            if n >= 12:
                ax.text(
                    center,
                    1.76,
                    origin,
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    color=ORIGIN_COLORS[origin],
                )
        ax.set_theta_direction(-1)
        ax.set_theta_offset(np.pi / 2)
        ax.set_ylim(0, 1.92)
        ax.set_axis_off()
        ax.text(
            0.5,
            0.5,
            f"{style}\n实测 n={mask.sum()}\n生成 n={gm.sum()}",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=9,
            fontweight="bold",
        )
        correlation = np.corrcoef(mean_real, mean_gen)[0, 1]
        ax.text(
            0.5,
            -0.04,
            f"均值指纹 Pearson r={correlation:.3f}",
            transform=ax.transAxes,
            ha="center",
            fontsize=8.5,
        )
        for j, record in dictionary.iterrows():
            rows.append(
                {
                    "style": style,
                    "fingerprint_index": j + 1,
                    "field": record.field_name,
                    "display_name": record.display_name,
                    "origin": record.origin,
                    "real_mean_z": mean_real[j],
                    "generated_mean_z": mean_gen[j],
                    "generated_sd_over_all_real_sd": ratio[j],
                }
            )
    fig.suptitle(
        "全 231 字段化学指纹",
        x=0.045,
        y=0.99,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )
    fig.text(
        0.045,
        0.925,
        "外环：真实均值 z ｜ 中环：生成均值 z ｜ 内环：生成标准差 / 全体真实标准差",
        fontsize=8.5,
    )
    key = fig.add_subplot(gs[1, 1])
    key.axis("off")
    key.text(0.02, 0.97, "色标与官方来源", fontsize=10, fontweight="bold", va="top")
    cax = key.inset_axes([0.08, 0.76, 0.82, 0.05])
    cb = fig.colorbar(
        plt.cm.ScalarMappable(norm=normal, cmap=divergent),
        cax=cax,
        orientation="horizontal",
        extend="both",
        ticks=[-2, -1, 0, 1, 2],
    )
    cb.ax.tick_params(labelsize=8)
    cb.set_label("相对真实总体的 z（颜色截于 ±2）", fontsize=8)
    cax = key.inset_axes([0.08, 0.46, 0.82, 0.05])
    cb = fig.colorbar(
        plt.cm.ScalarMappable(norm=sdnormal, cmap=teal),
        cax=cax,
        orientation="horizontal",
        extend="max",
        ticks=[0, 0.5, 1, 1.5, 2],
    )
    cb.ax.tick_params(labelsize=8)
    cb.set_label("标准差比（颜色截于 2）", fontsize=8)
    handles = [
        Line2D(
            [],
            [],
            marker="s",
            ls="",
            color=color,
            markersize=5,
            label="内标溶液" if origin == "Internal standard solution" else origin,
        )
        for origin, color in ORIGIN_COLORS.items()
    ]
    key.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.02, -0.03),
        ncol=2,
        fontsize=8,
        frameon=False,
        columnspacing=0.8,
        handletextpad=0.4,
    )
    note(
        fig,
        "每个径向扇区对应一个字段，按来源分组、组内名称排序，保留全部物理/派生/内标字段。\nz 依据真实 250 条中位数插补后均值/标准差；零真实方差字段的标准差比记缺失（灰色）。\n颜色饱和不截断图源数值；完整字段与单位见图源 CSV。",
        y=0.012,
    )
    source_csv(pd.DataFrame(rows), "fig33_chemical_fingerprints")
    source_csv(dictionary, "fig33_field_order")
    export(
        fig,
        "fig33_chemical_fingerprints",
        [
            ARTIFACTS / "data_bundle.npz",
            ARTIFACTS / "q3_generated.csv",
            TABLES / "feature_dictionary.csv",
        ],
        "All 231 fields. Outside real mean standardized by real data; middle generated mean; inside generated SD/all-real SD. Color saturation only, no numeric truncation in CSV. Fields with zero all-real SD have undefined SD ratio.",
    )


def sensory_fingerprints(ctx):
    d, *_ = ctx
    profile = pd.read_csv(ARTIFACTS / "q3_sensory_profile.csv")
    targets = d["target_names"]
    columns = [f"pred_raw_{t}" for t in targets]
    if len(profile) != 360 or not set(columns).issubset(profile):
        raise RuntimeError(
            "Final Q3 sensory profiles required: 360 rows and all 50 raw predictions"
        )
    fullfit = np.load(ARTIFACTS / "q1_fullfit_predictions.npz")["raw"]
    target_dict = pd.read_csv(TABLES / "q2/q2_target_dictionary.csv").set_index(
        "target"
    )
    # Polar small multiples retain all 50 dimensions and a common 0–6 radial scale.
    # Numeric keys avoid shrinking fifty long sensory names into unreadable labels.
    fig = plt.figure(figsize=(6.9, 8.0))
    gs = fig.add_gridspec(
        2, 2, left=0.07, right=0.94, top=0.86, bottom=0.16, hspace=0.42, wspace=0.35
    )
    axes = [fig.add_subplot(gs[i // 2, i % 2], projection="polar") for i in range(3)]
    ix = np.arange(50) * 2 * np.pi / 50
    closed = np.r_[ix, 2 * np.pi]
    rows = []

    def loop(values):
        return np.r_[values, values[0]]

    for ax, style in zip(axes, GEN_STYLES):
        mask = d["styles"] == style
        gg = profile.loc[profile["style"].eq(style), columns].to_numpy(float)
        obs = d["y_raw"][mask].mean(axis=0)
        pred = fullfit[mask].mean(axis=0)
        gm = gg.mean(axis=0)
        low, high = np.quantile(gg, [0.1, 0.9], axis=0)
        color = STYLE_COLORS[style]
        ax.fill_between(
            closed,
            loop(low),
            loop(high),
            color=color,
            alpha=0.16,
            lw=0,
            label="生成预测 10%–90% 分位带",
        )
        ax.plot(
            closed, loop(obs), color="#263944", lw=1.0, ls="--", label="真实专家均值"
        )
        ax.plot(
            closed,
            loop(pred),
            color="#688B99",
            lw=1.2,
            ls=":",
            label="真实酒 Q1 全量拟合预测",
        )
        ax.plot(closed, loop(gm), color=color, lw=1.5, label="生成酒 Q1 预测均值")
        ax.set_theta_direction(-1)
        ax.set_theta_offset(np.pi / 2)
        ax.set_ylim(0, 6)
        ax.set_yticks([2, 4, 6])
        ax.set_yticklabels(["2", "4", "6"], fontsize=7, color="#7E8B92")
        ax.set_rlabel_position(292)
        ax.set_xticks(ix, [str(j) for j in range(1, 51)], fontsize=7.7)
        ax.tick_params(axis="x", pad=8)
        for tick, angle in zip(ax.get_xticklabels(), np.degrees(ix)):
            rotation = -angle
            while rotation < -90:
                rotation += 180
            tick.set_rotation(rotation)
            tick.set_rotation_mode("anchor")
            tick.set_horizontalalignment("center")
            tick.set_verticalalignment("center")
        ax.grid(lw=0.45, alpha=0.6)
        ax.set_title(
            f"{style}  |  n={mask.sum()} / {len(gg)}",
            fontsize=10,
            fontweight="bold",
            pad=18,
        )
        for a, b in [(1, 5), (6, 10), (11, 15), (16, 20), (21, 25), (26, 30), (31, 50)]:
            start = (a - 1) * 2 * np.pi / 50
            width = (b - a + 1) * 2 * np.pi / 50
            ax.bar(
                start,
                0.08,
                bottom=5.92,
                width=width,
                align="edge",
                color="#C4CED3" if a <= 30 else "#8C9FA8",
                alpha=0.3,
                ec="white",
                lw=0.6,
                zorder=0,
            )
        rows.extend(
            {
                "style": style,
                "target_index": j + 1,
                "target": t,
                "display_name": target_dict.loc[t, "display_name"],
                "observed_raw_mean": obs[j],
                "real_q1_fullfit_mean": pred[j],
                "generated_q1_raw_mean": gm[j],
                "generated_q1_q10": low[j],
                "generated_q1_q90": high[j],
            }
            for j, t in enumerate(targets)
        )
    key = fig.add_subplot(gs[1, 1])
    key.axis("off")
    key.text(0, 0.97, "读图索引", fontsize=11, fontweight="bold", va="top")
    key.text(
        0,
        0.83,
        "径向刻度：原始评分 0–6\n编号按附件全部 50 属性顺序\n样本数 n：真实 / 生成\n\n1–5 / 16–20    麦芽\n6–10 / 21–25  酒花\n11–15 / 26–30 酯香\n前组为香气，后组为味觉\n31–50 基础口感、缺陷及其他",
        fontsize=8.3,
        linespacing=1.35,
        va="top",
    )
    handles, labels = axes[0].get_legend_handles_labels()
    key.legend(
        handles,
        labels,
        loc="lower left",
        bbox_to_anchor=(-0.05, -0.22),
        ncol=1,
        frameon=False,
        fontsize=8,
    )
    fig.suptitle(
        "三风格的完整感官指纹",
        x=0.09,
        y=0.98,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )
    note(
        fig,
        "所有曲线使用同一 0–6 刻度；数字对应附件原始属性顺序，完整名称见图源 CSV。\n生成曲线与分位带均为 Q1 预测，非实测感官结果；带为样本分位数，非置信区间。\n真实酒预测来自全量设计模型，用于识别模型偏差，不作为泛化成绩；外层检验见 Q1。",
        y=0.012,
    )
    source_csv(pd.DataFrame(rows), "fig34_sensory_fingerprints")
    export(
        fig,
        "fig34_sensory_fingerprints",
        [
            ARTIFACTS / "data_bundle.npz",
            ARTIFACTS / "q1_fullfit_predictions.npz",
            ARTIFACTS / "q3_sensory_profile.csv",
        ],
        "All 50 original sensory dimensions, original 0–6 raw mean scale. Observed real means vs full-design Q1 real predictions vs generated Q1 predictions. Bands are generated-sample quantiles, not CIs.",
    )


def twelve_cards(ctx):
    d, *_ = ctx
    scores = pd.read_csv(TABLES / "q1_all_scores.csv")
    targets = d["target_names"]
    ix = np.arange(1, 51)
    chosen = scores.loc[scores.beer.isin(range(1, 13))].copy()
    assert len(chosen) == 600 and chosen.groupby("beer").size().eq(50).all()
    fig, axes = plt.subplots(4, 3, figsize=(7.0, 9.2), sharex=True, sharey=True)
    for beer, ax in zip(range(1, 13), axes.flat):
        frame = chosen[chosen.beer == beer].set_index("target").loc[targets]
        ax.plot(ix, frame.observed_raw_mean, color="#263944", lw=0.8, alpha=0.85)
        ax.plot(ix, frame.oof_raw_mean, color="#C46A5A", lw=0.9, ls="--")
        ax.plot(ix, frame.fullfit_raw_mean, color="#299C95", lw=0.9, ls=":")
        style = str(frame["style"].iloc[0])
        ax.set_title(
            f"Beer {beer:02d} · {style}",
            fontsize=8.5,
            loc="left",
            pad=5,
            fontweight="bold",
        )
        ax.set_xlim(0.5, 50.5)
        ax.set_ylim(0, 6)
        ax.set_yticks([0, 3, 6])
        ax.set_xticks([1, 16, 31, 50])
        ax.tick_params(labelsize=8)
        ax.axvline(15.5, color="#DCE3E7", lw=0.6)
        ax.axvline(30.5, color="#DCE3E7", lw=0.6)
        ax.grid(axis="y", alpha=0.4)
    fig.supylabel("原始感官评分（0–6）", x=0.025, fontsize=9)
    fig.supxlabel(
        "50 个感官属性（1–15 香气；16–30 味觉；31–50 其他）", y=0.095, fontsize=9
    )
    handles = [
        Line2D([], [], color="#263944", lw=1, label="真实专家均值"),
        Line2D([], [], color="#C46A5A", lw=1, ls="--", label="OOF 留出预测"),
        Line2D([], [], color="#299C95", lw=1, ls=":", label="全量设计预测（卡片填写）"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.94),
        ncol=3,
        frameon=False,
        fontsize=8,
    )
    fig.suptitle(
        "官方 Beer 1–12 品评卡画像",
        x=0.08,
        y=0.98,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )
    note(
        fig,
        "按真实 beer ID=1…12 精确匹配；每卡显示全部 50 维。实线为实测均值，虚线为该酒的外层留出预测。\n点线来自全量模型供设计与附件填写，不代表留出性能；完整数值见图源与正式工作簿。",
        y=0.014,
    )
    fig.subplots_adjust(
        left=0.085, right=0.985, top=0.875, bottom=0.155, wspace=0.17, hspace=0.37
    )
    chosen["target_index"] = chosen.target.map(
        {t: j + 1 for j, t in enumerate(targets)}
    )
    source_csv(
        chosen.sort_values(["beer", "target_index"]), "fig35_official_twelve_cards"
    )
    export(
        fig,
        "fig35_official_twelve_cards",
        [TABLES / "q1_all_scores.csv"],
        "Official beer IDs 1–12, all 50 targets each. Real raw means, held-out OOF predictions, and distinct fullfit design predictions. Fullfit never treated as validation.",
    )


def migration_trajectories(ctx):
    import joblib

    d, x, imp, scaler, pca = ctx
    migration = pd.read_csv(ARTIFACTS / "q3_migration.csv")
    selected = migration.loc[
        (migration.method == "gaussian_ot_sparse")
        & (migration.variant == "strict_nonincrease")
    ].sort_values("beer")
    assert len(selected) == 11, "Need 11 final sparse-OT strict endpoints"
    profile = pd.read_csv(ARTIFACTS / "q3_migration_sensory_profile.csv")
    assert len(profile) == 66, "Final complete sensory join required"
    lookup = {int(beer): i for i, beer in enumerate(d["beers"])}
    source = x[[lookup[int(b)] for b in selected.beer]]
    endpoint = selected[d["feature_names"]].to_numpy(float)
    max_change = np.max(np.abs(endpoint - source), axis=1)
    n_changed = int((max_change > 1e-10).sum())
    alpha = np.linspace(0, 1, 11)
    path = (1 - alpha[:, None, None]) * source[None, :, :] + alpha[
        :, None, None
    ] * endpoint[None, :, :]
    matrix = path.reshape(-1, 231)
    scaled = scaler.transform(matrix)
    coords = pca.transform(scaled).reshape(11, 11, 2)
    # A true predictor evaluation on every diagnostic interpolation point.
    predictor = joblib.load(ARTIFACTS / "q1_predictor.joblib")
    pred = predictor.predict(matrix)["raw"].reshape(11, 11, 50)
    saved = (
        profile.loc[
            (profile.method == "gaussian_ot_sparse")
            & (profile.variant == "strict_nonincrease")
        ]
        .set_index("beer")
        .loc[selected.beer]
    )
    saved_after = saved[[f"after_raw_{t}" for t in d["target_names"]]].to_numpy(float)
    saved_source = saved[[f"source_raw_{t}" for t in d["target_names"]]].to_numpy(float)
    if not (
        np.allclose(pred[-1], saved_after, rtol=1e-8, atol=1e-8)
        and np.allclose(pred[0], saved_source, rtol=1e-8, atol=1e-8)
    ):
        raise RuntimeError(
            "Recomputed trajectory endpoints disagree with final Q3 sensory profiles"
        )
    target_mask = d["styles"] == "Tripel"
    src_mask = d["styles"] == "Pils/Lager"
    target_center = scaler.transform(x[target_mask]).mean(axis=0)
    source_center = scaler.transform(x[src_mask]).mean(axis=0)
    target_chem = np.sqrt(np.mean((scaled - target_center) ** 2, axis=1)).reshape(
        11, 11
    )
    source_chem = np.sqrt(np.mean((scaled - source_center) ** 2, axis=1)).reshape(
        11, 11
    )
    ys = np.std(d["y_raw"], axis=0, ddof=1)
    ys = np.where(ys > 1e-12, ys, 1)
    target_sens = np.sqrt(
        np.mean(((pred - d["y_raw"][target_mask].mean(axis=0)) / ys) ** 2, axis=2)
    )
    real = pca.transform(scaler.transform(x))
    colors = plt.get_cmap("viridis")(np.linspace(0.12, 0.87, 11))
    fig = plt.figure(figsize=(6.9, 7.7))
    gs = fig.add_gridspec(
        2,
        2,
        height_ratios=[1.5, 1],
        left=0.09,
        right=0.97,
        top=0.84,
        bottom=0.22,
        wspace=0.34,
        hspace=0.60,
    )
    ax = fig.add_subplot(gs[0, :])
    b = fig.add_subplot(gs[1, 0])
    c = fig.add_subplot(gs[1, 1])
    ax.scatter(real[:, 0], real[:, 1], s=8, color="#BAC3C8", alpha=0.35, lw=0)
    for mask, color, label in [
        (src_mask, STYLE_COLORS["Pils/Lager"], "Pils/Lager 实测"),
        (target_mask, STYLE_COLORS["Tripel"], "Tripel 实测"),
    ]:
        distribution_ellipse(ax, real[mask], color)
        ax.scatter(
            real[mask, 0],
            real[mask, 1],
            s=21,
            color=color,
            label=label,
            alpha=0.75,
            lw=0,
        )
    for j, (beer, color) in enumerate(zip(selected.beer, colors)):
        ax.plot(coords[:, j, 0], coords[:, j, 1], color=color, lw=1, alpha=0.8)
        ax.scatter(
            *coords[-1, j],
            s=48,
            marker="*",
            color=color,
            ec="#3F4A50",
            lw=0.35,
            zorder=5,
        )
        ax.annotate(
            "",
            xy=coords[-1, j],
            xytext=coords[-2, j],
            arrowprops=dict(arrowstyle="->", color=color, lw=1),
        )
        b.plot(alpha, target_chem[:, j], color="#D5A337", alpha=0.25, lw=0.8)
        c.plot(
            alpha, target_sens[:, j], color=STYLE_COLORS["Tripel"], alpha=0.25, lw=0.8
        )
    b.plot(
        alpha,
        target_chem.mean(axis=1),
        "o-",
        color="#D5A337",
        ms=3,
        lw=1.8,
        label="到 Tripel 化学中心",
    )
    b.plot(
        alpha,
        source_chem.mean(axis=1),
        "s--",
        color=STYLE_COLORS["Pils/Lager"],
        ms=3,
        lw=1.2,
        label="到 Pils/Lager 化学中心",
    )
    c.plot(
        alpha,
        target_sens.mean(axis=1),
        "o-",
        color=STYLE_COLORS["Tripel"],
        ms=3,
        lw=1.8,
    )
    ax.set_xlabel(f"真实化学 PC1（{pca.explained_variance_ratio_[0]:.1%}）", fontsize=9)
    ax.set_ylabel(f"真实化学 PC2（{pca.explained_variance_ratio_[1]:.1%}）", fontsize=9)
    ax.set_title(
        "(a) 11 个约束端点（全部原样回退）"
        if n_changed == 0
        else "(a) 11 条最终迁移路径",
        loc="left",
        fontsize=10,
        fontweight="bold",
    )
    ax.scatter(
        [],
        [],
        marker="*",
        color="#7F8B93",
        label="最终端点（回退源酒）" if n_changed == 0 else "最终约束端点",
    )
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    if n_changed == 0:
        ax.text(
            0.02,
            0.035,
            "11/11 端点等于源酒：预设网格未找到满足 5 项均值与上界不增的正 α。",
            transform=ax.transAxes,
            fontsize=8.1,
            va="bottom",
            bbox=dict(fc="white", ec="none", alpha=0.9, pad=2),
        )
    for axis in (b, c):
        axis.set_xlim(0, 1)
        axis.set_xticks([0, 0.5, 1])
        axis.set_xlabel("线性插值系数 α", fontsize=9)
        axis.grid(alpha=0.4)
        axis.tick_params(labelsize=8)
    b.set_title("(b) 化学中心距离", loc="left", fontsize=10, fontweight="bold")
    b.set_ylabel("标准化 RMS 距离", fontsize=8)
    b.legend(fontsize=8, frameon=False)
    c.set_title("(c) 感官目标距离", loc="left", fontsize=10, fontweight="bold")
    c.set_ylabel("50 维 Q1 预测的标准化 RMS", fontsize=8)
    fig.suptitle(
        "Pils/Lager → Tripel：双重感官约束下的回退"
        if n_changed == 0
        else "Pils/Lager → Tripel：约束端点与迁移诊断",
        x=0.09,
        y=0.98,
        ha="left",
        fontsize=14,
        fontweight="bold",
    )
    fig.text(
        0.09,
        0.925,
        "稀疏高斯 OT · strict_nonincrease · 全部 11 个源酒；下方粗线为均值、细线为个体",
        fontsize=9,
    )
    note(
        fig,
        "α=0 为源酒，α=1 为最终约束候选（星形）；中间点为字段尺度线性插值，仅用于诊断，不视为额外可行配方。\n化学距离按全部 231 字段的真实标准差归一；感官距离到真实 Tripel 专家均值，按真实 50 维标准差归一。\n感官值均由全量设计模型沿实际插值重新预测；此图不使用分类器概率，也不宣称路径单调改善。",
        y=0.013,
    )
    rows = []
    for k, a in enumerate(alpha):
        for j, beer in enumerate(selected.beer):
            rows.append(
                {
                    "beer": beer,
                    "alpha": a,
                    "PC1": coords[k, j, 0],
                    "PC2": coords[k, j, 1],
                    "rms_to_target_chem": target_chem[k, j],
                    "rms_to_source_chem": source_chem[k, j],
                    "rms_to_target_sensory": target_sens[k, j],
                }
            )
    source_csv(pd.DataFrame(rows), "fig29_trajectory_diagnostics")
    source_csv(
        pd.DataFrame(
            {
                "beer": selected.beer.to_numpy(),
                "max_abs_chemical_change": max_change,
                "changed_over_1e_10": max_change > 1e-10,
            }
        ),
        "fig29_endpoint_change_check",
    )
    sensrows = []
    for k, a in enumerate(alpha):
        for j, beer in enumerate(selected.beer):
            sensrows.extend(
                {"beer": beer, "alpha": a, "target": t, "q1_pred_raw": pred[k, j, tj]}
                for tj, t in enumerate(d["target_names"])
            )
    source_csv(pd.DataFrame(sensrows), "fig29_path_sensory_predictions")
    source_csv(
        pd.DataFrame(matrix, columns=d["feature_names"]).assign(
            beer=np.tile(selected.beer, 11), alpha=np.repeat(alpha, 11)
        ),
        "fig29_path_chemistry",
    )
    export(
        fig,
        "fig29_q3_transfer_delta",
        [
            ARTIFACTS / "data_bundle.npz",
            ARTIFACTS / "q3_migration.csv",
            ARTIFACTS / "q3_migration_sensory_profile.csv",
            ARTIFACTS / "q3_migration_sensory.csv",
            ARTIFACTS / "q1_predictor.joblib",
        ],
        "11 final sparse Gaussian OT strict endpoints. Raw-scale interpolation is diagnostic and not independently feasible. PCA fitted to observed chemistry only; actual Q1 predictions along all path points. Distances are standardized RMS to real target means; no classifier probabilities.",
    )


def migration_exploratory_comparison(ctx):
    """Frozen main fallback versus a separately labelled full-data design extension."""
    import joblib
    import q3

    d, x, imp, scaler, pca = ctx
    design = (
        pd.read_csv(ARTIFACTS / "q3_feasible_design.csv")
        .sort_values("beer")
        .reset_index(drop=True)
    )
    sensory_saved = pd.read_csv(ARTIFACTS / "q3_feasible_design_sensory.csv")
    meta = json.loads(
        (ARTIFACTS / "q3_feasible_design_metadata.json").read_text(encoding="utf-8")
    )
    assert (
        len(design) == 11
        and not meta["outer_validation_modified"]
        and not meta["main_q3_outputs_modified"]
    )
    lookup = {int(beer): i for i, beer in enumerate(d["beers"])}
    source_indices = np.array([lookup[int(beer)] for beer in design.beer])
    source = x[source_indices]
    after = design[d["feature_names"]].to_numpy(float)
    formal = pd.read_csv(ARTIFACTS / "q3_migration.csv")
    formal_sources = x[[lookup[int(beer)] for beer in formal.beer]]
    assert len(formal) == 66 and np.allclose(
        formal[d["feature_names"]].to_numpy(float),
        formal_sources,
        rtol=1e-10,
        atol=1e-10,
    )
    change = np.max(np.abs(after - source), axis=1)
    changed = change > 1e-10
    assert int(changed.sum()) == int(meta["n_feasible_sources"]) == 3
    assert set(design.loc[changed, "beer"]) == {218, 209, 119}
    assert (
        design[
            [
                "raw_mean_violation_count",
                "upper_guard_violation_count",
                "chemical_strict_violation_count",
            ]
        ]
        .to_numpy()
        .max()
        == 0
    )
    # Replay the documented distance calculation, without changing any stored model.
    internal = set(q3._role_indices(d["feature_names"], "internal_standard"))
    transfer = np.array([j for j in range(231) if j not in internal])
    reference = x[:, transfer]
    zg = q3._empirical_to_gaussian(reference, reference)
    kappa = float(
        pd.read_csv(ARTIFACTS / "q3_runtime.csv").iloc[0].kappa_selected_final
    )
    _, params = q3._gaussian_ot_anchor(
        zg[source_indices], zg[d["styles"] == "Tripel"], zg, kappa
    )
    before_distance = q3._latent_target_distance(
        zg[source_indices], params["mu_target"], params["cov_target"]
    )
    after_distance = q3._latent_target_distance(
        q3._empirical_to_gaussian(after[:, transfer], reference),
        params["mu_target"],
        params["cov_target"],
    )
    distance_error = max(
        np.max(np.abs(before_distance - design.source_target_mahalanobis)),
        np.max(np.abs(after_distance - design.design_target_mahalanobis)),
    )
    assert distance_error < 1e-8
    predictor = joblib.load(ARTIFACTS / "q1_predictor.joblib")
    bundle = predictor.predict(np.vstack([source, after]))
    raw, upper, aware = q3._prediction_guard_from_bundle(bundle)
    assert aware
    targets = {str(t).lower(): i for i, t in enumerate(d["target_names"])}
    rows = []
    sensory_error = 0.0
    for j, beer in enumerate(design.beer):
        for record in sensory_saved.loc[sensory_saved.beer.eq(beer)].itertuples(
            index=False
        ):
            t = targets[str(record.defect).lower()]
            values = np.array(
                [raw[j, t], raw[j + 11, t], upper[j, t], upper[j + 11, t]]
            )
            saved = np.array(
                [
                    record.source_raw,
                    record.design_raw,
                    record.source_guard_upper,
                    record.design_guard_upper,
                ]
            )
            sensory_error = max(sensory_error, float(np.max(np.abs(values - saved))))
            rows.append(
                {
                    "beer": beer,
                    "defect": record.defect,
                    "source_raw": values[0],
                    "design_raw": values[1],
                    "source_guard_upper": values[2],
                    "design_guard_upper": values[3],
                    "mean_slack": values[0] - values[1],
                    "upper_slack": values[2] - values[3],
                    "nonzero_design": bool(changed[j]),
                }
            )
    assert len(rows) == 55 and sensory_error < 1e-8
    slacks = pd.DataFrame(rows)
    assert slacks[["mean_slack", "upper_slack"]].to_numpy().min() >= -1e-8
    design_source = design.copy()
    design_source["recomputed_source_distance"] = before_distance
    design_source["recomputed_design_distance"] = after_distance
    design_source["recomputed_distance_reduction"] = before_distance - after_distance
    design_source["max_abs_chemical_change"] = change
    source_csv(design_source, "fig29_exploratory_designs")
    source_csv(slacks, "fig29_exploratory_slacks")
    coordinates_before = pca.transform(scaler.transform(source))
    coordinates_after = pca.transform(scaler.transform(after))
    coordinates = pd.DataFrame(
        {
            "beer": design.beer,
            "source_PC1": coordinates_before[:, 0],
            "source_PC2": coordinates_before[:, 1],
            "design_PC1": coordinates_after[:, 0],
            "design_PC2": coordinates_after[:, 1],
            "nonzero_design": changed,
        }
    )
    source_csv(coordinates, "fig29_exploratory_coordinates")
    selected_beers = design.loc[changed, "beer"].to_numpy()
    palette = {218: "#299C95", 209: "#D9A441", 119: "#806BA6"}
    # True raw-field interpolations are diagnostic; only their endpoints are audited feasible.
    alpha = np.round(np.linspace(0, 1, 11), 10)
    paths = (1 - alpha[:, None, None]) * source[changed][None, :, :] + alpha[
        :, None, None
    ] * after[changed][None, :, :]
    path_matrix = paths.reshape(-1, 231)
    path_pc = pca.transform(scaler.transform(path_matrix)).reshape(11, 3, 2)
    path_bundle = predictor.predict(path_matrix)
    path_raw = path_bundle["raw"].reshape(11, 3, 50)
    path_rows = []
    for k, value in enumerate(alpha):
        for j, beer in enumerate(selected_beers):
            path_rows.append(
                {
                    "beer": beer,
                    "alpha": value,
                    "PC1": path_pc[k, j, 0],
                    "PC2": path_pc[k, j, 1],
                }
            )
    source_csv(pd.DataFrame(path_rows), "fig29_exploratory_paths")
    source_csv(
        pd.DataFrame(path_matrix, columns=d["feature_names"]).assign(
            beer=np.tile(selected_beers, 11), alpha=np.repeat(alpha, 3)
        ),
        "fig29_exploratory_path_chemistry",
    )
    sensory_rows = []
    for k, value in enumerate(alpha):
        for j, beer in enumerate(selected_beers):
            sensory_rows.extend(
                {
                    "beer": beer,
                    "alpha": value,
                    "target": t,
                    "q1_pred_raw": path_raw[k, j, tj],
                }
                for tj, t in enumerate(d["target_names"])
            )
    source_csv(pd.DataFrame(sensory_rows), "fig29_exploratory_path_sensory")
    fig = plt.figure(figsize=(6.9, 7.7))
    gs = fig.add_gridspec(
        2,
        2,
        height_ratios=[1.35, 1.15],
        left=0.105,
        right=0.97,
        top=0.84,
        bottom=0.21,
        wspace=0.48,
        hspace=0.52,
    )
    a = fig.add_subplot(gs[0, :])
    b = fig.add_subplot(gs[1, 0])
    c = fig.add_subplot(gs[1, 1])
    a.scatter(
        coordinates_before[:, 0],
        coordinates_before[:, 1],
        s=48,
        facecolors="none",
        edgecolors="#7F8B93",
        lw=1.2,
        label="11 源酒 / 正式回退端点",
        zorder=3,
    )
    for j, beer in enumerate(selected_beers):
        color = palette[int(beer)]
        a.plot(path_pc[:, j, 0], path_pc[:, j, 1], color=color, lw=1.3)
        a.annotate(
            "",
            xy=path_pc[-1, j],
            xytext=path_pc[0, j],
            arrowprops=dict(arrowstyle="->", color=color, lw=1.2, shrinkA=0, shrinkB=2),
        )
        a.scatter(
            path_pc[-1, j, 0],
            path_pc[-1, j, 1],
            s=45,
            marker="^",
            c=color,
            ec="white",
            lw=0.5,
            zorder=5,
        )
        offset = {218: (7, 12), 209: (10, 12), 119: (8, 8)}[int(beer)]
        a.annotate(
            f"Beer {beer}",
            path_pc[-1, j],
            xytext=offset,
            textcoords="offset points",
            color=color,
            fontsize=8.5,
            fontweight="bold",
        )
    a.scatter([], [], marker="^", c="#299C95", s=35, label="3 个全数据探索可行设计")
    a.legend(loc="best", fontsize=8, frameon=False)
    a.set_xlabel(
        f"化学 PC1（真实训练方差 {pca.explained_variance_ratio_[0]:.1%}）", fontsize=9
    )
    a.set_ylabel(f"化学 PC2（{pca.explained_variance_ratio_[1]:.1%}）", fontsize=9)
    a.set_title(
        "(a) 11 源酒中的 3 个探索性非零端点", loc="left", fontsize=10, fontweight="bold"
    )
    a.grid(alpha=0.3)
    delta = before_distance - after_distance
    yy = np.arange(11)
    for j, beer in enumerate(design.beer):
        color = palette.get(int(beer), "#9CA8AE")
        b.plot([0, delta[j]], [j, j], color=color, lw=1.1)
        b.scatter(
            delta[j],
            j,
            s=25,
            fc=color if changed[j] else "white",
            ec=color,
            lw=0.8,
            zorder=3,
        )
        if changed[j]:
            b.annotate(
                f"{delta[j]:.4f}",
                (delta[j], j),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                fontsize=7.5,
                color=color,
            )
    b.axvline(0, color="#75838B", lw=0.7)
    b.set_yticks(yy, [f"Beer {beer}" for beer in design.beer], fontsize=7.7)
    b.invert_yaxis()
    b.set_xlim(-0.035, max(delta) * 1.38)
    b.set_xlabel("目标 Mahalanobis 距离减少\n（源 − 设计；高斯边缘空间）", fontsize=8.5)
    b.set_title("(b) 全 11 源酒的化学距离", loc="left", fontsize=10, fontweight="bold")
    b.tick_params(axis="x", labelsize=8)
    b.grid(axis="x", alpha=0.35)
    defects = ["X4vg", "diacetyl", "dms", "stale_hops", "t2n"]
    for j, beer in enumerate(selected_beers):
        group = slacks.loc[slacks.beer.eq(beer)].set_index("defect").loc[defects]
        y = np.arange(5) + (j - 1) * 0.18
        color = palette[int(beer)]
        c.scatter(group.mean_slack, y - 0.025, s=22, c=color, marker="o", zorder=3)
        c.scatter(
            group.upper_slack,
            y + 0.025,
            s=24,
            facecolors="none",
            edgecolors=color,
            marker="D",
            lw=0.9,
            zorder=3,
        )
    c.set_xscale("symlog", linthresh=0.001, linscale=0.7)
    c.set_xlim(-0.0004, max(slacks.mean_slack.max(), slacks.upper_slack.max()) * 1.5)
    c.set_xticks([0, 0.001, 0.01, 0.1], ["0", ".001", ".01", ".1"], fontsize=8)
    c.axvline(0, color="#75838B", lw=0.8, ls="--")
    c.set_yticks(range(5), ["4-VG", "二乙酰", "DMS", "陈旧酒花", "T2N"], fontsize=8)
    c.invert_yaxis()
    c.set_xlabel("不增余量：源 − 设计\n（原始评分；symlog 轴）", fontsize=8.5)
    c.set_title("(c) 3 个设计的感官约束", loc="left", fontsize=10, fontweight="bold")
    c.grid(axis="x", alpha=0.35)
    fig.legend(
        handles=[
            Line2D([], [], marker="o", ls="", c="#52636C", label="预测均值"),
            Line2D(
                [],
                [],
                marker="D",
                ls="",
                mfc="white",
                mec="#52636C",
                label="预测区间上界",
            ),
        ],
        loc="upper right",
        bbox_to_anchor=(0.96, 0.145),
        ncol=2,
        fontsize=7.4,
        frameon=False,
    )
    fig.suptitle(
        "正式回退基线与探索性可行设计",
        x=0.105,
        y=0.98,
        ha="left",
        fontsize=14,
        fontweight="bold",
    )
    fig.text(
        0.105,
        0.93,
        "正式 Q3：66/66 回退源谱 ｜ 独立全数据探索：3/11 非零、8/11 保留源谱",
        fontsize=8.8,
    )
    note(
        fig,
        "探索设计仅作全数据分析，未改写正式外层成绩；“可行”指模型尺度化学及 Q1 代理约束。\n没有实测酿造/盲品证据，源缺失/插补记录见审计表；路径中间点仅为诊断插值。\nPCA 沿用真实 250 条拟合，局部图只显示 11 源酒和 3 端点，所有坐标与箭头均为实际数值。\n感官余量＝源 − 设计的 Q1 均值/区间上界，±0.001 内线性、其外对数；通过容差为 1e-8。\n颜色对应 Beer 218/209/119；灰色点为其余 8 个原样保留源酒。",
        y=0.008,
    )
    source_csv(
        pd.DataFrame(
            [
                {"metric": "distance_replay_max_abs_error", "value": distance_error},
                {"metric": "sensory_replay_max_abs_error", "value": sensory_error},
                {"metric": "nonzero_designs", "value": int(changed.sum())},
            ]
        ),
        "fig29_exploratory_replay_check",
    )
    export(
        fig,
        "fig29_q3_transfer_delta",
        [
            ARTIFACTS / "data_bundle.npz",
            TABLES / "feature_dictionary.csv",
            ROOT / "q3.py",
            ROOT / "q1.py",
            ARTIFACTS / "q1_predictor.joblib",
            ARTIFACTS / "q3_runtime.csv",
            ARTIFACTS / "q3_feasible_design.csv",
            ARTIFACTS / "q3_feasible_design_sensory.csv",
            ARTIFACTS / "q3_feasible_design_metadata.json",
            ARTIFACTS / "q3_migration.csv",
        ],
        "Formal Q3 remains 66/66 source fallback. Separate full-data exploration finds 3/11 nonzero feasible endpoints (218,209,119); 8 retain sources. PCA is the real-data transform. Chemical Mahalanobis distances and Q1 means/upper guards are independently replayed for sources and endpoints. Intermediate points are diagnostic, not claimed feasible; no outer-fold gain is asserted. Sensory slack axis is symlog with linear region ±.001.",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scope", choices=["network", "all"], default="all")
    parser.add_argument(
        "--migration-view",
        choices=["final", "exploratory"],
        default="exploratory",
    )
    args = parser.parse_args()
    if args.scope == "all":
        for filename, count in [
            ("q3_sensory_profile.csv", 360),
            ("q3_migration_sensory_profile.csv", 66),
        ]:
            path = ARTIFACTS / filename
            if not path.exists() or len(pd.read_csv(path)) != count:
                raise RuntimeError(
                    f"Final Q3 output required before publication: {filename} ({count} rows)"
                )
    set_style()
    q2_network()
    q2_tom()
    if args.scope == "all":
        ctx = load_context()
        landscape(ctx)
        chemical_fingerprints(ctx)
        sensory_fingerprints(ctx)
        twelve_cards(ctx)
        migration_trajectories(ctx)
        if args.migration_view == "exploratory":
            migration_exploratory_comparison(ctx)
    path = ROOT / "verification" / "publication_visuals_manifest.json"
    previous = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    previous.update(MANIFEST)
    write_json(path, previous)
    nodes = pd.read_csv(SOURCES / "fig14_nodes.csv")
    order = pd.read_csv(SOURCES / "fig15_order.csv")
    audit = {
        "network_nodes": len(nodes),
        "network_modules": int(nodes.module.nunique()),
        "network_unique_fields": int(nodes.feature.nunique()),
        "tom_order_fields": int(order.feature.nunique()),
        "all_network_fields_in_tom": set(nodes.feature) == set(order.feature),
        "figures": {},
        "manual_visual_review": "Required separately; successful execution alone is not visual approval.",
    }
    assert (
        audit["network_nodes"]
        == audit["network_unique_fields"]
        == audit["tom_order_fields"]
        == 231
    )
    assert audit["network_modules"] == 29 and audit["all_network_fields_in_tom"]
    if args.scope == "all":
        coordinates = pd.read_csv(SOURCES / "fig26_coordinates.csv")
        trajectory = pd.read_csv(SOURCES / "fig29_trajectory_diagnostics.csv")
        chemical = pd.read_csv(SOURCES / "fig33_chemical_fingerprints.csv")
        sensory = pd.read_csv(SOURCES / "fig34_sensory_fingerprints.csv")
        cards = pd.read_csv(SOURCES / "fig35_official_twelve_cards.csv")
        assert coordinates.groupby("kind").size().to_dict() == {
            "generated": 360,
            "observed": 250,
        }
        assert (
            trajectory.groupby("beer").size().eq(11).all()
            and trajectory.beer.nunique() == 11
        )
        assert (
            chemical.groupby("style").field.nunique().eq(231).all()
            and len(chemical) == 693
        )
        assert (
            sensory.groupby("style").target.nunique().eq(50).all()
            and len(sensory) == 150
        )
        assert (
            set(cards.beer) == set(range(1, 13))
            and cards.groupby("beer").target.nunique().eq(50).all()
        )
        audit.update(
            {
                "landscape_counts": coordinates.groupby(["kind", "style"])
                .size()
                .reset_index(name="n")
                .to_dict(orient="records"),
                "formal_baseline_interpolation_points": len(trajectory),
                "chemical_fingerprint_rows": len(chemical),
                "sensory_fingerprint_rows": len(sensory),
                "official_card_rows": len(cards),
                "official_card_ids": sorted(map(int, cards.beer.unique())),
            }
        )
        if args.migration_view == "exploratory":
            explored = pd.read_csv(SOURCES / "fig29_exploratory_designs.csv")
            slacks = pd.read_csv(SOURCES / "fig29_exploratory_slacks.csv")
            explored_paths = pd.read_csv(SOURCES / "fig29_exploratory_paths.csv")
            selected_ids = sorted(
                map(
                    int,
                    explored.loc[explored.max_abs_chemical_change.gt(1e-10), "beer"],
                )
            )
            assert (
                selected_ids == [119, 209, 218]
                and len(slacks) == 55
                and len(explored_paths) == 33
            )
            assert slacks[["mean_slack", "upper_slack"]].to_numpy().min() >= -1e-8
            audit.update(
                {
                    "migration_view": "formal_fallback_and_full_data_exploration",
                    "formal_q3_source_fallback_groups": 66,
                    "exploratory_sources": 11,
                    "exploratory_nonzero_ids": selected_ids,
                    "exploratory_source_retained_count": 8,
                    "exploratory_interpolation_points": 33,
                    "exploratory_slack_checks": len(slacks),
                }
            )
    from PIL import Image

    for stem in MANIFEST:
        with Image.open(FIGURES / f"{stem}.png") as png:
            dpi = png.info.get("dpi")
            assert dpi and all(abs(value - 300) < 0.01 for value in dpi)
            audit["figures"][stem] = {"pixels": png.size, "dpi": dpi}
        for extension in ("png", "pdf", "svg"):
            output = FIGURES / f"{stem}.{extension}"
            assert output.exists() and output.stat().st_size > 1000
            audit["figures"][stem][f"sha256_{extension}"] = hashlib.sha256(
                output.read_bytes()
            ).hexdigest()
        assert "<text" in (FIGURES / f"{stem}.svg").read_text(encoding="utf-8")
    write_json(ROOT / "verification" / "publication_source_check.json", audit)
    print("Publication figures:", ", ".join(MANIFEST))


if __name__ == "__main__":
    main()

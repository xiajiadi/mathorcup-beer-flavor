"""Deterministic evidence figures for optimization V3.

Run after numerical owners finish their results. Each figure exports its exact
plotting rows and input hashes. No prediction model is fitted by this module.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D

from common import ROOT, set_style

BASE = ROOT / "optimization_v3"
OUT = BASE / "visuals"
Q2 = BASE / "q2"
Q3 = BASE / "q3"
BLUE = "#24557A"
TEAL = "#168D88"
GOLD = "#C5942F"
RED = "#BC6358"
PURPLE = "#806BA6"
GRAY = "#8B969D"
METHOD_COLORS = [BLUE, TEAL, GOLD, PURPLE, RED]
GRADE_COLORS = {"A": TEAL, "B": BLUE, "C": GOLD, "D": GRAY}
MANIFEST = {}


class NotApplicable(RuntimeError):
    """A valid result makes a proposed optional figure inapplicable."""


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path, columns=()):
    frame = pd.read_csv(path)
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"{path.name}: missing {sorted(missing)}")
    return frame


def boolean(series):
    if pd.api.types.is_bool_dtype(series):
        return series
    if pd.api.types.is_numeric_dtype(series):
        if series.isna().any() or not series.isin([0, 1]).all():
            raise ValueError("Boolean field contains missing or nonbinary values")
        return series.astype(bool)
    mapped = (
        series.astype(str)
        .str.lower()
        .map({"true": True, "false": False, "1": True, "0": False})
    )
    if mapped.isna().any():
        raise ValueError("Boolean field contains unrecognized values")
    return mapped.astype(bool)


def setup():
    set_style()
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 10.5,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "savefig.bbox": None,
            "svg.hashsalt": "mathorcup-v3",
            "figure.dpi": 120,
        }
    )
    for child in ("figures", "sources", "preview_590px"):
        (OUT / child).mkdir(parents=True, exist_ok=True)


def prepare_reference():
    """Descriptive reference only; this does not fit any outcome predictor."""
    path = ROOT / "artifacts" / "data_bundle.npz"
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA

    with np.load(path, allow_pickle=False) as bundle:
        X = bundle["X_raw"].astype(float)
        beer = bundle["beers"]
        styles = bundle["styles"].astype(str)
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    pca = PCA(n_components=2, svd_solver="full")
    scores = pca.fit_transform(scaler.fit_transform(imputer.fit_transform(X)))
    frame = pd.DataFrame(
        {"beer": beer, "style": styles, "pc1": scores[:, 0], "pc2": scores[:, 1]}
    )
    target = OUT / "sources" / "reference_pca_real250.csv"
    frame.to_csv(target, index=False)
    metadata = {
        "input_sha256": digest(path),
        "output_sha256": digest(target),
        "rows": len(frame),
        "chemical_fields": X.shape[1],
        "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "scope": "all actual samples, descriptive full-data design reference only, not outer evaluation",
        "transform": "feature-wise median imputation, StandardScaler, unrotated PCA SVD full; no sensory/style supervision",
        "seed": "none; deterministic SVD",
    }
    (OUT / "reference_pca.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return metadata


def panel(ax, letter, title):
    ax.set_title(f"{letter}  {title}", loc="left", pad=10, fontweight="bold")
    ax.tick_params(length=3)


def grid(ax, axis="y"):
    ax.grid(axis=axis, zorder=0, alpha=0.5)
    ax.set_axisbelow(True)


def labels(values):
    aliases = {
        "signed_module_sobol_v3": "有符号模块",
        "fold_local_legacy_sparse": "稀疏基线",
        "module_signed_compensation_v3": "有符号模块",
        "module_signed_compensation_v2": "有符号模块",
        "module_signed_compensation": "有符号模块",
        "legacy_random": "随机方向基线",
        "baseline": "等预算基线",
        "mean_shift": "均值平移",
        "gaussian_ot": "Gaussian OT",
        "sparse_ot": "稀疏 OT",
        "full": "全数据设计",
        "outer": "折外评价",
        "MDI": "MDI",
        "SHAP": "TreeSHAP",
        "permutation": "袋外置换",
    }
    return [aliases.get(str(v), str(v).replace("_v3", "")) for v in values]


def export(fig, stem, inputs, tables, semantics):
    """Exact fixed-size export; source tables contain all points, not just labels."""
    source_paths = []
    for suffix, table in tables.items():
        target = OUT / "sources" / f"{stem}_{suffix}.csv"
        table.to_csv(target, index=False)
        source_paths.append(target)
    fig.canvas.draw()
    for text in fig.findobj(plt.Text):
        if "·" in text.get_text():
            raise ValueError(f"Middle-dot separator found: {text.get_text()}")
    outputs = {}
    for extension in ("png", "pdf", "svg"):
        path = OUT / "figures" / f"{stem}.{extension}"
        metadata = {"Creator": "Matplotlib"}
        if extension == "pdf":
            metadata.update({"CreationDate": None, "ModDate": None})
        if extension == "svg":
            metadata["Date"] = None
        fig.savefig(path, dpi=360, bbox_inches=None, metadata=metadata)
        outputs[str(path.relative_to(ROOT))] = digest(path)
    from PIL import Image

    png = OUT / "figures" / f"{stem}.png"
    with Image.open(png) as image:
        height = round(image.height * 590 / image.width)
        image.resize((590, height), Image.Resampling.LANCZOS).save(
            OUT / "preview_590px" / png.name
        )
        pixels = list(image.size)
    MANIFEST[stem] = {
        "input_sha256": {str(p.relative_to(ROOT)): digest(p) for p in inputs},
        "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in source_paths},
        "output_sha256": outputs,
        "script_sha256": digest(__file__),
        "pixels": pixels,
        "dpi": 360,
        "figure_inches": list(fig.get_size_inches()),
        "semantics": semantics,
    }
    plt.close(fig)


def paired_dots(ax, table, left, right, *, color=TEAL, names=("基线", "新选择器")):
    """Paired targets retain each observation; no invented error bars."""
    for x0, x1 in table[[left, right]].to_numpy():
        ax.plot([0, 1], [x0, x1], color=GRAY, alpha=0.3, lw=0.65, zorder=1)
    ax.scatter(np.zeros(len(table)), table[left], s=14, color=BLUE, alpha=0.6, zorder=3)
    ax.scatter(
        np.ones(len(table)), table[right], s=14, color=color, alpha=0.6, zorder=3
    )
    means = table[[left, right]].mean().to_numpy()
    ax.plot([0, 1], means, color="#243A46", lw=2, marker="D", ms=6, zorder=5)
    ax.set_xticks([0, 1], names)
    ax.set_xlim(-0.3, 1.3)
    grid(ax)


def q2_stability():
    """Canonical adapter is finalized against numerical-owner tables below."""
    path = Q2 / "q2_stability_by_target.csv"
    frame = read_csv(path, ["target", "mdi_pairwise_jaccard", "consensus_pairwise_jaccard", "n_replicates"])
    if len(frame) != 50 or not frame.n_replicates.eq(200).all():
        raise ValueError("Expected 50 targets and 200 paired replicates")
    frame = frame.rename(columns={"mdi_pairwise_jaccard": "baseline_jaccard", "consensus_pairwise_jaccard": "consensus_jaccard"})
    if frame.target.duplicated().any():
        raise ValueError("Stability must have one row per target")
    frame["gain"] = frame.consensus_jaccard - frame.baseline_jaccard
    fig = plt.figure(figsize=(6.4, 4.25), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05])
    a, b, c = (
        fig.add_subplot(gs[0, 0]),
        fig.add_subplot(gs[0, 1]),
        fig.add_subplot(gs[1, :]),
    )
    paired_dots(
        a, frame, "baseline_jaccard", "consensus_jaccard", names=("纯 MDI", "融合选择")
    )
    panel(a, "A", f"逐目标稳定性 n={len(frame)}")
    a.set_ylabel("Top-3 平均 Jaccard")
    a.set_ylim(-0.03, 1.03)
    b.scatter(
        frame.baseline_jaccard,
        frame.consensus_jaccard,
        c=np.where(frame.gain >= 0, TEAL, RED),
        s=28,
        alpha=0.85,
    )
    b.plot([0, 1], [0, 1], color=GRAY, ls="--", lw=1)
    b.set(
        xlabel="纯 MDI Jaccard",
        ylabel="融合选择 Jaccard",
        xlim=(-0.03, 1.03),
        ylim=(-0.03, 1.03),
    )
    panel(b, "B", "与相同次数基线配对")
    module_path = Q2 / "q2_module_stability_by_target.csv"
    module = read_csv(module_path, ["target", "module_pairwise_jaccard", "n_modules"])
    if module.target.duplicated().any():
        raise ValueError("Module stability must have one row per target")
    joined = frame.merge(module, on="target", how="inner", validate="one_to_one")
    if len(joined) != len(frame):
        raise ValueError("Module stability must cover all 50 targets")
    c.scatter(joined.consensus_jaccard, joined.module_pairwise_jaccard, color=TEAL, alpha=0.7, s=25)
    c.plot([0, 1], [0, 1], color=GRAY, ls="--", lw=1)
    c.set(xlabel="化合物 Top-3 Jaccard", ylabel="模块集合 Jaccard", xlim=(-0.03, 1.03), ylim=(-0.03, 1.03))
    panel(c, "C", "逐目标的个体与模块稳定性")
    grid(c)
    export(
        fig,
        "v3_q2_stability",
        [path, module_path],
        {"targets": frame, "module_pairing": joined},
        {
            "unit": "one sensory target",
            "line": "same target paired across selectors",
            "dark_diamond": "arithmetic mean across targets",
            "uncertainty": "none drawn",
            "gain": "consensus minus pure MDI baseline; both use the same 200 bootstrap replicates",
            "module": "Jaccard of selected module sets per bootstrap pair; not individual feature stability",
        },
    )


def q2_evidence():
    path = Q2 / "q2_top3_consensus.csv"
    frame = pd.read_csv(path).rename(columns={"evidence_grade":"grade", "oob_ensemble_r2":"r2", "consensus_top3_frequency":"frequency", "module_consensus_frequency":"module_frequency"})
    required = ["target", "feature", "module", "grade", "r2", "frequency", "module_frequency", "mdi_rank", "shap_rank", "permutation_rank"]
    if set(required) - set(frame.columns):
        raise ValueError(f"Missing Q2 evidence fields: {sorted(set(required) - set(frame.columns))}")
    # Validate the canonical adapter against the numerical owner schema.
    frame = frame.copy()
    if len(frame) != 150 or frame.groupby("target").size().ne(3).any():
        raise ValueError("Final Q2 evidence must contain 50 targets × 3 entries")
    if not frame.grade.isin(list("ABCD")).all():
        raise ValueError("Unknown evidence grade")
    if (
        not frame[["frequency", "module_frequency"]]
        .apply(lambda s: s.between(0, 1).all())
        .all()
    ):
        raise ValueError("Selection frequencies must be probabilities")
    if (
        not frame[["mdi_rank", "shap_rank", "permutation_rank"]]
        .apply(lambda s: s.between(1, 217).all())
        .all()
    ):
        raise ValueError("Importance ranks must be within 217 eligible candidates")
    fig = plt.figure(figsize=(6.4, 4.4), layout="constrained")
    gs = fig.add_gridspec(2, 2)
    a, b, c = (
        fig.add_subplot(gs[0, 0]),
        fig.add_subplot(gs[0, 1]),
        fig.add_subplot(gs[1, 0]),
    )
    d = fig.add_subplot(gs[1, 1])
    a.scatter(
        frame.r2,
        frame.frequency,
        c=frame.grade.map(GRADE_COLORS),
        s=20,
        alpha=0.7,
        edgecolors="white",
        linewidths=0.3,
    )
    a.axvline(0, color=GRAY, ls="--", lw=1)
    a.set(xlabel="Bootstrap 袋外 R²", ylabel="融合 Top-3 频率", ylim=(-0.03, 1.03))
    panel(a, "A", "可预测性与选择频率")
    handles = [
        Line2D([], [], marker="o", ls="", color=GRADE_COLORS[g], label=g)
        for g in "ABCD"
    ]
    a.legend(
        handles=handles,
        title="证据等级",
        ncol=4,
        handletextpad=0.2,
        columnspacing=0.5,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        fontsize=8,
        title_fontsize=8,
    )
    counts = frame.grade.value_counts().reindex(list("ABCD"), fill_value=0)
    b.bar(
        counts.index,
        counts.values,
        color=[GRADE_COLORS[g] for g in counts.index],
        width=0.65,
    )
    for i, n in enumerate(counts):
        b.text(i, n + max(counts.max() * 0.025, 0.3), str(n), ha="center", fontsize=9)
    b.set(ylabel="候选条目数", ylim=(0, counts.max() * 1.2 + 1))
    panel(b, "B", f"最终 Top-3 共 {len(frame)} 条")
    grid(b)
    c.scatter(
        frame.frequency,
        frame.module_frequency,
        c=frame.grade.map(GRADE_COLORS),
        s=23,
        alpha=0.65,
        edgecolors="white",
        linewidths=0.3,
    )
    c.plot([0, 1], [0, 1], color=GRAY, ls="--", lw=1)
    c.set(
        xlabel="个体候选 Top-3 频率",
        ylabel="所属模块入选频率",
        xlim=(-0.03, 1.03),
        ylim=(-0.03, 1.03),
    )
    panel(c, "C", "个体与共变模块的替代性")
    image = d.scatter(
        frame.mdi_rank,
        frame.shap_rank,
        c=frame.permutation_rank,
        cmap="viridis_r",
        s=23,
        alpha=0.75,
        vmin=1,
        vmax=217,
    )
    d.plot([1, 217], [1, 217], color=GRAY, ls="--", lw=0.8)
    d.set(
        xlabel="MDI 名次",
        ylabel="TreeSHAP 名次",
        xscale="log",
        yscale="log",
        xlim=(0.8, 240),
        ylim=(0.8, 240),
    )
    d.set_xticks([1, 10, 100], ["1", "10", "100"])
    d.set_yticks([1, 10, 100], ["1", "10", "100"])
    fig.colorbar(
        image, ax=d, pad=0.02, shrink=0.8, label="袋外置换名次", ticks=[1, 100, 217]
    )
    panel(d, "D", "同模型归因的名次对照")
    export(
        fig,
        "v3_q2_evidence",
        [path],
        {"all_entries": frame},
        {
            "selection": "all final 150 entries, none excluded for display",
            "rank_scale": "both axes log rank within 217 eligible candidates; color is OOF permutation rank; lower is stronger",
            "grade": "numerical-owner evidence grade, not causal evidence",
            "uncertainty": "none drawn",
        },
    )


def q3_comparison():
    path = Q3 / "q3v3_endpoints.csv"
    frame = read_csv(path, ["scope", "fold", "method", "beer", "strict_nonzero", "distance_before", "distance_after", "movement_mean_abs_training_scale", "discriminator_p_source", "discriminator_p_after"])
    frame = frame.rename(columns={"movement_mean_abs_training_scale":"movement", "discriminator_p_source":"style_probability_before", "discriminator_p_after":"style_probability_after"})
    frame["scope"] = frame.scope.map({"outer_oof":"outer", "full_data_exploratory":"full"})
    if frame.scope.isna().any():
        raise ValueError("Unknown evaluation scope")
    frame["distance_gain"] = frame.distance_before - frame.distance_after
    frame["strict_nonzero"] = boolean(frame.strict_nonzero)
    outer = frame.loc[frame.scope == "outer"].copy()
    methods = list(outer.method.unique())
    if outer.empty:
        raise ValueError("No completed outer results")
    if len(methods) != 2 or outer.groupby("method").size().ne(11).any():
        raise ValueError("Expected two methods and 11 held-out source beers each")
    full_counts = frame.loc[frame.scope.eq("full")].groupby("method").size()
    if set(full_counts.index) != set(methods) or full_counts.ne(11).any():
        raise ValueError("Expected two methods and 11 full-data source beers each")
    if outer.duplicated(["method", "fold", "beer"]).any():
        raise ValueError("Outer comparison repeats a method/fold/beer")
    expected = None
    for method, group in outer.groupby("method"):
        pairs = set(map(tuple, group[["fold", "beer"]].to_numpy()))
        if expected is None:
            expected = pairs
        elif pairs != expected:
            raise ValueError("Methods do not share the same held-out source beers")
    colors = dict(zip(methods, METHOD_COLORS))
    fig = plt.figure(figsize=(6.4, 4.4), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1])
    a, b, c, d = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2)]
    summaries = []
    for j, method in enumerate(methods):
        sub = outer.loc[outer.method == method]
        y = sub.strict_nonzero.mean()
        a.scatter(j, y, color=colors[method], s=75, zorder=3)
        a.vlines(j, 0, y, color=colors[method], lw=3, alpha=0.5)
        a.text(
            j,
            y + 0.04,
            f"{sub.strict_nonzero.sum()}/{len(sub)}",
            ha="center",
            fontsize=9,
        )
        summaries.append(
            {
                "scope": "outer",
                "method": method,
                "n": len(sub),
                "n_strict": int(sub.strict_nonzero.sum()),
                "strict_rate": float(y),
            }
        )
        for scope, marker, offset in [("full", "o", -0.13), ("outer", "D", 0.13)]:
            s = frame.loc[(frame.method == method) & (frame.scope == scope)]
            if s.empty:
                continue
            values = s.distance_gain.to_numpy()
            x = j + offset + np.linspace(-0.07, 0.07, len(s))
            b.scatter(
                x,
                values,
                color=colors[method],
                s=22,
                marker=marker,
                alpha=0.7,
                facecolors="none" if scope == "full" else colors[method],
            )
    a.set(
        xticks=np.arange(len(methods)),
        xticklabels=labels(methods),
        ylim=(-0.04, 1.16),
        ylabel="严格非零设计比例",
    )
    panel(a, "A", "等预算折外严格结果")
    grid(a)
    b.set(
        xticks=np.arange(len(methods)),
        xticklabels=labels(methods),
        ylabel="目标距离改善（前 − 后）",
    )
    b.axhline(0, color=GRAY, lw=0.8)
    panel(b, "B", "逐源改善与全数据设计")
    b.legend(
        handles=[
            Line2D(
                [],
                [],
                marker="o",
                ls="",
                markerfacecolor="none",
                color=GRAY,
                label="全数据",
            ),
            Line2D([], [], marker="D", ls="", color=GRAY, label="折外"),
        ],
        ncol=2,
        fontsize=8,
    )
    grid(b)
    if {"style_probability_before", "style_probability_after"} <= set(outer.columns):
        outer["style_probability_gain"] = (
            outer.style_probability_after - outer.style_probability_before
        )
        for method, s in outer.groupby("method", sort=False):
            c.scatter(
                s.distance_gain,
                s.style_probability_gain,
                color=colors[method],
                s=27,
                alpha=0.75,
                label=labels([method])[0],
            )
        c.axvline(0, color=GRAY, lw=0.8)
        c.axhline(0, color=GRAY, lw=0.8)
        c.set(xlabel="目标距离改善", ylabel="独立 P(Tripel) 变化")
        c.legend(fontsize=8)
    else:
        raise ValueError("Independent style evaluation not ready")
    panel(c, "C", "未用于优化的风格验证")
    for method, sub in outer.groupby("method", sort=False):
        failed = sub.loc[~sub.strict_nonzero]
        passed = sub.loc[sub.strict_nonzero]
        d.scatter(failed.movement, failed.distance_gain, facecolors="none", edgecolors=colors[method], s=27, alpha=0.8)
        d.scatter(passed.movement, passed.distance_gain, color=colors[method], s=27, alpha=0.8)
    d.axvline(0.01, color=GRAY, ls="--", lw=0.8)
    d.axhline(0, color=GRAY, lw=0.8)
    d.set(xlabel="标准化平均绝对移动", ylabel="目标距离改善")
    d.legend(handles=[Line2D([], [], marker="o", color=GRAY, ls="", label="严格非零"), Line2D([], [], marker="o", markerfacecolor="none", color=GRAY, ls="", label="回退"), Line2D([], [], color=GRAY, ls="--", label="移动下限")], fontsize=8, loc="upper left", frameon=True)
    panel(d, "D", "实际移动与严格非零设计")
    grid(d)
    export(
        fig,
        "v3_q3_comparison",
        [path],
        {
            "source_results": frame,
            "summary": pd.DataFrame(summaries),
            "outer_plot": outer,
        },
        {
            "strict_success": "owner-provided full hard constraints, positive target gain and movement floor",
            "full_vs_outer": "open circles = full-data design; filled diamonds = held-out evaluation",
            "independent_style": "style discriminator is evaluation-only; no probability fabricated",
            "movement_panel": "filled markers are strict nonzero; open markers are fallback; dashed line is movement floor 0.01",
            "uncertainty": "source observations shown; no population CI with n=11 claimed",
        },
    )


def q3_search():
    path = Q3 / "q3v3_candidates.csv"
    frame = read_csv(path, ["scope", "fold", "method", "beer", "evaluation_order", "strict_feasible", "target_distance_reduction", "max_sensory_violation", "chemical_pass", "movement_mean_abs_training_scale"])
    frame = frame.rename(columns={"evaluation_order":"evaluation", "strict_feasible":"strict_nonzero", "target_distance_reduction":"distance_gain", "movement_mean_abs_training_scale":"movement"})
    frame["scope"] = frame.scope.map({"outer_oof":"outer", "full_data_exploratory":"full"})
    if frame.scope.isna().any():
        raise ValueError("Unknown evaluation scope")
    frame["strict_nonzero"] = boolean(frame.strict_nonzero)
    frame["chemical_pass"] = boolean(frame.chemical_pass)
    reconstructed = frame.chemical_pass & (frame.max_sensory_violation <= 1e-8) & (frame.movement >= 0.01) & (frame.distance_gain > 1e-8)
    if not reconstructed.eq(frame.strict_nonzero).all():
        raise ValueError("Strict candidate flags disagree with saved constraint fields")
    # All candidates are retained; main plot uses held-out scopes only.
    outer = frame.loc[frame.scope == "outer"].copy()
    if outer.empty:
        raise ValueError("No completed outer candidate history")
    if outer.duplicated(["method", "fold", "beer", "evaluation"]).any():
        raise ValueError("Repeated candidate evaluation key")
    counts = outer.groupby(["method", "fold", "beer"]).size().unstack("method")
    if counts.isna().any().any() or (counts.nunique(axis=1) > 1).any():
        raise ValueError(
            "Search comparisons require equal completed evaluation budgets"
        )
    if not counts.eq(600).all().all():
        raise ValueError("Expected exactly 600 evaluations per source and method")
    for _, group in outer.groupby(["method", "fold", "beer"]):
        if set(group.evaluation) != set(range(600)):
            raise ValueError("Evaluation order must be exactly 0..599")
    methods = list(outer.method.unique())
    colors = dict(zip(methods, METHOD_COLORS))
    fig = plt.figure(figsize=(6.4, 4.4), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1])
    a, b, c, d = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2)]
    for method, sub in outer.groupby("method", sort=False):
        a.scatter(
            sub.max_sensory_violation,
            sub.distance_gain,
            color=colors[method],
            s=5,
            alpha=0.18,
            rasterized=True,
            label=labels([method])[0],
        )
        strict = sub.loc[sub.strict_nonzero]
        a.scatter(
            strict.max_sensory_violation,
            strict.distance_gain,
            facecolors="none",
            edgecolors=colors[method],
            s=30,
            lw=0.7,
        )
    a.axvline(0, color=GRAY, lw=0.8)
    a.axhline(0, color=GRAY, lw=0.8)
    a.set_xscale("symlog", linthresh=0.001)
    a.set_xlim(left=0)
    a.set(xlabel="最大感官正部风险", ylabel="目标距离改善")
    a.legend(fontsize=8, markerscale=2)
    panel(a, "A", "真实候选的风险与收益")
    histories = []
    for key, sub in outer.groupby(["method", "fold", "beer"], sort=False):
        sub = sub.sort_values("evaluation", kind="stable")
        gain = np.where(sub.strict_nonzero, sub.distance_gain, 0)
        best = np.maximum.accumulate(np.maximum(gain, 0))
        history = pd.DataFrame(
            {
                "method": key[0],
                "fold": key[1],
                "beer": key[2],
                "evaluation": sub.evaluation,
                "best_strict_gain": best,
            }
        )
        histories.append(history)
        b.step(
            sub.evaluation, best, where="post", color=colors[key[0]], alpha=0.27, lw=0.9
        )
    history = pd.concat(histories, ignore_index=True)
    average = history.groupby(
        ["method", "evaluation"], as_index=False
    ).best_strict_gain.mean()
    for method, sub in average.groupby("method", sort=False):
        b.step(
            sub.evaluation,
            sub.best_strict_gain,
            where="post",
            color=colors[method],
            lw=2,
            label=labels([method])[0],
        )
    b.set(xlabel="实际候选评估序号", ylabel="累计最佳严格改善")
    b.legend(fontsize=8)
    panel(b, "B", "逐源细线与跨源均值")
    grid(b)
    stage_rows = []
    for method, sub in outer.groupby("method", sort=False):
        for label, mask in [
            ("全部", np.ones(len(sub), dtype=bool)),
            ("化学通过", sub.chemical_pass.to_numpy()),
            (
                "感官不增",
                (sub.chemical_pass & (sub.max_sensory_violation <= 1e-8)).to_numpy(),
            ),
            ("严格非零", sub.strict_nonzero.to_numpy()),
        ]:
            stage_rows.append(
                {
                    "method": method,
                    "stage": label,
                    "n": int(mask.sum()),
                    "fraction": float(mask.mean()),
                }
            )
    stages = pd.DataFrame(stage_rows)
    stage_order = ["全部", "化学通过", "感官不增", "严格非零"]
    for method, sub in stages.groupby("method", sort=False):
        values = sub.set_index("stage").loc[stage_order, "fraction"]
        c.plot(np.arange(4), values, marker="o", color=colors[method], lw=1.5)
    c.set(
        xticks=np.arange(4),
        xticklabels=stage_order,
        ylabel="候选保留比例",
        ylim=(-0.03, 1.03),
    )
    c.tick_params(axis="x", labelsize=8)
    panel(c, "C", "约束筛选的真实损耗")
    grid(c)
    sensitivity = []
    for method, sub in outer.groupby("method", sort=False):
        for eps in [0, 0.001, 0.005, 0.01, 0.025, 0.05]:
            accepted = sub.loc[
                sub.chemical_pass
                & (sub.max_sensory_violation <= eps + 1e-8)
                & (sub.movement >= 0.01)
                & (sub.distance_gain > 1e-8)
            ]
            n_total = sub[["fold", "beer"]].drop_duplicates().shape[0]
            n_ok = accepted[["fold", "beer"]].drop_duplicates().shape[0]
            sensitivity.append(
                {
                    "method": method,
                    "epsilon": eps,
                    "source_count": n_total,
                    "accepted_sources": n_ok,
                    "fraction": n_ok / n_total,
                }
            )
    sensitivity = pd.DataFrame(sensitivity)
    for method, sub in sensitivity.groupby("method", sort=False):
        d.plot(sub.epsilon, sub.fraction, marker="o", color=colors[method], lw=1.4)
    d.axvline(0, color=GRAY, lw=0.8)
    d.set(
        xlabel="感官容忍量 ε（仅敏感性）", ylabel="非零设计源酒比例", ylim=(-0.03, 1.03),
        xticks=[0, 0.01, 0.025, 0.05], xticklabels=["0", "0.01", "0.025", "0.05"]
    )
    panel(d, "D", "化学约束始终不放宽")
    grid(d)
    export(
        fig,
        "v3_q3_search",
        [path],
        {
            "candidates": frame,
            "history": history,
            "history_mean": average,
            "attrition": stages,
            "sensitivity": sensitivity,
        },
        {
            "history": "stepwise cumulative max after actual candidate order; no smoothing",
            "cloud": "all held-out candidate points; open rings identify strict nonzero feasible candidates",
            "risk_scale": "nonnegative maximum positive part of five protected raw-mean and upper-guard deltas; symlog linear to 0.001",
            "epsilon": "diagnostic only; chemical hard constraints fixed; sensory tolerance 1e-8, gain >1e-8, movement >=0.01; main result epsilon=0",
            "source_level": "fold+beer pair, not candidate as independent experimental replicate",
        },
    )


def native_q3_full_tables():
    """Adapt saved full-data endpoints without training an outcome model."""
    path = Q3 / "q3v3_endpoints.csv"
    raw = read_csv(path, ["scope", "fold", "method", "beer", "strict_nonzero", "distance_before", "distance_after"])
    full = raw.loc[raw.scope.eq("full_data_exploratory")].copy()
    if full.empty:
        raise ValueError("No completed full-data endpoints")
    full["scope"] = "full"
    data_path = ROOT / "artifacts" / "data_bundle.npz"
    from q3 import _fit_imputer, _training_scale
    with np.load(data_path, allow_pickle=False) as data:
        features = data["feature_names"].astype(str).tolist()
        filled, _ = _fit_imputer(data["X_raw"].astype(float))
        scale = _training_scale(filled)
    required = set(features) | {"source_" + f for f in features}
    if required - set(full.columns):
        raise ValueError("Incomplete stored endpoint chemical spectrum")
    chemical = []
    for _, row in full.iterrows():
        chemical.append(pd.DataFrame({"scope": "full", "fold": row.fold, "method": row.method, "beer": row.beer, "feature": features, "source": [row["source_" + f] for f in features], "after": [row[f] for f in features], "train_scale": scale}))
    chemical = pd.concat(chemical, ignore_index=True)
    coef_path = Q3 / "q3v3_coefficients.csv"
    coef = read_csv(coef_path, ["scope", "fold", "method", "beer", "module", "selected_coefficient"])
    coef = coef.loc[coef.scope.eq("full_data_exploratory")].copy()
    keys = ["scope", "fold", "method", "beer", "module"]
    if coef.groupby(keys, dropna=False).selected_coefficient.nunique(dropna=False).gt(1).any():
        raise ValueError("Inconsistent repeated module coefficients")
    coef = coef.drop_duplicates(keys).rename(columns={"selected_coefficient": "coefficient"})
    coef["scope"] = "full"
    return full, chemical, coef, path, coef_path, data_path


def q3_mechanism():
    """Full-data design geometry only, in a descriptive real-data PCA."""
    result, chemical, coefficients, final_path, coefficient_path, data_path = native_q3_full_tables()
    result["strict_nonzero"] = boolean(result.strict_nonzero)
    # This selection is for mechanism display and never replaces outer evaluation.
    successful = result.loc[(result.scope == "full") & result.strict_nonzero].copy()
    successful["distance_gain"] = successful.distance_before - successful.distance_after
    signed_methods = [
        m
        for m in result.loc[result.scope == "full", "method"].unique()
        if "signed" in m.lower() or "compensation" in m.lower()
    ]
    if len(signed_methods) != 1:
        raise ValueError(
            "Exactly one specified signed-module method is required for mechanism figure"
        )
    method = signed_methods[0]
    chosen = successful.loc[successful.method == method].sort_values(
        ["distance_gain", "beer"], ascending=[False, True]
    )
    if chosen.empty:
        raise NotApplicable("No strict successful full-data signed design; mechanism figure omitted")
    # All actual endpoints are drawn; only a maximum of three are named.
    data_path = ROOT / "artifacts" / "data_bundle.npz"
    with np.load(data_path, allow_pickle=False) as bundle:
        data = {key: bundle[key] for key in bundle.files}
    X = data["X_raw"].astype(float)
    features = list(data["feature_names"].astype(str))
    styles = data["styles"].astype(str)
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    pca = PCA(n_components=2, svd_solver="full")
    coordinates = pca.fit_transform(scaler.fit_transform(imputer.fit_transform(X)))
    endpoints = []
    for row in result.loc[
        (result.scope == "full") & (result.method == method)
    ].itertuples():
        sub = (
            chemical.loc[
                (chemical.scope == "full")
                & (chemical.method == method)
                & (chemical.beer == row.beer)
            ]
            .set_index("feature")
            .reindex(features)
        )
        if sub[["source", "after"]].isna().any().any():
            raise ValueError("Incomplete full-data spectrum")
        two = pca.transform(
            scaler.transform(imputer.transform(sub[["source", "after"]].to_numpy().T))
        )
        endpoints.append(
            {
                "beer": row.beer,
                "method": method,
                "source_pc1": two[0, 0],
                "source_pc2": two[0, 1],
                "after_pc1": two[1, 0],
                "after_pc2": two[1, 1],
                "strict_nonzero": row.strict_nonzero,
            }
        )
    endpoints = pd.DataFrame(endpoints)
    real = pd.DataFrame(
        {"style": styles, "pc1": coordinates[:, 0], "pc2": coordinates[:, 1]}
    )
    fig = plt.figure(figsize=(6.4, 5.2), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.2, 1])
    a, b, c = (
        fig.add_subplot(gs[0, :]),
        fig.add_subplot(gs[1, 0]),
        fig.add_subplot(gs[1, 1]),
    )
    a.scatter(
        real.pc1, real.pc2, color="#D7DDE1", s=15, alpha=0.65, label="全部真实样本"
    )
    tripel = real.loc[real["style"] == "Tripel"]
    a.scatter(
        tripel.pc1,
        tripel.pc2,
        color=GOLD,
        s=25,
        marker="^",
        alpha=0.75,
        label="真实 Tripel",
    )
    for i, row in enumerate(endpoints.itertuples()):
        a.scatter(
            row.source_pc1,
            row.source_pc2,
            s=50,
            facecolors="none",
            edgecolors=BLUE,
            lw=1,
            zorder=4,
        )
        if row.strict_nonzero:
            a.annotate(
                "",
                xy=(row.after_pc1, row.after_pc2),
                xytext=(row.source_pc1, row.source_pc2),
                arrowprops={"arrowstyle": "-|>", "color": TEAL, "lw": 1.2},
                zorder=3,
            )
            a.scatter(row.after_pc1, row.after_pc2, s=28, color=TEAL, zorder=5)
    for row in endpoints.loc[endpoints.beer.isin(chosen.head(3).beer)].itertuples():
        a.annotate(
            str(row.beer),
            (row.after_pc1, row.after_pc2),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=9,
        )
    a.set(
        xlabel=f"PC1 ({pca.explained_variance_ratio_[0]:.1%})",
        ylabel=f"PC2 ({pca.explained_variance_ratio_[1]:.1%})",
    )
    a.legend(fontsize=8, ncol=2, loc="best")
    panel(a, "A", f"全数据端点 严格非零 {successful.loc[successful.method == method].shape[0]} 款")
    coef = coefficients.loc[
        (coefficients.scope == "full")
        & (coefficients.method == method)
        & coefficients.beer.isin(chosen.beer)
    ].copy()
    matrix = coef.pivot(index="module", columns="beer", values="coefficient").fillna(0)
    # Heatmap is appropriate for signed module-by-design coefficients.
    limit = max(float(np.abs(matrix.to_numpy()).max()), 1e-9)
    image = b.imshow(
        matrix.to_numpy(),
        aspect="auto",
        cmap="BrBG",
        norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit),
    )
    b.set(
        xticks=np.arange(len(matrix.columns)),
        xticklabels=matrix.columns.astype(str),
        yticks=np.arange(len(matrix)),
        yticklabels=matrix.index,
        xlabel="源酒 ID",
        ylabel="训练数据共变模块",
    )
    if len(matrix.columns) > 8:
        b.tick_params(axis="x", rotation=90, labelsize=8)
    fig.colorbar(image, ax=b, pad=0.02, shrink=0.8, label="有符号系数")
    panel(b, "B", "实际选择的模块系数")
    change = chemical.loc[
        (chemical.scope == "full")
        & (chemical.method == method)
        & chemical.beer.isin(chosen.beer)
    ].copy()
    change["standardized_change"] = (change.after - change.source) / change.train_scale
    summaries = []
    for i, (beer, sub) in enumerate(change.groupby("beer", sort=True)):
        values = sub.standardized_change.to_numpy()
        positive = float(np.maximum(values, 0).sum())
        negative = float(np.minimum(values, 0).sum())
        c.barh(i, positive, color=TEAL, height=0.6)
        c.barh(i, negative, color=RED, height=0.6)
        summaries.append(
            {
                "beer": beer,
                "positive_sum_standardized": positive,
                "negative_sum_standardized": negative,
            }
        )
    c.axvline(0, color=GRAY, lw=0.8)
    c.set(
        yticks=np.arange(len(summaries)),
        yticklabels=[str(s["beer"]) for s in summaries],
        xlabel="全 231 字段标准化变化之和",
        ylabel="源酒 ID",
    )
    panel(c, "C", "实际谱变化的符号分解")
    grid(c, "x")
    export(
        fig,
        "v3_q3_mechanism",
        [coefficient_path, final_path, data_path, ROOT / "q3.py"],
        {
            "real_pca": real,
            "endpoints_pca": endpoints,
            "module_coefficients": coef,
            "chemical_change": change,
            "signed_change": pd.DataFrame(summaries),
        },
        {
            "scope": "full-data final design; not held-out success evidence",
            "PCA": "median imputation + standardization + PCA fit on 250 actual beers, endpoints transformed only",
            "projection": "two-dimensional descriptor, not the optimization distance",
            "all_endpoints": "retained; maximum three labels selected by target gain descending then beer id",
            "coefficient": "owner's saved signed search coefficients; final projected chemical changes plotted separately",
        },
    )


def q3_fingerprint():
    result, chemical, _coefficients, final_path, _coefficient_path, data_path = native_q3_full_tables()
    targets = [col.removeprefix("source_raw_") for col in result.columns if col.startswith("source_raw_")]
    if len(targets) != 50:
        raise ValueError("Expected 50 saved sensory predictions")
    required = {prefix + target for prefix in ("after_raw_", "source_upper_", "after_upper_") for target in targets}
    if required - set(result.columns):
        raise ValueError("Incomplete saved sensory endpoint")
    sensory_rows = []
    for _, row in result.iterrows():
        sensory_rows.append(pd.DataFrame({"scope": "full", "method": row.method, "beer": row.beer, "target": targets, "source": [row["source_raw_" + t] for t in targets], "after": [row["after_raw_" + t] for t in targets], "source_upper": [row["source_upper_" + t] for t in targets], "after_upper": [row["after_upper_" + t] for t in targets]}))
    sensory = pd.concat(sensory_rows, ignore_index=True)
    result["strict_nonzero"] = boolean(result.strict_nonzero)
    result["gain"] = result.distance_before - result.distance_after
    is_signed = result.method.astype(str).str.contains(
        "signed|compensation", case=False, regex=True
    )
    candidates = result.loc[
        (result.scope == "full") & result.strict_nonzero & is_signed
    ].sort_values(["gain", "method", "beer"], ascending=[False, True, True])
    if candidates.empty:
        raise NotApplicable(
            "No strict successful full-data signed design; fingerprint omitted"
        )
    selected = candidates.iloc[0]
    chem = chemical.loc[
        (chemical.scope == selected.scope)
        & (chemical.method == selected.method)
        & (chemical.beer == selected.beer)
    ].copy()
    sen = sensory.loc[
        (sensory.scope == selected.scope)
        & (sensory.method == selected.method)
        & (sensory.beer == selected.beer)
    ].copy()
    dictionary_path = ROOT / "tables" / "feature_dictionary.csv"
    dictionary = read_csv(dictionary_path, ["field_name", "display_name", "origin"])
    chem = chem.merge(
        dictionary[["field_name", "display_name", "origin"]],
        left_on="feature",
        right_on="field_name",
        validate="one_to_one",
    )
    chem = chem.sort_values(["origin", "display_name"], kind="stable")
    chem["standardized_change"] = (chem.after - chem.source) / chem.train_scale
    chem["position_id"] = np.arange(1, len(chem) + 1)
    sen = sen.sort_values("target", kind="stable")
    sen["position_id"] = np.arange(1, len(sen) + 1)
    sen["mean_slack"] = sen.source - sen.after
    sen["upper_slack"] = sen.source_upper - sen.after_upper
    if len(chem) != 231 or len(sen) != 50:
        raise ValueError("Fingerprint requires all 231 chemical and 50 sensory fields")
    fig = plt.figure(figsize=(6.5, 7.4), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.2, 1])
    a, b = (
        fig.add_subplot(gs[0, 0], projection="polar"),
        fig.add_subplot(gs[0, 1], projection="polar"),
    )
    c, d = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    theta = np.linspace(0, 2 * np.pi, len(chem), endpoint=False)
    values = chem.standardized_change.to_numpy()
    # A constant ring is zero; inward/outward bars encode negative/positive Δ.
    limit = max(np.abs(values).max(), 0.05)
    base = 1.12 * limit
    a.bar(
        theta,
        values,
        bottom=base,
        width=2 * np.pi / len(chem) * 0.9,
        color=np.where(values >= 0, TEAL, RED),
        lw=0,
    )
    a.plot(np.linspace(0, 2 * np.pi, 500), np.full(500, base), color=GRAY, lw=0.6)
    a.set_theta_zero_location("N")
    a.set_theta_direction(-1)
    a.set(ylim=(0, 2.35 * limit), yticks=[], xticks=[])
    a.spines["polar"].set_visible(False)
    groups = []
    start = 0
    for origin, sub in chem.groupby("origin", sort=False):
        mid = 2 * np.pi * (start + (len(sub) - 1) / 2) / len(chem)
        a.text(mid, 2.32 * limit, str(origin), ha="center", va="center", fontsize=8)
        groups.append(
            {"origin": origin, "start_id": start + 1, "end_id": start + len(sub)}
        )
        start += len(sub)
    panel(a, "A", f"Beer {selected.beer} 全 231 化学字段")
    theta_s = np.linspace(0, 2 * np.pi, len(sen), endpoint=False)
    closed = np.r_[theta_s, theta_s[0]]
    b.plot(
        closed,
        np.r_[sen.source, sen.source.iloc[0]],
        color=BLUE,
        lw=1.1,
        label="源谱预测",
    )
    b.plot(
        closed,
        np.r_[sen.after, sen.after.iloc[0]],
        color=TEAL,
        lw=1.1,
        label="设计谱预测",
    )
    b.set_theta_zero_location("N")
    b.set_theta_direction(-1)
    tick = np.arange(0, 50, 5)
    b.set(
        ylim=(0, 6),
        yticks=[2, 4, 6],
        xticks=theta_s[tick],
        xticklabels=(tick + 1).astype(str),
    )
    b.tick_params(labelsize=8)
    b.set_rlabel_position(25)
    b.legend(loc="lower center", bbox_to_anchor=(0.5, -0.2), fontsize=8)
    panel(b, "B", "50 感官代理强度 0–6")
    largest = (
        chem.assign(abs_change=chem.standardized_change.abs())
        .sort_values(["abs_change", "feature"], ascending=[False, True])
        .head(8)
        .sort_values("standardized_change")
    )
    names = largest.display_name.astype(str).str.replace(" ", "\n", n=1)
    c.barh(
        np.arange(len(largest)),
        largest.standardized_change,
        color=np.where(largest.standardized_change >= 0, TEAL, RED),
        height=0.65,
    )
    c.set(yticks=np.arange(len(largest)), yticklabels=names, xlabel="Δ / 训练尺度")
    c.tick_params(axis="y", labelsize=8)
    c.axvline(0, color=GRAY, lw=0.8)
    panel(c, "C", "最大绝对变化的 8 个字段")
    grid(c, "x")
    protected = ["X4vg", "DMS", "diacetyl", "t2n", "stale_hops"]
    p = sen.loc[sen.target.str.lower().isin([x.lower() for x in protected])].copy()
    if len(p) != 5:
        raise ValueError("Five protected sensory targets not found")
    y = np.arange(len(p))
    d.hlines(y, p.mean_slack, p.upper_slack, color=GRAY, lw=1)
    d.scatter(p.mean_slack, y, color=TEAL, s=32, label="均值余量")
    d.scatter(
        p.upper_slack,
        y,
        facecolors="none",
        edgecolors=GOLD,
        marker="D",
        s=33,
        label="上界余量",
    )
    d.axvline(0, color=GRAY, ls="--", lw=0.8)
    d.set(yticks=y, yticklabels=p.target, xlabel="源预测 − 设计预测")
    d.set_xscale("symlog", linthresh=0.001)
    d.legend(fontsize=8, loc="best")
    panel(d, "D", "五项感官硬保护余量")
    grid(d, "x")
    export(
        fig,
        "v3_q3_fingerprint",
        [final_path, data_path, dictionary_path, ROOT / "q3.py"],
        {
            "chemical_all231": chem,
            "sensory_all50": sen,
            "chemical_groups": pd.DataFrame(groups),
            "largest8": largest,
            "protected5": p,
        },
        {
            "scope": "largest target-distance gain among full-data strictly feasible endpoints; tie by method and beer",
            "chemical": "all 231 fields source→endpoint Δ divided by full-training max(IQR, 0.1 SD) scale; zero is circular baseline",
            "sensory": "all 50 frozen Q1 predictions, not synthetic measured panel ratings; numbered alphabetical order maps to CSV",
            "slack": "source minus endpoint; nonnegative means protected; symlog linear in ±0.001 raw units",
            "largest8": "absolute standardized chemical change, all fields retained in circular panel and source",
        },
    )


def q3_module_posthoc():
    """Fold-local, verified post-hoc exploration, kept separate from the main comparison."""
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    folder = Q3 / "source_module_lp_exploratory"
    endpoint_path, coef_path = folder / "q3v3_endpoints.csv", folder / "q3v3_coefficients.csv"
    verification_path = folder / "verification.json"
    verification = json.loads(verification_path.read_text(encoding="utf-8"))
    if verification.get("status") != "passed" or not verification.get("frozen_manifest_verified"):
        raise ValueError("Post-hoc endpoints have not passed independent verification")
    raw = read_csv(endpoint_path, ["scope", "method", "fold", "beer", "strict_nonzero", "selected_candidate_id"])
    subset = raw.loc[(raw.scope == "outer_oof") & (raw.method == "source_module_lp_exploratory")].copy()
    subset["strict_nonzero"] = boolean(subset.strict_nonzero)
    if len(subset) != 11 or subset.beer.duplicated().any():
        raise ValueError("Post-hoc evaluation must cover 11 held-out sources")
    success = subset.loc[subset.strict_nonzero].sort_values("beer")
    if success.empty:
        raise NotApplicable("Post-hoc exploration has no strict nonzero endpoint")
    if len(success) != 2:
        raise ValueError("Two-panel layout requires exactly two verified endpoints")
    constraint_path = folder / "q3v3_independent_constraints.csv"
    constraints = read_csv(constraint_path, ["scope", "method", "fold", "beer", "kind", "item", "source_missing"])
    missing = constraints.loc[(constraints.scope == "outer_oof") & (constraints.method == "source_module_lp_exploratory") & (constraints.kind == "chemical") & (constraints.item == "X2.3.butanedione")].copy()
    missing["source_missing"] = boolean(missing.source_missing)
    keys_missing = set(map(tuple, missing.loc[missing.source_missing, ["fold", "beer"]].to_numpy()))
    if not set(map(tuple, success[["fold", "beer"]].to_numpy())) <= keys_missing:
        raise ValueError("Missing-diacetyl note does not match verified source constraints")
    coef = read_csv(coef_path, ["scope", "method", "fold", "beer", "module", "selected_coefficient"])
    coef = coef.loc[(coef.scope == "outer_oof") & (coef.method == "source_module_lp_exploratory")].copy()
    keys = ["scope", "method", "fold", "beer", "module"]
    if coef.groupby(keys).selected_coefficient.nunique(dropna=False).gt(1).any():
        raise ValueError("Repeated module coefficients disagree")
    coef = coef.drop_duplicates(keys)
    data_path = ROOT / "artifacts" / "data_bundle.npz"
    splits_path = ROOT / "artifacts" / "splits.npz"
    with np.load(data_path, allow_pickle=False) as b:
        X, styles, names = b["X_raw"].astype(float), b["styles"].astype(str), b["feature_names"].astype(str).tolist()
    projections, scores, chosen_coefficients = [], [], []
    fig, axes = plt.subplots(2, 2, figsize=(6.4, 4.4), layout="constrained")
    with np.load(splits_path, allow_pickle=False) as splits:
        for col, (_, row) in enumerate(success.iterrows()):
            fold = int(row.fold); idx = splits[f"train_{fold}"]
            imp, scale, pca = SimpleImputer(strategy="median"), StandardScaler(), PCA(n_components=2, svd_solver="full")
            train = pca.fit_transform(scale.fit_transform(imp.fit_transform(X[idx])))
            pair = np.asarray([[row["source_" + n] for n in names], [row[n] for n in names]], dtype=float)
            coords = pca.transform(scale.transform(imp.transform(pair)))
            ax=axes[0,col]
            ax.scatter(train[:,0], train[:,1], s=13, color="#D3DADD", alpha=0.7)
            t = styles[idx] == "Tripel"
            ax.scatter(train[t,0], train[t,1], s=20, marker="^", color=GOLD, alpha=0.7)
            ax.scatter(*coords[0], s=40, facecolors="none", edgecolors=BLUE, zorder=5)
            ax.annotate("",xy=coords[1],xytext=coords[0],arrowprops={"arrowstyle":"-|>","color":TEAL,"lw":1.4},zorder=6)
            ax.scatter(*coords[1],s=26,color=TEAL,zorder=6)
            center = coords.mean(axis=0)
            ax.set(xlim=(center[0]-4,center[0]+4),ylim=(center[1]-4,center[1]+4),xlabel=f"PC1 ({pca.explained_variance_ratio_[0]:.1%})",ylabel=f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
            ax.set_aspect("equal",adjustable="box")
            panel(ax,chr(65+col),f"酒 {int(row.beer)}  折 {fold} 局部视图")
            for kind,xy in zip(["source","endpoint"],coords):
                projections.append({"beer":row.beer,"fold":fold,"kind":kind,"pc1":xy[0],"pc2":xy[1]})
            scores.extend({"beer":row.beer,"fold":fold,"training_index":int(i),"style":st,"pc1":xy[0],"pc2":xy[1]} for i,st,xy in zip(idx,styles[idx],train))
            co = coef.loc[(coef.fold == fold) & (coef.beer == row.beer)].sort_values("module")
            if co.empty: raise ValueError("Selected endpoint has no module coefficients")
            chosen_coefficients.append(co)
            bx=axes[1,col]; y=np.arange(len(co)); vals=co.selected_coefficient.to_numpy()
            bx.barh(y,vals,color=np.where(vals>=0,TEAL,RED),height=0.65)
            bx.axvline(0,color=GRAY,lw=0.8); bx.set(yticks=y,yticklabels=co.module,xlabel="选中模块系数")
            bx.invert_yaxis(); grid(bx,"x"); panel(bx,chr(67+col),f"酒 {int(row.beer)}  折内模块")
    fig.suptitle("后验探索：局部邻域的折外严格非零端点\n空心为源谱，实心为端点，三角为 Tripel；二乙酰缺失按训练折填充",fontsize=8.5)
    export(fig,"v3_q3_module_posthoc",[endpoint_path,coef_path,verification_path,constraint_path,data_path,splits_path],{"endpoints":success,"projections":pd.DataFrame(projections),"training_pca":pd.DataFrame(scores),"coefficients":pd.concat(chosen_coefficients,ignore_index=True)}, {"scope":"post-hoc source-module exploration, not prespecified main comparison; two strict nonzero out of 11 sources", "selection":"selected endpoints arise from local_fill; not LP direct results", "PCA":"each panel fitted solely on its own outer-training fold; axes cropped to an eight-by-eight local window", "missing":"diacetyl missing in both sources; guard compares imputed training-fold values", "coefficients":"module identifiers are fold-specific and not directly comparable across panels"})


def q3_posthoc():
    """Verified coordinate-cone exploratory OOF endpoints, with fold-local PCA."""
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    folder = Q3 / "coordinate_cone_exploratory"
    endpoint_path, coef_path = folder / "q3v3_endpoints.csv", folder / "q3v3_coefficients.csv"
    candidate_path, verification_path = folder / "q3v3_candidates.csv", folder / "verification.json"
    constraint_path = folder / "q3v3_independent_constraints.csv"
    verification = json.loads(verification_path.read_text(encoding="utf-8"))
    if verification.get("status") != "passed" or not verification.get("frozen_manifest_verified"):
        raise ValueError("Coordinate exploration requires independent verification")
    e=read_csv(endpoint_path,["scope","fold","beer","method","strict_nonzero","selected_candidate_id","distance_before","distance_after","discriminator_p_source","discriminator_p_after"])
    e=e.loc[(e.scope=="outer_oof") & (e.method=="coordinate_cone_exploratory")].copy(); e["strict_nonzero"]=boolean(e.strict_nonzero)
    if len(e)!=11 or e.beer.duplicated().any(): raise ValueError("Expected 11 unique OOF sources")
    success=e.loc[e.strict_nonzero].sort_values(["fold","beer"]).copy()
    if len(success)!=5: raise ValueError("Expected five independently verified strict OOF endpoints")
    candidates=read_csv(candidate_path,["scope","fold","beer","method","candidate_id","metadata_json"])
    cand=candidates.loc[(candidates.scope=="outer_oof") & (candidates.method=="coordinate_cone_exploratory")]
    selected=success.merge(cand[["fold","beer","candidate_id","metadata_json"]],left_on=["fold","beer","selected_candidate_id"],right_on=["fold","beer","candidate_id"],validate="one_to_one")
    selected["phase"]=[json.loads(x)["phase"] for x in selected.metadata_json]
    if not selected.phase.isin(["lp_backtrack","trust_neighborhood"]).all(): raise ValueError("Unknown candidate origin")
    coef=read_csv(coef_path,["scope","fold","beer","method","feature","coefficient_train_scale"])
    coef=coef.loc[(coef.scope=="outer_oof")&(coef.method=="coordinate_cone_exploratory")].merge(selected[["fold","beer"]],on=["fold","beer"],validate="many_to_one")
    if coef.duplicated(["fold","beer","feature"]).any() or coef.groupby(["fold","beer"]).size().ne(64).any(): raise ValueError("Expected 64 unique saved coordinates per endpoint")
    constraint=read_csv(constraint_path,["scope","fold","beer","method","kind","item","source_missing"])
    missing=constraint.loc[(constraint.scope=="outer_oof") & (constraint.method=="coordinate_cone_exploratory") & (constraint.kind=="chemical") & (constraint.item=="X2.3.butanedione")].copy()
    missing["source_missing"]=boolean(missing.source_missing)
    missing_keys=set(map(tuple,missing.loc[missing.source_missing,["fold","beer"]].to_numpy()))
    selected["diacetyl_missing"]=[(r.fold,r.beer) in missing_keys for r in selected.itertuples()]
    if selected.diacetyl_missing.sum()!=1 or not selected.loc[selected.diacetyl_missing,"beer"].eq(28).all(): raise ValueError("Missing-diacetyl note needs revision")
    data_path, splits_path = ROOT/"artifacts"/"data_bundle.npz", ROOT/"artifacts"/"splits.npz"
    with np.load(data_path,allow_pickle=False) as b:
        X, styles, names = b["X_raw"].astype(float),b["styles"].astype(str),b["feature_names"].astype(str).tolist()
    fig=plt.figure(figsize=(6.4,4.8),layout="constrained");gs=fig.add_gridspec(2,2)
    axes=[fig.add_subplot(gs[i,j]) for i in range(2) for j in range(2)]; projections=[]; training=[]
    with np.load(splits_path,allow_pickle=False) as split:
        for ax,(fold,sub) in zip(axes[:2],selected.groupby("fold",sort=True)):
            idx=split[f"train_{int(fold)}"]; imp=SimpleImputer(strategy="median"); scaler=StandardScaler(); pca=PCA(n_components=2,svd_solver="full")
            pc=pca.fit_transform(scaler.fit_transform(imp.fit_transform(X[idx])))
            ax.scatter(pc[:,0],pc[:,1],s=11,color="#D3DADD",alpha=.65)
            mask=styles[idx]=="Tripel"; ax.scatter(pc[mask,0],pc[mask,1],s=20,color=GOLD,marker="^",alpha=.75)
            points=[]
            for _,row in sub.iterrows():
                pair=np.array([[row["source_"+n] for n in names],[row[n] for n in names]],dtype=float)
                xy=pca.transform(scaler.transform(imp.transform(pair)));points.extend(xy)
                ax.scatter(*xy[0],s=35,facecolors="none",edgecolors=BLUE,zorder=4)
                ax.annotate("",xy=xy[1],xytext=xy[0],arrowprops={"arrowstyle":"-|>","color":TEAL,"lw":1.2},zorder=5)
                ax.scatter(*xy[1],s=22,color=TEAL,zorder=6);ax.annotate(str(int(row.beer)),xy[1],xytext=(3,3),textcoords="offset points",fontsize=8)
                for kind,p in zip(["source","endpoint"],xy): projections.append({"fold":fold,"beer":row.beer,"kind":kind,"pc1":p[0],"pc2":p[1]})
            points=np.asarray(points); lo=points.min(axis=0)-1.8; hi=points.max(axis=0)+1.8
            ax.set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),xlabel=f"PC1 ({pca.explained_variance_ratio_[0]:.1%})",ylabel=f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
            panel(ax,chr(65+axes.index(ax)),f"折 {int(fold)}  局部视图")
            training.extend({"fold":fold,"training_index":int(i),"style":st,"pc1":p[0],"pc2":p[1]} for i,st,p in zip(idx,styles[idx],pc))
    c,d=axes[2:]; selected["gain"]=selected.distance_before-selected.distance_after; selected["p_delta"]=selected.discriminator_p_after-selected.discriminator_p_source
    for _,r in selected.iterrows():
        c.scatter(r.gain,r.p_delta,s=38,color=GOLD if r.diacetyl_missing else TEAL,marker="D" if r.diacetyl_missing else "o")
        offset=(-20,-11) if int(r.beer)==230 else (4,3)
        c.annotate(str(int(r.beer)),(r.gain,r.p_delta),xytext=offset,textcoords="offset points",fontsize=8)
    c.axhline(0,color=GRAY,lw=.8);c.axvline(0,color=GRAY,lw=.8);c.set(xlabel="目标距离改善",ylabel="独立 P(Tripel) 变化");panel(c,"C","独立风格判别")
    coef["positive"]=coef.coefficient_train_scale.clip(lower=0);coef["negative"]=coef.coefficient_train_scale.clip(upper=0)
    totals=coef.groupby(["fold","beer"],as_index=False)[["positive","negative"]].sum().merge(selected[["fold","beer","phase"]],on=["fold","beer"],validate="one_to_one").sort_values("beer")
    y=np.arange(len(totals));d.barh(y,totals.positive,color=TEAL,height=.6);d.barh(y,totals.negative,color=RED,height=.6);d.axvline(0,color=GRAY,lw=.8)
    d.set(yticks=y,yticklabels=[f"{int(r.beer)}  {'回溯' if r.phase=='lp_backtrack' else '邻域'}" for r in totals.itertuples()],xlabel="64 坐标系数的正负之和");panel(d,"D","实际选中方向与来源");grid(d,"x")
    fig.suptitle("后验坐标探索：折外严格非零 5/11\n空心源谱  实心端点  三角 Tripel；28 号二乙酰缺失按训练折填充",fontsize=8.5)
    export(fig,"v3_q3_posthoc",[endpoint_path,coef_path,candidate_path,verification_path,constraint_path,data_path,splits_path],{"endpoints":selected,"projections":pd.DataFrame(projections),"training_pca":pd.DataFrame(training),"coordinates":coef,"coefficient_sums":totals}, {"scope":"post-hoc coordinate cone exploration; 5 strict successes out of 11 OOF sources", "phase":"lp_backtrack or trust_neighborhood as saved in selected candidate metadata", "PCA":"fit each outer training fold separately; axes show local windows", "missing":"source 28 diacetyl missing and guarded against fold-specific imputation", "style":"independent evaluator; diamond marks missing diacetyl source", "coefficient":"sum of positive and negative 64 train-scale coordinate coefficients, not chemical amount"})


def q3_coordinate_fingerprint():
    """All 50 saved sensory proxy predictions for one observed OOF endpoint."""
    from matplotlib.colors import Normalize
    folder=Q3/"coordinate_cone_exploratory"; path=folder/"q3v3_endpoints.csv"; verified=folder/"verification.json"
    check=json.loads(verified.read_text(encoding="utf-8"))
    if check.get("status")!="passed" or not check.get("frozen_manifest_verified"): raise ValueError("Unverified exploratory endpoints")
    frame=read_csv(path,["scope","fold","beer","method","strict_nonzero","distance_before","distance_after"])
    frame=frame.loc[(frame.scope=="outer_oof")&(frame.method=="coordinate_cone_exploratory")].copy();frame["strict_nonzero"]=boolean(frame.strict_nonzero)
    frame["gain"]=frame.distance_before-frame.distance_after
    chosen=frame.loc[frame.strict_nonzero].sort_values(["gain","beer"],ascending=[False,True])
    if chosen.empty: raise NotApplicable("No strict exploratory endpoint for fingerprint")
    row=chosen.iloc[0]; targets=[c.removeprefix("source_raw_") for c in frame.columns if c.startswith("source_raw_")]
    if len(targets)!=50 or not all("after_raw_"+t in frame for t in targets): raise ValueError("Expected both raw 50-dimensional sensory profiles")
    protection={"x4vg","diacetyl","dms","stale_hops","t2n"}
    values=pd.DataFrame({"position":np.arange(1,51),"target":targets,"source":[row["source_raw_"+t] for t in targets],"after":[row["after_raw_"+t] for t in targets],"protected":[t.lower() in protection for t in targets]})
    if values.protected.sum()!=5 or not np.isfinite(values[["source","after"]].to_numpy()).all() or not values[["source","after"]].apply(lambda x:x.between(0,6).all()).all(): raise ValueError("Invalid profile or protection fields")
    fig=plt.figure(figsize=(6.4,4.4),layout="constrained"); ax=fig.add_subplot(111,projection="polar");theta=np.linspace(0,2*np.pi,51); radii=np.array([.85,1.30,1.75])
    matrix=np.vstack([values.source.to_numpy(),values.after.to_numpy()]); mesh=ax.pcolormesh(theta,radii,matrix,cmap="viridis",norm=Normalize(0,6),edgecolors="white",linewidth=.35,shading="flat")
    ax.set_theta_zero_location("N");ax.set_theta_direction(-1);mid=(theta[:-1]+theta[1:])/2
    for angle in mid[values.protected.to_numpy()]: ax.plot([angle,angle],[1.76,1.91],color=RED,lw=2.2,solid_capstyle="round")
    ticks=np.arange(0,50,5);ax.set(ylim=(0,2.05),yticks=[],xticks=mid[ticks],xticklabels=(ticks+1).astype(str));ax.tick_params(axis="x",pad=3,labelsize=8);ax.spines["polar"].set_visible(False);ax.grid(False)
    ax.text(0,0,"内圈 源谱\n外圈 端点",ha="center",va="center",fontsize=9)
    fig.colorbar(mesh,ax=ax,pad=.06,shrink=.65,label="感官预测强度 0–6")
    fig.suptitle(f"后验探索 酒 {int(row.beer)} 的 50 项感官指纹\n红标：X4VG、二乙酰、DMS、老化酒花、T2N",fontsize=9)
    export(fig,"v3_q3_coordinate_fingerprint",[path,verified],{"sensory50":values,"selected_endpoint":chosen.head(1)}, {"scope":"post-hoc OOF endpoint with largest target-distance gain, tie by beer", "rings":"source inner and endpoint outer; 50 actual saved Q1 raw proxy predictions in original column order", "red":"five protected sensory dimensions, not statistical significance", "identifiers":"position numbers and exact target mapping in source table", "prediction":"model proxy, not measured tasting"})


def technical_route():
    """Editable vector overview of the actual analysis, with no result claims."""
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    data_path = ROOT / "artifacts" / "data_bundle.npz"
    q2_path = Q2 / "q2_stability_by_target.csv"
    q3_path = Q3 / "q3v3_endpoints.csv"
    posthoc_path = Q3 / "coordinate_cone_exploratory" / "q3v3_endpoints.csv"
    posthoc_verified = Q3 / "coordinate_cone_exploratory" / "verification.json"
    if json.loads(posthoc_verified.read_text(encoding="utf-8")).get("status") != "passed":
        raise ValueError("Route requires verified post-hoc coordinate exploration")
    posthoc = read_csv(posthoc_path, ["scope", "method", "beer"])
    if len(posthoc.loc[(posthoc.scope == "outer_oof") & (posthoc.method == "coordinate_cone_exploratory")]) != 11:
        raise ValueError("Route requires 11 post-hoc OOF sources")
    q2 = read_csv(q2_path, ["target", "n_replicates"])
    q3 = read_csv(q3_path, ["scope", "method", "beer"])
    if len(q2) != 50 or not q2.n_replicates.eq(200).all():
        raise ValueError("Route requires completed 200-replicate Q2")
    if q3.groupby(["scope", "method"]).size().ne(11).any() or len(q3.groupby(["scope", "method"])) != 4:
        raise ValueError("Route requires completed full and outer Q3 endpoints")
    fig, ax = plt.subplots(figsize=(6.4, 4.4), layout="constrained")
    ax.set(xlim=(0, 100), ylim=(0, 100)); ax.axis("off")
    def box(x,y,w,h,title,body,color):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.6,rounding_size=1.6",facecolor="white",edgecolor=color,linewidth=1.15))
        ax.text(x+2,y+h-3,title,color=color,fontsize=9.5,fontweight="bold",va="top")
        ax.text(x+2,y+h-10,body,color="#243A46",fontsize=8.4,va="top",linespacing=1.35)
    def arrow(start,end,color=GRAY):
        ax.add_patch(FancyArrowPatch(start,end,arrowstyle="-|>",mutation_scale=9,linewidth=1,color=color))
    box(2,82,96,16,"原始资料与评估切分","250 款酒的 231 化学字段与 50 感官属性；按酒切分，保持风格分层",GRAY)
    box(2,48,29,27,"问题 1  感官评分","训练内预处理与选择\n联合预测 50 项感官\n输出均值及预测上界",BLUE)
    box(35.5,48,29,27,"问题 2  稳定归因","同模型三种归因排序\n200 次分层重采样\n个体与共变模块证据",TEAL)
    box(69,48,29,27,"问题 3  受约束设计","两种预设方法等预算\n后验坐标方向探索\n化学与感官双重保护",GOLD)
    for x in [16.5,50,83.5]: arrow((x,82),(x,75))
    box(2,6,96,30,"验证与交付","Q1：按折评价预测；Q2：比较纯 MDI 与融合选择器稳定性\nQ3：逐源酒比较严格可行性、目标距离和独立风格判别\n保留真实端点、候选轨迹与图表源码；不可行时回退源谱",GRAY)
    for x in [16.5,50,83.5]: arrow((x,48),(x,36))
    export(fig, "v3_technical_route", [data_path, q2_path, q3_path, posthoc_path, posthoc_verified], {}, {"purpose":"research workflow, not a numerical results figure", "q2":"200 paired bootstrap replicates", "q3":"600 candidate evaluations per method and source, full and outer separate", "layout":"vector text and objects generated by Python"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=["all", "q2", "q3", "route"], default="all")
    parser.add_argument(
        "--allow-pending",
        action="store_true",
        help="Record unavailable figures without claiming completion",
    )
    parser.add_argument(
        "--prepare-reference",
        action="store_true",
        help="Only export the actual-sample descriptive PCA reference",
    )
    args = parser.parse_args()
    setup()
    if args.prepare_reference:
        print(json.dumps(prepare_reference(), ensure_ascii=False, indent=2))
        return
    status = {}
    for scope in ("q2", "q3"):
        if args.scope not in ("all", "route", scope):
            continue
        progress_path = BASE / scope / "progress.json"
        if progress_path.exists():
            progress = json.loads(progress_path.read_text(encoding="utf-8"))
            if progress.get("status") == "running":
                raise RuntimeError(f"{scope} calculation still running; refuse provisional results")
    entries = {
        "q2": [q2_evidence, q2_stability],
        "q3": [q3_comparison, q3_search, q3_mechanism, q3_fingerprint, q3_posthoc, q3_module_posthoc, q3_coordinate_fingerprint],
        "route": [technical_route],
    }
    for scope, functions in entries.items():
        if args.scope not in ("all", scope):
            continue
        for function in functions:
            try:
                function()
                status[function.__name__] = "rendered_pending_visual_review"
            except NotApplicable as error:
                status[function.__name__] = {"status": "not_applicable", "reason": str(error)}
            except FileNotFoundError as error:
                if not args.allow_pending:
                    raise
                status[function.__name__] = {
                    "status": "pending_input",
                    "missing": str(error.filename),
                }
    old_path = OUT / "manifest.json"
    old = json.loads(old_path.read_text(encoding="utf-8")) if old_path.exists() else {}
    for name, result in status.items():
        if isinstance(result, dict) and result.get("status") == "not_applicable":
            old.pop("v3_" + name, None)
    old.update(MANIFEST)
    old_path.write_text(json.dumps(old, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "render_status.json").write_text(
        json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(status, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

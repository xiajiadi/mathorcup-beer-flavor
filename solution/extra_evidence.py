# AI辅助：OpenAI Codex（GPT-6.1-sol，OpenAI，2026-10-27）；实际范围见论文AI标记；详情由队伍另行汇总。
"""Supplementary, fixed-output uncertainty and execution evidence (AI-assisted).

No hyperparameter or primary model is selected using these post-fit checks.
"""

from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
import joblib
from data import load_data
from q1 import hierarchy_project

HERE = Path(__file__).resolve().parent
ART = HERE / "artifacts"
TAB = HERE / "tables"


def run():
    d = load_data()
    names = list(d["target_names"].astype(str))
    raw = d["y_raw"]
    index = {name: i for i, name in enumerate(names)}
    pairs = []
    for parent in [
        "A_malt_all",
        "A_hops_all",
        "A_esters_all",
        "F_malt_all",
        "F_hops_all",
        "F_esters_all",
    ]:
        prefix = parent.removesuffix("all")
        for child in [n for n in names if n.startswith(prefix) and n != parent]:
            pairs.append(
                {
                    "parent": parent,
                    "child": child,
                    "n_beers": len(raw),
                    "violations": int((raw[:, index[child]] > raw[:, index[parent]] + 1e-12).sum()),
                    "max_child_minus_parent": float(
                        np.max(raw[:, index[child]] - raw[:, index[parent]])
                    ),
                }
            )
    hierarchy = pd.DataFrame(pairs)
    hierarchy.to_csv(TAB / "raw_mean_hierarchy_check.csv", index=False, encoding="utf-8-sig")
    val = pd.concat([pd.read_csv(ART / "q3_validation.csv"), pd.read_csv(ART / "q3_ablation.csv")])
    pivot = val.pivot(index=["fold", "style"], columns="model", values="w1_scaled")
    gap = (pivot["global_copula"] - pivot["hier_copula"]).groupby("style").mean()
    rng = np.random.default_rng(20261027)
    draws = np.array(
        [rng.choice(gap.to_numpy(), len(gap), replace=True).mean() for _ in range(2000)]
    )
    pd.DataFrame({"replicate": np.arange(len(draws)), "global_minus_hier_w1": draws}).to_csv(
        TAB / "q3_fixed_validation_style_bootstrap.csv", index=False
    )
    predictor = joblib.load(ART / "q1_predictor.joblib")
    predictor.predict(d["X_raw"][:2])
    times = []
    for repeat in range(5):
        start = time.perf_counter()
        result = predictor.predict(d["X_raw"])
        seconds = time.perf_counter() - start
        times.append(
            {
                "repeat": repeat,
                "beers": len(raw),
                "targets": 50,
                "seconds": seconds,
                "milliseconds_per_beer": 1000 * seconds / len(raw),
            }
        )
    pd.DataFrame(times).to_csv(TAB / "q1_prediction_runtime.csv", index=False)
    p = np.load(ART / "q1_outer_predictions.npz")
    truth = np.floor(raw + 0.5).astype(int)
    grade = np.floor(hierarchy_project(p["Adaptive_ensemble"][:, 50:]) + 0.5).astype(int)
    eligible = sum(len(np.unique(np.r_[truth[:, j], grade[:, j]])) > 1 for j in range(50))
    coverage = (p["truth"] >= p["lower"]) & (p["truth"] <= p["upper"])
    perstyle = []
    for style in np.unique(d["styles"]):
        mask = d["styles"] == style
        perstyle.append(
            {
                "style": str(style),
                "n_beers": int(mask.sum()),
                "coverage_z": float(coverage[mask, :50].mean()),
                "coverage_raw": float(coverage[mask, 50:].mean()),
            }
        )
    pd.DataFrame(perstyle).to_csv(
        TAB / "q1_interval_coverage_by_style.csv", index=False, encoding="utf-8-sig"
    )
    evidence = {
        "raw_mean_hierarchy": {
            "pairs": len(pairs),
            "beer_pairs": int(hierarchy.n_beers.sum()),
            "violations": int(hierarchy.violations.sum()),
        },
        "qwk_eligible_targets": int(eligible),
        "q3_fixed_validation_style_bootstrap": {
            "replicates": 2000,
            "styles": len(gap),
            "delta_global_minus_hier_w1": float(gap.mean()),
            "percentile_interval": np.quantile(draws, [0.025, 0.5, 0.975]).tolist(),
            "scope": "resample styles of fixed saved validation outputs; not retraining-algorithm uncertainty",
        },
        "q1_runtime": {
            "repeats": 5,
            "median_batch_seconds": float(np.median([t["seconds"] for t in times])),
            "median_ms_per_beer": float(np.median([t["milliseconds_per_beer"] for t in times])),
            "scope": "CPU batch inference with loaded final model, 250 beers; warm model, no model load time",
        },
    }
    (ART / "extra_evidence.json").write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(evidence, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run()

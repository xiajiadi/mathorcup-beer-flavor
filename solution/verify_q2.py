# AI辅助：OpenAI Codex（GPT-6.1-sol，OpenAI，2026-10-27）；实际范围见论文AI标记；详情由队伍另行汇总。
"""Independent consistency checks for the completed Q2 result bundle."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import data


HERE = Path(__file__).resolve().parent
Q2 = HERE / "tables" / "q2"
VERIFY_DIR = HERE / "verification"
TOL = 1e-9


def _require(condition: bool, message: str) -> None:
    if not bool(condition):
        raise AssertionError(message)


def _read_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})


def _json_write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def verify() -> dict:
    """Recompute Q2 key invariants and write an inspectable JSON audit."""
    report: dict = {"status": "running", "checks": {}}
    try:
        dictionary = pd.read_csv(HERE / "tables" / "feature_dictionary.csv")
        eligible_mask = _read_bool(dictionary["top3_eligible"])
        eligible = set(dictionary.loc[eligible_mask, "field_name"].astype(str))
        _require(
            len(dictionary) == 231 and dictionary["field_name"].nunique() == 231,
            "feature dictionary must contain 231 unique fields",
        )
        _require(len(eligible) > 0, "feature dictionary has no eligible compound candidates")

        final_top3 = pd.read_csv(Q2 / "q2_top3_50x3.csv")
        _require(len(final_top3) == 150, f"expected 150 final Top-3 rows, got {len(final_top3)}")
        _require(
            not final_top3.duplicated(["target", "rank_shap_oof"]).any(),
            "final Top-3 contains duplicate target/rank keys",
        )
        _require(
            final_top3.groupby("target").size().eq(3).all()
            and final_top3["target"].nunique() == 50,
            "final Top-3 must contain exactly three rows for each of 50 targets",
        )
        _require(
            final_top3["rank_shap_oof"].isin([1, 2, 3]).all(), "final rank values must be 1, 2, 3"
        )
        _require(
            final_top3["feature"].astype(str).isin(eligible).all(),
            "final Top-3 includes a feature outside the dictionary-defined eligible candidates",
        )
        _require(
            final_top3["role"].astype(str).eq("compound").all(),
            "final Top-3 contains a non-compound role",
        )
        report["checks"]["final_top3"] = {
            "rows": int(len(final_top3)),
            "targets": int(final_top3["target"].nunique()),
            "rows_per_target": 3,
            "candidate_pool": len(eligible),
            "all_eligible_compounds": True,
        }

        bundle = data.load_data()
        styles = np.asarray(bundle["styles"]).astype(str)
        _require(len(styles) == 250, f"expected 250 style labels, got {len(styles)}")
        index_path = Q2 / "q2_bootstrap_indices.npz"
        with np.load(index_path, allow_pickle=False) as saved:
            index_items = {name: saved[name].astype(np.int64, copy=False) for name in saved.files}
        _require(
            len(index_items) == 100, f"expected 100 bootstrap index arrays, got {len(index_items)}"
        )
        expected_counts = pd.Series(styles).value_counts().sort_index()
        style_violations = []
        for rep in range(100):
            key = f"rep_{rep:03d}"
            _require(key in index_items, f"missing bootstrap index array {key}")
            indices = index_items[key]
            _require(indices.shape == (250,), f"{key} must contain exactly 250 sampled rows")
            _require(
                np.all((indices >= 0) & (indices < 250)), f"{key} contains invalid row indices"
            )
            observed_counts = pd.Series(styles[indices]).value_counts().sort_index()
            if not observed_counts.equals(expected_counts):
                style_violations.append(key)
        _require(not style_violations, f"bootstrap style counts changed in {style_violations[:5]}")
        report["checks"]["bootstrap_indices"] = {
            "replicates": len(index_items),
            "samples_each": 250,
            "style_counts_preserved": True,
            "style_count_map": {str(k): int(v) for k, v in expected_counts.items()},
        }

        # Re-rank from raw ExtraTrees importances, filtering through the audited
        # dictionary-defined candidate set. Do not trust legacy role/rank flags.
        long = pd.read_csv(Q2 / "q2_bootstrap_importance_long.csv")
        expected_rows = 100 * 50 * 253
        _require(
            len(long) == expected_rows,
            f"bootstrap long table has {len(long)} rows, expected {expected_rows}",
        )
        _require(
            long.groupby(["bootstrap", "target"]).size().eq(253).all(),
            "each bootstrap-target group must contain 253 fitted predictors",
        )
        _require(
            long["target"].nunique() == 50 and long["bootstrap"].nunique() == 100,
            "bootstrap long table target or replicate coverage is incomplete",
        )
        eligible_rows = long.loc[
            long["feature"].astype(str).isin(eligible),
            ["bootstrap", "target", "feature", "importance"],
        ].copy()
        _require(
            eligible_rows.groupby(["bootstrap", "target"]).size().eq(len(eligible)).all(),
            "each bootstrap-target group must contain the full eligible candidate set",
        )
        # Stable feature-name tiebreak is deterministic; positive top importances
        # do not depend on the pre-correction role-based candidate-rank flags.
        selected = (
            eligible_rows.sort_values(
                ["bootstrap", "target", "importance", "feature"],
                ascending=[True, True, False, True],
                kind="mergesort",
            )
            .groupby(["bootstrap", "target"], sort=False, group_keys=False)
            .head(3)
        )
        _require(
            len(selected) == 100 * 50 * 3,
            "re-ranked Bootstrap selection is not 3 candidates per target/replicate",
        )
        selected_counts = (
            selected.groupby(["target", "feature"], as_index=False)
            .size()
            .rename(columns={"size": "selected_replicates"})
        )
        all_keys = pd.MultiIndex.from_product(
            [sorted(long["target"].astype(str).unique()), sorted(eligible)],
            names=["target", "feature"],
        )
        recomputed = all_keys.to_frame(index=False).merge(
            selected_counts, on=["target", "feature"], how="left"
        )
        recomputed["selected_replicates"] = recomputed["selected_replicates"].fillna(0).astype(int)
        recomputed["recomputed_frequency"] = recomputed["selected_replicates"] / 100.0

        bootstrap_summary = pd.read_csv(Q2 / "q2_bootstrap_top3_compounds.csv")
        _require(
            not bootstrap_summary.duplicated(["target", "feature"]).any(),
            "bootstrap Top-3 summary contains duplicate target/feature rows",
        )
        _require(
            len(bootstrap_summary) == 50 * len(eligible),
            f"bootstrap Top-3 summary must cover 50x{len(eligible)} rows, got {len(bootstrap_summary)}",
        )
        merged_boot = bootstrap_summary.merge(
            recomputed, on=["target", "feature"], how="outer", indicator=True
        )
        _require(
            merged_boot["_merge"].eq("both").all(),
            "recomputed candidate-frequency keys differ from summary table",
        )
        boot_freq_error = float(
            np.max(np.abs(merged_boot["top3_frequency"] - merged_boot["recomputed_frequency"]))
        )
        _require(
            boot_freq_error <= TOL,
            f"bootstrap summary frequency mismatch: max error={boot_freq_error}",
        )

        final_freq = final_top3.merge(
            recomputed[["target", "feature", "recomputed_frequency"]],
            on=["target", "feature"],
            how="left",
            validate="one_to_one",
        )
        _require(
            final_freq["recomputed_frequency"].notna().all(),
            "one or more final Top-3 candidates are absent from recomputed Bootstrap results",
        )
        final_freq_error = float(
            np.max(
                np.abs(final_freq["bootstrap_top3_frequency"] - final_freq["recomputed_frequency"])
            )
        )
        _require(
            final_freq_error <= TOL, f"final Top-3 frequency mismatch: max error={final_freq_error}"
        )
        report["checks"]["bootstrap_rerank"] = {
            "source_rows": int(len(long)),
            "candidate_pool_per_target": len(eligible),
            "selections_recomputed": int(len(selected)),
            "summary_rows": int(len(bootstrap_summary)),
            "summary_frequency_max_abs_error": boot_freq_error,
            "final_150_frequency_max_abs_error": final_freq_error,
            "legacy_top3_flags_used": False,
        }

        importance = pd.read_csv(Q2 / "q2_feature_importance_all_methods.csv")
        compound_only = importance.loc[importance["tag"].eq("compound_only")]
        _require(not compound_only.empty, "compound_only outer-fold SHAP output is missing")
        _require(
            compound_only["target"].nunique() == 50
            and compound_only.groupby("target")["feature"].nunique().eq(len(eligible)).all(),
            "compound_only model importance does not use the current eligible candidate set",
        )
        _require(
            compound_only.groupby(["target", "feature"])["fold"].nunique().eq(3).all(),
            "compound_only SHAP must cover all three outer folds per target/candidate",
        )
        report["checks"]["compound_only_refit"] = {
            "targets": int(compound_only["target"].nunique()),
            "features_per_target": len(eligible),
            "outer_folds_per_target_feature": 3,
        }
        run_metadata = json.loads((Q2 / "q2_run_metadata.json").read_text(encoding="utf-8"))
        _require(
            int(run_metadata["data"]["n_specific_top3_candidates"]) == len(eligible)
            and int(run_metadata["bootstrap"]["candidate_pool_n"]) == len(eligible),
            "Q2 metadata candidate counts differ from the current feature dictionary",
        )

        oof = pd.read_csv(Q2 / "q2_oof_predictions.csv")
        metrics = pd.read_csv(Q2 / "q2_target_model_metrics.csv")
        _require(
            set(oof["tag"].unique()) == set(metrics["tag"].unique()),
            "OOF tags and metric tags differ",
        )
        metric_rows = metrics.set_index(["tag", "target"])
        max_metric_error = 0.0
        for (tag, target), group in oof.groupby(["tag", "target"], sort=False):
            _require(
                len(group) == 250 and group["row"].nunique() == 250,
                f"OOF {tag}/{target} must contain 250 unique beer rows",
            )
            _require(
                not group["row"].duplicated().any(), f"OOF {tag}/{target} has duplicated beer rows"
            )
            y = group["observed"].to_numpy(float)
            pred = group["predicted"].to_numpy(float)
            recalc = {
                "R2": r2_score(y, pred),
                "RMSE": np.sqrt(mean_squared_error(y, pred)),
                "MAE": mean_absolute_error(y, pred),
            }
            stored = metric_rows.loc[(tag, target)]
            max_metric_error = max(
                max_metric_error, *(abs(float(stored[k]) - recalc[k]) for k in recalc)
            )
        _require(
            oof.groupby(["tag", "target"]).ngroups == 150,
            "OOF table must cover 3x50 tag-target pairs",
        )
        _require(
            max_metric_error <= TOL, f"OOF metric table mismatch: max error={max_metric_error}"
        )
        report["checks"]["oof_metrics"] = {
            "tag_target_groups": int(oof.groupby(["tag", "target"]).ngroups),
            "beers_per_group": 250,
            "recomputed_max_abs_error_r2_rmse_mae": max_metric_error,
        }

        rho = pd.DataFrame(
            np.asarray(bundle["X_raw"], dtype=float),
            columns=list(map(str, bundle["feature_names"])),
        ).corr(method="spearman")
        attachment = pd.read_csv(data._attachment_dir() / "2.csv", index_col=0)
        display_to_field = dictionary.set_index("display_name")["field_name"].to_dict()
        unmapped = [str(name) for name in attachment.columns if str(name) not in display_to_field]
        _require(
            attachment.shape == (231, 231) and not unmapped,
            f"cannot align official attachment 2 to all 231 fields; unmapped={unmapped[:5]}",
        )
        aligned = [display_to_field[str(name)] for name in attachment.columns]
        corr_error = float(
            np.nanmax(
                np.abs(attachment.to_numpy(float) - rho.loc[aligned, aligned].to_numpy(float))
            )
        )
        corr_record = json.loads(
            (Q2 / "q2_correlation_verification.json").read_text(encoding="utf-8")
        )
        _require(corr_error <= TOL, f"recomputed attachment correlation mismatch: {corr_error}")
        recorded_error = float(corr_record["max_abs_error"])
        _require(
            abs(recorded_error - corr_error) <= TOL,
            f"stored correlation verification record differs: stored={recorded_error}, recomputed={corr_error}",
        )

        modules = pd.read_csv(Q2 / "q2_network_modules.csv")
        features = set(dictionary["field_name"].astype(str))
        _require(
            len(modules) == 231 and modules["feature"].nunique() == 231,
            "network module table must contain each of 231 nodes exactly once",
        )
        _require(
            set(modules["feature"].astype(str)) == features and modules["module"].notna().all(),
            "network module node set differs from feature dictionary or has missing module labels",
        )
        report["checks"]["network"] = {
            "nodes": int(len(modules)),
            "each_node_once": True,
            "attachment_fields_aligned": int(attachment.shape[0]),
            "recomputed_correlation_max_abs_error": corr_error,
            "recorded_correlation_max_abs_error": recorded_error,
        }

        figure_checks = {}
        for number in range(14, 23):
            matches = {}
            for ext in ("png", "pdf", "svg"):
                paths = list((HERE / "figures").glob(f"fig{number}_q2_*.{ext}"))
                _require(len(paths) == 1, f"figure {number} needs one {ext}, found {len(paths)}")
                _require(paths[0].stat().st_size > 0, f"figure {number} {ext} is empty")
                matches[ext] = paths[0].name
            figure_checks[str(number)] = matches
        report["checks"]["figures"] = {
            "count": 9,
            "formats_each": ["png", "pdf", "svg"],
            "files": figure_checks,
        }

        report["status"] = "passed"
        report["summary"] = (
            "Q2 candidate eligibility, stratified bootstrap, OOF metrics, correlation/network coverage, and figure exports verified."
        )
        _json_write(VERIFY_DIR / "q2_independent_check.json", report)
        return report
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        _json_write(VERIFY_DIR / "q2_independent_check.json", report)
        raise


if __name__ == "__main__":
    try:
        print(json.dumps(verify(), ensure_ascii=False, indent=2, allow_nan=False))
    except Exception as error:
        print(
            json.dumps(
                {"status": "failed", "error": f"{type(error).__name__}: {error}"},
                ensure_ascii=False,
                indent=2,
            )
        )
        raise

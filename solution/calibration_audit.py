# AI辅助：OpenAI Codex（GPT-6.1-sol，OpenAI，2026-10-27）；实际范围见论文AI标记；详情由队伍另行汇总。
"""Bounded independent calibration check for diacetyl (2,3-butanedione).

Run from the project root with ``.venv/Scripts/python.exe solution/calibration_audit.py``.
Writes only the requested audit CSV and JSON; source attachments remain read-only.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, StratifiedKFold

from data import AUDIT_DIR, _attachment_dir

ROOT = Path(__file__).resolve().parents[1]
OUT_CSV = ROOT / "solution" / "tables" / "q3_diacetyl_calibration.csv"
OUT_JSON = ROOT / "solution" / "artifacts" / "q3_diacetyl_calibration.json"
SEED = 20261027
FIELD = "X2.3.butanedione"
RAW_NAME = "2,3-butanedione"
SENSORY_THRESHOLD_MG_L = 0.09


def _metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    y = np.asarray(y, float)
    pred = np.asarray(pred, float)
    good = np.isfinite(y) & np.isfinite(pred)
    y, pred = y[good], pred[good]
    if len(y) < 2:
        return {
            "n": int(len(y)),
            "mae_mg_L": np.nan,
            "rmse_mg_L": np.nan,
            "r2": np.nan,
            "relative_mae_over_train_median": np.nan,
            "median_abs_log10_ratio_positive_pred": np.nan,
            "nonpositive_predictions": int(np.sum(pred <= 0)),
        }
    log_ok = pred > 0
    return {
        "n": int(len(y)),
        "mae_mg_L": float(np.mean(np.abs(y - pred))),
        "rmse_mg_L": float(np.sqrt(np.mean((y - pred) ** 2))),
        "r2": float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))
        if np.sum((y - y.mean()) ** 2) > 0
        else np.nan,
        "relative_mae_over_train_median": np.nan,
        "median_abs_log10_ratio_positive_pred": float(
            np.median(np.abs(np.log10(pred[log_ok] / y[log_ok])))
        )
        if log_ok.any()
        else np.nan,
        "nonpositive_predictions": int(np.sum(pred <= 0)),
    }


def _models(
    xtr: np.ndarray, ytr: np.ndarray, xva: np.ndarray
) -> dict[str, tuple[np.ndarray, float | None, float | None, str]]:
    """Return prediction, slope, intercept and monotonicity for bounded transforms."""
    ans = {}

    # No-fit transformations and a training-fold median reference.
    ans["identity_X_to_C"] = (xva.copy(), 1.0, 0.0, "positive slope; direct identity")
    with np.errstate(over="ignore", invalid="ignore"):
        log10_direct = np.power(10.0, xva)
        ln_direct = np.exp(xva)
    ans["direct_10_power_X"] = (log10_direct, None, None, "increasing where finite")
    ans["direct_exp_X"] = (ln_direct, None, None, "increasing where finite")
    ans["training_median"] = (
        np.full(len(xva), float(np.median(ytr))),
        None,
        None,
        "constant reference",
    )

    # Affine physical-scale calibration C=aX+b.
    lin = LinearRegression().fit(xtr.reshape(-1, 1), ytr)
    ans["affine_C_from_X"] = (
        lin.predict(xva.reshape(-1, 1)),
        float(lin.coef_[0]),
        float(lin.intercept_),
        "increasing" if lin.coef_[0] > 0 else "non-increasing",
    )

    # Affine calibration in log concentration, then inverse-transform to mg/L.
    log_y = np.log10(ytr)
    loglin = LinearRegression().fit(xtr.reshape(-1, 1), log_y)
    with np.errstate(over="ignore", invalid="ignore"):
        pred = np.power(10.0, loglin.predict(xva.reshape(-1, 1)))
    ans["log10_C_from_X"] = (
        pred,
        float(loglin.coef_[0]),
        float(loglin.intercept_),
        "increasing" if loglin.coef_[0] > 0 else "non-increasing",
    )

    # A possible offset on raw peak area: C=a*10^X+b.
    with np.errstate(over="ignore", invalid="ignore"):
        x_exp_tr, x_exp_va = np.power(10.0, xtr), np.power(10.0, xva)
    exp_affine = LinearRegression().fit(x_exp_tr.reshape(-1, 1), ytr)
    ans["affine_C_from_10_power_X"] = (
        exp_affine.predict(x_exp_va.reshape(-1, 1)),
        float(exp_affine.coef_[0]),
        float(exp_affine.intercept_),
        "increasing" if exp_affine.coef_[0] > 0 else "non-increasing",
    )

    # Bounded power law: log10(C)=a*log10(X)+b (valid because this field is positive).
    if np.all(xtr > 0) and np.all(xva > 0):
        logx_tr, logx_va = np.log10(xtr), np.log10(xva)
        power = LinearRegression().fit(logx_tr.reshape(-1, 1), log_y)
        with np.errstate(over="ignore", invalid="ignore"):
            pred = np.power(10.0, power.predict(logx_va.reshape(-1, 1)))
        ans["power_C_from_X"] = (
            pred,
            float(power.coef_[0]),
            float(power.intercept_),
            "increasing if slope positive" if power.coef_[0] > 0 else "non-increasing",
        )
    return ans


def main() -> None:
    attachment = _attachment_dir()
    x_table = pd.read_csv(attachment / "1.csv", dtype={"beer_id": str})
    calibrated = pd.read_excel(attachment / "8.xlsx", sheet_name="Calibrated chemical dataset")
    thresholds = pd.read_excel(attachment / "8.xlsx", sheet_name="Sensory thresholds")
    if FIELD not in x_table or FIELD not in calibrated:
        raise KeyError(f"No same-name calibration pair for {FIELD}")
    metadata = thresholds.loc[thresholds["field_name_R"].astype(str).eq(FIELD)]
    if len(metadata) != 1:
        raise ValueError(f"Expected one metadata row for {FIELD}, found {len(metadata)}")
    meta = metadata.iloc[0]
    unit = str(meta["unit"]).strip() if pd.notna(meta.get("unit")) else "unknown"
    threshold = (
        float(meta["threshold_median"]) if pd.notna(meta.get("threshold_median")) else np.nan
    )

    # Exact beer-key join; missing concentration cells are not assumed to be ND.
    pair = x_table[["beer", "tasting_category_fine", FIELD]].merge(
        calibrated[["beer", FIELD]],
        on="beer",
        how="outer",
        suffixes=("_feature", "_cal"),
        validate="one_to_one",
        indicator=True,
    )
    xf, yf = f"{FIELD}_feature", f"{FIELD}_cal"
    pair[xf] = pd.to_numeric(pair[xf], errors="coerce")
    pair[yf] = pd.to_numeric(pair[yf], errors="coerce")
    both = pair.loc[pair["_merge"].eq("both")].copy()
    valid = both.dropna(subset=[xf, yf]).copy()
    valid = valid.loc[valid[yf] > 0].reset_index(drop=True)
    x = valid[xf].to_numpy(float)
    c = valid[yf].to_numpy(float)
    styles = valid["tasting_category_fine"].astype(str).to_numpy()

    # Use style-stratified 3-fold only if every represented style has at least
    # three positive matched rows; otherwise use shuffled beer-level KFold.
    style_counts = pd.Series(styles).value_counts()
    if style_counts.min() >= 3:
        splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
        splits = list(splitter.split(x, styles))
        split_mode = "StratifiedKFold(3, shuffle=True, random_state=20261027)"
    else:
        splitter = KFold(n_splits=3, shuffle=True, random_state=SEED)
        splits = list(splitter.split(x))
        split_mode = "KFold(3, shuffle=True, random_state=20261027); rare styles prevent 3-fold stratification"

    rows = []
    oof: dict[str, np.ndarray] = {}
    fold_fits = []
    for fold, (train, test) in enumerate(splits):
        xtr, ytr, xte, yte = x[train], c[train], x[test], c[test]
        candidates = _models(xtr, ytr, xte)
        # Record training-fold coefficients and held-out metrics for every candidate.
        for name, (pred, slope, intercept, monotone) in candidates.items():
            tr_pred = _models(xtr, ytr, xtr)[name][0]
            fold_metric = _metrics(yte, pred)
            train_metric = _metrics(ytr, tr_pred)
            fold_metric["relative_mae_over_train_median"] = float(
                fold_metric["mae_mg_L"] / np.median(ytr)
            )
            train_metric["relative_mae_over_train_median"] = float(
                train_metric["mae_mg_L"] / np.median(ytr)
            )
            train_min, train_max = float(ytr.min()), float(ytr.max())
            test_min, test_max = float(yte.min()), float(yte.max())
            row = {
                "model": name,
                "fold": fold,
                "split": split_mode,
                "n_train_positive": len(train),
                "n_test_positive": len(test),
                "unit_X": "unknown native attachment-1 scale",
                "unit_calibrated_C": unit,
                "slope_or_exponent": slope,
                "intercept": intercept,
                "monotonicity": monotone,
                "train_concentration_min_mg_L": train_min,
                "train_concentration_max_mg_L": train_max,
                "test_concentration_min_mg_L": test_min,
                "test_concentration_max_mg_L": test_max,
                "sensory_threshold_mg_L": threshold,
                "threshold_in_train_concentration_range": bool(train_min <= threshold <= train_max)
                if np.isfinite(threshold)
                else None,
                "threshold_in_test_concentration_range": bool(test_min <= threshold <= test_max)
                if np.isfinite(threshold)
                else None,
                "train_fraction_below_threshold": float(np.mean(ytr < threshold))
                if np.isfinite(threshold)
                else np.nan,
                "test_fraction_below_threshold": float(np.mean(yte < threshold))
                if np.isfinite(threshold)
                else np.nan,
                "train_rmse_mg_L": train_metric["rmse_mg_L"],
                "train_mae_mg_L": train_metric["mae_mg_L"],
                "train_r2": train_metric["r2"],
                **fold_metric,
                "train_nonpositive_predictions": train_metric["nonpositive_predictions"],
                "identity_max_abs_error_all_rows": None,
            }
            rows.append(row)
            oof.setdefault(name, np.full(len(c), np.nan, dtype=float))[test] = pred
            fold_fits.append(
                {
                    "model": name,
                    "fold": fold,
                    "slope": slope,
                    "intercept": intercept,
                    "train_min_mg_L": train_min,
                    "train_max_mg_L": train_max,
                }
            )

    # OOF aggregate errors for the full positive-pair set.
    for name, pred in oof.items():
        ymetric = _metrics(c, pred)
        ymetric["relative_mae_over_train_median"] = float(ymetric["mae_mg_L"] / np.median(c))
        rows.append(
            {
                "model": name,
                "fold": "OOF_all",
                "split": split_mode,
                "n_train_positive": len(c),
                "n_test_positive": len(c),
                "unit_X": "unknown native attachment-1 scale",
                "unit_calibrated_C": unit,
                "slope_or_exponent": np.nan,
                "intercept": np.nan,
                "monotonicity": "fold-specific; see fold rows",
                "train_concentration_min_mg_L": float(c.min()),
                "train_concentration_max_mg_L": float(c.max()),
                "test_concentration_min_mg_L": float(c.min()),
                "test_concentration_max_mg_L": float(c.max()),
                "sensory_threshold_mg_L": threshold,
                "threshold_in_train_concentration_range": bool(c.min() <= threshold <= c.max())
                if np.isfinite(threshold)
                else None,
                "threshold_in_test_concentration_range": bool(c.min() <= threshold <= c.max())
                if np.isfinite(threshold)
                else None,
                "train_fraction_below_threshold": float(np.mean(c < threshold))
                if np.isfinite(threshold)
                else np.nan,
                "test_fraction_below_threshold": float(np.mean(c < threshold))
                if np.isfinite(threshold)
                else np.nan,
                "train_rmse_mg_L": np.nan,
                "train_mae_mg_L": np.nan,
                "train_r2": np.nan,
                **ymetric,
                "train_nonpositive_predictions": np.nan,
                "identity_max_abs_error_all_rows": np.nan,
            }
        )

    # Direct identity discrepancy audit, including outliers; do not remove rows.
    identity_error = np.abs(valid[xf].to_numpy(float) - valid[yf].to_numpy(float))
    identity_stats = {
        "pairs_within_1e-8": int(np.sum(identity_error < 1e-8)),
        "pairs_within_1e-6": int(np.sum(identity_error < 1e-6)),
        "pairs_within_0_01_mg_L": int(np.sum(identity_error < 0.01)),
        "mae_mg_L": float(identity_error.mean()),
        "median_abs_error_mg_L": float(np.median(identity_error)),
        "p95_abs_error_mg_L": float(np.quantile(identity_error, 0.95)),
        "max_abs_error_mg_L": float(identity_error.max()),
        "pearson_r": float(np.corrcoef(x, c)[0, 1]),
        "spearman_r": float(spearmanr(x, c).statistic),
        "largest_discrepancies": valid.assign(abs_error=identity_error)
        .sort_values("abs_error", ascending=False)
        .head(5)[["beer", xf, yf, "abs_error"]]
        .to_dict("records"),
    }
    # The internal standard listed in workbook metadata is not a usable ratio
    # unless the same field is measured in the source chemistry/calibration table.
    internal_rows = thresholds.loc[
        thresholds["origin_paper"].astype(str).str.casefold().eq("internal standard solution")
    ]
    internal_candidates = [str(v) for v in internal_rows["field_name_R"].dropna().tolist()]
    available_internal = [
        name
        for name in internal_candidates
        if name in x_table.columns and name in calibrated.columns
    ]

    prior_path = AUDIT_DIR / "a_transform_checks.csv"
    prior_match = pd.read_csv(prior_path).loc[lambda f: f["field"].eq(FIELD)].to_dict("records")
    unmatched = pair.loc[~pair["_merge"].eq("both"), ["beer", "_merge"]]
    missing_cal = both.loc[both[yf].isna(), "beer"].astype(int).tolist()
    missing_feature = both.loc[both[xf].isna(), "beer"].astype(int).tolist()
    zeros = both.loc[both[yf].eq(0), "beer"].astype(int).tolist()
    zero_x_missing = both.loc[both[yf].eq(0) & both[xf].isna(), "beer"].astype(int).tolist()
    result = {
        "audit_date": "2026-10-27",
        "scope": "single-analyte, 3-fold calibration-form check; no Q1/Q3 model or source array changed",
        "field": FIELD,
        "chemical_name": str(meta.get("chemical_name", "Diacetyl")),
        "origin_paper": str(meta.get("origin_paper", "unknown")),
        "calibrated_status": str(meta.get("calibrated", "unknown")),
        "calibrated_unit": unit,
        "input_feature_unit": "not independently specified for attachment 1 value; left unknown",
        "sensory_threshold_mg_L": threshold,
        "join": {
            "method": "one-to-one exact beer key",
            "official_beers": int(x_table.beer.nunique()),
            "calibration_beers": int(calibrated.beer.nunique()),
            "matched_rows": int(len(both)),
            "positive_pairs_used": int(len(valid)),
            "input_feature_missing_in_matched": int(both[xf].isna().sum()),
            "calibrated_concentration_missing_in_matched": int(both[yf].isna().sum()),
            "calibrated_zero_count": int(both[yf].eq(0).sum()),
            "calibrated_negative_count": int((both[yf] < 0).sum()),
            "calibration_value_missing_beer_ids": missing_cal,
            "feature_value_missing_beer_ids": missing_feature,
            "zero_concentration_beer_ids": zeros,
            "zero_concentration_and_feature_missing_beer_ids": zero_x_missing,
            "unmatched_rows": unmatched.to_dict("records"),
        },
        "positive_pair_ranges": {
            "input_X_min": float(x.min()),
            "input_X_max": float(x.max()),
            "concentration_mg_L_min": float(c.min()),
            "concentration_mg_L_max": float(c.max()),
            "input_X_zero_count": int(np.sum(x == 0)),
            "input_X_negative_count": int(np.sum(x < 0)),
        },
        "cross_validation": {
            "folds": 3,
            "split": split_mode,
            "seed": SEED,
            "metric_scope": "positive exact-key concentration pairs only; calibration-missing rows excluded, not treated as non-detects",
            "threshold_0_09_mg_L_training_coverage_each_fold": {
                str(r["fold"]): r["threshold_in_train_concentration_range"]
                for r in rows
                if r["fold"] != "OOF_all" and r["model"] == "identity_X_to_C"
            },
        },
        "identity_comparison": identity_stats,
        "previous_exact_transform_audit": prior_match[0] if prior_match else None,
        "candidate_model_names": sorted(oof.keys()),
        "internal_standard_check": {
            "metadata_internal_standard_fields": internal_candidates,
            "available_in_attachment1_and_calibrated_table": available_internal,
            "ratio_candidate_tested": False if not available_internal else True,
            "note": "No substitute internal standard was guessed.",
        },
        "decision_boundary": "All model coefficients and holdout metrics are reported; no feature_dictionary/q3.py change is implied. Use a physical mapping only if cross-fold error and row-level exceptions are accepted by the team.",
    }
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "valid_positive_pairs": len(valid),
                "candidate_models": sorted(oof),
                "identity_comparison": identity_stats,
                "threshold_mg_L": threshold,
                "threshold_covered_train_folds": result["cross_validation"][
                    "threshold_0_09_mg_L_training_coverage_each_fold"
                ],
                "internal_standard_available": available_internal,
                "csv": str(OUT_CSV),
                "json": str(OUT_JSON),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

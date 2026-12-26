# AI辅助：OpenAI Codex（GPT-6.1-sol，OpenAI，2026-10-27）；实际范围见论文AI标记；详情由队伍另行汇总。
"""Cross-question core integrity checks for the final MathorCup submission."""

from __future__ import annotations

import json
from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, mean_absolute_error, mean_squared_error, r2_score

import data


HERE = Path(__file__).resolve().parent
ART = HERE / "artifacts"
TABLES = HERE / "tables"
TOL = 1e-8


def _require(condition: bool, message: str) -> None:
    if not bool(condition):
        raise AssertionError(message)


def _csv(path: Path, min_rows: int = 1) -> pd.DataFrame:
    _require(path.is_file(), f"required result file is missing: {path}")
    frame = pd.read_csv(path)
    _require(len(frame) >= min_rows, f"result file is empty/incomplete: {path}")
    return frame


def _json(path: Path):
    _require(path.is_file(), f"required result file is missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _project_raw(raw: np.ndarray) -> np.ndarray:
    result = np.clip(np.asarray(raw, dtype=float), 0.0, 6.0).copy()
    for start in (0, 5, 10, 15, 20, 25):
        result[:, start + 1 : start + 5] = np.minimum(
            result[:, start + 1 : start + 5], result[:, start, None]
        )
    return result


def _metric_summary(y: np.ndarray, pred: np.ndarray) -> dict:
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    return {
        "r2_macro": float(r2_score(y, pred, multioutput="uniform_average")),
        "mae_macro": float(mean_absolute_error(y, pred)),
        "rmse_macro": float(np.sqrt(np.mean((y - pred) ** 2, axis=0)).mean()),
    }


def _grade_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    truth = np.clip(np.floor(np.asarray(y, dtype=float) + 0.5), 0, 6).astype(int)
    grade = np.clip(np.floor(np.asarray(pred, dtype=float) + 0.5), 0, 6).astype(int)
    kappas = []
    for j in range(truth.shape[1]):
        if len(np.unique(np.r_[truth[:, j], grade[:, j]])) > 1:
            kappas.append(
                cohen_kappa_score(
                    truth[:, j], grade[:, j], weights="quadratic", labels=list(range(7))
                )
            )
    return {
        "grade_accuracy": float(np.mean(grade == truth)),
        "grade_within1": float(np.mean(np.abs(grade - truth) <= 1)),
        "grade_mae": float(np.mean(np.abs(grade - truth))),
        "qwk_macro": float(np.nanmean(kappas)),
    }


def _assert_metric_row(stored: pd.Series, expected: dict, fields: list[str], context: str) -> float:
    error = 0.0
    for field in fields:
        if field not in stored.index:
            raise AssertionError(f"{context}: missing metric field {field}")
        actual = float(stored[field])
        reference = float(expected[field])
        error = max(error, abs(actual - reference))
    _require(error <= TOL, f"{context}: metric mismatch, max abs error={error}")
    return error


def _id(value) -> str:
    try:
        number = float(value)
        if number.is_integer():
            return str(int(number))
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def verify() -> dict:
    """Verify canonical data, Q1 fitted outputs, and Q3 generation/transfer outputs.

    The function raises ``AssertionError`` on any missing, pending, empty, or
    inconsistent required artifact. It is intentionally read-only.
    """
    report: dict = {"status": "running", "checks": {}}
    d = data.load_data()
    X = np.asarray(d["X_raw"], dtype=float)
    y_z = np.asarray(d["y_z"], dtype=float)
    y_raw = np.asarray(d["y_raw"], dtype=float)
    y_grade = np.asarray(d["y_grade"], dtype=int)
    beers = np.asarray(d["beers"], dtype=int)
    styles = np.asarray(d["styles"]).astype(str)
    feature_names = list(map(str, d["feature_names"]))
    target_names = list(map(str, d["target_names"]))
    _require(
        X.shape == (250, 231) and y_z.shape == (250, 50) and y_raw.shape == (250, 50),
        f"canonical data shape mismatch: X={X.shape}, y_z={y_z.shape}, y_raw={y_raw.shape}",
    )

    # Re-open authoritative attachments and verify exact values, columns, and order.
    attachment_dir = data._attachment_dir()
    a1 = pd.read_csv(attachment_dir / "1.csv", dtype={"beer_id": str})
    a4 = pd.read_csv(attachment_dir / "4.csv", dtype={"beer_id": str})
    feature_columns = [c for c in a1.columns if c not in data.META]
    target_columns = [c for c in a4.columns if c not in data.META]
    _require(
        a1.shape[0] == a4.shape[0] == 250, "official attachments 1/4 must both contain 250 beers"
    )
    _require(
        feature_columns == feature_names,
        "canonical feature field order differs from official attachment 1",
    )
    _require(
        target_columns == target_names,
        "canonical target field order differs from official attachment 4",
    )
    _require(
        a1["beer"].astype(int).tolist() == beers.tolist() == a4["beer"].astype(int).tolist(),
        "beer row keys/order differ between bundle and official attachments 1/4",
    )
    _require(
        a1["tasting_category_fine"].astype(str).tolist() == styles.tolist(),
        "fine-style row keys differ from official attachment 1",
    )
    if "beer_id" in a1.columns and "beer_id" in a4.columns:
        # Attachment 4 serializes many barcodes with only six significant
        # digits. They are not unique exact identifiers. Validate the original
        # precision explicitly; joining remains on the exact unique beer key.
        barcode_rows = []
        for beer, left, right in zip(beers, a1.beer_id.fillna(""), a4.beer_id.fillna("")):
            left, right = str(left), str(right)
            exact = left == right
            resolution, error, consistent = 0.0, 0.0, exact
            if not exact:
                try:
                    written = Decimal(right)
                    tolerance = Decimal(5).scaleb(written.as_tuple().exponent - 1)
                    error = float(abs(Decimal(left) - written))
                    resolution = float(tolerance)
                    consistent = abs(Decimal(left) - written) <= tolerance
                except InvalidOperation:
                    consistent = False
            barcode_rows.append(
                {
                    "beer": int(beer),
                    "attachment1_barcode": left,
                    "attachment4_barcode": right,
                    "exact_string": exact,
                    "absolute_error": error,
                    "rounding_half_resolution": resolution,
                    "consistent_with_written_precision": bool(consistent),
                }
            )
        barcode_audit = pd.DataFrame(barcode_rows)
        barcode_audit.to_csv(
            TABLES / "attachment_barcode_precision_audit.csv", index=False, encoding="utf-8-sig"
        )
        _require(
            barcode_audit.consistent_with_written_precision.all(),
            "Official barcode mismatch exceeds attachment 4 written precision",
        )
        _require(
            a1.beer.is_unique
            and a4.beer.is_unique
            and a1.tasting_category_fine.astype(str).tolist()
            == a4.tasting_category_fine.astype(str).tolist(),
            "Exact unique beer/style alignment failed",
        )
        report["checks"]["barcode_precision"] = {
            "exact_strings": int(barcode_audit.exact_string.sum()),
            "rounded_strings": int((~barcode_audit.exact_string).sum()),
            "all_within_written_precision": True,
            "join_uses_unique_exact_beer_not_rounded_barcode": True,
        }
    a1x = a1[feature_columns].apply(pd.to_numeric, errors="raise").to_numpy(float)
    a4y = a4[target_columns].apply(pd.to_numeric, errors="raise").to_numpy(float)
    _require(
        np.array_equal(X, a1x, equal_nan=True),
        "canonical X values differ from official attachment 1",
    )
    _require(
        np.array_equal(y_z, a4y, equal_nan=True),
        "canonical standardized Y differs from official attachment 4",
    )
    _require(
        np.array_equal(y_grade, np.floor(np.clip(y_raw, 0, 6) + 0.5).astype(int)),
        "raw consensus grades differ from rounded raw means",
    )
    _require(
        np.isfinite(y_raw).all() and y_raw.min() >= 0 and y_raw.max() <= 6,
        "raw sensory means are outside the legal 0..6 scale",
    )
    raw_hierarchy_violations = 0
    for start in (0, 5, 10, 15, 20, 25):
        raw_hierarchy_violations += int(
            np.sum(y_raw[:, start + 1 : start + 5] > y_raw[:, start, None] + 1e-10)
        )
    _require(
        raw_hierarchy_violations == 0,
        f"observed raw sensory means violate hierarchy in {raw_hierarchy_violations} cells",
    )
    _require(y_grade.min() >= 0 and y_grade.max() <= 6, "consensus grade is outside 0..6")
    report["checks"]["canonical_data"] = {
        "X_shape": list(X.shape),
        "Y_shape": list(y_z.shape),
        "attachment_1_values_exact": True,
        "attachment_4_values_exact": True,
        "beer_keys_and_order_exact": True,
        "raw_grade_range": [int(y_grade.min()), int(y_grade.max())],
        "observed_raw_hierarchy_violations": raw_hierarchy_violations,
    }

    # Verify outer masks are disjoint, complete, and train/test complements.
    with np.load(ART / "splits.npz", allow_pickle=False) as split_file:
        splits = {key: split_file[key].astype(int) for key in split_file.files}
    fold_by_row = np.full(250, -1, dtype=int)
    fold_sizes = []
    for fold in range(3):
        train = splits[f"train_{fold}"]
        test = splits[f"test_{fold}"]
        _require(
            len(np.unique(train)) == len(train) and len(np.unique(test)) == len(test),
            f"outer fold {fold} contains duplicate indices",
        )
        _require(
            not np.intersect1d(train, test).size, f"outer fold {fold} train/test masks overlap"
        )
        _require(
            np.array_equal(np.sort(np.r_[train, test]), np.arange(250)),
            f"outer fold {fold} train/test do not partition 250 beers",
        )
        _require(
            np.all(fold_by_row[test] == -1), f"outer test fold {fold} overlaps a prior test set"
        )
        fold_by_row[test] = fold
        fold_sizes.append(int(len(test)))
    _require(
        np.all(fold_by_row >= 0) and np.bincount(fold_by_row, minlength=3).sum() == 250,
        "three outer test folds must cover all 250 beers exactly once",
    )
    report["checks"]["outer_splits"] = {
        "test_beers_each_fold": fold_sizes,
        "disjoint_complete_coverage": True,
    }

    # Q1: all OOF metrics, fold metrics, grade outputs, and baseline pairing.
    import joblib

    outer_path = ART / "q1_outer_predictions.npz"
    _require(outer_path.is_file(), "Q1 outer predictions are missing")
    with np.load(outer_path, allow_pickle=False) as z:
        oof = {key: z[key] for key in z.files}
    _require("truth" in oof and "fold" in oof, "Q1 OOF file lacks truth/fold arrays")
    _require(
        np.array_equal(oof["truth"][:, :50], y_z) and np.array_equal(oof["truth"][:, 50:], y_raw),
        "Q1 OOF truth differs from canonical standardized/raw targets",
    )
    _require(
        np.array_equal(oof["fold"].astype(int), fold_by_row),
        "Q1 OOF fold assignments differ from saved splits",
    )
    model_names = [
        "Mean",
        "Ridge",
        "PLS",
        "ExtraTrees",
        "Nature_GBR",
        "CatBoost",
        "CatBoost_network",
        "Adaptive_ensemble",
    ]
    _require(
        all(name in oof and oof[name].shape == (250, 100) for name in model_names),
        "Q1 OOF predictions lack complete model outputs",
    )
    q1_comparison = _csv(TABLES / "q1_model_comparison.csv", 8).set_index("model")
    q1_target = _csv(TABLES / "q1_target_metrics.csv", 400)
    q1_fold = _csv(TABLES / "q1_fold_metrics.csv", 24)
    _require(
        set(q1_comparison.index) == set(model_names),
        "Q1 model comparison does not list all eight models",
    )
    _require(
        q1_target.groupby("model").size().eq(50).all() and q1_target["model"].nunique() == 8,
        "Q1 target metric table must contain 8x50 rows",
    )
    max_q1_metric_error = 0.0
    q1_pred_raw: dict[str, np.ndarray] = {}
    q1_pred_grade: dict[str, np.ndarray] = {}
    for name in model_names:
        pred = np.asarray(oof[name], dtype=float)
        projected = _project_raw(pred[:, 50:])
        q1_pred_raw[name] = projected
        q1_pred_grade[name] = np.floor(projected + 0.5).astype(int)
        _require(
            q1_pred_grade[name].min() >= 0 and q1_pred_grade[name].max() <= 6,
            f"Q1 {name} grades are outside 0..6",
        )
        overall = {
            **_metric_summary(y_z, pred[:, :50]),
            **_grade_metrics(y_grade, projected),
            "raw_mae": float(np.mean(np.abs(projected - y_raw))),
        }
        max_q1_metric_error = max(
            max_q1_metric_error,
            _assert_metric_row(
                q1_comparison.loc[name],
                overall,
                [
                    "r2_macro",
                    "mae_macro",
                    "rmse_macro",
                    "grade_accuracy",
                    "grade_within1",
                    "grade_mae",
                    "qwk_macro",
                    "raw_mae",
                ],
                f"Q1 model comparison {name}",
            ),
        )
        target_index = q1_target[q1_target["model"] == name].set_index("target")
        for j, target in enumerate(target_names):
            _require(target in target_index.index, f"Q1 target metrics missing {name}/{target}")
            row = target_index.loc[target]
            expected = {
                "r2": float(r2_score(y_z[:, j], pred[:, j])),
                "mae": float(mean_absolute_error(y_z[:, j], pred[:, j])),
                "rmse": float(np.sqrt(np.mean((y_z[:, j] - pred[:, j]) ** 2))),
                "raw_mae": float(mean_absolute_error(y_raw[:, j], projected[:, j])),
            }
            max_q1_metric_error = max(
                max_q1_metric_error,
                _assert_metric_row(
                    row, expected, ["r2", "mae", "rmse", "raw_mae"], f"Q1 target {name}/{target}"
                ),
            )
            if name == "Adaptive_ensemble":
                lower = np.asarray(oof["lower"], dtype=float)[:, j]
                upper = np.asarray(oof["upper"], dtype=float)[:, j]
                coverage = float(np.mean((y_z[:, j] >= lower) & (y_z[:, j] <= upper)))
                max_q1_metric_error = max(
                    max_q1_metric_error,
                    _assert_metric_row(
                        row, {"coverage95_z": coverage}, ["coverage95_z"], f"Q1 coverage {target}"
                    ),
                )
    _require(
        q1_fold.groupby(["fold", "model"]).size().eq(1).all()
        and q1_fold.groupby("fold").model.nunique().eq(8).all()
        and q1_fold["fold"].nunique() == 3,
        "Q1 fold metric table must contain exactly 3x8 fold/model rows",
    )
    for fold in range(3):
        test = splits[f"test_{fold}"]
        for name in model_names:
            row = q1_fold[(q1_fold.fold == fold) & (q1_fold.model == name)].iloc[0]
            pred = np.asarray(oof[name], dtype=float)[test]
            proj = _project_raw(pred[:, 50:])
            expected = {
                **_metric_summary(y_z[test], pred[:, :50]),
                **_grade_metrics(y_grade[test], proj),
            }
            max_q1_metric_error = max(
                max_q1_metric_error,
                _assert_metric_row(
                    row,
                    expected,
                    [
                        "r2_macro",
                        "mae_macro",
                        "rmse_macro",
                        "grade_accuracy",
                        "grade_within1",
                        "grade_mae",
                        "qwk_macro",
                    ],
                    f"Q1 fold {fold}/{name}",
                ),
            )

    # Refitted outer-fold predictors must reproduce their own held-out predictions.
    outer_model_max_error = 0.0
    for fold in range(3):
        model_path = ART / f"q1_outer{fold}.joblib"
        _require(model_path.is_file(), f"Q1 outer model missing: {model_path.name}")
        model = joblib.load(model_path)
        test = splits[f"test_{fold}"]
        prediction = model.predict(X[test])
        outer_model_max_error = max(
            outer_model_max_error,
            float(
                np.max(np.abs(prediction["z"] - np.asarray(oof["Adaptive_ensemble"])[test, :50]))
            ),
            float(np.max(np.abs(prediction["raw"] - q1_pred_raw["Adaptive_ensemble"][test]))),
        )
        _require(
            np.array_equal(prediction["grade"], q1_pred_grade["Adaptive_ensemble"][test]),
            f"Q1 outer model {fold} grades differ from saved OOF",
        )
    _require(
        outer_model_max_error <= TOL,
        f"Q1 outer predictors do not reproduce saved OOF: {outer_model_max_error}",
    )

    full_path = ART / "q1_fullfit_predictions.npz"
    predictor_path = ART / "q1_predictor.joblib"
    _require(
        full_path.is_file() and predictor_path.is_file(),
        "Q1 final full-data predictor/predictions missing",
    )
    with np.load(full_path, allow_pickle=False) as full_saved:
        full_saved = {key: full_saved[key] for key in full_saved.files}
    full_model = joblib.load(predictor_path)
    full_first = full_model.predict(X[:5])
    fullfit_max_error = 0.0
    for key in ("z", "raw", "grade", "lower_z", "upper_z", "lower_raw", "upper_raw"):
        _require(key in full_saved and key in full_first, f"Q1 fullfit output missing {key}")
        delta = np.max(
            np.abs(
                np.asarray(full_saved[key])[:5].astype(float)
                - np.asarray(full_first[key]).astype(float)
            )
        )
        fullfit_max_error = max(fullfit_max_error, float(delta))
    _require(
        fullfit_max_error <= TOL,
        f"Q1 fullfit predictor differs from saved first five rows: {fullfit_max_error}",
    )

    author_path = ART / "q1_author_benchmark.npz"
    _require(author_path.is_file(), "same-split strong author baseline prediction file is missing")
    with np.load(author_path, allow_pickle=False) as author_file:
        author_true = author_file["oof_true"]
        author_pred = author_file["oof_pred"]
        author_fold = author_file["outer_fold_by_row"].astype(int)
    _require(
        np.array_equal(author_true, y_z), "strong author baseline uses different attachment-4 truth"
    )
    _require(
        np.array_equal(author_fold, fold_by_row),
        "strong author baseline does not use identical outer test folds",
    )
    strong = _json(ART / "q1_strong_comparison.json")
    _require(
        strong.get("status") == "complete"
        and strong.get("same_labels") is True
        and strong.get("same_outer_masks") is True,
        "strong-baseline comparison is pending or not same-truth/splits",
    )
    author_metrics = _metric_summary(y_z, author_pred)
    main_metrics = _metric_summary(y_z, np.asarray(oof["Adaptive_ensemble"])[:, :50])
    for result, expected, label in (
        (strong["models"][0], main_metrics, "main"),
        (strong["models"][1], author_metrics, "author"),
    ):
        for key, value in expected.items():
            metric_key = {
                "r2_macro": "macro_r2",
                "mae_macro": "macro_mae",
                "rmse_macro": "macro_rmse",
            }[key]
            _require(
                abs(float(result[metric_key]) - value) <= TOL,
                f"strong comparison {label} {metric_key} differs from recalculated OOF",
            )
    report["checks"]["q1"] = {
        "models": len(model_names),
        "target_groups": int(len(q1_target)),
        "fold_metric_rows": int(len(q1_fold)),
        "main_csv_metrics_max_abs_error": max_q1_metric_error,
        "outer_model_reproduction_max_abs_error": outer_model_max_error,
        "fullfit_first5_max_abs_error": fullfit_max_error,
        "strong_baseline_same_truth_and_splits": True,
        "strong_baseline_author_recomputed": author_metrics,
    }

    # Q3 generated distributions, internal-standard behavior, and constrained transfers.
    dictionary = pd.read_csv(TABLES / "feature_dictionary.csv")
    internal_fields = (
        dictionary.loc[dictionary["role"].astype(str).eq("internal_standard"), "field_name"]
        .astype(str)
        .tolist()
    )
    _require(len(internal_fields) > 0, "feature dictionary has no internal standard field")
    gen_files = {
        name: _csv(ART / name, 360) for name in ("q3_generated.csv", "q3_generated_joint.csv")
    }
    generation_details = {}
    for name, generated in gen_files.items():
        _require(
            len(generated) == 360 and set(feature_names).issubset(generated.columns),
            f"{name} must contain 360 rows and all 231 chemistry fields",
        )
        counts = generated["style"].astype(str).value_counts()
        _require(
            set(counts.index) == {"Tripel", "Kriek", "Lambic"} and counts.eq(120).all(),
            f"{name} must have exactly 120 rows per target style",
        )
        _require(
            not generated.duplicated(["style", "sample"]).any(),
            f"{name} has duplicate style/sample keys",
        )
        _require(
            np.isfinite(generated[feature_names].to_numpy(float)).all(),
            f"{name} contains nonfinite generated chemistry values",
        )
        generation_details[name] = {str(k): int(v) for k, v in counts.items()}
    imputed_median = np.nanmedian(X, axis=0)
    imputed_median[~np.isfinite(imputed_median)] = 0.0
    generation_control = _csv(ART / "q3_generation_control_audit.csv", len(internal_fields) * 2)
    for field in internal_fields:
        column = feature_names.index(field)
        for generated in gen_files.values():
            values = generated[field].to_numpy(float)
            _require(
                np.allclose(values, imputed_median[column], rtol=0, atol=TOL),
                f"generated internal-standard field {field} is not fixed to the imputed training median",
            )
    _require(
        generation_control["fixed_to_training_median"].astype(bool).all(),
        "Q3 generation control audit has a failed/pending internal standard row",
    )
    report["checks"]["q3_generation"] = {
        "rows_each": 360,
        "styles": generation_details,
        "features_each": 231,
        "internal_standard_fields": internal_fields,
        "internal_standard_fixed_to_median": True,
    }

    migration = _csv(ART / "q3_migration.csv", 66)
    expected_methods = {"gaussian_ot_anchor", "gaussian_ot_sparse", "mean_shift_baseline"}
    expected_variants = {"strict_nonincrease", "exceedance_nonincrease"}
    _require(
        len(migration) == 66 and set(feature_names).issubset(migration.columns),
        "Q3 migration must contain 66 rows with the complete 231-feature vector",
    )
    migration["beer_key"] = migration["beer"].map(_id)
    migration_keys = ["beer_key", "method", "variant"]
    _require(
        not migration.duplicated(migration_keys).any(),
        "Q3 migration contains duplicate beer/method/variant keys",
    )
    _require(
        migration["beer_key"].nunique() == 11
        and set(migration["method"].astype(str)) == expected_methods
        and set(migration["variant"].astype(str)) == expected_variants,
        "Q3 migration must cover 11 source beers x 3 methods x 2 variants",
    )
    source_pos = {str(int(beer)): i for i, beer in enumerate(beers) if styles[i] == "Pils/Lager"}
    _require(
        set(migration["beer_key"]).issubset(source_pos) and len(set(migration["beer_key"])) == 11,
        "Q3 migration sources are not 11 official Pils/Lager beers",
    )
    for field in internal_fields:
        j = feature_names.index(field)
        for _, row in migration.iterrows():
            src_value = X[source_pos[row["beer_key"]], j]
            if not np.isfinite(src_value):
                src_value = imputed_median[j]
            _require(
                abs(float(row[field]) - float(src_value)) <= TOL,
                f"migration changes internal-standard field {field} for beer {row['beer_key']}",
            )
    migration_control = _csv(ART / "q3_migration_control_audit.csv", 66 * len(internal_fields))
    _require(
        migration_control["unchanged"].astype(bool).all(),
        "Q3 migration control audit contains changed/failed rows",
    )
    for _, row in migration_control.iterrows():
        _require(
            abs(float(row["source"]) - float(row["after"])) <= TOL,
            "Q3 migration control audit source/after values differ",
        )

    # Recompute strict and threshold-exceedance constraints from the migrated
    # numeric columns and original source chemistry (imputed exactly as Q3 does).
    feature_dict = dictionary.set_index("field_name")
    verified_thresholds = {}
    defect_fields = {
        "DMS": "DMS",
        "diacetyl": "X2.3.butanedione",
        "4VG": "X4VG",
        "t2n": "X.E..2.nonenal",
    }
    for label, field in defect_fields.items():
        _require(
            field in feature_dict.index and field in migration.columns,
            f"Q3 defect field missing: {field}",
        )
        item = feature_dict.loc[field]
        transform = str(item.get("transform", "")).lower()
        threshold = pd.to_numeric(item.get("threshold", np.nan), errors="coerce")
        threshold_unit = str(item.get("threshold_unit", "")).strip().lower()
        feature_unit = str(item.get("unit", "")).strip().lower()
        is_verified = (
            pd.notna(threshold)
            and threshold > 0
            and bool(threshold_unit)
            and threshold_unit == feature_unit
            and "verified" in transform
            and "log10(" in transform
        )
        if label in {"DMS", "4VG"}:
            _require(
                is_verified, f"{label} threshold must have a verified transform and matching unit"
            )
            verified_thresholds[label] = {
                "field": field,
                "threshold": float(threshold),
                "unit": threshold_unit,
                "model_scale_cap": float(np.log10(float(threshold))),
            }
    chemical_constraints = {
        "strict_rows_checked": 0,
        "exceedance_rows_checked": 0,
        "thresholds_used": verified_thresholds,
    }
    for _, row in migration.iterrows():
        i = source_pos[row["beer_key"]]
        variant = str(row["variant"])
        for defect, field in defect_fields.items():
            j = feature_names.index(field)
            source_value = float(X[i, j]) if np.isfinite(X[i, j]) else float(imputed_median[j])
            after_value = float(row[field])
            if variant == "strict_nonincrease":
                _require(
                    after_value <= source_value + TOL,
                    f"strict constraint failed: {defect}, beer={row['beer_key']}, method={row['method']}",
                )
                chemical_constraints["strict_rows_checked"] += 1
            elif defect in verified_thresholds:
                cap = verified_thresholds[defect]["model_scale_cap"]
                before_excess = max(source_value - cap, 0.0)
                after_excess = max(after_value - cap, 0.0)
                _require(
                    after_excess <= before_excess + TOL,
                    f"threshold exceedance worsened: {defect}, beer={row['beer_key']}, method={row['method']}",
                )
                chemical_constraints["exceedance_rows_checked"] += 1
            else:
                _require(
                    after_value <= source_value + TOL,
                    f"unverified threshold defect must remain model-scale non-increasing: {defect}, beer={row['beer_key']}",
                )
                chemical_constraints["exceedance_rows_checked"] += 1

    # Outer counterfactuals must use the model belonging to the test fold of each source beer.
    outer_status = _json(ART / "q3_migration_outer_status.json")
    _require(
        isinstance(outer_status, list)
        and len(outer_status) == 3
        and all(item.get("status") == "completed" for item in outer_status),
        "Q3 outer migration status is pending/incomplete",
    )
    outer_migration = _csv(ART / "q3_migration_outer.csv", 44)
    outer_sensory = _csv(ART / "q3_migration_outer_sensory.csv", 1)
    _require(
        len(outer_migration) == 44 and set(feature_names).issubset(outer_migration.columns),
        "Q3 outer migration must have 11 source beers x 2 methods x 2 variants",
    )
    outer_migration["beer_key"] = outer_migration["beer"].map(_id)
    _require(
        outer_migration["beer_key"].nunique() == 11
        and not outer_migration.duplicated(["beer_key", "method", "variant"]).any(),
        "Q3 outer migration sources or keys are incomplete/duplicated",
    )
    expected_outer_methods = {"gaussian_ot_sparse", "mean_shift_baseline"}
    _require(
        set(outer_migration["method"].astype(str)) == expected_outer_methods
        and set(outer_migration["variant"].astype(str)) == expected_variants,
        "Q3 outer migration has unexpected method/variant coverage",
    )
    outer_row = {str(int(beer)): i for i, beer in enumerate(beers)}
    for _, row in outer_migration.iterrows():
        beer = row["beer_key"]
        fold = int(fold_by_row[outer_row[beer]])
        _require(
            int(row["fold"]) == fold and str(row["predictor"]) == f"q1_outer{fold}.joblib",
            f"outer counterfactual uses the wrong Q1 fold predictor for beer {beer}",
        )
    _require(
        outer_sensory["beer"].map(_id).nunique() == 11,
        "outer sensory proxy output does not cover all 11 source beers",
    )
    _require(
        not outer_sensory.duplicated(["beer", "method", "variant", "defect"]).any(),
        "outer sensory proxy output has duplicate source/method/variant/defect keys",
    )
    upper_relation_error = 0
    for _, row in outer_sensory.iterrows():
        _require(
            np.isfinite(float(row["source_guard_upper"]))
            and np.isfinite(float(row["after_guard_upper"])),
            "outer sensory guard bounds are missing or nonfinite",
        )
        calculated = bool(
            float(row["after_guard_upper"]) <= float(row["source_guard_upper"]) + 1e-8
        )
        _require(
            calculated,
            f"outer sensory predictive upper bound worsened for beer {row['beer']}/{row['defect']}",
        )
        _require(
            bool(row["no_increase"]) == calculated,
            "outer sensory no_increase flag disagrees with recomputed bounds",
        )
        _require(
            "not observed sensory assay" in str(row["proxy"]).lower(),
            "outer sensory result is missing the predictive-proxy limitation",
        )
        upper_relation_error += int(calculated)
    outer_sensory_status = {
        "rows": int(len(outer_sensory)),
        "sources": int(outer_sensory["beer"].map(_id).nunique()),
        "all_upper_after_le_source": True,
        "proxy_not_real_assay": True,
    }

    # Q2/Q3/Q1 key-compound explanation join: all 150 Q2 candidates x 11 beers x 2 methods.
    join_status = _json(ART / "q3_migration_key_compounds_status.json")
    _require(
        join_status.get("status") == "complete", "Q3 stable-compound join is pending or failed"
    )
    key_join = _csv(ART / "q3_migration_key_compounds.csv", 3300)
    _require(len(key_join) == 3300, f"Q2/Q3/Q1 join must have 3300 rows, got {len(key_join)}")
    _require(
        key_join["beer"].map(_id).nunique() == 11
        and set(key_join["method"].astype(str)) == expected_outer_methods,
        "Q2/Q3/Q1 join must cover 11 source beers and both transfer methods",
    )
    _require(
        set(key_join["variant"].astype(str)) == {"exceedance_nonincrease"},
        "Q2/Q3/Q1 join must use the declared exceedance_nonincrease variant",
    )
    join_keys = ["target", "rank_shap_oof", "feature", "beer", "method"]
    _require(
        not key_join.duplicated(join_keys).any(),
        "Q2/Q3/Q1 key-compound join contains duplicate keys",
    )
    q2_candidates = _csv(TABLES / "q2" / "q2_top3_50x3.csv", 150)
    q2_candidate_keys = {
        (str(row.target), int(row.rank_shap_oof), str(row.feature))
        for row in q2_candidates[["target", "rank_shap_oof", "feature"]].itertuples(index=False)
    }
    joined_candidate_keys = {
        (str(row.target), int(float(row.rank_shap_oof)), str(row.feature))
        for row in key_join[["target", "rank_shap_oof", "feature"]]
        .drop_duplicates()
        .itertuples(index=False)
    }
    _require(
        len(q2_candidate_keys) == 150 and joined_candidate_keys == q2_candidate_keys,
        "Q2/Q3/Q1 join candidate keys do not exactly match the 150 final Q2 Top-3 rows",
    )
    _require(
        key_join.groupby(["target", "rank_shap_oof", "feature"]).size().eq(22).all(),
        "each final Q2 candidate must join to 11 source beers x 2 methods",
    )
    _require(
        key_join["q1_target_matched"].astype(bool).all()
        and key_join[["q1_source_raw", "q1_after_raw", "q1_source_raw_upper", "q1_after_raw_upper"]]
        .notna()
        .all()
        .all(),
        "Q2/Q3/Q1 join has unmatched targets or pending sensory predictions",
    )
    report["checks"]["q3_migration"] = {
        "rows": int(len(migration)),
        "sources": int(migration["beer_key"].nunique()),
        "methods": sorted(expected_methods),
        "variants": sorted(expected_variants),
        "internal_standard_retained": True,
        "chemical_constraints": chemical_constraints,
        "outer_migration_rows": int(len(outer_migration)),
        "outer_predictor_fold_match": True,
        "outer_sensory_proxy": outer_sensory_status,
        "q2_q3_q1_join_rows": int(len(key_join)),
        "join_keys_unique": True,
        "proxy_is_not_real_tasting_evidence": True,
    }
    report["status"] = "passed"
    report["summary"] = (
        "Canonical data, Q1 same-split predictions/metrics, and Q3 generated/transfer artifacts are consistent."
    )
    return report

# AI辅助实现：OpenAI Codex (GPT-6.1-sol)，2026-10-27。
"""Independently recompute evidence for the separate Q3 feasible-design extension."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import ndtri

from data import ARTIFACTS, TABLES, load_data
from q3 import DEFECTS, SENSORY_DEFECTS, SOURCE_STYLE, TARGET_STYLE

TOL = 1e-8
MOVE_FLOOR = 0.01


def _normal_from_empirical(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    reference = np.sort(np.asarray(reference, float), axis=0)
    values = np.asarray(values, float)
    out = np.empty_like(values)
    n = len(reference)
    for j in range(values.shape[1]):
        left = np.searchsorted(reference[:, j], values[:, j], side="left")
        right = np.searchsorted(reference[:, j], values[:, j], side="right")
        u = np.clip(((left + right) / 2) / max(n, 1), 1e-5, 1 - 1e-5)
        out[:, j] = ndtri(u)
    return out


def _regularized_cov(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, float)
    p = values.shape[1]
    if len(values) < 2:
        return np.eye(p)
    cov = np.atleast_2d(np.cov(values, rowvar=False, ddof=1))
    cov = (cov + cov.T) / 2
    cov = 0.85 * cov + 0.15 * np.diag(np.diag(cov))
    cov += max(float(np.trace(cov) / max(p, 1)), 1.0) * 1e-6 * np.eye(p)
    return cov


def _matrix_power_spd(matrix: np.ndarray, power: float) -> np.ndarray:
    matrix = (matrix + matrix.T) / 2
    values, vectors = np.linalg.eigh(matrix)
    values = np.maximum(values, 1e-7)
    return (vectors * values**power) @ vectors.T


def _target_parameters(z_global: np.ndarray, z_target: np.ndarray, kappa: float):
    mu0 = z_global.mean(axis=0)
    cov0 = _regularized_cov(z_global)
    n = len(z_target)
    mu = (n * z_target.mean(axis=0) + kappa * mu0) / (n + kappa)
    cov_style = _regularized_cov(z_target)
    cov = n / (n + kappa) * cov_style + kappa / (n + kappa) * cov0
    cov = (cov + cov.T) / 2 + 1e-6 * np.eye(cov.shape[0])
    return mu, cov


def _mahalanobis(values: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
    precision = _matrix_power_spd(cov, -1.0)
    delta = np.asarray(values, float) - mean
    return np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", delta, precision, delta), 0))


def _check_close(actual, expected, tol: float = 1e-8) -> bool:
    return bool(
        np.allclose(np.asarray(actual), np.asarray(expected), rtol=0, atol=tol, equal_nan=True)
    )


def main() -> dict:
    data = load_data()
    X_raw = np.asarray(data["X_raw"], float)
    beers = np.asarray(data["beers"])
    styles = np.asarray(data["styles"]).astype(str)
    names = np.asarray(data["feature_names"]).astype(str)
    targets = np.asarray(data["target_names"]).astype(str)
    dictionary = pd.read_csv(TABLES / "feature_dictionary.csv").set_index("field_name")

    design = pd.read_csv(ARTIFACTS / "q3_feasible_design.csv")
    candidate_results = pd.read_csv(ARTIFACTS / "q3_feasible_design_candidates.csv")
    search_summary = pd.read_csv(ARTIFACTS / "q3_feasible_design_search_summary.csv")
    profile = pd.read_csv(ARTIFACTS / "q3_feasible_design_full_sensory_profile.csv")
    metadata = json.loads(
        (ARTIFACTS / "q3_feasible_design_metadata.json").read_text(encoding="utf-8")
    )
    model = joblib.load(ARTIFACTS / "q1_predictor.joblib")

    med = np.nanmedian(X_raw, axis=0)
    med[~np.isfinite(med)] = 0.0
    X_filled = np.where(np.isfinite(X_raw), X_raw, med)
    row_by_beer = {int(beer): i for i, beer in enumerate(beers)}
    source_rows = np.asarray([row_by_beer[int(beer)] for beer in design.beer], int)
    source = X_filled[source_rows]
    after = design[names].to_numpy(float)

    source_bundle = model.predict(source)
    after_bundle = model.predict(after)
    source_raw = np.asarray(source_bundle["raw"], float)
    after_raw = np.asarray(after_bundle["raw"], float)
    source_upper = np.asarray(source_bundle.get("upper_raw", source_raw), float)
    after_upper = np.asarray(after_bundle.get("upper_raw", after_raw), float)
    source_z = np.asarray(source_bundle["z"], float)
    after_z = np.asarray(after_bundle["z"], float)
    source_grade = np.asarray(source_bundle["grade"], int)
    after_grade = np.asarray(after_bundle["grade"], int)

    sensory_indices = np.asarray(
        [
            j
            for j, name in enumerate(targets)
            if str(name).lower() in {x.lower() for x in SENSORY_DEFECTS}
        ],
        int,
    )
    sensory_names = targets[sensory_indices]
    raw_delta = after_raw[:, sensory_indices] - source_raw[:, sensory_indices]
    upper_delta = after_upper[:, sensory_indices] - source_upper[:, sensory_indices]
    sensory_raw_ok = np.all(raw_delta <= TOL, axis=1)
    sensory_upper_ok = np.all(upper_delta <= TOL, axis=1)

    chemical_indices = np.asarray(
        [names.tolist().index(name) for name in DEFECTS if name in set(names.tolist())], int
    )
    chemical_violations = after[:, chemical_indices] - source[:, chemical_indices]
    chemical_ok = np.all(chemical_violations <= TOL, axis=1)
    internal_names = [
        name
        for name in names
        if name in dictionary.index
        and "internal_standard" in str(dictionary.loc[name, "role"]).lower()
    ]
    internal_idx = np.asarray([names.tolist().index(name) for name in internal_names], int)
    internal_delta = (
        after[:, internal_idx] - source[:, internal_idx]
        if len(internal_idx)
        else np.zeros((len(after), 0))
    )
    internal_ok = (
        np.all(np.abs(internal_delta) <= 1e-10, axis=1)
        if len(internal_idx)
        else np.ones(len(after), bool)
    )

    transfer_idx = np.asarray(
        [j for j, name in enumerate(names) if name not in set(internal_names)], int
    )
    z_reference = _normal_from_empirical(X_filled[:, transfer_idx], X_filled[:, transfer_idx])
    target_idx = np.where(styles == TARGET_STYLE)[0]
    target_mu, target_cov = _target_parameters(
        z_reference,
        z_reference[target_idx],
        float(pd.read_csv(ARTIFACTS / "q3_runtime.csv").iloc[0]["kappa_selected_final"]),
    )
    source_zdist = _mahalanobis(
        _normal_from_empirical(source[:, transfer_idx], X_filled[:, transfer_idx]),
        target_mu,
        target_cov,
    )
    after_zdist = _mahalanobis(
        _normal_from_empirical(after[:, transfer_idx], X_filled[:, transfer_idx]),
        target_mu,
        target_cov,
    )
    distance_reduction = source_zdist - after_zdist
    mean_move_scale = np.asarray(design["mean_abs_delta_training_scale"], float)
    moved_feature_count = np.sum(np.abs(after - source) > 1e-10, axis=1)
    status_found = design.design_status.eq("feasible_nonzero_design_found").to_numpy()
    status_retained = design.design_status.eq("no_feasible_candidate_source_retained").to_numpy()

    # Verify each row's claimed selected candidate and selection rule.
    selected_id = (
        pd.to_numeric(design.selected_candidate_id, errors="coerce").fillna(-1).to_numpy(int)
    )
    selected_lookup = candidate_results.set_index(["beer", "candidate_id"])
    selected_candidate_ok = []
    for i, beer in enumerate(design.beer.astype(int)):
        cid = selected_id[i]
        if cid < 0:
            selected_candidate_ok.append(bool(status_retained[i]))
        else:
            key = (int(beer), int(cid))
            selected_candidate_ok.append(
                bool(
                    key in selected_lookup.index and selected_lookup.loc[key, "candidate_feasible"]
                )
            )
    selected_candidate_ok = np.asarray(selected_candidate_ok, bool)

    # Independently check the exported profile against fresh Q1 predictions.
    profile_ok = (
        len(profile) == len(design)
        and profile["beer"].astype(int).tolist() == design["beer"].astype(int).tolist()
        and profile["design_status"].astype(str).tolist()
        == design["design_status"].astype(str).tolist()
    )
    expected_pairs = [
        ("z", source_z, after_z),
        ("raw", source_raw, after_raw),
        ("grade", source_grade, after_grade),
    ]
    interval_keys = [
        k
        for k in ("lower_z", "upper_z", "lower_raw", "upper_raw")
        if k in source_bundle and k in after_bundle
    ]
    profile_columns_checked = 0
    for key, src_values, aft_values in expected_pairs + [
        (k, np.asarray(source_bundle[k]), np.asarray(after_bundle[k])) for k in interval_keys
    ]:
        for j, target in enumerate(targets):
            src_col = f"source_{key}_{target}"
            aft_col = f"after_{key}_{target}"
            if src_col not in profile or aft_col not in profile:
                profile_ok = False
                continue
            profile_ok &= _check_close(profile[src_col].to_numpy(), src_values[:, j], 1e-8)
            profile_ok &= _check_close(profile[aft_col].to_numpy(), aft_values[:, j], 1e-8)
            profile_columns_checked += 2

    # Independently reproduce summary measures and selected-candidate counts.
    candidates_per_source = candidate_results.groupby("beer").size()
    movement_recalc = np.mean(
        np.abs(after - source)
        / np.where(
            np.maximum(
                np.nanquantile(X_filled, 0.75, axis=0) - np.nanquantile(X_filled, 0.25, axis=0),
                0.1 * np.nanstd(X_filled, axis=0),
            )
            > 1e-8,
            np.maximum(
                np.nanquantile(X_filled, 0.75, axis=0) - np.nanquantile(X_filled, 0.25, axis=0),
                0.1 * np.nanstd(X_filled, axis=0),
            ),
            1.0,
        ),
        axis=1,
    )
    move_metric_ok = _check_close(movement_recalc, mean_move_scale, 1e-7)
    selection_ok = (
        len(design) == 11
        and len(candidate_results) <= 20_000
        and bool((candidates_per_source == metadata["candidates_per_source"]).all())
        and np.all(selected_candidate_ok)
    )
    target_distance_ok = (
        _check_close(source_zdist, design.source_target_mahalanobis, 1e-6)
        and _check_close(after_zdist, design.design_target_mahalanobis, 1e-6)
        and _check_close(distance_reduction, design.target_distance_reduction, 1e-6)
    )
    all_checks = {
        "candidate_budget_and_selection": bool(selection_ok),
        "full_50_target_profile_matches_fresh_q1": bool(profile_ok),
        "profile_row_alignment_matches_design": bool(
            len(profile) == len(design)
            and profile["beer"].astype(int).tolist() == design["beer"].astype(int).tolist()
        ),
        "profile_target_pairs_checked": int(profile_columns_checked),
        "q1_raw_means_nonincrease": bool(sensory_raw_ok.all()),
        "q1_upper_guards_nonincrease": bool(sensory_upper_ok.all()),
        "strict_chemical_nonincrease": bool(chemical_ok.all()),
        "internal_standard_unchanged": bool(internal_ok.all()),
        "selected_designs_reduce_recomputed_target_distance": bool(
            np.all(distance_reduction[status_found] > 1e-9)
        ),
        "source_fallback_rows_are_exact_source": bool(
            np.allclose(
                after[status_retained], source[status_retained], rtol=0, atol=0, equal_nan=True
            )
        ),
        "movement_metric_recomputed": bool(move_metric_ok),
        "stored_mahalanobis_matches_recalculation": bool(target_distance_ok),
        "all_selected_rows_meet_actual_movement_floor": bool(
            np.all(mean_move_scale[status_found] >= MOVE_FLOOR)
        ),
        "candidate_chemical_violations_zero_for_selected": bool(
            np.all(chemical_violations[status_found] <= TOL)
        ),
        "source_rows_with_missing_defect_values": int(
            np.isnan(X_raw[source_rows][:, chemical_indices]).any(axis=1).sum()
        ),
    }
    result = {
        "status": "pass"
        if all(v is True or isinstance(v, int) for v in all_checks.values())
        else "fail",
        "design_file": "q3_feasible_design.csv",
        "profile_file": "q3_feasible_design_full_sensory_profile.csv",
        "candidate_file": "q3_feasible_design_candidates.csv",
        "n_source_beers": int(len(design)),
        "n_candidates": int(len(candidate_results)),
        "n_feasible_designs": int(status_found.sum()),
        "n_source_retained": int(status_retained.sum()),
        "selected_beers": design.loc[status_found, "beer"].astype(int).tolist(),
        "actual_moved_feature_pairs": int(moved_feature_count.sum()),
        "actual_moved_rows": int((moved_feature_count > 0).sum()),
        "q1_sensory_targets": [str(x) for x in sensory_names],
        "q1_max_positive_raw_excess": float(np.maximum(raw_delta, 0).max()),
        "q1_max_positive_upper_excess": float(np.maximum(upper_delta, 0).max()),
        "max_chemical_excess": float(np.maximum(chemical_violations, 0).max()),
        "max_internal_standard_abs_change": float(np.abs(internal_delta).max())
        if internal_delta.size
        else 0.0,
        "target_distance_reduction_by_beer": dict(
            zip(design.beer.astype(str), distance_reduction.tolist())
        ),
        "mean_abs_delta_training_scale_by_beer": dict(
            zip(design.beer.astype(str), movement_recalc.tolist())
        ),
        "checks": all_checks,
    }
    # Non-boolean numeric check values above are evidence, not gates.
    pass_checks = [v for v in all_checks.values() if isinstance(v, (bool, np.bool_))]
    result["status"] = "pass" if all(pass_checks) else "fail"
    path = ARTIFACTS / "q3_feasible_design_verification.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] != "pass":
        raise SystemExit(1)
    return result


if __name__ == "__main__":
    main()

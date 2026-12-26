# AI辅助：OpenAI Codex（GPT-6.1-sol，OpenAI，2026-10-27）；实际范围见论文AI标记；详情由队伍另行汇总。
"""Independent numerical audit of Q1 convex ensemble weights.

This script is read-only with respect to model code, predictions, and caches.
It reconstructs each available fold's selected inner-OOF predictions, runs the
frozen SLSQP objective, and compares it with an exhaustive active-set solution
of the same strictly convex simplex QP (at most 63 nonempty supports).

Run from the project root:
    .venv/Scripts/python.exe -X utf8 solution/weight_solver_audit.py

The JSON marks incomplete folds as partial and can be regenerated once all
outer-fold selected caches exist.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np

import q1
from common import ARTIFACTS, TABLES
from data import load_data


OUT = ARTIFACTS / "q1_weight_solver_audit.json"
EPS = 1e-8


def _active_set_minimum(
    cov: np.ndarray, lam: float, ref: np.ndarray
) -> tuple[float, np.ndarray, list[int]]:
    """Enumerate all faces of the simplex and solve each equality QP."""
    cov = (np.asarray(cov, float) + np.asarray(cov, float).T) / 2
    ref = np.asarray(ref, float)
    m = len(ref)
    q = cov + lam * np.eye(m)
    b = -lam * ref
    scale = max(float(np.max(np.abs(q))), 1.0)
    qn, bn = q / scale, b / scale
    best: tuple[float, np.ndarray, list[int]] | None = None
    for mask in range(1, 1 << m):
        support = [j for j in range(m) if mask & (1 << j)]
        ix = np.asarray(support, int)
        kkt = np.zeros((len(ix) + 1, len(ix) + 1), float)
        kkt[:-1, :-1] = qn[np.ix_(ix, ix)]
        kkt[:-1, -1] = 1.0
        kkt[-1, :-1] = 1.0
        rhs = np.r_[-bn[ix], 1.0]
        try:
            sol = np.linalg.solve(kkt, rhs)[:-1]
        except np.linalg.LinAlgError:
            sol = np.linalg.lstsq(kkt, rhs, rcond=None)[0][:-1]
        if np.min(sol) < -EPS:
            continue
        w = np.zeros(m, float)
        w[ix] = np.maximum(sol, 0.0)
        w /= w.sum()
        objective = float(w @ cov @ w + lam * np.sum((w - ref) ** 2))
        if best is None or objective < best[0]:
            best = (objective, w, support)
    if best is None:
        raise RuntimeError("No feasible simplex support found")
    return best


def _load_fold(fold: int, y: np.ndarray, splits: Any, cache: Path) -> dict[str, Any] | None:
    train = np.asarray(splits[f"train_{fold}"], int)
    y_train = y[train]
    model_path = ARTIFACTS / f"q1_outer{fold}.joblib"
    if model_path.exists():
        predictor = joblib.load(model_path)
        families = list(q1.FAMILY_NAMES)
        models = dict(zip(families, predictor.models))
        saved_weights = np.asarray(predictor.weights, float)
    else:
        predictor = None
        families = [
            name
            for name in q1.FAMILY_NAMES
            if (cache / f"outer{fold}_{name}_selected.joblib").exists()
        ]
        models = {
            name: joblib.load(cache / f"outer{fold}_{name}_selected.joblib") for name in families
        }
        saved_weights = None
    if not families:
        return None

    preds, config_ids = [], []
    for name in families:
        model = models[name]
        params = model.params
        matches = [i for i, candidate in enumerate(q1.FAMILIES[name]) if candidate == params]
        if len(matches) != 1:
            raise ValueError(
                f"Cannot uniquely identify selected config for outer{fold}/{name}: {params}"
            )
        config = matches[0]
        path = cache / f"outer{fold}_{name}_{config}.npz"
        if not path.exists():
            raise FileNotFoundError(path)
        pred = np.asarray(np.load(path)["pred"], float)
        if pred.shape != y_train.shape:
            raise ValueError(f"{path.name} shape {pred.shape} != fold labels {y_train.shape}")
        preds.append(pred)
        config_ids.append({"family": name, "config_index": config, "params": params})

    calc_weights, global_weights = q1.learn_weights(preds, y_train)
    p = np.stack(preds, axis=-1)
    sd = np.maximum(y_train.std(axis=0), 0.05)
    residual = (p - y_train[..., None]) / sd[None, :, None]
    cov_global = np.einsum("ntm,ntk->mk", residual, residual) / (
        residual.shape[0] * residual.shape[1]
    )
    global_obj, global_opt, global_support = _active_set_minimum(
        cov_global, 0.015, np.ones(len(families)) / len(families)
    )
    target_opt = np.zeros_like(calc_weights)
    target_gap: list[float] = []
    for j in range(y_train.shape[1]):
        cov_j = residual[:, j, :].T @ residual[:, j, :] / len(residual)
        opt_obj, opt_w, _ = _active_set_minimum(cov_j, 0.15, global_weights)
        target_opt[j] = opt_w
        target_gap.append(
            float(
                calc_weights[j] @ cov_j @ calc_weights[j]
                + 0.15 * np.sum((calc_weights[j] - global_weights) ** 2)
                - opt_obj
            )
        )

    eig = np.linalg.eigvalsh((cov_global + cov_global.T) / 2)
    target_names = np.asarray(load_data()["target_names"]).astype(str).tolist()
    per_target = []
    for j in range(y_train.shape[1]):
        target = target_names[j % 50] if len(target_names) == 50 else str(j % 50)
        per_target.append(
            {
                "column": j,
                "head": "z" if j < 50 else "raw_mean",
                "target": target,
                "max_abs_weight_diff_vs_active_set": float(
                    np.max(np.abs(calc_weights[j] - target_opt[j]))
                ),
                "objective_gap": target_gap[j],
                "slsqp_weight": calc_weights[j].tolist(),
                "active_set_weight": target_opt[j].tolist(),
            }
        )

    report: dict[str, Any] = {
        "fold": fold,
        "status": "full_saved_predictor"
        if saved_weights is not None and len(families) == len(q1.FAMILY_NAMES)
        else "partial_available_families_only",
        "n_train_beers": int(len(train)),
        "families_included": families,
        "selected_configs": config_ids,
        "target_count": int(y_train.shape[1]),
        "global_covariance": {
            "eigenvalues": eig.tolist(),
            "condition_number": float(np.linalg.cond(cov_global)),
            "condition_after_global_ridge_0_015": float(
                np.linalg.cond(cov_global + 0.015 * np.eye(len(families)))
            ),
            "max_abs_entry": float(np.max(np.abs(cov_global))),
        },
        "global_weights": {
            "slsqp": global_weights.tolist(),
            "active_set": global_opt.tolist(),
            "active_set_support_indices": global_support,
            "max_abs_weight_diff": float(np.max(np.abs(global_weights - global_opt))),
            "objective_slsqp": float(
                global_weights @ cov_global @ global_weights
                + 0.015 * np.sum((global_weights - 1 / len(families)) ** 2)
            ),
            "objective_active_set": global_obj,
            "objective_gap": float(
                global_weights @ cov_global @ global_weights
                + 0.015 * np.sum((global_weights - 1 / len(families)) ** 2)
                - global_obj
            ),
        },
        "target_weights": {
            "max_abs_difference_slsqp_vs_active_set": float(
                np.max(np.abs(calc_weights - target_opt))
            ),
            "objective_gap_max": float(max(target_gap)),
            "objective_gap_median": float(np.median(target_gap)),
            "objective_gap_sum": float(np.sum(target_gap)),
            "target_rows_equal_to_global_vector": int(
                np.sum(np.max(np.abs(calc_weights - global_weights), axis=1) < 1e-10)
            ),
            "simplex_sum_max_abs_error": float(np.max(np.abs(calc_weights.sum(axis=1) - 1))),
            "per_target": per_target,
        },
    }
    if saved_weights is not None:
        report["saved_predictor_weights"] = {
            "shape": list(saved_weights.shape),
            "max_abs_diff_vs_recomputed_slsqp": float(np.max(np.abs(saved_weights - calc_weights))),
            "max_abs_diff_vs_active_set": float(np.max(np.abs(saved_weights - target_opt))),
            "simplex_sum_max_abs_error": float(np.max(np.abs(saved_weights.sum(axis=1) - 1))),
        }
    if len(families) < len(q1.FAMILY_NAMES):
        report["limitation"] = (
            "Incomplete fold cache; reported optimization uses available families only and must not be presented as the final six-family ensemble."
        )
    return report


def main() -> None:
    d = load_data()
    y = np.column_stack([d["y_z"], d["y_raw"]]).astype(float)
    splits = np.load(ARTIFACTS / "splits.npz", allow_pickle=False)
    cache = ARTIFACTS / "q1_cache"
    folds = {}
    for fold in range(3):
        result = _load_fold(fold, y, splits, cache)
        if result is not None:
            folds[f"outer{fold}"] = result
    payload = {
        "audit": "Q1 frozen objective numerical check; original arrays, splits, models, and q1.py were not changed",
        "method": "Enumerated every nonempty support of the simplex and solved the equality-constrained quadratic on each face; selected the feasible minimum. The active-set solution is a numerical reference for the same convex objective, not an alternative model-selection procedure.",
        "regularization": {"global_lambda": 0.015, "target_lambda": 0.15},
        "objective": "global: w'Cov(w)+0.015||w-uniform||^2; each target: w'Cov_j(w)+0.15||w-global||^2",
        "folds": folds,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                k: {
                    "status": v["status"],
                    "families": v["families_included"],
                    "global_gap": v["global_weights"]["objective_gap"],
                    "target_gap_max": v["target_weights"]["objective_gap_max"],
                    "saved_weight_diff": v.get("saved_predictor_weights", {}).get(
                        "max_abs_diff_vs_recomputed_slsqp"
                    ),
                }
                for k, v in folds.items()
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()

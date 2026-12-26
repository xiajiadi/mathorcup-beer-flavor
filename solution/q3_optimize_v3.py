"""Fold-local, signed-module search for Q3 under frozen strict constraints.

The 512 point Sobol block is kept intact. A separate 88-evaluation repair block
uses axis probes and local moves around the least-violating Sobol points. Both
search arms have the same candidate budget and the same hard feasibility rule.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import joblib
import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import qmc
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.covariance import LedoitWolf

import q3
from data import ARTIFACTS, load_data

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "solution" / "optimization_v3" / "q3"
TOL = 1e-8
N_CANDIDATES = 600
N_SOBOL = 512
N_REPAIR = 88
MOVE_FLOOR = 0.01
SEED = 20261028
MODULE_RESOLUTION = 1.0
SOURCE_DIRECTIONS = False
METHODS = ("fold_local_legacy_sparse", "signed_module_sobol_v3")


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _make_modules(xtrain: np.ndarray, names: np.ndarray, seed: int) -> tuple[np.ndarray, list[dict]]:
    """Build signed-correlation communities using training rows only."""
    ranks = pd.DataFrame(xtrain).rank(axis=0, method="average").to_numpy(float)
    corr = np.corrcoef(ranks, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    corr = (corr + corr.T) / 2
    np.fill_diagonal(corr, 0.0)
    graph = nx.Graph()
    graph.add_nodes_from(range(corr.shape[0]))
    ii, jj = np.where(np.triu(np.abs(corr) >= 0.35, 1))
    for i, j in zip(ii, jj):
        graph.add_edge(int(i), int(j), weight=float(abs(corr[i, j])), signed=float(corr[i, j]))
    comms = nx.community.louvain_communities(graph, weight="weight", seed=seed, resolution=MODULE_RESOLUTION)
    comms = [sorted(c) for c in comms if len(c) >= 3]
    comms.sort(key=lambda c: (-len(c), int(c[0])))
    selected = comms[:12]
    labels = np.full(xtrain.shape[1], -1, int)
    rows: list[dict] = []
    for k, members in enumerate(selected):
        labels[members] = k
        for j in members:
            rows.append({"module": f"M{k + 1:02d}", "feature_index": j, "feature": str(names[j]),
                         "module_size": len(members), "mean_abs_within_rho": float(np.mean(np.abs(corr[j, members])))})
    # Features outside stable communities are held fixed in the signed search.
    return labels, rows


def _module_directions(xtrain: np.ndarray, styles: np.ndarray, labels: np.ndarray,
                       scales: np.ndarray, internal: np.ndarray, derived_idx: np.ndarray) -> tuple[np.ndarray, list[int]]:
    src = xtrain[styles == q3.SOURCE_STYLE]
    tgt = xtrain[styles == q3.TARGET_STYLE]
    if len(src) < 2 or len(tgt) < 2:
        raise ValueError("Training fold needs at least two source and target-style beers")
    free = (labels >= 0)
    free[internal] = False
    free[derived_idx] = False
    modules = [k for k in range(labels.max() + 1) if np.sum((labels == k) & free) >= 3]
    dirs = []
    kept = []
    base_delta = np.median(tgt, axis=0) - np.median(src, axis=0)
    for k in modules:
        idx = np.where((labels == k) & free)[0]
        d = np.zeros(xtrain.shape[1], float)
        d[idx] = np.clip(base_delta[idx], -1.5 * scales[idx], 1.5 * scales[idx])
        if np.linalg.norm(d[idx] / scales[idx]) > 1e-8:
            dirs.append(d)
            kept.append(k)
    return (np.asarray(dirs, float), kept) if dirs else (np.zeros((0, xtrain.shape[1])), [])


def _q1_predict(predictor, x: np.ndarray, batch: int = 64) -> tuple[np.ndarray, np.ndarray, bool]:
    means, uppers, aware = [], [], True
    for start in range(0, len(x), batch):
        bundle = q3._prediction_bundle(predictor, x[start:start + batch])
        raw = np.asarray(bundle.get("raw", bundle.get("z")), float)
        _, upper, has = q3._prediction_guard_from_bundle(bundle)
        means.append(raw)
        uppers.append(np.asarray(upper, float))
        aware &= has
    return np.vstack(means), np.vstack(uppers), aware


def _residual_anchored_derived(x: np.ndarray, source: np.ndarray, models: dict) -> np.ndarray:
    out = q3._apply_selected_derived(x, models)
    src = np.asarray(source, float)
    if src.ndim == 1:
        src = np.repeat(src[None, :], len(x), axis=0)
    source_fit = q3._apply_selected_derived(src, models)
    for j in models:
        out[:, j] += src[:, j] - source_fit[:, j]
    return out


def _fit_discriminator(xtrain: np.ndarray, styles: np.ndarray, seed: int):
    use = np.isin(styles, [q3.SOURCE_STYLE, q3.TARGET_STYLE])
    xx = xtrain[use]
    yy = (styles[use] == q3.TARGET_STYLE).astype(int)
    smallest_train = len(xx) - int(np.ceil(len(xx) / 3))
    n_pc = min(20, smallest_train - 1, xx.shape[1])
    pipe = make_pipeline(StandardScaler(), PCA(n_components=n_pc, svd_solver="full"),
                         LogisticRegression(C=0.5, max_iter=2000, random_state=seed))
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    cv_scores = cross_val_score(pipe, xx, yy, cv=cv, scoring="balanced_accuracy", n_jobs=1)
    pipe.fit(xx, yy)
    return pipe, float(np.mean(cv_scores)), float(np.min(cv_scores))


def _w2_gaussian(a: np.ndarray, b: np.ndarray) -> float:
    """Gaussian W2 in fold-local ten-PC space, with Ledoit-Wolf shrinkage."""
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    ca, cb = LedoitWolf().fit(a).covariance_, LedoitWolf().fit(b).covariance_
    def sqrtm(x):
        ev, u = np.linalg.eigh((x + x.T) / 2)
        return (u * np.sqrt(np.maximum(ev, 1e-10))) @ u.T
    s = sqrtm(ca)
    middle = s @ cb @ s
    return float(np.sqrt(np.maximum(np.sum((a.mean(0) - b.mean(0)) ** 2) +
                                  np.trace(ca + cb - 2 * sqrtm(middle)), 0.0)))


def _candidate_legacy(source: np.ndarray, legacy_dirs: np.ndarray, free: np.ndarray,
                      k: int, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    # Match the prior sparse baseline: three full anchors, then one-hot draws
    # every fourth candidate and positive mixtures for the remainder.
    if k < 3:
        weights = np.eye(3)[k]; density = 1.0; step = 1.0
    else:
        weights = np.eye(3)[int(rng.integers(0, 3))] if k % 4 == 0 else rng.dirichlet(np.ones(3))
        density = float(rng.choice([0.10, 0.20, 0.35, 0.50, 0.75, 1.0]))
        step = float(rng.uniform(0.15, 1.0))
    mask = rng.random(int(np.sum(free))) < density
    delta = np.zeros(len(free), float)
    delta[free] = (weights @ legacy_dirs)[free] * step * mask
    return source + delta, {"legacy_weights": json.dumps(weights.tolist()), "mask_density": density,
                            "step_size": step, "sobol_block": "fold_local_legacy"}


def _project(candidates: np.ndarray, source: np.ndarray, source_original: np.ndarray,
             beers: np.ndarray, xtrain: np.ndarray, med: np.ndarray, names: np.ndarray,
             derived: dict, internal: np.ndarray, predictor, targets: np.ndarray,
             target_ref: np.ndarray, target_mu: np.ndarray, target_cov: np.ndarray,
             scales: np.ndarray, discriminator, pca: PCA, source_dist: np.ndarray,
             fold: int, method: str, ids: np.ndarray, metadata: list[dict],
             scope: str = "outer_oof") -> tuple[list[dict], np.ndarray, np.ndarray]:
    n = len(candidates)
    src_rep = np.repeat(np.asarray(source, float)[None, :], n, axis=0)
    orig_rep = np.repeat(source_original[None, :], n, axis=0)
    beer_rep = np.repeat(int(np.asarray(beers).item()), n)
    moved = np.asarray(candidates, float).copy()
    imputation_scope = f"outer_fold_{fold}_train" if scope == "outer_oof" else "full_dataset_median"
    strict, _, _ = q3._constrain_transfer(src_rep, moved, names, q3._threshold_info(names), beer_rep,
                                         marginal_x=xtrain, source_original=orig_rep,
                                         imputation_median=med, imputation_scope=imputation_scope)
    final = _residual_anchored_derived(strict, source, derived)
    final[:, internal] = src_rep[:, internal]
    # Derived reconstruction can reintroduce a defect increase; enforce each
    # named chemical rule once more on the final released spectrum.
    chem_v = np.zeros(n, int)
    for feature in q3.DEFECTS:
        j = q3._find_feature(names, feature)
        if j is not None:
            chem_v += (final[:, j] > src_rep[:, j] + TOL).astype(int)
    raw, upper, interval = _q1_predict(predictor, final)
    source_raw, source_upper, source_interval = _q1_predict(predictor, source[None, :])
    raw_delta = raw[:, ids] - source_raw[0, ids]
    upper_delta = upper[:, ids] - source_upper[0, ids]
    raw_pos = np.maximum(raw_delta, 0.0)
    upper_pos = np.maximum(upper_delta, 0.0)
    raw_v = raw_delta > TOL
    upper_v = upper_delta > TOL
    union_count = np.sum(raw_v | upper_v, axis=1)
    movement = np.mean(np.abs(final - src_rep) / scales, axis=1)
    fixed_change = np.max(np.abs(final[:, internal] - src_rep[:, internal]), axis=1) if len(internal) else np.zeros(n)
    transfer_idx = np.asarray([j for j in range(len(names)) if j not in set(internal.tolist())], int)
    z = q3._empirical_to_gaussian(final[:, transfer_idx], target_ref)
    distance = q3._latent_target_distance(z, target_mu, target_cov)
    gain = source_dist - distance
    prob = discriminator.predict_proba(np.vstack([source, final]))[:, 1]
    src_prob = float(prob[0])
    after_prob = prob[1:]
    strict_ok = ((union_count == 0) & (chem_v == 0) & (fixed_change <= TOL) &
                 (gain > TOL) & (movement >= MOVE_FLOOR))
    rows = []
    for i in range(n):
        row = {"scope": scope, "fold": fold, "method": method, "beer": int(np.asarray(beers).item()),
               "candidate_id": int(metadata[i].get("candidate_id", i)),
               "evaluation_order": int(metadata[i].get("evaluation_order", i)),
               "coefficients_json": metadata[i].get("coefficients_json", "{}"),
               "metadata_json": json.dumps(metadata[i], ensure_ascii=False, sort_keys=True),
               "strict_feasible": bool(strict_ok[i]), "chemical_pass": bool(chem_v[i] == 0),
               "chemical_violation_count": int(chem_v[i]), "raw_mean_violation_count": int(raw_v[i].sum()),
               "upper_guard_violation_count": int(upper_v[i].sum()),
               "max_sensory_violation": float(max(raw_pos[i].max(initial=0), upper_pos[i].max(initial=0))),
               "positive_sensory_excess": float(raw_pos[i].sum() + upper_pos[i].sum()),
               "internal_standard_max_abs_change": float(fixed_change[i]),
               "movement_mean_abs_training_scale": float(movement[i]),
               "source_target_mahalanobis": float(source_dist),
               "candidate_target_mahalanobis": float(distance[i]),
               "target_distance_reduction": float(gain[i]),
               "discriminator_p_source": src_prob, "discriminator_p_after": float(after_prob[i]),
               "q1_interval_aware": bool(interval and source_interval),
               "q1_proxy_only": True}
        for k, target_idx in enumerate(ids):
            row[f"raw_delta_{targets[target_idx]}"] = float(raw_delta[i, k])
            row[f"upper_delta_{targets[target_idx]}"] = float(upper_delta[i, k])
        rows.append(row)
    return rows, final, raw


def _rank_violation(row: dict) -> tuple:
    return (not row["strict_feasible"], row["raw_mean_violation_count"] + row["upper_guard_violation_count"],
            row["chemical_violation_count"], row["max_sensory_violation"], row["positive_sensory_excess"],
            -row["target_distance_reduction"], -row["movement_mean_abs_training_scale"], row["candidate_id"])


def _lp_repair_coefficients(first_rows: list[dict], n_modules: int, n_out: int = 32):
    """Local linear response proposal only; every proposal is later re-evaluated by frozen Q1."""
    if n_modules < 1:
        return []
    from scipy.optimize import linprog
    from sklearn.linear_model import Ridge

    coeff = np.asarray([json.loads(r["coefficients_json"]) for r in first_rows], float)
    if coeff.shape[1] != n_modules or len(coeff) < 5 * n_modules:
        return []
    sensory = [c for c in first_rows[0] if c.startswith("raw_delta_") or c.startswith("upper_delta_")]
    sensory = sorted(sensory)
    y = np.column_stack([[float(r[c]) for r in first_rows] for c in sensory])
    gain = np.asarray([r["target_distance_reduction"] for r in first_rows], float)
    xdist = np.asarray([r["candidate_target_mahalanobis"] for r in first_rows], float)
    response = Ridge(alpha=1.0).fit(coeff, y)
    distance = Ridge(alpha=1.0).fit(coeff, xdist)
    gains = Ridge(alpha=1.0).fit(coeff, gain)
    proposals=[]
    # Vary risk slack and minimum distance gain across a bounded grid. These are
    # exploratory adaptive proposals; their scores never substitute for Q1.
    for slack in [0.0, 0.005, 0.01, 0.02]:
        for gain_floor in [0.002, 0.01, 0.03, 0.06, 0.10, 0.15, 0.22, 0.30]:
            A=np.vstack([response.coef_, -gains.coef_[None,:]])
            b=np.r_[np.full(response.coef_.shape[0], -slack)-response.intercept_,
                    gains.intercept_-gain_floor]
            res=linprog(distance.coef_,A_ub=A,b_ub=b,bounds=[(-1,1)]*n_modules,method="highs")
            if res.success:
                a=np.asarray(res.x,float)
                if not any(np.max(np.abs(a-z))<1e-4 for z in proposals): proposals.append(a)
            if len(proposals)>=n_out: return proposals[:n_out]
    return proposals[:n_out]


def _construct_fold(tr: np.ndarray, te: np.ndarray, fold: int, d: dict, predictor, seed: int,
                    candidates_per_source: int, candidate_rows: list, endpoint_rows: list,
                    module_rows: list, coefficient_rows: list, spectra_batches: list,
                    diagnostics: dict) -> None:
    X, styles, beers = d["X_raw"], d["styles"].astype(str), d["beers"]
    names, targets = d["feature_names"].astype(str), d["target_names"].astype(str)
    xtrain, med = q3._fit_imputer(X[tr]); xtest = np.where(np.isfinite(X[te]), X[te], med)
    train_styles = styles[tr]
    src_train, tgt_train = train_styles == q3.SOURCE_STYLE, train_styles == q3.TARGET_STYLE
    internal = np.asarray(q3._role_indices(names, "internal_standard"), int)
    transfer = np.asarray([j for j in range(len(names)) if j not in set(internal)], int)
    xref = xtrain[:, transfer]
    zref = q3._empirical_to_gaussian(xref, xref)
    _, target_params = q3._gaussian_ot_anchor(zref[src_train], zref[tgt_train], zref, q3.OUTER_TRANSFER_KAPPA)
    mu, cov = target_params["mu_target"], target_params["cov_target"]
    scales = q3._training_scale(xtrain)
    labels, mrows = _make_modules(xtrain, names, seed + fold)
    _, all_derived = q3._derived_spec(names)
    if fold < 0:
        derived = joblib.load(ARTIFACTS / "q3_derived_models.joblib")
        scope = "full_data_exploratory"
    else:
        selection = pd.read_csv(ARTIFACTS / "q3_migration_outer_derived_selection.csv")
        sf = selection[(selection.outer_fold == fold) & selection.selected_for_reconstruction]
        derived_choice = dict(zip(sf.feature.astype(str), sf.selected_model.astype(str)))
        derived = q3._fit_selected_derived(xtrain, names, sorted(set(all_derived + internal.tolist())), derived_choice)
        scope = "outer_oof"
    derived_idx = np.asarray(list(derived.keys()), int)
    dirs, kept_modules = _module_directions(xtrain, train_styles, labels, scales, internal, derived_idx)
    module_label_to_rank = {old: new for new, old in enumerate(kept_modules)}
    for rr in mrows:
        rr.update({"fold": fold, "module_index": module_label_to_rank.get(int(rr["module"][1:]) - 1, -1)})
        module_rows.append(rr)
    # Fold-local Gaussian OT and sparse-OT anchors; no full-data Q3 proposal table is used.
    source_train_z = zref[src_train]
    _, ot_params = q3._gaussian_ot_anchor(source_train_z, zref[tgt_train], zref, q3.OUTER_TRANSFER_KAPPA)
    free = np.ones(len(names), bool); free[internal] = False; free[derived_idx] = False
    key_fold = fold + 1
    disc, disc_cv_mean, disc_cv_min = _fit_discriminator(xtrain, train_styles, seed + 31 * key_fold)
    # OOF trust diagnostic evaluates the discriminator on the held-out beers.
    test_src = np.where(styles[te] == q3.SOURCE_STYLE)[0]
    test_src_global = te[test_src]
    source_rows = []
    sensory_ids = np.asarray([j for j,n in enumerate(targets) if n.lower() in {v.lower() for v in q3.SENSORY_DEFECTS}], int)
    if len(sensory_ids) != 5: raise ValueError("Exactly five risk proxy targets are required")
    # Use one fold-local scaler consistently for PCA and cohort W2 diagnostics.
    from sklearn.preprocessing import StandardScaler as _Scaler
    pca_scaler = _Scaler().fit(xtrain[:, transfer]); pca_input = pca_scaler.transform(xtrain[:, transfer])
    pca10 = PCA(n_components=min(10, pca_input.shape[1]), svd_solver="full", random_state=seed + fold).fit(pca_input)
    z_style = pca10.transform(pca_input)
    train_trip = z_style[tgt_train]
    if PILOT:
        test_src_global = test_src_global[:1]
    for source_position, gi in enumerate(test_src_global):
        source = xtest[np.where(te == gi)[0][0]].copy()
        source_original = X[gi].copy(); beer = int(beers[gi])
        source_z = q3._empirical_to_gaussian(source[transfer][None, :], xref)[0]
        src_dist = float(q3._latent_target_distance(source_z[None,:], mu, cov)[0])
        z_ot = ot_params["mu_target"] + (source_z[None,:] - ot_params["mu_source"]) @ ot_params["transport"].T
        z_sparse = q3._sparse_latent_optimize(source_z[None,:], z_ot, cov, l1=q3.TRANSFER_L1,
                                              target_weight=q3.TRANSFER_TARGET_WEIGHT,
                                              iterations=q3.TRANSFER_ITERATIONS)[0]
        raw_ot = source.copy(); raw_ot[transfer] = q3._gaussian_to_empirical(z_ot, xref)[0]
        raw_sparse = source.copy(); raw_sparse[transfer] = q3._gaussian_to_empirical(z_sparse, xref)[0]
        raw_mean = q3._sparse_mean_transfer(source[None,:], xtrain[tgt_train])[0]
        raw_mean[internal] = source[internal]
        legacy_dirs = np.asarray([raw_ot-source, raw_sparse-source, raw_mean-source])
        source_rows.append((source_position, gi, beer, source, source_original, src_dist, legacy_dirs))
    endpoint_start = len(endpoint_rows)
    for source_position, gi, beer, source, source_original, src_dist, legacy_dirs in source_rows:
        source_endpoint_start = len(endpoint_rows)
        source_dirs = dirs.copy()
        if SOURCE_DIRECTIONS:
            # Each held-out source gets its own fold-trained Monge OT anchor.
            # Partition that displacement by training-only modules; retain
            # signed coefficients, bounded training scale, and fixed roles.
            source_dirs = np.zeros_like(dirs)
            for k, lab in enumerate(kept_modules):
                mask = (labels == lab) & free
                source_dirs[k, mask] = np.clip(legacy_dirs[0, mask], -1.5 * scales[mask], 1.5 * scales[mask])
        source_seed = (seed + key_fold * 10000 + beer) % (2**32 - 1)
        rng = np.random.default_rng(source_seed)
        u = qmc.Sobol(d=max(len(kept_modules), 1), scramble=True, seed=source_seed).random_base2(9)
        coeff = 2 * u - 1
        # The three zero and signed axes are reserved for the local-repair budget.
        gen = []
        gen_meta = []
        for k in range(N_SOBOL):
            delta = coeff[k, :len(kept_modules)] @ source_dirs if len(kept_modules) else np.zeros(len(names))
            delta[~free] = 0
            gen.append(source + delta)
            gen_meta.append({"candidate_id": k, "evaluation_order": k, "coefficients_json": json.dumps(coeff[k,:len(kept_modules)].tolist()),
                             "coefficients": coeff[k,:len(kept_modules)].tolist(), "sobol_block": "balanced_scrambled_2^9"})
        # Evaluate initial block then rank; local repair targets the eight closest
        # candidates to the exact feasible set using only actual constraint margins.
        for method in METHODS:
            if method == METHODS[0]:
                legacy_candidates=[]; legacy_meta=[]
                for k in range(candidates_per_source):
                    cand, meta = _candidate_legacy(source, legacy_dirs, free, k, rng)
                    legacy_candidates.append(cand); legacy_meta.append({**meta,"candidate_id":k,"evaluation_order":k,"coefficients_json":meta["legacy_weights"]})
                # Legacy arm is evaluated as an independent equal-budget baseline.
                base_rows, base_final, base_raw = _project(np.asarray(legacy_candidates),source,source_original,np.asarray([beer]),
                    xtrain,med,names,derived,internal,predictor,targets,xref,mu,cov,scales,disc,pca10,src_dist,fold,method,sensory_ids,legacy_meta,scope)
                candidate_rows.extend(base_rows); spectra_batches.append(base_final)
                feasible=[i for i,r in enumerate(base_rows) if r["strict_feasible"]]
                best=min(feasible,key=lambda i:(base_rows[i]["candidate_target_mahalanobis"],-base_rows[i]["movement_mean_abs_training_scale"],base_rows[i]["candidate_id"])) if feasible else None
                selected = base_final[best] if best is not None else source.copy()
                _endpoint(endpoint_rows,scope=scope,fold=fold,beer=beer,method=method,source=source,selected=selected,
                          selected_row=base_rows[best] if best is not None else None, predictor=predictor,targets=targets,internal=internal,
                          names=names,xtrain=xtrain,transfer=transfer,scaler=pca_scaler,pca=pca10,trip=train_trip,disc=disc,disc_cv=(disc_cv_mean,disc_cv_min),
                          candidate_rows=base_rows)
                continue
            # V3 signed module Sobol block and exactly 88 subsequent evaluations.
            first_meta=gen_meta.copy()
            first_rows, first_final, first_raw = _project(np.asarray(gen),source,source_original,np.asarray([beer]),xtrain,med,names,
                derived,internal,predictor,targets,xref,mu,cov,scales,disc,pca10,src_dist,fold,method,sensory_ids,first_meta,scope)
            candidate_rows.extend(first_rows); spectra_batches.append(first_final)
            rank_ix=sorted(range(len(first_rows)),key=lambda i:_rank_violation(first_rows[i]))[:8]
            local_coeff=[]; local_meta=[]
            axis=np.zeros(len(kept_modules))
            probes=[]
            for j in range(len(kept_modules)):
                for sign in (-1,1):
                    v=axis.copy();v[j]=sign*.25;probes.append(v)
            # 24 slots are deterministic module-axis probes; 32 use a local
            # low-discrepancy neighborhood; 32 use fold-local linearized LP
            # proposals to locate the feasible cone. All undergo exact checks.
            for v in probes[:24]: local_coeff.append(v);local_meta.append({"repair_type":"signed_axis","seed_candidate":-1})
            repair_sobol=qmc.Sobol(d=max(len(kept_modules),1),scramble=True,seed=(seed+key_fold*99991+beer)%(2**32-1)).random_base2(6)
            for h in range(32):
                baseix=rank_ix[h%len(rank_ix)];base=coeff[baseix,:len(kept_modules)]
                radius=.24*(.88**(h//8))
                perturb=(2*repair_sobol[h,:len(kept_modules)]-1)*radius
                local_coeff.append(np.clip(base+perturb,-1,1))
                local_meta.append({"repair_type":"local_sobol", "seed_candidate":int(baseix),"radius":float(radius)})
            lp_coeff=_lp_repair_coefficients(first_rows,len(kept_modules),32)
            for h,a in enumerate(lp_coeff):
                local_coeff.append(a);local_meta.append({"repair_type":"ridge_lp_surrogate", "surrogate_only":True,"lp_candidate":h})
            # Exactly 88 repair evaluations; supplement absent LP proposals with
            # local moves while retaining the fixed budget.
            local_coeff=np.asarray(local_coeff[:N_REPAIR],float)
            if len(local_coeff)<N_REPAIR:
                while len(local_coeff)<N_REPAIR:
                    h=len(local_coeff);baseix=rank_ix[h%len(rank_ix)];base=coeff[baseix,:len(kept_modules)]
                    local_coeff=np.vstack([local_coeff,np.clip(base+(rng.random(len(kept_modules))*2-1)*.1,-1,1)])
                    local_meta.append({"repair_type":"local_fill","seed_candidate":int(baseix),"radius":.1})
            repairs=[]
            for c in local_coeff:
                delta=c@source_dirs if len(kept_modules) else np.zeros(len(names));delta[~free]=0;repairs.append(source+delta)
            repair_meta=[]
            for h, m in enumerate(local_meta[:N_REPAIR]):
                c=local_coeff[h]
                repair_meta.append({"candidate_id":N_SOBOL+h,"evaluation_order":N_SOBOL+h,
                                    "coefficients_json":json.dumps(c.tolist()),"coefficients":c.tolist(),
                                    "sobol_block":"feasibility_first_repair",**m})
            repair_rows,repair_final,repair_raw=_project(np.asarray(repairs),source,source_original,np.asarray([beer]),xtrain,med,names,
                derived,internal,predictor,targets,xref,mu,cov,scales,disc,pca10,src_dist,fold,method,sensory_ids,repair_meta,scope)
            candidate_rows.extend(repair_rows); spectra_batches.append(repair_final)
            allrows=first_rows+repair_rows; allfinal=np.vstack([first_final,repair_final])
            feasible=[i for i,r in enumerate(allrows) if r["strict_feasible"]]
            best=min(feasible,key=lambda i:(allrows[i]["candidate_target_mahalanobis"],-allrows[i]["movement_mean_abs_training_scale"],allrows[i]["candidate_id"])) if feasible else None
            selected=allfinal[best] if best is not None else source.copy()
            _endpoint(endpoint_rows,scope=scope,fold=fold,beer=beer,method=method,source=source,selected=selected,
                      selected_row=allrows[best] if best is not None else None,predictor=predictor,targets=targets,internal=internal,
                      names=names,xtrain=xtrain,transfer=transfer,scaler=pca_scaler,pca=pca10,trip=train_trip,disc=disc,disc_cv=(disc_cv_mean,disc_cv_min),
                      candidate_rows=allrows)
            for k, val in enumerate(kept_modules):
                for fi in np.where(labels==val)[0]:
                    coefficient_rows.append({"scope":scope,"fold":fold,"beer":beer,"method":method,
                        "module":f"M{k+1:02d}","feature":str(names[fi]),"direction_raw":float(source_dirs[k,fi]),
                        "selected_coefficient":0.0 if best is None else float(allrows[best]["coefficients_json"] and json.loads(allrows[best]["coefficients_json"])[k])})
        for endpoint in endpoint_rows[source_endpoint_start:]:
            endpoint["source_row_index"] = int(gi)
            endpoint["source_seed"] = int(source_seed)
            endpoint["source_missing_features_json"] = json.dumps([str(names[j]) for j in np.where(~np.isfinite(source_original))[0]], ensure_ascii=False)
            for defect in q3.DEFECTS:
                j = q3._find_feature(names, defect)
                endpoint[f"source_missing_{defect}"] = bool(j is not None and not np.isfinite(source_original[j]))
    # Held-out cohort W2 is descriptive only; it does not enter candidate selection.
    for method in METHODS:
        cohort = [r for r in endpoint_rows[endpoint_start:] if r["method"] == method]
        if len(cohort) >= 2:
            before = np.asarray([[r[f"source_{n}"] for n in names] for r in cohort])[:, transfer]
            after = np.asarray([[r[str(n)] for n in names] for r in cohort])[:, transfer]
            wb = _w2_gaussian(pca10.transform(pca_scaler.transform(before)), train_trip)
            wa = _w2_gaussian(pca10.transform(pca_scaler.transform(after)), train_trip)
            for r in cohort:
                r["gaussian_w2_source_to_target_pc10"] = wb
                r["gaussian_w2_after_to_target_pc10"] = wa
    diagnostics.setdefault("folds",[]).append({"scope":scope,"train_indices":tr.tolist(),"test_indices":te.tolist(),"fold":fold,"n_train":len(tr),"n_test_source":len(source_rows),
            "disc_cv_balanced_accuracy_mean":disc_cv_mean,"disc_cv_balanced_accuracy_min":disc_cv_min,
            "module_count":len(kept_modules),"predictor":("q1_predictor.joblib" if fold < 0 else f"q1_outer{fold}.joblib")})


def _endpoint(rows,scope,fold,beer,method,source,selected,selected_row,predictor,targets,internal,names,xtrain,transfer,scaler,pca,trip,disc,disc_cv,candidate_rows):
    a, au, ai = _q1_predict(predictor, source[None,:]); b, bu, bi = _q1_predict(predictor, selected[None,:])
    scales=q3._training_scale(xtrain);move=float(np.mean(np.abs(selected-source)/scales))
    defects=[j for j,t in enumerate(targets) if t.lower() in {z.lower() for z in q3.SENSORY_DEFECTS}]
    maxv=max(float(np.maximum(b[0,defects]-a[0,defects],0).max(initial=0)),float(np.maximum(bu[0,defects]-au[0,defects],0).max(initial=0)))
    tr_dist=float(selected_row["source_target_mahalanobis"]) if selected_row else float(candidate_rows[0]["source_target_mahalanobis"])
    ca_dist=float(selected_row["candidate_target_mahalanobis"]) if selected_row else tr_dist
    trans = q3._empirical_to_gaussian(selected[transfer][None,:],xtrain[:,transfer])[0]
    xp=pca.transform(scaler.transform(np.vstack([source[transfer],selected[transfer]])))
    prob=disc.predict_proba(np.vstack([source,selected]))[:,1]
    row={"scope":scope,"fold":fold,"beer":beer,"method":method,"selected_candidate_id":selected_row["candidate_id"] if selected_row else -1,
         "status":"strict_nonzero_feasible" if selected_row else "source_retained_no_strict_feasible_candidate",
         "strict_nonzero":bool(selected_row is not None),"distance_before":tr_dist,"distance_after":ca_dist,
         "distance_gain":tr_dist-ca_dist,"movement_mean_abs_training_scale":move,"n_changed_features":int(np.sum(np.abs(selected-source)>1e-10),),
         "max_sensory_violation":maxv,"discriminator_p_source":float(prob[0]),"discriminator_p_after":float(prob[1]),
         "discriminator_cv_balanced_accuracy_mean":disc_cv[0],"discriminator_cv_balanced_accuracy_min":disc_cv[1],
         "gaussian_w2_source_to_target_pc10":np.nan,
         "interval_aware":bool(ai and bi),"q1_proxy_only":True}
    row.update({str(n):float(v) for n,v in zip(names, selected)})
    row.update({f"source_{n}":float(v) for n,v in zip(names, source)})
    for j,n in enumerate(targets):
        row[f"source_raw_{n}"]=float(a[0,j]);row[f"after_raw_{n}"]=float(b[0,j]);row[f"source_upper_{n}"]=float(au[0,j]);row[f"after_upper_{n}"]=float(bu[0,j])
    rows.append(row)


PILOT = False

def run(candidates_per_source=N_CANDIDATES, seed=SEED, full_data=False):
    if candidates_per_source != 600: raise ValueError("Both arms require exactly 600 candidates")
    OUT.mkdir(parents=True,exist_ok=True); started=time.perf_counter()
    (OUT/"progress.json").write_text(json.dumps({"status":"running","phase":"initializing","pilot":PILOT,"full_data":full_data,"seed":seed},indent=2),"utf-8")
    d=load_data(); X=np.asarray(d["X_raw"],float); styles=np.asarray(d["styles"]).astype(str); beers=np.asarray(d["beers"]);names=np.asarray(d["feature_names"]).astype(str)
    # Full data is an exploratory endpoint; OOF remains the generalization evidence.
    pairs=[]
    splits=np.load(ARTIFACTS/"splits.npz")
    for fold in range(3): pairs.append((splits[f"train_{fold}"],splits[f"test_{fold}"]))
    candidate_rows=[]; endpoint_rows=[];module_rows=[];coeff_rows=[];spectra_batches=[];diagnostics={"seed":seed,"module_resolution":MODULE_RESOLUTION,"source_directions":SOURCE_DIRECTIONS,"budget_per_source_method":candidates_per_source}
    for fold,(tr,te) in enumerate(pairs):
        predictor=joblib.load(ARTIFACTS/f"q1_outer{fold}.joblib")
        _construct_fold(tr,te,fold,d,predictor,seed,candidates_per_source,candidate_rows,endpoint_rows,module_rows,coeff_rows,spectra_batches,diagnostics)
        if len(endpoint_rows):
            pd.DataFrame(endpoint_rows).to_csv(OUT/"q3v3_endpoints_partial.csv",index=False)
            pd.DataFrame(candidate_rows).to_csv(OUT/"q3v3_candidates_partial.csv",index=False)
            (OUT/"progress.json").write_text(json.dumps({"status":"running","finished_fold":fold,"candidate_rows":len(candidate_rows)},indent=2),"utf-8")
    if full_data:
        predictor=joblib.load(ARTIFACTS/"q1_predictor.joblib")
        ix=np.arange(len(X))
        _construct_fold(ix,ix,-1,d,predictor,seed,candidates_per_source,candidate_rows,endpoint_rows,module_rows,coeff_rows,spectra_batches,diagnostics)
    cand=pd.DataFrame(candidate_rows); ends=pd.DataFrame(endpoint_rows)
    cand.to_csv(OUT/"q3v3_candidates.csv",index=False);ends.to_csv(OUT/"q3v3_endpoints.csv",index=False);pd.DataFrame(module_rows).to_csv(OUT/"q3v3_modules.csv",index=False);pd.DataFrame(coeff_rows).to_csv(OUT/"q3v3_coefficients.csv",index=False)
    spectra=np.vstack(spectra_batches) if spectra_batches else np.empty((0,len(names)))
    if len(spectra)!=len(cand): raise RuntimeError(f"candidate spectra mismatch {len(spectra)} != {len(cand)}")
    np.savez_compressed(OUT/"q3v3_candidate_spectra.npz",candidate_spectra=spectra,feature_names=names,
                        candidate_row=np.arange(len(spectra),dtype=np.int32))
    summ=(cand.groupby(["scope","fold","method"],as_index=False).agg(n_candidates=("candidate_id","size"),n_beers=("beer","nunique"),
        n_strict=("strict_feasible","sum"),mean_distance_gain=("target_distance_reduction","mean"),mean_max_sensory_violation=("max_sensory_violation","mean")))
    es=ends.groupby(["scope","method"],as_index=False).agg(n_source_beers=("beer","nunique"),n_strict_nonzero=("strict_nonzero","sum"),
        strict_nonzero_rate=("strict_nonzero","mean"),mean_distance_gain=("distance_gain","mean"),mean_movement=("movement_mean_abs_training_scale","mean"),disc_cv_balanced_accuracy=("discriminator_cv_balanced_accuracy_mean","mean"))
    summ.to_csv(OUT/"q3v3_summary_by_fold.csv",index=False);es.to_csv(OUT/"q3v3_summary.csv",index=False)
    metadata={**diagnostics,"status":"complete","n_candidates":len(cand),"n_endpoints":len(ends),"elapsed_seconds":time.perf_counter()-started,
      "sobol_design":"The 512-point scrambled 2^9 design is retained intact; the later 88 evaluations include signed axes and feasibility-ranked local moves.",
      "strict_success":"mean & upper increases for five Q1 defect proxies <=1e-8; four named chemical fields <=1e-8 after final derived reconstruction; internal standards unchanged <=1e-8; Gaussian target Mahalanobis reduction >1e-8; mean abs movement / training IQR >=0.01.",
      "limitation":"Q1 outputs are model proxies, not blind sensory testing; source missing defect values are bounded only against the training-median imputed reference."}
    metadata["source_hashes"]={"q3_py":_sha(ROOT/"solution/q3.py"),"q1_model0":_sha(ARTIFACTS/"q1_outer0.joblib"),"splits":_sha(ARTIFACTS/"splits.npz")}
    (OUT/"metadata.json").write_text(json.dumps(metadata,ensure_ascii=False,indent=2),"utf-8")
    (OUT/"progress.json").write_text(json.dumps({"status":"complete","elapsed_seconds":metadata["elapsed_seconds"]},indent=2),"utf-8")
    print(json.dumps({"status":"complete","out":str(OUT),"candidate_rows":len(cand),"endpoints":len(ends),"elapsed_s":metadata["elapsed_seconds"]},ensure_ascii=False,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--candidates",type=int,default=N_CANDIDATES);p.add_argument("--seed",type=int,default=SEED);p.add_argument("--full-data",action="store_true");p.add_argument("--pilot",action="store_true");p.add_argument("--out-dir",type=Path);p.add_argument("--module-resolution",type=float,default=1.0);p.add_argument("--source-directions",action="store_true");a=p.parse_args();PILOT=a.pilot;MODULE_RESOLUTION=a.module_resolution;SOURCE_DIRECTIONS=a.source_directions;METHODS=(METHODS[0],"source_module_lp_exploratory") if SOURCE_DIRECTIONS else METHODS;OUT=a.out_dir.resolve() if a.out_dir else OUT;run(a.candidates,a.seed,a.full_data)


"""Two independent synthetic teaching examples. Uses no competition inputs."""

import json
from pathlib import Path
import time

import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def sample(seed):
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(12), 12)
    n = len(groups)
    factors = rng.normal(size=(n, 5))
    batch = rng.normal(0, 2.0, 12)
    batch_one_hot = np.eye(12)[groups]
    x = np.column_stack((factors @ rng.normal(size=(5, 145)) + rng.normal(0, .65, (n, 145)), batch_one_hot))
    y = factors @ rng.normal(size=(5, 6)) + batch[groups, None] * np.array([1, 1.2, -.8, .5, -1, .8])
    y += rng.normal(0, .45, y.shape)
    x[:, :145][rng.random((n, 145)) < .06] = np.nan
    return x, y, groups


def grouped_example(seed):
    x, y, groups = sample(seed)
    models = {
        'ridge': (make_pipeline(SimpleImputer(), StandardScaler(), Ridge()), {'ridge__alpha': [1, 10, 100]}),
        'pls2': (make_pipeline(SimpleImputer(), StandardScaler(), PLSRegression(scale=False)), {'plsregression__n_components': [2, 4, 8]}),
    }
    results = {}
    for protocol in ('random_rows', 'held_out_batches'):
        grouped = protocol == 'held_out_batches'
        outer = GroupKFold(4) if grouped else KFold(4, shuffle=True, random_state=seed)
        inner = GroupKFold(3) if grouped else KFold(3, shuffle=True, random_state=seed + 1)
        predictions = {name: np.empty_like(y) for name in ('mean', *models)}
        seen_batches = []
        for train, test in outer.split(x, y, groups):
            seen_batches.append(len(set(groups[train]) & set(groups[test])))
            predictions['mean'][test] = y[train].mean(axis=0)
            for name, (model, grid) in models.items():
                search = GridSearchCV(model, grid, cv=inner, scoring='neg_mean_absolute_error', error_score='raise')
                search.fit(x[train], y[train], **({'groups': groups[train]} if grouped else {}))
                predictions[name][test] = search.predict(x[test])
        results[protocol] = {'shared_batches_per_fold': seen_batches,
                             'scores': {name: {'macro_r2': float(r2_score(y, pred)), 'macro_mae': float(mean_absolute_error(y, pred))}
                                        for name, pred in predictions.items()}}
    return results


def design_example(seed):
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(-1, 1, 40))

    def oracle(value):
        return 1.0 - (value - .55) ** 2

    y = oracle(x) + rng.normal(0, .10, len(x))
    # Deliberately misspecify the proxy to expose an extrapolation failure.
    model = Ridge(alpha=.1).fit(x[:, None], y)
    candidates = np.linspace(-3, 3, 601)
    score = model.predict(candidates[:, None])
    supported = (candidates >= x.min()) & (candidates <= x.max())
    result = {}
    for name, mask in [('unbounded_by_data', np.ones_like(supported)), ('observed_range', supported)]:
        index = np.argmax(np.where(mask, score, -np.inf))
        result[name] = {'x': float(candidates[index]), 'proxy': float(score[index]), 'oracle': float(oracle(candidates[index]))}
    return result


if __name__ == '__main__':
    start = time.perf_counter()
    seeds = [1701, 1702, 1703]
    with threadpool_limits(limits=2):
        result = {str(seed): {'grouped_prediction': grouped_example(seed), 'offline_design': design_example(seed)} for seed in seeds}
    path = Path(__file__).with_name('TEACHING_RESULTS.json')
    path.write_text(json.dumps({'seeds': seeds, 'seconds': time.perf_counter() - start, 'results': result}, indent=2), encoding='utf-8')

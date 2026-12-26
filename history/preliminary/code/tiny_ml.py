"""
tiny_ml.py —— 只用 numpy 的最小机器学习工具包
==============================================

为什么要有这个文件
------------------
这台机器的 Python 里 **没有 scikit-learn / scipy**（我实测过，而且当前网络装不上）。
但你不能因为装不上库就停下。这个文件用 numpy 把最关键的四件事实现了一遍：

    1. 交叉验证切分      kfold()
    2. 岭回归（多输出）  ridge_fit_predict()
    3. 评价指标          r2 / rmse / spearman / acc_within_1()
    4. 0-6 分级映射      grade_minmax() / grade_rank()

等你换到有 sklearn 的电脑上，这些函数可以整体替换成 `sklearn.linear_model.Ridge`
和 `sklearn.metrics`，**数学上是同一件事**。

⚠️ 这个文件是"工具"，不是"答案"。用它跑出什么、怎么解释，才是评分的地方。
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------- 切分
def kfold(n: int, k: int = 5, seed: int = 42):
    """把 n 个样本切成 k 折，返回 [(训练下标, 测试下标), ...]。

    固定 seed 才能复现——论文里必须写明随机种子。
    """
    idx = np.arange(n)
    rng = np.random.default_rng(seed)
    rng.shuffle(idx)
    folds = np.array_split(idx, k)
    out = []
    for i in range(k):
        test = np.sort(folds[i])
        train = np.sort(np.concatenate([folds[j] for j in range(k) if j != i]))
        out.append((train, test))
    return out


# ---------------------------------------------------------------- 标准化
def standardize(train: np.ndarray, *others: np.ndarray):
    """用**训练集**的均值/标准差做 z 标准化，再应用到 others。

    必须用训练集的统计量，否则就是数据泄漏（见第二讲 1.3）。
    """
    mu = np.nanmean(train, axis=0)
    sd = np.nanstd(train, axis=0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return [(train - mu) / sd] + [(o - mu) / sd for o in others]


# ---------------------------------------------------------------- 岭回归
def ridge_fit_predict(Xtr, Ytr, Xte, alpha: float = 1.0):
    """多输出岭回归（闭式解），带截距。

    min_B  ||Y - X B||² + alpha * ||B||²
    解：   B = (X'X + alpha I)^-1 X'Y      （样本少时用对偶式，更快更稳）

    为什么叫"岭"：alpha 就是在特征方向上加一条"山脊"，压制系数过大。
    alpha=0 就退化成普通最小二乘——那正是论文里 R²=-4.13 的元凶。
    """
    Xtr = np.asarray(Xtr, float)
    Ytr = np.asarray(Ytr, float)
    Xte = np.asarray(Xte, float)

    # 用训练集均值中心化（截距单独处理）
    xm = Xtr.mean(axis=0)
    ym = Ytr.mean(axis=0)
    Xc = Xtr - xm
    Yc = Ytr - ym
    Xt = Xte - xm

    n, p = Xc.shape
    if n < p:  # 对偶式：先解 n×n，数值更稳
        K = Xc @ Xc.T + alpha * np.eye(n)
        B = Xc.T @ np.linalg.solve(K, Yc)
    else:      # 原式：解 p×p
        G = Xc.T @ Xc + alpha * np.eye(p)
        B = np.linalg.solve(G, Xc.T @ Yc)

    return Xt @ B + ym


# ---------------------------------------------------------------- 指标
def _mask(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    return np.isfinite(a) & np.isfinite(b)


def r2(y_true, y_pred) -> float:
    """R² = 1 - SS_res / SS_tot。为负表示"不如直接猜平均值"。"""
    m = _mask(y_true, y_pred)
    y, p = np.asarray(y_true, float)[m], np.asarray(y_pred, float)[m]
    if len(y) < 3:
        return np.nan
    ss_res = np.sum((y - p) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else np.nan


def rmse(y_true, y_pred) -> float:
    m = _mask(y_true, y_pred)
    y, p = np.asarray(y_true, float)[m], np.asarray(y_pred, float)[m]
    return float(np.sqrt(np.mean((y - p) ** 2))) if len(y) else np.nan


def avg_rank(a: np.ndarray) -> np.ndarray:
    """平均秩（处理并列值），用于 Spearman 相关。"""
    a = np.asarray(a, float)
    order = np.argsort(a, kind="mergesort")
    r = np.empty(len(a), float)
    r[order] = np.arange(len(a), dtype=float)
    vals, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
    sums = np.zeros(len(vals))
    np.add.at(sums, inv, r)
    return (sums / cnt)[inv]


def spearman(y_true, y_pred) -> float:
    """Spearman 秩相关：只关心"排序对不对"，对单调变换不变。

    —— 这正是它能用来评价 0-6 映射是否合理的原因。
    """
    m = _mask(y_true, y_pred)
    y, p = np.asarray(y_true, float)[m], np.asarray(y_pred, float)[m]
    if len(y) < 3:
        return np.nan
    ry, rp = avg_rank(y), avg_rank(p)
    if ry.std() < 1e-12 or rp.std() < 1e-12:
        return np.nan
    return float(np.corrcoef(ry, rp)[0, 1])


# ---------------------------------------------------------------- 0-6 映射
def grade_minmax(y, lo: float, hi: float) -> np.ndarray:
    """方案 A：极值反演 → 0..6 的整数等级。

    假设该维度观测到的最小值对应原始 0 分、最大值对应 6 分。
    lo / hi 必须来自**真实标签**（不是预测值），否则每个样本的尺子都不一样。
    """
    y = np.asarray(y, float)
    if not np.isfinite(hi - lo) or hi <= lo:
        return np.full_like(y, np.nan)
    g = (y - lo) / (hi - lo) * 6.0
    return np.clip(np.rint(g), 0, 6)


def grade_rank(y) -> np.ndarray:
    """方案 B：分数位映射 → 0..6（把样本平均分配进 7 个等级）。

    对离群值稳健，但强行假设 7 个等级分布均匀。
    """
    y = np.asarray(y, float)
    m = np.isfinite(y)
    out = np.full_like(y, np.nan)
    if m.sum() < 7:
        return out
    r = avg_rank(y[m]) / max(m.sum() - 1, 1)      # 0..1
    out[m] = np.clip(np.floor(r * 7), 0, 6)
    return out


def acc_within_1(grade_true, grade_pred) -> float:
    """±1 分准确率：预测等级与真实等级相差不超过 1 的比例。

    这是最贴近"0-6 分级评分"语义的指标，很多队会漏报。
    """
    m = np.isfinite(grade_true) & np.isfinite(grade_pred)
    if m.sum() == 0:
        return np.nan
    return float((np.abs(grade_true[m] - grade_pred[m]) <= 1).mean())


def best_alpha_curve(X, Y, alphas, k=5, seed=42):
    """用 k 折交叉验证，挑让"各维度平均 R²"最高的 alpha。

    每一步都在**训练折内部**做标准化，避免泄漏，也让不同 alpha 可比。
    返回 (最佳 alpha, 曲线列表)；曲线可以画成图，说明"为什么选这个 alpha"。
    """
    X = np.asarray(X, float)
    Y = np.asarray(Y, float)
    curves = []
    for a in alphas:
        preds = np.full_like(Y, np.nan, dtype=float)
        for tr, te in kfold(len(X), k, seed):
            Xtr_s, Xte_s = standardize(X[tr], X[te])
            preds[te] = ridge_fit_predict(Xtr_s, Y[tr], Xte_s, a)
        r2s = [r2(Y[:, j], preds[:, j]) for j in range(Y.shape[1])]
        curves.append((a, float(np.nanmean(r2s))))
    best = max(curves, key=lambda t: t[1])[0]
    return best, curves


# ---------------------------------------------------------------- 回归树
# 为什么要有这一节
# ----------------
# 论文的核心发现是"**树模型明显强于线性模型**"（GBR 0.21 vs 线性回归 −4.13）。
# 但岭回归只会画超平面，抓不到"阈值效应"和"交互效应"——
# 而风味恰恰是阈值型的：DMS 超过 17 µg/L 才闻得到，低于就一直闻不到。
# 所以这里用 numpy 实现一棵回归树 + 自助聚合（= 随机森林的简化版），
# 让你在没有 sklearn 的机器上也能复现"树比线性强"这个结论。
#
# 你不需要会写树，但必须会讲清楚它做了什么（第三讲 §2.2）。

def _sse(Y: np.ndarray) -> float:
    """一组样本关于其均值的总平方偏差（多输出求和）。"""
    if len(Y) == 0:
        return 0.0
    return float(np.sum(Y ** 2) - np.sum(Y.sum(axis=0) ** 2) / len(Y))


def _best_split(X, Y, min_leaf, max_features, rng):
    """在随机抽的 max_features 个特征里，找让 SSE 下降最多的切点。"""
    n, p = X.shape
    feats = rng.choice(p, size=min(max_features, p), replace=False)
    base = _sse(Y)
    best = (base, None, None)          # (sse, feature, threshold)

    for f in feats:
        x = X[:, f]
        if np.all(x == x[0]):
            continue
        order = np.argsort(x, kind="mergesort")
        xs, ys = x[order], Y[order]
        c1 = np.cumsum(ys, axis=0)          # 前缀和
        c2 = np.cumsum(ys ** 2, axis=0)
        k = np.arange(1, n)
        left = c2[:-1] - c1[:-1] ** 2 / k[:, None]
        right = (c2[-1] - c2[:-1]) - (c1[-1] - c1[:-1]) ** 2 / (n - k)[:, None]
        sse = left.sum(axis=1) + right.sum(axis=1)
        valid = (xs[1:] > xs[:-1]) & (k >= min_leaf) & ((n - k) >= min_leaf)
        if not valid.any():
            continue
        sse = np.where(valid, sse, np.inf)
        i = int(np.argmin(sse))
        if sse[i] < best[0] - 1e-12:
            best = (float(sse[i]), f, float((xs[i] + xs[i + 1]) / 2))
    return best


def _grow(X, Y, depth, max_depth, min_leaf, max_features, rng):
    """递归建树；返回 (预测值, 特征, 阈值, 左子树, 右子树)。"""
    if depth >= max_depth or len(X) < 2 * min_leaf:
        return (Y.mean(axis=0), None, None, None, None)
    sse, f, t = _best_split(X, Y, min_leaf, max_features, rng)
    if f is None:
        return (Y.mean(axis=0), None, None, None, None)
    m = X[:, f] <= t
    if m.sum() < min_leaf or (~m).sum() < min_leaf:
        return (Y.mean(axis=0), None, None, None, None)
    return (
        Y.mean(axis=0), f, t,
        _grow(X[m], Y[m], depth + 1, max_depth, min_leaf, max_features, rng),
        _grow(X[~m], Y[~m], depth + 1, max_depth, min_leaf, max_features, rng),
    )


def _predict_tree(node, X):
    val, f, t, left, right = node
    if f is None:
        return np.tile(val, (len(X), 1))
    out = np.empty((len(X), len(val)))
    m = X[:, f] <= t
    if m.any():
        out[m] = _predict_tree(left, X[m])
    if (~m).any():
        out[~m] = _predict_tree(right, X[~m])
    return out


def bagged_trees_fit_predict(Xtr, Ytr, Xte, n_trees=60, max_depth=6,
                             min_leaf=5, max_features=None, seed=0):
    """随机森林的简化版：自助采样 + 多棵树平均。

    参数怎么理解：
      max_depth   树的层数，越深越容易过拟合（背答案）
      min_leaf    一个叶子至少几个样本，越大越保守
      max_features 每次分裂随机看几个特征，默认 √p（带来随机性，降低共线影响）
    """
    Xtr = np.asarray(Xtr, float)
    Ytr = np.asarray(Ytr, float)
    Xte = np.asarray(Xte, float)
    n, p = Xtr.shape
    if max_features is None:
        max_features = max(2, int(np.sqrt(p)))
    rng = np.random.default_rng(seed)
    acc = np.zeros((len(Xte), Ytr.shape[1]))
    for _ in range(n_trees):
        idx = rng.integers(0, n, n)                  # 有放回抽样
        tree = _grow(Xtr[idx], Ytr[idx], 0, max_depth, min_leaf, max_features, rng)
        acc += _predict_tree(tree, Xte)
    return acc / n_trees


# ---------------------------------------------------------------- 树的重要度（MDI）
def _grow_mdi(X, Y, depth, max_depth, min_leaf, max_features, rng, imp):
    """建一棵多输出树，同时把"每次分裂让每个输出少多少平方误差"记到 imp[p, m]。"""
    p_total = X.shape[1]
    if depth >= max_depth or len(X) < 2 * min_leaf:
        return
    sse_node = _sse_per_output(Y)
    sse, f, t = _best_split(X, Y, min_leaf, max_features, rng)
    if f is None:
        return
    m = X[:, f] <= t
    if m.sum() < min_leaf or (~m).sum() < min_leaf:
        return
    sse_l = _sse_per_output(Y[m])
    sse_r = _sse_per_output(Y[~m])
    # 这个切点给每个输出带来多少误差下降 —— 记在该特征名下
    imp[f] += np.maximum(sse_node - sse_l - sse_r, 0.0)
    _grow_mdi(X[m], Y[m], depth + 1, max_depth, min_leaf, max_features, rng, imp)
    _grow_mdi(X[~m], Y[~m], depth + 1, max_depth, min_leaf, max_features, rng, imp)


def _sse_per_output(Y):
    """每个输出各自的 SSE（形状 m）。"""
    if len(Y) == 0:
        return np.zeros(Y.shape[1])
    return np.sum(Y ** 2, axis=0) - np.sum(Y, axis=0) ** 2 / len(Y)


def tree_mdi(X, Y, max_depth=6, min_leaf=5, max_features=None, seed=0):
    """多输出决策树的 MDI 重要度矩阵，形状 (特征数, 输出数)。

    MDI = Mean Decrease in Impurity，就是论文 Fig.4A 用的那种重要度：
        某个特征在所有分裂点上带来的误差下降之和，再归一化。
    样本外表现不一定好，但它**能对上论文的做法**，而且是问题 2 要求的
    "不同方法之间比较 Jaccard" 里的一个方法。
    """
    X = np.asarray(X, float)
    Y = np.asarray(Y, float)
    p = X.shape[1]
    if max_features is None:
        max_features = max(2, int(np.sqrt(p)))
    rng = np.random.default_rng(seed)
    imp = np.zeros((p, Y.shape[1]))
    _grow_mdi(X, Y, 0, max_depth, min_leaf, max_features, rng, imp)
    return imp


def normalize_importance(imp):
    """按列归一化（每个输出内部和为 1），这样不同量纲的重要度可以互相比较。"""
    imp = np.asarray(imp, float)
    s = imp.sum(axis=0, keepdims=True)
    s = np.where(s <= 0, 1.0, s)
    return imp / s


def gradient_boosting_fit_predict(Xtr, Ytr, Xte, n_estimators=80, lr=0.1,
                                  max_depth=3, min_leaf=10, max_features=None,
                                  subsample=0.8, seed=0):
    """多输出梯度提升（boosting）：一棵接一棵地纠正前面的残差。

    和随机森林的区别：
        随机森林 = 100 棵树各自独立、最后平均（并行）
        梯度提升 = 第 1 棵树先预测，第 2 棵专门学"第 1 棵错在哪"，
                   第 3 棵再学"前两棵合起来还错在哪"……（串行）

    参数：n_estimators 树的棵数、lr 学习率（每棵树只走一小步）、
          max_depth 每棵树很浅（提升里的树通常是"弱学习器"）
    """
    Xtr = np.asarray(Xtr, float)
    Ytr = np.asarray(Ytr, float)
    Xte = np.asarray(Xte, float)
    n, p = Xtr.shape
    if max_features is None:
        max_features = max(2, int(np.sqrt(p)))
    rng = np.random.default_rng(seed)

    base = Ytr.mean(axis=0)
    F_tr = np.tile(base, (n, 1))
    F_te = np.tile(base, (len(Xte), 1))
    for _ in range(n_estimators):
        resid = Ytr - F_tr
        if subsample < 1.0:
            idx = rng.choice(n, max(int(subsample * n), max_depth * min_leaf), replace=False)
        else:
            idx = np.arange(n)
        tree = _grow(Xtr[idx], resid[idx], 0, max_depth, min_leaf, max_features, rng)
        F_tr += lr * _predict_tree(tree, Xtr)
        F_te += lr * _predict_tree(tree, Xte)
    return F_te


def jaccard(a, b):
    """两个集合的 Jaccard 系数 = 交集大小 / 并集大小。"""
    A, B = set(a), set(b)
    if not A and not B:
        return 1.0
    return len(A & B) / len(A | B)


if __name__ == "__main__":
    # 自测：造一份假数据，验证每个函数都讲得通
    rng = np.random.default_rng(0)
    n, p, m = 200, 20, 5
    X = rng.normal(size=(n, p))
    B = rng.normal(size=(p, m))
    Y = X @ B + rng.normal(scale=0.5, size=(n, m))

    pred = np.full_like(Y, np.nan)
    for tr, te in kfold(n, 5):
        pred[te] = ridge_fit_predict(X[tr], Y[tr], X[te], alpha=1.0)

    print("自测（真的应该 R²≈0.99，假的应该 R²<0）：")
    print("  真信号  R² =", round(r2(Y[:, 0], pred[:, 0]), 3))
    print("  纯噪声  R² =", round(r2(rng.normal(size=n), rng.normal(size=n)), 3))
    print("  Spearman =", round(spearman(Y[:, 0], pred[:, 0]), 3))
    g_true = grade_minmax(Y[:, 0], Y[:, 0].min(), Y[:, 0].max())
    g_pred = grade_minmax(pred[:, 0], Y[:, 0].min(), Y[:, 0].max())
    print("  ±1 准确率 =", round(acc_within_1(g_true, g_pred), 3),
          " 等级分布 =", np.bincount(g_true.astype(int), minlength=7))

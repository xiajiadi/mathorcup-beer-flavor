"""
tiny_graph.py —— 只用 numpy 的"图"工具（不需要 networkx）
=========================================================

问题 2 要你"构建化合物共表达图"。一个图只需要两样东西：

    节点 = 化合物（231 个）
    边   = 两个化合物的相关强度（来自 2.csv）

有了图之后，真正有用的操作只有三个：

    1. 分成模块（社区检测）—— 把 231 个节点压成 5~10 块
    2. 算每个节点的连通程度（度）—— 谁在"枢纽"位置
    3. 比较两组节点的重合度（Jaccard）—— 稳定性检验要用

对应函数：
    adjacency(...)          从相关矩阵建图（阈值法 / k 近邻法）
    greedy_modularity(A)    贪心模块度社区检测，返回 (每个节点的模块号, 模块度 Q)
    degrees(A)              每个节点的加权度
    jaccard(a, b)           两个集合的 Jaccard 系数（在 tiny_ml 里也有一份）
"""

from __future__ import annotations

import numpy as np


def adjacency(corr, thresh: float = 0.5, k: int | None = None) -> np.ndarray:
    """从相关矩阵建加权邻接矩阵。

    参数怎么选（这是你论文里要解释的）：
      thresh : 只保留 |ρ| ≥ thresh 的边。0.5 是常用起点；
               太低 → 图变成一团毛线（所有节点连所有节点），模块检测失效；
               太高 → 图碎成一地孤立点，没有模块可谈。
      k      : 若给出，则每个节点只连"最相关的 k 个"（k 近邻图）。
               k 近邻的好处是**度分布均匀**，不会出现"超级枢纽节点"把模块吃掉。

    返回对称的 (n, n) 权重矩阵，权重 = |ρ|，对角为 0。
    """
    C = np.asarray(corr, float).copy()
    n = C.shape[0]
    np.fill_diagonal(C, 0.0)
    W = np.abs(C)

    if k is not None:
        A = np.zeros((n, n))
        for i in range(n):
            idx = np.argsort(-W[i])[:k]
            A[i, idx] = W[i, idx]
        return np.minimum(A, A.T)          # 只保留互相都算近邻的边（更干净）
    A = np.where(W >= thresh, W, 0.0)
    return np.minimum(A, A.T)


def greedy_modularity(A: np.ndarray, max_iter: int | None = None):
    """Newman 贪心模块度社区检测。

    原理一句话：每次把"合并后模块度 Q 增加最多"的两个社区并起来，
    直到再怎么并 Q 都不会涨为止。Q 越大，说明"社区内部连得紧、社区之间连得松"。

    Q 的经验参考：
        Q < 0.3   结构不明显（你的图可能建得不对，或数据本身没有模块）
        0.3~0.5   有明显模块结构
        Q > 0.5   模块结构很强

    返回 (labels, Q)，labels[i] 是第 i 个节点的模块号（0,1,2,...）。
    """
    A = np.asarray(A, float).copy()
    n = A.shape[0]
    if n == 0:
        return np.array([], int), 0.0

    m2 = A.sum()                       # = 2m，m 是总边权
    if m2 <= 0:
        return np.arange(n), 0.0

    M = A.copy()
    tot = A.sum(axis=1)
    label = np.arange(n)
    alive = np.ones(n, bool)
    max_iter = max_iter or n

    for _ in range(max_iter):
        gain = M / m2 - np.outer(tot, tot) / (m2 * m2)
        gain[~alive, :] = -np.inf
        gain[:, ~alive] = -np.inf
        np.fill_diagonal(gain, -np.inf)
        i, j = np.unravel_index(np.argmax(gain), gain.shape)
        if not np.isfinite(gain[i, j]) or gain[i, j] <= 1e-12:
            break
        # 把 j 并进 i
        M[i, :] += M[j, :]
        M[:, i] += M[:, j]
        M[j, :] = 0.0
        M[:, j] = 0.0
        tot[i] += tot[j]
        tot[j] = 0.0
        label[label == j] = i
        alive[j] = False

    # 重新编号成 0..C-1，并计算 Q
    uniq = {v: k for k, v in enumerate(sorted(set(label.tolist())))}
    labels = np.array([uniq[v] for v in label], int)
    q = 0.0
    for c in range(len(uniq)):
        idx = np.where(labels == c)[0]
        e_c = M[np.ix_(idx, idx)].sum() / m2
        a_c = tot[idx].sum() / m2
        q += e_c - a_c ** 2
    return labels, float(q)


def degrees(A: np.ndarray) -> np.ndarray:
    """加权度：一个节点连出去的所有边的权重之和。度越高 = 越"枢纽"。"""
    return np.asarray(A, float).sum(axis=1)


def consolidate_modules(A: np.ndarray, labels: np.ndarray, min_size: int = 3):
    """把小模块（尤其是孤立点）并进"和它连得最紧"的大模块。

    为什么必须做这一步：贪心模块度在稀疏图上会把一堆孤立点各自算成一个模块，
    表面上 Q 很高，实际上那些"模块"没有任何生物学意义，还会把你的图例撑爆。

    规则：
      - 模块大小 ≥ min_size → 保留
      - 否则看它与哪个大模块的边权和最大 → 并进去
      - 与所有大模块都没有边 → 标成 -1（未归类），单独统计，不参与解释

    返回 (新标签, 说明字典)。
    """
    A = np.asarray(A, float)
    labels = np.asarray(labels).copy()
    sizes = {c: int((labels == c).sum()) for c in set(labels.tolist())}
    big = {c for c, s in sizes.items() if s >= min_size}
    if not big:
        return labels, {"merged": 0, "isolated": int(len(labels))}

    merged, isolated = 0, 0
    for c, s in sizes.items():
        if c in big:
            continue
        idx = np.where(labels == c)[0]
        w = {b: float(A[np.ix_(idx, np.where(labels == b)[0])].sum()) for b in big}
        best = max(w, key=w.get)
        if w[best] <= 0:
            labels[idx] = -1
            isolated += len(idx)
        else:
            labels[idx] = best
            merged += len(idx)

    # 重新编号（-1 保持在最后）
    uniq = sorted(set(labels.tolist()) - {-1})
    remap = {v: k for k, v in enumerate(uniq)}
    labels = np.array([remap.get(v, -1) for v in labels], int)
    return labels, {"merged": merged, "isolated": isolated}


def jaccard(a, b) -> float:
    """两个集合的 Jaccard 系数。空集与空集算 1。"""
    A, B = set(a), set(b)
    if not A and not B:
        return 1.0
    return len(A & B) / len(A | B)


def modularity(A: np.ndarray, labels) -> float:
    """给定一个划分，算它的模块度 Q。用于"整理孤立点之后，Q 变成了多少"。"""
    A = np.asarray(A, float)
    labels = np.asarray(labels)
    m2 = A.sum()
    if m2 <= 0:
        return 0.0
    q = 0.0
    for c in set(labels.tolist()):
        if c == -1:
            continue
        idx = np.where(labels == c)[0]
        q += A[np.ix_(idx, idx)].sum() / m2 - (A[idx].sum() / m2) ** 2
    return float(q)


def module_summary(labels, names=None) -> list:
    """把模块整理成 [(模块号, 节点数, [成员名...]), ...]，按大小降序。"""
    labels = np.asarray(labels)
    out = []
    for c in sorted(set(labels.tolist())):
        idx = np.where(labels == c)[0]
        members = [names[i] if names is not None else str(i) for i in idx]
        out.append((int(c), len(idx), members))
    return sorted(out, key=lambda t: -t[1])


if __name__ == "__main__":
    # 自测 1：两个互相独立的小团，Q 应该正好 0.5
    A = np.zeros((10, 10))
    for i in range(5):
        for j in range(5):
            if i != j:
                A[i, j] = 1.0
                A[i + 5, j + 5] = 1.0
    lab, q = greedy_modularity(A)
    print("两个独立团：模块数 =", len(set(lab)), " Q =", round(q, 3), "（应 = 0.5）")

    # 自测 2：3 个团块 + 少量跨块边，应该能找回来
    rng = np.random.default_rng(0)
    g, sz = 3, 20
    B = np.zeros((g * sz, g * sz))
    for a in range(g):
        for b in range(a, g):
            blk = (rng.random((sz, sz)) < (0.35 if a == b else 0.02)).astype(float)
            if a == b:
                np.fill_diagonal(blk, 0)
                blk = np.triu(blk) + np.triu(blk, 1).T
            B[a * sz:(a + 1) * sz, b * sz:(b + 1) * sz] = blk
            B[b * sz:(b + 1) * sz, a * sz:(a + 1) * sz] = blk.T
    lab2, q2 = greedy_modularity(B)
    agree = max(
        max(np.mean(lab2[a * sz:(a + 1) * sz] == c) for c in set(lab2.tolist()))
        for a in range(g)
    )
    print("3 个团块：模块数 =", len(set(lab2)), " Q =", round(q2, 3),
          " 单块纯度 =", round(float(agree), 2), "（Q 应 > 0.3，纯度应 > 0.8）")

    # 自测 3：从"相关矩阵"建图，确有边
    C = np.corrcoef(rng.normal(size=(30, 120)))      # 30 个变量、120 个样本
    A2 = adjacency(C, thresh=0.2)
    print("阈值建图(thresh=0.2)：边数 =", int((A2 > 0).sum() // 2),
          " 平均度 =", round(degrees(A2).mean(), 2))
    A3 = adjacency(C, k=3)
    print("k 近邻建图(k=3)：边数 =", int((A3 > 0).sum() // 2),
          " 平均度 =", round(degrees(A3).mean(), 2))

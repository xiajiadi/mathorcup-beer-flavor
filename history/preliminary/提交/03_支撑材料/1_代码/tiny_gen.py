"""
tiny_gen.py —— 只用 numpy 的"条件生成"工具（不需要深度学习框架）
==============================================================

问题 3 要你"按风格生成化合物谱"。样本只有 250 个、风格最小的一类只有 3 个样本，
这种情况下**不要一上来就上 GAN/VAE**——会崩。正确的顺序是：

    第 0 层：统计基线（每个风格一条均值 + 一个协方差）  ← 本文件提供
    第 1 层：潜空间模型（PCA / 混合模型）               ← 本文件提供
    第 2 层：深度生成（CVAE）                            ← 有 torch 再考虑，别硬来

本文件提供的东西
----------------
    style_stats(...)      每个风格的均值、标准差（在标准化空间里）
    shrink_cov(...)       协方差收缩（样本少时必须做，否则协方差不可逆/噪声爆炸）
    sample_style(...)     按风格采样（高斯 / 自助重采样两种）
    transfer_style(...)   跨风格迁移（矩匹配，保序、可解释）
    enforce_defects(...)  缺陷约束（把超标的化合物压回去，且保证"不比原样本更差"）
    w1_distance(...)      一维 Wasserstein 距离（比较生成分布和真实分布）
    mmd_rbf(...)          核 MMD（多维分布比较）

⚠️ 一切都在**标准化空间**（z 分数）里算，好处是不同量纲的化合物可以放在一起比较；
   代价是"阈值"这种物理量必须换算过去。所以 enforce_defects 提供了两种口径，
   详见函数说明。
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------- 风格统计
def style_stats(Z: np.ndarray, styles: np.ndarray) -> dict:
    """对每个风格算 (均值向量, 标准差向量, 样本数)。

    Z 必须是标准化后的矩阵（列均值为 0、标准差为 1）。
    """
    out = {}
    for s in sorted(set(styles.tolist())):
        m = styles == s
        n = int(m.sum())
        if n < 2:
            out[s] = (Z[m].mean(axis=0), np.zeros(Z.shape[1]), n)
            continue
        out[s] = (Z[m].mean(axis=0), Z[m].std(axis=0, ddof=1), n)
    return out


def shrink_cov(Zc: np.ndarray, lam: float = 0.5) -> np.ndarray:
    """协方差收缩：Σ' = (1-λ)·Σ + λ·diag(Σ)。

    为什么必须做：一个风格只有 10 个样本、你却要估 231×231 的协方差，
    估出来的矩阵几乎全是噪声，求逆会直接炸。收缩把非对角元素往 0 拉，
    保证矩阵可逆、稳定。λ=1 就是"假设各化合物完全独立"。
    """
    n, p = Zc.shape
    if n < 2:
        return np.eye(p)
    S = np.cov(Zc, rowvar=False, ddof=1)
    S = np.atleast_2d(S)
    d = np.diag(np.diag(S))
    return (1 - lam) * S + lam * d


def sample_style(Z: np.ndarray, styles: np.ndarray, style, n: int,
                 rng=None, method: str = "gauss", lam: float = 0.5) -> np.ndarray:
    """按指定风格生成 n 条化合物谱（都在标准化空间里）。

    method="gauss"    多元正态 + 协方差收缩。样本少时最稳，可解释。
    method="bootstrap" 直接在当前风格的真实样本里重采样（不会产生"新"组合，
                       但绝对不会生成化学上不可能的值）。作为对照组很好用。
    """
    rng = np.random.default_rng(rng)
    Zs = Z[styles == style]
    if len(Zs) == 0:
        raise ValueError(f"没有风格 {style} 的样本")
    if method == "bootstrap":
        idx = rng.integers(0, len(Zs), n)
        return Zs[idx].copy()

    mu = Zs.mean(axis=0)
    if len(Zs) < 3:
        return np.tile(mu, (n, 1))
    Zc = Zs - mu
    cov = shrink_cov(Zc, lam)
    L = np.linalg.cholesky(cov + 1e-8 * np.eye(cov.shape[0]))
    eps = rng.standard_normal((n, Z.shape[1]))
    # 用原始风格的范围裁剪，避免生成化学上离谱的值（比如负浓度）
    lo, hi = Zs.min(axis=0), Zs.max(axis=0)
    out = mu + eps @ L.T
    return np.clip(out, lo - 1e-9, hi + 1e-9)


# ---------------------------------------------------------------- 跨风格迁移
def transfer_style(Z_src: np.ndarray, src: tuple, tgt: tuple) -> np.ndarray:
    """把源风格的样本"迁移"成目标风格。

    做法（矩匹配矩，可解释）：
        z_new = μ_tgt + σ_tgt · (z_src - μ_src) / σ_src

    直白地说：把每一维先"减去源风格的平均、除以源风格的标准差"（得到它在该风格内
    的相对位置），再"乘上目标风格的标准差、加上目标风格的平均"。
    ——这就是把"这款 Pils 比同风格平均高多少"翻译成"如果它是 Tripel 会长什么样"。

    好处：完全可逆、不会产生化学上不可能的值、每一维都能单独检查。
    坏处：它假设两风格的"形状"（偏度、尾部）一致，只是位置和尺度不同。
    """
    mu_s, sd_s, _ = src
    mu_t, sd_t, _ = tgt
    sd_s = np.where(sd_s < 1e-9, 1.0, sd_s)
    sd_t = np.where(sd_t < 1e-9, 1.0, sd_t)
    return mu_t + sd_t * (Z_src - mu_s) / sd_s


def enforce_defects(Z_new: np.ndarray, Z_src: np.ndarray, cols: list,
                    defect_cols: list, caps_z: dict | None = None) -> tuple:
    """缺陷约束：每个缺陷化合物都**不高于**"原样本"与"该风格上限"的较大者。

        new_j  ≤  max( src_j , cap_j )

    caps_z 给出每个缺陷化合物在标准化空间的"上限"。
      - 有物理阈值的化合物（DMS / 双乙酰 / 4VG）：把阈值换算到 z 空间传进来；
      - 没有阈值的（反-2-壬烯醛、陈酒花）：用该风格的 P95 当上限（更保守，也更诚实）。

    返回 (修正后的矩阵, 每个缺陷化合物被压回去的样本数)。
    """
    Z = Z_new.copy()
    n_fixed = {}
    for d in defect_cols:
        j = cols.index(d)
        cap = np.inf if caps_z is None else caps_z.get(d, np.inf)
        # 没有绝对阈值时，上限就是"原样本自己的值"（即：不许变差）
        limit = Z_src[:, j].copy() if not np.isfinite(cap) else np.maximum(Z_src[:, j], cap)
        over = Z[:, j] > limit
        Z[over, j] = limit[over]
        n_fixed[d] = int(over.sum())
    return Z, n_fixed


# ---------------------------------------------------------------- 评价
def w1_distance(a: np.ndarray, b: np.ndarray) -> float:
    """一维 Wasserstein 距离（推土机距离）：两堆数要"搬多远"才能变成对方。

    比均值差更严格：它同时抓位置、尺度、形状的差异。
    一维情形有解析解：把两堆数排序，逐点差的绝对值的平均。
    """
    a = np.sort(np.asarray(a, float)[np.isfinite(a)])
    b = np.sort(np.asarray(b, float)[np.isfinite(b)])
    if len(a) == 0 or len(b) == 0:
        return np.nan
    n = max(len(a), len(b))
    qa = np.quantile(a, np.linspace(0, 1, n))
    qb = np.quantile(b, np.linspace(0, 1, n))
    return float(np.mean(np.abs(qa - qb)))


def mmd_rbf(A: np.ndarray, B: np.ndarray, gamma: float | None = None) -> float:
    """核 MMD：衡量两个多维分布像不像（0 = 完全一样）。

    实现用 RBF 核，带宽取两堆数据合并后的中位数距离（常用启发式）。
    样本量 250 时计算量很小，可以直接用。
    """
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    if len(A) < 2 or len(B) < 2:
        return np.nan
    X = np.vstack([A, B])
    d2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
    if gamma is None:
        med = np.median(d2[d2 > 0]) if np.any(d2 > 0) else 1.0
        gamma = 1.0 / med
    K = np.exp(-gamma * d2)
    na, nb = len(A), len(B)
    Kaa = K[:na, :na].mean()
    Kbb = K[na:, na:].mean()
    Kab = K[:na, na:].mean()
    return float(Kaa + Kbb - 2 * Kab)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    p, n = 20, 250
    Z = rng.normal(size=(n, p))
    styles = np.array(["A"] * 120 + ["B"] * 80 + ["C"] * 50)
    Z[styles == "B"] += 1.2                      # B 风格整体偏高
    st = style_stats(Z, styles)

    gen = sample_style(Z, styles, "B", 100, rng=1)
    print("B 风格生成：均值偏移约", round(float(gen.mean() - Z[styles == "B"].mean()), 3),
          "；W1（第 0 维）=", round(w1_distance(gen[:, 0], Z[styles == "B"][:, 0]), 3))

    boot = sample_style(Z, styles, "B", 100, rng=1, method="bootstrap")
    print("自助重采样对照：W1（第 0 维）=", round(w1_distance(boot[:, 0], Z[styles == "B"][:, 0]), 3))

    tr = transfer_style(Z[styles == "A"], st["A"], st["B"])
    print("A→B 迁移后均值差 =", round(float(tr.mean() - Z[styles == "B"].mean()), 3),
          "（应接近 0）")
    print("MMD(A→B, 真实B) =", round(mmd_rbf(tr, Z[styles == "B"]), 4),
          " MMD(真实A, 真实B) =", round(mmd_rbf(Z[styles == "A"], Z[styles == "B"]), 4),
          "（前者应明显更小）")

    cols = [f"c{i}" for i in range(p)]
    bad = tr.copy()
    bad[:, 3] += 2.0
    fixed, cnt = enforce_defects(bad, Z[styles == "A"], cols, ["c3"])
    print("缺陷约束：压回", cnt, "个样本；修正后最大值 =", round(float(fixed[:, 3].max()), 3),
          " 原样本最大值 =", round(float(Z[styles == "A"][:, 3].max()), 3))

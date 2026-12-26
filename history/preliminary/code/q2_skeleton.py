"""
第四讲 脚手架：问题 2 —— 化合物共表达图、Top-3 与稳定性
=========================================================

用法：
    python code/q2_skeleton.py            # 正式：读 artifacts/ 里清洗好的数据
    python code/q2_skeleton.py --demo     # 演示：直接从附件粗暴构建（只为通流程）

产物（正式模式）：
    artifacts/q2_top3.csv            46 行×3：每个感官维度的 Top-3 化合物 + 证据
    artifacts/q2_modules.csv         每个化合物所属模块 + 加权度
    artifacts/q2_method_jaccard.csv  三种方法两两的 Top-3 Jaccard（逐维度）
    artifacts/q2_stability.csv       bootstrap 下的 Top-3 入选频率
    artifacts/q2_module_scores.csv   模块 × 感官维度的关联强度（画热图用）

三道工序（也是论文的三节）：
    1. 建图  →  2.csv 的 |ρ| 大于阈值就连边，然后做模块检测（Q 值报告出来）
    2. 选因子 →  三种完全不同的方法各排一次序，取排名和的 Top-3
    3. 证稳定 →  ① bootstrap 重采样看入选频率；② 方法之间的 Jaccard
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import ART, ATT, REF, TMP  # noqa: E402
from tiny_graph import (  # noqa: E402
    adjacency, consolidate_modules, degrees, greedy_modularity, jaccard,
    module_summary, modularity,
)
from tiny_ml import (  # noqa: E402
    avg_rank, normalize_importance, ridge_fit_predict, spearman,
    standardize, tree_mdi,
)
ID = ["beer", "beer_id", "tasting_category_fine"]
DEMO_OUT = TMP / "q2_demo"

# ---------------------------------------------------------------- 可调参数
# TODO 1 —— 图怎么建？阈值法还是 k 近邻法？为什么？
#   论文里要给出理由：阈值法"物理意义清楚"（ρ≥0.5 视为共调控），
#   k 近邻法"度分布均匀"（不会出现超级枢纽把模块吃掉）。两个都跑一遍再选。
GRAPH_MODE = "thresh"     # "thresh" 或 "knn"
THRESH = 0.45
K_NEIGHBORS = 8

# 模块整理：规模小于 MIN_MODULE_SIZE 的会被并进"连得最紧"的大模块，
# 没边可并的标成 -1（未归类，不参与解释）。
# 为什么必须做：稀疏图上贪心模块度会把一堆孤立点各自算成一个模块，
# Q 看着很高，但那些"模块"没有任何化学意义，还会把图例撑爆。
MIN_MODULE_SIZE = 3

# TODO 3 —— 选 Top-3 时用哪种策略？
#   "global" = 直接在 231 个化合物里挑 3 个（最简单，但最不稳）
#   "module" = 先选最相关的模块，再在模块内挑（稳，但可能漏掉跨模块的真凶）
#   "smooth" = 把得分沿图的边"摊"给相关邻居，再挑（推荐；这就是"把图用进模型"）
#   三种都会跑一遍并打印 Jaccard 对比，你自己选一个写进论文并说明理由。
SELECT_MODE = "smooth"
SMOOTH_LAMBDA = 0.5      # 平滑强度：0 = 不平滑，1 = 邻居和自身等权

# TODO 2 —— bootstrap 做多少次？
#   50 够看趋势，200 更稳（慢 4 倍）。论文里要写清次数。
N_BOOT = 200
SEED = 42


# ---------------------------------------------------------------- 数据
def load_clean():
    xp, yp = ART / "X_clean.csv", ART / "Y_clean.csv"
    if not (xp.exists() and yp.exists()):
        return None
    return pd.read_csv(xp), pd.read_csv(yp)


def load_demo():
    chem = pd.read_csv(ATT / "1.csv")
    sens = pd.read_csv(ATT / "4.csv")
    feat = [c for c in chem.columns if c not in ID]
    X = chem[["beer"] + feat].copy()
    X[feat] = X[feat].apply(pd.to_numeric, errors="coerce")
    X[feat] = X[feat].fillna(X[feat].median())
    Y = sens[["beer"] + [c for c in sens.columns if c not in ID]].copy()
    return X, Y


_GREEK = {"α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta",
          "ε": "epsilon", "τ": "tau", "ω": "omega", "θ": "theta"}


def _norm_name(s) -> str:
    """把同一个化合物的各种写法压成同一个 key。

    实测会遇到的三种差异（这题里真实存在）：
        希腊字母          α-phellandrene   ←→  alpha.phellandrene
        立体化学标记      E-β-damascenone  ←→  X.E..beta.damascenone
        位置编号前缀      2,3-butanedione  ←→  X2.3.butanedione
    归一化之后两边都变成 phellandrene / ebetadamascenone / 23butanedione 这类 key。
    """
    import re
    s = str(s)
    for k, v in _GREEK.items():
        s = s.replace(k, v)
    s = s.lower()
    s = s.replace("x.e.", "e.").replace("x.z.", "z.")   # X.E. 是 1.csv 对 E- 的编码
    s = re.sub(r"^x(?=\d)", "", s)                       # X2.3. → 2.3.
    s = re.sub(r"[^a-z0-9]", "", s)                      # 去掉 . - , ( ) 空格
    return s


def name_map():
    """从上一轮生成的速查表里取"英文名 → 1.csv 列名"的字典（能对上大部分）。"""
    p = REF / "风味化学速查表.csv"
    if not p.exists():
        return {}
    d = pd.read_csv(p).dropna(subset=["列名_1csv"])
    return dict(zip(d["化合物英文名"].astype(str), d["列名_1csv"].astype(str)))


def align_corr(corr_raw: pd.DataFrame, cols: list):
    """把 2.csv 的相关矩阵对齐到 X 的列顺序。

    三路匹配，缺一不可：
        ① 速查表字典（精确，但只覆盖一部分）
        ② 归一化后的名字（解决希腊字母 / 立体标记 / 编号前缀的写法差异）
        ③ 什么都不匹配 → 记进 unmatched，交给调用方打印出来

    返回 (子矩阵, 用到的列名, 未匹配的列名)。
    未匹配清单必须打印——**静默丢掉化合物是这类分析最危险的错误**。
    """
    mp = name_map()
    # 速查表是"英文名 → 列名"，这里要按列名查，所以把字典反过来
    inv = {v: k for k, v in mp.items()}
    by_norm = {}
    for nm in corr_raw.index:
        by_norm.setdefault(_norm_name(nm), str(nm))

    used, rows, unmatched = [], [], []
    for c in cols:
        cand = inv.get(str(c))
        if cand in corr_raw.index and cand not in rows:
            used.append(c)
            rows.append(cand)
            continue
        nm = by_norm.get(_norm_name(c))
        if nm is not None and nm not in rows:
            used.append(c)
            rows.append(nm)
            continue
        unmatched.append(c)

    if not rows:
        return np.zeros((0, 0)), [], unmatched
    sub = corr_raw.loc[rows, rows].to_numpy(float)
    return sub, used, unmatched


# ---------------------------------------------------------------- 三种重要度
def importance_three(X, Y):
    """三种思路完全不同的重要度，返回 [(方法名, p×m 矩阵), ...]。

    univariate : 单变量 Spearman |ρ|（只要一个化合物自己，不看别人）
    ridge      : 线性多变量 |β|（控制了其它化合物之后还剩多少效应）
    mdi        : 决策树的 MDI（能抓阈值和交互，论文 Fig.4A 就是这种）

    为什么非得用三种：它们各自的偏误方向不一样。
    三种都指向同一个化合物，才叫"稳健"。
    """
    # --- univariate：先把 X、Y 各自转成秩，再算相关系数矩阵（一次矩阵乘法搞定）
    rank_x = np.column_stack([avg_rank(X[:, j]) for j in range(X.shape[1])])
    rank_y = np.column_stack([avg_rank(Y[:, k]) for k in range(Y.shape[1])])
    zx = (rank_x - rank_x.mean(0)) / (rank_x.std(0) + 1e-12)
    zy = (rank_y - rank_y.mean(0)) / (rank_y.std(0) + 1e-12)
    rho = zx.T @ zy / len(X)

    # --- ridge：β = (X'X + αI)^-1 X'Y
    # 注意：X 和 Y 各自标准化（不能用同一套 μ/σ，它们的列数都不一样）
    Xs = (X - X.mean(0)) / (X.std(0) + 1e-12)
    Ys = (Y - Y.mean(0)) / (Y.std(0) + 1e-12)
    Xc = Xs - Xs.mean(0)
    Yc = Ys - Ys.mean(0)
    alpha = 100.0
    G = Xc.T @ Xc + alpha * np.eye(Xc.shape[1])
    coef = np.linalg.solve(G, Xc.T @ Yc)

    # --- mdi：一棵多输出树的杂质下降
    mdi = tree_mdi(X, Y, max_depth=6, min_leaf=5, seed=SEED)

    return [
        ("univariate", np.abs(rho)),
        ("ridge", np.abs(coef)),
        ("mdi", mdi),
    ]


def rank_score(imp):
    """把"越大越好"的重要度矩阵转成"越小越好"的排名矩阵。"""
    order = np.argsort(-imp, axis=0)
    ranks = np.empty_like(order)
    for k in range(imp.shape[1]):
        ranks[order[:, k], k] = np.arange(imp.shape[0])
    return ranks


def top_k_by_score(score, names, k=3):
    """score 越小越好，返回每个输出的前 k 个名字。"""
    out = []
    for c in range(score.shape[1]):
        idx = np.argsort(score[:, c])[:k]
        out.append([names[i] for i in idx])
    return out


def tops_module_first(imp, labels, names, k=3):
    """⭐ 模块优先选法：先选出"最相关的模块"，再在模块内部挑 Top-k。

    为什么这么做（这是问题 2 的核心思想）：
      231 个特征里有几十组高度共线的化合物（各种萜类一起涨落）。
      你的模型无法区分"是芳樟醇还是香叶醇在起作用"，重要度会在它们之间乱跳，
      Top-3 每次都不一样 → 不稳定。
      先把它们压成一个模块，在"模块"这个粗粒度上做选择，结果就稳了；
      再回到化合物层面报 Top-3，既稳定又有化学解释（"它们同属酒花萜类模块"）。

    模块得分 = 该模块内前 5 个成员的得分均值（用均值而不是求和，避免大模块占便宜）。
    """
    labels = np.asarray(labels)
    mods = [m for m in set(labels.tolist()) if m != -1]
    out = []
    for c in range(imp.shape[1]):
        s = imp[:, c]
        if not mods:                       # 没有模块信息就退回全局选法
            out.append([names[i] for i in np.argsort(-s)[:k]])
            continue
        mscore = {}
        for m in mods:
            idx = np.where(labels == m)[0]
            top = np.sort(s[idx])[::-1][:5]
            mscore[m] = float(top.mean())
        best = max(mscore, key=mscore.get)
        idx = np.where(labels == best)[0]
        chosen = idx[np.argsort(-s[idx])[:k]]
        out.append([names[i] for i in chosen])
    return out


# ---------------------------------------------------------------- 主流程
def run(X, Y, out_dir: Path, tag: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = [c for c in X.columns if c not in ID]
    tcols = [c for c in Y.columns if c not in ID]
    Xm = X[cols].to_numpy(float)
    Ym = Y[tcols].to_numpy(float)

    # ---- 1) 建图 -------------------------------------------------
    corr_raw = pd.read_csv(ATT / "2.csv", index_col=0)
    sub, used, unmatched = align_corr(corr_raw, cols)
    print(f"[{tag}] 相关矩阵可对齐的化合物：{len(used)} / {len(cols)}"
          f"（未对齐 {len(unmatched)}）")
    if unmatched:
        print(f"       未对齐清单（前 10 个）：{', '.join(unmatched[:10])}")
        print("       ⚠️ 这些化合物不会进图。**不要静默丢掉**——确认它们是真的不在 2.csv，"
              "还是名字没认出来，并在论文里交代覆盖率。")
    A = adjacency(sub, thresh=THRESH) if GRAPH_MODE == "thresh" else adjacency(sub, k=K_NEIGHBORS)
    labels_raw, q_raw = greedy_modularity(A)
    labels, info = consolidate_modules(A, labels_raw, min_size=MIN_MODULE_SIZE)
    deg = degrees(A)
    q = modularity(A, labels)
    mods = module_summary(labels, used)
    print(f"[{tag}] 建图：{GRAPH_MODE}  边数 {int((A > 0).sum() // 2)}")
    print(f"[{tag}] 模块检测：贪心模块度 {len(set(labels_raw.tolist()))} 个模块（Q={q_raw:.3f}）"
          f" → 整理孤立点后 {len(mods)} 个模块（Q={q:.3f}）")
    print(f"       合并进大模块 {info['merged']} 个节点，未归类 {info['isolated']} 个")
    for c, n, mem in mods:
        tag_c = "未归类" if c == -1 else f"模块 {c}"
        print(f"       {tag_c}: {n:3d} 个成员，例如 {', '.join(mem[:4])}"
              + (" …" if n > 4 else ""))
    pd.DataFrame({
        "compound": used,
        "module": labels,
        "degree": deg.round(3),
    }).sort_values(["module", "degree"], ascending=[True, False]) \
      .to_csv(out_dir / "q2_modules.csv", index=False)

    # ---- 2) 三种重要度 → Top-3 -----------------------------------
    imps = importance_three(Xm, Ym)
    ranks = [rank_score(imp) for _, imp in imps]
    method_names = [nm for nm, _ in imps]
    ensemble_rank = sum(ranks) / len(ranks)
    # 多种方法标准化后取平均，得到一个"越大越好"的综合重要度（模块优先法要用）
    ens_score = sum(normalize_importance(imp) for _, imp in imps) / len(imps)

    # 三种选法，用同一个指标（方法间 Jaccard）比出高下
    #   把邻接矩阵按行归一化：An[i, j] = 节点 i 的邻居 j 占 i 全部边权的比例
    row = A.sum(axis=1, keepdims=True)
    row[row == 0] = 1.0
    An_sub = A / row
    # 扩到全部特征（没进图的特征对应一行全 0，等于不做平滑）
    An = np.zeros((len(cols), len(cols)))
    pos = [cols.index(c) for c in used]
    An[np.ix_(pos, pos)] = An_sub

    def pick(score, mode):
        """score 越大越好；按 mode 选出每个输出的 Top-3。"""
        s = normalize_importance(score)
        if mode == "smooth":                 # 图平滑：把得分摊给相关邻居
            s = s + SMOOTH_LAMBDA * (An @ s)
            return top_k_by_score(-s, cols, 3)
        if mode == "module":                 # 先选模块，再在模块内挑
            return tops_module_first(score, labels, cols, 3)
        return top_k_by_score(-s, cols, 3)   # global

    def jac_table(tops):
        rows = []
        for k, t in enumerate(tcols):
            rec = {"target": t}
            for a in range(len(method_names)):
                for b in range(a + 1, len(method_names)):
                    rec[f"J_{method_names[a]}_{method_names[b]}"] = jaccard(
                        tops[method_names[a]][k], tops[method_names[b]][k])
            rows.append(rec)
        return pd.DataFrame(rows)

    modes = ["global", "module", "smooth"]
    tops_by_mode, ens_by_mode = {}, {}
    for md in modes:
        tops_by_mode[md] = {nm: pick(imp, md) for nm, imp in imps}
        ens_by_mode[md] = pick(ens_score, md)

    jcols = [f"J_{method_names[a]}_{method_names[b]}"
             for a in range(len(method_names)) for b in range(a + 1, len(method_names))]
    print(f"[{tag}] 三种选法的稳定性对比（方法间 Top-3 Jaccard，越大越稳）：")
    for md in modes:
        jt = jac_table(tops_by_mode[md])
        print(f"       {md:7s} " + "  ".join(f"{c[2:]}={jt[c].mean():.2f}" for c in jcols)
              + f"   平均={jt[jcols].to_numpy().mean():.3f}")

    top_ens = ens_by_mode[SELECT_MODE]
    jac = jac_table(tops_by_mode[SELECT_MODE])
    jac.to_csv(out_dir / "q2_method_jaccard.csv", index=False)

    # ---- 4) bootstrap 稳定性 -------------------------------------
    rng = np.random.default_rng(SEED)
    n = len(Xm)
    hits = np.zeros((Xm.shape[1], len(tcols)))
    for b in range(N_BOOT):
        idx = rng.integers(0, n, n)
        imp_b = importance_three(Xm[idx], Ym[idx])
        s_b = sum(normalize_importance(imp) for _, imp in imp_b) / len(imp_b)
        tops_b = pick(s_b, SELECT_MODE)
        for k in range(len(tcols)):
            hits[[cols.index(c) for c in tops_b[k]], k] += 1
    freq = hits / N_BOOT

    # ---- 5) 汇总表 -----------------------------------------------
    recs = []
    for k, t in enumerate(tcols):
        for r, comp in enumerate(top_ens[k]):
            j = cols.index(comp)
            recs.append({
                "target": t, "rank": r + 1, "compound": comp,
                "module": int(labels[used.index(comp)]) if comp in used else -1,
                "score_univariate": imps[0][1][j, k],
                "score_ridge": imps[1][1][j, k],
                "score_mdi": imps[2][1][j, k],
                "rank_sum": ensemble_rank[j, k],
                "boot_freq": freq[j, k],
            })
    top3 = pd.DataFrame(recs)
    top3.to_csv(out_dir / "q2_top3.csv", index=False)

    stab = []
    for k, t in enumerate(tcols):
        j = cols.index(top_ens[k][0])
        stab.append({"target": t, "top1": top_ens[k][0], "boot_freq_top1": freq[j, k]})
    pd.DataFrame(stab).to_csv(out_dir / "q2_stability.csv", index=False)

    # ---- 6) 模块 × 感官 -------------------------------------------
    if len(used):
        rows = []
        for c, size, _ in mods:
            idx = [cols.index(used[i]) for i in np.where(labels == c)[0]]
            rows.append({"module": c, "size": size,
                         **{t: float(np.mean([abs(spearman(Xm[:, i], Ym[:, k]))
                                              for i in idx]))
                            for k, t in enumerate(tcols)}})
        pd.DataFrame(rows).to_csv(out_dir / "q2_module_scores.csv", index=False)

    f_top1 = np.mean([freq[cols.index(t[0]), k] for k, t in enumerate(top_ens)])
    f_top3 = np.mean([np.mean([freq[cols.index(c), k] for c in top_ens[k]])
                      for k in range(len(tcols))])
    print(f"[{tag}] bootstrap({N_BOOT} 次) Top-1 平均入选频率 = {f_top1:.2f}，"
          f"Top-3 平均 = {f_top3:.2f}")
    print(f"[{tag}] 输出 → {out_dir}")
    return top3


def main():
    demo = "--demo" in sys.argv
    if demo:
        print("=" * 68)
        print("⚠️  演示模式：未做量纲还原/检出限处理，结果不可作为正式结果。")
        print("=" * 68)
        if DEMO_OUT.exists():
            shutil.rmtree(DEMO_OUT)
        X, Y = load_demo()
        run(X, Y, DEMO_OUT, "demo")
    else:
        got = load_clean()
        if got is None:
            print("找不到 artifacts/X_clean.csv 或 Y_clean.csv。")
            print("先完成第二讲，或用 `python code/q2_skeleton.py --demo` 先跑通流程。")
            return
        X, Y = got
        run(X, Y, ART, "q2")

    print("\n接下来是评分点（代码替你做不了）：")
    print("  TODO 1：为什么选阈值法/近邻法？Q 值多少算「有结构」？写进论文")
    print("  TODO 2：哪些维度的 Top-1 频率 < 0.5？这些维度要单独解释")
    print("  TODO 3：用 参考/风味化学速查表.md 给每个 Top-1 补来源、风味、阈值")


if __name__ == "__main__":
    main()

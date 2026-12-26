"""
第三讲 脚手架：问题 1 —— 从化学谱预测 46 个感官维度
=====================================================

用法：
    python code/q1_skeleton.py             # 正式模式：读 artifacts/ 里你清洗好的数据
    python code/q1_skeleton.py --demo      # 演示模式：直接从附件粗暴构建，只用来验证流程能跑通

产物（正式模式）：
    artifacts/q1_metrics.csv   每个维度的全部指标
    artifacts/q1_pred.csv      250 × 46 的预测值（标准化尺度）+ 0-6 等级
    artifacts/q1_alpha_curve.csv  alpha 选择曲线（画图用）

⚠️ 演示模式的结果**不是**正式结果：它没有做量纲还原、没有处理检出限。
   演示模式只写 临时输出/q1_demo/（每次重跑自动清空），绝不写 artifacts/。
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tiny_ml import (  # noqa: E402
    acc_within_1, bagged_trees_fit_predict, best_alpha_curve,
    gradient_boosting_fit_predict, grade_minmax,
    grade_rank, kfold, r2, ridge_fit_predict, rmse, spearman, standardize,
)
from _paths import ART, ATT, TMP  # noqa: E402

DEMO_OUT = TMP / "q1_demo"       # 演示模式的临时输出，可随时删
ID = ["beer", "beer_id", "tasting_category_fine"]

# ---------------------------------------------------------------- TODO 区
# TODO 1 — 特征集怎么定？
#   建议先想清楚三件事，再改下面的开关：
#     a) 4 个 _sum 列要不要进模型？（它们是加和结果，可能与其它列完全共线）
#     b) 要不要把 <col>__belowLOD 指示列一起放进去？
#     c) 是否要剔除方差近零的列？
DROP_SUMS = False        # ← 改成 True 试试，看 R² 变不变
KEEP_LOD_FLAGS = False   # ← 已做消融：True 时平均 R²=0.160，False 时 0.174
#   消融实验（5 折，seed=42，树模型 60 棵）：
#     A 原始 227 列（不含指示列）        R² = 0.174  ← 主模型用这个
#     B 227 + 103 个 __belowLOD 指示列   R² = 0.160
#     C B 再去掉 24 个近零方差(>90%)列    R² = 0.162
#   结论：指示列没有带来提升，反而在随机特征子采样下挤掉了有信息量的候选列。
#   ——这条消融表本身就是论文的一个结果，别删。

# TODO 2 — alpha 网格怎么定？
#   现在的网格是"跨 5 个数量级"的粗扫。你可以：
#     a) 加密（0.3, 3, 30 …）
#     b) 改成按维度单独选 alpha（更精细，也更容易过拟合）
ALPHAS = [0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]

# 嵌套交叉验证开关
#   True  = alpha 只在"外层训练折"内部再切一层来选，外层考卷完全不参与调参（严谨，数字会略降）
#   False = 先在全数据上选 alpha，再用同一套折报分数（偏乐观）
# 论文里要写明用的是哪种，并解释两种结果的差别。
NESTED_CV = True
alphas_used = []          # 记录每一折选出的 alpha，写论文时可报告其分布

# TODO 2b — 树模型超参怎么定？
#   树的三个旋钮：树多深(max_depth)、叶子最少几个样本(min_leaf)、森林多少棵(n_trees)。
#   从这里开始调：先 depth=4/6/8 各跑一遍，画一张"深度 vs R²"曲线，解释你选了哪个、为什么。
TREE_PARAMS = dict(n_trees=60, max_depth=6, min_leaf=5, seed=42)  # 42 与下方 SEED 一致

# 梯度提升参数（第四种模型，文献里它是最强的）
GB_PARAMS = dict(n_estimators=80, lr=0.1, max_depth=3, min_leaf=10, seed=42)

# TODO 3 — 0-6 映射选哪个方案？
#   "A" = 极值反演（保留分布形状，依赖"极值打到量表两端"的假设）
#   "B" = 分数位映射（对离群值稳健，但强制 7 级均匀）
#   两个都会算出来给你对比（TODO 4 的敏感性分析），这里只是选"主方案"。
MAIN_GRADE = "A"

SUM_COLS = ["esters_sum", "aroma_hops_sum", "acids_sum", "sulfur_sum"]
K_FOLD = 5
SEED = 42


# ---------------------------------------------------------------- 数据
def load_clean():
    """正式模式：读第二讲的产物。"""
    Xp, Yp = ART / "X_clean.csv", ART / "Y_clean.csv"
    if not (Xp.exists() and Yp.exists()):
        return None
    X = pd.read_csv(Xp)
    Y = pd.read_csv(Yp)
    return X, Y


def load_demo():
    """演示模式：从附件粗暴构建，只为验证流程。

    ⚠️ 这里**故意**不做量纲还原、不处理检出限——它必然比正式管线差。
    """
    chem = pd.read_csv(ATT / "1.csv")
    sens = pd.read_csv(ATT / "4.csv")

    feat = [c for c in chem.columns if c not in ID]
    X = chem[["beer", "beer_id", "tasting_category_fine"] + feat].copy()
    X[feat] = X[feat].apply(pd.to_numeric, errors="coerce")
    X[feat] = X[feat].fillna(X[feat].median())

    ycols = [c for c in sens.columns if c not in ID]
    Y = sens[["beer"] + ycols].copy()
    return X, Y


def split_xy(X: pd.DataFrame, Y: pd.DataFrame, drop_sums=False, keep_lod=True):
    """把 DataFrame 切成数值矩阵。"""
    xcols = [c for c in X.columns if c not in ID]
    if drop_sums:
        xcols = [c for c in xcols if c not in SUM_COLS]
    if not keep_lod:
        xcols = [c for c in xcols if not c.endswith("__belowLOD")]
    xcols = [c for c in xcols if pd.api.types.is_numeric_dtype(X[c])]

    ycols = [c for c in Y.columns if c not in ID]
    # 目标里缺失太多的维度直接跳过（并在报告里写出来）
    keep = [c for c in ycols if Y[c].notna().mean() >= 0.9]
    dropped = [c for c in ycols if c not in keep]

    Xm = X[xcols].to_numpy(float)
    Ym = Y[keep].to_numpy(float)
    return Xm, Ym, xcols, keep, dropped


# ---------------------------------------------------------------- 主流程
def run(X: pd.DataFrame, Y: pd.DataFrame, out_dir: Path, tag: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    Xm, Ym, xcols, ycols, dropped = split_xy(X, Y, DROP_SUMS, KEEP_LOD_FLAGS)
    n = len(Xm)
    print(f"[{tag}] 样本 {n}，特征 {len(xcols)}，目标 {len(ycols)}"
          + (f"（跳过缺失过多的目标：{dropped}）" if dropped else ""))

    # 1) 用交叉验证挑 alpha（TODO 2：网格在这里改）
    best_a, curve = best_alpha_curve(Xm, Ym, ALPHAS, K_FOLD, SEED)
    pd.DataFrame(curve, columns=["alpha", "mean_r2"]).to_csv(
        out_dir / "q1_alpha_curve.csv", index=False)
    print(f"[{tag}] 交叉验证选出的 alpha = {best_a:g}"
          f"（对应平均 R² = {dict(curve)[best_a]:.3f}）")

    # 2) 基线 vs 线性模型 vs 树模型（同一套折，公平比较）
    pred_base = np.zeros_like(Ym)
    pred_ridge = np.full_like(Ym, np.nan)
    pred_tree = np.full_like(Ym, np.nan)
    pred_gb = np.full_like(Ym, np.nan)
    for tr, te in kfold(n, K_FOLD, SEED):
        # 基线：直接猜训练集的平均值 —— 任何模型都必须打赢它
        pred_base[te] = Ym[tr].mean(axis=0)
        # 线性：先标准化（只用训练折），再岭回归
        Xtr_s, Xte_s = standardize(Xm[tr], Xm[te])
        # 嵌套交叉验证：alpha 只在外层训练折内部再切一层来选，
        # 外层考卷完全不参与调参（否则报出来的分数偏乐观）
        if NESTED_CV:
            a_use = best_alpha_curve(Xm[tr], Ym[tr], ALPHAS, K_FOLD, SEED)[0]
            alphas_used.append(a_use)
        else:
            a_use = best_a
        pred_ridge[te] = ridge_fit_predict(Xtr_s, Ym[tr], Xte_s, alpha=a_use)
        # 树：不标准化也行（树只看大小顺序），但标准化不伤害它
        pred_tree[te] = bagged_trees_fit_predict(Xtr_s, Ym[tr], Xte_s, **TREE_PARAMS)
        # 梯度提升：串行纠正残差，文献中通常最强
        pred_gb[te] = gradient_boosting_fit_predict(Xtr_s, Ym[tr], Xte_s, **GB_PARAMS)

    # 3) 逐维度指标 + 两种 0-6 映射的敏感性对比（TODO 3 / TODO 4）
    rows = []
    for j, name in enumerate(ycols):
        yt = Ym[:, j]
        yp_ridge, yp_tree = pred_ridge[:, j], pred_tree[:, j]
        lo, hi = np.nanmin(yt), np.nanmax(yt)
        g_true_a = grade_minmax(yt, lo, hi)
        g_pred_a = grade_minmax(yp_tree, lo, hi)
        g_true_b, g_pred_b = grade_rank(yt), grade_rank(yp_tree)
        rows.append(
            {
                "target": name,
                "r2_baseline": r2(yt, pred_base[:, j]),
                "r2_ridge": r2(yt, yp_ridge),
                "r2_tree": r2(yt, yp_tree),
                "r2_gb": r2(yt, pred_gb[:, j]),
                "rmse": rmse(yt, yp_tree),
                "spearman": spearman(yt, yp_tree),
                "acc1_minmax": acc_within_1(g_true_a, g_pred_a),
                "acc1_rank": acc_within_1(g_true_b, g_pred_b),
                "best_alpha": best_a,
            }
        )
    met = pd.DataFrame(rows).sort_values("r2_tree", ascending=False)
    met.to_csv(out_dir / "q1_metrics.csv", index=False)

    # 4) 预测表：树模型预测值 + 0-6 等级
    pred_df = pd.DataFrame(pred_tree, columns=[c + "__pred" for c in ycols])
    grade_a = np.column_stack([
        grade_minmax(pred_tree[:, j], np.nanmin(Ym[:, j]), np.nanmax(Ym[:, j]))
        for j in range(len(ycols))
    ])
    grade_df = pd.DataFrame(grade_a, columns=[c + "__grade" for c in ycols])
    out = pd.concat([Y[["beer"]].reset_index(drop=True), pred_df, grade_df], axis=1)
    out.to_csv(out_dir / "q1_pred.csv", index=False)

    # 5) 结论摘要
    print(f"\n[{tag}] 各维度平均 R²：基线 {met['r2_baseline'].mean():.3f}"
          f" → 岭回归 {met['r2_ridge'].mean():.3f}"
          f" → 随机森林 {met['r2_tree'].mean():.3f}"
          f" → 梯度提升 {met['r2_gb'].mean():.3f}"
          f"（论文同一任务的参考值 ≈ 0.21）")
    print(f"[{tag}] 平均 ±1 准确率：minmax {met['acc1_minmax'].mean():.3f}"
          f" / 分位数 {met['acc1_rank'].mean():.3f}")
    print(f"[{tag}] 最好 3 个维度：{met['target'].head(3).tolist()}")
    print(f"[{tag}] 最差 3 个维度：{met['target'].tail(3).tolist()}")
    print(f"[{tag}] 输出 → {out_dir}")
    return met


def main():
    demo = "--demo" in sys.argv
    if demo:
        print("=" * 68)
        print("⚠️  演示模式：未做量纲还原、未处理检出限，结果不可作为正式结果。")
        print("   目的只是让你**先看到完整流程跑通**，再回去把第二讲做好。")
        print("=" * 68)
        if DEMO_OUT.exists():
            shutil.rmtree(DEMO_OUT)   # 每次重跑先清掉上一次的临时输出
        X, Y = load_demo()
        run(X, Y, DEMO_OUT, "demo")
    else:
        got = load_clean()
        if got is None:
            print("找不到 artifacts/X_clean.csv 或 Y_clean.csv。")
            print("先完成第二讲，或者用 `python code/q1_skeleton.py --demo` 先跑通流程。")
            return
        X, Y = got
        run(X, Y, ART, "q1")

    print("\n下一步（这些是评分点，代码替你做不了）：")
    print("  TODO 3：你选哪个映射当主方案？理由一句话写进论文")
    print("  TODO 4：两种映射的 ±1 准确率差多少？结论会不会变？")
    print("  TODO 5：最好/最差的维度分别是什么？用化学常识解释为什么")


if __name__ == "__main__":
    main()

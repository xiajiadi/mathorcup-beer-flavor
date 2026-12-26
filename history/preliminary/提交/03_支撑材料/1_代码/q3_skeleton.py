"""
第五讲 脚手架：问题 3 —— 条件生成、感官画像、跨风格迁移
==========================================================

用法：
    python code/q3_skeleton.py            # 正式：读 artifacts/ 里清洗好的数据
    python code/q3_skeleton.py --demo     # 演示：直接读附件（只为通流程）

产物（正式模式）：
    artifacts/q3_generated.csv        生成的三款风格化合物谱（标准化空间）
    artifacts/q3_metrics.csv          生成质量的三个指标（W1 / MMD / 越界率）
    artifacts/q3_transfer.csv         迁移结果 + 缺陷合规表
    artifacts/q3_sensory_profile.csv  迁移前后的感官画像（46 维）

三步工序：
    1. 生成   —— 按风格采样（高斯 + 协方差收缩；样本少的风格退回自助重采样）
    2. 画像   —— 把生成的化合物谱喂给问题 1 的模型，得到感官分
    3. 迁移   —— 源风格的每一款酒，按矩匹配搬到目标风格，再压缺陷
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import ART, ATT, REF, TMP  # noqa: E402
from tiny_gen import (  # noqa: E402
    enforce_defects, mmd_rbf, sample_style, style_stats, transfer_style, w1_distance,
)
from tiny_ml import bagged_trees_fit_predict  # noqa: E402

ID = ["beer", "beer_id", "tasting_category_fine"]
DEMO_OUT = TMP / "q3_demo"

# ---------------------------------------------------------------- 可调参数
# TODO 1 —— 生成哪几个风格？各生成多少条？
GEN_STYLES = ["Tripel", "Kriek", "Lambic"]
N_PER_STYLE = 100

# 迁移：把 SOURCE 风格的每款真实啤酒，迁移成 TARGET 风格
SOURCE_STYLE = "Pils/Lager"
TARGET_STYLE = "Tripel"

# TODO 2 —— 缺陷化合物的上限怎么定？
#   "p95"       = 用目标风格该化合物的 P95 当上限（稳健，但严格说不是感官阈值）
#   "threshold" = 用 8.xlsx 的真实感知阈值（严谨，但**必须先做完第二讲把单位搞对**，
#                 否则 1.csv 里该列是 log10 还是线性都不知道，比出来的数是废的）
DEFECT_MODE = "p95"

# 题目点名的 5 个缺陷里，4 个有化合物列（第 5 个 stale_hops 是感官项）
DEFECT_COLS = ["DMS", "X2.3.butanedione", "X4VG", "X.E..2.nonenal"]
DEFECT_SENSORY = ["dms", "diacetyl", "X4vg", "t2n", "stale_hops"]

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
    X = chem[["beer", "tasting_category_fine"] + feat].copy()
    X[feat] = X[feat].apply(pd.to_numeric, errors="coerce")
    X[feat] = X[feat].fillna(X[feat].median())
    Y = sens[["beer"] + [c for c in sens.columns if c not in ID]].copy()
    return X, Y


def zscore(M):
    mu = M.mean(axis=0)
    sd = M.std(axis=0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return (M - mu) / sd, mu, sd


# ---------------------------------------------------------------- 主流程
def run(X, Y, out_dir: Path, tag: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    feat = [c for c in X.columns if c not in ID]
    tcols = [c for c in Y.columns if c not in ID]
    Xm = X[feat].to_numpy(float)
    Ym = Y[tcols].to_numpy(float)
    styles = X["tasting_category_fine"].astype(str).to_numpy()

    Z, mu_g, sd_g = zscore(Xm)
    st = style_stats(Z, styles)
    sizes = {s: n for s, (_, _, n) in st.items()}
    print(f"[{tag}] 风格数 {len(sizes)}；样本最少的 3 个："
          + ", ".join(f"{s}({n})" for s, n in sorted(sizes.items(), key=lambda t: t[1])[:3]))

    # 先训练一个"感官评价器"（复有问题 1 的模型），后面给生成结果打分
    print(f"[{tag}] 训练感官评价器（树模型，231 维 → {len(tcols)} 维）…")
    rng = np.random.default_rng(SEED)

    # ---- 1) 按风格生成 -------------------------------------------
    gen_rows, met_rows = [], []
    for s in GEN_STYLES:
        if s not in st:
            print(f"[{tag}] 跳过 {s}：没有这个风格")
            continue
        method = "gauss" if st[s][2] >= 5 else "bootstrap"
        G = sample_style(Z, styles, s, N_PER_STYLE, rng=rng.integers(1 << 30), method=method)
        real = Z[styles == s]
        w1 = np.nanmean([w1_distance(G[:, j], real[:, j]) for j in range(Z.shape[1])])
        mmd = mmd_rbf(G, real)
        lo, hi = real.min(axis=0), real.max(axis=0)
        oob = float(np.mean((G < lo - 1e-9) | (G > hi + 1e-9)))
        met_rows.append({"style": s, "n_real": int(len(real)), "method": method,
                         "w1_mean": round(float(w1), 4), "mmd": round(float(mmd), 5),
                         "out_of_range": round(oob, 4)})
        print(f"[{tag}] 生成 {s:8s}（真实 {len(real):3d} 条，方法 {method:9s}）"
              f"  平均 W1={w1:.3f}  MMD={mmd:.5f}  越界率={oob:.1%}")
        for i in range(len(G)):
            gen_rows.append({"style": s, "sample": i, **dict(zip(feat, G[i]))})

    pd.DataFrame(gen_rows).to_csv(out_dir / "q3_generated.csv", index=False)
    met = pd.DataFrame(met_rows)
    met.to_csv(out_dir / "q3_metrics.csv", index=False)

    # ---- 2) 迁移 --------------------------------------------------
    if SOURCE_STYLE not in st or TARGET_STYLE not in st:
        print(f"[{tag}] 跳过迁移：缺少 {SOURCE_STYLE} 或 {TARGET_STYLE}")
        return met

    src_idx = np.where(styles == SOURCE_STYLE)[0]
    Z_src = Z[src_idx]
    Z_new = transfer_style(Z_src, st[SOURCE_STYLE], st[TARGET_STYLE])

    # 缺陷上限
    caps = {}
    for d in DEFECT_COLS:
        if d not in feat:
            continue
        j = feat.index(d)
        if DEFECT_MODE == "p95":
            caps[d] = float(np.percentile(Z[styles == TARGET_STYLE][:, j], 95))
        # "threshold" 模式：需要先把阈值换算到 z 空间，留给你做完第二讲再实现
    Z_fix, n_fixed = enforce_defects(Z_new, Z_src, feat, [d for d in DEFECT_COLS if d in feat], caps)

    # 迁移质量
    real_t = Z[styles == TARGET_STYLE]
    mmd_new = mmd_rbf(Z_fix, real_t)
    mmd_before = mmd_rbf(Z_src, real_t)
    print(f"[{tag}] 迁移 {SOURCE_STYLE} → {TARGET_STYLE}（{len(Z_src)} 款）")
    print(f"       与真实 {TARGET_STYLE} 的 MMD：迁移前 {mmd_before:.5f} → 迁移后 {mmd_new:.5f}"
          f"（越小越像）")

    # ---- 3) 感官画像 ---------------------------------------------
    # 用真实数据训练，再给"源样本 / 迁移后"分别打分
    pred_src = bagged_trees_fit_predict(Z, Ym, Z_src, n_trees=40, max_depth=6, seed=SEED)
    pred_new = bagged_trees_fit_predict(Z, Ym, Z_fix, n_trees=40, max_depth=6, seed=SEED)
    prof = pd.DataFrame({
        "target": tcols,
        "sensory_src": pred_src.mean(axis=0).round(4),
        "sensory_after": pred_new.mean(axis=0).round(4),
    })
    prof["delta"] = (prof["sensory_after"] - prof["sensory_src"]).round(4)
    prof.to_csv(out_dir / "q3_sensory_profile.csv", index=False)

    # 缺陷合规：化学侧 + 感官侧各看一遍
    # 判据统一为：迁移后的值 ≤ max(源样本自己的值, 目标风格的正常水平)
    #   —— 允许"往目标风格靠"，但不许超过目标风格的正常范围，也不许比原来更差
    pred_real_t = bagged_trees_fit_predict(Z, Ym, Z[styles == TARGET_STYLE],
                                           n_trees=40, max_depth=6, seed=SEED)
    rows = []
    for d in DEFECT_COLS:
        if d not in feat:
            continue
        j = feat.index(d)
        src_max = float(Z_src[:, j].max())
        tgt_p95 = float(np.percentile(Z[styles == TARGET_STYLE][:, j], 95))
        allowed = max(src_max, tgt_p95)
        after = float(Z_fix[:, j].max())
        rows.append({"缺陷": d, "源最大值": round(src_max, 3),
                     "目标P95": round(tgt_p95, 3), "允许上限": round(allowed, 3),
                     "迁移后最大值": round(after, 3),
                     "压回样本数": n_fixed.get(d, 0),
                     "合规": "是" if after <= allowed + 1e-9 else "否"})
    for d in DEFECT_SENSORY:
        if d not in tcols:
            continue
        k = tcols.index(d)
        src_max = float(pred_src[:, k].max())
        tgt_p95 = float(np.percentile(pred_real_t[:, k], 95))
        allowed = max(src_max, tgt_p95)
        after = float(pred_new[:, k].max())
        rows.append({"缺陷": f"{d}（感官）", "源最大值": round(src_max, 3),
                     "目标P95": round(tgt_p95, 3), "允许上限": round(allowed, 3),
                     "迁移后最大值": round(after, 3), "压回样本数": "-",
                     "合规": "是" if after <= allowed + 1e-9 else "否"})
    chk = pd.DataFrame(rows)
    chk.to_csv(out_dir / "q3_transfer.csv", index=False)
    print(f"[{tag}] 缺陷合规检查（判据：迁移后 ≤ max(源, 目标P95)）：")
    for _, r in chk.iterrows():
        print(f"       {str(r['缺陷']):16s} 源 {r['源最大值']:>7}  目标P95 {r['目标P95']:>7}"
              f"  上限 {r['允许上限']:>7}  →  迁移后 {r['迁移后最大值']:>7}  {r['合规']}")
    n_bad = int((chk["合规"] != "是").sum())
    print(f"[{tag}] 合规 {len(chk) - n_bad}/{len(chk)}"
          + ("（全部通过）" if n_bad == 0 else f"，{n_bad} 项超标需要解释"))

    top = prof.reindex(prof["delta"].abs().sort_values(ascending=False).index).head(5)
    print(f"[{tag}] 感官画像变化最大的 5 个维度：")
    for _, r in top.iterrows():
        print(f"       {r['target']:16s} {r['sensory_src']:>7.3f} → {r['sensory_after']:>7.3f}"
              f"  (Δ={r['delta']:+.3f})")
    print(f"[{tag}] 输出 → {out_dir}")
    return met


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
            print("先完成第二讲，或用 `python code/q3_skeleton.py --demo` 先跑通流程。")
            return
        X, Y = got
        run(X, Y, ART, "q3")

    print("\n接下来是评分点（代码替你做不了）：")
    print("  TODO 1：为什么选这几个风格？样本够不够？写进论文")
    print("  TODO 2：缺陷上限用 P95 还是真实阈值？说清口径，并交代单位怎么核对的")
    print("  TODO 3：迁移后的感官画像变化是否符合 Tripel 的化学常识？（对照速查表）")


if __name__ == "__main__":
    main()

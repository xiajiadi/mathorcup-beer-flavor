"""
补充分析二：化学可感知性（OAV）与超参敏感性
============================================

补的是任务说明书第 10 章的 P2、P3：

    P2  每个 Top-1 的 OAV 论证
        把"统计上重要"翻译成"化学上人能不能闻到"
        OAV = 实测浓度 ÷ 感知阈值；OAV>1 表示可被感知

    P3  树模型超参敏感性
        证明 depth=6、n_estimators=80 不是随手定的

产物：
    x4_oav.csv      每个 Top-1 的阈值、OAV 中位数、超标比例
    x5_hyperparam.csv  随机森林深度 / 梯度提升轮数 的 R² 变化
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import ART, ATT  # noqa: E402
from tiny_ml import (  # noqa: E402
    bagged_trees_fit_predict, gradient_boosting_fit_predict, kfold, r2,
    standardize,
)

ID = ["beer", "beer_id", "tasting_category_fine"]


# ------------------------------------------------------------------
# P2：OAV（Odor Activity Value）
# ------------------------------------------------------------------
def oav():
    X = pd.read_csv(ART / "X_clean.csv")
    top = pd.read_csv(ART / "q2_top3.csv")
    thr = pd.read_excel(ATT / "8.xlsx", sheet_name="Sensory thresholds")
    cal = pd.read_excel(ATT / "8.xlsx", sheet_name="Calibrated chemical dataset")
    scale = pd.read_csv(ART / "scale_table.csv").set_index("col")["scale"]

    def norm(s):
        s = str(s).lower()
        for k, v in {"α": "alpha", "β": "beta", "γ": "gamma"}.items():
            s = s.replace(k, v)
        return re.sub(r"[^a-z0-9]", "", s)

    thr_by = {}
    for _, r in thr.iterrows():
        for key in ("field_name_R", "field_name_python", "chemical_name"):
            if isinstance(r.get(key), str):
                thr_by[norm(r[key])] = (r.get("threshold_mean"), r.get("unit"),
                                        r.get("chemical_name"))

    # 只对"在校准表里有真值"的化合物做 OAV，单位才可信
    trustworthy = set(cal.columns)

    rows = []
    seen = set()
    for _, r in top.iterrows():
        if r["rank"] != 1:
            continue
        comp = r["compound"]
        if comp in seen:
            continue
        seen.add(comp)
        info = thr_by.get(norm(comp))
        if info is None or not np.isfinite(info[0] or np.nan):
            rows.append({"target": r["target"], "compound": comp,
                         "unit_ok": "无阈值", "threshold": np.nan,
                         "oav_median": np.nan, "frac_gt1": np.nan})
            continue
        val, unit, _ = info
        # X_clean 里 log10 列已换算成线性，与阈值同单位；线性列原样
        v = X[comp].to_numpy(float)
        oav_v = v / float(val)
        rows.append({
            "target": r["target"], "compound": comp,
            "unit_ok": "在校准表" if comp in trustworthy else "单位未核",
            "threshold": round(float(val), 6),
            "oav_median": round(float(np.nanmedian(oav_v)), 3),
            "frac_gt1": round(float(np.nanmean(oav_v > 1)), 3),
        })
    df = pd.DataFrame(rows)
    df.to_csv(ART / "x4_oav.csv", index=False)

    print("\n【P2】Top-1 的 OAV（可感知程度）")
    ok = df[df["unit_ok"] == "在校准表"]
    print(f"  46 个维度共 {len(df)} 个不同 Top-1；其中 {len(ok)} 个的化合物"
          f"在校准表内有真值（单位可信）")
    if len(ok):
        print(f"  {'维度':<18s}{'化合物':<26s}{'阈值':>10s}{'OAV中位':>9s}{'超标比例':>9s}")
        for _, r in ok.sort_values("oav_median", ascending=False).head(10).iterrows():
            print(f"  {str(r['target'])[:16]:<18s}{str(r['compound'])[:24]:<26s}"
                  f"{r['threshold']:>10.4g}{r['oav_median']:>9.2f}{r['frac_gt1']:>9.1%}")
    print("  读法：OAV 中位数 >1 说明这个化合物在这批酒里普遍达到可感知浓度，")
    print("        '统计上重要' 与 '化学上闻得到' 两件事一致；")
    print("        OAV 远小于 1 却排第一，说明可能是共表达标记或混淆变量，需要解释。")
    return df


# ------------------------------------------------------------------
# P3：超参敏感性
# ------------------------------------------------------------------
def hyperparam():
    X = pd.read_csv(ART / "X_clean.csv")
    Y = pd.read_csv(ART / "Y_clean.csv")
    # 与主模型一致：排除 __belowLOD 指示列（主模型用 227 个特征）
    cols = [c for c in X.columns if c not in ID and not c.endswith('__belowLOD')]
    ycols = [c for c in Y.columns if c not in ID]
    Xm = X[cols].to_numpy(float)
    Ym = Y[ycols].to_numpy(float)

    rows = []
    for depth in [3, 4, 6, 8]:
        pred = np.full_like(Ym, np.nan)
        for tr, te in kfold(len(Xm), 5, 42):
            Xtr, Xte = standardize(Xm[tr], Xm[te])
            pred[te] = bagged_trees_fit_predict(Xtr, Ym[tr], Xte, n_trees=60,
                                                max_depth=depth, min_leaf=5, seed=42)
        rows.append({"模型": "随机森林", "参数": f"max_depth={depth}",
                     "平均R2": round(float(np.nanmean(
                         [r2(Ym[:, j], pred[:, j]) for j in range(Ym.shape[1])])), 3)})

    for n_est in [40, 80, 120]:
        pred = np.full_like(Ym, np.nan)
        for tr, te in kfold(len(Xm), 5, 42):
            Xtr, Xte = standardize(Xm[tr], Xm[te])
            pred[te] = gradient_boosting_fit_predict(Xtr, Ym[tr], Xte,
                                                     n_estimators=n_est, lr=0.1,
                                                     max_depth=3, min_leaf=10, seed=42)
        rows.append({"模型": "梯度提升", "参数": f"n_estimators={n_est}",
                     "平均R2": round(float(np.nanmean(
                         [r2(Ym[:, j], pred[:, j]) for j in range(Ym.shape[1])])), 3)})
    df = pd.DataFrame(rows)
    df.to_csv(ART / "x5_hyperparam.csv", index=False)
    print("\n【P3】超参敏感性")
    print(df.to_string(index=False))
    print("  读法：若某参数变化时 R² 基本不变 → 说明结果不依赖该参数，")
    print("        我们在论文里就能说'结论对该超参不敏感'。")
    return df


if __name__ == "__main__":
    oav()
    hyperparam()
    print("\n完成。x4_oav.csv、x5_hyperparam.csv 已写入 artifacts/")

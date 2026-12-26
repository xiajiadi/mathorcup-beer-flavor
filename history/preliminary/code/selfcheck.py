"""
交作业前的自检脚本
==================

用法：python code/selfcheck.py

它只检查"格式和常识"，不告诉你正确答案。
任何一项 FAIL，回去改 pipeline，不要绕过它。
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from _paths import ART, ATT

OUT = ART

results = []


def check(name, ok, detail=""):
    results.append((name, "PASS" if ok else "FAIL", detail))


def warn(name, detail):
    results.append((name, "WARN", detail))


def main():
    # ---------- 0. 必需文件 ----------
    need = ["X_clean.csv", "Y_clean.csv", "data_dict.csv", "lod_table.csv", "scale_table.csv"]
    missing = [f for f in need if not (OUT / f).exists()]
    check("产物文件齐全", not missing, "缺: " + ", ".join(missing) if missing else "5/5")
    if missing:
        report()
        return

    # ---------- 1. 原始列数（用来当基准） ----------
    raw = pd.read_csv(ATT / "1.csv")
    raw_num = [c for c in raw.columns if c not in ("beer", "beer_id", "tasting_category_fine")]

    # ---------- 2. X_clean ----------
    X = pd.read_csv(OUT / "X_clean.csv")
    check("X 行数 = 250", len(X) == 250, f"实际 {len(X)}")
    id_ok = all(c in X.columns for c in ("beer", "beer_id", "tasting_category_fine"))
    check("X 保留三列标识", id_ok, "")
    num = X.select_dtypes(include=[np.number])
    check("X 无 NaN", int(num.isna().sum().sum()) == 0, f"NaN = {int(num.isna().sum().sum())}")
    inf_n = int(np.isinf(num.to_numpy(dtype=float)).sum())
    check("X 无 inf", inf_n == 0, f"inf = {inf_n}")

    n_cols = len([c for c in X.columns if c not in ("beer", "beer_id", "tasting_category_fine")])
    check("X 特征列数 >= 150", n_cols >= 150, f"实际 {n_cols}（原始 {len(raw_num)}，筛掉太多要解释）")

    # 量纲事故检测：把线性列又取了 10 次方，会长出天文数字
    # 注意：必须排除标识列 —— beer_id 本身就是 5e12 量级的编号，不是"事故"
    feat_cols = [c for c in num.columns if c not in ("beer", "beer_id")]
    big = [c for c in feat_cols if num[c].max() > 1e6]
    if big:
        warn("疑似量纲事故",
             f"{len(big)} 个特征列的数值 > 1e6，例如 {big[:3]}；"
             f"很可能是对'已经是线性'的列又取了 10^x（详见第二讲 §2 第 1 步）")
    else:
        check("量纲无明显事故", True, "无特征列超过 1e6")

    # 近零方差：某一取值占比过高，说明这列基本是常数（多半是检出限哨兵）
    flat = []
    for c in feat_cols:
        vc = num[c].value_counts(normalize=True)
        if len(vc) and vc.iloc[0] > 0.95:
            flat.append((c, round(float(vc.iloc[0]), 3)))
    if flat:
        warn("近零方差列",
             f"{len(flat)} 列的同一取值占比 > 95%，例如 {[f'{c}({p})' for c, p in flat[:3]]}；"
             f"这类列几乎不含信息，考虑删掉或只用它的 0/1 指示列")
    else:
        check("无明显近零方差列", True, "")

    # ---------- 3. Y_clean ----------
    Y = pd.read_csv(OUT / "Y_clean.csv")
    check("Y 行数 = 250", len(Y) == 250, f"实际 {len(Y)}")
    ycols = [c for c in Y.columns if c not in ("beer", "beer_id", "tasting_category_fine")]
    check("Y 维度 = 46（44 也接受）", len(ycols) in (44, 46), f"实际 {len(ycols)}")
    check("Y 无 NaN", int(Y[ycols].isna().sum().sum()) == 0, f"NaN = {int(Y[ycols].isna().sum().sum())}")
    ymin, ymax = float(Y[ycols].min().min()), float(Y[ycols].max().max())
    if -10 <= ymin and ymax <= 20:
        check("Y 值域合理", True, f"[{ymin:.2f}, {ymax:.2f}]（标准化值或 0-6 都算通过）")
    else:
        check("Y 值域合理", False, f"[{ymin:.2f}, {ymax:.2f}] 超出 [-10, 20]，映射可能错了")

    # ---------- 4. 数据字典 ----------
    dd = pd.read_csv(OUT / "data_dict.csv")
    check("字典覆盖全部原始列", set(dd["col"]) >= set(raw.columns), f"字典 {len(dd)} 行 / 原始 {len(raw.columns)} 列")
    # 标识列本来就没有"量纲"，不参与这一项
    idc = ("beer", "beer_id", "tasting_category_fine")
    dd_feat = dd[~dd["col"].isin(idc)]
    unknown = dd_feat[dd_feat["scale"].astype(str).isin(["?", "nan"])]
    check("每个特征列都判定了量纲", len(unknown) == 0,
          f"未判定 {len(unknown)} 列: {list(unknown['col'][:5])}" if len(unknown) else
          f"{len(dd_feat)} 个特征列全部已判定")

    # ---------- 5. LOD 表 ----------
    lod = pd.read_csv(OUT / "lod_table.csv")
    check("LOD 表非空", len(lod) >= 10, f"{len(lod)} 行")
    if "lod_value" in lod.columns:
        has_main = (lod["lod_value"].round(6) == -1.817819).any()
        check("抓到 -1.81781854 这个填充值", has_main, "它应该出现在至少一列里")

    # ---------- 6. 提醒项（无法自动判定，靠自觉） ----------
    warn("交叉验证防泄漏", "填补/标准化必须放进 Pipeline，只在训练折上 fit；否则报出来的分数是假的")
    warn("随机种子", "所有模型都要固定 random_state，并在论文里写明")
    warn("0-6 分级", "如果直接把标准化值四舍五入当 0-6，请回到第一讲 §3.4 重新想映射")

    report()


def report():
    print()
    print(f"{'检查项':<34}{'结果':<8}说明")
    print("-" * 96)
    for name, status, detail in results:
        print(f"{name:<34}{status:<8}{detail}")
    print("-" * 96)
    n_fail = sum(1 for _, s, _ in results if s == "FAIL")
    n_warn = sum(1 for _, s, _ in results if s == "WARN")
    print(f"合计：{len(results)} 项，FAIL {n_fail}，WARN {n_warn}")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()

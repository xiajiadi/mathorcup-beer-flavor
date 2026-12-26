r"""
第二讲：数据清洗管线
====================

用法（在本文件夹下）：
    & $py code\pipeline_skeleton.py      # 生成 artifacts/ 里 5 个文件
    & $py code\selfcheck.py              # 自检，应全 PASS

【AI 辅助声明】
本文件中 decide_scale / to_linear / detect_lod / mark_lod / impute /
pick_features / build_targets 七个函数的代码由 AI 工具辅助编写
（DeepSeek，2026-10-26）；判定规则、方案选择与结果解释由参赛队讨论确定。
详见支撑材料《AI 工具使用详情说明》。

每一步在做什么（论文"数据处理"一节的骨架）：
    1. decide_scale  —— 逐列判定 log10 / linear（屏蔽检出限哨兵后再看正负）
    2. to_linear     —— 统一换算成线性浓度；4 个加和列不参与建模
    3. detect_lod    —— 找出每列"低于检出限"被填进去的那个常数
    4. mark_lod      —— 为这些位置加 0/1 指示列（保留"低浓度"这一方向信息）
    5. impute        —— 剩下的真缺失用中位数补
    6. pick_features —— 删常数列、近零方差列、完全重复列
    7. build_targets —— 按 3.xlsx 的 46 个项目拼标签（乙醛从 7.csv 跨源替代）
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from _paths import ART, ATT

OUT = ART

ID_COLS = ["beer", "beer_id", "tasting_category_fine"]
SUM_COLS = ["esters_sum", "aroma_hops_sum", "acids_sum", "sulfur_sum"]


# ----------------------------------------------------------------------
# 第 0 步：读数据
# ----------------------------------------------------------------------
def load_raw():
    """把 8 个附件里要用的部分读进来，返回一个 dict。"""
    x8 = ATT / "8.xlsx"
    return {
        "chem": pd.read_csv(ATT / "1.csv"),
        "corr": pd.read_csv(ATT / "2.csv", index_col=0),
        "sens4": pd.read_csv(ATT / "4.csv"),
        "sens7": pd.read_csv(ATT / "7.csv"),
        "cal": pd.read_excel(x8, sheet_name="Calibrated chemical dataset"),
        "thr": pd.read_excel(x8, sheet_name="Sensory thresholds"),
        "names": pd.read_excel(x8, sheet_name="Sensory names"),
    }


# ----------------------------------------------------------------------
# 第 1 步：逐列判定"这一列到底取没取对数"（比较器）
# ----------------------------------------------------------------------
def compare_scales(chem, cal):
    """对 1.csv 和"校准浓度表"里同名的数值列，各算两个相对误差：

        rel_err_log10  : 假设这一列是 log10  →  用 10**x 和校准浓度比
        rel_err_linear : 假设这一列已是线性  →  用 x     和校准浓度比

    哪个误差接近 0，这一列就是哪种量纲。
    """
    skip = set(ID_COLS)
    cols = [
        c for c in cal.columns
        if c in chem.columns and c not in skip
        and pd.api.types.is_numeric_dtype(chem[c])
        and pd.api.types.is_numeric_dtype(cal[c])
    ]
    m = chem[["beer"] + cols].merge(
        cal[["beer"] + cols], on="beer", suffixes=("_chem", "_cal")
    )
    rows = []
    for c in cols:
        a = m[c + "_chem"].to_numpy(dtype=float)
        b = m[c + "_cal"].to_numpy(dtype=float)
        ok = np.isfinite(a) & np.isfinite(b) & (np.abs(b) > 1e-12)
        if ok.sum() < 10:
            continue
        with np.errstate(over="ignore", invalid="ignore"):
            rel_log = np.median(np.abs(10.0 ** a[ok] - b[ok]) / np.abs(b[ok]))
        rel_lin = np.median(np.abs(a[ok] - b[ok]) / np.abs(b[ok]))
        rows.append({"col": c, "rel_err_log10": float(rel_log),
                     "rel_err_linear": float(rel_lin), "n": int(ok.sum())})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# 第 2 步：统一到线性浓度
# ----------------------------------------------------------------------
def _sentinels(v: pd.Series, min_count: int = 10, min_frac: float = 0.02) -> set:
    """找出这一列的"检出限哨兵值"：重复出现很多次的同一个数。

    判据是"重复次数多"，不是"数值小"——真实测量几乎不会重复到小数点后十位。
    """
    vc = v.value_counts()
    thr = max(min_count, int(min_frac * len(v)))
    return set(vc[vc >= thr].index)


def decide_scale(cmp, chem, tol=1e-4, log_max=5.0):
    """给每一列打上 'log10' / 'linear'。

    判定顺序（强 → 弱）：
      ① 有校准真值的列：10^x 对得上 → log10；原值对得上 → linear
      ② 4 个加和列：单独存放，按线性处理，不参与建模
      ③ 其余列：**先屏蔽哨兵**，剩下的还有负数 → 再检查数量级：
         该列最大值 ≤ log_max 才判 log10，否则判 linear

    为什么第 ③ 步要加"数量级"这一道：
      实测那 37 个真有 log10 的列，原始最大值最大只到 3.9；
      而若只看"有没有负数"，会有 77 列被误判成 log10（它们的最大值在 5.4~9.6），
      一取 10^x 就变成 10^5~10^9 —— 数值全炸，但程序不报错。
      所以用"参照真值列的数量级"再筛一道，这是本文的判定依据。
    """
    sd = {r.col: (r.rel_err_log10, r.rel_err_linear) for r in cmp.itertuples()}
    rows = []
    for c in chem.columns:
        if c in ID_COLS:
            continue
        v = pd.to_numeric(chem[c], errors="coerce").dropna()
        if c in SUM_COLS:
            s = "linear"
        elif c in sd and sd[c][0] < tol:
            s = "log10"
        elif c in sd and sd[c][1] < tol:
            s = "linear"
        elif len(v) == 0:
            s = "linear"
        else:
            v2 = v[~v.isin(_sentinels(v))]
            if len(v2) and v2.min() < 0 and v2.max() <= log_max:
                s = "log10"
            else:
                s = "linear"
        rows.append({"col": c, "scale": s})
    return pd.DataFrame(rows)


def to_linear(chem, scale):
    """统一换算成线性浓度。加和列不进模型（它们的加和应该在加和空间做）。"""
    s = dict(zip(scale["col"], scale["scale"]))
    out = chem[[c for c in ID_COLS if c in chem.columns]].copy()
    feat = [c for c in chem.columns if c not in ID_COLS and c not in SUM_COLS]
    for c in feat:
        v = pd.to_numeric(chem[c], errors="coerce")
        out[c] = (10.0 ** v) if s.get(c) == "log10" else v
    return out


# ----------------------------------------------------------------------
# 第 3 步：检出限
# ----------------------------------------------------------------------
def detect_lod(chem_lin, min_frac=0.05):
    """找出每一列"低于检出限"时被填进去的那个常数。"""
    rows = []
    for c in chem_lin.columns:
        if c in ID_COLS or c in SUM_COLS:
            continue
        v = pd.to_numeric(chem_lin[c], errors="coerce").dropna()
        if len(v) < 10:
            continue
        vc = v.value_counts()
        val, cnt = float(vc.index[0]), int(vc.iloc[0])
        if cnt / len(v) > min_frac:
            rows.append({"col": c, "lod_value": val,
                         "lod_count": cnt, "lod_frac": cnt / len(v)})
    return pd.DataFrame(rows)


def mark_lod(X, lod):
    """为每个有哨兵的列加一列 `<col>__belowLOD`（0/1），原值保留。

    为什么保留原值：哨兵代表"低于检出限"，是方向性信息；加一列指示变量后，
    模型既能用数值、也能用"这里到底测没测出来"。
    """
    X = X.copy()
    for c in X.columns:
        if c in ID_COLS:
            continue
        v = X[c]
        vc = v.value_counts()
        if len(vc) and vc.iloc[0] / len(v) > 0.05:
            X[c + "__belowLOD"] = (v == vc.index[0]).astype(int)
    return X


# ----------------------------------------------------------------------
# 第 4 步：缺失填补 + 特征筛选
# ----------------------------------------------------------------------
def impute(X):
    """中位数填补（真缺失，来自 1.csv 本身的空格）。

    注意：正式建模时这一步要放进交叉验证的 Pipeline 里，只用训练折的统计量，
    否则就是数据泄漏。这里是为了产出干净的数据表，所以先整表填。
    """
    num = [c for c in X.columns if c not in ID_COLS]
    X[num] = X[num].fillna(X[num].median())
    return X.fillna(0.0)


def pick_features(X):
    """删常数列、近零方差列（某值占比 > 99.5%）、完全重复列。"""
    feat = [c for c in X.columns if c not in ID_COLS]
    drop = []
    for c in feat:
        v = X[c]
        vc = v.value_counts(normalize=True)
        if len(vc) <= 1 or vc.iloc[0] > 0.995:
            drop.append(c)
    seen = {}
    for c in feat:
        if c in drop:
            continue
        key = hash(np.ascontiguousarray(X[c].to_numpy()).tobytes())
        if key in seen:
            drop.append(c)
        else:
            seen[key] = c
    report = pd.DataFrame({"dropped": drop})
    keep = [c for c in X.columns if c not in set(drop)]
    return X[keep], report


# ----------------------------------------------------------------------
# 第 5 步：构造 46 维感官标签
# ----------------------------------------------------------------------
TARGET_MAP = [
    # (标签名, 来源表, 来源列)
    ("A_malt_grain", "4", "A_malt_grain"), ("A_malt_bread", "4", "A_malt_bread"),
    ("A_malt_cara", "4", "A_malt_cara"), ("A_malt_burn", "4", "A_malt_burn"),
    ("A_hops_citrus", "4", "A_hops_citrus"), ("A_hops_tropical", "4", "A_hops_tropical"),
    ("A_hops_noble", "4", "A_hops_noble"), ("A_hops_woody", "4", "A_hops_woody"),
    ("A_esters_ethac", "4", "A_esters_ethac"), ("A_esters_isoaa", "4", "A_esters_isoaa"),
    ("A_esters_flower", "4", "A_esters_flower"), ("A_esters_fruity", "4", "A_esters_fruity"),
    ("body", "4", "body"), ("bitternes", "4", "bitternes"),
    ("co2", "4", "co2"), ("aftertaste", "4", "aftertaste"),
    ("dms", "4", "dms"), ("metallic", "4", "metallic"),
    ("X4vg", "4", "X4vg"), ("orange", "4", "orange"),
    ("coriander", "4", "coriander"), ("clove", "4", "clove"),
    ("overall", "4", "overall"),
    ("F_malt_grain", "4", "F_malt_grain"), ("F_malt_bread", "4", "F_malt_bread"),
    ("F_malt_cara", "4", "F_malt_cara"), ("F_malt_burn", "4", "F_malt_burn"),
    ("F_hops_citrus", "4", "F_hops_citrus"), ("F_hops_tropical", "4", "F_hops_tropical"),
    ("F_hops_noble", "4", "F_hops_noble"), ("F_hops_woody", "4", "F_hops_woody"),
    ("F_esters_ethac", "4", "F_esters_ethac"), ("F_esters_isoaa", "4", "F_esters_isoaa"),
    ("F_esters_flower", "4", "F_esters_flower"), ("F_esters_fruity", "4", "F_esters_fruity"),
    ("alcohol", "4", "alcohol"), ("sweetness", "4", "sweetness"),
    ("acidity", "4", "acidity"), ("t2n", "4", "t2n"),
    ("diacetyl", "4", "diacetyl"), ("stale_hops", "4", "stale_hops"),
    ("lactic", "4", "lactic"), ("acetic", "4", "acetic"),
    ("barnyard", "4", "barnyard"),
    ("aroma_acetaldehyde", "7", "aroma_acetaldehyde"),
    ("taste_acetaldehyde", "7", "taste_acetaldehyde"),
]


def build_targets(sens4, sens7):
    """拼出 250 × 46 的标签矩阵。

    44 项来自 4.csv（品评小组）；乙醛的两项 4.csv 里没有，跨源取自 7.csv
    （消费者数据），论文里必须声明这一点。
    """
    Y = pd.DataFrame({"beer": sens4["beer"].to_numpy()})
    rows = []
    for name, src, col in TARGET_MAP:
        tbl = sens4 if src == "4" else sens7
        Y[name] = tbl[col].to_numpy(float)
        rows.append({"target": name, "source": f"{src}.csv:{col}",
                     "note": "品评小组" if src == "4" else "消费者（跨源替代）"})
    Y = Y.fillna(Y.median())
    return Y, pd.DataFrame(rows)


# ----------------------------------------------------------------------
# 第 6 步：存档 + 数据字典
# ----------------------------------------------------------------------
def save_all(chem, X, Y, lod, scale, mapping):
    """把结果存到 artifacts/，selfcheck.py 会来检查。"""
    X.to_csv(OUT / "X_clean.csv", index=False)
    Y.to_csv(OUT / "Y_clean.csv", index=False)
    lod.to_csv(OUT / "lod_table.csv", index=False)
    scale.to_csv(OUT / "scale_table.csv", index=False)
    mapping.to_csv(OUT / "target_mapping.csv", index=False)

    scale_map = dict(zip(scale["col"], scale["scale"]))
    rows = []
    for c in chem.columns:
        if c in ID_COLS:
            kind = "ID"
        elif c in SUM_COLS:
            kind = "加和特征"
        else:
            kind = "化合物/理化"
        rows.append({"col": c, "kind": kind, "scale": scale_map.get(c, "?")})
    pd.DataFrame(rows).to_csv(OUT / "data_dict.csv", index=False)
    print(f"[OK] 已写入 {OUT}")


def main():
    d = load_raw()
    cmp = compare_scales(d["chem"], d["cal"])
    cmp.to_csv(OUT / "scale_compare.csv", index=False)
    print("=== 第 1 步：两种假设下的相对误差（前 10 行） ===")
    print(cmp.head(10).to_string(index=False))

    scale = decide_scale(cmp, d["chem"])
    print("\n=== 量纲判定结果 ===")
    print(scale["scale"].value_counts().to_string())

    X = to_linear(d["chem"], scale)
    print(f"\n换算到线性后：{X.shape[0]} 行 × {X.shape[1] - 3} 个特征")

    lod = detect_lod(d["chem"])
    print(f"\n=== 检出限 ===")
    print(f"识别出 {len(lod)} 个填充值，覆盖 {int(lod['lod_count'].sum())} 个格子"
          f"（占 250×231 个格子的 {int(lod['lod_count'].sum())/(250*231):.1%}）")
    if len(lod):
        top = lod.sort_values("lod_count", ascending=False).head(3)
        for _, r in top.iterrows():
            print(f"   {r['col']}: {r['lod_value']:.8f} 出现 {int(r['lod_count'])} 次")

    X = mark_lod(X, lod)
    print(f"\n加了 {sum(c.endswith('__belowLOD') for c in X.columns)} 个指示列")

    X = impute(X)
    X, drop = pick_features(X)
    print(f"\n=== 特征筛选 ===\n删除 {len(drop)} 列，保留 "
          f"{X.shape[1] - 3} 个特征")

    Y, mapping = build_targets(d["sens4"], d["sens7"])
    print(f"\n=== 标签 ===\n{Y.shape[0]} 行 × {Y.shape[1] - 1} 个维度"
          f"（其中 2 个乙醛维度跨源取自 7.csv）")

    save_all(d["chem"], X, Y, lod, scale, mapping)
    print("\n下一步：& $py code\\selfcheck.py")


if __name__ == "__main__":
    main()

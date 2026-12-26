"""
生成《风味化学速查表》（机器可读版）
=====================================

用法：python code/build_chem_reference.py

输入：附件/8.xlsx 的 "Sensory thresholds" + 附件/1.csv 的列名
输出：参考/风味化学速查表.csv

为什么要有这张表
----------------
问题 2 要求"化学合理性论证"，问题 3 要求"缺陷化合物不恶化"。
这两件事都需要回答三个问题：
    这个化合物是什么来源？（酵母/酒花/麦芽/野生菌/香料）
    它有没有感知阈值？实测浓度是不是超过阈值？
    它是不是异味/缺陷？陈化时是升还是降？

这些信息全在 8.xlsx 里，但字段是英文、分散在 11 列里。
这个脚本把它整理成一张能直接查、能直接进论文附录的表。
"""

from pathlib import Path

import pandas as pd

from _paths import ATT, REF

SOURCE_CN = {
    "Yeast": "酵母代谢",
    "Hops": "酒花",
    "Malt": "麦芽",
    "Wild flora": "野生菌群",
    "Spices": "香料",
    "Others": "其他/包装",
    "Internal standard solution": "内标（实验用，非啤酒成分）",
}

AGING_CN = {"increase": "陈化升高", "decrease": "陈化降低"}


def main():
    chem = pd.read_csv(ATT / "1.csv")
    thr = pd.read_excel(ATT / "8.xlsx", sheet_name="Sensory thresholds")

    # 名称对齐：8.xlsx 里有两套列名，1.csv 用的是 "X2.3.butanedione" 这种风格
    alias = {}
    for c in chem.columns:
        alias.setdefault(c.lower(), c)
        alias.setdefault(c.lower().replace(".", " "), c)
        alias.setdefault(c.lower().replace(".", "-"), c)

    def resolve(row):
        for key in ("field_name_R", "field_name_python", "chemical_name", "chemical_name_short"):
            v = row.get(key)
            if isinstance(v, str):
                for cand in (v.lower(), v.lower().replace(" ", "."), v.lower().replace("-", ".")):
                    if cand in alias:
                        return alias[cand]
        return None

    thr["列名_1csv"] = thr.apply(resolve, axis=1)

    out = pd.DataFrame(
        {
            "化合物英文名": thr["chemical_name"],
            "列名_1csv": thr["列名_1csv"],
            "来源": thr["origin_paper"].map(SOURCE_CN).fillna(thr["origin_paper"]),
            "单位": thr["unit"],
            "感知阈值": thr["threshold_mean"],
            "阈值中位数": thr["threshold_median"],
            "是否异味": thr["off_flavors"].notna().map({True: "是", False: ""}),
            "异味描述": thr["off_flavors"],
            "陈化趋势": thr["aging"].map(AGING_CN).fillna(""),
            "有校准浓度": thr["calibrated"].notna().map({True: "是", False: ""}),
        }
    )
    out = out.sort_values(["来源", "化合物英文名"], na_position="last")

    p = REF / "风味化学速查表.csv"
    out.to_csv(p, index=False, encoding="utf-8-sig")

    n_match = int(out["列名_1csv"].notna().sum())
    print(f"[OK] {p}")
    print(f"     共 {len(out)} 条；其中 {n_match} 条能在 1.csv 中找到实测列")
    print(f"     有感知阈值的 {int(out['感知阈值'].notna().sum())} 条，标记为异味的 {int((out['是否异味']=='是').sum())} 条")
    print("\n按来源统计（只算有实测列的）：")
    print(out.dropna(subset=["列名_1csv"])["来源"].value_counts().to_string())


if __name__ == "__main__":
    main()

"""
results_ledger.py —— 把 artifacts/ 里的结果汇总成"结果台账"
=============================================================

用法：
    python code/results_ledger.py

产物：
    artifacts/结果台账.md    —— 一页纸看完全部关键数字（写论文时照着抄）
    屏幕上同时打印"摘要可以直接引用的数字"

为什么要有它
------------
写论文时最容易犯的两个错误：
    ① 摘要里写 0.20，正文表里写 0.198，两处不一致；
    ② 写到一半忘了某个指标到底是多少，回头翻代码。
这个脚本让所有数字**只有一个来源**（artifacts/ 里的 csv），
你写任何一段都从台账里抄，就不会对不上。

⚠️ 它只做汇总，不做解释。哪张表说明什么、哪个数字该怎么讲，
   那是你的事（第六讲 §3 给了每章的"三件套"模板）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import ART  # noqa: E402

LINES = []


def say(s=""):
    LINES.append(s)
    print(s)


def read(name):
    p = ART / name
    if not p.exists():
        return None
    try:
        return pd.read_csv(p)
    except Exception:
        return None


def section(title):
    say()
    say(f"## {title}")
    say()


def main():
    say("# 结果台账")
    say()
    say("> 本文件由 `code/results_ledger.py` 自动生成，**所有数字只从这里取**，")
    say("> 不要手抄数字到别处，否则摘要与正文一定对不上。")

    missing = []
    key = []

    # ---------------- 数据处理 ----------------
    section("1. 数据处理（第二讲产物）")
    dd, lod, sc = read("data_dict.csv"), read("lod_table.csv"), read("scale_table.csv")
    if dd is not None and "scale" in dd:
        n_log = int((dd["scale"] == "log10").sum())
        n_lin = int((dd["scale"] == "linear").sum())
        say(f"- 数据字典：{len(dd)} 列，其中 log10 {n_log} 列、线性 {n_lin} 列")
        key.append(f"量纲：log10 {n_log} 列 / 线性 {n_lin} 列")
    else:
        missing.append("data_dict.csv")
    if lod is not None:
        cnt = None
        for c in ("lod_count", "次数", "count"):
            if c in lod:
                cnt = int(lod[c].sum())
                break
        say(f"- 检出限：识别 {len(lod)} 个填充值" + (f"，覆盖 {cnt} 个格子" if cnt else ""))
        key.append(f"检出限填充值 {len(lod)} 个")
    else:
        missing.append("lod_table.csv")
    if sc is None:
        missing.append("scale_table.csv")
    if dd is None and lod is None:
        say("- （第二讲的产物还没生成，这一节暂时是空的）")

    # ---------------- 问题 1 ----------------
    section("2. 问题 1：感官评分预测（第三讲产物）")
    q1 = read("q1_metrics.csv")
    if q1 is not None and "r2_tree" in q1.columns:
        say("| 指标 | 数值 |")
        say("|---|---|")
        rows = {
            "维度数": len(q1),
            "平均 R²（基线）": f"{q1['r2_baseline'].mean():.3f}",
            "平均 R²（线性/岭回归）": f"{q1['r2_ridge'].mean():.3f}",
            "平均 R²（树模型）": f"{q1['r2_tree'].mean():.3f}",
            "R² 中位数（树）": f"{q1['r2_tree'].median():.3f}",
            "R² 最高 / 最低（树）": f"{q1['r2_tree'].max():.3f} / {q1['r2_tree'].min():.3f}",
            "平均 Spearman（树）": f"{q1['spearman'].mean():.3f}",
            "平均 ±1 准确率（极值映射）": f"{q1['acc1_minmax'].mean():.3f}",
            "平均 ±1 准确率（分位数映射）": f"{q1['acc1_rank'].mean():.3f}",
        }
        for k, v in rows.items():
            say(f"| {k} | {v} |")
        best = q1.nlargest(3, "r2_tree")["target"].tolist()
        worst = q1.nsmallest(3, "r2_tree")["target"].tolist()
        say()
        say(f"- 预测最好的 3 个维度：{', '.join(best)}")
        say(f"- 最差的 3 个维度：{', '.join(worst)}")
        key.append(f"问题 1：树模型平均 R²={q1['r2_tree'].mean():.3f}，"
                   f"线性={q1['r2_ridge'].mean():.3f}，±1 准确率={q1['acc1_minmax'].mean():.3f}")
    else:
        missing.append("q1_metrics.csv")

    # ---------------- 问题 2 ----------------
    section("3. 问题 2：关键化合物识别（第四讲产物）")
    mods, top3, jac, stab = (read("q2_modules.csv"), read("q2_top3.csv"),
                             read("q2_method_jaccard.csv"), read("q2_stability.csv"))
    if mods is not None:
        real = mods[mods["module"] >= 0]
        say(f"- 图规模：{len(mods)} 个节点；有效模块 {real['module'].nunique()} 个，"
            f"未归类 {int((mods['module'] < 0).sum())} 个")
        key.append(f"问题 2：{len(mods)} 节点、{real['module'].nunique()} 个模块")
    else:
        missing.append("q2_modules.csv")
    if jac is not None:
        jc = [c for c in jac.columns if c.startswith("J_")]
        if jc:
            say(f"- 方法间 Top-3 Jaccard：{jac[jc].to_numpy().mean():.3f}")
            key.append(f"方法间 Jaccard={jac[jc].to_numpy().mean():.3f}")
    if stab is not None and "boot_freq_top1" in stab:
        say(f"- bootstrap Top-1 平均入选频率：{stab['boot_freq_top1'].mean():.3f}")
        low = stab[stab["boot_freq_top1"] < 0.5]
        say(f"- 频率 < 0.5 的维度：{len(low)} 个"
            + (f"（例如 {', '.join(low['target'].head(5))}）" if len(low) else ""))
        key.append(f"Top-1 入选频率={stab['boot_freq_top1'].mean():.3f}")
    if top3 is not None:
        say()
        say("| 感官维度 | Top-1 | 入选频率 |")
        say("|---|---|---|")
        for _, r in top3[top3["rank"] == 1].head(8).iterrows():
            say(f"| {r['target']} | {r['compound']} | {r['boot_freq']:.2f} |")
        say()
        say("（完整 46 行见 `q2_top3.csv`，论文附录可整表放）")

    # ---------------- 问题 3 ----------------
    section("4. 问题 3：生成与迁移（第五讲产物）")
    met, chk, prof = read("q3_metrics.csv"), read("q3_transfer.csv"), read("q3_sensory_profile.csv")
    if met is not None:
        say("| 生成风格 | 真实样本 | 方法 | 平均 W1 | MMD | 越界率 |")
        say("|---|---|---|---|---|---|")
        for _, r in met.iterrows():
            say(f"| {r['style']} | {r['n_real']} | {r['method']} | {r['w1_mean']:.3f} "
                f"| {r['mmd']:.5f} | {r['out_of_range']:.1%} |")
        key.append(f"生成 MMD 最低 {met['mmd'].min():.4f}")
    else:
        missing.append("q3_metrics.csv")
    if chk is not None:
        ok = int((chk.get("合规", pd.Series([])) == "是").sum())
        say()
        say(f"- 缺陷合规：{ok}/{len(chk)}")
        say()
        say("| 缺陷 | 源最大值 | 目标P95 | 允许上限 | 迁移后 | 合规 |")
        say("|---|---|---|---|---|---|")
        for _, r in chk.iterrows():
            say(f"| {r['缺陷']} | {r['源最大值']} | {r['目标P95']} | {r['允许上限']} "
                f"| {r['迁移后最大值']} | {r['合规']} |")
        key.append(f"缺陷合规 {ok}/{len(chk)}")
    else:
        missing.append("q3_transfer.csv")
    if prof is not None:
        top = prof.reindex(prof["delta"].abs().sort_values(ascending=False).index).head(5)
        say()
        say("- 感官画像变化最大的 5 个维度：")
        for _, r in top.iterrows():
            say(f"  - {r['target']}：{r['sensory_src']:.3f} → {r['sensory_after']:.3f}"
                f"（Δ={r['delta']:+.3f}）")

    # ---------------- 摘要可用数字 ----------------
    section("5. 摘要可直接引用的数字（照抄，别改小数位）")
    if key:
        for k in key:
            say(f"- {k}")
    else:
        say("- （还没有结果，先把三个 skeleton 跑一遍）")

    say()
    say("## 6. 还缺什么")
    say()
    if missing:
        say("以下文件还没生成，对应章节暂时写不了：")
        for m in sorted(set(missing)):
            say(f"- `artifacts/{m}`")
    else:
        say("全部齐了，可以开始按第六讲的结构写正文。")

    out = ART / "结果台账.md"
    out.write_text("\n".join(LINES) + "\n", encoding="utf-8")
    print(f"\n[OK] 台账已写入 {out}")


if __name__ == "__main__":
    main()

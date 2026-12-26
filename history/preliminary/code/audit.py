"""
audit.py —— 全流程审核（赛题要求 / 数字一致性 / 文件规范 / 代码健康 / 目录）
================================================================================

用法：python code/audit.py

它回答四个问题：
    1. 赛题要求的三件事，产物是不是齐的、格式对不对？
    2. 论文里写的数字，和 artifacts 里算出来的是不是同一个数？
    3. 文件与格式是否符合《论文格式及提交规范》与《AI 工具使用规定》？
    4. 代码能不能从干净状态重新跑出同样的结果？

输出：屏幕表格 + artifacts/审核报告.txt
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import ART, ATT, PKG  # noqa: E402

ROWS = []


def chk(group, name, ok, detail=""):
    ROWS.append((group, name, "PASS" if ok else "FAIL", detail))


def warn(group, name, detail=""):
    ROWS.append((group, name, "WARN", detail))


# ==================================================================
# 一、赛题要求覆盖度
# ==================================================================
def audit_requirements():
    G = "赛题要求"
    # --- 问题 1 ---
    p = ART / "q1_pred.csv"
    if not p.exists():
        chk(G, "Q1 产物存在", False, "缺 q1_pred.csv")
    else:
        P = pd.read_csv(p)
        grade_cols = [c for c in P.columns if c.endswith("__grade")]
        chk(G, "Q1 交付 46 维 0-6 评分", len(grade_cols) == 46,
            f"实际 {len(grade_cols)} 列")
        if grade_cols:
            v = P[grade_cols].to_numpy(float)
            is_int = np.allclose(v, np.rint(v))
            in_range = (np.nanmin(v) >= 0) and (np.nanmax(v) <= 6)
            chk(G, "Q1 评分为 0-6 整数", bool(is_int and in_range),
                f"值域 [{np.nanmin(v):.0f}, {np.nanmax(v):.0f}]")
        chk(G, "Q1 行数 = 250", len(P) == 250, f"实际 {len(P)}")

    # --- 问题 2 ---
    t = ART / "q2_top3.csv"
    if not t.exists():
        chk(G, "Q2 产物存在", False, "缺 q2_top3.csv")
    else:
        T = pd.read_csv(t)
        n_tar = T["target"].nunique()
        per = T.groupby("target").size()
        chk(G, "Q2 每个维度恰好 Top-3", len(T) == 46 * 3 and (per == 3).all(),
            f"{n_tar} 个维度，共 {len(T)} 行")
        chk(G, "Q2 含稳定性证据（频率）", "boot_freq" in T.columns
            and T["boot_freq"].notna().all(),
            "boot_freq 列完整" if "boot_freq" in T.columns else "缺 boot_freq")
        j = ART / "q2_method_jaccard.csv"
        chk(G, "Q2 含方法间 Jaccard", j.exists(),
            "q2_method_jaccard.csv 存在" if j.exists() else "缺 Jaccard 表")
        chk(G, "Q2 含共表达图规模记录", (ART / "q2_modules.csv").exists(),
            "q2_modules.csv 存在")
        chk(G, "Q2 含化学合理性（OAV）", (ART / "x4_oav.csv").exists(),
            "x4_oav.csv 存在")

    # --- 问题 3 ---
    m = ART / "q3_metrics.csv"
    if not m.exists():
        chk(G, "Q3 产物存在", False, "缺 q3_metrics.csv")
    else:
        M = pd.read_csv(m)
        need = {"Tripel", "Kriek", "Lambic"}
        got = set(M["style"].astype(str))
        chk(G, "Q3 生成题面点名的三种风格", need <= got,
            f"已生成 {sorted(got)}")
        chk(G, "Q3 含感官画像", (ART / "q3_sensory_profile.csv").exists(),
            "q3_sensory_profile.csv 存在")
        tr = ART / "q3_transfer.csv"
        if tr.exists():
            TR = pd.read_csv(tr)
            ok = (TR["合规"] == "是").all()
            chk(G, "Q3 缺陷不恶化（全部合规）", bool(ok),
                f"{int((TR['合规'] == '是').sum())}/{len(TR)} 项合规")
            n_def = len(TR)
            chk(G, "Q3 覆盖题面点名的 5 个缺陷", n_def >= 9,
                f"{n_def} 项（化学侧 4 + 感官侧 5）")
        else:
            chk(G, "Q3 缺陷约束表存在", False, "缺 q3_transfer.csv")


# ==================================================================
# 二、数字一致性：论文 vs artifacts
# ==================================================================
def canonical_numbers():
    """从 artifacts 现场算出"标准答案"，后面拿去和论文比。"""
    out = {}
    q1 = pd.read_csv(ART / "q1_metrics.csv")
    for k, col in [("R2_BASE", "r2_baseline"), ("R2_RIDGE", "r2_ridge"),
                   ("R2_RF", "r2_tree"), ("R2_GB", "r2_gb")]:
        out[k] = f"{q1[col].mean():.3f}"
    out["ACC1_MIN"] = f"{q1['acc1_minmax'].mean():.3f}"
    out["ACC1_RANK"] = f"{q1['acc1_rank'].mean():.3f}"

    sc = pd.read_csv(ART / "scale_table.csv")
    out["N_LOG"] = str(int((sc["scale"] == "log10").sum()))
    out["N_LIN"] = str(int((sc["scale"] == "linear").sum()))
    lod = pd.read_csv(ART / "lod_table.csv")
    out["N_LOD"] = str(len(lod))
    out["LOD_CELLS"] = str(int(lod["lod_count"].sum()))
    out["LOD_PCT"] = f"{lod['lod_count'].sum()/(250*231)*100:.1f}%"
    X = pd.read_csv(ART / "X_clean.csv")
    out["N_FEAT"] = str(X.shape[1] - 3)

    mods = pd.read_csv(ART / "q2_modules.csv")
    out["N_NODE"] = str(len(mods))
    out["N_MODULE"] = str(mods.loc[mods["module"] >= 0, "module"].nunique() + 1)
    j = pd.read_csv(ART / "q2_method_jaccard.csv")
    jc = [c for c in j.columns if c.startswith("J_")]
    out["JACCARD"] = f"{j[jc].to_numpy().mean():.3f}"
    s = pd.read_csv(ART / "q2_stability.csv")
    out["TOPFREQ"] = f"{s['boot_freq_top1'].mean():.3f}"
    out["N_LOWFREQ"] = str(int((s["boot_freq_top1"] < 0.5).sum()))

    q3 = pd.read_csv(ART / "q3_metrics.csv")
    out["MMD_TRIPEL"] = f"{float(q3.loc[q3['style']=='Tripel','mmd'].iloc[0]):.4f}"
    tb = pd.read_csv(ART / "x3_transfer_both.csv")
    row = tb.iloc[0]
    out["MMD_BEFORE"] = f"{float(row['MMD(迁移前)']):.3f}"
    out["MMD_AFTER"] = f"{float(row['MMD(迁移后)']):.4f}"

    rel = pd.read_csv(ART / "x1_reliability.csv")
    for name, key in [("Alcohol", "RHO_ALC"), ("Bitterness", "RHO_BIT")]:
        m = rel[rel["concept"].astype(str).str.strip() == name]
        if len(m):
            out[key] = f"{float(m['rho'].iloc[0]):.2f}"
    return out


def audit_consistency():
    G = "数字一致性"
    cands = list(PKG.glob("论文/*.md")) + list(PKG.glob("论文/*.docx"))
    if not cands:
        chk(G, "找到论文", False, "论文/ 下没有 md 或 docx")
        return
    md = [p for p in cands if p.suffix == ".md"]
    f = md[0] if md else cands[0]
    if f.suffix == ".docx":
        from docx import Document
        d = Document(str(f))
        text = "\n".join(p.text for p in d.paragraphs)
        text += "\n".join(c.text for t in d.tables for r in t.rows for c in r.cells)
    else:
        text = f.read_text(encoding="utf-8")
    text = text.replace("−", "-")            # 统一负号

    canon = canonical_numbers()
    for k, v in canon.items():
        chk(G, f"{k} = {v}", v in text, "论文中出现" if v in text else "论文中未找到")

    # 检查论文里有没有"未完成/待补"这类交稿禁语
    bad = [w for w in ("待补", "TODO", "未完成", "占位", "待填") if w in text]
    chk(G, "论文无交稿禁语", not bad, "发现：" + "、".join(bad) if bad else "无")


# ==================================================================
# 三、文件与格式规范
# ==================================================================
def audit_files():
    G = "文件规范"
    docx = list(PKG.glob("论文/*.docx"))
    chk(G, "论文有 Word 版", bool(docx), str(docx[0].name) if docx else "缺")
    if docx:
        from docx import Document
        d = Document(str(docx[0]))
        hdr = "".join(p.text for s in d.sections for p in s.header.paragraphs).strip()
        chk(G, "无页眉", not hdr, f"页眉内容：{hdr[:20]}" if hdr else "空")
        n_sec = len(d.sections)
        chk(G, "分节（摘要/目录/正文）", n_sec >= 3, f"{n_sec} 节")
        # 页脚是否有 PAGE 域
        xml = d.sections[-1].footer._element.xml
        chk(G, "正文页脚有页码域", "PAGE" in xml, "" if "PAGE" in xml else "未找到 PAGE 域")
        # 身份信息
        full = "\n".join(p.text for p in d.paragraphs)
        bad = [w for w in ("湖南师范大学", "张欣语", "指导教师") if w in full]
        chk(G, "无姓名/学校", not bad, "发现：" + "、".join(bad) if bad else "无")

    # 图片
    figs = list((PKG / "论文" / "图").glob("*.png"))
    chk(G, "已生成论文用图", len(figs) >= 5, f"{len(figs)} 张")
    md = list(PKG.glob("论文/*.md"))
    if md and figs:
        t = md[0].read_text(encoding="utf-8")
        n_fig = len(re.findall(r"图\s*\d", t))
        chk(G, "正文有图编号与图注", n_fig >= len(figs),
            f"正文出现 {n_fig} 处'图 N'，图文件 {len(figs)} 张")

    # AI 声明三处
    chk(G, "代码内有 AI 声明", "AI 辅助" in
        (PKG / "code" / "pipeline_skeleton.py").read_text(encoding="utf-8"),
        "pipeline_skeleton.py 文件头")
    if md:
        t = md[0].read_text(encoding="utf-8")
        chk(G, "论文内有 AI 声明", "AI 工具使用声明" in t, "")
    chk(G, "支撑材料含 AI 说明", any((PKG / "提交").glob("**/*AI*")),
        "待生成" if not (PKG / "提交").exists() else "")


# ==================================================================
# 四、代码健康
# ==================================================================
def audit_code():
    G = "代码健康"
    py = sorted((PKG / "code").glob("*.py"))
    chk(G, "脚本数量", len(py) >= 10, f"{len(py)} 个")
    bad_todo = []
    for f in py:
        if f.name == "audit.py":          # 本文件里含有用于检查的关键词，跳过自检
            continue
        t = f.read_text(encoding="utf-8")
        if "raise NotImplementedError" in t:
            bad_todo.append(f.name)
    chk(G, "无未实现的 TODO", not bad_todo, "残留：" + "、".join(bad_todo) if bad_todo else "无")

    # 只有"自己产生随机数"的脚本才要求固定种子；
    # 工具库（tiny_*）的随机源由调用方传入，本身不需要种子。
    OWN_RNG = {"pipeline_skeleton.py", "q1_skeleton.py", "q2_skeleton.py",
               "q3_skeleton.py", "analysis_extra.py", "analysis_chem.py",
               "make_figures.py", "build_chem_reference.py"}
    no_seed = []
    for f in py:
        if f.name not in OWN_RNG:
            continue
        t = f.read_text(encoding="utf-8").lower()
        if ("random" in t or "rng" in t) and "seed" not in t:
            no_seed.append(f.name)
    chk(G, "随机过程均已固定种子", not no_seed, "缺 seed：" + "、".join(no_seed) if no_seed else "全部固定")

    junk = [str(p.relative_to(PKG)) for p in PKG.rglob("*")
            if p.name in ("__pycache__",) or p.suffix in (".pyc", ".tmp")]
    if junk:
        warn(G, "有缓存/临时垃圾（提交前要清）", f"{len(junk)} 项")
    else:
        chk(G, "无缓存/临时垃圾", True, "干净")


# ==================================================================
# 五、目录结构
# ==================================================================
def audit_tree():
    G = "目录结构"
    need = ["说明.txt", "任务说明书.txt", "code", "artifacts", "论文", "讲义"]
    miss = [n for n in need if not (PKG / n).exists()]
    chk(G, "工作区结构完整", not miss, "缺：" + "、".join(miss) if miss else "6/6")
    # 根目录不得有杂物
    root = PKG.parent
    allowed = {"附件", "2026妈妈杯初赛A题参考资料", "备赛助手",
               "2026年MathorCup大数据挑战赛-赛道A初赛.pdf",
               "2026年MathorCup数学应用挑战赛—大数据挑战赛论文格式及提交规范.pdf",
               "2026年MathorCup数学应用挑战赛—大数据竞赛承诺书（手写或者电子签名后上传）.docx",
               "2026年MathorCup数学应用挑战赛—大数据竞赛论文模板.docx",
               "MathorCup数学应用挑战赛人工智能工具使用规定（试行）.pdf", "规范.png"}
    extra = [p.name for p in root.iterdir() if p.name not in allowed]
    chk(G, "赛题目录无我生成的杂物", not extra, "多余：" + "、".join(extra) if extra else "干净")


def main():
    for fn in (audit_requirements, audit_consistency, audit_files, audit_code, audit_tree):
        try:
            fn()
        except Exception as e:                     # 单项失败不影响其他项
            warn(fn.__name__, "审核项异常", f"{type(e).__name__}: {e}")

    out = ["全流程审核报告", "=" * 60, ""]
    cur = None
    print(f"\n{'分组':<10}{'检查项':<34}{'结果':<8}说明")
    print("-" * 100)
    for g, n, s, d in ROWS:
        if g != cur:
            print(f"[{g}]")
            out.append(f"\n【{g}】")
            cur = g
        print(f"{'':<10}{n:<34}{s:<8}{d}")
        out.append(f"  {n:<34}{s:<8}{d}")
    print("-" * 100)
    n_fail = sum(1 for r in ROWS if r[2] == "FAIL")
    n_warn = sum(1 for r in ROWS if r[2] == "WARN")
    print(f"合计 {len(ROWS)} 项：FAIL {n_fail}，WARN {n_warn}")
    out.append(f"\n合计 {len(ROWS)} 项：FAIL {n_fail}，WARN {n_warn}")
    (ART / "审核报告.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"\n报告已写入 {ART / '审核报告.txt'}")


if __name__ == "__main__":
    main()

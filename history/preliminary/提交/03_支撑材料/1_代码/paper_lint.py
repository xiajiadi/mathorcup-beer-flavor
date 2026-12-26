"""
paper_lint.py —— 论文自检：提交前把硬规则跑一遍
===============================================

用法：
    python code/paper_lint.py 论文.md
    python code/paper_lint.py 论文.docx

它检查 15 条规则，分三档：
    PASS  没问题
    WARN  建议改，不一定扣分
    FAIL  大概率扣分/违规，必须改

为什么要有这个脚本：评委平均看一篇 10~15 分钟，**格式问题会直接拉低档位**。
交稿前跑一遍，比你自己翻三遍都可靠。

注意：它只检查"有没有"和"对不对得上"，**不评价内容好坏**——
内容好不好，得我逐章看你的稿子。
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT_HINTS = ["湖南师范大学", "张欣语", "指导教师", "指导老师", "我们组", "本小组"]
EMPTY_PHRASES = ["效果良好", "具有一定", "具有重要意义", "较好地", "有一定的参考价值",
                 "取得了较好的", "具有一定的参考"]
REQUIRED_SECTIONS = {
    "摘要": r"摘\s*要",
    "关键词": r"关键词",
    "目录": r"目\s*录",
    "问题分析": r"问题(重述|分析)",
    "数据处理": r"(数据(处理|预处理|核查)|数据说明)",
    "问题一": r"问题\s*[一1]",
    "问题二": r"问题\s*[二2]",
    "问题三": r"问题\s*[三3]",
    "结论": r"结\s*论",
    "参考文献": r"参考文献",
}

results = []


def add(name, status, detail=""):
    results.append((name, status, detail))


# ---------------------------------------------------------------- 读文本
def read_text(path: Path) -> tuple:
    """返回 (全文, 段落列表)。支持 .md 与 .docx。"""
    suf = path.suffix.lower()
    if suf == ".docx":
        from docx import Document
        d = Document(str(path))
        paras = [p.text for p in d.paragraphs]
        for t in d.tables:
            for r in t.rows:
                paras.append(" | ".join(c.text for c in r.cells))
        header = "\n".join(p.text for s in d.sections for p in s.header.paragraphs)
        return "\n".join(paras), paras, header
    text = path.read_text(encoding="utf-8", errors="ignore")
    text = re.sub(r"```.*?```", "", text, flags=re.S)      # 去掉代码块
    return text, text.splitlines(), ""


def split_abstract(text: str) -> str:
    m = re.search(r"摘\s*要", text)
    k = re.search(r"关键词", text)
    if not m:
        return ""
    return text[m.end(): k.start() if k else m.end() + 2000]


# ---------------------------------------------------------------- 检查项
def check(path: Path):
    text, paras, header = read_text(path)
    zh = len(re.findall(r"[\u4e00-\u9fff]", text))
    add("文件可读", "PASS", f"{zh} 个汉字")

    # 1) 篇幅
    est_pages = max(1, round(zh / 800))
    if est_pages > 30:
        add("篇幅 ≤30 页", "WARN", f"约 {zh} 字 ≈ {est_pages} 页（超了要删，或把细节挪到附录）")
    else:
        add("篇幅 ≤30 页", "PASS", f"约 {zh} 字 ≈ {est_pages} 页")

    # 2) 必需章节
    missing = [k for k, pat in REQUIRED_SECTIONS.items() if not re.search(pat, text)]
    add("必需章节齐全", "FAIL" if missing else "PASS", "缺：" + "、".join(missing) if missing else "10/10")

    # 3) 顺序：摘要 → 关键词 → 目录
    i_a = re.search(r"摘\s*要", text)
    i_k = re.search(r"关键词", text)
    i_t = re.search(r"目\s*录", text)
    if i_a and i_k and i_t:
        ok = i_a.start() < i_k.start() < i_t.start()
        add("摘要→关键词→目录 顺序", "PASS" if ok else "FAIL",
            "" if ok else "模板要求：第一页摘要+关键词，第二页目录")
    else:
        add("摘要→关键词→目录 顺序", "WARN", "缺其中一项，无法判断")

    # 4) 摘要里有数字
    abs_txt = split_abstract(text)
    nums = re.findall(r"\d+(?:\.\d+)?\s*%?", abs_txt)
    add("摘要含 ≥4 个具体数字", "PASS" if len(nums) >= 4 else "FAIL",
        f"找到 {len(nums)} 个：{', '.join(nums[:8])}")

    # 5) 摘要里的数字要在正文出现过（防止摘要与正文不一致）
    #    只查"带小数或百分号"的结果型数字——250、231、46 这类数据集规格
    #    本来就只该在摘要里提一次，不该报错。
    body = text.replace(abs_txt, "", 1) if abs_txt else text
    key_nums = [n for n in set(nums) if ("." in n or "%" in n)]
    orphan = [n for n in key_nums if n.replace(" ", "") not in body.replace(" ", "")]
    add("摘要结果数字与正文一致", "PASS" if not orphan else "WARN",
        "正文找不到：" + ", ".join(orphan[:6]) if orphan else f"{len(key_nums)} 个结果型数字全部对得上")

    # 6) 图编号连续
    fig_nums = sorted({int(x) for x in re.findall(r"图[ \t]*(\d+)", text)})
    if fig_nums:
        gap = [n for n in range(1, max(fig_nums) + 1) if n not in fig_nums]
        add("图编号连续", "PASS" if not gap else "FAIL",
            f"共 {len(fig_nums)} 个图，缺号：{gap}" if gap else f"共 {len(fig_nums)} 个图")
    else:
        add("图编号连续", "WARN", "文中没有'图 N'，是不是忘了编号？")

    # 7) 每张图都被正文引用过（"图 N" 至少出现 2 次：图题 + 引用）
    unref = []
    for n in fig_nums:
        cnt = len(re.findall(rf"图[ \t]*{n}(?!\d)", text))
        if cnt < 2:
            unref.append(n)
    add("每张图都被正文引用", "PASS" if not unref else "WARN",
        "只出现一次（可能没有'如图 X 所示'）：" + str(unref) if unref else "")

    # 8) 表编号连续
    tab_nums = sorted({int(x) for x in re.findall(r"表[ \t]*(\d+)", text)})
    if tab_nums:
        gap = [n for n in range(1, max(tab_nums) + 1) if n not in tab_nums]
        add("表编号连续", "PASS" if not gap else "FAIL", f"共 {len(tab_nums)} 个表" + (f"，缺号：{gap}" if gap else ""))
    else:
        add("表编号连续", "WARN", "文中没有'表 N'")

    # 9) 参考文献编号与正文引用对得上
    ref_entries = re.findall(r"^\s*\[(\d+)\]", text, flags=re.M)
    cited = {int(x) for x in re.findall(r"\[(\d+)\]", text)}
    if ref_entries:
        mx = max(int(x) for x in ref_entries)
        bad = sorted(n for n in cited if n > mx)
        seq = sorted(int(x) for x in ref_entries) == list(range(1, mx + 1))
        add("参考文献编号连续", "PASS" if seq else "WARN",
            f"共 {len(ref_entries)} 条，最大编号 {mx}" + ("" if seq else "（编号不连续）"))
        add("正文引用不越界", "PASS" if not bad else "FAIL",
            f"正文引用了不存在的编号：{bad}" if bad else "全部对得上")
    else:
        add("参考文献编号连续", "FAIL", "没找到形如 [1] 的参考文献条目")

    # 10) 身份信息
    hit = [w for w in ROOT_HINTS if w in text]
    add("无身份信息", "FAIL" if hit else "PASS", "出现：" + "、".join(hit) if hit else "")

    # 11) 页眉为空（docx 才能查）
    if path.suffix.lower() == ".docx":
        add("无页眉", "PASS" if not header.strip() else "FAIL",
            f"页眉内容：{header.strip()[:30]}" if header.strip() else "页眉为空")
    else:
        add("无页眉", "WARN", "Markdown 无法检查页眉，导出 Word 后自己看一眼")

    # 12) 空话
    empty = [p for p in EMPTY_PHRASES if p in text]
    add("少用空话", "PASS" if not empty else "WARN",
        "建议替换成具体数字：" + "、".join(empty) if empty else "")

    # 13) AI 声明（AI 规定 三、四）
    has_ai = ("AI" in text or "人工智能" in text)
    add("含 AI 工具声明", "PASS" if has_ai else "FAIL",
        "" if has_ai else "《AI 工具使用规定》要求：参考文献后必须声明（未用也要声明'未使用'）")

    # 14) 公式/符号解释（粗查：出现 \bar 或 $$ 却没有任何"其中"）
    if ("$" in text or "\\frac" in text) and "其中" not in text:
        add("公式符号有解释", "WARN", "有公式但没找到'其中'，确认符号都解释过")
    else:
        add("公式符号有解释", "PASS", "")

    # 15) 结论里有没有可执行建议
    # 必须定位"第 X 章 结论"这个标题，不能匹配正文中出现的"结论"二字
    c = re.search(r"[一二三四五六七八九十]+、\s*结\s*论", text)
    if c is None:
        _ms = list(re.finditer(r"结\s*论", text))
        c = _ms[-1] if _ms else None
    if c:
        tail = text[c.start(): c.start() + 3000]
        has_advice = any(w in tail for w in ("建议", "可用于", "应", "优先"))
        add("结论有可执行建议", "PASS" if has_advice else "WARN", "" if has_advice else "结论里没有'建议/可用于'等落地表述")
    else:
        add("结论有可执行建议", "WARN", "没找到结论章节")


def main():
    if len(sys.argv) < 2:
        print("用法：python code/paper_lint.py 论文.md   或   论文.docx")
        return
    p = Path(sys.argv[1])
    if not p.exists():
        print(f"找不到文件：{p}")
        return
    check(p)
    print(f"\n自检：{p.name}")
    print(f"{'检查项':<22}{'结果':<8}说明")
    print("-" * 92)
    for name, status, detail in results:
        print(f"{name:<22}{status:<8}{detail}")
    print("-" * 92)
    n_fail = sum(1 for _, s, _ in results if s == "FAIL")
    n_warn = sum(1 for _, s, _ in results if s == "WARN")
    print(f"合计 {len(results)} 项：FAIL {n_fail}，WARN {n_warn}")
    if n_fail:
        print("→ 有 FAIL 的项必须先改，否则可能影响评奖资格。")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()

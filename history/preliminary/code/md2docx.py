"""
md2docx.py —— 把论文 Markdown 转成符合竞赛规范的 Word 文档
================================================================

为什么需要它：规范要求论文为中文、正文 ≤30 页、**无页眉**、页脚居中
阿拉伯数字页码、从正文开始编 1。Markdown 交不了。

本脚本做的事：
    1. 解析 Markdown（标题 / 段落 / 表格 / 列表 / 公式行）
    2. 生成 docx：三级标题、宋体小四正文、1.5 倍行距、表格带边框
    3. 分三节：① 题目+摘要+关键词（无页码）
               ② 目录（真实 TOC 域，无页码）
               ③ 正文（页脚居中页码，从 1 开始）
    4. 不写页眉；不留姓名与学校（正文里若有会被 lint 抓出来）

用法：
    python code/md2docx.py 论文/论文初稿.md 论文/论文初稿.docx
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt


# ---------------------------------------------------------------- 基础样式
def set_style(doc):
    st = doc.styles["Normal"]
    st.font.name = "宋体"
    st.font.size = Pt(12)                      # 小四
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    pf = st.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)
    pf.first_line_indent = Pt(24)              # 首行缩进 2 字符

    for name, size in (("Heading 1", 16), ("Heading 2", 14), ("Heading 3", 12)):
        h = doc.styles[name]
        h.font.name = "黑体"
        h.element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
        h.font.size = Pt(size)
        h.font.bold = True
        h.paragraph_format.first_line_indent = Pt(0)
        h.paragraph_format.space_before = Pt(8)
        h.paragraph_format.space_after = Pt(6)


def add_page_number(section, start_at=1):
    """页脚居中插入 PAGE 域，并设置起始页码。"""
    section.footer.is_linked_to_previous = False
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    for tag, attr, text in (("w:fldChar", "begin", None),
                            ("w:instrText", None, " PAGE "),
                            ("w:fldChar", "end", None)):
        el = OxmlElement(tag)
        if tag == "w:fldChar":
            el.set(qn("w:fldCharType"), attr)
        else:
            el.set(qn("xml:space"), "preserve")
            el.text = text
        run._r.append(el)

    sectPr = section._sectPr
    pg = sectPr.find(qn("w:pgNumType"))
    if pg is None:
        pg = OxmlElement("w:pgNumType")
        sectPr.append(pg)
    pg.set(qn("w:start"), str(start_at))


def add_toc_field(doc):
    """插入真实的 Word 目录域（需在 Word 中按 F9 更新）。"""
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Pt(0)
    run = p.add_run()
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), r'TOC \o "1-3" \h \z \u')
    inner = OxmlElement("w:r")
    t = OxmlElement("w:t")
    t.text = "（右键此处 → 更新域，即可生成目录）"
    inner.append(t)
    fld.append(inner)
    run._r.addnext(fld)


# ---------------------------------------------------------------- 解析
def parse(md: str):
    """把 Markdown 切成块：(类型, 内容)。"""
    blocks, table, buf = [], [], []

    def flush_para():
        if buf:
            blocks.append(("p", " ".join(buf).strip()))
            buf.clear()

    for raw in md.splitlines():
        line = raw.rstrip()
        s = line.strip()
        if not s:
            flush_para()
            if table:
                blocks.append(("table", table.copy()))
                table.clear()
            continue
        if s.startswith("|"):
            flush_para()
            cells = [c.strip() for c in s.strip("|").split("|")]
            if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
                table.append(cells)
            continue
        if table:
            blocks.append(("table", table.copy()))
            table.clear()
        if s.startswith("!["):
            flush_para(); blocks.append(("img", s))
        elif s.startswith("### "):
            flush_para(); blocks.append(("h3", s[4:]))
        elif s.startswith("## "):
            flush_para(); blocks.append(("h2", s[3:]))
        elif s.startswith("# "):
            flush_para(); blocks.append(("h1", s[2:]))
        elif s.startswith("---"):
            flush_para()
        elif s.startswith("- "):
            flush_para(); blocks.append(("li", s[2:]))
        elif re.match(r"^\d+\.\s", s):
            flush_para(); blocks.append(("li", s))
        else:
            buf.append(s)
    flush_para()
    if table:
        blocks.append(("table", table))
    return blocks


def clean(t: str) -> str:
    """去掉 Markdown 的强调符与行内公式定界符，保留文字。"""
    t = t.replace("**", "").replace("`", "")
    t = re.sub(r"\$([^$]+)\$", r"\1", t)
    return t


# ---------------------------------------------------------------- 生成
def build(md_path: Path, out_path: Path):
    md = md_path.read_text(encoding="utf-8")
    blocks = parse(md)

    # 切开：摘要+关键词 之前 / 目录 / 正文
    i_toc = next((k for k, b in enumerate(blocks)
                  if b[0] == "h2" and "目" in b[1] and "录" in b[1]), None)
    i_body = next((k for k, b in enumerate(blocks)
                   if b[0] == "h2" and b[1].startswith("一、")), None)
    simple = ("--simple" in sys.argv)
    if i_toc is None or i_body is None:
        if simple:
            i_toc, i_body = len(blocks), len(blocks)
            simple = False
        else:
            raise SystemExit("找不到『目 录』或『一、问题重述』，请检查 md 结构")
    if False:
        raise SystemExit("找不到『目 录』或『一、问题重述』，请检查 md 结构")

    doc = Document()
    set_style(doc)
    for s in doc.sections:
        s.top_margin = Cm(2.5); s.bottom_margin = Cm(2.5)
        s.left_margin = Cm(2.8); s.right_margin = Cm(2.6)

    def emit(blks):
        for kind, val in blks:
            if kind == "h1":
                p = doc.add_paragraph(clean(val), style="Heading 1")
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            elif kind == "h2":
                doc.add_paragraph(clean(val), style="Heading 2")
            elif kind == "h3":
                doc.add_paragraph(clean(val), style="Heading 3")
            elif kind == "li":
                p = doc.add_paragraph(clean(val))
                p.paragraph_format.left_indent = Pt(24)
                p.paragraph_format.first_line_indent = Pt(0)
            elif kind == "img":
                m = re.search(r"\]\((.+?)\)", val)
                if m:
                    pth = (md_path.parent / m.group(1)).resolve()
                    if pth.exists():
                        doc.add_picture(str(pth), width=Cm(15))
                        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
                        doc.paragraphs[-1].paragraph_format.first_line_indent = Pt(0)
                    else:
                        doc.add_paragraph("[缺图] " + str(pth))
            elif kind == "p":
                txt = clean(val)
                p = doc.add_paragraph(txt)
                if re.match(r"^(图|表)\s*\d", txt):
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    p.paragraph_format.first_line_indent = Pt(0)
            elif kind == "table":
                rows = [r for r in val if r]
                if not rows:
                    continue
                ncol = max(len(r) for r in rows)
                tb = doc.add_table(rows=len(rows), cols=ncol)
                tb.style = "Table Grid"
                tb.alignment = WD_TABLE_ALIGNMENT.CENTER
                for i, row in enumerate(rows):
                    for j in range(ncol):
                        cell = tb.cell(i, j)
                        cell.text = clean(row[j]) if j < len(row) else ""
                        for par in cell.paragraphs:
                            par.paragraph_format.first_line_indent = Pt(0)
                            par.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
                            for r in par.runs:
                                r.font.size = Pt(9)
                                if i == 0:
                                    r.font.bold = True
                doc.add_paragraph()

    # 第 1 节：题目 + 摘要 + 关键词
    emit(blocks[:i_toc])

    # 第 2 节：目录
    sec2 = doc.add_section(WD_SECTION.NEW_PAGE)
    sec2.footer.is_linked_to_previous = False
    emit(blocks[i_toc:i_body] if (i_body > i_toc) else [])
    doc.add_paragraph("目　录", style="Heading 1")
    add_toc_field(doc)

    # 第 3 节：正文（页码从 1 开始）
    sec3 = doc.add_section(WD_SECTION.NEW_PAGE)
    add_page_number(sec3, start_at=1)
    emit(blocks[i_body:])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    print(f"[OK] {out_path}")


if __name__ == "__main__":
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("论文/论文初稿.md")
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else src.with_suffix(".docx")
    build(src, dst)

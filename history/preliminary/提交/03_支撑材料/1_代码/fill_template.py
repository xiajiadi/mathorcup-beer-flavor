"""
fill_template.py —— 把论文内容填进官方模板
================================================

为什么不用自己排的文档：赛题官方给了论文模板，字体字号已标好，
必须直接在模板上写，否则字号、目录样式都会和评委预期不一致。

模板结构（实测）：
    [表格]  队伍编号 / 赛道
    [3]     论文题目         Times New Roman 14pt 居中
    [4]     摘  要           Times New Roman 12pt 居中
    [5]     （摘要正文）      12pt
    [22]    关键词：         12pt
    [23]    目录             Times New Roman 14pt 居中
    [24-29] toc 1/2/3 占位
    [36]    （这里开始论文正文）12pt

本脚本保留以上全部格式，只替换文字，并补三件事：
    1. 目录占位换成真实的 TOC 域（Word 里右键更新）
    2. 正文前加分节符，页码从 1 开始（页脚居中）
    3. 标题用 Heading 1/2，使目录能自动生成三级结构

用法：
    python code/fill_template.py 论文/论文初稿.md 论文/论文_模板版.docx
"""

from __future__ import annotations

import copy
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import ROOT  # noqa: E402
from md2docx import clean, parse  # noqa: E402  复用 Markdown 解析

TPL = ROOT / "2026年MathorCup数学应用挑战赛—大数据竞赛论文模板.docx"

BODY_PT = 12          # 模板正文 12pt
INDENT = Pt(24)       # 首行缩进 2 字符


# ------------------------------------------------------------------ 工具
def style_run(run, size=BODY_PT, bold=False, font="宋体"):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.name = font
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    rFonts.set(qn("w:eastAsia"), font)
    rFonts.set(qn("w:ascii"), "Times New Roman")
    rFonts.set(qn("w:hAnsi"), "Times New Roman")


def set_text_keep_format(par, text, size=None):
    """保留段落原有格式，只换文字。"""
    old = par.runs[0] if par.runs else None
    for r in par.runs:
        r.text = ""
    run = par.add_run(text)
    if old is not None:
        run.font.name = old.font.name
        run.font.size = old.font.size
        run.font.bold = old.font.bold
    if size is not None:
        run.font.size = Pt(size)
    return run


def body_par(doc, text, indent=True, center=False, size=BODY_PT, bold=False,
             font="宋体", align_left=False):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)
    pf.first_line_indent = INDENT if indent else Pt(0)
    if center:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif align_left:
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    else:
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if text:
        style_run(p.add_run(text), size=size, bold=bold, font=font)
    return p


def ensure_heading_style(doc, level):
    """确保存在 "Heading N" 样式（模板只有 Heading 1）。

    Word 的目录域参数只认"标题样式"，光写大纲级别不一定被识别，
    所以这里真的建一个 Heading 2 样式，并把大纲级别写进样式定义里
    （注意 pPr 子元素有固定顺序，outlineLvl 必须插在 rPr 之前）。
    """
    name = f"Heading {level}"
    try:
        return doc.styles[name]
    except KeyError:
        pass
    from docx.enum.style import WD_STYLE_TYPE

    st = doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
    st.base_style = doc.styles["Normal"]
    st.font.bold = True
    st.font.name = "黑体"
    rPr = st.element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    rFonts.set(qn("w:eastAsia"), "黑体")
    pPr = st.element.get_or_add_pPr()
    lvl = OxmlElement("w:outlineLvl")
    lvl.set(qn("w:val"), str(level - 1))
    pPr.insert_element_before(
        lvl, "w:divId", "w:cnfStyle", "w:rPr", "w:sectPr", "w:pPrChange")
    return st


def heading(doc, text, level):
    """章节标题：一级 14pt 黑体居中，二级 12pt 黑体左对齐。

    用真正的 Heading 样式（目录域据此生成），再叠加直接格式以对齐模板字号。
    """
    st = ensure_heading_style(doc, level)
    p = doc.add_paragraph(style=st)
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.space_before = Pt(10 if level == 1 else 6)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER if level == 1 else WD_ALIGN_PARAGRAPH.LEFT
    style_run(p.add_run(text), size=14 if level == 1 else 12,
              bold=True, font="黑体")
    return p


def add_table(doc, rows):
    rows = [r for r in rows if r]
    ncol = max(len(r) for r in rows)
    tb = doc.add_table(rows=len(rows), cols=ncol)
    tb.style = "Table Grid"
    tb.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for i, row in enumerate(rows):
        for j in range(ncol):
            cell = tb.cell(i, j)
            cell.text = clean(row[j]) if j < len(row) else ""
            for par in cell.paragraphs:
                par.paragraph_format.first_line_indent = Pt(0)
                par.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
                par.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for r in par.runs:
                    style_run(r, size=9, bold=(i == 0))
    doc.add_paragraph()
    return tb


def add_image(doc, md_path: Path, alt: str):
    m = re.search(r"\]\((.+?)\)", alt)
    if not m:
        return
    pth = (md_path.parent / m.group(1)).resolve()
    if not pth.exists():
        body_par(doc, f"[缺图] {pth}")
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Pt(0)
    p.add_run().add_picture(str(pth), width=Cm(15))


def add_toc_field(doc, after_par):
    """在"目录"标题之后插入 TOC 域，并让 Word 打开时自动更新。

    关键：域必须落在**目录所在的那一节**里（"目录"标题之后、下一个分节符
    之前）。插到文档末尾会落到正文那一节，导致目录页空白、
    而正文第一页顶上多出一行域。
    """
    from docx.text.paragraph import Paragraph

    new_el = OxmlElement("w:p")
    after_par._p.addnext(new_el)
    p = Paragraph(new_el, after_par._parent)
    p.paragraph_format.first_line_indent = Pt(0)

    run = p.add_run()
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), r'TOC \o "1-2" \h \z \u')
    inner = OxmlElement("w:r")
    t = OxmlElement("w:t")
    t.text = "（目录占位：打开文档时会自动更新；若未更新，右键 → 更新域）"
    inner.append(t)
    fld.append(inner)
    run._r.addnext(fld)

    settings = doc.settings.element
    if settings.find(qn("w:updateFields")) is None:
        uf = OxmlElement("w:updateFields")
        uf.set(qn("w:val"), "true")
        settings.append(uf)


def add_page_number(section, start_at=1):
    section.footer.is_linked_to_previous = False
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    for tag, kind, text in (("w:fldChar", "begin", None),
                            ("w:instrText", None, " PAGE "),
                            ("w:fldChar", "end", None)):
        el = OxmlElement(tag)
        if tag == "w:fldChar":
            el.set(qn("w:fldCharType"), kind)
        else:
            el.set(qn("xml:space"), "preserve")
            el.text = text
        run._r.append(el)


def section_break(doc):
    """在当前位置结束一个节，其后的内容属于新节。"""
    p = doc.add_paragraph()
    pPr = p._p.get_or_add_pPr()
    pPr.append(copy.deepcopy(doc.sections[-1]._sectPr))
    return p


# ------------------------------------------------------------------ 主流程
def build(md_path: Path, out_path: Path):
    blocks = parse(md_path.read_text(encoding="utf-8"))

    # 定位
    i_abs = next(i for i, b in enumerate(blocks) if b[0] == "h2" and "摘" in b[1] and "要" in b[1])
    i_body = next(i for i, b in enumerate(blocks) if b[0] == "h2" and b[1].startswith("一、"))
    # 摘要区间的终点：目录标题所在位置（否则目录条目会被当成摘要段落）
    i_dir = next((i for i, b in enumerate(blocks)
                  if b[0] == "h2" and "目" in b[1] and "录" in b[1]), i_body)
    title = next(b[1] for b in blocks if b[0] == "h1")
    abstract = [b[1] for b in blocks[i_abs + 1:min(i_dir, i_body)]
                if b[0] == "p" and not b[1].startswith("**关键词")]
    kw = next((b[1].replace("**", "") for b in blocks[i_abs:i_dir]
               if b[0] == "p" and "关键词" in b[1]), "关键词：")

    # 正文：从"一、"开始，跳过目录块
    body_blocks = [b for b in blocks[i_body:] if not (b[0] == "h2" and "目" in b[1])]

    doc = Document(str(TPL))

    # 1) 赛道 / 队伍编号
    tb = doc.tables[0]
    tb.rows[1].cells[1].paragraphs[0].runs[0].text = "A"

    paras = doc.paragraphs
    # 2) 题目
    set_text_keep_format(paras[3], title)
    # 3) 摘要正文：第一段写进模板占位段（保留 12pt），其余按同样格式依次插入其后
    from docx.text.paragraph import Paragraph

    set_text_keep_format(paras[5], abstract[0] if abstract else "")
    paras[5].paragraph_format.first_line_indent = INDENT
    paras[5].paragraph_format.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    paras[5].alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    prev_el = paras[5]._p
    for txt in abstract[1:]:
        new_el = OxmlElement("w:p")
        prev_el.addnext(new_el)
        par = Paragraph(new_el, paras[5]._parent)
        pf = par.paragraph_format
        pf.first_line_indent = INDENT
        pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
        pf.space_before = Pt(0)
        pf.space_after = Pt(0)
        par.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        style_run(par.add_run(txt), size=BODY_PT, font="宋体")
        prev_el = new_el

    # 4) 关键词
    set_text_keep_format(paras[22], kw)

    # 5) 删除目录占位段与"（这里开始论文正文）"及其后所有内容
    start = None
    for i, p in enumerate(doc.paragraphs):
        if p.text.strip().startswith("（这里开始论文正文）"):
            start = i
            break
    if start is None:
        raise SystemExit("模板里找不到『（这里开始论文正文）』")
    for p in list(doc.paragraphs)[start:]:
        p._element.getparent().remove(p._element)
    # 目录占位（toc 1/2/3）也清掉
    for p in list(doc.paragraphs):
        if p.style.name.lower().startswith("toc"):
            p._element.getparent().remove(p._element)
    # 找到"目录"标题，把 TOC 域紧跟其后插入（必须落在目录那一节内）
    toc_head = next((p for p in doc.paragraphs
                     if p.text.strip().replace("　", "").replace(" ", "") == "目录"), None)
    if toc_head is None:
        raise SystemExit("模板里找不到『目录』标题")
    add_toc_field(doc, toc_head)

    # 6) 页码：模板已自带宽两个分节符（关键词后、目录后），
    #    正文本来就是独立的一节，不再自己插分节符。
    #    只保留最后一节（正文）的页码，其余节清空页脚。
    for s in doc.sections[:-1]:
        s.footer.is_linked_to_previous = False
        for par in list(s.footer.paragraphs):
            for r in list(par.runs):
                r._r.getparent().remove(r._r)
        pg = s._sectPr.find(qn("w:pgNumType"))
        if pg is not None:
            s._sectPr.remove(pg)
    add_page_number(doc.sections[-1], start_at=1)

    # 7) 正文
    for kind, val in body_blocks:
        if kind == "h2":
            heading(doc, clean(val), 1)
        elif kind == "h3":
            heading(doc, clean(val), 2)
        elif kind == "li":
            body_par(doc, clean(val), indent=False, align_left=True)
        elif kind == "img":
            add_image(doc, md_path, val)
        elif kind == "p":
            txt = clean(val)
            if re.match(r"^(图|表)\s*\d", txt):
                body_par(doc, txt, indent=False, center=True, size=10.5)
            else:
                body_par(doc, txt)
        elif kind == "table":
            add_table(doc, val)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    print(f"[OK] 已按模板生成：{out_path}")


if __name__ == "__main__":
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("论文/论文初稿.md")
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("论文/论文_模板版.docx")
    build(src, dst)

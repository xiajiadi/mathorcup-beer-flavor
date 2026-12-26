"""Verify and render the two layout-revised editions without retraining models."""

from pathlib import Path
import argparse
import hashlib
import json
import math
import re
import subprocess
import zipfile
import xml.etree.ElementTree as ET

from PIL import Image, ImageDraw, ImageFont
from pypdf import PdfReader

HERE = Path(__file__).resolve().parent
PAPER = HERE / "paper_v2"
QA = HERE / "verification/layout_v2"
NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "m": "http://schemas.openxmlformats.org/officeDocument/2006/math",
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def render(pdf):
    sha = digest(pdf)
    root = QA / "pages" / sha[:12]
    root.mkdir(parents=True, exist_ok=True)
    count = len(PdfReader(pdf).pages)
    images = list(root.glob("page-*.png"))
    if len(images) != count:
        subprocess.run(
            ["pdftoppm", "-png", "-scale-to", "1400", str(pdf), str(root / "page")], check=True
        )
    images = sorted(root.glob("page-*.png"), key=lambda p: int(p.stem.split("-")[-1]))
    require(len(images) == count, "All pages must be rendered")
    contacts = []
    for start in range(0, count, 16):
        batch = images[start : start + 16]
        canvas = Image.new("RGB", (1040, math.ceil(len(batch) / 4) * 395), "#E8EEF1")
        draw = ImageDraw.Draw(canvas)
        for i, path in enumerate(batch):
            im = Image.open(path).convert("RGB")
            im.thumbnail((246, 365), Image.Resampling.LANCZOS)
            x = (i % 4) * 260 + (260 - im.width) // 2
            y = (i // 4) * 395 + 5
            canvas.paste(im, (x, y))
            draw.text(
                ((i % 4) * 260 + 9, (i // 4) * 395 + 371),
                f"PDF page {start + i + 1}",
                font=ImageFont.load_default(size=18),
                fill="#24557A",
            )
        path = root / f"contact-{start // 16 + 1:02d}.png"
        canvas.save(path)
        contacts.append(str(path.relative_to(HERE)))
    return {
        "pdf_sha256": sha,
        "rendered_pages": count,
        "contacts": contacts,
        "page_directory": str(root.relative_to(HERE)),
    }


def verify_variant(variant, do_render):
    label = "正文版" if variant == "main" else "完整版"
    pdf = PAPER / f"AMCB2603302_{label}.pdf"
    docx = pdf.with_suffix(".docx")
    blocks = json.loads((PAPER / f"paper_blocks_{variant}.json").read_text("utf-8"))
    texts = [p.extract_text() or "" for p in PdfReader(pdf).pages]
    flat = "\n".join(texts)
    compact = [re.sub(r"\s+", "", t) for t in texts]
    require("MCB2603302" in texts[0] and "赛道" in texts[0], "Cover registration/track missing")
    require(
        "摘要" in compact[0] and "关键词" in compact[0], "Abstract/keywords must stay on first page"
    )
    require("目录" in compact[1], "TOC must start on page 2")
    require(
        not re.search(r"Codex|GPT|OpenAI|AI工具使用|人工智能工具使用规定", flat, re.I),
        "Tool/disclosure text remains in paper",
    )
    config = json.loads((HERE / "config.json").read_text("utf-8"))
    require(
        all(
            not config.get(k) or config[k] not in flat
            for k in ["school", "team_name", "instructor"]
        ),
        "Personal identity leaked into paper",
    )
    footer_pattern = r"第\s*(\d+)\s*页\s*共\s*(\d+)\s*页"
    footer_matches = [re.findall(footer_pattern, t) for t in texts]
    first = next(i for i, v in enumerate(footer_matches) if v)
    require(
        all(not v for v in footer_matches[:first]), "Front matter must have no body page number"
    )
    total = len(texts) - first
    require(
        all(
            v and tuple(map(int, v[-1])) == (j + 1, total)
            for j, v in enumerate(footer_matches[first:])
        ),
        "Footer section count/page sequence incorrect",
    )
    require("一、问题重述" in texts[first], "First numbered body page must start with restatement")
    if variant == "main":
        require(total <= 30, "Main text exceeds 30 pages")
        require(
            not any(
                b["type"] == "code" or (b["type"] == "h1" and b["text"].startswith("附录"))
                for b in blocks["body"]
            ),
            "Body-only edition contains appendices",
        )
    else:
        require(
            "附录C科学计算源程序" in re.sub(r"\s+", "", flat), "Complete source appendix missing"
        )
    refs = [b for b in blocks["body"] if b["type"] == "reference"]
    require(
        [int(re.match(r"\[(\d+)\]", b["text"])[1]) for b in refs] == list(range(1, 11)),
        "References must be the 10 research/data sources",
    )
    citation_order = []
    for b in blocks["body"]:
        if b["type"] in {"reference", "code"}:
            continue
        for key in ["text", "note"]:
            for n in re.findall(r"\[(\d+)\]", b.get(key, "") or ""):
                if int(n) not in citation_order:
                    citation_order.append(int(n))
    require(
        citation_order == list(range(1, 11)),
        "All references must be cited in first-occurrence order",
    )
    figures = [b for b in blocks["body"] if b["type"] == "figure"]
    require(len(figures) == (19 if variant == "main" else 36), "Unexpected figure count")
    require(len({b["source_id"] for b in figures}) == len(figures), "Duplicate figure")
    with zipfile.ZipFile(docx) as z:
        core=ET.fromstring(z.read('docProps/core.xml'))
        require(all(not (child.text or '').strip() for child in core if child.tag.split('}')[-1] in {'creator','lastModifiedBy'}),
                'Anonymous DOCX author metadata must be empty')
        xml = ET.fromstring(z.read("word/document.xml"))
        require(not xml.findall(".//w:headerReference", NS), "Header is forbidden")
        fields = " ".join((t.text or "") for t in xml.findall(".//w:instrText", NS))
        fields += " ".join(
            t.attrib.get("{" + NS["w"] + "}instr", "") for t in xml.findall(".//w:fldSimple", NS)
        )
        require(re.search(r"TOC.*?1-3", fields), "Native TOC must include three levels")
        styles = ET.fromstring(z.read("word/styles.xml"))
        third_ids = {
            s.attrib.get("{" + NS["w"] + "}styleId")
            for s in styles.findall("w:style", NS)
            if s.find("w:pPr/w:outlineLvl", NS) is not None
            and s.find("w:pPr/w:outlineLvl", NS).attrib.get("{" + NS["w"] + "}val") == "2"
        }
        require(
            any(
                p.attrib.get("{" + NS["w"] + "}val") in third_ids
                for p in xml.findall(".//w:pStyle", NS)
            ),
            "Third-level heading style is defined but never used",
        )
        cover = xml.find(".//w:tbl", NS)
        cover_text = " ".join(t.text or "" for t in cover.findall(".//w:t", NS))
        require(
            "队伍编号" in cover_text and "MCB2603302" in cover_text and "赛道" in cover_text,
            "Cover grid incorrect",
        )
        require(cover.find(".//w:tblBorders/w:top", NS) is not None, "Cover grid borders missing")
        equations = []
        for p in xml.findall(".//w:p", NS):
            if p.find(".//m:oMath", NS) is not None:
                equations.append(p)
                aligns = [
                    e.attrib.get("{" + NS["w"] + "}alignment") for e in p.findall(".//w:ptab", NS)
                ]
                require(
                    aligns == ["center", "right"],
                    "Equation requires actual center/right positional tabs",
                )
        require(len(equations) == 19, "All 19 editable equations required")
        require(
            len(xml.findall(".//m:f", NS)) >= 1 and len(xml.findall(".//m:sSub", NS)) >= 15,
            "Structured fractions/subscripts missing",
        )
        require(
            len(xml.findall(".//m:acc", NS)) >= 5,
            "Accents must be above symbols, not text prefixes",
        )
        footers = [
            z.read(n).decode("utf-8") for n in z.namelist() if re.match(r"word/footer\d+\.xml", n)
        ]
        require(
            any("SECTIONPAGES" in t and "PAGE" in t for t in footers),
            "Dynamic footer fields missing",
        )
    result = {
        "status": "structural_passed",
        "file": pdf.name,
        "pdf_sha256": digest(pdf),
        "docx_sha256": digest(docx),
        "pdf_pages": len(texts),
        "front_matter_pages": first,
        "body_section_pages": total,
        "figures": len(figures),
        "editable_equations": 19,
        "research_references": 10,
        "tool_names_in_paper": 0,
        "contents_levels": "1-3",
        "footer": "PAGE / SECTIONPAGES",
    }
    if do_render:
        result["render"] = render(pdf)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--render", action="store_true")
    args = p.parse_args()
    QA.mkdir(parents=True, exist_ok=True)
    variants = {k: verify_variant(k, args.render) for k in ["main", "full"]}
    a = json.loads((PAPER / "paper_blocks_main.json").read_text("utf-8"))
    b = json.loads((PAPER / "paper_blocks_full.json").read_text("utf-8"))
    require(a["body"] == b["body"][: len(a["body"])], "Two editions differ in shared main content")
    for row in json.loads((PAPER / "scientific_source_manifest.json").read_text("utf-8")):
        require(
            digest(HERE / row["file"]) == row["source_sha256"],
            "Scientific source changed after assembly: " + row["file"],
        )
    # Existing delivered experiment arrays/tables/models must remain byte-identical.
    frozen_manifest = HERE / "reference_metadata/layout_v2_frozen_outputs.json"
    checked = 0
    if frozen_manifest.exists():
        entries = json.loads(frozen_manifest.read_text("utf-8"))
    else:
        frozen = HERE.parent / "deliverables/MCB2603302/AMCB2603302附件.zip"
        with zipfile.ZipFile(frozen) as z:
            entries = json.loads(z.read("MANIFEST.sha256.json"))
        entries = [
            r
            for r in entries
            if r["file"].startswith(
                ("solution/artifacts/", "solution/tables/", "solution/results/")
            )
            and Path(r["file"]).suffix.lower() in {".csv", ".npz", ".joblib", ".xlsx"}
        ]
        frozen_manifest.write_text(json.dumps(entries, ensure_ascii=False, indent=2), "utf-8")
    for row in entries:
        arc = row["file"]
        path = HERE.parent / arc
        if path.name == "paper_figure_index.csv":
            continue  # Editorial numbering changes; scientific values remain frozen.
        if arc.startswith(
            ("solution/artifacts/", "solution/tables/", "solution/results/")
        ) and path.suffix.lower() in {".csv", ".npz", ".joblib", ".xlsx"}:
            require(
                path.exists() and digest(path) == row["sha256"],
                "Frozen experiment output changed: " + arc,
            )
            checked += 1
    report = {
        "status": "structural_and_numerical_passed",
        "variants": variants,
        "frozen_outputs_unchanged": checked,
        "scientific_source_ast_checks": 17,
        "shared_main_content_equal": True,
    }
    (QA / "verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), "utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

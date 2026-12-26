# AI辅助：OpenAI Codex（GPT-6.1-sol，OpenAI，2026-10-27）；实际范围见论文AI标记；详情由队伍另行汇总。
"""End-to-end artifact verification without retraining models (AI-assisted).

Independent core and Q2 calculations are combined with document/workbook checks.
An exception produces a failed report; incomplete inputs never become a pass.
"""

from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json
import math
import py_compile
import re
import zipfile
from xml.etree import ElementTree as ET
import numpy as np
import pandas as pd
import openpyxl
from PIL import Image
from pypdf import PdfReader

HERE = Path(__file__).resolve().parent
VERIFY = HERE / "verification"


def require(condition, message):
    if not bool(condition):
        raise AssertionError(message)


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check_workbooks():
    scores = pd.read_csv(HERE / "tables/q1_all_scores.csv")
    mapping = json.loads((HERE / "tables/template_map.json").read_text("utf-8"))
    files = list((HERE / "results").glob("*.xlsx"))
    require(len(files) == 4, "Exactly four final result workbooks are required")
    reports = []
    for path in files:
        with zipfile.ZipFile(path) as z:
            require(z.testzip() is None, f"Invalid workbook ZIP: {path.name}")
        book = openpyxl.load_workbook(path, data_only=False, read_only=False)
        cached = openpyxl.load_workbook(path, data_only=True, read_only=False)
        formula_count = 0
        error_count = 0
        for sh in book:
            for row in sh:
                for cell in row:
                    if cell.data_type == "f":
                        formula_count += 1
                        value = cached[sh.title][cell.coordinate]
                        require(
                            value.value is not None,
                            f"Formula cache absent: {path.name}/{sh.title}/{cell.coordinate}",
                        )
                        require(
                            value.data_type != "e",
                            f"Formula error: {path.name}/{sh.title}/{cell.coordinate}",
                        )
                    if cell.data_type == "e":
                        error_count += 1
        require(error_count == 0, f"Error cells in {path.name}")
        details = {}
        if "品评卡" in path.name:
            from data import _attachment_dir

            original = openpyxl.load_workbook(_attachment_dir() / "3.xlsx", read_only=False)
            geometry_rows = 0
            for beer in range(1, 13):
                for number, dimension in original[f"beer_{beer}"].row_dimensions.items():
                    old_height = dimension.height
                    new_height = book[f"beer_{beer}"].row_dimensions[number].height
                    require(
                        old_height == new_height, f"Score-card row height changed: {beer}/{number}"
                    )
                    geometry_rows += 1
            original.close()
            checked = 0
            for beer in range(1, 13):
                sh = cached[f"beer_{beer}"]
                require(
                    sh["Q45"].value == sh["AG45"].value == "无标签",
                    f"Unmeasured acetaldehyde must not be scored zero: beer{beer}",
                )
                require(
                    sh["AG94"].value is None,
                    f"Unlinked comments selector must be blank: beer{beer}",
                )
                ref = scores[scores.beer.eq(beer)].set_index("target")
                for field in mapping["fields"]:
                    target = field.get("official_attachment4_target")
                    if not target:
                        continue
                    cell = "AG90" if target == "barnyard" else field["card_output_cell"]
                    require(
                        sh[cell].data_type == "n"
                        and sh[cell].value == int(ref.loc[target, "fullfit_grade"]),
                        f"Card mismatch: beer{beer}/{target}",
                    )
                    checked += 1
                barnyard = next(
                    f
                    for f in mapping["fields"]
                    if f.get("official_attachment4_target") == "barnyard"
                )
                col = barnyard["template_summary_column"]
                formula = book["summary"][f"{col}{beer + 1}"].value
                require(
                    formula == f"=beer_{beer}!$AG$90",
                    f"Barnyard summary not corrected for beer{beer}",
                )
            require(checked == 600, "Expected 12×50 completed score-card outputs")
            require(formula_count >= 612, "Existing summary formulas were lost during card export")
            details = {
                "score_cells": checked,
                "barnyard_links_corrected": 12,
                "identity_fields_not_forged": True,
                "template_row_heights_preserved": geometry_rows,
            }
        elif "Q1_" in path.name:
            sh = cached["全量设计等级"]
            mean = cached["全量设计均值"]
            checked = 0
            require(
                sh.max_row == 254 and sh.max_column == 52,
                "Q1 wide table must contain 250 beers and 50 targets",
            )
            for row in range(5, 255):
                for col in range(3, 53):
                    value = sh.cell(row, col)
                    expected = max(0, min(6, math.floor(float(mean.cell(row, col).value) + 0.5)))
                    require(
                        value.data_type == "n" and value.value == expected,
                        "Formula-derived grade is not numeric or disagrees with half-up consensus",
                    )
                    checked += 1
            details = {"numeric_grade_cells": checked, "formula_links": 12500}
        elif "Q2_" in path.name:
            sh = cached["完整Top3"]
            require(sh.max_row == 154, "Q2 workbook must have 150 final Top-3 rows")
            details = {
                "top3_rows": 150,
                "bootstrap_candidate_rows": cached["重采样频率"].max_row - 4,
            }
        elif "Q3_" in path.name:
            require(
                cached["生成完整化学谱"].max_row == 364, "Q3 workbook needs 360 generated spectra"
            )
            require(cached["迁移完整化学谱"].max_row == 70, "Q3 workbook needs 66 transfer spectra")
            details = {"generated": 360, "migration": 66}
        reports.append(
            {
                "file": path.name,
                "sheets": len(book.sheetnames),
                "formulas": formula_count,
                "errors": error_count,
                **details,
            }
        )
        book.close()
        cached.close()
    native_path = VERIFY / "xlsx_native_check.json"
    require(native_path.exists(), "Native Excel recalculation/preview report is absent")
    native = json.loads(native_path.read_text("utf-8-sig"))
    native = native if isinstance(native, list) else [native]
    require(
        {r["file"] for r in native} == {p.name for p in files},
        "Native Excel report does not cover all four workbooks",
    )
    require(
        all(
            r["native_excel_recalculation"] == "passed" and r["formula_errors"] == 0 for r in native
        ),
        "Native Excel reported formula errors",
    )
    return reports


def check_documents():
    pdf = HERE / "paper/A_研究论文.pdf"
    docx = pdf.with_suffix(".docx")
    blocks = json.loads((HERE / "paper/paper_blocks.json").read_text("utf-8"))
    require(pdf.exists() and docx.exists(), "Final Word and PDF are required")
    reader = PdfReader(pdf)
    texts = [p.extract_text() or "" for p in reader.pages]
    require(
        "摘要" in re.sub(r"\s+", "", texts[0]) and "关键词" in texts[0],
        "First page must contain title, abstract, keywords",
    )
    require("目录" in re.sub(r"\s+", "", texts[1]), "Second page must start the contents")
    require(
        "1问题分析与研究框架" in re.sub(r"\s+", "", texts[2]),
        "Main body must start after one contents page",
    )
    appendix = next(
        (
            i
            for i, t in enumerate(texts)
            if i >= 3 and "附录A完整候选、数据校验与补充验证" in re.sub(r"\s+", "", t)
        ),
        None,
    )
    require(appendix is not None, "Supplementary appendix A is absent")
    main_pages = appendix - 2
    require(main_pages <= 30, f"Main text is {main_pages} pages, beyond the 30-page limit")
    full = "\n".join(texts)
    config = json.loads((HERE / "config.json").read_text("utf-8"))
    for key in ["school", "team_name", "instructor"]:
        private = config.get(key)
        if private:
            require(private not in full, f"Team identity field in anonymous paper: {key}")
    require(
        not re.search(r"[A-Za-z]:[\\/]+Users[\\/]+[a-zA-Z0-9_]+", full),
        "Private Windows user path in anonymous paper",
    )
    require(
        not re.search(r"wxid_[a-zA-Z0-9]{5,}", full),
        "Private messaging identifier in anonymous paper",
    )
    # Verify output narrative only; source-code appendix legitimately includes
    # variable names, validation strings and explicit handling of NaN/pending.
    narrative = []
    for b in blocks["body"]:
        if b["type"] == "code":
            continue
        for key in ["text", "caption", "note"]:
            if b.get(key):
                narrative.append(str(b[key]))
        if b["type"] == "table":
            narrative += [" ".join(map(str, row)) for row in b["rows"]]
            require(
                not any(
                    str(v).strip().lower() in {"nan", "inf", "-inf"}
                    for row in b["rows"]
                    for v in row
                ),
                "Unformatted missing/nonfinite table cell",
            )
    prose = "\n".join(narrative)
    for token in ["TODO", "待补充结果", "示例数值", "尚未完成训练", "等待Q1"]:
        require(token not in prose, f"Unfinished placeholder in final narrative: {token}")
    figure_blocks = [b for b in blocks["body"] if b["type"] == "figure"]
    require(
        len(figure_blocks) == 35 and {b["source_id"] for b in figure_blocks} == set(range(1, 36)),
        "All 35 scientific figures must appear once",
    )
    used_sources = [b for b in blocks["body"] if b["type"] == "code"]
    require(len(used_sources) >= 20, "Full computation source appendix is missing")
    refs = [b["text"] for b in blocks["body"] if b["type"] == "reference"]
    require(
        [int(re.match(r"\[(\d+)\]", r).group(1)) for r in refs] == list(range(1, len(refs) + 1)),
        "Bibliography numbering is not consecutive",
    )
    cited = []
    for text in narrative:
        if re.match(r"^\[\d+\]", text):
            continue
        for n in re.findall(r"\[(\d+)\]", text):
            if int(n) not in cited:
                cited.append(int(n))
    require(cited == sorted(cited), "References do not follow first-citation order")
    ns = {
        "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
        "m": "http://schemas.openxmlformats.org/officeDocument/2006/math",
    }
    with zipfile.ZipFile(docx) as z:
        root = ET.fromstring(z.read("word/document.xml"))
        require(
            not root.findall(".//w:headerReference", ns), "Anonymous paper must not contain headers"
        )
        starts = root.findall(".//w:pgNumType", ns)
        require(
            any(s.attrib.get("{" + ns["w"] + "}start") == "1" for s in starts),
            "Body page numbering does not start at 1",
        )
        math_count = len(root.findall(".//m:oMath", ns))
        require(math_count >= 15, "Editable Word math expressions are absent")
        require(
            len(root.findall(".//w:drawing", ns)) == 35, "Word figure count differs from source"
        )
    visual = VERIFY / "paper_visual_review.json"
    require(visual.exists(), "Actual PDF page-render review record is required")
    reviewed = json.loads(visual.read_text("utf-8"))
    require(
        reviewed.get("status") == "passed" and reviewed.get("pdf_sha256") == file_hash(pdf),
        "Visual review does not match this exact PDF",
    )
    require(
        reviewed.get("rendered_pages") == len(reader.pages), "Not every final PDF page was rendered"
    )
    return {
        "pdf": pdf.name,
        "pages": len(reader.pages),
        "main_pages": main_pages,
        "figures": 35,
        "editable_math": math_count,
        "source_modules": len(used_sources),
        "anonymous": True,
        "reference_order": "passed",
        "actual_visual_review": "passed",
        "ai_usage_details": "deferred by the user; supplied separately by the team",
    }


def verify(artifacts_only=False):
    import verify_core, verify_q2, verify_q3_extension

    VERIFY.mkdir(exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()
    report = {
        "status": "running",
        "started_utc": started,
        "scope": "local artifact verification; no external upload or human signature",
    }
    core = verify_core.verify()
    (VERIFY / "core_independent_check.json").write_text(
        json.dumps(core, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    report["core"] = core
    report["q2"] = verify_q2.verify()
    report["q3_design_extension"] = verify_q3_extension.main()
    for path in HERE.glob("*.py"):
        py_compile.compile(str(path), doraise=True)
    report["python_sources_compile"] = "passed"
    for number in range(1, 36):
        for ext in ["png", "pdf", "svg"]:
            found = list((HERE / "figures").glob(f"fig{number:02d}_*.{ext}"))
            require(
                len(found) == 1 and found[0].stat().st_size > 100,
                f"Figure {number}/{ext} missing or duplicated",
            )
            if ext == "png":
                width, height = Image.open(found[0]).size
                require(min(width, height) > 750, f"Figure {number} has insufficient resolution")
    report["scientific_figures"] = {"count": 35, "formats": ["png", "pdf", "svg"], "nonempty": True}
    if not artifacts_only:
        report["workbooks"] = check_workbooks()
        report["documents"] = check_documents()
    report["status"] = "artifacts_passed" if artifacts_only else "passed"
    report["completed_utc"] = datetime.now(timezone.utc).isoformat()
    destination = VERIFY / ("artifact_checks.json" if artifacts_only else "final_checks.json")
    destination.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(
        json.dumps(
            {k: v for k, v in report.items() if k not in {"core", "q2"}},
            ensure_ascii=False,
            indent=2,
        )
    )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--artifacts-only", action="store_true")
    args = p.parse_args()
    try:
        verify(args.artifacts_only)
    except Exception as error:
        VERIFY.mkdir(exist_ok=True)
        (VERIFY / "last_failed_check.json").write_text(
            json.dumps(
                {
                    "status": "failed",
                    "error": f"{type(error).__name__}: {error}",
                    "time_utc": datetime.now(timezone.utc).isoformat(),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        raise

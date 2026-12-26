"""Prepare unchanged Q1 numerical workbooks for the revised scientific package.

Only irrelevant annotation strings and document author metadata are cleared.
All worksheet XML, cached formula values, geometry and drawing parts are retained.
"""

from pathlib import Path
import hashlib
import json
import re
import zipfile
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
OUT = HERE / "optimization_v3/results"
NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
PATTERN = re.compile(r"Codex|OpenAI|GPT|AI参与|AI工具", re.I)


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    reports = []
    for source in (HERE / "results").glob("*Q1*.xlsx"):
        target = OUT / source.name
        edits = []
        original_parts = {}
        with zipfile.ZipFile(source) as src, zipfile.ZipFile(
            target, "w", compression=zipfile.ZIP_DEFLATED
        ) as dst:
            for info in src.infolist():
                content = src.read(info.filename)
                if info.filename == "xl/sharedStrings.xml":
                    root = ET.fromstring(content)
                    # Preserve every shared-string index and its referenced cells.
                    for i, item in enumerate(root):
                        if PATTERN.search("".join(item.itertext())):
                            for child in list(item):
                                item.remove(child)
                            ET.SubElement(item, f"{{{NS}}}t").text = ""
                            edits.append(i)
                    content = ET.tostring(root, encoding="utf-8", xml_declaration=True)
                elif info.filename == "docProps/core.xml":
                    root = ET.fromstring(content)
                    for item in root:
                        if item.tag.split("}")[-1] in {"creator", "lastModifiedBy"}:
                            item.text = ""
                    content = ET.tostring(root, encoding="utf-8", xml_declaration=True)
                else:
                    original_parts[info.filename] = hashlib.sha256(content).hexdigest()
                dst.writestr(info, content)
        with zipfile.ZipFile(target) as result:
            assert result.testzip() is None
            assert all(
                hashlib.sha256(result.read(name)).hexdigest() == digest
                for name, digest in original_parts.items()
            ), "An unrelated workbook part changed"
            sst = result.read("xl/sharedStrings.xml").decode("utf-8")
            assert not PATTERN.search(sst)
        reports.append(
            {
                "file": target.name,
                "annotation_string_indices_cleared": edits,
                "unrelated_xml_parts_identical": len(original_parts),
                "worksheet_formulas_values_and_geometry_unchanged": True,
                "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            }
        )
    verification = HERE / "optimization_v3/verification"
    verification.mkdir(parents=True, exist_ok=True)
    (verification / "q1_workbook_preservation.json").write_text(
        json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(reports, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    prepare()

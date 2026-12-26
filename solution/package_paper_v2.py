"""Deliver the two revised editions and preserve the verified research payload."""

from pathlib import Path
import hashlib
import json
import shutil
import zipfile

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PAPER = HERE / "paper_v2"
QA = HERE / "verification/layout_v2"
DEST = ROOT / "deliverables/MCB2603302_排版修订版"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def overview():
    data = json.loads((PAPER / "paper_blocks_full.json").read_text("utf-8"))
    index = {b["source_id"]: b for b in data["body"] if b["type"] == "figure"}
    groups = [
        ("总体路线与数据核验", [36, 1, 2, 4, 5, 3]),
        ("问题一：联合评分、校准与稳健性", [6, 8, 9, 10, 11, 12, 13, 7, 31]),
        ("问题二：网络、归因与稳定性", list(range(14, 23))),
        ("问题三：风格生成、约束与指纹", [23, 24, 25, 26, 34, 27, 28, 29, 30, 32, 33, 35]),
    ]
    fontfile = Path("C:/Windows/Fonts/msyh.ttc")
    font = lambda size: ImageFont.truetype(str(fontfile), size)
    width = 2440
    margin = 36
    gap = 22
    cols = 4
    cw = (width - 2 * margin - 3 * gap) // 4
    ch = 345
    height = 145 + sum(70 + int(np.ceil(len(ids) / 4)) * (ch + gap) for _, ids in groups) + 30
    canvas = Image.new("RGB", (width, height), "#F4F7F8")
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 24), "修订版论文插图总览 · 36幅", font=font(36), fill="#24557A")
    draw.text(
        (margin, 82),
        "原始科研图 PNG / PDF / SVG · 完整技术路线与三问证据 · 图号与新版论文一致",
        font=font(22),
        fill="#60747D",
    )
    y = 145
    rows = []
    for title, ids in groups:
        draw.rectangle((margin, y + 10, margin + 6, y + 42), fill="#299C95")
        draw.text((margin + 20, y + 5), title, font=font(28), fill="#243D4D")
        y += 70
        for k, i in enumerate(ids):
            b = index[i]
            x = margin + (k % 4) * (cw + gap)
            cy = y + (k // 4) * (ch + gap)
            draw.rounded_rectangle(
                (x, cy, x + cw, cy + ch), radius=10, fill="white", outline="#D6E0E5", width=2
            )
            im = Image.open(HERE / b["file"]).convert("RGB")
            im.thumbnail((cw - 24, ch - 78), Image.Resampling.LANCZOS)
            canvas.paste(im, (x + (cw - im.width) // 2, cy + 10 + (ch - 88 - im.height) // 2))
            caption = b["caption"]
            draw.text((x + 12, cy + ch - 58), caption[:25], font=font(20), fill="#243D4D")
            if len(caption) > 25:
                draw.text((x + 12, cy + ch - 32), caption[25:50], font=font(19), fill="#60747D")
            rows.append(
                {
                    "source_id": i,
                    "paper_figure": caption.split()[0],
                    "caption": caption,
                    "source_file": b["file"],
                }
            )
        y += int(np.ceil(len(ids) / 4)) * (ch + gap)
    out = PAPER / "论文插图总览_修订版.png"
    canvas.save(out, dpi=(220, 220))
    pd.DataFrame(rows).to_csv(PAPER / "paper_figure_index.csv", index=False, encoding="utf-8-sig")
    return out


def run():
    check = json.loads((QA / "verification.json").read_text("utf-8"))
    visual = json.loads((QA / "visual_review.json").read_text("utf-8"))
    if check["status"] != "structural_and_numerical_passed" or visual["status"] != "passed":
        raise ValueError("Final layout checks/review missing")
    for variant, label in [("main", "正文版"), ("full", "完整版")]:
        path = PAPER / f"AMCB2603302_{label}.pdf"
        if visual["variants"][variant]["pdf_sha256"] != sha(path):
            raise ValueError("Review hash mismatch")
    DEST.mkdir(parents=True, exist_ok=True)
    for label, stem in [("正文版", "AMCB2603302_正文版"), ("完整版", "AMCB2603302")]:
        for ext in ["docx", "pdf"]:
            shutil.copy2(PAPER / f"AMCB2603302_{label}.{ext}", DEST / f"{stem}.{ext}")
    plot = overview()
    shutil.copy2(plot, DEST / plot.name)
    for p in (HERE / "results").glob("*.xlsx"):
        shutil.copy2(p, DEST / p.name)
    unsigned = DEST / "本人签署"
    unsigned.mkdir(exist_ok=True)
    for p in (ROOT / "deliverables/MCB2603302/本人签署").glob("*"):
        shutil.copy2(p, unsigned / p.name)
    readme = """# 修订版文件索引

报名编号MCB2603302，赛道A。旧交付目录保留，当前请使用本目录。

- AMCB2603302_正文版.pdf/.docx：封面、摘要、三级目录、正文及参考文献，不含附录。
- AMCB2603302.pdf/.docx：完整版，主文与正文版相同，另含完整结果、补充图及科学计算源程序附录；按正式论文命名。
- AMCB2603302附件.zip：完整科研代码、模型、结果、36幅三格式图、两稿文档源及格式核验。
- 四份XLSX：沿用已独立验证的最终结果，数值未因本次排版修订改变。
- 论文插图总览_修订版.png：新版图号与36幅图定位。
- 本人签署：承诺书副本，仍需本人签名和填写真实日期。

论文中的逐图逐表工具署名、工具参考文献与末尾说明已按要求移除。独立AI使用详情由队伍自行编写，当前未生成此正式文件。
正文版为独立阅读版本；今年规范要求的完整计算源程序保存在完整版附录及附件中。材料未自动提交。
"""
    (DEST / "提交文件索引.md").write_text(readme, "utf-8")
    reproduction = """# 排版修订版复现

数学模型、实验数组、结果表及原35图沿用已核验版本；本次新增technical_route.py，及分离正文/全文的文档流程。

1. 按solution/README.md准备Python隔离环境及科学输入；直接使用保存模型不需要重训。
2. 已有结果时，运行python solution/technical_route.py、python solution/assemble_paper.py、python solution/revise_paper.py。
3. 用Node运行solution/build_docx.mjs --input solution/paper_v2/paper_blocks_main.json --output solution/paper_v2/AMCB2603302_正文版.docx；full同理。
4. 用PowerShell运行solution/render_paper.ps1 -MainDocxPath solution/paper_v2/AMCB2603302_正文版.docx -FullDocxPath solution/paper_v2/AMCB2603302_完整版.docx，更新目录与动态页脚后导出PDF。
5. 运行python solution/verify_paper_v2.py --render，核验结构、页码、工具名移除、两稿正文一致、原实验输出SHA及全部科学源程序AST。

实际可执行源文件保留全部原注释；纸面源程序略去模块说明和整行注释，执行语法与原文件经AST核对一致。Word/PDF生成与打包代码保留在附件中。
"""
    (PAPER / "修订版复现说明.md").write_text(reproduction, "utf-8")
    old = ROOT / "deliverables/MCB2603302/AMCB2603302附件.zip"
    replacements = {}
    replacements["solution/README.md"] = HERE / "README.md"
    replacements["solution/tables/paper_figure_index.csv"] = PAPER / "paper_figure_index.csv"
    for p in HERE.glob("*"):
        if p.is_file() and p.suffix in {".py", ".mjs", ".ps1"} and p.name != "build_auxiliary.py":
            replacements[p.relative_to(ROOT).as_posix()] = p
    for p in PAPER.glob("*"):
        if p.suffix in {".json", ".md", ".csv", ".docx", ".pdf", ".png"} and not p.name.startswith(
            "review-"
        ):
            replacements[p.relative_to(ROOT).as_posix()] = p
    for p in (HERE / "figures").glob("fig36_*"):
        replacements[p.relative_to(ROOT).as_posix()] = p
    for p in [
        QA / "verification.json",
        QA / "visual_review.json",
        HERE / "revisions/layout_v2/layout_v2_contract.json",
        HERE / "reference_metadata/layout_v2_frozen_outputs.json",
    ]:
        replacements[p.relative_to(ROOT).as_posix()] = p
    manifest = []
    archive = DEST / "AMCB2603302附件.zip"
    with (
        zipfile.ZipFile(old) as src,
        zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as dst,
    ):
        for name in src.namelist():
            if name in replacements or name in {"MANIFEST.sha256.json", "提交文件索引.md"}:
                continue
            if name.startswith("solution/paper/") or name in {
                "solution/figures/论文插图总览.png",
                "solution/tables/paper_figure_index.csv",
            }:
                continue
            if name in {
                "solution/verification/final_checks.json",
                "solution/verification/paper_visual_review.json",
            }:
                continue
            content = src.read(name)
            dst.writestr(name, content)
            manifest.append(
                {"file": name, "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}
            )
        for name, p in sorted(replacements.items()):
            content = p.read_bytes()
            dst.writestr(name, content)
            manifest.append(
                {"file": name, "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}
            )
        dst.writestr("提交文件索引.md", readme)
        dst.writestr("MANIFEST.sha256.json", json.dumps(manifest, ensure_ascii=False, indent=2))
    with zipfile.ZipFile(archive) as bundle:
        if bundle.testzip():
            raise ValueError("ZIP CRC failure")
        for item in manifest:
            if hashlib.sha256(bundle.read(item["file"])).hexdigest() != item["sha256"]:
                raise ValueError("Manifest mismatch")
    # Reuse the numerical package smoke; only frozen inputs/models are used here.
    from package_submission import extracted_inference_smoke

    smoke = extracted_inference_smoke(archive)
    (DEST / "解压运行核验.json").write_text(
        json.dumps(smoke, ensure_ascii=False, indent=2), "utf-8"
    )
    hashes = [
        {"file": p.relative_to(DEST).as_posix(), "bytes": p.stat().st_size, "sha256": sha(p)}
        for p in DEST.rglob("*")
        if p.is_file() and p.name != "SHA256校验清单.json"
    ]
    (DEST / "SHA256校验清单.json").write_text(
        json.dumps(hashes, ensure_ascii=False, indent=2), "utf-8"
    )
    print(
        json.dumps(
            {
                "status": "passed",
                "output": str(DEST),
                "archive_files": len(manifest) + 2,
                "archive_bytes": archive.stat().st_size,
                "extracted_inference": smoke["status"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    run()

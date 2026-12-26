# AI辅助：OpenAI Codex（GPT-6.1-sol，OpenAI，2026-10-27）；实际范围见论文AI标记；详情由队伍另行汇总。
"""Render every final PDF page and make numbered contact sheets for inspection.

AI-assisted rendering only. This script does not claim an image has been reviewed.
The actual reviewer records a separate, hash-bound paper_visual_review.json.
"""

from pathlib import Path
import hashlib
import json
import math
import shutil
import subprocess
from PIL import Image, ImageDraw, ImageFont
from pypdf import PdfReader

HERE = Path(__file__).resolve().parent


def run():
    pdf = HERE / "paper/A_研究论文.pdf"
    digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
    pages = HERE / "verification/paper_pages" / digest[:12]
    pages.mkdir(parents=True, exist_ok=True)
    binary = shutil.which("pdftoppm")
    if not binary:
        raise FileNotFoundError("Poppler pdftoppm is required for actual PDF rendering")
    count = len(PdfReader(pdf).pages)
    subprocess.run([binary, "-scale-to", "1400", "-png", str(pdf), str(pages / "page")], check=True)
    images = sorted(pages.glob("page-*.png"), key=lambda p: int(p.stem.split("-")[-1]))
    require = len(images) == count
    if not require:
        raise ValueError(
            f"Expected {count} rendered pages, got {len(images)}; use a fresh page preview directory"
        )
    font = ImageFont.load_default(size=18)
    contacts = []
    for start in range(0, count, 16):
        batch = images[start : start + 16]
        cell_w, cell_h = 260, 395
        canvas = Image.new("RGB", (4 * cell_w, math.ceil(len(batch) / 4) * cell_h), "#E8EEF1")
        draw = ImageDraw.Draw(canvas)
        for i, path in enumerate(batch):
            img = Image.open(path).convert("RGB")
            img.thumbnail((246, 365), Image.Resampling.LANCZOS)
            x = (i % 4) * cell_w + (cell_w - img.width) // 2
            y = (i // 4) * cell_h + 5
            canvas.paste(img, (x, y))
            draw.text(
                ((i % 4) * cell_w + 9, (i // 4) * cell_h + 371),
                f"PDF page {start + i + 1}",
                font=font,
                fill="#24557A",
            )
        path = HERE / f"verification/paper_contact_{start // 16 + 1:02d}.png"
        canvas.save(path)
        contacts.append(path.name)
    report = {
        "status": "rendered_not_yet_reviewed",
        "pdf_sha256": digest,
        "rendered_pages": count,
        "scale_to_pixels": 1400,
        "contacts": contacts,
        "all_pages": [str(p.relative_to(HERE)) for p in images],
    }
    (HERE / "verification/paper_render_manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {"pages": count, "contacts": contacts, "status": report["status"]},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    run()

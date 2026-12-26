# AI辅助：OpenAI Codex（GPT-6.1-sol，OpenAI，2026-10-27）；实际范围见论文AI标记；详情由队伍另行汇总。
"""Package verified research artifacts without official raw data or local caches.

AI-assisted packaging utility. It never uploads or signs any competition file.
"""

from pathlib import Path
import hashlib
import json
import os
import shutil
import zipfile
import tempfile
import subprocess
import sys
from PIL import Image, ImageDraw, ImageFont
import pandas as pd
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def extracted_inference_smoke(archive):
    """Run the archived entrypoint without local data/cache or author data paths."""
    import joblib

    sys.path.insert(0, str(HERE))
    predictor = joblib.load(HERE / "artifacts/q1_predictor.joblib")
    sample = pd.read_csv(HERE / "artifacts/q3_generated.csv").iloc[:3].copy()
    matrix = sample.reindex(columns=predictor.feature_names).to_numpy(float)
    expected = predictor.predict(matrix)
    with tempfile.TemporaryDirectory(prefix="archive-smoke-", dir=HERE / "verification") as temp:
        workspace = Path(temp).resolve()
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(workspace)
        entry = workspace / "solution/run_all.py"
        if (workspace / "solution/artifacts/data_bundle.npz").exists():
            raise ValueError("Extracted smoke must not depend on a local data bundle")
        input_path = workspace / "new_generated_input.csv"
        output_path = workspace / "predictions.csv"
        sample.to_csv(input_path, index=False)
        environment = os.environ.copy()
        environment.pop("MATHORCUP_DATA_DIR", None)
        environment.pop("MATHORCUP_RAW_SENSORY", None)
        completed = subprocess.run(
            [
                sys.executable,
                "-X",
                "utf8",
                str(entry),
                "--predict",
                str(input_path),
                "--output",
                str(output_path),
            ],
            cwd=workspace,
            env=environment,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
            timeout=180,
        )
        if completed.returncode != 0:
            raise ValueError("Extracted inference failed: " + completed.stderr[-1600:])
        actual = pd.read_csv(output_path)
        if len(actual) != 150:
            raise ValueError("Extracted inference must produce 3 x 50 rows")
        differences = {}
        for name, expected_name in [
            ("predicted_z", "z"),
            ("predicted_raw_mean", "raw"),
            ("consensus_grade", "grade"),
        ]:
            delta = float(
                np.max(np.abs(actual[name].to_numpy() - expected[expected_name].reshape(-1)))
            )
            if delta > 1e-10:
                raise ValueError("Extracted prediction differs from final model: " + name)
            differences[name] = delta
    return {
        "status": "passed",
        "input_rows": 3,
        "prediction_rows": 150,
        "without_data_bundle_or_raw_sources": True,
        "max_abs_differences": differences,
        "environment": "existing isolated Python dependencies; extracted source and models",
    }


def contact_sheet():
    index = pd.read_csv(HERE / "tables/paper_figure_index.csv").set_index("source_id")
    groups = [
        ("数据核验与量表依据", [1, 2, 3, 4, 5]),
        ("问题一：预测、等级与鲁棒性", [6, 7, 8, 9, 10, 11, 12, 13, 31]),
        ("问题二：网络、归因与稳定性", list(range(14, 23))),
        ("问题三：生成、迁移与约束", list(range(23, 31)) + [32, 33, 34, 35]),
    ]
    font_path = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/msyh.ttc"

    def font(size):
        return (
            ImageFont.truetype(str(font_path), size)
            if font_path.exists()
            else ImageFont.load_default()
        )

    width = 2440
    margin = 36
    gap = 22
    cols = 4
    cell_w = (width - 2 * margin - (cols - 1) * gap) // cols
    cell_h = 350
    total_h = (
        130 + sum(75 + int(np.ceil(len(ids) / cols)) * (cell_h + gap) for _, ids in groups) + 40
    )
    canvas = Image.new("RGB", (width, total_h), "#F4F7F8")
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 25), "论文插图总览 · 35幅可追溯科学图", font=font(36), fill="#24557A")
    draw.text(
        (margin, 80),
        "PNG 300 dpi / PDF / SVG · 正文图号见各卡片 · 原图与绘图源随支撑材料提供",
        font=font(21),
        fill="#60747D",
    )
    y = 130
    for title, ids in groups:
        draw.rectangle((margin, y + 11, margin + 6, y + 45), fill="#299C95")
        draw.text((margin + 20, y + 8), title, font=font(28), fill="#243D4D")
        y += 75
        for k, source_id in enumerate(ids):
            x = margin + (k % cols) * (cell_w + gap)
            cy = y + (k // cols) * (cell_h + gap)
            draw.rounded_rectangle(
                (x, cy, x + cell_w, cy + cell_h),
                radius=10,
                fill="white",
                outline="#D6E0E5",
                width=2,
            )
            row = index.loc[source_id]
            img = Image.open(HERE / row.source_file).convert("RGB")
            img.thumbnail((cell_w - 24, cell_h - 80), Image.Resampling.LANCZOS)
            canvas.paste(
                img, (x + (cell_w - img.width) // 2, cy + 12 + (cell_h - 90 - img.height) // 2)
            )
            caption = str(row["caption"])
            max_chars = 25
            draw.text(
                (x + 12, cy + cell_h - 62), caption[:max_chars], font=font(20), fill="#243D4D"
            )
            if len(caption) > max_chars:
                draw.text(
                    (x + 12, cy + cell_h - 34),
                    caption[max_chars : max_chars * 2],
                    font=font(19),
                    fill="#60747D",
                )
        y += int(np.ceil(len(ids) / cols)) * (cell_h + gap)
    out = HERE / "figures/论文插图总览.png"
    canvas.save(out, dpi=(220, 220))
    return out


def _portable_json_bytes(path):
    value = json.loads(path.read_text("utf-8-sig"), parse_constant=lambda _: None)

    def clean(obj):
        if isinstance(obj, dict):
            return {k: clean(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [clean(v) for v in obj]
        if isinstance(obj, str):
            return obj.replace(str(ROOT), "<PROJECT_ROOT>").replace(
                ROOT.as_posix(), "<PROJECT_ROOT>"
            )
        return obj

    return json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")


def run():
    config = json.loads((HERE / "config.json").read_text("utf-8"))
    team = config["team_id"]
    stem = "A" + team
    check_path = HERE / "verification/final_checks.json"
    checks = json.loads(check_path.read_text("utf-8"))
    if checks.get("status") != "passed":
        raise ValueError("Final checks have not passed; no submission archive is created")
    out = ROOT / "deliverables" / team
    out.mkdir(parents=True, exist_ok=True)
    overview = contact_sheet()
    shutil.copy2(overview, out / "论文插图总览.png")
    for suffix in ["pdf", "docx", "md"]:
        shutil.copy2(HERE / f"paper/A_研究论文.{suffix}", out / f"{stem}.{suffix}")
    for path in (HERE / "results").glob("*.xlsx"):
        shutil.copy2(path, out / path.name)
    unsigned = out / "本人签署"
    unsigned.mkdir(exist_ok=True)
    for suffix in ["pdf", "docx"]:
        source = HERE / f"paper/{stem}承诺书_待本人签名.{suffix}"
        if source.exists():
            shutil.copy2(source, unsigned / source.name)
    readme = f"""# 提交文件索引\n\n报名编号：{team}；赛道A。文件命名按完整MCB报名编号原样构成。\n\n- `{stem}.pdf`：正式匿名论文，含正文、完整结果补充及全部计算源程序附录。\n- `{stem}.docx` / `.md`：可编辑源稿。\n- `{stem}附件.zip`：代码、配置、完整CSV/XLSX、模型、35幅PNG/PDF/SVG图、来源与核验结果。\n- 四份结果XLSX：Q1全部评分与验证、Q2完整Top-3与稳定性、Q3生成迁移、已修复的附件3品评卡。\n- `AI工具使用详情说明.pdf`：按用户要求由队伍汇总实际工作后自行编写，当前技术包不包含此正式文件；提交前须另行补齐。\n- `本人签署/`：已填赛道、报名号和确认学校的官方承诺书副本，三位队员签名和签署日期留空。须本人阅读并签名后，按规范另存为`{stem}承诺书.pdf`上传。\n\n正文中的模型改进仅指相同外层划分下、相对作者GBR参数族四配置重训基线的实测比较，不宣称复现全部原论文调参或已验证酿造/盲品改善。\n\n请队员阅读最终论文与AI使用声明，核对身份并完成签署。此目录未自动上传任何文件。\n"""
    (out / "提交文件索引.md").write_text(readme, encoding="utf-8")
    entries = {}

    def add(path, arc=None):
        if path.is_file() and not path.is_symlink():
            entries[arc or path.relative_to(ROOT).as_posix()] = path

    for pattern in [
        "*.py",
        "*.mjs",
        "*.ps1",
        "README.md",
        "PUBLICATION_VISUALS.md",
        "requirements.txt",
        "package.json",
    ]:
        for p in HERE.glob(pattern):
            if p.name == "build_auxiliary.py":
                continue
            add(p)
    for folder, extensions in [
        ("tables", {".csv", ".json", ".npz"}),
        ("reference_metadata", {".csv", ".json"}),
        ("figures", {".png", ".pdf", ".svg"}),
    ]:
        for p in (HERE / folder).rglob("*"):
            if p.suffix.lower() in extensions:
                add(p)
    for p in (HERE / "artifacts").glob("*"):
        if p.suffix.lower() not in {".csv", ".npz", ".json", ".joblib"}:
            continue
        if p.name == "data_bundle.npz" or p.name.startswith(
            ("workbook_payload_", "precompute_", "q1_final_cache_ready")
        ):
            continue
        add(p)
    for p in (HERE / "results").glob("*.xlsx"):
        add(p)
    for p in (HERE / "paper").glob("*"):
        if (
            p.suffix.lower() in {".md", ".json"}
            and "ai_disclosure_blocks" not in p.name
            and "AI工具使用详情说明" not in p.name
        ):
            add(p)
    for name in [
        "final_checks.json",
        "core_independent_check.json",
        "q2_independent_check.json",
        "xlsx_native_check.json",
        "paper_visual_review.json",
        "publication_visuals_manifest.json",
        "publication_source_check.json",
        "publication_visual_review.json",
    ]:
        add(HERE / "verification" / name)
    add(ROOT / "references/zenodo_v4_2026-10-24/source_manifest.json")
    add(ROOT / "references/official/2026-官方承诺书.docx")
    add(ROOT / "references/official/2026-10-22-论文格式及提交规范.pdf")
    # Team identity is kept in the separate unsigned form, not the research configuration.
    portable_config = {
        k: v for k, v in config.items() if k not in {"team_name", "school", "instructor"}
    }
    archive = out / f"{stem}附件.zip"
    manifest = []
    temporary = archive.with_suffix(".zip.building")
    with zipfile.ZipFile(
        temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as bundle:
        for arc, path in sorted(entries.items()):
            content = (
                _portable_json_bytes(path) if path.suffix.lower() == ".json" else path.read_bytes()
            )
            bundle.writestr(arc, content)
            manifest.append(
                {"file": arc, "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}
            )
        content = json.dumps(portable_config, ensure_ascii=False, indent=2).encode("utf-8")
        bundle.writestr("solution/config.json", content)
        manifest.append(
            {
                "file": "solution/config.json",
                "bytes": len(content),
                "sha256": hashlib.sha256(content).hexdigest(),
            }
        )
        bundle.writestr("MANIFEST.sha256.json", json.dumps(manifest, ensure_ascii=False, indent=2))
        bundle.writestr("提交文件索引.md", readme)
    temporary.replace(archive)
    with zipfile.ZipFile(archive) as bundle:
        if bundle.testzip() is not None:
            raise ValueError("Archive integrity check failed")
        prohibited = ["node_modules/", ".venv/", "q1_cache/", "data_bundle.npz", "wxid_"]
        if any(any(x in name for x in prohibited) for name in bundle.namelist()):
            raise ValueError("Unexpected cache or original data in archive")
        for entry in manifest:
            if hashlib.sha256(bundle.read(entry["file"])).hexdigest() != entry["sha256"]:
                raise ValueError("Archive manifest mismatch")
    smoke = extracted_inference_smoke(archive)
    (out / "解压运行核验.json").write_text(
        json.dumps(smoke, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    hashes = [
        {"file": str(p.relative_to(out)), "bytes": p.stat().st_size, "sha256": sha256(p)}
        for p in out.rglob("*")
        if p.is_file() and p.name != "SHA256校验清单.json"
    ]
    (out / "SHA256校验清单.json").write_text(
        json.dumps(hashes, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "output": str(out),
                "archive_files": len(entries) + 3,
                "archive_bytes": archive.stat().st_size,
                "zip_integrity": "passed",
                "manifest": "verified",
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    run()

"""Run both submissions in a fresh directory without changing the archived results."""
import argparse
import csv
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def run(folder, *args):
    subprocess.run([sys.executable, "-B", "-X", "utf8", *args], cwd=folder, check=True)


def read(path, count):
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    if len(rows) != count:
        raise ValueError(f"{path}: expected {count} rows, got {len(rows)}")
    return rows


def compare(actual, reference, count):
    for row, expected in zip(read(actual, count), read(reference, count)):
        if row.keys() != expected.keys():
            raise ValueError(f"{actual}: unexpected fields")
        for key, value in expected.items():
            if row[key] != value:
                import math
                if not math.isclose(float(row[key]), float(value), abs_tol=1e-7, rel_tol=1e-6):
                    raise ValueError(f"{actual}: mismatch for {key}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Recalculate the held-out metrics")
    args = parser.parse_args()
    (ROOT / "runs").mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(dir=ROOT / "runs", prefix="beer-"))
    print(f"Run directory: {out}", flush=True)
    run(ROOT, "solution/run_all.py", "--predict", "examples/preliminary.csv",
        "--output", out / "preliminary.csv")
    compare(out / "preliminary.csv", ROOT / "examples/preliminary_expected.csv", 250)
    run(ROOT, "semifinal/src/prepare_workspace.py", "--official", "data/semifinal",
        "--out", out / "workspace")
    work = out / "workspace/autonomous_solution_v4"
    for label, script, sample in [("default", "predict", "full"),
                                  ("heavy", "predict", "heavy"),
                                  ("research", "predict_research", "heavy")]:
        run(work, script + ".py", f"reference/v3/demo/{sample}_input.csv",
            "--rate", "0.7" if sample == "heavy" else "0", "--out", out / label)
        read(out / label / "sensory.csv", 200)
        if label != "research":
            read(out / label / "style_risk.csv", 5)
    archive = ROOT / "semifinal/results/inference_examples"
    for label, ref, table in [("default", "predict_v4_default", "style_risk.csv"),
                              ("research", "predict_v4_heavy", "predictions.csv")]:
        for name, count in [(table, 5), ("sensory.csv", 200)]:
            compare(out / label / name, archive / ref / name, count)
    if args.verify:
        run(work, "verify_numeric.py", "--with-official")
    print(f"OK | 250 preliminary rows | 3 x 200 semifinal rows | {out}")


if __name__ == "__main__":
    main()

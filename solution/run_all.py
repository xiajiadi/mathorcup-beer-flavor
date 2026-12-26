# AI辅助：OpenAI Codex（GPT-6.1-sol，OpenAI，2026-10-27）；实际范围见论文AI标记；详情由队伍另行汇总。
"""Reproducible command-line entrypoint. AI-assisted; see AI disclosure.

Official input data are intentionally not redistributed in the support archive.
"""

from pathlib import Path
import argparse
import json
import os
import sys
import subprocess
import time

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(
        description="MathorCup A: data, nested prediction, stable attribution and constrained generation"
    )
    p.add_argument(
        "--data-dir", type=Path, help="Folder containing official attachments 1.csv through 8.xlsx"
    )
    p.add_argument(
        "--raw-sensory", type=Path, help="Author-released Raw sensory data anonymized.csv"
    )
    p.add_argument(
        "--stages",
        nargs="+",
        default=[
            "data",
            "q1",
            "benchmark",
            "sensitivity",
            "q2",
            "q3",
            "design",
            "evidence",
            "visuals",
        ],
        choices=[
            "data",
            "q1",
            "benchmark",
            "sensitivity",
            "q2",
            "q3",
            "design",
            "evidence",
            "visuals",
            "paper",
            "results",
            "verify",
        ],
    )
    p.add_argument(
        "--predict", type=Path, help="Predict a new chemical CSV using the saved final model"
    )
    p.add_argument("--output", type=Path, default=HERE / "tables/new_predictions.csv")
    args = p.parse_args()
    if args.data_dir:
        os.environ["MATHORCUP_DATA_DIR"] = str(args.data_dir.resolve())
    if args.raw_sensory:
        os.environ["MATHORCUP_RAW_SENSORY"] = str(args.raw_sensory.resolve())
    os.environ.setdefault("JOBLIB_TEMP_FOLDER", str(HERE / "artifacts/joblib_temp"))
    if args.predict:
        import numpy as np
        import pandas as pd
        import joblib

        model = joblib.load(HERE / "artifacts/q1_predictor.joblib")
        source = pd.read_csv(args.predict)
        expected = list(model.feature_names)
        absent = [c for c in expected if c not in source]
        if len(absent) == len(expected):
            raise ValueError(
                "Input has no recognized chemical fields; column names must match attachment 1.csv"
            )
        x = source.reindex(columns=expected).apply(pd.to_numeric, errors="coerce").to_numpy(float)
        result = model.predict(x)
        rows = []
        for i in range(len(source)):
            beer = source.iloc[i].get("beer", i + 1)
            for j, name in enumerate(model.target_names):
                rows.append(
                    {
                        "beer": beer,
                        "target": name,
                        "predicted_z": result["z"][i, j],
                        "predicted_raw_mean": result["raw"][i, j],
                        "consensus_grade": int(result["grade"][i, j]),
                        "lower95_raw": result.get("lower_raw", np.full_like(result["raw"], np.nan))[
                            i, j
                        ],
                        "upper95_raw": result.get("upper_raw", np.full_like(result["raw"], np.nan))[
                            i, j
                        ],
                        "feature_missing_fraction": float(np.isnan(x[i]).mean()),
                    }
                )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(args.output, index=False, encoding="utf-8-sig")
        print(
            json.dumps(
                {"output": str(args.output), "beers": len(source), "missing_input_columns": absent},
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    log = []
    for stage in args.stages:
        t = time.perf_counter()
        script = {
            "data": "data.py",
            "q1": "q1.py",
            "benchmark": "benchmark.py",
            "sensitivity": "q1_sensitivity.py",
            "q2": "q2.py",
            "q3": "q3.py",
            "design": "q3_feasible_design.py",
            "evidence": "extra_evidence.py",
            "visuals": "publication_visuals.py",
            "paper": "assemble_paper.py",
            "results": "export_results.py",
            "verify": "verify_submission.py",
        }[stage]
        command = [sys.executable, "-u", "-X", "utf8", str(HERE / script)]
        print("RUN", stage, flush=True)
        subprocess.run(command, check=True, cwd=HERE.parent, env=os.environ.copy())
        if stage == "sensitivity":
            subprocess.run(
                [sys.executable, "-X", "utf8", str(HERE / "weight_solver_audit.py")],
                check=True,
                cwd=HERE.parent,
                env=os.environ.copy(),
            )
            subprocess.run(
                [sys.executable, "-X", "utf8", str(HERE / "q1.py"), "--plots-only"],
                check=True,
                cwd=HERE.parent,
                env=os.environ.copy(),
            )
        log.append({"stage": stage, "seconds": time.perf_counter() - t})
    (HERE / "artifacts").mkdir(exist_ok=True)
    (HERE / "artifacts/entrypoint_run.json").write_text(
        json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()

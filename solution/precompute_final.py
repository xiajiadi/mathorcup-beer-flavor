# AI辅助：OpenAI Codex（GPT-6.1-sol，OpenAI，2026-10-27）；实际范围见论文AI标记；详情由队伍另行汇总。
"""Precompute only the final/full-data cache, independently of outer-fold caches.

AI-assisted performance orchestration. It never supplies models or predictions
to outer-fold evaluation; tag ownership is strictly 'final'.
"""

import os

os.environ.setdefault("MATHORCUP_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import numpy as np
from data import load_data, ARTIFACTS
from q1 import nested_fit
from common import write_json
import time

if __name__ == "__main__":
    started = time.perf_counter()
    d = load_data()
    predictor, selection, _, weights = nested_fit(
        d["X_raw"], np.column_stack([d["y_z"], d["y_raw"]]), "final"
    )
    write_json(
        ARTIFACTS / "q1_final_cache_ready.json",
        {
            "status": "complete",
            "selection": selection,
            "global_weights": weights,
            "seconds": time.perf_counter() - started,
            "threads": int(os.environ["MATHORCUP_THREADS"]),
            "scope": "full-data design cache only; isolated from all outer tags",
        },
    )
    print("Final cache ready; no outer-fold prediction was supplied by this process.", flush=True)

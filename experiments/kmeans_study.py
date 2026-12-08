"""K-Means study (Role 2). Run from the project root:

    python experiments/kmeans_study.py

Runs the sequential engine for every dataset size x K and writes:
    tests/golden_kmeans.json         reference answers for Roles 4 and 5 (final centers, SSE, iterations)
    experiments/kmeans_study.csv     SSE and iterations vs K and dataset size, for Role 9

Multi-core and Dask runs must use the SAME settings (SETTINGS below, same chunk_size) and
should give the same centers, SSE and iterations. Compare with a tolerance, not exact equality:
another chunk_size, or another computer (different NumPy/BLAS), changes the last digits.
"""
import csv
import json
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from contracts import ExperimentConfig  # noqa: E402
from engines import sequential_engine  # noqa: E402

SIZES = [10_000, 100_000, 1_000_000]
KS = [3, 5, 8]
SETTINGS = dict(d=2, k_true=5, max_iter=100, tol=1e-4)     # same as batch.py
CHUNK_SIZE = 50_000
SEED = 42


def run_case(n_points: int, k: int):
    params = dict(SETTINGS, n_points=n_points, k=k)
    config = ExperimentConfig("kmeans", params, "sequential", 1, CHUNK_SIZE, "dynamic", 1, SEED)
    result = sequential_engine.run(config)
    if result.error:
        raise RuntimeError(f"n={n_points} k={k}: {result.error}")
    final = result.final_output
    return {
        "n_points": n_points,
        "k": k,
        "iterations": final["iteration"],          # real K-Means iterations (not RunResult.iterations, which is +1)
        "converged": final["shift"] <= SETTINGS["tol"],
        "final_sse": final["quality"],
        "final_shift": final["shift"],
        "centers": final["centers"].tolist(),
    }


def main():
    cases = []
    for n_points in SIZES:
        for k in KS:
            case = run_case(n_points, k)
            cases.append(case)
            print(f"n={n_points:>9,} k={k} iterations={case['iterations']:>3} "
                  f"converged={case['converged']!s:5} SSE={case['final_sse']:.4f}", flush=True)

    golden = {
        "description": "Sequential reference results for K-Means (Role 2). Use the same settings and chunk_size.",
        "seed": SEED,
        "chunk_size": CHUNK_SIZE,
        "settings": SETTINGS,
        "numpy_version": np.__version__,
        "compare_with": "iterations must be equal; centers np.allclose(atol=1e-6); SSE relative tolerance 1e-9",
        "cases": cases,
    }
    with open(os.path.join(ROOT, "tests", "golden_kmeans.json"), "w") as f:
        json.dump(golden, f, indent=2)

    columns = ["n_points", "k", "iterations", "converged", "final_sse"]
    with open(os.path.join(ROOT, "experiments", "kmeans_study.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for case in cases:
            writer.writerow({column: case[column] for column in columns})
    print("wrote tests/golden_kmeans.json and experiments/kmeans_study.csv")


if __name__ == "__main__":
    main()

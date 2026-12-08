"""Compare our K-Means with scikit-learn's KMeans (Role 2). scikit-learn is used ONLY here,
as an independent check. Run from the project root:

    python tests/kmeans_reference_check.py                  # 10k, 100k and 1M points
    python tests/kmeans_reference_check.py --sizes 10000    # only some sizes

Both start from the same initial centers. We stop on (almost) no movement (tol=1e-10) and give
both 300 iterations, so they should end at the same centers; any remaining difference is only
floating-point rounding. Exit code is 1 if any case does not match.
"""
import argparse
import os
import sys

import numpy as np
from sklearn.cluster import KMeans

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from contracts import ExperimentConfig  # noqa: E402
from engines import sequential_engine  # noqa: E402
from problems import kmeans_problem as km  # noqa: E402

MAX_ITER = 300
ATOL = 1e-6


def check(n_points: int, k: int, chunk_size: int, seed: int) -> bool:
    params = dict(n_points=n_points, d=2, k=k, k_true=5, max_iter=MAX_ITER, tol=1e-10)
    data = km.make_data(params, seed)
    initial_centers = km.initial_state(data, params, seed)["centers"]

    ours = sequential_engine.run(ExperimentConfig("kmeans", params, "sequential", 1, chunk_size, "dynamic", 1, seed))
    ours = ours.final_output

    reference = KMeans(n_clusters=k, init=initial_centers, n_init=1, algorithm="lloyd",
                       tol=0, max_iter=MAX_ITER).fit(data)

    max_center_diff = float(np.abs(ours["centers"] - reference.cluster_centers_).max())
    sse_rel_diff = abs(ours["quality"] - reference.inertia_) / reference.inertia_
    ok = bool(np.allclose(ours["centers"], reference.cluster_centers_, atol=ATOL)) and sse_rel_diff < 1e-9
    print(f"n={n_points:>9,} k={k} iterations ours/sklearn={ours['iteration']:>3}/{reference.n_iter_:<3} "
          f"max|center diff|={max_center_diff:.2e} SSE rel diff={sse_rel_diff:.1e} -> {'OK' if ok else 'MISMATCH'}",
          flush=True)
    return ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=[10_000, 100_000, 1_000_000])
    parser.add_argument("--ks", type=int, nargs="+", default=[3, 5, 8])
    parser.add_argument("--chunk", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    results = [check(n, k, args.chunk, args.seed) for n in args.sizes for k in args.ks]
    print("ALL MATCH" if all(results) else "SOME CASES DO NOT MATCH")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()

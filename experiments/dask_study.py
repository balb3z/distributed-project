"""Dask study (Role 5). Run from the project root:

    python experiments/dask_study.py                    # K-Means and Monte Carlo
    python experiments/dask_study.py --problem kmeans --n 1000000 --max-iter 20
    python experiments/dask_study.py --small            # quick test

For every chunk size (100, 1000, 10000, 50000) it runs Dask and multi-core with the same
settings and writes experiments/dask_study.csv for Role 9:
    chunk size vs total time, task creation time and peak RAM, and Dask overhead vs multi-core.

overhead_est = total_time - compute_time / workers   (same formula as Role 9's chart)

K-Means is capped with --max-iter, because 10,000 tiny chunks x 100 iterations takes very long.
"""
import argparse
import csv
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from contracts import ExperimentConfig, load_engine  # noqa: E402
from monitor import Monitor  # noqa: E402

COLUMNS = ["problem", "mode", "size", "workers", "chunk_size", "n_chunks", "scheduling", "rep",
           "total_time", "compute_time", "overhead_est", "task_creation_time", "scatter_time",
           "startup_time", "n_tasks", "peak_ram_mb", "iterations"]


def one_run(problem, params, mode, workers, chunk, sched, seed):
    config = ExperimentConfig(problem, dict(params), mode, workers, chunk, sched, 1, seed)
    mon = Monitor()
    mon.start()
    result = None
    try:
        result = load_engine(mode).run(config)
    finally:
        mon.stop(result)
    if result.error:
        raise RuntimeError(f"{mode} chunk={chunk}: {result.error}")
    info = getattr(result, "dask_info", {})
    size = params.get("n_points") or params.get("n_sims")
    n_chunks = -(-size // chunk)
    return {
        "problem": problem, "mode": mode, "size": size, "workers": workers,
        "chunk_size": chunk, "n_chunks": n_chunks, "scheduling": sched, "seed": seed,
        "total_time": round(result.total_time, 4),
        "compute_time": round(result.compute_time, 4),
        "overhead_est": round(result.total_time - result.compute_time / workers, 4),
        "task_creation_time": round(info.get("task_creation_time", 0), 4),
        "scatter_time": round(info.get("scatter_time", 0), 4),
        "startup_time": round(info.get("cluster_startup_time", 0), 4),
        "n_tasks": info.get("n_tasks", len(result.task_events)),
        "peak_ram_mb": round(result.peak_ram / 1e6, 1),
        "iterations": result.iterations,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--problem", choices=["kmeans", "montecarlo", "both"], default="both")
    ap.add_argument("--n", type=int, help="points or simulations (default 100000 / 1000000)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--chunks", type=int, nargs="+", default=[100, 1_000, 10_000, 50_000])
    ap.add_argument("--max-iter", type=int, default=20)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=os.path.join("experiments", "dask_study.csv"))
    ap.add_argument("--small", action="store_true", help="tiny grid for testing")
    a = ap.parse_args()

    problems = ["kmeans", "montecarlo"] if a.problem == "both" else [a.problem]
    if a.small:
        a.chunks, a.reps, a.workers, a.max_iter = [500, 2_000], 1, 2, 5

    rows = []
    for problem in problems:
        if problem == "kmeans":
            n = a.n or (5_000 if a.small else 100_000)
            params = dict(n_points=n, d=2, k=5, k_true=5, max_iter=a.max_iter, tol=1e-4)
        else:
            n = a.n or (20_000 if a.small else 1_000_000)
            params = dict(n_sims=n)
        for chunk in a.chunks:
            for mode in ("multicore", "dask"):
                for rep in range(a.reps):
                    row = one_run(problem, params, mode, a.workers, chunk, "dynamic", a.seed + rep)
                    row["rep"] = rep
                    rows.append(row)
                    print(f"{problem:10s} {mode:9s} n={n:>9} chunk={chunk:>6} rep={rep} "
                          f"time={row['total_time']:.2f}s creation={row['task_creation_time']:.3f}s "
                          f"ram={row['peak_ram_mb']:.0f}MB", flush=True)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print("results in", a.out)


if __name__ == "__main__":
    main()

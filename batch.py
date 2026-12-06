"""Batch experiments: sizes x workers x chunk sizes x modes x repetitions (Role 1).

    python batch.py --problem kmeans                 # full study -> experiments/results.csv
    python batch.py --problem montecarlo --small     # quick smoke test
    python batch.py --problem kmeans --modes multicore --scheduling static dynamic   # Role 4 study

Sequential runs once per size and chunk size (workers/scheduling do not apply), and runs
first so every parallel row gets a speedup.
"""
import argparse

from contracts import ExperimentConfig
from orchestrator import run_experiment

DEFAULTS = {
    "kmeans": dict(sizes=[10_000, 100_000, 1_000_000], size_key="n_points",
                   params=dict(d=2, k=5, k_true=5, max_iter=100, tol=1e-4)),
    "montecarlo": dict(sizes=[100_000, 1_000_000, 10_000_000], size_key="n_sims", params={}),
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--problem", choices=list(DEFAULTS), required=True)
    ap.add_argument("--sizes", type=int, nargs="+")
    ap.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--chunks", type=int, nargs="+", default=[1_000, 10_000, 50_000])
    ap.add_argument("--modes", nargs="+", default=["sequential", "multicore", "dask"])
    ap.add_argument("--scheduling", nargs="+", default=["dynamic"])
    ap.add_argument("--k", type=int, nargs="+", default=[5], help="kmeans only")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="experiments/results.csv")
    ap.add_argument("--small", action="store_true", help="tiny grid for testing")
    a = ap.parse_args(argv)

    spec = DEFAULTS[a.problem]
    sizes = a.sizes or spec["sizes"]
    if a.small:
        sizes, a.workers, a.chunks, a.reps = [2_000, 5_000], [1, 2], [500, 1_000], 1
    modes = sorted(a.modes, key=lambda m: m != "sequential")  # sequential first
    ks = a.k if a.problem == "kmeans" else [None]

    plan = []
    for size in sizes:
        for k in ks:
            for chunk in a.chunks:
                for mode in modes:
                    single = mode == "sequential"
                    for w in ([1] if single else a.workers):
                        for sched in (["dynamic"] if single else a.scheduling):
                            params = {**spec["params"], spec["size_key"]: size}
                            if k is not None:
                                params["k"] = k
                            plan.append(ExperimentConfig(a.problem, params, mode, w, chunk, sched, a.reps, a.seed))

    for i, cfg in enumerate(plan, 1):
        results = run_experiment(cfg, history_path=a.out)
        times = ", ".join(f"{r.total_time:.3f}s" if not r.error else r.error for r in results)
        print(f"[{i}/{len(plan)}] {cfg.mode:10s} size={cfg.size():>9} w={cfg.n_workers} "
              f"chunk={cfg.chunk_size} {cfg.scheduling:7s} -> {times}", flush=True)
    print("results in", a.out)


if __name__ == "__main__":
    main()

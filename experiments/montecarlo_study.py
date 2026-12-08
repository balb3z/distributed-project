"""Monte Carlo study (Role 3). Run from the project root:

    python experiments/montecarlo_study.py              # golden file + accuracy study + plot
    python experiments/montecarlo_study.py --golden     # only tests/golden_mc.json
    python experiments/montecarlo_study.py --accuracy   # only the accuracy study

Writes:
    tests/golden_mc.json                reference answers for Roles 4 and 5 (100k, 1M, 10M simulations)
    experiments/montecarlo_accuracy.csv spread of the mean and of VaR 95% over 20 seeds, per N (for Role 9)
    experiments/montecarlo_accuracy.png the same as a log-log plot, with a 1/sqrt(N) reference line

Multi-core and Dask runs must use the SAME seed and chunk_size as a golden case; they
should then give the same numbers (seeds belong to chunks, not workers). Compare with
rel=1e-9: another computer (different NumPy/BLAS) can change the last digits.
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from contracts import ExperimentConfig  # noqa: E402
from engines import sequential_engine  # noqa: E402
from problems import montecarlo_problem as mc  # noqa: E402

GOLDEN_SIZES = [100_000, 1_000_000, 10_000_000]
GOLDEN_CHUNK_SIZES = [10_000, 50_000]        # ExperimentConfig default and the K-Means golden chunk size
SEED = 42

ACCURACY_SIZES = [1_000, 10_000, 100_000, 1_000_000, 10_000_000]
ACCURACY_SEEDS = 20
ACCURACY_CHUNK_SIZE = 50_000
STAT_KEYS = ["mean", "std", "p_loss", "var95", "cvar99"]


def run(n_sims: int, chunk_size: int, seed: int) -> dict:
    config = ExperimentConfig("montecarlo", {"n_sims": n_sims}, "sequential", 1, chunk_size, "dynamic", 1, seed)
    result = sequential_engine.run(config)
    if result.error:
        raise RuntimeError(f"n_sims={n_sims} chunk_size={chunk_size} seed={seed}: {result.error}")
    return result.final_output


def make_golden():
    cases = []
    for chunk_size in GOLDEN_CHUNK_SIZES:
        for n_sims in GOLDEN_SIZES:
            t0 = time.perf_counter()
            out = run(n_sims, chunk_size, SEED)
            cases.append({"n_sims": n_sims, "chunk_size": chunk_size,
                          "n_chunks": -(-n_sims // chunk_size), **{k: out[k] for k in STAT_KEYS}})
            print(f"golden n={n_sims:>10,} chunk={chunk_size:>6} mean={out['mean']:.6f} "
                  f"VaR95={out['var95']:.6f} CVaR99={out['cvar99']:.6f} ({time.perf_counter() - t0:.2f}s)", flush=True)

    data = mc.default_params()
    golden = {
        "description": "Sequential reference results for Monte Carlo (Role 3). Use the same seed AND chunk_size.",
        "seed": SEED,
        "params": "problems/montecarlo_params.json (the default set)",
        "assets": data["assets"],
        "initial_value": data["initial_value"],
        "horizon": data["horizon"],
        "expected_return_analytic": mc.analytic_mean(mc.initial_state(data, {}, SEED)),
        "numpy_version": np.__version__,
        "compare_with": "same seed and chunk_size -> every statistic pytest.approx(rel=1e-9); "
                        "VaR/CVaR are positive loss fractions of initial_value",
        "cases": cases,
    }
    path = os.path.join(ROOT, "tests", "golden_mc.json")
    with open(path, "w") as f:
        json.dump(golden, f, indent=2)
    print("wrote", os.path.relpath(path, ROOT))


def accuracy_study():
    """Repeat every N with 20 seeds; the spread (std over seeds) should shrink like 1/sqrt(N)."""
    rows = []
    for n_sims in ACCURACY_SIZES:
        t0 = time.perf_counter()
        outs = [run(n_sims, ACCURACY_CHUNK_SIZE, seed) for seed in range(ACCURACY_SEEDS)]
        row = {"n_sims": n_sims, "seeds": ACCURACY_SEEDS}
        for key in ("mean", "var95", "cvar99", "p_loss"):
            values = np.array([o[key] for o in outs])
            row[f"{key}_avg"] = values.mean()
            row[f"{key}_spread"] = values.std(ddof=1)
        rows.append(row)
        print(f"accuracy n={n_sims:>10,} spread(mean)={row['mean_spread']:.2e} "
              f"spread(VaR95)={row['var95_spread']:.2e} ({time.perf_counter() - t0:.1f}s)", flush=True)

    # slope of log(spread) vs log(N): 1/sqrt(N) means slope = -0.5
    logn = np.log10([r["n_sims"] for r in rows])
    for key in ("mean", "var95"):
        slope = np.polyfit(logn, np.log10([r[f"{key}_spread"] for r in rows]), 1)[0]
        for r in rows:
            r[f"{key}_slope"] = round(float(slope), 4)
        print(f"log-log slope of spread({key}) vs N: {slope:.3f}  (expected -0.5)")

    path = os.path.join(ROOT, "experiments", "montecarlo_accuracy.csv")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", os.path.relpath(path, ROOT))
    plot(rows)


def plot(rows):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: plot skipped")
        return
    n = np.array([r["n_sims"] for r in rows], dtype=float)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for key, label, color in (("mean", "mean return", "#2a6fdb"), ("var95", "VaR 95%", "#d9534f")):
        spread = np.array([r[f"{key}_spread"] for r in rows])
        ax.loglog(n, spread, "o-", color=color, label=f"spread of {label} (slope {rows[0][f'{key}_slope']:.2f})")
        ax.loglog(n, spread[0] * np.sqrt(n[0] / n), "--", color=color, alpha=0.45, linewidth=1)
    ax.plot([], [], "--", color="grey", label=r"$1/\sqrt{N}$ reference")
    ax.set_xlabel("number of simulations N")
    ax.set_ylabel(f"std over {rows[0]['seeds']} seeds")
    ax.set_title("Monte Carlo accuracy: spread shrinks like 1/sqrt(N)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    path = os.path.join(ROOT, "experiments", "montecarlo_accuracy.png")
    fig.savefig(path, dpi=150)
    print("wrote", os.path.relpath(path, ROOT))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--golden", action="store_true", help="only write tests/golden_mc.json")
    ap.add_argument("--accuracy", action="store_true", help="only run the accuracy study")
    a = ap.parse_args(argv)
    both = not (a.golden or a.accuracy)
    if a.golden or both:
        make_golden()
    if a.accuracy or both:
        accuracy_study()


if __name__ == "__main__":
    main()

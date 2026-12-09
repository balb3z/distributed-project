"""Turns the values of the Configure & Run screen into a list of experiments (Role 8).

No tkinter here, so it can be tested without a window. Every item of the plan is

    {"kind": "run" | "fault", "label": str, "config": ExperimentConfig, "fault": {...}}

and is validated with ExperimentConfig.validate(), so the GUI shows the same clear
messages as the rest of the project."""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field, replace

import contracts
from contracts import ExperimentConfig

# Role 6's skewed workload is a Problem module; register it so validate() accepts it
# (done at run time, contracts.py itself is not touched).
contracts.PROBLEMS.setdefault("load_balancer", "load_balancer")

PROBLEM_NAMES = {"kmeans": "K-Means clustering", "montecarlo": "Monte Carlo"}
MODE_NAMES = {"sequential": "Sequential", "multicore": "Multi-core", "dask": "Distributed (Dask)"}
SCHED_NAMES = {"static": "Static", "dynamic": "Dynamic"}

EXPERIMENTS = {
    "single": "Single run",
    "compare": "Compare the 3 modes",
    "workers": "Worker scaling sweep",
    "chunks": "Chunk-size sweep",
    "scheduling": "Static vs dynamic scheduling",
    "loadbalance": "Load balancing demo",
    "fault": "Fault tolerance demo",
}
EXPERIMENT_HELP = {
    "single": "Runs one configuration: the mode, workers, chunk size and scheduling chosen above.",
    "compare": "Runs sequential, multi-core and Dask with the same data, seed, workers and chunk "
               "size. Feeds chart 1 (execution time).",
    "workers": "Runs the sequential baseline once, then the parallel mode(s) once per worker "
               "count of the list. Feeds chart 2 (speedup and efficiency).",
    "chunks": "Runs the sequential baseline once, then the parallel mode(s) once per chunk size "
              "of the list. Feeds chart 3 (effect of chunk size).",
    "scheduling": "Runs multi-core and Dask with static and with dynamic scheduling.",
    "loadbalance": "Monte Carlo with a few heavy chunks (Role 6). Runs static, dynamic and "
                   "dynamic + LPT (largest chunk first). Select two runs in the Results table "
                   "to see the worker timelines side by side (chart 4).",
    "fault": "Dask run in which one busy worker is killed. Shows detection, rescheduling and "
             "recovery live, then checks that every task finished once and the result is right.",
}

LB_DEFAULTS = {"skew_heavy_fraction": 0.10, "skew_ratio": 10, "skew_sleep_per_1k": 0.01}


@dataclass
class ExperimentForm:
    problem: str = "kmeans"                 # kmeans | montecarlo
    source: str = "generate"                # generate | file
    size: int = 100_000                     # points or simulations
    d: int = 2
    k: int = 5
    k_true: int = 5
    max_iter: int = 100
    tol: float = 1e-4
    file_path: str = ""                     # kmeans: points file, montecarlo: portfolio JSON
    file_rows: int = 0                      # rows of the points file (for the history table)
    mode: str = "multicore"
    workers: int = 4
    chunk_size: int = 10_000
    scheduling: str = "dynamic"
    repetitions: int = 3
    seed: int = 42
    experiment: str = "single"
    workers_list: list = field(default_factory=lambda: [1, 2, 4])
    chunks_list: list = field(default_factory=lambda: [100, 1_000, 10_000, 50_000])
    baseline: bool = True                   # include a sequential run in sweeps
    fault_after: int | None = None          # kill after this many finished tasks (None = auto)
    fault_restart: bool = False             # True: Dask restarts the killed worker


# --------------------------------------------------------------------------- #
# Parsing helpers (used by the screen for the text fields)
# --------------------------------------------------------------------------- #
def parse_int(text, name: str, lo: int = 1, hi: int | None = None) -> int:
    s = str(text).strip().replace(",", "").replace("_", "").replace(" ", "")
    try:
        v = float(s)
    except ValueError:
        raise ValueError(f"{name} must be a whole number (got {str(text).strip()!r})") from None
    if v != int(v):
        raise ValueError(f"{name} must be a whole number (got {str(text).strip()!r})")
    v = int(v)
    if v < lo:
        raise ValueError(f"{name} must be at least {lo:,} (got {v:,})")
    if hi is not None and v > hi:
        raise ValueError(f"{name} must be at most {hi:,} (got {v:,})")
    return v


def parse_float(text, name: str, lo: float = 0.0) -> float:
    try:
        v = float(str(text).strip())
    except ValueError:
        raise ValueError(f"{name} must be a number (got {str(text).strip()!r})") from None
    if not v > lo:
        raise ValueError(f"{name} must be greater than {lo:g} (got {v:g})")
    return v


def parse_int_list(text, name: str, lo: int = 1) -> list:
    parts = [p for p in str(text).replace(";", ",").replace(" ", ",").split(",") if p.strip()]
    if not parts:
        raise ValueError(f"{name}: enter at least one value, for example 1, 2, 4")
    out = []
    for p in parts:
        v = parse_int(p, name, lo)
        if v not in out:
            out.append(v)
    return out


def inspect_points_file(path: str):
    """Quick look at a K-Means file -> (rows, dims). Raises ValueError with a clear message."""
    import numpy as np
    if not os.path.isfile(path):
        raise ValueError(f"file not found: {path}")
    try:
        if path.lower().endswith(".npy"):
            arr = np.load(path, mmap_mode="r")
            if arr.ndim != 2:
                raise ValueError("the .npy file must hold a 2-D array (points x dimensions)")
            return int(arr.shape[0]), int(arr.shape[1])
        rows, dims = 0, 0
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                parts = [p for p in line.strip().split(",") if p != ""]
                if not parts:
                    continue
                try:
                    vals = [float(p) for p in parts]
                except ValueError:
                    continue                    # header row or text line
                rows += 1
                dims = dims or len(vals)
        if rows == 0:
            raise ValueError("no numeric rows found in the file")
        return rows, dims
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot read {os.path.basename(path)}: {exc}") from exc


# --------------------------------------------------------------------------- #
# The plan
# --------------------------------------------------------------------------- #
def base_params(f: ExperimentForm) -> dict:
    if f.problem == "kmeans":
        p = {"k": f.k, "max_iter": f.max_iter, "tol": f.tol}
        if f.source == "file":
            p.update(data_path=f.file_path, n_points=f.file_rows)
        else:
            p.update(n_points=f.size, d=f.d, k_true=f.k_true)
        return p
    p = {"n_sims": f.size}
    if f.source == "file":
        p["params_path"] = f.file_path
    return p


def check_form(f: ExperimentForm) -> None:
    """Checks that ExperimentConfig.validate() does not do (data and parameter sanity)."""
    if f.problem not in PROBLEM_NAMES:
        raise ValueError("choose a problem")
    if f.size < 1:
        raise ValueError("the dataset size must be at least 1")
    if f.problem == "kmeans":
        if f.source == "file":
            if not f.file_path:
                raise ValueError("choose a points file (.csv or .npy) or switch to 'Generate synthetic'")
            if f.file_rows < 1:
                raise ValueError("the points file has no numeric rows")
        n = f.file_rows if f.source == "file" else f.size
        if f.k < 1:
            raise ValueError("K must be at least 1")
        if f.k > n:
            raise ValueError(f"K ({f.k}) cannot be larger than the number of points ({n:,})")
        if f.source == "generate" and (f.d < 1 or f.k_true < 1):
            raise ValueError("dimensions and true clusters must be at least 1")
    elif f.source == "file":
        if not f.file_path:
            raise ValueError("choose a portfolio JSON file or switch to 'Generate synthetic'")
        from problems import montecarlo_problem as mc
        mc.load_params(f.file_path)             # raises ValueError with a clear message
    if f.experiment not in EXPERIMENTS:
        raise ValueError("choose an experiment type")


def build_plan(f: ExperimentForm) -> list:
    check_form(f)
    size_chunk = f.chunk_size

    def cfg(mode, workers, chunk, sched, reps=None, params=None, problem=None):
        return ExperimentConfig(problem or f.problem, dict(params if params is not None else base_params(f)),
                                mode, workers if mode != "sequential" else 1, chunk,
                                sched if mode != "sequential" else "dynamic",
                                reps or f.repetitions, f.seed)

    def run(label, c):
        return {"kind": "run", "label": label, "config": c}

    parallel = [f.mode] if f.mode != "sequential" else ["multicore", "dask"]
    plan = []
    e = f.experiment

    if e == "single":
        plan.append(run(f"{MODE_NAMES[f.mode]}, {f.workers} worker(s), chunk {f.chunk_size:,}",
                        cfg(f.mode, f.workers, f.chunk_size, f.scheduling)))
    elif e == "compare":
        plan.append(run("Sequential", cfg("sequential", 1, f.chunk_size, "dynamic")))
        for m in ("multicore", "dask"):
            plan.append(run(f"{MODE_NAMES[m]}, {f.workers} worker(s)",
                            cfg(m, f.workers, f.chunk_size, f.scheduling)))
    elif e == "workers":
        if f.baseline:
            plan.append(run("Sequential baseline", cfg("sequential", 1, size_chunk, "dynamic")))
        for m in parallel:
            for w in f.workers_list:
                plan.append(run(f"{MODE_NAMES[m]}, {w} worker(s)", cfg(m, w, size_chunk, f.scheduling)))
    elif e == "chunks":
        if f.baseline:
            plan.append(run("Sequential baseline", cfg("sequential", 1, size_chunk, "dynamic")))
        for m in parallel:
            for c in f.chunks_list:
                plan.append(run(f"{MODE_NAMES[m]}, chunk {c:,}", cfg(m, f.workers, c, f.scheduling)))
    elif e == "scheduling":
        if f.baseline:
            plan.append(run("Sequential baseline", cfg("sequential", 1, size_chunk, "dynamic")))
        for m in ("multicore", "dask"):
            for s in ("static", "dynamic"):
                plan.append(run(f"{MODE_NAMES[m]}, {s} scheduling", cfg(m, f.workers, size_chunk, s)))
    elif e == "loadbalance":
        n_sims = f.size if f.problem == "montecarlo" else 2_000_000
        chunk = max(1, math.ceil(n_sims / 64))              # 64 chunks, the first ~6 are heavy
        m = f.mode if f.mode != "sequential" else "dask"
        if f.workers < 2:
            raise ValueError("the load balancing demo needs at least 2 workers")
        for label, sched, order in (("BEFORE: static, natural order", "static", "none"),
                                    ("Dynamic, natural order", "dynamic", "none"),
                                    ("AFTER: dynamic + LPT (largest chunk first)", "dynamic", "lpt")):
            p = {"n_sims": n_sims, **LB_DEFAULTS, "lb_strategy": order}
            plan.append(run(label, cfg(m, f.workers, chunk, sched, params=p, problem="load_balancer")))
    elif e == "fault":
        if f.workers < 2:
            raise ValueError("the fault tolerance demo needs at least 2 workers "
                             "(one is killed, the others finish the job)")
        n_chunks = math.ceil(max(f.file_rows if (f.problem == "kmeans" and f.source == "file") else f.size, 1)
                             / f.chunk_size)
        after = f.fault_after if f.fault_after else max(2, n_chunks // 2)
        c = cfg("dask", f.workers, f.chunk_size, f.scheduling, reps=1)
        plan.append({"kind": "fault", "config": c, "fault": {"after_tasks": after, "restart": f.fault_restart},
                     "label": f"Fault tolerance: Dask, {f.workers} workers, kill after {after} tasks"})

    for item in plan:
        item["config"].validate()
    return plan


def describe_plan(plan: list) -> str:
    runs = sum(i["config"].repetitions for i in plan)
    return (f"{len(plan)} step{'s' if len(plan) != 1 else ''}, "
            f"{runs} run{'s' if runs != 1 else ''} in total")

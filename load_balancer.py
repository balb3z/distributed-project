"""Imbalance detector, skewed workload and load-balancing strategy (Role 6, brief 6.2).

1. DETECTOR      worker_stats(events) / imbalance(events) / summary(events)
                 busy time per worker, idle time at the end, and
                 Imbalance = (max busy - mean busy) / max busy      (0 = perfect)
2. SKEWED LOAD   this module is also a Problem module (use problem="load_balancer"):
                 Monte Carlo whose chunks have very different sizes (a few "heavy" chunks)
                 and an optional artificial delay per 1000 simulations, so cost is
                 predictable and repeatable even on a machine with few cores.
3. STRATEGY      "lpt" = Longest Processing Time first: chunks are numbered largest first
                 and the dynamic scheduler gives the next chunk to the first free worker,
                 which is "assign each chunk to the least-loaded worker".
                 lpt_assign() computes the same assignment offline (used for predictions).
4. EXPERIMENT    python load_balancer.py   -> before/after runs, timelines saved as CSV
                 (same columns as experiments/events/*.csv) for Role 9's chart 4.

Nothing outside this file is changed. The engine's chunk order is the only lever used:
chunk ids are just labels, partials are combined in chunk-id order, so renumbering the
chunks largest-first changes WHEN each chunk runs, never what the result means.
"""
from __future__ import annotations

import csv
import heapq
import json
import math
import os
import sys
import time
from dataclasses import replace

import numpy as np

from contracts import Chunk, ExperimentConfig, load_engine
from problems import montecarlo_problem as mc

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(ROOT, "experiments", "load_balance")
BUSY_STATUSES = ("done", "retried")      # "failed" rows measure waiting + loss, not work


# --------------------------------------------------------------------------- #
# 1. Imbalance detector
# --------------------------------------------------------------------------- #
def worker_stats(events, workers=None) -> dict:
    """{worker: {"busy", "idle_at_end", "idle_total", "tasks", "utilization", "last_end"}}.

    busy         sum of the durations of the worker's finished tasks (seconds)
    idle_at_end  run end - the worker's last task end: how long it sat idle while others
                 were still working (run end = the latest task end of any worker)
    idle_total   (run end - run start) - busy
    workers      optional list of all worker names, so a worker that never ran a task
                 still counts (busy = 0)."""
    ev = [e for e in events if e.status in BUSY_STATUSES]
    names = {str(w) for w in (workers or [])} | {str(e.worker_id) for e in ev}
    if not ev:
        return {n: dict(busy=0.0, idle_at_end=0.0, idle_total=0.0, tasks=0, utilization=0.0,
                        last_end=None) for n in sorted(names)}
    t0, t1 = min(e.start for e in ev), max(e.end for e in ev)
    span = t1 - t0
    out = {}
    for n in sorted(names, key=lambda x: (len(x), x)):
        mine = [e for e in ev if str(e.worker_id) == n]
        busy = sum(e.end - e.start for e in mine)
        last = max((e.end for e in mine), default=t0)
        out[n] = {"busy": busy, "idle_at_end": t1 - last, "idle_total": max(0.0, span - busy),
                  "tasks": len(mine), "utilization": busy / span if span > 0 else 0.0,
                  "last_end": last}
    return out


def imbalance(events, workers=None) -> float:
    """(max busy - mean busy) / max busy. 0 = all workers equally busy, towards 1 = one
    worker does everything."""
    busy = [s["busy"] for s in worker_stats(events, workers).values()]
    if not busy or max(busy) <= 0:
        return 0.0
    return (max(busy) - sum(busy) / len(busy)) / max(busy)


def summary(events, workers=None) -> dict:
    stats = worker_stats(events, workers)
    ev = [e for e in events if e.status in BUSY_STATUSES]
    busy = [s["busy"] for s in stats.values()]
    span = (max(e.end for e in ev) - min(e.start for e in ev)) if ev else 0.0
    return {"imbalance": imbalance(events, workers), "makespan": span, "workers": len(stats),
            "max_busy": max(busy, default=0.0), "mean_busy": sum(busy) / len(busy) if busy else 0.0,
            "idle_at_end_mean": float(np.mean([s["idle_at_end"] for s in stats.values()])) if stats else 0.0,
            "idle_at_end_max": max((s["idle_at_end"] for s in stats.values()), default=0.0),
            "utilization": float(np.mean([s["utilization"] for s in stats.values()])) if stats else 0.0,
            "per_worker": stats}


# --------------------------------------------------------------------------- #
# 2. Strategy: largest first, least-loaded worker
# --------------------------------------------------------------------------- #
def lpt_assign(costs, n_workers: int):
    """Longest Processing Time first. Returns (worker index per chunk, load per worker)."""
    heap = [(0.0, w) for w in range(n_workers)]
    heapq.heapify(heap)
    assign, loads = [0] * len(costs), [0.0] * n_workers
    for i in sorted(range(len(costs)), key=lambda j: -costs[j]):
        load, w = heapq.heappop(heap)
        assign[i] = w
        loads[w] = load + costs[i]
        heapq.heappush(heap, (loads[w], w))
    return assign, loads


def predicted_imbalance(costs, n_workers: int, strategy: str = "lpt") -> float:
    """Imbalance the plan alone would give (no run needed).
    "round_robin" = chunk i on worker i % n (what static scheduling does), "lpt" = see above."""
    if strategy == "round_robin":
        loads = [0.0] * n_workers
        for i, c in enumerate(costs):
            loads[i % n_workers] += c
    else:
        loads = lpt_assign(costs, n_workers)[1]
    return (max(loads) - sum(loads) / n_workers) / max(loads) if max(loads) > 0 else 0.0


# --------------------------------------------------------------------------- #
# 3. Skewed workload = a Problem module (problem="load_balancer")
# --------------------------------------------------------------------------- #
# params: n_sims, plus (all optional)
#   skew_heavy_fraction  share of chunks that are heavy            (default 0.10)
#   skew_ratio           heavy chunk size / light chunk size       (default 10)
#   skew_sleep_per_1k    artificial seconds per 1000 simulations   (default 0 = real work only)
#   lb_strategy          "none" (natural order) | "lpt" (largest first)
def skewed_sizes(n_sims: int, n_chunks: int, heavy_fraction: float, ratio: float, seed: int) -> list:
    """n_chunks sizes that add up to exactly n_sims; a few of them `ratio` times bigger."""
    rng = np.random.default_rng(seed)
    w = np.ones(n_chunks)
    n_heavy = min(n_chunks, max(1, round(heavy_fraction * n_chunks))) if n_chunks > 1 else 0
    if n_heavy:
        w[rng.choice(n_chunks, n_heavy, replace=False)] = float(ratio)
    raw = w / w.sum() * n_sims
    sizes = np.maximum(1, np.floor(raw).astype(np.int64))
    order = np.argsort(-(raw - np.floor(raw)))
    diff = int(n_sims - sizes.sum())
    for j in range(abs(diff)):                                   # hand out / take back the rest
        i = order[j % n_chunks] if diff > 0 else int(np.argmax(sizes))
        sizes[i] += 1 if diff > 0 else -1
    return [int(s) for s in sizes]


def make_data(params: dict, seed: int):
    return mc.make_data(params, seed)


def make_chunks(data, params: dict, chunk_size: int, seed: int) -> list:
    n_sims = int(params["n_sims"])
    n_chunks = math.ceil(n_sims / int(chunk_size))
    sizes = skewed_sizes(n_sims, n_chunks, float(params.get("skew_heavy_fraction", 0.10)),
                         float(params.get("skew_ratio", 10)), int(seed))
    if params.get("lb_strategy", "none") == "lpt":
        sizes.sort(reverse=True)                                  # chunk 0 = the most expensive
    seeds = np.random.SeedSequence(int(seed)).spawn(n_chunks)    # seed belongs to the chunk id
    chunks, start = [], 0
    for i, (size, child) in enumerate(zip(sizes, seeds)):
        chunks.append(Chunk(i, start, start + size, child))
        start += size
    return chunks


def initial_state(data, params: dict, seed: int) -> dict:
    state = mc.initial_state(data, params, seed)
    state["sleep_per_1k"] = float(params.get("skew_sleep_per_1k", 0.0))
    return state


def process_chunk(chunk: Chunk, state: dict):
    out = mc.process_chunk(chunk, state)
    delay = state.get("sleep_per_1k", 0.0) * len(chunk) / 1000.0
    if delay > 0:
        time.sleep(delay)                                         # artificial, cost ~ chunk size
    return out


def combine(partials: list, state: dict):
    return mc.combine(partials, state)


# --------------------------------------------------------------------------- #
# 4. Before / after experiment
# --------------------------------------------------------------------------- #
DEFAULT_PARAMS = {"n_sims": 2_000_000, "skew_heavy_fraction": 0.10, "skew_ratio": 10,
                  "skew_sleep_per_1k": 0.01}
DEFAULT_CHUNK = 31_250          # -> 64 chunks, 6 of them 10x bigger

# label, scheduling, order, chunk-size divisor, role in the report
CASES = [
    ("before_static",        "static",  "none", 1, "BEFORE: static round-robin, natural order"),
    ("dynamic_natural",      "dynamic", "none", 1, "Dask default: dynamic, natural order"),
    ("static_sorted",        "static",  "lpt",  1, "static, largest first"),
    ("after_lpt",            "dynamic", "lpt",  1, "AFTER: largest first + dynamic (LPT)"),
    ("dynamic_small_chunks", "dynamic", "none", 4, "alternative: dynamic, chunks 4x smaller"),
]
_STATS = ("mean", "p_loss", "var95", "cvar99")


def save_timeline(events, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["task_id", "worker_id", "start", "end", "status", "iteration"])
        w.writerows([e.task_id, e.worker_id, e.start, e.end, e.status, e.iteration] for e in events)


def run_case(label, scheduling, order, divisor, n_workers, params, chunk_size, seed, rep, out_dir):
    p = {**params, "lb_strategy": order}
    cfg = ExperimentConfig("load_balancer", p, "dask", n_workers, max(1, chunk_size // divisor),
                           scheduling, 1, seed)
    r = load_engine("dask").run(cfg)
    if r.error:
        raise RuntimeError(f"{label}: {r.error}")
    names = [str(i) for i in range(n_workers)]
    s = summary(r.task_events, names)
    save_timeline(r.task_events, os.path.join(out_dir, f"timeline_{label}_rep{rep}.csv"))
    return cfg, r, s


def sequential_reference(cfg) -> dict:
    """Same problem and chunk order, one process, no artificial delay -> expected statistics."""
    ref_cfg = replace(cfg, mode="sequential", n_workers=1, params={**cfg.params, "skew_sleep_per_1k": 0.0})
    return load_engine("sequential").run(ref_cfg).final_output


def experiment(n_workers=4, reps=3, params=None, chunk_size=DEFAULT_CHUNK, seed=42, out_dir=OUT_DIR):
    params = {**DEFAULT_PARAMS, **(params or {})}
    os.makedirs(out_dir, exist_ok=True)
    rows, checks, plans = [], {}, {}
    for label, sched, order, div, title in CASES:
        for rep in range(reps):
            cfg, r, s = run_case(label, sched, order, div, n_workers, params, chunk_size, seed, rep, out_dir)
            if rep == 0:                                          # correctness, once per case
                ref = sequential_reference(cfg)
                bad = [k for k in _STATS if not math.isclose(r.final_output[k], ref[k], rel_tol=1e-12, abs_tol=0)]
                checks[label] = {"identical_to_sequential": not bad, "differs": bad,
                                 "var95": r.final_output["var95"]}
                chunks = make_chunks(None, cfg.params, cfg.chunk_size, seed)
                costs = [len(c) for c in chunks]
                plans[label] = {"chunks": len(chunks), "biggest_chunk": max(costs),
                                "predicted_imbalance_round_robin": predicted_imbalance(costs, n_workers, "round_robin"),
                                "predicted_imbalance_lpt": predicted_imbalance(costs, n_workers, "lpt")}
            rows.append({"case": label, "title": title, "scheduling": sched, "order": order,
                         "rep": rep, "workers": n_workers, "chunks": plans[label]["chunks"],
                         "total_time": round(r.total_time, 4), "makespan": round(s["makespan"], 4),
                         "imbalance": round(s["imbalance"], 4), "mean_busy": round(s["mean_busy"], 4),
                         "max_busy": round(s["max_busy"], 4),
                         "idle_at_end_mean": round(s["idle_at_end_mean"], 4),
                         "utilization": round(s["utilization"], 4),
                         **{f"busy_w{n}": round(v["busy"], 4) for n, v in s["per_worker"].items()}})
            print(f"{label:22s} rep {rep}  makespan {s['makespan']:6.2f}s  imbalance {s['imbalance']:.3f}  "
                  f"idle-at-end {s['idle_at_end_mean']:.2f}s", flush=True)
    path = os.path.join(out_dir, "balance_summary.csv")
    cols = list(rows[0].keys() | {k for r in rows for k in r})
    cols = [c for c in rows[0].keys()] + sorted({k for r in rows for k in r} - set(rows[0].keys()))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    agg = {}
    for label, *_ in CASES:
        mine = [r for r in rows if r["case"] == label]
        agg[label] = {k: round(float(np.mean([r[k] for r in mine])), 4)
                      for k in ("makespan", "imbalance", "idle_at_end_mean", "utilization")}
    with open(os.path.join(out_dir, "balance_report.json"), "w", encoding="utf-8") as f:
        json.dump({"workers": n_workers, "reps": reps, "params": params, "chunk_size": chunk_size,
                   "average": agg, "plans": plans, "correctness": checks}, f, indent=2)
    return agg, plans, checks


def preview_png(out_dir=OUT_DIR, before="before_static", after="after_lpt", rep=0):
    """Quick before/after worker timeline (Role 9 makes the official chart 4)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True)
    xmax = 0
    for ax, label, title in zip(axes, (before, after), ("Before: static, natural order",
                                                       "After: largest first, dynamic")):
        with open(os.path.join(out_dir, f"timeline_{label}_rep{rep}.csv"), encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["status"] != "failed"]
        t0 = min(float(r["start"]) for r in rows)
        workers = sorted({r["worker_id"] for r in rows}, key=lambda x: (len(x), x))
        for r in rows:
            y, s, e = workers.index(r["worker_id"]), float(r["start"]) - t0, float(r["end"]) - t0
            ax.barh(y, e - s, left=s, height=0.62, color="#2a6f97", edgecolor="white", linewidth=1.0)
            xmax = max(xmax, e)
        ax.set_yticks(range(len(workers)), [f"worker {w}" for w in workers])
        ax.invert_yaxis()
        ax.set_title(title, loc="left", fontsize=11)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[1].set_xlabel("seconds since first task")
    for ax in axes:
        ax.set_xlim(0, xmax * 1.02)
    fig.tight_layout()
    path = os.path.join(out_dir, "before_after_timeline.png")
    fig.savefig(path, dpi=160)
    return path


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    agg, plans, checks = experiment(n_workers=workers)
    print("\naverages over 3 reps:")
    for k, v in agg.items():
        print(f"  {k:22s} {v}")
    print("predicted imbalance of the plans:", {k: (round(v['predicted_imbalance_round_robin'], 3),
                                                   round(v['predicted_imbalance_lpt'], 3)) for k, v in plans.items()})
    print("correctness vs sequential:", {k: v["identical_to_sequential"] for k, v in checks.items()})
    print("preview:", preview_png())

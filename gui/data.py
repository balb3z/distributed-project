"""Reading the results of the experiments (Role 8). No tkinter, no matplotlib.

history.csv  (written by orchestrator.save_run, one row per run)
events/<run_id>.csv  (one row per task: used for the worker timeline)

Speedup and efficiency are recomputed here, per seed: the sequential run with the same
problem, size, K and seed is the baseline, because the seed decides the data and the
starting centers (and so the number of K-Means iterations). Comparing runs with
different seeds would mix different amounts of work."""
from __future__ import annotations

import csv
import os
from collections import defaultdict

from contracts import TaskEvent

EXPORT_COLUMNS = ["run_id", "timestamp", "problem", "mode", "size", "K", "workers", "chunk_size",
                  "scheduling", "rep", "seed", "time", "compute_time", "speedup", "efficiency",
                  "peak_ram", "iterations", "quality", "error"]


def _f(x, default=None):
    try:
        return default if x in ("", None) else float(x)
    except (TypeError, ValueError):
        return default


def _i(x, default=None):
    v = _f(x)
    return int(v) if v is not None else default


def load_history(path: str) -> list:
    """All runs of a history CSV as dicts (typed), oldest first, with speedup/efficiency."""
    rows = []
    if not path or not os.path.isfile(path):
        return rows
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            try:
                rows.append({
                    "run_id": r.get("run_id") or "", "timestamp": _f(r.get("timestamp"), 0.0),
                    "problem": r.get("problem") or "", "mode": r.get("mode") or "",
                    "size": _i(r.get("size"), 0), "K": _i(r.get("K")),
                    "workers": _i(r.get("workers"), 1), "chunk_size": _i(r.get("chunk_size"), 0),
                    "scheduling": r.get("scheduling") or "", "rep": _i(r.get("rep"), 0),
                    "seed": _i(r.get("seed"), 0), "time": _f(r.get("time"), 0.0),
                    "compute_time": _f(r.get("compute_time"), 0.0),
                    "peak_ram": _f(r.get("peak_ram"), 0.0), "iterations": _i(r.get("iterations"), 0),
                    "quality": _f(r.get("quality")), "error": (r.get("error") or "").strip(),
                })
            except Exception:                    # a damaged line must not hide the others
                continue
    add_derived(rows)
    rows.sort(key=lambda r: r["timestamp"])
    return rows


def add_derived(rows: list) -> None:
    """speedup = T_sequential / T (same problem, size, K and seed), efficiency = speedup / workers."""
    by_seed, by_case = defaultdict(list), defaultdict(list)
    for r in rows:
        if r["mode"] == "sequential" and not r["error"] and r["time"] > 0:
            by_seed[(r["problem"], r["size"], r["K"], r["seed"])].append(r["time"])
            by_case[(r["problem"], r["size"], r["K"])].append(r["time"])
    mean = lambda v: sum(v) / len(v)
    for r in rows:
        t_seq = None
        if (r["problem"], r["size"], r["K"], r["seed"]) in by_seed:
            t_seq = mean(by_seed[(r["problem"], r["size"], r["K"], r["seed"])])
        elif (r["problem"], r["size"], r["K"]) in by_case:
            t_seq = mean(by_case[(r["problem"], r["size"], r["K"])])
        if r["error"] or r["time"] <= 0 or not t_seq:
            r["speedup"] = r["efficiency"] = None
        elif r["mode"] == "sequential":
            r["speedup"], r["efficiency"] = 1.0, 1.0
        else:
            r["speedup"] = t_seq / r["time"]
            r["efficiency"] = r["speedup"] / max(1, r["workers"])


def unique(rows: list, key: str) -> list:
    return sorted({r[key] for r in rows if r[key] not in (None, "")})


def apply_filters(rows: list, problem=None, size=None, k=None, workers=None, chunk=None,
                  sched=None) -> list:
    """None = no filter. A sequential run has no workers or scheduling, so those two
    filters never remove it (it stays available as the baseline)."""
    out = []
    for r in rows:
        seq = r["mode"] == "sequential"
        if problem is not None and r["problem"] != problem:
            continue
        if size is not None and r["size"] != size:
            continue
        if k is not None and r["K"] != k:
            continue
        if chunk is not None and r["chunk_size"] != chunk:
            continue
        if not seq and workers is not None and r["workers"] != workers:
            continue
        if not seq and sched is not None and r["scheduling"] != sched:
            continue
        out.append(r)
    return out


def summary_table(rows: list) -> list:
    """One line per configuration (mean over the repetitions) for the PDF report."""
    groups = defaultdict(list)
    for r in rows:
        if not r["error"]:
            groups[(r["problem"], r["size"], r["K"], r["mode"], r["workers"], r["chunk_size"],
                    r["scheduling"] if r["mode"] != "sequential" else "-")].append(r)

    def m(vals):
        vals = [v for v in vals if v is not None]
        return sum(vals) / len(vals) if vals else None

    out = []
    for key, g in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2] or 0,
                                                         kv[0][3], kv[0][4], kv[0][5])):
        out.append({"problem": key[0], "size": key[1], "K": key[2], "mode": key[3],
                    "workers": key[4], "chunk_size": key[5], "scheduling": key[6], "runs": len(g),
                    "time": m([r["time"] for r in g]), "speedup": m([r["speedup"] for r in g]),
                    "efficiency": m([r["efficiency"] for r in g]),
                    "peak_ram": m([r["peak_ram"] for r in g]),
                    "iterations": m([r["iterations"] for r in g])})
    return out


# --------------------------------------------------------------------------- #
# Task events (worker timeline)
# --------------------------------------------------------------------------- #
def events_path(history_path: str, run_id: str) -> str:
    return os.path.join(os.path.dirname(os.path.abspath(history_path)), "events", f"{run_id}.csv")


def load_events(path: str) -> list:
    events = []
    if not path or not os.path.isfile(path):
        return events
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            try:
                events.append(TaskEvent(int(float(r["task_id"])), str(r["worker_id"]),
                                        float(r["start"]), float(r["end"]),
                                        r.get("status") or "done", int(float(r.get("iteration") or 0))))
            except (KeyError, ValueError):
                continue
    return events


def export_csv(path: str, rows: list) -> int:
    """Writes the given rows (with the recomputed speedup and efficiency)."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=EXPORT_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in EXPORT_COLUMNS})
    return len(rows)

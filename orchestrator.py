"""Orchestrator: runs an experiment in the chosen mode and stores the results (Role 1).

    from orchestrator import run_experiment
    results = run_experiment(config, on_progress=print, stop_event=threading.Event())

The GUI calls this inside a separate process (multiprocessing.Process) and forwards
on_progress to a queue / JSON-lines file.
"""
import csv
import os
import time
from dataclasses import replace

from contracts import ExperimentConfig, RunResult, load_engine

# The monitor owner delivers monitor.py with: Monitor().start(); Monitor.stop(result) fills
# result.cpu_samples / ram_samples / peak_ram. Until it is delivered, runs are not monitored.
try:
    from monitor import Monitor
except ImportError:
    Monitor = None

HISTORY_PATH = os.path.join("experiments", "history.csv")
HISTORY_COLUMNS = ["run_id", "timestamp", "problem", "mode", "size", "K", "workers", "chunk_size",
                   "scheduling", "rep", "seed", "time", "compute_time", "speedup", "peak_ram",
                   "iterations", "quality", "error"]


def run_experiment(config: ExperimentConfig, on_progress=None, stop_event=None,
                   history_path: str = HISTORY_PATH) -> list:
    """Run config.repetitions runs (seed = config.seed + rep). Returns list[RunResult]."""
    config.validate()
    engine = load_engine(config.mode)
    report = on_progress or (lambda frac, status: None)
    results = []
    for rep in range(config.repetitions):
        if stop_event is not None and stop_event.is_set():
            break
        cfg = replace(config, seed=config.seed + rep)
        report(rep / config.repetitions, {"mode": config.mode, "rep": rep, "message": f"rep {rep + 1} started"})

        def progress(frac, status, rep=rep):
            report((rep + frac) / config.repetitions, {**status, "mode": config.mode, "rep": rep})

        monitor = Monitor() if Monitor else None
        if monitor:
            monitor.start()
        try:
            result = engine.run(cfg, stop_event, progress)
        except Exception as exc:  # a crashed run is recorded, never lost
            result = RunResult(mode=config.mode, error=f"{type(exc).__name__}: {exc}")
        if monitor:
            monitor.stop(result)
        results.append(result)
        save_run(cfg, rep, result, history_path)
        if result.error:
            break
    stopped = stop_event is not None and stop_event.is_set()
    report(1.0, {"mode": config.mode, "message": "stopped" if stopped else "finished"})
    return results


# --------------------------------------------------------------------------- #
# Result storage
# --------------------------------------------------------------------------- #
def append_rows(path: str, rows: list) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=HISTORY_COLUMNS)
        if new:
            w.writeheader()
        w.writerows(rows)


def read_rows(path: str) -> list:
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def sequential_time(path: str, problem: str, size: int, k) -> float | None:
    """Mean sequential time for the same problem/size/K, used for speedup."""
    times = [float(r["time"]) for r in read_rows(path)
             if r["mode"] == "sequential" and r["problem"] == problem and r["size"] == str(size)
             and r["K"] == str(k if k is not None else "") and not r["error"]]
    return sum(times) / len(times) if times else None


def save_run(cfg: ExperimentConfig, rep: int, result: RunResult, history_path: str = HISTORY_PATH) -> str:
    """Append one row to history and write the task events (for the Gantt chart)."""
    run_id = f"{int(time.time() * 1000)}-{cfg.mode}-{cfg.n_workers}w-r{rep}"
    k = cfg.params.get("k")
    out = result.final_output if isinstance(result.final_output, dict) else {}
    t_seq = result.total_time if cfg.mode == "sequential" else sequential_time(history_path, cfg.problem, cfg.size(), k)
    append_rows(history_path, [{
        "run_id": run_id, "timestamp": round(time.time(), 3), "problem": cfg.problem, "mode": cfg.mode,
        "size": cfg.size(), "K": "" if k is None else k, "workers": cfg.n_workers,
        "chunk_size": cfg.chunk_size, "scheduling": cfg.scheduling, "rep": rep, "seed": cfg.seed,
        "time": round(result.total_time, 6), "compute_time": round(result.compute_time, 6),
        "speedup": round(t_seq / result.total_time, 4) if t_seq and result.total_time and not result.error else "",
        "peak_ram": int(result.peak_ram), "iterations": result.iterations,
        "quality": out.get("quality", ""), "error": result.error or "",
    }])
    events_dir = os.path.join(os.path.dirname(history_path) or ".", "events")
    os.makedirs(events_dir, exist_ok=True)
    with open(os.path.join(events_dir, f"{run_id}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["task_id", "worker_id", "start", "end", "status", "iteration"])
        w.writerows([e.task_id, e.worker_id, e.start, e.end, e.status, e.iteration] for e in result.task_events)
    return run_id

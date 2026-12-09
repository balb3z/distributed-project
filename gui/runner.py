"""Engine process of the GUI (Role 8).

The GUI never runs an engine itself. It starts engine_main() in a separate process
(multiprocessing, "spawn") and only reads the messages that process puts on a queue.
That keeps the window responsive and makes Stop simple (one shared flag).

This module must NOT import tkinter or matplotlib: it is imported again in the child.

Messages put on the queue (always plain Python objects):
    ("plan_start", index, total, label, description_dict)
    ("progress",   fraction_0_to_1_of_this_step, status_dict)      # throttled
    ("run_summary", index, summary_dict)                           # one per repetition
    ("fault_report", report_dict)                                  # fault-tolerance step
    ("plan_end",   index)
    ("log",        text)
    ("error",      traceback_text)
    ("done",       {"stopped": bool, "failed": bool, "seconds": float})
"""
from __future__ import annotations

import os
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _py(v):
    """numpy scalars / arrays -> plain Python, so everything pickles cleanly."""
    if isinstance(v, dict):
        return {str(k): _py(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_py(x) for x in v]
    if hasattr(v, "item") and getattr(v, "ndim", None) == 0:
        return v.item()
    if hasattr(v, "tolist"):
        return v.tolist()
    return v


def _snapshot() -> dict:
    """CPU / RAM / elapsed of the Role-7 monitor that the orchestrator started."""
    try:
        import monitor
        return monitor.snapshot()
    except Exception:
        return {}


class Reporter:
    """on_progress callback: forwards at most ~5 messages per second to the GUI.

    The sequential engine calls on_progress for every chunk (hundreds of thousands of
    times); without this the queue would flood. Messages that matter (a text message or
    any fault information) are always forwarded; the last dropped one is sent by flush()."""

    def __init__(self, q, interval: float = 0.2):
        self.q, self.interval = q, interval
        self.last_sent = 0.0
        self.pending = None
        self.last_fault = None
        self.last_stage = None

    def __call__(self, frac, status):
        status = dict(status or {})
        self.pending = (frac, status)
        fe = status.get("fault_event") or {}
        important = ("message" in status or status.get("fault") != self.last_fault
                     or fe.get("stage") != self.last_stage)
        if important or time.time() - self.last_sent >= self.interval:
            self.flush()

    def flush(self):
        if self.pending is None:
            return
        frac, status = self.pending
        self.pending = None
        self.last_sent = time.time()
        self.last_fault = status.get("fault")
        self.last_stage = (status.get("fault_event") or {}).get("stage")
        merged = {**_snapshot(), **status}      # engine values win; sequential gets CPU/RAM
        self.q.put(("progress", float(max(0.0, min(1.0, frac))), _py(merged)))


def describe(cfg) -> dict:
    return {"problem": cfg.problem, "mode": cfg.mode, "workers": cfg.n_workers,
            "chunk_size": cfg.chunk_size, "scheduling": cfg.scheduling,
            "repetitions": cfg.repetitions, "size": cfg.size(), "seed": cfg.seed}


def summarize(res, workers: int = 1) -> dict:
    """What the Live Monitor log shows after each repetition."""
    ev = res.task_events
    durs = [e.duration for e in ev if e.status != "failed"]
    out = res.final_output if isinstance(res.final_output, dict) else {}
    compute = res.compute_time or sum(durs)
    return {"mode": res.mode, "total_time": res.total_time, "compute_time": compute,
            "iterations": res.iterations, "error": res.error, "peak_ram": res.peak_ram,
            "n_tasks": len(durs), "failed": sum(1 for e in ev if e.status == "failed"),
            "retried": sum(1 for e in ev if e.status == "retried"),
            "mean_task": (sum(durs) / len(durs)) if durs else 0.0,
            "max_task": max(durs) if durs else 0.0,
            # time not spent computing, per worker: scheduling + data transfer + start-up
            "overhead_est": max(0.0, res.total_time - compute / max(1, workers)),
            "quality": out.get("quality"), "dask_info": getattr(res, "dask_info", None)}


def _reference_check(cfg, history_path, report) -> None:
    """No golden file for these settings: compare with a sequential run of the same problem,
    data, seed and chunk size (iterations and quality must be identical)."""
    from dataclasses import replace
    import math
    from contracts import load_engine
    from orchestrator import read_rows
    rows = [r for r in read_rows(history_path) if r["mode"] == "dask"]
    if not rows or report.get("error"):
        return
    got = rows[-1]
    ref = load_engine("sequential").run(replace(cfg, mode="sequential", n_workers=1, repetitions=1))
    if ref.error:
        return
    q_ref = (ref.final_output or {}).get("quality")
    try:
        q_got = float(got["quality"])
    except (TypeError, ValueError):
        return
    same_it = int(float(got["iterations"])) == ref.iterations
    same_q = math.isclose(q_got, q_ref, rel_tol=1e-9, abs_tol=1e-12)
    report["golden"] = {"ok": bool(same_it and same_q),
                        "detail": f"sequential reference run: iterations {ref.iterations} (fault run {got['iterations']}), "
                                  f"quality {q_ref:.9g} (fault run {q_got:.9g})"}
    report["passed"] = bool(report.get("fault_fired") and report.get("detected")
                            and report.get("tasks", {}).get("ok") and same_it and same_q)


def _run_fault(item, history_path, reporter, stop_event, q):
    from fault_demo import run_fault_demo
    cfg, f = item["config"], item["fault"]
    report = run_fault_demo(problem=cfg.problem, n_workers=cfg.n_workers, restart=f["restart"],
                            which="busy", after_tasks=f["after_tasks"], scheduling=cfg.scheduling,
                            seed=cfg.seed, params=cfg.params, chunk_size=cfg.chunk_size,
                            on_progress=reporter, stop_event=stop_event,
                            out_dir=os.path.dirname(history_path))
    if stop_event.is_set():                 # the user pressed Stop: not a failed demo
        return
    if (report.get("golden") or {}).get("ok") is None:
        reporter.flush()
        q.put(("log", "Checking the result against a sequential run..."))
        _reference_check(cfg, history_path, report)
    q.put(("fault_report", _py(report)))


def engine_main(plan: list, history_path: str, q, stop_event) -> None:
    """Runs every item of the plan in order. plan items: see gui/plan.py."""
    t0 = time.time()
    reporter = Reporter(q)
    stopped = failed = False
    try:
        os.chdir(ROOT)
        import contracts
        # the skewed workload of Role 6 is a Problem module, register it for validate()
        contracts.PROBLEMS.setdefault("load_balancer", "load_balancer")
        from orchestrator import run_experiment

        total = len(plan)
        for i, item in enumerate(plan):
            if stop_event.is_set():
                stopped = True
                break
            q.put(("plan_start", i, total, item["label"], describe(item["config"])))
            if item["kind"] == "fault":
                _run_fault(item, history_path, reporter, stop_event, q)
            else:
                results = run_experiment(item["config"], on_progress=reporter,
                                         stop_event=stop_event, history_path=history_path)
                for r in results:
                    q.put(("run_summary", i, _py(summarize(r, item["config"].n_workers))))
            reporter.flush()
            q.put(("plan_end", i))
            if stop_event.is_set():
                stopped = True
                break
    except Exception:
        failed = True
        reporter.flush()
        q.put(("error", traceback.format_exc()))
    q.put(("done", {"stopped": stopped, "failed": failed, "seconds": time.time() - t0}))

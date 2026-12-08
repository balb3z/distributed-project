"""Multi-core engine + monitor (Role 7) + orchestrator (Role 1)."""
import threading
import time

import pytest

from engines import multicore_engine
from contracts import ExperimentConfig
from monitor import Monitor
from orchestrator import run_experiment

KM = {"n_points": 10_000, "d": 2, "k": 3, "k_true": 3, "max_iter": 50, "tol": 1e-4}


def _cfg(sched, workers=4, chunk=1_000):
    return ExperimentConfig("kmeans", dict(KM), "multicore", workers, chunk, sched, 1, 42)


def _boom(args):
    raise ValueError("boom")


def _sleep(args):
    time.sleep(30)


@pytest.mark.parametrize("sched", ["static", "dynamic"])
def test_counts_match_tasks(sched):
    mon, seen = Monitor(), []
    mon.start()
    try:
        r = multicore_engine.run(_cfg(sched), on_progress=lambda f, s: seen.append(s))
    finally:
        mon.stop(r if "r" in locals() else None)
    assert r.error is None, r.error
    assert mon.completed == len(r.task_events) == 10 * r.iterations
    assert mon.failed == 0
    assert mon.active_workers == 0
    assert mon.compute_time == pytest.approx(r.compute_time)
    assert {"cpu_percent", "ram_bytes", "elapsed_time"} <= seen[-1].keys()
    assert max(s["active_workers"] for s in seen) > 0


def test_failure_is_counted(monkeypatch):
    monkeypatch.setattr(multicore_engine, "_task", _boom)
    mon = Monitor()
    mon.start()
    try:
        r = multicore_engine.run(_cfg("dynamic"))
    finally:
        mon.stop()
    assert "boom" in r.error
    assert mon.failed == 1


def test_stop_during_long_task(monkeypatch):
    monkeypatch.setattr(multicore_engine, "_task_group", _sleep)
    ev = threading.Event()
    threading.Timer(1.0, ev.set).start()
    start = time.perf_counter()
    r = multicore_engine.run(_cfg("static", workers=2), stop_event=ev)
    assert r.error == "stopped"
    assert time.perf_counter() - start < 15


def test_through_orchestrator(tmp_path):
    r = run_experiment(_cfg("dynamic"), history_path=str(tmp_path / "history.csv"))[0]
    assert r.error is None, r.error
    assert r.peak_ram > 0
    assert r.cpu_samples and r.ram_samples
    assert r.monitoring["completed_tasks"] == len(r.task_events)
    assert r.monitoring["failed_tasks"] == 0
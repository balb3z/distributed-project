"""Dask engine must give the same results as the sequential reference (section 8 of the brief)."""
import os
import threading
import time

import numpy as np
import psutil
import pytest

from contracts import ExperimentConfig, load_engine
from engines import dask_engine
from monitor import Monitor
from orchestrator import run_experiment

KM = {"n_points": 10_000, "d": 2, "k": 3, "k_true": 3, "max_iter": 50, "tol": 1e-4}
MC = {"n_sims": 100_000}


def _run(mode, problem, params, workers, chunk, sched, **kw):
    cfg = ExperimentConfig(problem, dict(params), mode, workers, chunk, sched, 1, 42)
    return load_engine(mode).run(cfg, **kw)


@pytest.mark.parametrize("sched", ["static", "dynamic"])
@pytest.mark.parametrize("workers,chunk", [
    (1, 3_000),        # one worker
    (3, 3_000),        # chunk size does not divide n (uneven last chunk)
    (4, 5_000),        # more workers than chunks (2 chunks)
    (2, 10_000_000),   # one chunk only
])
def test_kmeans_matches_sequential(sched, workers, chunk):
    ref = _run("sequential", "kmeans", KM, 1, chunk, "dynamic")
    out = _run("dask", "kmeans", KM, workers, chunk, sched)
    assert out.error is None, out.error
    assert out.iterations == ref.iterations
    np.testing.assert_allclose(out.final_output["centers"], ref.final_output["centers"])
    assert out.final_output["quality"] == pytest.approx(ref.final_output["quality"])
    # every chunk ran once in every iteration, none lost, none counted twice
    assert len(out.task_events) == len(ref.task_events)
    assert {e.task_id for e in out.task_events} == {e.task_id for e in ref.task_events}


@pytest.mark.parametrize("sched", ["static", "dynamic"])
@pytest.mark.parametrize("workers,chunk", [(1, 30_000), (3, 30_000), (4, 60_000)])
def test_montecarlo_identical(sched, workers, chunk):
    ref = _run("sequential", "montecarlo", MC, 1, chunk, "dynamic")
    out = _run("dask", "montecarlo", MC, workers, chunk, sched)
    assert out.error is None, out.error
    for key in ("mean", "p_loss", "var95", "cvar99"):
        assert out.final_output[key] == ref.final_output[key]     # same seeds per chunk


def test_small_dataset():
    km = {**KM, "n_points": 50, "k": 3}
    ref = _run("sequential", "kmeans", km, 1, 7, "dynamic")
    out = _run("dask", "kmeans", km, 2, 7, "dynamic")
    assert out.error is None, out.error
    np.testing.assert_allclose(out.final_output["centers"], ref.final_output["centers"])


def test_task_creation_time_is_reported():
    out = _run("dask", "kmeans", KM, 2, 1_000, "dynamic")
    info = out.dask_info
    assert info["n_tasks"] == 10 * out.iterations
    assert info["task_creation_time"] > 0
    assert info["scatter_time"] > 0
    assert info["cluster_startup_time"] > 0


def test_stop_before_start():
    ev = threading.Event()
    ev.set()
    out = _run("dask", "kmeans", KM, 2, 1_000, "dynamic", stop_event=ev)
    assert out.error == "stopped"


def test_stop_during_run_and_no_leftover_processes():
    before = {p.pid for p in psutil.Process().children(recursive=True)}
    ev = threading.Event()
    big = {**KM, "n_points": 200_000, "max_iter": 100, "tol": 1e-12}

    def progress(frac, status):
        if status.get("completed", 0) >= 5:
            ev.set()

    start = time.perf_counter()
    out = _run("dask", "kmeans", big, 2, 2_000, "dynamic", on_progress=progress, stop_event=ev)
    assert out.error == "stopped"
    assert time.perf_counter() - start < 30
    time.sleep(1.0)
    after = {p.pid for p in psutil.Process().children(recursive=True)}
    leftover = [pid for pid in after - before
                if "resource_tracker" not in " ".join(psutil.Process(pid).cmdline())]
    assert leftover == []
    assert dask_engine.current_client() is None


def test_counts_match_tasks():
    mon, seen = Monitor(), []
    mon.start()
    try:
        r = _run("dask", "kmeans", KM, 2, 1_000, "dynamic", on_progress=lambda f, s: seen.append(s))
    finally:
        mon.stop(r if "r" in locals() else None)
    assert r.error is None, r.error
    assert mon.completed == len(r.task_events) == 10 * r.iterations
    assert mon.failed == 0
    assert mon.active_workers == 0
    assert mon.compute_time == pytest.approx(r.compute_time)
    assert {"cpu_percent", "ram_bytes", "elapsed_time"} <= seen[-1].keys()


def _boom(chunk, state, problem_name, iteration):
    raise ValueError("boom")


def test_bug_in_task_is_reported_and_counted(monkeypatch):
    monkeypatch.setattr(dask_engine, "_task", _boom)
    mon = Monitor()
    mon.start()
    try:
        r = _run("dask", "kmeans", KM, 2, 5_000, "dynamic")
    finally:
        mon.stop()
    assert "boom" in r.error
    assert mon.failed == 1


def _kill_one_worker():
    client = dask_engine.current_client()
    pid = list(client.run(os.getpid).values())[0]
    psutil.Process(pid).kill()


@pytest.mark.parametrize("sched", ["static", "dynamic"])
def test_kmeans_survives_a_killed_worker(sched):
    big = {**KM, "n_points": 100_000, "k": 5, "k_true": 5, "max_iter": 20, "tol": 1e-12}
    ref = _run("sequential", "kmeans", big, 1, 5_000, "dynamic")
    killed = []

    def progress(frac, status):
        if not killed and status.get("completed", 0) >= 30:
            killed.append(True)
            _kill_one_worker()

    out = _run("dask", "kmeans", big, 3, 5_000, sched, on_progress=progress)
    assert killed
    assert out.error is None, out.error
    assert out.iterations == ref.iterations
    np.testing.assert_allclose(out.final_output["centers"], ref.final_output["centers"])
    assert out.final_output["quality"] == pytest.approx(ref.final_output["quality"])


def test_montecarlo_survives_a_killed_worker():
    mc = {"n_sims": 2_000_000}
    ref = _run("sequential", "montecarlo", mc, 1, 50_000, "dynamic")
    killed = []

    def progress(frac, status):
        if not killed and status.get("completed", 0) >= 5:
            killed.append(True)
            _kill_one_worker()

    out = _run("dask", "montecarlo", mc, 3, 50_000, "dynamic", on_progress=progress)
    assert killed
    assert out.error is None, out.error
    for key in ("mean", "p_loss", "var95", "cvar99"):
        assert out.final_output[key] == ref.final_output[key]


def test_through_orchestrator(tmp_path):
    cfg = ExperimentConfig("kmeans", dict(KM), "dask", 2, 1_000, "dynamic", 1, 42)
    r = run_experiment(cfg, history_path=str(tmp_path / "history.csv"))[0]
    assert r.error is None, r.error
    assert r.peak_ram > 0
    assert r.cpu_samples and r.ram_samples
    assert r.monitoring["completed_tasks"] == len(r.task_events)
    assert r.monitoring["failed_tasks"] == 0

"""Multi-core results must equal the sequential reference (sections 8 of the brief)."""
import numpy as np
import pytest

from contracts import ExperimentConfig, load_engine

KM = {"n_points": 10_000, "d": 2, "k": 3, "k_true": 3, "max_iter": 50, "tol": 1e-4}
MC = {"n_sims": 100_000}


def _run(mode, problem, params, workers, chunk, sched):
    cfg = ExperimentConfig(problem, dict(params), mode, workers, chunk, sched, 1, 42)
    return load_engine(mode).run(cfg)


@pytest.mark.parametrize("sched", ["static", "dynamic"])
@pytest.mark.parametrize("workers,chunk", [
    (1, 3_000),        # one worker
    (4, 3_000),        # chunk size does not divide n (uneven last chunk)
    (8, 5_000),        # more workers than chunks (2 chunks)
    (4, 10_000_000),   # one chunk only
])
def test_kmeans_matches_sequential(sched, workers, chunk):
    ref = _run("sequential", "kmeans", KM, 1, chunk, "dynamic")
    out = _run("multicore", "kmeans", KM, workers, chunk, sched)
    assert out.error is None
    assert out.iterations == ref.iterations
    np.testing.assert_allclose(out.final_output["centers"], ref.final_output["centers"])
    assert out.final_output["quality"] == pytest.approx(ref.final_output["quality"])
    assert len({e.task_id for e in out.task_events}) == len(ref.task_events) // ref.iterations


@pytest.mark.parametrize("sched", ["static", "dynamic"])
@pytest.mark.parametrize("workers,chunk", [(1, 30_000), (4, 30_000), (8, 60_000)])
def test_montecarlo_identical(sched, workers, chunk):
    ref = _run("sequential", "montecarlo", MC, 1, chunk, "dynamic")
    out = _run("multicore", "montecarlo", MC, workers, chunk, sched)
    for key in ("mean", "p_loss", "var95", "cvar99"):
        assert out.final_output[key] == ref.final_output[key]   # same seeds per chunk


def test_stop_event():
    import threading
    ev = threading.Event(); ev.set()
    cfg = ExperimentConfig("kmeans", dict(KM), "multicore", 2, 1_000, "dynamic", 1, 42)
    assert load_engine("multicore").run(cfg, stop_event=ev).error == "stopped"
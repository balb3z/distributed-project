"""Checks for the "Done when" line of Role 7.   Run:  python -m pytest test_monitor.py -q"""
import threading
import time

import numpy as np

import monitor as mon
from contracts import RunResult, TaskEvent
from monitor import Monitor


def test_counts_match_real_number_of_tasks():
    m = Monitor(interval=0.1).start()

    def worker(i):
        mon.task_started(f"w{i % 4}")
        time.sleep(0.01)
        now = time.time()
        if i % 10 == 0:
            mon.task_failed(TaskEvent(i, f"w{i % 4}", now - 0.01, now, "failed"))
        else:
            mon.task_done(TaskEvent(i, f"w{i % 4}", now - 0.01, now, "done"))

    ts = [threading.Thread(target=worker, args=(i,)) for i in range(200)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    r = m.stop(RunResult(mode="sequential"))
    assert m.completed == 180 and m.failed == 20
    assert m.completed + m.failed == 200
    assert m.active_workers == 0
    assert abs(r.compute_time - 180 * 0.01) < 1e-3


def test_samples_peak_and_ram_grows():
    m = Monitor(interval=0.1).start()
    time.sleep(0.3)
    big = np.ones(30_000_000)                       # ~240 MB
    time.sleep(0.4)
    del big
    r = m.stop(RunResult(mode="sequential"))
    assert len(r.cpu_samples) >= 4 and len(r.ram_samples) >= 4
    assert r.peak_ram == max(b for _, b in r.ram_samples)
    assert r.peak_ram - r.ram_samples[0][1] > 150e6
    assert all(0 <= p <= 100 for _, p in r.cpu_samples)


def test_stop_is_idempotent_and_helpers_are_noops_without_monitor():
    m = Monitor(interval=0.1).start()
    m.stop()
    m.stop(RunResult(mode="sequential"))
    assert mon.current() is None
    mon.task_done(TaskEvent(0, "x", 0, 1))          # must not raise
    assert mon.snapshot() == {}


def test_does_not_overwrite_engine_values():
    m = Monitor(interval=0.1).start()
    m.task_done(TaskEvent(0, "w", 0.0, 1.0))
    r = RunResult(mode="multicore", compute_time=5.0, task_events=["engine"])
    m.stop(r)
    assert r.compute_time == 5.0 and r.task_events == ["engine"]


def test_sampler_overhead_is_negligible():
    def burn():
        s = time.perf_counter()
        x = 0
        for i in range(6_000_000):
            x += i * i
        return time.perf_counter() - s

    burn()
    base = min(burn() for _ in range(3))
    m = Monitor().start()                           # default 0.5 s interval
    with_mon = min(burn() for _ in range(3))
    m.stop()
    assert with_mon < base * 1.10                   # < 10 % slower

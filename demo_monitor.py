"""Demo (Role 7): dummy workload on a process pool + live monitor table.

    python demo_monitor.py                  # 4 workers, 24 tasks
    python demo_monitor.py --workers 2 --tasks 12 --fail 3
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from contracts import RunResult, TaskEvent
from monitor import Monitor
import monitor as mon


def dummy_task(task_id: int, work_mb: int, loops: int, fail: bool):
    """Runs in a worker: allocates memory and burns CPU. Returns (id, pid, start, end)."""
    import os
    s, p = time.time(), time.perf_counter()
    if fail:
        raise RuntimeError(f"task {task_id} failed on purpose")
    a = np.random.rand(work_mb * 131_072)           # work_mb megabytes of float64
    for _ in range(loops):
        a = np.sqrt(a * a + 1.0)
    return task_id, str(os.getpid()), s, s + (time.perf_counter() - p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tasks", type=int, default=24)
    ap.add_argument("--mb", type=int, default=40, help="MB allocated per task")
    ap.add_argument("--loops", type=int, default=60)
    ap.add_argument("--fail", type=int, default=0, help="how many tasks fail on purpose")
    a = ap.parse_args()

    result = RunResult(mode="multicore")
    m = Monitor()
    m.start()
    t0 = time.time()
    print(f"{'time':>6} {'CPU %':>7} {'RAM MB':>8} {'peak MB':>8} {'active':>7} {'done':>5} {'failed':>7}")

    def show():
        s = m.snapshot()
        print(f"{s['elapsed']:6.1f} {s['cpu_percent']:7.1f} {s['ram_bytes'] / 1e6:8.1f} "
              f"{s['peak_ram'] / 1e6:8.1f} {s['active_workers']:7d} {s['completed']:5d} {s['failed']:7d}",
              flush=True)

    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futs = {}
        for i in range(a.tasks):
            mon.task_started(f"task{i}")           # same call the real engines make
            futs[pool.submit(dummy_task, i, a.mb, a.loops, i < a.fail)] = i
        pending = set(futs)
        last = 0.0
        while pending:
            done_now = [f for f in list(pending) if f.done()]
            for f in done_now:
                pending.discard(f)
                i = futs[f]
                try:
                    tid, pid, s, e = f.result()
                    mon.task_done(TaskEvent(tid, f"task{i}", s, e, "done"))
                except Exception:
                    now = time.time()
                    mon.task_failed(TaskEvent(i, f"task{i}", now, now, "failed"))
            if time.time() - last >= 0.5:
                show()
                last = time.time()
            time.sleep(0.05)
    result.total_time = time.time() - t0
    m.stop(result)
    show()

    ts = m.timing_summary(result.total_time, a.workers)
    print("\n--- summary ---")
    print(f"tasks done / failed : {m.completed} / {m.failed}  (submitted {a.tasks})")
    print(f"wall time           : {ts['wall_time']:.2f}s")
    print(f"compute time (sum)  : {ts['compute_time']:.2f}s")
    print(f"overhead estimate   : {ts['overhead_time']:.2f}s ({ts['overhead_fraction']:.0%})")
    print(f"peak RAM            : {result.peak_ram / 1e6:.1f} MB over {len(result.ram_samples)} samples")


if __name__ == "__main__":
    main()

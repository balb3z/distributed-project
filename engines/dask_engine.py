"""Dask engine (Role 5): runs the problem on a Dask LocalCluster.

It follows the same loop as the sequential engine, but process_chunk runs on Dask workers.

K-Means: the chunks are sent to the workers ONCE (client.scatter), then every
         iteration only the centers are sent with each task.
Monte Carlo: a chunk is only a seed, so it is sent together with the task.

dynamic: Dask chooses the worker for every task (this is Dask's default).
static : chunk i is pinned to worker number i % n_workers before the run starts, and
         Dask work stealing is switched off so tasks really stay on their worker.
         (The pin is "loose": only if the worker is dead the task may go to another one.)

If a worker dies, the K-Means chunks that were only on that worker are lost. The
engine sends them again from the main process and runs the task again.

Extra options in config.params (all optional):
    dask_allowed_failures      how many times Dask may lose a worker while a task runs (3)
    dask_max_retries           how many times the engine runs one chunk again (3)

For other roles:
    current_client() / current_cluster()  the running Dask client and cluster (None if no run)
    worker_names(client)                  names of the workers, e.g. [0, 1, 2]
    result.dask_info                      dict with startup, scatter and task creation times

Run it only from a script that has  if __name__ == "__main__":  (Dask starts new processes).
"""
import logging
import shutil
import tempfile
import time
from dataclasses import replace

import dask
import numpy as np
from distributed import Client, KilledWorker, LocalCluster, as_completed, get_worker

from contracts import ExperimentConfig, RunResult, TaskEvent, load_problem, timed_task

try:
    import monitor
except ImportError:
    monitor = None

# True  -> total_time also counts the cluster start-up (honest wall time, but a big
#          cost for small datasets). False -> the clock starts when the workers are ready.
# Same switch as in multicore_engine.py, both must have the same value.
INCLUDE_STARTUP = True

POLL_SECONDS = 0.02       # how often we look for finished tasks and for Stop
REPORT_SECONDS = 0.25     # progress refresh (asking the scheduler is a network call)

_active = {"client": None, "cluster": None}


def current_client():
    return _active["client"]


def current_cluster():
    return _active["cluster"]


def worker_names(client):
    """Names of the workers (LocalCluster names them 0, 1, 2, ...)."""
    info = client.scheduler_info()["workers"]
    return sorted(w["name"] for w in info.values())


# This function runs on the Dask workers.
def _task(chunk, state, problem_name, iteration):
    problem = load_problem(problem_name)
    return timed_task(problem.process_chunk, chunk, state, str(get_worker().name), iteration)


class _MonitorLink:
    """Talks to the monitor (main process only). Does nothing if there is no monitor."""

    def __init__(self):
        self.mon = monitor.current() if monitor else None
        self.slots = 0

    def set_busy(self, n):
        # We only know HOW MANY workers are busy, so we use slot names.
        if self.mon is None:
            return
        for i in range(self.slots, n):
            self.mon.task_started(f"slot-{i}")
        for i in range(n, self.slots):
            self.mon.worker_stopped(f"slot-{i}")
        self.slots = n

    def record(self, event):
        if self.mon is None:
            return
        if event.status == "failed":
            self.mon.task_failed(event)
        else:
            self.mon.task_done(event)

    def snapshot(self):
        return self.mon.snapshot() if self.mon is not None else {}


def _scatter_chunks(client, chunks, names, static):
    """Send the K-Means chunks to the workers once. Returns one future per chunk."""
    if not static:
        return client.scatter(chunks, broadcast=False, hash=False)
    # static: put chunk i on the worker that will also run it (no copy later)
    futures = [None] * len(chunks)
    for w, name in enumerate(names):
        ids = list(range(w, len(chunks), len(names)))
        if ids:
            got = client.scatter([chunks[i] for i in ids], workers=[name], hash=False)
            for i, f in zip(ids, got):
                futures[i] = f
    return futures


def _gather(client, futures):
    """Results of finished futures as {key: (partial, event)}. Lost results are left out."""
    try:
        values = client.gather(futures)
        return {f.key: v for f, v in zip(futures, values)}
    except Exception:
        out = {}
        for f in futures:           # one by one, to find which one is lost
            try:
                out[f.key] = f.result()
            except Exception:
                pass
        return out


def run(config: ExperimentConfig, stop_event=None, on_progress=None) -> RunResult:
    problem = load_problem(config.problem)
    data = problem.make_data(config.params, config.seed)            # not timed
    chunks = problem.make_chunks(data, config.params, config.chunk_size, config.seed)
    state = problem.initial_state(data, config.params, config.seed)

    n_workers = max(1, int(config.n_workers))
    n_chunks = len(chunks)
    max_iter = int(config.params.get("max_iter", 1))
    static = config.scheduling == "static"
    scatter_data = isinstance(data, np.ndarray)                     # K-Means only
    allowed_failures = int(config.params.get("dask_allowed_failures", 3))
    max_retries = int(config.params.get("dask_max_retries", 3))

    result = RunResult(mode="dask")
    info = {"cluster_startup_time": 0.0, "scatter_time": 0.0, "task_creation_time": 0.0,
            "n_tasks": 0, "failed_tasks": 0}
    result.dask_info = info
    link = _MonitorLink()
    client = cluster = None
    tmp_dir = tempfile.mkdtemp(prefix="dask-run-")
    t0 = time.perf_counter()
    try:
        s = time.perf_counter()
        settings = {"distributed.scheduler.allowed-failures": allowed_failures,
                    "distributed.scheduler.work-stealing": not static}
        with dask.config.set(settings):
            cluster = LocalCluster(n_workers=n_workers, threads_per_worker=1, processes=True,
                                   dashboard_address=None, silence_logs=logging.ERROR,
                                   local_directory=tmp_dir)
            client = Client(cluster)
        client.wait_for_workers(n_workers, timeout=120)
        _active["client"], _active["cluster"] = client, cluster
        names = worker_names(client)
        info["cluster_startup_time"] = time.perf_counter() - s
        if not INCLUDE_STARTUP:
            t0 = time.perf_counter()

        # K-Means: the chunks go to the workers once
        chunk_futures = []
        if scatter_data:
            s = time.perf_counter()
            chunk_futures = _scatter_chunks(client, chunks, names, static)
            info["scatter_time"] = time.perf_counter() - s

        # where each chunk was sent, used to name the worker of a failed task
        holder = {}
        if scatter_data:
            name_of = {addr: w["name"] for addr, w in client.scheduler_info()["workers"].items()}
            where = client.who_has(chunk_futures)
            for i, f in enumerate(chunk_futures):
                places = where.get(f.key, ())
                if places:
                    holder[i] = str(name_of.get(places[0], "lost"))

        fault_text = None
        done, iteration = False, 0
        while not done:
            # static: pin only to workers that are alive now (a dead one has no name)
            if static:
                client.wait_for_workers(1, timeout=120)
                alive = worker_names(client)
            # a worker may have died after the last round, send its chunks again
            if scatter_data:
                lost = [i for i, f in enumerate(chunk_futures) if f.status != "finished"]
                if lost:
                    s = time.perf_counter()
                    new = client.scatter([chunks[i] for i in lost], hash=False)
                    for i, f in zip(lost, new):
                        chunk_futures[i] = f
                    info["scatter_time"] += time.perf_counter() - s

            def submit(i, retry=False):
                arg = chunk_futures[i] if scatter_data else chunks[i]
                extra = {}
                if static and not retry:
                    extra = {"workers": [alive[i % len(alive)]], "allow_other_workers": True}
                info["n_tasks"] += 1
                return client.submit(_task, arg, state, config.problem, iteration,
                                     pure=False, **extra)

            # task creation: build and submit one future per chunk
            s = time.perf_counter()
            futures, submitted_at = {}, {}
            for i in range(n_chunks):
                submitted_at[i] = time.time()
                futures[i] = submit(i)
            info["task_creation_time"] += time.perf_counter() - s

            chunk_of = {f.key: i for i, f in futures.items()}
            ac = as_completed(list(futures.values()), raise_errors=False)
            partials, tries, last_report = {}, {}, 0.0
            all_futures = list(futures.values())    # for cancel on Stop

            def report(force=False):
                nonlocal last_report
                if not force and time.perf_counter() - last_report < REPORT_SECONDS:
                    return
                last_report = time.perf_counter()
                busy = sum(1 for v in client.processing().values() if v)
                link.set_busy(min(busy, n_workers))
                if on_progress:
                    status = {**link.snapshot(), "mode": "dask", "iteration": iteration,
                              "active_workers": busy, "completed": len(result.task_events),
                              "failed": info["failed_tasks"]}
                    if fault_text:
                        status["fault"] = fault_text
                    frac = (iteration + len(partials) / n_chunks) / max_iter
                    on_progress(min(1.0, frac), status)

            report(force=True)
            while len(partials) < n_chunks:
                if stop_event is not None and stop_event.is_set():
                    client.cancel(all_futures)
                    result.error = "stopped"
                    return result                   # finally: closes the cluster

                batch = ac.next_batch(block=False)
                if not batch:
                    time.sleep(POLL_SECONDS)
                    report()
                    continue

                # an error inside process_chunk is a bug, not a lost worker
                for f in batch:
                    if f.status == "error":
                        exc = f.exception()
                        if not isinstance(exc, KilledWorker):
                            i = chunk_of[f.key]
                            link.record(TaskEvent(i, "unknown", submitted_at[i], time.time(),
                                                  "failed", iteration))
                            raise exc

                ok = [f for f in batch if f.status == "finished"]
                got = _gather(client, ok)
                failed_now = 0
                for f in batch:
                    i = chunk_of[f.key]
                    if f.key in got:
                        partial, event = got[f.key]
                        if i in tries:              # this chunk was run again
                            event = replace(event, status="retried")
                        partials[i] = partial
                        result.task_events.append(event)
                        link.record(event)
                        continue
                    # the task or its result was lost with a worker: run it again
                    tries[i] = tries.get(i, 0) + 1
                    if tries[i] > max_retries:
                        raise RuntimeError(f"chunk {i} failed {tries[i]} times, giving up")
                    event = TaskEvent(i, holder.get(i, "lost"), submitted_at[i], time.time(),
                                      "failed", iteration)
                    result.task_events.append(event)
                    link.record(event)
                    info["failed_tasks"] += 1
                    failed_now += 1
                    if scatter_data and chunk_futures[i].status != "finished":
                        chunk_futures[i] = client.scatter(chunks[i], hash=False)
                    submitted_at[i] = time.time()
                    new = submit(i, retry=True)
                    chunk_of[new.key] = i
                    all_futures.append(new)
                    ac.add(new)
                if failed_now:
                    fault_text = f"{info['failed_tasks']} task(s) lost with a worker, run again"
                report(force=bool(failed_now))

            report(force=True)
            ordered = [partials[i] for i in range(n_chunks)]    # chunk-ID order
            futures.clear()
            all_futures.clear()
            state, done = problem.combine(ordered, state)
            iteration += 1

        result.iterations = iteration
        result.final_output = state

    except Exception as exc:
        result.error = f"{type(exc).__name__}: {exc}"
        if on_progress:
            on_progress(0.0, {**link.snapshot(), "mode": "dask", "failed": 1,
                              "message": result.error})
    finally:
        link.set_busy(0)
        _active["client"], _active["cluster"] = None, None
        for obj in (client, cluster):
            try:
                if obj is not None:
                    obj.close()
            except Exception:
                pass
        shutil.rmtree(tmp_dir, ignore_errors=True)
        result.total_time = time.perf_counter() - t0
        result.compute_time = sum(e.duration for e in result.task_events if e.status != "failed")
    return result

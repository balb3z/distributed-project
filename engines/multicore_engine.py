"""Multi-core engine (Role 4): multiprocessing.Pool, static or dynamic scheduling.

Design
  * The Pool is created once per run and reused for every K-Means iteration.
  * K-Means: the dataset is copied ONCE into multiprocessing.shared_memory. Tasks
    only carry a Chunk(chunk_id, start, end, payload=None) plus the small state
    (the centers); the worker rebuilds the payload as a view data[start:end].
  * Monte Carlo: chunk.payload is a tiny SeedSequence, so it is sent as is.
  * Static : chunks are split into n_workers fixed round-robin groups, each group
             is ONE task (a worker runs its whole group).
  * Dynamic: pool.imap_unordered(..., chunksize=1); a free worker takes the next chunk.
  * Results are re-sorted by chunk ID before combine(), exactly like the
    sequential engine, so the numbers are identical.
"""
import multiprocessing as mp
import time
from multiprocessing import shared_memory

import numpy as np

from contracts import Chunk, ExperimentConfig, RunResult, load_problem, timed_task

# True  -> total_time includes shared-memory copy + Pool start-up (honest wall time,
#          but it hurts small datasets). False -> clock starts after the pool is up.
# Agree on this with Roles 1 and 9, because it changes every speedup number.
INCLUDE_STARTUP = True

_G: dict = {}          # per-worker globals, filled by _init_worker


# --------------------------------------------------------------------------- #
# Worker side (these functions run in the pool processes)
# --------------------------------------------------------------------------- #
def _init_worker(problem_name, shm_name, shape, dtype):
    _G["problem"] = load_problem(problem_name)
    _G["data"] = None
    if shm_name is not None:
        shm = shared_memory.SharedMemory(name=shm_name)
        _G["shm"] = shm                                   # keep it alive
        _G["data"] = np.ndarray(shape, dtype=dtype, buffer=shm.buf)


def _materialize(chunk: Chunk) -> Chunk:
    """K-Means: rebuild the points from shared memory (payload was not sent)."""
    if _G["data"] is not None:
        return Chunk(chunk.chunk_id, chunk.start, chunk.end, _G["data"][chunk.start:chunk.end])
    return chunk


def _worker_id() -> str:
    import os
    return str(os.getpid())                               # contracts.py: pid for multicore


def _task(args):
    """Dynamic: one chunk -> (partial, TaskEvent)."""
    chunk, state, iteration = args
    return timed_task(_G["problem"].process_chunk, _materialize(chunk), state,
                      _worker_id(), iteration)


def _task_group(args):
    """Static: a whole group of chunks -> list of (partial, TaskEvent)."""
    chunks, state, iteration = args
    wid, fn = _worker_id(), _G["problem"].process_chunk
    return [timed_task(fn, _materialize(c), state, wid, iteration) for c in chunks]


# --------------------------------------------------------------------------- #
# Main process
# --------------------------------------------------------------------------- #
def run(config: ExperimentConfig, stop_event=None, on_progress=None) -> RunResult:
    problem = load_problem(config.problem)
    data = problem.make_data(config.params, config.seed)            # not timed
    chunks = problem.make_chunks(data, config.params, config.chunk_size, config.seed)
    state = problem.initial_state(data, config.params, config.seed)

    n_workers = max(1, int(config.n_workers))
    max_iter = int(config.params.get("max_iter", 1))
    use_shm = isinstance(data, np.ndarray)                          # K-Means only

    # Light chunks for K-Means: no payload is pickled, workers read shared memory.
    send_chunks = ([Chunk(c.chunk_id, c.start, c.end, None) for c in chunks]
                   if use_shm else chunks)

    # Static scheduling: fixed round-robin groups, decided before execution starts.
    groups = [send_chunks[w::n_workers] for w in range(n_workers)]
    groups = [g for g in groups if g]                               # more workers than chunks

    result = RunResult(mode="multicore")
    shm = pool = view = None
    t0 = time.perf_counter()
    try:
        shm_name = shape = dtype = None
        if use_shm:
            arr = np.ascontiguousarray(data, dtype=np.float64)
            shm = shared_memory.SharedMemory(create=True, size=arr.nbytes)
            view = np.ndarray(arr.shape, dtype=arr.dtype, buffer=shm.buf)
            view[:] = arr
            shm_name, shape, dtype = shm.name, arr.shape, arr.dtype

        pool = mp.Pool(n_workers, initializer=_init_worker,
                       initargs=(config.problem, shm_name, shape, dtype))
        if not INCLUDE_STARTUP:
            t0 = time.perf_counter()

        done, iteration = False, 0
        while not done:
            pairs = []                                  # (partial, TaskEvent)
            if config.scheduling == "static":
                stream = pool.imap_unordered(
                    _task_group, [(g, state, iteration) for g in groups], chunksize=1)
            else:
                stream = pool.imap_unordered(
                    _task, [(c, state, iteration) for c in send_chunks], chunksize=1)

            for out in stream:
                if stop_event is not None and stop_event.is_set():
                    result.error = "stopped"
                    return result                       # finally: terminates the pool
                batch = out if config.scheduling == "static" else [out]
                pairs.extend(batch)
                result.task_events.extend(ev for _, ev in batch)
                if on_progress:
                    frac = (iteration + len(pairs) / len(chunks)) / max_iter
                    on_progress(min(1.0, frac),
                                {"mode": "multicore", "iteration": iteration,
                                 "active_workers": min(n_workers, len(chunks)),
                                 "completed": len(result.task_events), "failed": 0})

            pairs.sort(key=lambda p: p[1].task_id)      # chunk-ID order, not finish order
            state, done = problem.combine([p for p, _ in pairs], state)
            iteration += 1

        result.iterations = iteration
        result.final_output = state

    except Exception as exc:                            # worker crash, bad params, ...
        result.error = f"{type(exc).__name__}: {exc}"
        if on_progress:
            on_progress(0.0, {"mode": "multicore", "failed": 1, "message": result.error})
    finally:
        if pool is not None:
            pool.terminate()
            pool.join()
        if shm is not None:
            view = None                                 # release the buffer before close()
            shm.close()
            try:
                shm.unlink()
            except FileNotFoundError:
                pass
        result.total_time = time.perf_counter() - t0
        result.compute_time = sum(e.duration for e in result.task_events)
    return result
"""Shared contracts for the whole team (Role 1 owns this file).

After the sign-off meeting, ANY change here must be announced to everyone.

Rules every module follows:
  * Timestamps use time.time() (perf_counter differs between processes).
  * Partial results are combined in chunk-ID order, never in finish order.
  * Use the same chunk size in all modes when comparing correctness.
"""
from __future__ import annotations

import importlib
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Protocol

MODES = ("sequential", "multicore", "dask")
SCHEDULING = ("static", "dynamic")
STATUSES = ("done", "failed", "retried")


# --------------------------------------------------------------------------- #
# Data classes
# --------------------------------------------------------------------------- #
@dataclass
class ExperimentConfig:
    problem: str                       # "kmeans" | "montecarlo"
    params: dict                       # kmeans: n_points, d, k, k_true, max_iter, tol, data_path
                                       # montecarlo: n_sims, params_path (or assets dict)
    mode: str = "sequential"           # one of MODES
    n_workers: int = 1
    chunk_size: int = 10_000
    scheduling: str = "dynamic"        # one of SCHEDULING
    repetitions: int = 3
    seed: int = 42

    def validate(self) -> None:
        """Raise ValueError with a clear message. The GUI shows it as is."""
        if self.problem not in PROBLEMS:
            raise ValueError(f"unknown problem {self.problem!r}, choose from {list(PROBLEMS)}")
        if self.mode not in MODES:
            raise ValueError(f"unknown mode {self.mode!r}, choose from {MODES}")
        if self.scheduling not in SCHEDULING:
            raise ValueError(f"unknown scheduling {self.scheduling!r}, choose from {SCHEDULING}")
        for name in ("n_workers", "chunk_size", "repetitions"):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} must be >= 1")

    def size(self) -> int:
        """Dataset size: number of points (kmeans) or simulations (montecarlo)."""
        return int(self.params.get("n_points") or self.params.get("n_sims") or 0)


@dataclass
class Chunk:
    """One unit of work. start/end are a half-open index range [start, end).

    kmeans:     payload = the points data[start:end] (a NumPy view in sequential mode;
                the multicore engine may send only start/end and rebuild the slice
                from shared memory).
    montecarlo: payload = the SeedSequence child of this chunk (seeds belong to
                chunks, not to workers, so every mode gives identical numbers).
    """
    chunk_id: int
    start: int
    end: int
    payload: Any = None

    def __len__(self) -> int:
        return self.end - self.start


@dataclass
class TaskEvent:
    task_id: int          # = chunk_id
    worker_id: str        # pid (multicore), Dask worker name, or "main"
    start: float          # time.time()
    end: float            # time.time()
    status: str = "done"  # one of STATUSES
    iteration: int = 0    # kmeans round; 0 for montecarlo

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class RunResult:
    mode: str
    total_time: float = 0.0          # wall time of the computation (data generation excluded)
    compute_time: float = 0.0        # sum of task durations
    task_events: list = field(default_factory=list)   # list[TaskEvent]
    cpu_samples: list = field(default_factory=list)   # list[(time, percent)]
    ram_samples: list = field(default_factory=list)   # list[(time, bytes)]
    peak_ram: float = 0.0            # bytes
    iterations: int = 0
    final_output: Any = None         # final state dict from the problem
    error: Optional[str] = None      # None = ok, "stopped" = user pressed Stop, else message


# --------------------------------------------------------------------------- #
# Problem interface (Roles 2 and 3 implement it as a module)
# --------------------------------------------------------------------------- #
class Problem(Protocol):
    """The final state dict MUST contain a "quality" key (written to history):
    kmeans -> SSE, montecarlo -> VaR 95%."""

    def make_data(self, params: dict, seed: int) -> Any:
        """kmeans: ndarray (n, d), generated or loaded from params["data_path"].
        montecarlo: the asset parameters (dict) loaded from params or a JSON file."""

    def make_chunks(self, data: Any, params: dict, chunk_size: int, seed: int) -> list[Chunk]:
        """Split the work; chunk_ids are 0..n-1, the last chunk is the remainder."""

    def initial_state(self, data: Any, params: dict, seed: int) -> dict:
        """kmeans: {"centers", "iteration": 0, ...}. All modes MUST get the same state."""

    def process_chunk(self, chunk: Chunk, state: dict) -> Any:
        """Pure function, runs in a worker. kmeans -> (sums, counts, sse);
        montecarlo -> ndarray of portfolio returns (float64)."""

    def combine(self, partials: list, state: dict) -> tuple[dict, bool]:
        """partials are in chunk-ID order. Returns (new_state, done)."""


PROBLEMS = {
    "kmeans": "problems.kmeans_problem",
    "montecarlo": "problems.montecarlo_problem",
}


def load_problem(name: str) -> Problem:
    """Registered name ("kmeans") or a dotted module path."""
    return importlib.import_module(PROBLEMS.get(name, name))


# --------------------------------------------------------------------------- #
# Engine interface (Roles 4, 5 and the sequential engine implement it)
# --------------------------------------------------------------------------- #
# on_progress(fraction_0_to_1, status_dict). status_dict keys (all optional):
#   mode, rep, iteration, completed, failed, active_workers, message,
#   fault  -> e.g. "worker 2 lost, 14 tasks rescheduled" (Role 6, red banner in GUI)
ProgressFn = Callable[[float, dict], None]


class Engine(Protocol):
    def run(self, config: ExperimentConfig, stop_event=None,
            on_progress: Optional[ProgressFn] = None) -> RunResult:
        """Generate data, chunk, process, combine until done. Check stop_event between
        tasks; on stop, shut down cleanly and return RunResult(error="stopped")."""


def timed_task(fn, chunk, state, worker_id: str, iteration: int = 0):
    """Run one task in a worker and time it -> (partial, TaskEvent).

    start = time.time() so all processes share one clock; end = start + a perf_counter
    delta, because on Windows (Python < 3.13) time.time() only ticks every ~15.6 ms and
    short tasks would otherwise show a duration of 0. Use this in every engine.
    """
    s, p = time.time(), time.perf_counter()
    partial = fn(chunk, state)
    return partial, TaskEvent(chunk.chunk_id, worker_id, s, s + (time.perf_counter() - p), "done", iteration)


ENGINES = {
    "sequential": "engines.sequential_engine",
    "multicore": "engines.multicore_engine",
    "dask": "engines.dask_engine",
}


def load_engine(mode: str) -> Engine:
    return importlib.import_module(ENGINES[mode])

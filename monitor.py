"""Monitoring (Role 7): CPU / RAM sampling, task counters, timing and machine info.

How the orchestrator uses it (already written by Role 1, unchanged):

    monitor = Monitor(); monitor.start()
    result = engine.run(cfg, stop_event, progress)
    monitor.stop(result)        # fills result.cpu_samples, ram_samples, peak_ram

How the engines (Roles 4, 5, sequential) report tasks. The engines never receive the
Monitor object, so Monitor.start() registers itself as the "active" monitor and the
module-level helpers below forward to it. They do nothing if no monitor is running,
so engines also work standalone (tests, demos):

    import monitor
    monitor.task_started(worker_id)      # optional, drives "active workers"
    monitor.task_done(event)             # event = TaskEvent with status "done"
    monitor.task_failed(event)           # status "failed" (or "retried")
    monitor.set_active_workers(n)        # optional: e.g. Dask reports its pool size
    monitor.snapshot()                   # dict for on_progress, {} if no monitor

Units: cpu_samples = (time.time(), percent 0-100 of the WHOLE machine, parent + all
child processes); ram_samples = (time.time(), bytes, parent + all children, RSS).
Note: RSS counts shared memory once per process that maps it, so a shared-memory
dataset can make the sum a bit higher than the real physical use.
"""
from __future__ import annotations

import json
import os
import platform
import sys
import threading
import time
from importlib import metadata

import psutil

SAMPLE_INTERVAL = 0.5  # seconds
MACHINE_INFO_PATH = os.path.join("experiments", "machine_info.json")
LIBRARIES = ("numpy", "scipy", "pandas", "psutil", "dask", "distributed", "matplotlib",
             "PyQt5", "PyQt6", "PySide6", "customtkinter", "streamlit", "plotly")

_current: "Monitor | None" = None
_current_lock = threading.Lock()


class Monitor:
    def __init__(self, interval: float = SAMPLE_INTERVAL, normalize_cpu: bool = True):
        self.interval = interval
        self.normalize_cpu = normalize_cpu          # True: 0-100 of whole machine
        self._ncpu = psutil.cpu_count(logical=True) or 1
        self._root = psutil.Process()
        self._procs: dict[int, psutil.Process] = {}  # cached so cpu_percent() works

        self._lock = threading.Lock()               # counters + sample lists
        self._stop_flag = threading.Event()
        self._thread: threading.Thread | None = None

        self.cpu_samples: list = []
        self.ram_samples: list = []
        self.peak_ram = 0.0
        self.task_events: list = []
        self.completed = 0
        self.failed = 0
        self.retried = 0
        self.compute_time = 0.0
        self._active: dict = {}                     # worker_id -> running task count
        self._forced_active: int | None = None

        self.t_start: float | None = None
        self.t_end: float | None = None
        self._running = False

    # ------------------------------------------------------------------ #
    # lifecycle
    # ------------------------------------------------------------------ #
    def start(self) -> "Monitor":
        global _current
        if self._running:
            return self
        self.t_start = time.time()
        self.t_end = None
        self._running = True
        self._stop_flag.clear()
        self._procs.clear()
        self._sample()                              # first point at t=0 (primes cpu_percent)
        self._thread = threading.Thread(target=self._loop, name="monitor-sampler", daemon=True)
        self._thread.start()
        with _current_lock:
            _current = self
        try:
            save_machine_info(overwrite=False)      # once per machine, never blocks a run
        except Exception:
            pass
        return self

    def stop(self, result=None):
        """Stop sampling and copy everything into `result` (a RunResult). Safe to call twice."""
        global _current
        if self._running:
            self._running = False
            self._stop_flag.set()
            if self._thread is not None:
                self._thread.join(timeout=self.interval * 2 + 1)
            self._sample()                          # final point
            self.t_end = time.time()
            with _current_lock:
                if _current is self:
                    _current = None
        if result is not None:
            with self._lock:
                result.cpu_samples = list(self.cpu_samples)
                result.ram_samples = list(self.ram_samples)
                result.peak_ram = float(self.peak_ram)
                # Engines own task_events / total_time. Only fill gaps, never overwrite.
                if not result.task_events:
                    result.task_events = list(self.task_events)
                if not result.compute_time:
                    result.compute_time = self.compute_time
        return result

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()

    # ------------------------------------------------------------------ #
    # sampler thread
    # ------------------------------------------------------------------ #
    def _loop(self):
        while not self._stop_flag.wait(self.interval):
            self._sample()

    def _sample(self):
        now = time.time()
        try:
            procs = [self._root] + self._root.children(recursive=True)
        except psutil.Error:
            procs = [self._root]
        cpu, ram, live = 0.0, 0, set()
        for p in procs:
            cached = self._procs.get(p.pid)
            first = cached is None
            if first:
                self._procs[p.pid] = cached = p
            try:
                with cached.oneshot():
                    c = cached.cpu_percent(None)    # 0.0 on first call for a new process
                    ram += cached.memory_info().rss
                cpu += 0.0 if first else c
                live.add(p.pid)
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue                            # worker died (fault tolerance): skip it
        for pid in list(self._procs):               # forget dead processes
            if pid not in live:
                self._procs.pop(pid, None)
        if self.normalize_cpu:
            cpu = min(100.0, cpu / self._ncpu)
        with self._lock:
            self.cpu_samples.append((now, cpu))
            self.ram_samples.append((now, ram))
            if ram > self.peak_ram:
                self.peak_ram = float(ram)

    # ------------------------------------------------------------------ #
    # counters (called by engines, thread-safe)
    # ------------------------------------------------------------------ #
    def task_started(self, worker_id) -> None:
        with self._lock:
            self._active[worker_id] = self._active.get(worker_id, 0) + 1

    def _release(self, worker_id) -> None:
        n = self._active.get(worker_id, 0) - 1
        if n > 0:
            self._active[worker_id] = n
        else:
            self._active.pop(worker_id, None)

    def task_done(self, event) -> None:
        with self._lock:
            self.completed += 1
            self.compute_time += event.duration
            self.task_events.append(event)
            self._release(event.worker_id)

    def task_failed(self, event) -> None:
        with self._lock:
            if getattr(event, "status", "failed") == "retried":
                self.retried += 1
            else:
                self.failed += 1
            self.task_events.append(event)
            self._release(event.worker_id)

    def set_active_workers(self, n: int | None) -> None:
        """Override the active-worker count (None goes back to automatic)."""
        with self._lock:
            self._forced_active = n

    @property
    def active_workers(self) -> int:
        with self._lock:
            return self._forced_active if self._forced_active is not None else len(self._active)

    # ------------------------------------------------------------------ #
    # timing
    # ------------------------------------------------------------------ #
    @property
    def elapsed(self) -> float:
        if self.t_start is None:
            return 0.0
        return (self.t_end or time.time()) - self.t_start

    def per_task_times(self) -> dict:
        """task_id -> list of durations (kmeans has one entry per iteration)."""
        out: dict = {}
        with self._lock:
            for e in self.task_events:
                if e.status == "done":
                    out.setdefault(e.task_id, []).append(e.duration)
        return out

    def timing_summary(self, wall_time: float | None = None, n_workers: int = 1) -> dict:
        """Compute time vs wall time, for Role 9's overhead estimate.

        overhead = wall_time * n_workers - compute_time
        (time the workers were not running tasks: scheduling, pickling, waiting, startup).
        """
        wall = self.elapsed if wall_time is None else wall_time
        with self._lock:
            compute = self.compute_time
            n = self.completed
        capacity = wall * max(1, n_workers)
        return {
            "wall_time": wall,
            "compute_time": compute,
            "n_tasks": n,
            "mean_task_time": compute / n if n else 0.0,
            "overhead_time": max(0.0, capacity - compute),
            "overhead_fraction": max(0.0, capacity - compute) / capacity if capacity else 0.0,
            "efficiency": compute / capacity if capacity else 0.0,
        }

    # ------------------------------------------------------------------ #
    # live view
    # ------------------------------------------------------------------ #
    def snapshot(self) -> dict:
        """Current state; cheap, safe to call from any thread (e.g. inside on_progress)."""
        with self._lock:
            cpu = self.cpu_samples[-1][1] if self.cpu_samples else 0.0
            ram = self.ram_samples[-1][1] if self.ram_samples else 0
            workers = self._forced_active if self._forced_active is not None else len(self._active)
            return {
                "elapsed": self.elapsed,
                "cpu_percent": cpu,
                "ram_bytes": ram,
                "peak_ram": self.peak_ram,
                "active_workers": workers,
                "completed": self.completed,
                "failed": self.failed,
                "retried": self.retried,
                "compute_time": self.compute_time,
                "n_samples": len(self.cpu_samples),
            }


# ---------------------------------------------------------------------- #
# module-level helpers for engines (no-ops when no monitor is running)
# ---------------------------------------------------------------------- #
def current() -> "Monitor | None":
    return _current


def task_started(worker_id) -> None:
    m = _current
    if m:
        m.task_started(worker_id)


def task_done(event) -> None:
    m = _current
    if m:
        m.task_done(event)


def task_failed(event) -> None:
    m = _current
    if m:
        m.task_failed(event)


def set_active_workers(n) -> None:
    m = _current
    if m:
        m.set_active_workers(n)


def snapshot() -> dict:
    m = _current
    return m.snapshot() if m else {}


# ---------------------------------------------------------------------- #
# machine info (for the report)
# ---------------------------------------------------------------------- #
def _cpu_model() -> str:
    try:
        if sys.platform.startswith("win"):
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        if sys.platform == "darwin":
            import subprocess
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"],
                                           text=True, timeout=3).strip()
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def collect_machine_info() -> dict:
    freq = psutil.cpu_freq()
    vm = psutil.virtual_memory()
    libs = {}
    for name in LIBRARIES:
        try:
            libs[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return {
        "cpu_model": _cpu_model(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "cpu_max_mhz": round(freq.max or freq.current, 1) if freq else None,
        "ram_total_gb": round(vm.total / 1024 ** 3, 2),
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "libraries": libs,
        "collected_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def save_machine_info(path: str = MACHINE_INFO_PATH, overwrite: bool = True) -> dict:
    if not overwrite and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    info = collect_machine_info()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    return info


if __name__ == "__main__":
    print(json.dumps(save_machine_info(), indent=2))

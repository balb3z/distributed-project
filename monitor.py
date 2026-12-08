
"""
Role 7 - Monitoring System

Responsibilities:
- Periodic CPU and RAM sampling.
- Include child processes in memory measurement.
- Track peak RAM.
- Thread-safe task and worker counters.
- Track task compute time and elapsed time.
- Expose module-level helpers for engine integration.
"""

import threading
import time

import psutil


# --------------------------------------------------
# Active Monitor Management
# --------------------------------------------------

_current_monitor = None
_current_lock = threading.Lock()


def current():
    """Return the currently active monitor."""
    with _current_lock:
        return _current_monitor


# --------------------------------------------------
# Monitor Class
# --------------------------------------------------

class Monitor:

    def __init__(self, interval=0.5):

        self.interval = interval

        # Process information
        self.process = psutil.Process()

        # Thread management
        self.stop_event = threading.Event()
        self.sampler_thread = None

        # Thread safety
        self.lock = threading.RLock()

        # Timing
        self.start_time = None
        self.end_time = None

        # Samples: (elapsed_seconds, value)
        self.cpu_samples = []
        self.ram_samples = []

        # Memory
        self.peak_ram = 0

        # Task counters
        self.completed = 0
        self.failed = 0

        # Active workers:
        # {worker_id: number_of_active_tasks}
        self._active = {}

        # Compute time: successful task durations
        self.task_durations = []

        # Prevent duplicate stop
        self._stopped = False

    # --------------------------------------------------
    # START
    # --------------------------------------------------

    def start(self):

        global _current_monitor

        with _current_lock:
            if _current_monitor is not None and _current_monitor is not self:
                raise RuntimeError(
                    "Another Monitor is already active."
                )

            _current_monitor = self

        with self.lock:

            if self.start_time is not None:
                return self

            self.start_time = time.perf_counter()
            self.stop_event.clear()
            self._stopped = False

            self.sampler_thread = threading.Thread(
                target=self._sampler_loop,
                name="MonitorSampler",
                daemon=True
            )

            self.sampler_thread.start()

        return self

    # --------------------------------------------------
    # STOP
    # --------------------------------------------------

    def stop(self, result=None):

        global _current_monitor

        with self.lock:

            if self._stopped:
                return result

            self._stopped = True
            self.end_time = time.perf_counter()

        self.stop_event.set()

        if (
            self.sampler_thread is not None
            and self.sampler_thread.is_alive()
            and threading.current_thread() is not self.sampler_thread
        ):
            self.sampler_thread.join(timeout=2.0)

        # Final sample
        if self.start_time is not None:
            self._sample()

        with _current_lock:
            if _current_monitor is self:
                _current_monitor = None

        if result is not None:
            self._attach_to_result(result)

        return result

    # --------------------------------------------------
    # SAMPLER
    # --------------------------------------------------

    def _sampler_loop(self):

        # Take an initial sample immediately.
        self._sample()

        while not self.stop_event.wait(self.interval):
            self._sample()

    # --------------------------------------------------
    # CPU AND RAM COLLECTION
    # --------------------------------------------------

    def _collect_metrics(self):

        # System-wide CPU usage.
        # This produces a value between 0 and 100.
        cpu = psutil.cpu_percent(interval=None)

        total_memory = 0

        try:
            processes = [self.process]
            processes.extend(
                self.process.children(recursive=True)
            )

        except (psutil.NoSuchProcess, psutil.AccessDenied):
            processes = [self.process]

        for proc in processes:

            try:
                total_memory += proc.memory_info().rss

            except (
                psutil.NoSuchProcess,
                psutil.AccessDenied,
                psutil.ZombieProcess
            ):
                continue

        return float(cpu), int(total_memory)

    # --------------------------------------------------
    # SAMPLE
    # --------------------------------------------------

    def _sample(self):

        cpu, ram = self._collect_metrics()

        with self.lock:

            if self.start_time is None:
                return

            elapsed = time.perf_counter() - self.start_time

            self.cpu_samples.append((elapsed, cpu))
            self.ram_samples.append((elapsed, ram))

            self.peak_ram = max(
                self.peak_ram,
                ram
            )

    # --------------------------------------------------
    # TASK STARTED
    # --------------------------------------------------

    def task_started(self, worker_id):

        with self.lock:

            self._active[worker_id] = (
                self._active.get(worker_id, 0) + 1
            )

    # --------------------------------------------------
    # TASK DONE
    # --------------------------------------------------

    def task_done(self, event):

        with self.lock:

            self.completed += 1

            worker_id = getattr(event, "worker_id", None)

            if worker_id is not None:
                self._deactivate_worker_task(worker_id)

            duration = self._event_duration(event)

            if duration is not None and duration >= 0:
                self.task_durations.append(duration)

    # --------------------------------------------------
    # TASK FAILED
    # --------------------------------------------------

    def task_failed(self, event):

        with self.lock:

            self.failed += 1

            worker_id = getattr(event, "worker_id", None)

            if worker_id is not None:
                self._deactivate_worker_task(worker_id)

    # --------------------------------------------------
    # WORKER MANAGEMENT
    # --------------------------------------------------

    def _deactivate_worker_task(self, worker_id):

        count = self._active.get(worker_id, 0)

        if count <= 1:
            self._active.pop(worker_id, None)
        else:
            self._active[worker_id] = count - 1

    def worker_started(self, worker_id):

        with self.lock:
            self._active.setdefault(worker_id, 0)

    def worker_stopped(self, worker_id):

        with self.lock:
            self._active.pop(worker_id, None)

    def set_active_workers(self, count):

        with self.lock:
            self._active = {
                f"worker_{i}": 0
                for i in range(max(0, int(count)))
            }

    # --------------------------------------------------
    # TASK DURATION
    # --------------------------------------------------

    @staticmethod
    def _event_duration(event):

        duration = getattr(event, "duration", None)

        if duration is not None:
            return float(duration)

        start = getattr(event, "start", None)
        end = getattr(event, "end", None)

        if start is not None and end is not None:
            return float(end - start)

        return None

    # --------------------------------------------------
    # TIMING
    # --------------------------------------------------

    @property
    def elapsed(self):

        if self.start_time is None:
            return 0.0

        end = (
            self.end_time
            if self.end_time is not None
            else time.perf_counter()
        )

        return max(0.0, end - self.start_time)

    @property
    def wall_time(self):
        return self.elapsed

    @property
    def compute_time(self):

        with self.lock:
            return sum(self.task_durations)

    @property
    def active_workers(self):

        with self.lock:
            return sum(
                1 for count in self._active.values()
                if count > 0
            )

    # --------------------------------------------------
    # SNAPSHOT
    # --------------------------------------------------

    def snapshot(self):

        with self.lock:

            if self.start_time is None:
                return {}

            return {
                "elapsed_time": self.elapsed,
                "wall_time": self.wall_time,
                "cpu_percent": (
                    self.cpu_samples[-1][1]
                    if self.cpu_samples else 0.0
                ),
                "ram_bytes": (
                    self.ram_samples[-1][1]
                    if self.ram_samples else 0
                ),
                "peak_ram": self.peak_ram,
                "active_workers": self.active_workers,
                "completed_tasks": self.completed,
                "failed_tasks": self.failed,
                "compute_time": sum(self.task_durations)
            }

    # --------------------------------------------------
    # RUN RESULT INTEGRATION
    # --------------------------------------------------

    def _attach_to_result(self, result):

        with self.lock:

            # Preserve engine-provided values.
            if not getattr(result, "cpu_samples", None):
                result.cpu_samples = list(self.cpu_samples)

            if not getattr(result, "ram_samples", None):
                result.ram_samples = list(self.ram_samples)

            if not getattr(result, "peak_ram", 0):
                result.peak_ram = self.peak_ram

            if not getattr(result, "compute_time", 0):
                result.compute_time = sum(self.task_durations)

            if not getattr(result, "total_time", 0):
                result.total_time = self.elapsed

            if not getattr(result, "task_events", None):
                result.task_events = []

            result.monitoring = {
                "completed_tasks": self.completed,
                "failed_tasks": self.failed,
                "active_workers": self.active_workers,
                "wall_time": self.elapsed,
                "compute_time": sum(self.task_durations)
            }


# --------------------------------------------------
# MODULE-LEVEL ENGINE HELPERS
# --------------------------------------------------

def task_started(worker_id):

    monitor = current()

    if monitor is not None:
        monitor.task_started(worker_id)


def task_done(event):

    monitor = current()

    if monitor is not None:
        monitor.task_done(event)


def task_failed(event):

    monitor = current()

    if monitor is not None:
        monitor.task_failed(event)


def snapshot():

    monitor = current()

    if monitor is None:
        return {}

    return monitor.snapshot()

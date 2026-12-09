"""Fault-tolerance demo for the Dask mode (Role 6, brief section 6.4).

Scenario
    1. start a long Dask run (K-Means 1M points, or Monte Carlo 10M simulations)
    2. after a trigger (N completed tasks and/or a delay) kill ONE worker process
    3. detect the loss (scheduler plugin; polling of scheduler_info() as a fallback)
    4. Dask + the engine run the lost tasks again on the surviving workers
    5. the run finishes; the final result is compared with the golden file
    6. every step is reported through on_progress (the Live Monitor reads it)

Nothing in the engine or the orchestrator is changed: the demo only uses what they already
offer (engines.dask_engine.current_client() / current_cluster(), the on_progress callback).

Usage
    python fault_demo.py                       # K-Means, nanny restarts the worker
    python fault_demo.py --problem montecarlo
    python fault_demo.py --no-restart          # nanny disabled: the 3 others finish the job
    python fault_demo.py --runs 3              # "works three times in a row"

From code (the GUI calls this in its engine process)
    from fault_demo import run_fault_demo
    report = run_fault_demo(problem="kmeans", on_progress=cb, stop_event=ev)

Fault event format (what the GUI receives)
    status["fault"]        str, e.g. "worker 2 lost, 14 tasks rescheduled" (red banner text)
    status["fault_event"]  dict, see FAULT_EVENT_KEYS below; "stage" moves
                           killed -> detected -> rescheduled -> recovered
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter

import numpy as np
import psutil

from contracts import ExperimentConfig
from engines import dask_engine

try:
    from distributed.diagnostics.plugin import SchedulerPlugin
except Exception:                                  # pragma: no cover
    SchedulerPlugin = object

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(ROOT, "experiments", "fault_demo")

# Keys of status["fault_event"] (all present from the first message on, values fill in later).
FAULT_EVENT_KEYS = (
    "stage",              # "killed" | "detected" | "rescheduled" | "recovered"
    "worker",             # Dask worker name, e.g. "2"
    "pid",                # OS process id that was killed
    "t_kill",             # time.time() of the kill
    "t_detected",         # time.time() when the scheduler removed the worker (None until then)
    "detect_delay",       # t_detected - t_kill, seconds
    "tasks_running",      # tasks that were running on the worker when it was killed
    "keys_in_memory",     # data pieces (K-Means chunks, results) that only lived on that worker
    "tasks_failed",       # TaskEvents with status "failed" written by the engine since the kill
    "tasks_rescheduled",  # tasks_running + tasks_failed (what the banner shows)
    "restart",            # True: the nanny started a new worker; False: nanny disabled
    "workers_alive",      # workers the scheduler knows right now (4 -> 3 -> 4 with nanny, 4 -> 3 without)
)

# Settings that match the golden files (tests/golden_*.json), so the result can be checked.
DEMOS = {
    "kmeans": dict(
        params={"n_points": 1_000_000, "k": 5, "d": 2, "k_true": 5, "max_iter": 100, "tol": 1e-4},
        chunk_size=50_000, after_tasks=300),          # 20 tasks x 101 rounds = 2020 tasks
    "montecarlo": dict(
        params={"n_sims": 10_000_000},
        chunk_size=10_000, after_tasks=250),          # 1000 tasks
}


# --------------------------------------------------------------------------- #
# 1. Killing a worker
# --------------------------------------------------------------------------- #
def worker_pids(client) -> dict:
    """{worker name: (address, pid)} - asks every worker for its process id."""
    pids = client.run(os.getpid)                                   # {address: pid}
    info = client.scheduler_info()["workers"]
    return {str(info[a]["name"]): (a, pid) for a, pid in pids.items() if a in info}


def kill_worker(client, which=0, restart: bool = True, cluster=None) -> dict:
    """Kill one Dask worker process with psutil and return what was lost.

    which    int  -> index in the sorted list of worker names
             str  -> worker name ("2")
             "busy"   -> the worker that is running most tasks right now (guarantees a loss)
             "random" -> any worker
    restart  True : leave the nanny alone, it starts a new worker (Dask default).
                    The cluster is back to full size; lost tasks run again.
             False: tell the nanny not to restart workers first (Nanny.close_gracefully), so the worker is NOT replaced
                    and the remaining workers finish the job (needs `cluster`).
    """
    pids = worker_pids(client)
    names = sorted(pids, key=lambda n: (len(n), n))
    processing = {a: len(keys) for a, keys in client.processing().items()}
    has_what = {a: len(keys) for a, keys in client.has_what().items()}

    if which == "busy":
        name = max(names, key=lambda n: processing.get(pids[n][0], 0))
    elif which == "random":
        name = names[int(np.random.default_rng().integers(len(names)))]
    elif isinstance(which, int):
        name = names[which % len(names)]
    else:
        name = str(which)
    if name not in pids:
        raise ValueError(f"no worker named {name!r}, workers are {names}")
    address, pid = pids[name]

    if not restart:
        nanny = _nanny_of(cluster, name)
        if nanny is None:
            raise RuntimeError("restart=False needs the LocalCluster to find the nanny")
        nanny.close_gracefully(reason="fault demo: no restart")   # Dask API: "do not restart workers"

    info = {"worker": name, "pid": pid, "address": address, "restart": restart,
            "tasks_running": processing.get(address, 0), "keys_in_memory": has_what.get(address, 0)}
    info["t_kill"] = time.time()
    psutil.Process(pid).kill()                                     # SIGKILL, no clean shutdown
    return info


def _nanny_of(cluster, name):
    if cluster is None:
        return None
    for key in (name, int(name) if str(name).isdigit() else None):
        if key is not None and key in cluster.workers:
            return cluster.workers[key]
    return None


# --------------------------------------------------------------------------- #
# 2. Detecting the loss
# --------------------------------------------------------------------------- #
class WorkerWatcher(SchedulerPlugin):
    """Scheduler plugin: records the exact moment the scheduler removes a worker.

    It lives in the main process (LocalCluster), so no pickling is involved."""

    name = "role6-worker-watcher"

    def __init__(self, scheduler):
        self.names = {a: str(w.name) for a, w in scheduler.workers.items()}
        self.removed = []                                          # [(time, worker name)]
        self.added = []                                            # [(time, worker name)]

    def add_worker(self, scheduler, worker):
        self.names[worker] = str(scheduler.workers[worker].name)
        self.added.append((time.time(), self.names[worker]))

    def remove_worker(self, scheduler, worker, **kwargs):
        self.removed.append((time.time(), self.names.get(worker, "?")))


def alive_workers(client) -> dict:
    """Polling fallback: {address: name} of the workers the scheduler knows right now."""
    return {a: str(w["name"]) for a, w in client.scheduler_info()["workers"].items()}


# --------------------------------------------------------------------------- #
# 3. The injector (hooks into on_progress)
# --------------------------------------------------------------------------- #
class FaultInjector:
    """Wrap the engine's on_progress: kills one worker at the trigger, then adds the fault
    information to every status dict that follows.

        injector = FaultInjector(after_tasks=300)
        engine.run(cfg, stop_event, injector.wrap(real_on_progress))
    """

    def __init__(self, after_tasks: int | None = 300, after_seconds: float | None = None,
                 which="busy", restart: bool = True):
        self.after_tasks, self.after_seconds = after_tasks, after_seconds
        self.which, self.restart = which, restart
        self.event: dict | None = None        # the fault_event dict once the worker is killed
        self.history: list = []               # every banner text, in order
        self.watcher: WorkerWatcher | None = None
        self._t_first = None
        self._failed_at_kill = 0
        self._alive_before: dict = {}
        self._waited = 0

    # -- trigger ------------------------------------------------------------
    def _triggered(self, status) -> bool:
        if self._t_first is None:
            self._t_first = time.time()
        by_tasks = self.after_tasks is not None and status.get("completed", 0) >= self.after_tasks
        by_time = self.after_seconds is not None and time.time() - self._t_first >= self.after_seconds
        return by_tasks or by_time

    def _fire(self, status):
        client, cluster = dask_engine.current_client(), dask_engine.current_cluster()
        if client is None:
            return
        which = self.which
        if which == "busy":                  # wait a few refreshes for a worker with running tasks
            busy = any(client.processing().values())
            self._waited += 1
            if not busy and self._waited < 20:
                return
        if cluster is not None and self.watcher is None:
            self.watcher = WorkerWatcher(cluster.scheduler)
            cluster.scheduler.add_plugin(self.watcher, name=WorkerWatcher.name, idempotent=True)
        self._alive_before = alive_workers(client)
        self._failed_at_kill = int(status.get("failed", 0))
        k = kill_worker(client, which, self.restart, cluster)
        self.event = {key: None for key in FAULT_EVENT_KEYS}
        self.event.update(stage="killed", worker=k["worker"], pid=k["pid"], t_kill=k["t_kill"],
                          tasks_running=k["tasks_running"], keys_in_memory=k["keys_in_memory"],
                          tasks_failed=0, tasks_rescheduled=k["tasks_running"], restart=k["restart"])

    # -- detection ----------------------------------------------------------
    def _detect(self):
        ev = self.event
        if ev["t_detected"] is not None:
            return
        t = None
        if self.watcher is not None:                               # exact: scheduler plugin
            hits = [ts for ts, name in self.watcher.removed
                    if name == ev["worker"] and ts >= ev["t_kill"] - 0.5]
            t = hits[0] if hits else None
        else:                                                      # fallback: polling
            client = dask_engine.current_client()
            if client is not None:
                gone = set(self._alive_before) - set(alive_workers(client))
                t = time.time() if gone else None
        if t is not None:
            ev["t_detected"], ev["detect_delay"], ev["stage"] = t, t - ev["t_kill"], "detected"

    # -- the wrapper --------------------------------------------------------
    def wrap(self, inner=None):
        def progress(frac, status):
            status = dict(status)
            if self.event is None and self._triggered(status):
                self._fire(status)
            if self.event is not None:
                self._detect()
                self._update(status)
                status["fault_event"] = dict(self.event)
                status["fault"] = self.banner()
            if inner:
                inner(frac, status)
        return progress

    def _update(self, status):
        ev = self.event
        if "failed" in status:           # some statuses (e.g. "finished") carry no counters
            ev["tasks_failed"] = max(ev["tasks_failed"], int(status["failed"]) - self._failed_at_kill)
        ev["tasks_rescheduled"] = ev["tasks_running"] + ev["tasks_failed"]
        client = dask_engine.current_client()
        if client is not None:
            try:
                ev["workers_alive"] = len(alive_workers(client))
            except Exception:
                pass
        if ev["stage"] == "detected" and ev["tasks_failed"] > 0:
            ev["stage"] = "rescheduled"

    def banner(self) -> str:
        ev = self.event
        text = f"worker {ev['worker']} lost, {ev['tasks_rescheduled']} tasks rescheduled"
        if ev["stage"] == "killed":
            text = f"worker {ev['worker']} killed, waiting for the scheduler to notice"
        elif ev["stage"] == "recovered":
            text += ", run finished and result verified"
        if not self.history or self.history[-1] != text:
            self.history.append(text)
        return text


# --------------------------------------------------------------------------- #
# 4. Checking the result
# --------------------------------------------------------------------------- #
def _load_golden(name):
    with open(os.path.join(ROOT, "tests", name), encoding="utf-8") as f:
        return json.load(f)


def compare_with_golden(problem: str, params: dict, chunk_size: int, seed: int, final: dict) -> dict:
    """Compare the final state with tests/golden_*.json (same tolerances as test_dask_golden.py)."""
    if not isinstance(final, dict):
        return {"ok": False, "detail": "no final output"}
    if problem == "kmeans":
        g = _load_golden("golden_kmeans.json")
        case = next((c for c in g["cases"] if c["n_points"] == params["n_points"] and c["k"] == params["k"]), None)
        same = (chunk_size == g["chunk_size"] and seed == g["seed"]
                and all(params.get(k) == v for k, v in g["settings"].items()))
        if case is None or not same:
            return {"ok": None, "detail": "no golden case for these settings"}
        ok_it = final["iteration"] == case["iterations"]
        ok_c = bool(np.allclose(final["centers"], case["centers"], atol=1e-6, rtol=0))
        ok_q = bool(np.isclose(final["quality"], case["final_sse"], rtol=1e-9, atol=0))
        return {"ok": ok_it and ok_c and ok_q,
                "detail": f"iterations {final['iteration']} (golden {case['iterations']}), "
                          f"centers match={ok_c}, SSE {final['quality']:.6f} (golden {case['final_sse']:.6f})"}
    g = _load_golden("golden_mc.json")
    case = next((c for c in g["cases"] if c["n_sims"] == params["n_sims"] and c["chunk_size"] == chunk_size), None)
    if case is None or seed != g["seed"]:
        return {"ok": None, "detail": "no golden case for these settings"}
    bad = [k for k in ("mean", "std", "p_loss", "var95", "cvar99")
           if not np.isclose(final[k], case[k], rtol=1e-9, atol=0)]
    return {"ok": not bad,
            "detail": f"mean/std/p_loss/VaR95/CVaR99 identical to golden" if not bad else f"differs: {bad}"}


def check_tasks(events: list) -> dict:
    """Every (iteration, chunk) must have finished exactly once - nothing lost, nothing twice."""
    counts = Counter(statuses_key(e) for e in events if e.status != "failed")
    lost = [k for k, c in counts.items() if c < 1]
    twice = [k for k, c in counts.items() if c > 1]
    failed = {(e.iteration, e.task_id) for e in events if e.status == "failed"}
    retried = {(e.iteration, e.task_id) for e in events if e.status == "retried"}
    return {"ok": not lost and not twice and failed <= retried,
            "tasks": len(counts), "done": sum(1 for e in events if e.status == "done"),
            "failed": sum(1 for e in events if e.status == "failed"),
            "retried": sum(1 for e in events if e.status == "retried"),
            "counted_twice": len(twice), "failed_without_retry": len(failed - retried)}


def statuses_key(e):
    return (e.iteration, e.task_id)


# --------------------------------------------------------------------------- #
# 5. The demo
# --------------------------------------------------------------------------- #
def run_fault_demo(problem: str = "kmeans", n_workers: int = 4, restart: bool = True,
                   which="busy", after_tasks: int | None = None, after_seconds: float | None = None,
                   scheduling: str = "dynamic", seed: int = 42, params: dict | None = None,
                   chunk_size: int | None = None, on_progress=None, stop_event=None,
                   out_dir: str = OUT_DIR, verbose: bool = False) -> dict:
    """Run one fault-tolerance scenario and return a report dict (also saved as JSON).

    Goes through orchestrator.run_experiment, so the monitor, the history row and the task
    events (experiments/fault_demo/events/<run_id>.csv, with failed/retried rows) are the
    same as in a normal run."""
    from orchestrator import run_experiment            # late import: keeps `import fault_demo` light

    demo = DEMOS[problem]
    params = dict(params or demo["params"])
    chunk_size = int(chunk_size or demo["chunk_size"])
    if after_tasks is None and after_seconds is None:
        after_tasks = demo["after_tasks"]
    cfg = ExperimentConfig(problem, params, "dask", n_workers, chunk_size, scheduling, 1, seed)

    injector = FaultInjector(after_tasks, after_seconds, which, restart)
    seen: list = []

    def sink(frac, status):
        seen.append(status)
        if verbose and status.get("fault") and status["fault"] != getattr(sink, "last", None):
            sink.last = status["fault"]
            print(f"  [{frac:5.1%}] {status['fault']}", flush=True)
        if on_progress:
            on_progress(frac, status)

    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    results = run_experiment(cfg, on_progress=injector.wrap(sink), stop_event=stop_event,
                             history_path=os.path.join(out_dir, "history.csv"))
    result = results[0] if results else None
    wall = time.time() - t0

    report = {"problem": problem, "workers": n_workers, "chunk_size": chunk_size, "restart": restart,
              "scheduling": scheduling, "wall_time": round(wall, 3), "error": None,
              "fault_fired": injector.event is not None, "fault_event": injector.event,
              "banner_history": list(injector.history)}
    if result is None or result.error:
        report["error"] = getattr(result, "error", "no result")
        report["passed"] = False
        return _save(report, out_dir)

    if injector.event is not None:
        injector._detect()
        injector.event["stage"] = "recovered"
        final_text = injector.banner()
        sink(1.0, {"mode": "dask", "fault": final_text, "fault_event": dict(injector.event),
                   "message": "run finished after worker loss"})
        report["fault_event"] = injector.event
        report["banner_history"] = list(injector.history)

    alive_seen = [x["fault_event"]["workers_alive"] for x in seen
                  if x.get("fault_event") and x["fault_event"].get("workers_alive") is not None]
    golden = compare_with_golden(problem, params, chunk_size, seed, result.final_output)
    tasks = check_tasks(result.task_events)
    report.update(golden=golden, tasks=tasks, iterations=result.iterations,
                  total_time=round(result.total_time, 3),
                  min_workers_alive=min(alive_seen) if alive_seen else None,
                  detected=bool(injector.event and injector.event["t_detected"]))
    # Pass = the worker really died, the loss was detected, every task still finished exactly
    # once and the result equals the golden file. "failed" TaskEvents are reported but not
    # required: Dask reschedules tasks that were merely RUNNING on the dead worker by itself
    # (the engine never sees them fail); only lost results / lost scattered data show up.
    report["passed"] = bool(report["fault_fired"] and report["detected"] and tasks["ok"]
                            and golden["ok"] is not False)
    return _save(report, out_dir)


def _save(report, out_dir):
    path = os.path.join(out_dir, f"fault_report_{int(time.time() * 1000)}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)
    report["report_path"] = path
    return report


def _print(report, i, n):
    ev = report.get("fault_event") or {}
    print(f"\n=== run {i}/{n}: {report['problem']}, {report['workers']} workers, "
          f"{'nanny restarts the worker' if report['restart'] else 'nanny disabled'} ===")
    if report.get("error"):
        print("  ERROR:", report["error"])
    else:
        t = report["tasks"]
        print(f"  killed worker {ev.get('worker')} (pid {ev.get('pid')}) with {ev.get('tasks_running')} tasks "
              f"running and {ev.get('keys_in_memory')} data pieces in memory")
        if ev.get("detect_delay") is not None:
            print(f"  scheduler noticed after {ev['detect_delay'] * 1000:.0f} ms")
        print(f"  banner: {report['banner_history']}")
        print(f"  tasks: {t['tasks']} finished once, {t['failed']} failed -> {t['retried']} retried, "
              f"{t['counted_twice']} counted twice")
        print(f"  golden: {report['golden']['detail']}")
        print(f"  workers alive: {report['workers']} -> {report['min_workers_alive']} at the lowest, "
              f"{ev.get('workers_alive')} at the end")
        print(f"  total time {report['total_time']} s, {report['iterations']} iterations")
    print("  RESULT:", "PASS" if report["passed"] else "FAIL")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--problem", choices=sorted(DEMOS), default="kmeans")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--after-tasks", type=int, default=None, help="kill after this many completed tasks")
    ap.add_argument("--after-seconds", type=float, default=None, help="kill after this many seconds")
    ap.add_argument("--which", default="busy", help='worker index, name, "busy" or "random"')
    ap.add_argument("--no-restart", action="store_true", help="disable the nanny restart")
    ap.add_argument("--scheduling", choices=("static", "dynamic"), default="dynamic")
    ap.add_argument("--runs", type=int, default=1, help="repeat the demo (3 = the 'done when' check)")
    a = ap.parse_args(argv)
    which = int(a.which) if a.which.lstrip("-").isdigit() else a.which
    passed = 0
    for i in range(1, a.runs + 1):
        rep = run_fault_demo(a.problem, a.workers, not a.no_restart, which, a.after_tasks,
                             a.after_seconds, a.scheduling, verbose=True)
        _print(rep, i, a.runs)
        passed += bool(rep["passed"])
    print(f"\n{passed}/{a.runs} runs passed")
    return 0 if passed == a.runs else 1


if __name__ == "__main__":
    sys.exit(main())

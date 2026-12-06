# Distributed Processing – Final Project

Problems: **K-Means clustering** (Problem 1) and **Monte Carlo portfolio risk** (Problem 3),
each in three modes: sequential, multi-core (`multiprocessing`) and distributed (Dask `LocalCluster`).

## Install

```
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Layout

```
contracts.py        shared data classes + Problem / Engine interfaces   (Role 1)
problems/           kmeans_problem.py (Role 2), montecarlo_problem.py (Role 3)
engines/            sequential_engine.py (Role 1), multicore_engine.py (Role 4), dask_engine.py (Role 5)
monitor.py          CPU / RAM sampling                                   (monitor owner)
orchestrator.py     run_experiment(), history.csv, task-event files      (Role 1)
batch.py            the full experiment grid -> experiments/results.csv  (Role 1)
fault_demo.py  load_balancer.py                                          (Role 6)
charts.py                                                                (Role 9)
gui/                                                                     (Role 8)
tests/  notes/  experiments/
```

## Run

```
python batch.py --problem kmeans --small                  # quick test grid
python batch.py --problem kmeans                          # full K-Means study
python batch.py --problem montecarlo                      # full Monte Carlo study
python batch.py --problem kmeans --modes multicore --scheduling static dynamic   # scheduling study
```

From code (this is what the GUI calls, inside a separate process):

```python
import threading
from contracts import ExperimentConfig
from orchestrator import run_experiment

cfg = ExperimentConfig("kmeans", {"n_points": 100_000, "d": 2, "k": 5, "k_true": 5, "max_iter": 100, "tol": 1e-4},
                       mode="multicore", n_workers=4, chunk_size=10_000, scheduling="dynamic", repetitions=3, seed=42)
stop = threading.Event()          # multiprocessing.Event() when the GUI runs it in another process
results = run_experiment(cfg, on_progress=lambda frac, status: print(frac, status), stop_event=stop)
```

## Outputs

* `experiments/history.csv` – one row per run (GUI history table). `results.csv` has the same columns.
  Columns: `run_id, timestamp, problem, mode, size, K, workers, chunk_size, scheduling, rep, seed,
  time, compute_time, speedup, peak_ram, iterations, quality, error`.
  `speedup` = mean sequential time (same problem/size/K) / this time; empty if no sequential run yet.
  `quality` = SSE (K-Means) or VaR 95% (Monte Carlo).
* `experiments/events/<run_id>.csv` – the task events of one run (`task_id, worker_id, start, end, status, iteration`) for the worker timeline chart.

## Team rules

1. Every timestamp uses `time.time()`; durations use `contracts.timed_task` (precise on Windows too).
2. Partial results are combined in **chunk-ID order**, never finish order.
3. Same chunk size in all modes when comparing correctness.
4. Handoff = code + a tiny demo/test + `notes/<role>.md`.

## Demo script

1. Configure & Run → K-Means, 1M points, sequential → multicore (4 workers) → dask (4 workers).
2. Same for Monte Carlo with 10M simulations.
3. Results screen: the 4 charts + history table + Export CSV.
4. Fault scenario: `python fault_demo.py` (or from the GUI) → red banner, result still matches the golden file.

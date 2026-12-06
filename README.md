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


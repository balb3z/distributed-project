"""Results engine (Role 9): the four charts, the overhead estimate and the report tables.

    python charts.py                                   # experiments/results.csv -> experiments/charts/
    python charts.py --results my.csv --out folder/

The drawing itself is gui/charts.py (Role 8 wrote it for the Results screen, so the window and
the report show exactly the same charts). This module adds what the report needs on top:
one chart set per problem, PNG files, the communication-overhead estimate and the tables.

Every chart function returns a matplotlib Figure (for the GUI) and save() writes it as PNG.

Communication / coordination overhead estimate (per run):
    overhead = wall time - (sum of task compute times / n_workers)
    share    = overhead / wall time
The sum of task times divided by the workers is the time the run would take if the work were
split perfectly and nothing else happened. Everything above it is overhead: process or cluster
start-up, sending data and results (pickling), scheduling, waiting for the slowest worker
(imbalance) and the serial combine() step in the main process.
"""
from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict

from matplotlib.figure import Figure

from gui import charts as draw
from gui import data

RESULTS = os.path.join("experiments", "results.csv")
OUT_DIR = os.path.join("experiments", "charts")
PAGE = (11, 6)
PROBLEM_TITLES = {"kmeans": "K-Means", "montecarlo": "Monte Carlo"}


def _mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def _std(v):
    return draw._std([x for x in v if x is not None])


def load(path: str = RESULTS) -> list:
    """Runs of a results/history CSV with speedup and efficiency (gui.data does the parsing)."""
    rows = data.load_history(path)
    if not rows:
        raise SystemExit(f"no runs in {path!r}: run batch.py first")
    return rows


def _figure() -> Figure:
    return Figure(figsize=PAGE, layout="constrained")


def _of(rows, problem):
    return [r for r in rows if r["problem"] == problem]


def _scaling_rows(rows):
    """Runs that belong to a worker sweep: configurations measured with >= 3 worker counts,
    plus their sequential baseline. Leaves out the one-off runs of the chunk study."""
    counts = defaultdict(set)
    for r in rows:
        if r["mode"] != "sequential":
            counts[(r["mode"], r["size"], r["K"], r["chunk_size"], r["scheduling"])].add(r["workers"])
    keep = {k for k, w in counts.items() if len(w) >= 3}
    chunks = {(k[1], k[2], k[3]) for k in keep}
    return [r for r in rows
            if (r["mode"], r["size"], r["K"], r["chunk_size"], r["scheduling"]) in keep
            or (r["mode"] == "sequential" and (r["size"], r["K"], r["chunk_size"]) in chunks)]


def _chunk_study_rows(rows):
    """The size with the most chunk sizes; parallel runs at the most common worker count."""
    by_size = defaultdict(set)
    for r in rows:
        by_size[(r["size"], r["K"])].add(r["chunk_size"])
    size = max(by_size, key=lambda s: len(by_size[s]))
    rows = [r for r in rows if (r["size"], r["K"]) == size]
    par = [r for r in rows if r["mode"] != "sequential"]
    if par:
        w_count = defaultdict(set)
        for r in par:
            w_count[r["workers"]].add(r["chunk_size"])
        w = max(w_count, key=lambda x: len(w_count[x]))
        rows = [r for r in rows if r["mode"] == "sequential" or (r["workers"] == w and r["scheduling"] == "dynamic")]
    return rows


# --------------------------------------------------------------------------- #
# The four charts (each returns a Figure)
# --------------------------------------------------------------------------- #
def chart1_time(rows, problem) -> Figure:
    fig = _figure()
    draw.chart_time(fig, _of(rows, problem))
    fig.suptitle(PROBLEM_TITLES[problem], fontsize=12, weight="bold")
    return fig


def chart2_speedup(rows, problem) -> Figure:
    fig = _figure()
    draw.chart_speedup(fig, _scaling_rows(_of(rows, problem)))
    fig.suptitle(f"{PROBLEM_TITLES[problem]} - 2. Speedup and efficiency against the number of workers",
                 fontsize=11, weight="bold")
    return fig


def chart3_chunk(rows, problem) -> Figure:
    fig = _figure()
    draw.chart_chunk(fig, _chunk_study_rows(_of(rows, problem)))
    if fig.axes and fig.axes[0].lines:
        fig.axes[0].set_yscale("log")   # times span two orders of magnitude between chunk 100 and 50,000
        fig.axes[0].set_ylabel("total execution time (s) - log")
    fig.suptitle(PROBLEM_TITLES[problem], fontsize=12, weight="bold")
    return fig


def chart4_timeline(items, title=None) -> Figure:
    """items = [(label, [TaskEvent, ...]), ...]; failed tasks in red, retried in pink."""
    fig = Figure(figsize=(11, 2.2 + 2.0 * max(1, len(items))), layout="constrained")
    draw.chart_timeline(fig, items)
    if title:
        fig.suptitle(title, fontsize=11, weight="bold")
    return fig


def chart_overhead(rows, problem) -> Figure:
    """Overhead share of the wall time per worker count (scaling study, largest size)."""
    table = [t for t in overhead_table(_scaling_rows(_of(rows, problem))) if t["mode"] != "sequential"]
    fig = _figure()
    if not table:
        draw._message(fig, "No parallel runs.")
        return fig
    size = max(t["size"] for t in table)
    ax = fig.add_subplot(111)
    modes = [m for m in ("multicore", "dask") if any(t["mode"] == m for t in table)]
    ws = sorted({t["workers"] for t in table if t["size"] == size})
    width = 0.8 / len(modes)
    for j, m in enumerate(modes):
        pts = {t["workers"]: t for t in table if t["mode"] == m and t["size"] == size}
        xs = [i + (j - (len(modes) - 1) / 2) * width for i, w in enumerate(ws) if w in pts]
        ys = [pts[w]["share"] * 100 for w in ws if w in pts]
        ax.bar(xs, ys, width * 0.92, color=draw.MODE_COLORS[m], label=draw.MODE_LABELS[m])
        for x, y in zip(xs, ys):
            ax.annotate(f"{y:.0f}%", (x, y), ha="center", va="bottom", fontsize=8, xytext=(0, 2),
                        textcoords="offset points")
    ax.set_xticks(range(len(ws)))
    ax.set_xticklabels([str(w) for w in ws])
    ax.set_xlabel("number of workers n")
    ax.set_ylabel("overhead share of the wall time (%)")
    ax.set_ylim(0, 105)
    ax.set_title(f"{PROBLEM_TITLES[problem]} (size {size:,}) - estimated overhead = "
                 "wall time - (sum of task times / n), as a share of the wall time", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    draw._clean_axes(ax)
    return fig


def save(fig: Figure, path: str) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=150)
    return path


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
def overhead_table(rows) -> list:
    """Mean over the repetitions of the overhead estimate, per configuration."""
    groups = defaultdict(list)
    for r in rows:
        if not r["error"] and r["time"] > 0:
            groups[(r["problem"], r["size"], r["K"], r["mode"], r["workers"], r["chunk_size"],
                    r["scheduling"] if r["mode"] != "sequential" else "-")].append(r)
    out = []
    for key, g in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][3], kv[0][4], kv[0][5])):
        wall = _mean([r["time"] for r in g])
        ideal = _mean([r["compute_time"] / max(1, r["workers"]) for r in g])
        out.append({"problem": key[0], "size": key[1], "K": key[2], "mode": key[3], "workers": key[4],
                    "chunk_size": key[5], "scheduling": key[6], "runs": len(g), "time": wall,
                    "time_std": _std([r["time"] for r in g]), "compute_time": _mean([r["compute_time"] for r in g]),
                    "ideal_time": ideal, "overhead": wall - ideal, "share": (wall - ideal) / wall,
                    "speedup": _mean([r["speedup"] for r in g]), "efficiency": _mean([r["efficiency"] for r in g]),
                    "peak_ram_mb": (_mean([r["peak_ram"] for r in g]) or 0) / 1e6,
                    "iterations": _mean([r["iterations"] for r in g])})
    return out


def correctness_table(rows) -> list:
    """Same problem, size, K, chunk size and seed: do all modes give the same quality?"""
    groups = defaultdict(lambda: defaultdict(set))
    for r in rows:
        if not r["error"] and r["quality"] is not None:
            groups[(r["problem"], r["size"], r["K"], r["chunk_size"], r["seed"])][r["mode"]].add(
                (r["quality"], r["iterations"]))
    out = []
    for key, by_mode in sorted(groups.items(), key=lambda kv: tuple(x or 0 for x in kv[0])):
        if len(by_mode) < 2:
            continue
        values = {v for s in by_mode.values() for v in s}
        qs = [q for q, _ in values]
        out.append({"problem": key[0], "size": key[1], "K": key[2], "chunk_size": key[3], "seed": key[4],
                    "modes": "+".join(sorted(by_mode)), "runs": sum(len(s) for s in by_mode.values()),
                    "quality": qs[0], "max_diff": max(qs) - min(qs),
                    "iterations": "/".join(str(i) for i in sorted({i for _, i in values})),
                    "identical": len(values) == 1})
    return out


def scheduling_table(rows) -> list:
    """Static vs dynamic for the configurations measured with both."""
    t = overhead_table([r for r in rows if r["mode"] != "sequential"])
    by = defaultdict(dict)
    for x in t:
        by[(x["problem"], x["size"], x["mode"], x["workers"], x["chunk_size"])][x["scheduling"]] = x
    return [{"problem": k[0], "size": k[1], "mode": k[2], "workers": k[3], "chunk_size": k[4],
             "static": v["static"]["time"], "static_std": v["static"]["time_std"],
             "dynamic": v["dynamic"]["time"], "dynamic_std": v["dynamic"]["time_std"]}
            for k, v in sorted(by.items()) if {"static", "dynamic"} <= set(v)]


def write_table(path: str, table: list) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        if table:
            w = csv.DictWriter(f, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()} for r in table)
    return path


# --------------------------------------------------------------------------- #
# Worker timelines (chart 4 sources)
# --------------------------------------------------------------------------- #
def run_events(results_path: str, rows, **match):
    """Task events of the first run matching the given fields (e.g. mode="dask", workers=4)."""
    for r in rows:
        if not r["error"] and all(r.get(k) == v for k, v in match.items()):
            ev = data.load_events(data.events_path(results_path, r["run_id"]))
            if ev:
                return r, ev
    return None, []


def first_iteration(events):
    """K-Means runs have one round per iteration; the first round is enough to read the chart."""
    return [e for e in events if e.iteration == 0]


def make_all(results_path: str = RESULTS, out_dir: str = OUT_DIR) -> dict:
    """Every chart and table of the report from the results CSV. Returns {name: path}."""
    rows = load(results_path)
    made = {}
    for problem in sorted({r["problem"] for r in rows} & set(PROBLEM_TITLES)):
        for name, fn in (("1_time", chart1_time), ("2_speedup", chart2_speedup),
                         ("3_chunk", chart3_chunk), ("overhead", chart_overhead)):
            made[f"{problem}_{name}"] = save(fn(rows, problem), os.path.join(out_dir, f"{problem}_{name}.png"))
        # chart 4: the same configuration in both parallel modes
        par = [r for r in _scaling_rows(_of(rows, problem)) if r["mode"] != "sequential"]
        if par:
            size = max(r["size"] for r in par)
            w = 4 if any(r["workers"] == 4 for r in par) else max(r["workers"] for r in par)
            items = []
            for mode in ("multicore", "dask"):
                r, ev = run_events(results_path, par, problem=problem, mode=mode, size=size, workers=w)
                if ev:
                    if problem == "kmeans":
                        ev = first_iteration(ev)
                    items.append((f"{draw.MODE_LABELS[mode]}, {w} workers, n={size:,}"
                                  + (" (iteration 1)" if problem == "kmeans" else ""), ev))
            made[f"{problem}_4_timeline"] = save(
                chart4_timeline(items, f"{PROBLEM_TITLES[problem]} - worker timeline"),
                os.path.join(out_dir, f"{problem}_4_timeline.png"))

    # chart 4 for load balancing (Role 6): before / after on the skewed workload
    lb = os.path.join(os.path.dirname(os.path.abspath(results_path)), "load_balance")
    pairs = [("before_static", "BEFORE: static round-robin, natural order"),
             ("after_lpt", "AFTER: largest chunks first + dynamic (LPT)")]
    items = [(t, data.load_events(os.path.join(lb, f"timeline_{c}_rep0.csv"))) for c, t in pairs]
    if all(ev for _, ev in items):
        made["balance_4_timeline"] = save(chart4_timeline(items, "Load balancing on the skewed workload (Dask, 4 workers)"),
                                          os.path.join(out_dir, "balance_4_timeline.png"))

    # chart 4 for the fault scenario (Role 6): failed tasks in red, retried in pink
    fd = os.path.join(os.path.dirname(os.path.abspath(results_path)), "fault_demo")
    hist = data.load_history(os.path.join(fd, "history.csv"))
    if hist:
        # prefer a K-Means run (few large tasks per round) and zoom on the rounds around the kill
        r = ([h for h in hist if h["problem"] == "kmeans" and not h["error"]] or hist)[-1]
        ev = data.load_events(data.events_path(os.path.join(fd, "history.csv"), r["run_id"]))
        bad = sorted({e.iteration for e in ev if e.status != "done"})
        if bad:
            ev = [e for e in ev if bad[0] - 1 <= e.iteration <= bad[-1] + 1]
        if ev:
            span = f", iterations {bad[0]}-{bad[-1] + 2}" if bad else ""
            items = [(f"Dask, {r['workers']} workers, {PROBLEM_TITLES.get(r['problem'], r['problem'])} "
                      f"n={r['size']:,}{span}", ev)]
            made["fault_4_timeline"] = save(chart4_timeline(items, "Fault tolerance - worker timeline"),
                                            os.path.join(out_dir, "fault_4_timeline.png"))

    made["summary"] = write_table(os.path.join(out_dir, "summary.csv"), overhead_table(rows))
    made["correctness"] = write_table(os.path.join(out_dir, "correctness.csv"), correctness_table(rows))
    made["scheduling"] = write_table(os.path.join(out_dir, "scheduling.csv"), scheduling_table(rows))
    return made


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--results", default=RESULTS)
    ap.add_argument("--out", default=OUT_DIR)
    a = ap.parse_args(argv)
    for name, path in make_all(a.results, a.out).items():
        print(f"{name:22s} {path}")


if __name__ == "__main__":
    main()

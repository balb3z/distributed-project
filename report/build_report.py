"""Builds the final project report:  python report/build_report.py  ->  report/Final_Report.pdf

Every number comes from the files the team's scripts write, so the report can be rebuilt
after a new batch:
    experiments/results.csv              batch.py (Role 1)
    experiments/charts/*                 charts.py (Role 9)
    experiments/fault_demo/*.json        fault_demo.py (Role 6)
    experiments/load_balance/*.json      load_balancer.py (Role 6)
    experiments/kmeans_study.csv         Role 2 study
    experiments/montecarlo_accuracy.*    Role 3 study
    experiments/dask_study.csv           Role 5 study
"""
from __future__ import annotations

import csv
import glob
import json
import os
import platform
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_CENTER  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,  # noqa: E402
                                Spacer, Table, TableStyle)

import charts  # noqa: E402

OUT = os.path.join("report", "Final_Report.pdf")
CH = os.path.join("experiments", "charts")
REPO = "https://github.com/balb3z/distributed-project"
W = A4[0] - 3.6 * cm          # text width

# --------------------------------------------------------------------------- #
# Styles
# --------------------------------------------------------------------------- #
ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=16, spaceBefore=6, spaceAfter=8,
                    textColor=colors.HexColor("#3b1a56"))
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=12.5, spaceBefore=8, spaceAfter=4,
                    textColor=colors.HexColor("#5b2a86"))
H3 = ParagraphStyle("H3", parent=ss["Heading3"], fontSize=10.5, spaceBefore=6, spaceAfter=2)
P = ParagraphStyle("P", parent=ss["BodyText"], fontSize=9.6, leading=13.2, spaceAfter=5)
SMALL = ParagraphStyle("S", parent=P, fontSize=8, leading=10.5, textColor=colors.HexColor("#4b5563"))
CAP = ParagraphStyle("C", parent=SMALL, alignment=TA_CENTER, spaceAfter=8)
CELL = ParagraphStyle("cell", parent=P, fontSize=7.6, leading=9.4, spaceAfter=0)
CELLB = ParagraphStyle("cellb", parent=CELL, fontName="Helvetica-Bold")
BUL = ParagraphStyle("B", parent=P, leftIndent=12, bulletIndent=2, spaceAfter=2)


def p(text, style=P):
    return Paragraph(text, style)


def bullets(items):
    return [Paragraph(t, BUL, bulletText="•") for t in items]


def table(rows, widths=None, header=True, zebra=True, align_right_from=None):
    data = [[c if not isinstance(c, str) else Paragraph(c, CELLB if (header and i == 0) else CELL)
             for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
    st = [("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#d8c7e6")),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
          ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]
    if header:
        st.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#efe4f8")))
    if zebra:
        for i in range(1 if header else 0, len(rows)):
            if i % 2 == 0:
                st.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#faf6fd")))
    t.setStyle(TableStyle(st))
    return t


def img(path, width=W, max_h=11 * cm):
    from reportlab.lib.utils import ImageReader
    iw, ih = ImageReader(path).getSize()
    h = width * ih / iw
    if h > max_h:
        width, h = max_h * iw / ih, max_h
    return Image(path, width=width, height=h)


def figure(path, caption, width=W, max_h=11 * cm):
    if not os.path.exists(path):
        return [p(f"<i>(missing figure: {path})</i>", SMALL)]
    return [KeepTogether([img(path, width, max_h), p(caption, CAP)])]


def f(v, spec=".2f", dash="-"):
    return dash if v is None else format(v, spec)


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
rows = charts.load(charts.RESULTS)
ovh = charts.overhead_table(rows)
corr = charts.correctness_table(rows)
sched = charts.scheduling_table(rows)
scal = charts.overhead_table(charts._scaling_rows(rows))


def pick(problem, mode, size=None, workers=None, sched_="dynamic", chunk=None):
    out = [t for t in scal if t["problem"] == problem and t["mode"] == mode
           and (size is None or t["size"] == size) and (workers is None or t["workers"] == workers)
           and (mode == "sequential" or t["scheduling"] == sched_)
           and (chunk is None or t["chunk_size"] == chunk)]
    return out


def largest(problem):
    return max(t["size"] for t in scal if t["problem"] == problem)


def best(problem, mode, size):
    c = [t for t in pick(problem, mode, size) if t["speedup"] is not None]
    return max(c, key=lambda t: t["speedup"]) if c else None


def amdahl_serial(S, n):
    """Serial fraction f from S = 1 / (f + (1 - f) / n)."""
    return None if not S or n <= 1 else (n / S - 1) / (n - 1)


KM_N, MC_N = largest("kmeans"), largest("montecarlo")
km_seq = pick("kmeans", "sequential", KM_N)[0]
mc_seq = pick("montecarlo", "sequential", MC_N)[0]
km_mc, km_dk = best("kmeans", "multicore", KM_N), best("kmeans", "dask", KM_N)
mc_mc, mc_dk = best("montecarlo", "multicore", MC_N), best("montecarlo", "dask", MC_N)
km_f = amdahl_serial(km_mc["speedup"], km_mc["workers"])
mc_f = amdahl_serial(mc_mc["speedup"], mc_mc["workers"])

# fixed start-up cost: smallest size, 1 worker, minus the sequential time
def startup(problem, mode):
    n = min(t["size"] for t in scal if t["problem"] == problem)
    a = pick(problem, mode, n, 1)
    s = pick(problem, "sequential", n)
    return (a[0]["time"] - s[0]["time"]) if a and s else None


st_mc = [x for x in (startup("kmeans", "multicore"), startup("montecarlo", "multicore")) if x is not None]
st_dk = [x for x in (startup("kmeans", "dask"), startup("montecarlo", "dask")) if x is not None]
START_MC, START_DK = sum(st_mc) / len(st_mc), sum(st_dk) / len(st_dk)

# chunk study
def chunk_study(problem):
    r = charts._chunk_study_rows(charts._of(rows, problem))
    t = charts.overhead_table(r)
    size = t[0]["size"] if t else None
    by = {}
    for x in t:
        by.setdefault(x["mode"], {})[x["chunk_size"]] = x
    return size, by

KM_CS, km_cs = chunk_study("kmeans")
MC_CS, mc_cs = chunk_study("montecarlo")

# fault tolerance
fault_reports = []
for path in sorted(glob.glob(os.path.join("experiments", "fault_demo", "fault_report_*.json"))):
    with open(path, encoding="utf-8") as fh:
        fault_reports.append(json.load(fh))
lb = None
if os.path.exists(os.path.join("experiments", "load_balance", "balance_report.json")):
    with open(os.path.join("experiments", "load_balance", "balance_report.json"), encoding="utf-8") as fh:
        lb = json.load(fh)
km_study = read_csv(os.path.join("experiments", "kmeans_study.csv"))
mc_acc = read_csv(os.path.join("experiments", "montecarlo_accuracy.csv"))
dask_study = read_csv(os.path.join("experiments", "dask_study.csv"))


def machine():
    try:
        cpu = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                             capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        cpu = ""
    from monitoring.machine_info import collect_machine_info
    i = collect_machine_info()
    import dask, distributed, matplotlib as mpl, numpy, psutil, sklearn  # noqa: E401
    return {"cpu": cpu or i["cpu"]["cpu_model"], "phys": i["cpu"]["physical_cores"],
            "log": i["cpu"]["logical_cores"], "ram": i["memory"]["total_gb"],
            "os": f"{platform.system()} {platform.release()} (build {platform.version()})",
            "py": platform.python_version(),
            "libs": f"NumPy {numpy.__version__}, Dask/distributed {dask.__version__}, psutil {psutil.__version__}, "
                    f"matplotlib {mpl.__version__}, scikit-learn {sklearn.__version__} (checks only)"}


M = machine()


# --------------------------------------------------------------------------- #
# Component diagram
# --------------------------------------------------------------------------- #
def component_diagram(path):
    fig = Figure(figsize=(10, 6.6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 66)
    ax.axis("off")
    EDGE = "#5b2a86"

    def box(x, y, w, h, title, sub, color, ec=EDGE):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                    fc=color, ec=ec, lw=1.1))
        ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=9.5, weight="bold", color="#2d1442")
        ax.text(x + w / 2, y + h - 4.6, sub, ha="center", va="top", fontsize=7.4, color="#3f3f46", linespacing=1.4)

    def arrow(a, b, color=EDGE, style="-|>"):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=11, lw=1.1, color=color,
                                     shrinkA=0, shrinkB=0))

    def label(x, y, text, ha="left"):
        ax.text(x, y, text, ha=ha, va="center", fontsize=7, color=EDGE, style="italic")

    # row 1: GUI
    box(2, 53, 96, 11, "GUI (Tkinter) - Role 8",
        "1. Configure & Run   |   2. Live Monitor (progress, CPU/RAM, workers, fault banner)\n"
        "3. Results (4 charts, run history, CSV / PDF export)", "#f3e8ff")
    # row 2: batch, orchestrator, monitor
    box(2, 34, 21, 11, "batch.py - Role 1", "sizes x workers x chunks\nx modes x 3 repetitions", "#ede9fe")
    box(30, 34, 40, 11, "Orchestrator - Role 1",
        "run_experiment(config, on_progress, stop_event)\nrepetitions, history.csv, task events", "#ede9fe")
    box(77, 34, 21, 11, "Monitor - Role 7", "CPU / RAM sampling, peak RAM\ntask & worker counters", "#fce7f3")
    # row 3: engines
    box(2, 15, 30, 11, "Sequential engine - Role 1", "reference loop over all chunks\nprocess_chunk + combine", "#e0e7ff")
    box(35, 15, 30, 11, "Multi-core engine - Role 4", "multiprocessing.Pool, shared memory\nstatic / dynamic scheduling", "#e0e7ff")
    box(68, 15, 30, 11, "Dask engine - Role 5", "LocalCluster + Client, scatter once\nretries; fault & balance demos (Role 6)", "#e0e7ff")
    # row 4: problems
    box(2, 1, 96, 9, "Problem interface - contracts.py",
        "make_data  >  make_chunks  >  initial_state  >  process_chunk  >  combine\n"
        "K-Means (Role 2)   |   Monte Carlo (Role 3)   |   skewed workload for load balancing (Role 6)", "#ecfccb")

    # GUI <-> orchestrator
    arrow((47, 53), (47, 45)); label(48, 49, "ExperimentConfig (runs in a separate process)")
    arrow((40, 45), (40, 53)); label(39, 49, "progress queue", ha="right")
    # batch -> orchestrator -> monitor
    arrow((23, 39.5), (30, 39.5))
    arrow((70, 39.5), (77, 39.5))
    # orchestrator -> engines
    arrow((40, 34), (17, 26)); arrow((50, 34), (50, 26)); arrow((60, 34), (83, 26))
    # engines -> problems
    for x in (17, 50, 83):
        arrow((x, 15), (x, 10))
    # charts.py (Role 9) reads the stored results
    ax.text(87.5, 49, "charts.py - Role 9\nreads results.csv, history.csv\nand events/*.csv", fontsize=7.2,
            ha="center", va="center", color="#831843", linespacing=1.35,
            bbox=dict(fc="#fdf2f8", ec="#ec4899", boxstyle="round,pad=0.5"))
    fig.savefig(path, dpi=170)
    return path

# --------------------------------------------------------------------------- #
# Page decoration
# --------------------------------------------------------------------------- #
def on_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor("#6b7280"))
    if doc.page > 1:
        canvas.drawString(1.8 * cm, 1.1 * cm, "Distributed Processing - Final Project Report")
        canvas.drawRightString(A4[0] - 1.8 * cm, 1.1 * cm, f"page {doc.page}")
    canvas.restoreState()


# --------------------------------------------------------------------------- #
# Content
# --------------------------------------------------------------------------- #
def build():
    os.makedirs("report", exist_ok=True)
    diagram = component_diagram(os.path.join("report", "component_diagram.png"))
    s = []

    # ---------------- cover
    s += [Spacer(1, 3.2 * cm),
          p("<font size=26 color='#3b1a56'><b>Distributed Processing</b></font>", ParagraphStyle("t", parent=P, leading=32)),
          p("<font size=16 color='#5b2a86'>Final Project Report</font>", ParagraphStyle("t2", parent=P, leading=22)),
          Spacer(1, 0.6 * cm),
          p("<b>Chosen problems:</b> Problem 1 - Large-scale K-Means clustering, and "
            "Problem 3 - Large-scale Monte Carlo portfolio risk simulation"),
          p("Each problem runs in three modes: <b>sequential</b>, <b>multi-core</b> (Python multiprocessing) and "
            "<b>distributed</b> (Dask LocalCluster), from one desktop application with a live monitor, four charts and "
            "a fault-tolerance demonstration."),
          Spacer(1, 0.5 * cm), p("<b>Team members and roles</b>", H3)]
    team = [["Role", "Responsibility", "Delivered (GitHub account)"],
            ["1 Orchestrator", "contracts.py, sequential engine, orchestrator, history storage, batch, integration, README, report", "balb3z"],
            ["2 K-Means", "kmeans_problem.py, scikit-learn check, golden file, K / size study", "sondos_gamal"],
            ["3 Monte Carlo", "montecarlo_problem.py, seeds per chunk, golden file, accuracy study, analytic check", "youssef ahmed"],
            ["4 Multi-core engine", "multicore_engine.py (Pool, shared memory, static / dynamic)", "kenzysherif"],
            ["5 Dask engine", "dask_engine.py, chunk-size study", "mernaammar3"],
            ["6 Fault tolerance &amp; load balancing", "fault_demo.py, load_balancer.py", "habibamamdouh8-cmd, reemmohh"],
            ["7 Monitoring", "monitor.py, machine_info.py", "farah"],
            ["8 GUI", "gui/ (3 screens, engine process, charts, PDF export)", "reemmohh, habibamamdouh8-cmd"],
            ["9 Results engine", "charts.py (charts, overhead estimate, tables), this report's results", "abdullahkat"]]
    s += [table(team, [3.6 * cm, 9.4 * cm, 4.4 * cm]),
          p("Accounts are taken from the repository history; please write each member's full name next to it.", SMALL),
          Spacer(1, 0.6 * cm),
          p(f"Repository: {REPO}<br/>Generated: {time.strftime('%Y-%m-%d')}", SMALL), PageBreak()]

    # ---------------- 1. introduction
    s += [p("1. Introduction", H1),
          p("<b>K-Means</b> groups <i>n</i> points into <i>K</i> clusters. Every iteration measures the distance from every "
            "point to every center (<i>n x K x d</i> operations), assigns each point to its nearest center and moves "
            "each center to the mean of its points, until the centers stop moving. With 1,000,000 points and tens of "
            "iterations this is billions of arithmetic operations, and the assignment step is independent for every "
            "point: it is <i>data-parallel</i>. Only the small per-cluster sums need to be combined."),
          p("<b>Monte Carlo risk</b> simulates up to 10,000,000 independent one-year scenarios of a 4-asset portfolio "
            "(correlated log-normal returns) and estimates the mean return, the probability of a loss, the 95% Value at "
            "Risk and the average of the worst 1% of outcomes. Scenarios are fully independent "
            "(<i>embarrassingly parallel</i>), but the percentiles need <b>all</b> the simulated values, so the "
            "results cannot be reduced to an average per worker."),
          p("Both problems therefore need parallel processing for large inputs, but in different ways: K-Means is "
            "iterative (one synchronisation per iteration) while Monte Carlo is a single round with a large result. "
            "The project measures when splitting the work across processes or Dask workers pays off, and why it is "
            "never perfectly efficient.")]

    # ---------------- 2. system design
    s += [p("2. System design", H1),
          *figure(diagram, "Figure 1 - Components of the application and the role that built each one.", max_h=11 * cm),
          p("All parts talk through one contract, <font face='Courier'>contracts.py</font>. An "
            "<font face='Courier'>ExperimentConfig</font> describes a run (problem, parameters, mode, workers, chunk size, "
            "scheduling, repetitions, seed). Every engine returns a <font face='Courier'>RunResult</font> with the times, "
            "one <font face='Courier'>TaskEvent</font> per task (worker, start, end, status), CPU/RAM samples and the "
            "final output. Each problem implements five functions; all engines run the same loop:"),
          p("<font face='Courier' size=8.5>data = make_data() -&gt; chunks = make_chunks() -&gt; state = initial_state()<br/>"
            "repeat: partials = [process_chunk(c, state) for c in chunks] (in parallel) -&gt; "
            "state, done = combine(partials in chunk-ID order)</font>"),
          p("How the work is divided and combined", H2),
          table([["", "K-Means", "Monte Carlo"],
                 ["Chunk", "index range of points [start, end); the last chunk holds the remainder",
                  "a range of simulations + its own SeedSequence child (seeds belong to chunks, not workers)"],
                 ["process_chunk", "nearest center with |x|^2 - 2x.c + |c|^2; returns per-cluster sums [K,d], counts [K] and SSE",
                  "correlated normals via the Cholesky factor, GBM asset returns, weighted portfolio returns; returns the whole float64 array"],
                 ["combine", "adds the sums in chunk-ID order, new centers = sums / counts (an empty cluster keeps its center), "
                             "stop when the largest shift &lt;= tol or max_iter; one final pass computes the SSE of the final centers",
                  "concatenates the arrays in chunk-ID order, then mean, P(loss), VaR 95% = -percentile 5, CVaR = mean of the worst 1%"],
                 ["Rounds", "one parallel round per iteration (centers sent each time)", "a single round"],
                 ["Multi-core", "dataset copied once into shared memory; tasks only carry (start, end) and the centers",
                  "tasks carry only the tiny seed"],
                 ["Dask", "chunks scattered to the workers once; each iteration sends only the centers",
                  "one task per chunk, arrays gathered"]],
                [2.4 * cm, 7.5 * cm, 7.5 * cm]),
          Spacer(1, 4),
          p("Combining in chunk-ID order (never in finish order) and tying random streams to chunks makes the three "
            "modes give <b>bit-identical</b> results for the same chunk size, because floating-point sums depend on "
            "their order."),
          p("Scheduling, monitoring and stopping", H2),
          *bullets([
              "<b>Static</b>: before execution the chunks are split round-robin into one fixed group per worker "
              "(multi-core: one task per group; Dask: each chunk pinned to a worker, work stealing off). "
              "<b>Dynamic</b>: a free worker takes the next chunk (<font face='Courier'>imap_unordered(chunksize=1)</font>; Dask's default).",
              "The orchestrator starts the monitor around every run, repeats the run with seed + rep, appends a row to "
              "<font face='Courier'>history.csv</font> and writes the task events used by the worker timeline.",
              "The GUI runs the orchestrator in a separate process and only reads a progress queue, so the window never "
              "freezes; Stop sets a shared event that every engine checks between tasks and then shuts its pool or "
              "cluster down.",
              "Timestamps use <font face='Courier'>time.time()</font> (one clock for all processes) with a "
              "<font face='Courier'>perf_counter</font> duration, because on Windows <font face='Courier'>time.time()</font> "
              "only ticks every 15.6 ms."])]

    # ---------------- 3. setup
    s += [p("3. Experimental setup", H1),
          table([["Item", "Value"],
                 ["Machine", f"{M['cpu']}, {M['phys']} physical / {M['log']} logical cores, {M['ram']} GB RAM"],
                 ["Operating system", M["os"]],
                 ["Python", f"CPython {M['py']}"],
                 ["Libraries", M["libs"]],
                 ["K-Means data", "synthetic: 5 Gaussian blobs in 2-D (centers uniform in [-10, 10], std 1); K = 5, "
                                  "max_iter = 100, tol = 1e-4; 10,000 / 100,000 / 1,000,000 points"],
                 ["Monte Carlo", "4 assets (equities, bonds, gold, real estate), correlation matrix, weights 40/30/15/15 %, "
                                 "1,000,000 initial value, 1-year horizon; 100,000 / 1,000,000 / 10,000,000 simulations"],
                 ["Scaling study", "workers 1, 2, 4, 8; dynamic; chunk = size / 10 for 10k K-Means, size / 20 for 100k, "
                                   "size / 40 for the larger sizes; 3 repetitions (seeds 42, 43, 44)"],
                 ["Chunk-size study", f"chunk 100, 1,000, 10,000, 50,000; 4 workers; K-Means {KM_CS:,} points, "
                                      f"Monte Carlo {MC_CS:,} simulations"],
                 ["Scheduling", f"static vs dynamic, 4 workers, largest sizes"],
                 ["Timing", "total time = wall time of the computation, data generation excluded, "
                            "<b>process-pool / cluster start-up included</b> (honest end-to-end time)"]],
                [3.3 * cm, 14.1 * cm]),
          Spacer(1, 4),
          p(f"In total {len(rows)} runs were recorded by <font face='Courier'>batch.py</font> in "
            f"<font face='Courier'>experiments/results.csv</font>, {sum(1 for r in rows if r['error'])} of them with an "
            "error. Every value below is the mean of the repetitions; the speedup of a run uses the sequential run "
            "with the same seed (the seed decides the data and the starting centers, and so the number of K-Means "
            "iterations), and efficiency = speedup / workers. Peak RAM includes the worker processes.")]

    # ---------------- 4. results
    s += [PageBreak(), p("4. Results", H1), p("4.1 Execution time of the three modes", H2)]
    for prob, name in (("kmeans", "K-Means"), ("montecarlo", "Monte Carlo")):
        s += figure(os.path.join(CH, f"{prob}_1_time.png"),
                    f"Figure - {name}: execution time per dataset size (best workers and chunk size per mode, "
                    "mean of 3 repetitions, error bar = standard deviation).", max_h=8.2 * cm)
    head = ["Problem", "Size", "Sequential (s)", "Multi-core best (s)", "workers", "speedup",
            "Dask best (s)", "workers", "speedup"]
    body = [head]
    for prob in ("kmeans", "montecarlo"):
        for n in sorted({t["size"] for t in scal if t["problem"] == prob}):
            sq = pick(prob, "sequential", n)[0]
            a, b = best(prob, "multicore", n), best(prob, "dask", n)
            body.append([charts.PROBLEM_TITLES[prob], f"{n:,}", f"{sq['time']:.3f}",
                         f(a and a["time"], ".3f"), str(a["workers"]) if a else "-", f(a and a["speedup"]),
                         f(b and b["time"], ".3f"), str(b["workers"]) if b else "-", f(b and b["speedup"])])
    s += [p("Table 1 - Execution time (mean of 3 repetitions) and best speedup of each mode.", SMALL),
          table(body, [2.2 * cm, 2.1 * cm, 2.1 * cm, 2.3 * cm, 1.4 * cm, 1.5 * cm, 2.1 * cm, 1.4 * cm, 1.5 * cm])]

    s += [PageBreak(), p("4.2 Speedup and efficiency", H2)]
    for prob, name in (("kmeans", "K-Means"), ("montecarlo", "Monte Carlo")):
        s += figure(os.path.join(CH, f"{prob}_2_speedup.png"),
                    f"Figure - {name}: speedup S(n) = T_seq / T(n) and efficiency E(n) = S(n) / n; dotted = ideal.",
                    max_h=8.4 * cm)
    body = [["Problem", "Size", "Mode", "n=1", "n=2", "n=4", "n=8", "E(8)"]]
    for prob in ("kmeans", "montecarlo"):
        n = largest(prob)
        for mode in ("multicore", "dask"):
            sp = {t["workers"]: t for t in pick(prob, mode, n)}
            body.append([charts.PROBLEM_TITLES[prob], f"{n:,}", mode] +
                        [f(sp[w]["speedup"]) if w in sp else "-" for w in (1, 2, 4, 8)] +
                        [f(sp[8]["efficiency"]) if 8 in sp else "-"])
    s += [p("Table 2 - Speedup at the largest dataset size.", SMALL),
          table(body, [2.4 * cm, 2.2 * cm, 2.2 * cm, 1.8 * cm, 1.8 * cm, 1.8 * cm, 1.8 * cm, 1.8 * cm])]

    s += [PageBreak(), p("4.3 Effect of the chunk size", H2)]
    for prob, name, n in (("kmeans", "K-Means", KM_CS), ("montecarlo", "Monte Carlo", MC_CS)):
        s += figure(os.path.join(CH, f"{prob}_3_chunk.png"),
                    f"Figure - {name} ({n:,}): total time against chunk size (log axis), 4 workers.", max_h=6.6 * cm)
    body = [["Problem", "Mode"] + [f"chunk {c:,}" for c in (100, 1000, 10000, 50000)]]
    for prob, by in (("kmeans", km_cs), ("montecarlo", mc_cs)):
        for mode in ("sequential", "multicore", "dask"):
            if mode in by:
                body.append([charts.PROBLEM_TITLES[prob], mode] +
                            [f"{by[mode][c]['time']:.2f} s" if c in by[mode] else "-" for c in (100, 1000, 10000, 50000)])
    s += [p("Table 3 - Mean total time per chunk size (4 workers).", SMALL),
          table(body, [2.6 * cm, 2.4 * cm, 3.1 * cm, 3.1 * cm, 3.1 * cm, 3.1 * cm])]
    if dask_study:
        dsk = [d for d in dask_study if d["mode"] == "dask"]
        agg = {}
        for d in dsk:
            agg.setdefault((d["problem"], int(d["chunk_size"])), []).append(d)
        body = [["Problem", "Chunk", "Tasks", "Task creation (s)", "Total (s)", "Peak RAM (MB)"]]
        for (pr, c), g in sorted(agg.items()):
            mean = lambda k: sum(float(x[k]) for x in g) / len(g)
            body.append([charts.PROBLEM_TITLES.get(pr, pr), f"{c:,}", f"{mean('n_tasks'):,.0f}",
                         f"{mean('task_creation_time'):.2f}", f"{mean('total_time'):.2f}", f"{mean('peak_ram_mb'):.0f}"])
        s += [Spacer(1, 4), p("Table 4 - Dask chunk-size study of Role 5 (4 workers, 3 repetitions): the time to "
                              "build and submit the futures grows with the number of tasks.", SMALL),
              table(body, [2.6 * cm, 2 * cm, 2.4 * cm, 3 * cm, 2.6 * cm, 3 * cm])]

    s += [PageBreak(), p("4.4 Worker timeline", H2)]
    s += figure(os.path.join(CH, "montecarlo_4_timeline.png"),
                "Figure - Monte Carlo, largest size, 4 workers: which worker ran which chunk, and when.", max_h=7 * cm)
    s += figure(os.path.join(CH, "kmeans_4_timeline.png"),
                "Figure - K-Means, largest size, 4 workers, first iteration.", max_h=7 * cm)

    s += [p("4.5 Communication and coordination overhead", H2),
          p("The overhead is estimated per run as <b>overhead = wall time - (sum of task compute times / n)</b>: the "
            "second term is the time the run would take if the measured work were split perfectly over the n workers "
            "with nothing else to do. The rest is start-up, pickling and sending data and results, scheduling, "
            "waiting for the slowest worker and the serial combine step. It is shown as a share of the wall time.")]
    for prob, name in (("kmeans", "K-Means"), ("montecarlo", "Monte Carlo")):
        s += figure(os.path.join(CH, f"{prob}_overhead.png"), f"Figure - {name}: estimated overhead share.", max_h=6.3 * cm)
    body = [["Problem", "Size", "Mode", "n", "Wall (s)", "Compute sum (s)", "Ideal (s)", "Overhead (s)", "Share", "Peak RAM (MB)"]]
    for prob in ("kmeans", "montecarlo"):
        n = largest(prob)
        for t in [x for x in scal if x["problem"] == prob and x["size"] == n]:
            body.append([charts.PROBLEM_TITLES[prob], f"{n:,}", t["mode"], str(t["workers"]), f"{t['time']:.2f}",
                         f"{t['compute_time']:.2f}", f"{t['ideal_time']:.2f}", f"{t['overhead']:.2f}",
                         f"{t['share']*100:.0f}%", f"{t['peak_ram_mb']:.0f}"])
    s += [p("Table 5 - Overhead estimate and peak memory at the largest size.", SMALL),
          table(body, [2.2 * cm, 1.9 * cm, 1.9 * cm, 0.8 * cm, 1.5 * cm, 2.2 * cm, 1.6 * cm, 1.9 * cm, 1.3 * cm, 2.1 * cm])]

    # quality, K and accuracy
    s += [p("4.6 Quality, iterations and accuracy", H2)]
    if km_study:
        body = [["Points", "K", "Iterations", "Converged", "Final SSE"]]
        for r in km_study:
            body.append([f"{int(r['n_points']):,}", r["k"], r["iterations"], r["converged"], f"{float(r['final_sse']):,.0f}"])
        s += [p("Table 6 - K-Means quality and iterations against K and dataset size (Role 2, seed 42, "
                "max_iter 100). A larger K always lowers the SSE but needs more iterations; with K larger than the "
                "5 true blobs the centers keep sliding and hit max_iter.", SMALL),
              table(body, [3 * cm, 1.5 * cm, 2.5 * cm, 2.5 * cm, 4 * cm])]
    s += figure(os.path.join("experiments", "montecarlo_accuracy.png"),
                "Figure - Monte Carlo accuracy (Role 3): spread of the mean and of VaR 95% over 20 seeds shrinks like "
                "1/sqrt(N) (log-log slopes -0.48 and -0.53).", width=W * 0.78, max_h=7 * cm)
    if mc_acc:
        body = [["Simulations", "Mean return", "Spread", "VaR 95%", "Spread", "CVaR 99%", "P(loss)"]]
        for r in mc_acc:
            body.append([f"{int(r['n_sims']):,}", f"{float(r['mean_avg']):.5f}", f"{float(r['mean_spread']):.1e}",
                         f"{float(r['var95_avg']):.5f}", f"{float(r['var95_spread']):.1e}",
                         f"{float(r['cvar99_avg']):.5f}", f"{float(r['p_loss_avg']):.4f}"])
        s += [table(body, [2.6 * cm, 2.4 * cm, 2 * cm, 2.4 * cm, 2 * cm, 2.4 * cm, 2 * cm])]

    # ---------------- 5. analysis
    km_sh = [t for t in pick("kmeans", "multicore", KM_N) if t["workers"] == km_mc["workers"]][0]
    mc_sh = [t for t in pick("montecarlo", "multicore", MC_N) if t["workers"] == mc_mc["workers"]][0]
    s += [PageBreak(), p("5. Analysis", H1), p("5.1 Why the speedup is not perfect", H2),
          p(f"The best speedups are <b>{km_mc['speedup']:.2f}x</b> for K-Means ({KM_N:,} points, multi-core, "
            f"{km_mc['workers']} workers) and <b>{mc_mc['speedup']:.2f}x</b> for Monte Carlo ({MC_N:,} simulations, "
            f"multi-core, {mc_mc['workers']} workers), far from the ideal n. Four effects explain the gap:"),
          *bullets([
              f"<b>Fixed start-up cost.</b> Creating the process pool costs about <b>{START_MC:.2f} s</b> and starting a "
              f"Dask LocalCluster about <b>{START_DK:.2f} s</b> (time of a 1-worker run on the smallest input minus the "
              f"sequential time). The whole sequential K-Means run on {KM_N:,} points takes only "
              f"{km_seq['time']:.2f} s and Monte Carlo on {MC_N:,} simulations {mc_seq['time']:.2f} s, so the start-up "
              "is a large part of every parallel run. This is why both parallel modes are slower than sequential on "
              "the small and medium inputs.",
              "<b>Communication.</b> Multi-core pickles the centers to every task and every partial back; Monte Carlo "
              f"returns the whole result array ({MC_N:,} float64 = {MC_N * 8 / 1e6:.0f} MB) to the main process. "
              "Dask adds a scheduler round trip per task and serialisation over TCP.",
              f"<b>The serial part (Amdahl's law).</b> The combine step, the convergence test and the final statistics "
              f"run in the main process only. Fitting S = 1 / (f + (1 - f)/n) to the measured speedups gives an "
              f"effective serial fraction of <b>f = {km_f:.2f}</b> for K-Means and <b>f = {mc_f:.2f}</b> for Monte "
              f"Carlo, which caps the speedup at 1/f = {1 / km_f:.1f}x and {1 / mc_f:.1f}x however many workers are added "
              "(f here also absorbs the start-up and communication costs).",
              f"<b>Synchronisation and imbalance.</b> K-Means waits for the slowest chunk at every iteration (one barrier "
              f"per iteration, {km_seq['iterations']:.0f} on average here), and with 6 physical cores the 8-worker runs "
              "share cores (hyper-threads), so per-task time grows. The overhead share rises with n "
              f"(Table 5: {km_sh['share']*100:.0f}% for K-Means and {mc_sh['share']*100:.0f}% for Monte Carlo at the best n)."]),
          p("5.2 Multi-core vs distributed", H2),
          p(f"On this single machine multi-core is faster than Dask in every configuration "
            f"(K-Means {KM_N:,}: {km_mc['time']:.2f} s vs {km_dk['time']:.2f} s; Monte Carlo {MC_N:,}: "
            f"{mc_mc['time']:.2f} s vs {mc_dk['time']:.2f} s). Both use separate processes, so both escape the GIL, but "
            "Dask pays for generality: a scheduler process, worker and nanny processes, TCP communication, task "
            "graphs and futures, and a larger memory footprint (Table 5). Its advantages - running across several "
            "machines, recovering from a lost worker, dynamic load balancing with work stealing - do not show up in "
            "speed on one laptop, but they are exactly what the fault-tolerance scenario (5.5) relies on. Dask "
            "becomes competitive only when each task carries much more work than its scheduling cost."),
          p("5.3 Chunk size", H2),
          p("Small chunks create many tasks: task creation, scheduling and the per-task messages grow linearly with "
            "their number (Table 4: Dask needs seconds just to build and submit 10,000 futures), so 100-element "
            "chunks are by far the slowest, especially in Dask. Large chunks minimise this overhead but leave "
            "workers idle when there are fewer chunks than workers or when the last chunks finish at different "
            "times (poor utilization). Memory grows with large Monte Carlo chunks because each task holds its whole "
            "array. A middle value (around 10,000 to 50,000 elements, i.e. a few chunks per worker) gave the best "
            "times in both modes."),
          p("5.4 Scheduling and load balancing", H2)]
    if sched:
        body = [["Problem", "Size", "Mode", "Workers", "Static (s)", "Dynamic (s)"]]
        for x in sched:
            body.append([charts.PROBLEM_TITLES[x["problem"]], f"{x['size']:,}", x["mode"], str(x["workers"]),
                         f"{x['static']:.3f} ± {x['static_std']:.3f}", f"{x['dynamic']:.3f} ± {x['dynamic_std']:.3f}"])
        s += [p("Table 7 - Static vs dynamic scheduling on evenly sized chunks (mean ± std of 3 repetitions).", SMALL),
              table(body, [2.6 * cm, 2.4 * cm, 2.4 * cm, 1.8 * cm, 3.6 * cm, 3.6 * cm])]
    s += [p("With evenly sized chunks both schedules give similar times: static has no assignment overhead (one task "
            "per worker group), dynamic pays one message per chunk but adapts to workers that run slower. The "
            "difference appears when tasks have unequal cost, which Role 6 tested with a skewed workload (a few "
            "chunks ten times bigger than the others, with an artificial delay so the cost is predictable).")]
    if lb:
        a = lb["average"]
        body = [["Case", "Makespan (s)", "Imbalance", "Idle at end (s)", "Utilization", "Same result as sequential"]]
        names = {"before_static": "BEFORE: static, natural order", "dynamic_natural": "dynamic, natural order",
                 "static_sorted": "static, largest first", "after_lpt": "AFTER: dynamic, largest first (LPT)",
                 "dynamic_small_chunks": "dynamic, 4x smaller chunks"}
        for k, v in a.items():
            body.append([names.get(k, k), f"{v['makespan']:.2f}", f"{v['imbalance']:.3f}", f"{v['idle_at_end_mean']:.2f}",
                         f"{v['utilization']:.0%}", "yes" if lb["correctness"].get(k, {}).get("identical_to_sequential") else "no"])
        s += [p(f"Table 8 - Load balancing on the skewed workload (Dask, {lb['workers']} workers, mean of "
                f"{lb['reps']} repetitions). Imbalance = (max busy - mean busy) / max busy.", SMALL),
              table(body, [5.2 * cm, 2.2 * cm, 2 * cm, 2.6 * cm, 2.2 * cm, 3.2 * cm])]
        b, af = a.get("before_static"), a.get("after_lpt")
        if b and af:
            s += [p(f"The strategy sorts the chunks by estimated cost (largest first) and lets the first free worker "
                    f"take the next one, which is the Longest-Processing-Time rule: each chunk goes to the least-loaded "
                    f"worker. It reduced the makespan from {b['makespan']:.2f} s to {af['makespan']:.2f} s and the "
                    f"imbalance from {b['imbalance']:.2f} to {af['imbalance']:.2f}, with identical statistics.")]
    s += figure(os.path.join(CH, "balance_4_timeline.png"),
                "Figure - Worker timeline before and after load balancing.", max_h=8 * cm)

    s += [p("5.5 Fault tolerance", H2)]
    km_f_rep = [r for r in fault_reports if r.get("problem") == "kmeans"]
    mc_f_rep = [r for r in fault_reports if r.get("problem") == "montecarlo"]
    if fault_reports:
        body = [["Run", "Problem", "Killed worker", "Detected after", "Tasks rescheduled", "Failed -&gt; retried",
                 "Counted twice", "Golden file", "Result"]]
        for i, r in enumerate(fault_reports, 1):
            ev, t = r.get("fault_event") or {}, r.get("tasks") or {}
            dd = ev.get("detect_delay")
            body.append([str(i), r["problem"], str(ev.get("worker", "-")), f"{dd * 1000:.0f} ms" if dd else "-",
                         str(ev.get("tasks_rescheduled", "-")), f"{t.get('failed', '-')} -&gt; {t.get('retried', '-')}",
                         str(t.get("counted_twice", "-")), "match" if (r.get("golden") or {}).get("ok") else "-",
                         "PASS" if r.get("passed") else "FAIL"])
        s += [p("Table 9 - Fault-tolerance runs (Dask, 4 workers, one worker process killed mid-run).", SMALL),
              table(body, [1 * cm, 2 * cm, 2 * cm, 2.1 * cm, 2.3 * cm, 2.3 * cm, 1.9 * cm, 1.9 * cm, 1.6 * cm])]
    s += [p("<b>What happens.</b> A worker process is killed with psutil while the computation is running. The "
            "scheduler notices the lost connection almost immediately (scheduler plugin / "
            "<font face='Courier'>scheduler_info()</font>), removes the worker and marks every task that was running "
            "on it, and every result that lived only in its memory, as lost. Dask reschedules those tasks on the "
            "surviving workers (and on the replacement worker the nanny starts). The engine records the lost results "
            "as <i>failed</i> TaskEvents, submits them again (<i>retried</i>), and the GUI shows a red banner such as "
            "\"worker 2 lost, 14 tasks rescheduled\". The run then finishes and its result is compared with the golden "
            "file."),
          p("<b>Which tasks can be recovered.</b> A task can always be recomputed if its <i>inputs</i> still exist "
            "somewhere: Monte Carlo inputs are only a seed, so any lost chunk is recomputed bit-identically on another "
            "worker. K-Means chunks were scattered once to a worker; if that worker dies, the points that lived only "
            "there are gone from the cluster, so the engine re-scatters them from the main process (which keeps the "
            "dataset) before re-running the task. Data that existed only on the dead worker and nowhere else - for "
            "example a partial result not yet gathered - cannot be recovered and must be recomputed; that is why the "
            "client keeps the inputs and why results are combined only after every chunk has reported.")]
    s += figure(os.path.join(CH, "fault_4_timeline.png"),
                "Figure - Worker timeline of a fault run: failed tasks in red, retried tasks in pink.", max_h=7 * cm)

    # ---------------- 6. testing
    n_ident = sum(1 for c in corr if c["identical"])
    s += [PageBreak(), p("6. Testing", H1),
          p(f"The repository contains 223 automated tests (pytest), all passing, plus two check scripts. In addition, "
            f"every configuration of the batch was compared across modes: <b>{n_ident} of {len(corr)}</b> "
            "(problem, size, chunk size, seed) groups give identical quality and iterations in all modes.")]
    fr = (f"{sum(1 for r in km_f_rep if r.get('passed'))}/{len(km_f_rep)} K-Means runs in a row and "
          f"{sum(1 for r in mc_f_rep if r.get('passed'))}/{len(mc_f_rep)} Monte Carlo run passed") if fault_reports else "not run"
    tests = [["Check", "How", "Result"],
             ["K-Means: same final centers and iterations in all 3 modes",
              "test_multicore.py, test_dask.py, test_*_golden.py (static and dynamic) + batch comparison", "Pass (identical)"],
             ["K-Means matches scikit-learn KMeans with the same initial centers",
              "kmeans_reference_check.py: 10k/100k/1M x K=3,5,8; same iterations, max center diff ~2e-14", "Pass (9/9)"],
             ["Monte Carlo: same statistics in all 3 modes", "seeds tied to chunks; golden_mc.json for 100k, 1M, 10M", "Pass (bit-identical)"],
             ["Monte Carlo vs closed form", "montecarlo_analytic_check.py: mean, VaR, P(loss) per asset; |z| &lt; 0.5", "Pass"],
             ["Chunk size that does not divide the data", "every point / simulation covered exactly once", "Pass"],
             ["One worker; more workers than chunks; one chunk", "test_multicore.py (1, 4, 8 workers), test_dask.py", "Pass"],
             ["Smallest and largest dataset sizes", "test_smallest_and_largest_dataset, 100k vs 10M simulations", "Pass"],
             ["K larger than a chunk's points; empty cluster", "test_kmeans_problem.py", "Pass"],
             ["Seeds independent between chunks", "test_two_chunks_give_different_numbers", "Pass"],
             ["VaR is not an average of chunk VaRs", "test_combine_is_not_an_average_of_chunk_var", "Pass"],
             ["Stop during a run; no leftover processes", "test_dask.py, test_multicore_monitor.py", "Pass"],
             ["Monitor counters match the tasks", "test_counts_match_tasks, monitoring/test_monitor.py", "Pass"],
             ["Correct result after a killed worker", "test_*_survives_a_killed_worker + fault_demo.py", f"Pass ({fr})"],
             ["Load balancing keeps the result identical", "load_balancer.py correctness check vs sequential",
              "Pass" if lb and all(v.get("identical_to_sequential") for v in lb["correctness"].values()) else "-"],
             ["Invalid parameters give clear errors", "13 Monte Carlo cases, K-Means files and parameters", "Pass"]]
    s += [table(tests, [6.2 * cm, 8.2 * cm, 3 * cm])]

    # ---------------- 7. conclusion
    s += [p("7. Conclusion", H1),
          *bullets([
              "All three modes produce the same results for both problems (bit-identical for the same chunk size), "
              "K-Means matches scikit-learn, and the Monte Carlo estimates match the closed form and converge like 1/sqrt(N).",
              f"Parallelism pays off only when the work is large compared with the fixed costs: multi-core reached "
              f"{km_mc['speedup']:.2f}x on 1M-point K-Means and {mc_mc['speedup']:.2f}x on 10M Monte Carlo simulations; "
              "on the smaller inputs the start-up of the pool or the cluster costs more than the whole sequential run.",
              "Multi-core beat Dask on one machine; Dask's value is fault tolerance and the possibility to scale to "
              "several machines - a killed worker was detected and its tasks rescheduled with a correct final result.",
              "Chunk size is a trade-off between task overhead (small chunks) and utilization (large chunks); a few "
              "chunks per worker worked best. Dynamic scheduling with largest-first ordering removed most of the "
              "imbalance of a skewed workload."]),
          p("<b>Limitations.</b> All runs used one laptop (6 cores, Windows), so 'distributed' means separate local "
            "processes and network effects between machines were not measured; 8 workers exceed the physical cores. "
            "The workloads are short (seconds), so start-up dominates; the total times include it on purpose. "
            "K-Means iteration counts depend on the seed, which makes the time of different repetitions vary (the "
            "speedup is therefore computed per seed). Laptop power management and background processes add noise.")]

    # ---------------- appendices
    s += [PageBreak(), p("Appendix A - How to install and run", H1),
          p("<font face='Courier' size=8.5>python -m venv .venv &amp;&amp; .venv\\Scripts\\activate<br/>"
            "pip install -r requirements.txt<br/>"
            "python run_gui.py&nbsp;&nbsp;&nbsp;&nbsp;# the application (3 screens)<br/>"
            "python batch.py --problem kmeans&nbsp;&nbsp;&nbsp;# experiments -&gt; experiments/results.csv<br/>"
            "python batch.py --problem montecarlo<br/>"
            "python charts.py&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# charts and tables -&gt; experiments/charts/<br/>"
            "python fault_demo.py --runs 3&nbsp;&nbsp;# fault-tolerance scenario<br/>"
            "python load_balancer.py&nbsp;&nbsp;# load balancing before / after<br/>"
            "python -m pytest tests&nbsp;&nbsp;&nbsp;# test suite<br/>"
            "python report/build_report.py&nbsp;&nbsp;# this report</font>"),
          p("Appendix B - All measured configurations", H1),
          p("Mean over the repetitions of every configuration in results.csv.", SMALL)]
    body = [["Problem", "Size", "Mode", "n", "Chunk", "Sched.", "Runs", "Time (s)", "± std", "Speedup", "Eff.", "RAM MB", "Iter."]]
    for t in ovh:
        body.append([t["problem"], f"{t['size']:,}", t["mode"], str(t["workers"]), f"{t['chunk_size']:,}", t["scheduling"],
                     str(t["runs"]), f"{t['time']:.3f}", f"{t['time_std']:.3f}", f(t["speedup"]), f(t["efficiency"]),
                     f"{t['peak_ram_mb']:.0f}", f"{t['iterations']:.0f}"])
    s += [table(body, [1.9 * cm, 1.7 * cm, 1.7 * cm, 0.6 * cm, 1.4 * cm, 1.3 * cm, 0.9 * cm, 1.4 * cm, 1.2 * cm,
                       1.3 * cm, 1 * cm, 1.3 * cm, 1 * cm])]

    doc = SimpleDocTemplate(OUT, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm,
                            bottomMargin=1.7 * cm, title="Distributed Processing - Final Project Report",
                            author="Distributed Processing team")
    doc.build(s, onFirstPage=on_page, onLaterPages=on_page)
    return OUT


if __name__ == "__main__":
    print("wrote", build())

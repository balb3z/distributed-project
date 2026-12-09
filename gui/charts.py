"""The four charts of the Results screen (Role 8, built here because the results engine of
Role 9 is not in the repository). Every function draws on a matplotlib Figure that is passed
in, so the same code feeds the window (FigureCanvasTkAgg) and the PDF report.

    chart_time      1. execution time of the three modes
    chart_speedup   2. speedup and efficiency against the number of workers
    chart_chunk     3. effect of the chunk size on the total time
    chart_timeline  4. worker timeline (which worker ran which task, and when)
"""
from __future__ import annotations

from collections import defaultdict

MODE_COLORS = {"sequential": "#7c6a8a", "multicore": "#8b2fc9", "dask": "#ec4899"}
MODE_LABELS = {"sequential": "Sequential", "multicore": "Multi-core", "dask": "Distributed (Dask)"}
STATUS_COLORS = {"done": "#8b2fc9", "retried": "#f0abfc", "failed": "#e11d48"}
MARKERS = ["o", "s", "^", "D", "v", "P", "X"]
STYLES = ["-", "--", "-.", ":"]


def _mean(v):
    return sum(v) / len(v)


def _std(v):
    if len(v) < 2:
        return 0.0
    m = _mean(v)
    return (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** 0.5


def _message(fig, text: str) -> None:
    fig.clear()
    ax = fig.add_subplot(111)
    ax.axis("off")
    ax.text(0.5, 0.5, text, ha="center", va="center", fontsize=12, color="#8b7a9b", wrap=True,
            transform=ax.transAxes)


def _clean_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#dcc4ee")
    ax.tick_params(colors="#6b5b7b")
    ax.title.set_color("#3b1a56")
    ax.grid(True, axis="y", color="#eedcf8")
    ax.set_axisbelow(True)


def _fmt_size(n):
    return f"{n:,}"


def _ok(rows):
    return [r for r in rows if not r["error"] and r["time"] > 0]


def _line_labels(groups: dict, fields: tuple) -> dict:
    """Label of every group built only from the fields that differ between groups."""
    varying = [i for i in range(len(fields)) if len({k[i + 1] for k in groups}) > 1]
    names = {"size": "n=", "K": "K=", "chunk": "chunk=", "sched": "", "workers": "workers="}
    labels = {}
    for k in groups:
        parts = [f"{names[fields[i]]}{_fmt_size(k[i + 1]) if isinstance(k[i + 1], int) else k[i + 1]}"
                 for i in varying if k[i + 1] is not None]
        labels[k] = MODE_LABELS[k[0]] + (" (" + ", ".join(parts) + ")" if parts else "")
    return labels


def _styles_for(groups):
    """(color, marker, linestyle) per group: color from the mode, shape from the order."""
    seen, out = defaultdict(int), {}
    for k in groups:
        j = seen[k[0]]
        seen[k[0]] += 1
        out[k] = (MODE_COLORS[k[0]], MARKERS[j % len(MARKERS)], STYLES[(j // len(MARKERS)) % len(STYLES)])
    return out


# --------------------------------------------------------------------------- #
# 1. Execution time of the three modes
# --------------------------------------------------------------------------- #
def chart_time(fig, rows: list) -> None:
    rows = _ok(rows)
    if not rows:
        return _message(fig, "No finished runs to show.\nRun an experiment on the Configure & Run screen.")
    cats = sorted({(r["size"], r["K"]) for r in rows}, key=lambda c: (c[0], c[1] or 0))
    modes = [m for m in ("sequential", "multicore", "dask") if any(r["mode"] == m for r in rows)]
    fig.clear()
    ax = fig.add_subplot(111)
    width = 0.8 / len(modes)
    heights = []
    log = False
    all_times = [r["time"] for r in rows]
    if min(all_times) > 0 and max(all_times) / min(all_times) > 50:
        log = True
    for j, m in enumerate(modes):
        xs, ys, errs, notes = [], [], [], []
        for i, c in enumerate(cats):
            groups = defaultdict(list)
            for r in rows:
                if r["mode"] == m and (r["size"], r["K"]) == c:
                    groups[(r["workers"], r["chunk_size"], r["scheduling"])].append(r["time"])
            if not groups:
                continue
            key, vals = min(groups.items(), key=lambda kv: _mean(kv[1]))
            xs.append(i + (j - (len(modes) - 1) / 2) * width)
            ys.append(_mean(vals))
            errs.append(_std(vals))
            notes.append("" if m == "sequential" else f"{key[0]}w · {key[1]:,}")
        if not xs:
            continue
        # error bar = standard deviation over the repetitions, never drawn below zero
        lower = [min(e, y * (0.9 if log else 1.0)) for e, y in zip(errs, ys)]
        ax.bar(xs, ys, width * 0.92, yerr=[lower, errs] if any(errs) else None, capsize=3,
               color=MODE_COLORS[m], label=MODE_LABELS[m], error_kw={"lw": 1, "ecolor": "#374151"})
        for x, y, e, note in zip(xs, ys, errs, notes):
            ax.annotate(f"{y:.2f} s" + (f"\n{note}" if note else ""), (x, y + e), ha="center",
                        va="bottom", fontsize=7, xytext=(0, 3), textcoords="offset points")
        heights += ys
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels([_fmt_size(s) + (f"\nK={k}" if k is not None else "") for s, k in cats])
    ax.set_xlabel("dataset size (points or simulations)")
    ylabel = "execution time (s)"
    if log:
        ax.set_yscale("log")
        ylabel += " - log"
    else:
        ax.set_ylim(bottom=0)
    ax.set_ylabel(ylabel)
    ax.set_title("1. Execution time of the three modes\n"
                 "best workers / chunk size per mode; mean of the repetitions, bar = std", fontsize=10)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=len(modes), frameon=False,
               fontsize=8)
    _clean_axes(ax)
    ax.margins(y=0.18)


# --------------------------------------------------------------------------- #
# 2. Speedup and efficiency
# --------------------------------------------------------------------------- #
def chart_speedup(fig, rows: list) -> None:
    rows = [r for r in _ok(rows) if r["mode"] != "sequential" and r["speedup"] is not None]
    if not rows:
        return _message(fig, "No speedup yet.\nRun the 'Worker scaling sweep' (it includes the sequential "
                             "baseline) or a sequential run with the same\nproblem, size, K and seed.")
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        groups[(r["mode"], r["size"], r["K"], r["chunk_size"], r["scheduling"])][r["workers"]].append(r)
    labels = _line_labels(groups, ("size", "K", "chunk", "sched"))
    styles = _styles_for(groups)
    fig.clear()
    ax_s, ax_e = fig.subplots(1, 2)
    all_w = sorted({w for g in groups.values() for w in g})
    for key, by_w in groups.items():
        ws = sorted(by_w)
        color, marker, ls = styles[key]
        ax_s.plot(ws, [_mean([r["speedup"] for r in by_w[w]]) for w in ws], marker=marker, ls=ls,
                  color=color, label=labels[key])
        ax_e.plot(ws, [_mean([r["efficiency"] for r in by_w[w]]) for w in ws], marker=marker, ls=ls,
                  color=color, label=labels[key])
    top = max(all_w)
    ax_s.plot([1, top], [1, top], color="#b9a6c9", ls=":", label="ideal (S = n)")
    ax_e.axhline(1.0, color="#b9a6c9", ls=":", label="ideal (E = 1)")
    for ax, title, yl in ((ax_s, "Speedup  S(n) = T_seq / T(n)", "speedup"),
                          (ax_e, "Efficiency  E(n) = S(n) / n", "efficiency")):
        ax.set_xlabel("number of workers n")
        ax.set_ylabel(yl)
        ax.set_title(title, fontsize=9)
        ax.set_xticks(all_w)
        _clean_axes(ax)
    ax_e.set_ylim(bottom=0)
    ax_s.legend(frameon=False, fontsize=7, loc="best")
    fig.suptitle("2. Speedup and efficiency against the number of workers", fontsize=10)


# --------------------------------------------------------------------------- #
# 3. Effect of the chunk size
# --------------------------------------------------------------------------- #
def chart_chunk(fig, rows: list) -> None:
    rows = _ok(rows)
    if not rows:
        return _message(fig, "No finished runs to show.\nRun the 'Chunk-size sweep' on the Configure & Run screen.")
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        key = (r["mode"], r["size"], r["K"], r["workers"] if r["mode"] != "sequential" else None,
               r["scheduling"] if r["mode"] != "sequential" else None)
        groups[key][r["chunk_size"]].append(r["time"])
    labels = _line_labels(groups, ("size", "K", "workers", "sched"))
    styles = _styles_for(groups)
    fig.clear()
    ax = fig.add_subplot(111)
    trend = False
    for key, by_c in groups.items():
        cs = sorted(by_c)
        color, marker, ls = styles[key]
        ys = [_mean(by_c[c]) for c in cs]
        if len(cs) == 1 and key[0] == "sequential":
            ax.axhline(ys[0], color=color, ls="--", lw=1, label=labels[key])
            continue
        trend = trend or len(cs) > 1
        ax.errorbar(cs, ys, yerr=[_std(by_c[c]) for c in cs], marker=marker, ls=ls, color=color,
                    capsize=2, label=labels[key])
    ax.set_xscale("log")
    ax.set_xlabel("chunk size (points, simulations or nodes per chunk)")
    ax.set_ylabel("total execution time (s)")
    ax.set_title("3. Effect of the chunk size on the total execution time"
                 + ("" if trend else "\n(only one chunk size so far: run the chunk-size sweep)"), fontsize=10)
    ax.legend(frameon=False, fontsize=7)
    _clean_axes(ax)


# --------------------------------------------------------------------------- #
# 4. Worker timeline
# --------------------------------------------------------------------------- #
def timeline_metrics(events: list) -> dict:
    """Imbalance / utilization of Role 6 (load_balancer.summary), with a fallback."""
    try:
        import load_balancer
        s = load_balancer.summary(events)
        return {"imbalance": s["imbalance"], "utilization": s["utilization"], "makespan": s["makespan"]}
    except Exception:
        busy = defaultdict(float)
        ok = [e for e in events if e.status != "failed"]
        for e in ok:
            busy[e.worker_id] += e.end - e.start
        if not ok:
            return {"imbalance": 0.0, "utilization": 0.0, "makespan": 0.0}
        span = max(e.end for e in ok) - min(e.start for e in ok)
        top = max(busy.values())
        return {"imbalance": (top - _mean(list(busy.values()))) / top if top else 0.0,
                "utilization": _mean([b / span for b in busy.values()]) if span else 0.0,
                "makespan": span}


def _worker_order(names):
    def key(n):
        return (0, 0, n) if n == "main" else ((1, int(n), n) if n.isdigit() else (2, 0, n))
    return sorted(names, key=key)


def chart_timeline(fig, items: list) -> None:
    """items = [(title, [TaskEvent, ...]), ...]  (one or two runs, drawn one above the other)."""
    items = [(t, ev) for t, ev in items if ev]
    if not items:
        return _message(fig, "Select a run in the history table to see which worker ran which task.\n"
                             "Select two runs to compare them (for example before / after load balancing).")
    fig.clear()
    axes = fig.subplots(len(items), 1, sharex=True, squeeze=False)[:, 0]
    xmax = 0.0
    for ax, (title, events) in zip(axes, items):
        t0 = min(e.start for e in events)
        names = _worker_order({e.worker_id for e in events})
        row = {n: i for i, n in enumerate(names)}
        for status, color in STATUS_COLORS.items():
            per_worker = defaultdict(list)
            for e in events:
                if e.status == status:
                    per_worker[e.worker_id].append((e.start - t0, max(e.end - e.start, 1e-6)))
            for w, spans in per_worker.items():
                ax.broken_barh(spans, (row[w] - 0.38, 0.76), facecolors=color,
                               edgecolor="white", linewidth=0.3,
                               label=status if w == next(iter(per_worker)) else None)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels([("worker " + n) if n != "main" else "main" for n in names], fontsize=8)
        ax.invert_yaxis()
        m = timeline_metrics(events)
        ax.set_title(f"{title}   -   imbalance {m['imbalance']:.2f}, mean utilization "
                     f"{m['utilization']:.0%}, makespan {m['makespan']:.2f} s", fontsize=9, loc="left")
        _clean_axes(ax)
        ax.grid(False)
        xmax = max(xmax, max(e.end for e in events) - t0)
    for ax in axes:
        ax.set_xlim(0, xmax * 1.02 if xmax else 1)
    axes[-1].set_xlabel("seconds since the first task started")
    handles = {}
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    if handles:
        axes[0].legend(handles.values(), handles.keys(), frameon=False, fontsize=7, ncols=3,
                       loc="lower right", bbox_to_anchor=(1.0, 1.0))
    fig.suptitle("4. Worker timeline (worker utilization and load balance)", fontsize=10)

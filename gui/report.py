"""Bonus: PDF performance report from the Results screen (Role 8).

Pages: cover with the machine description, the four charts, the summary table (one line per
configuration) and the list of runs. Uses only matplotlib (PdfPages)."""
from __future__ import annotations

import time

from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

from gui import charts, data

PAGE = (11.69, 8.27)          # A4 landscape, inches


def _machine_lines() -> list:
    try:
        from monitoring.machine_info import collect_machine_info
        i = collect_machine_info()
        lib = i["libraries"]
        return [f"System: {i['system']} ({i['machine']})",
                f"CPU: {i['cpu']['cpu_model'] or 'unknown'}",
                f"Cores: {i['cpu']['physical_cores']} physical, {i['cpu']['logical_cores']} logical",
                f"RAM: {i['memory']['total_gb']} GB",
                f"Python {i['python']['version']}",
                "Libraries: " + ", ".join(f"{k} {v}" for k, v in lib.items())]
    except Exception as exc:                      # the report must never fail because of this
        return [f"(machine information not available: {exc})"]


def _cover(rows: list, source: str) -> Figure:
    fig = Figure(figsize=PAGE)
    ax = fig.add_axes([0.07, 0.05, 0.86, 0.9])
    ax.axis("off")
    ax.text(0, 0.95, "Distributed Processing - Performance report", fontsize=22, weight="bold", va="top")
    ax.text(0, 0.88, time.strftime("Generated %Y-%m-%d %H:%M"), fontsize=11, color="#6b7280", va="top")
    ax.text(0, 0.82, "Experimental setup", fontsize=14, weight="bold", va="top")
    ax.text(0, 0.78, "\n".join(_machine_lines()), fontsize=10, va="top", linespacing=1.6)
    ok = [r for r in rows if not r["error"]]
    kinds = sorted({(r["problem"], r["mode"]) for r in ok})
    ax.text(0, 0.50, "Results in this report", fontsize=14, weight="bold", va="top")
    lines = [f"Source: {source}", f"{len(rows)} runs ({len(ok)} finished, {len(rows) - len(ok)} stopped or failed)"]
    lines += [f"{p} / {m}: {sum(1 for r in ok if (r['problem'], r['mode']) == (p, m))} runs" for p, m in kinds]
    ax.text(0, 0.46, "\n".join(lines), fontsize=10, va="top", linespacing=1.6)
    return fig


def _table_pages(title: str, header: list, body: list, per_page: int = 26):
    for start in range(0, max(len(body), 1), per_page):
        fig = Figure(figsize=PAGE)
        ax = fig.add_axes([0.04, 0.04, 0.92, 0.84])
        ax.axis("off")
        ax.set_title(f"{title} ({start // per_page + 1})", fontsize=13, weight="bold", loc="left")
        chunk = body[start:start + per_page]
        if chunk:
            tab = ax.table(cellText=chunk, colLabels=header, loc="upper center", cellLoc="center")
            tab.auto_set_font_size(False)
            tab.set_fontsize(7.5)
            tab.scale(1, 1.35)
        yield fig


def _f(v, spec):
    return "" if v is None else format(v, spec)


def make_pdf(path: str, rows: list, source: str, timeline_items: list) -> int:
    """rows = the runs currently shown (filtered). Returns the number of pages."""
    pages = 0
    with PdfPages(path) as pdf:
        figs = [_cover(rows, source)]
        for fn in (charts.chart_time, charts.chart_speedup, charts.chart_chunk):
            fig = Figure(figsize=PAGE, layout="constrained")
            fn(fig, rows)
            figs.append(fig)
        fig = Figure(figsize=PAGE, layout="constrained")
        charts.chart_timeline(fig, timeline_items)
        figs.append(fig)

        summ = data.summary_table(rows)
        header = ["problem", "size", "K", "mode", "workers", "chunk", "sched", "runs", "time (s)", "speedup",
                  "efficiency", "peak RAM MB", "iterations"]
        body = [[r["problem"], f"{r['size']:,}", r["K"] if r["K"] is not None else "", r["mode"], r["workers"],
                 f"{r['chunk_size']:,}", r["scheduling"], r["runs"], _f(r["time"], ".3f"), _f(r["speedup"], ".2f"),
                 _f(r["efficiency"], ".2f"), _f(r["peak_ram"] / 1e6 if r["peak_ram"] else None, ".0f"),
                 _f(r["iterations"], ".0f")] for r in summ]
        figs.extend(_table_pages("Summary: mean over the repetitions", header, body))
        for fig in figs:
            pdf.savefig(fig)
            pages += 1
    return pages

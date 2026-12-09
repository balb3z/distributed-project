"""Screen 3 - Results (Role 8).

The four charts (tabs), the history table and the exports. The data comes from the CSV that
orchestrator.save_run writes (experiments/history.csv) and from experiments/events/*.csv for
the worker timeline. 'Load CSV...' opens any other history-style file (for example the
studies of the other roles)."""
from __future__ import annotations

import os
import time
import tkinter as tk
from tkinter import filedialog, font as tkfont, messagebox, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from gui import charts, data, report, theme

ALL = "All"
# (key, heading, the widest value the column must be able to show)
TABLE_COLUMNS = (("when", "Time", "00:00:00"), ("problem", "Problem", "montecarlo"), ("mode", "Mode", "sequential"),
                 ("size", "Size", "10,000,000"), ("K", "K", "00"), ("workers", "Workers", "00"),
                 ("chunk", "Chunk", "100,000"), ("sched", "Sched.", "dynamic"), ("rep", "Rep", "00"),
                 ("time", "Time (s)", "0000.000"), ("speedup", "Speedup", "00.00"), ("eff", "Effic.", "0.00"),
                 ("ram", "RAM MB", "000,000"), ("iters", "Iter.", "000"), ("quality", "Quality", "0.000000"),
                 ("error", "Error", "stopped"))


class ResultsScreen(ttk.Frame):
    def __init__(self, master, live_history: str, fonts):
        super().__init__(master, padding=(22, 16))
        self.live_history, self.source, self.fonts = live_history, live_history, fonts
        self.all_rows, self.rows = [], []
        self._filter_vars = {}
        self._dirty = set()

        self.columnconfigure(0, weight=1)
        self.rowconfigure(3, weight=1)
        top = ttk.Frame(self)
        top.grid(row=0, column=0, sticky="ew")
        top.columnconfigure(0, weight=1)
        ttk.Label(top, text="Results", font=fonts["title"]).grid(row=0, column=0, sticky="w")
        self.count_label = ttk.Label(top, text="", style="Muted.TLabel")
        self.count_label.grid(row=0, column=1, sticky="e")
        line = ttk.Frame(top)
        line.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        self.source_label = ttk.Label(line, text="", style="Muted.TLabel")
        self.source_label.pack(side="left")
        self.flash_label = ttk.Label(line, text="", foreground=theme.INDIGO)
        self.flash_label.pack(side="right")

        btns = ttk.Frame(self)
        btns.grid(row=1, column=0, sticky="ew", pady=(14, 0))
        for text, cmd, sty in (("Refresh", lambda: self.refresh(announce=True), "TButton"),
                               ("Reset filters", self.reset_filters, "TButton"),
                               ("Open CSV...", self.load_csv, "TButton"), ("Live history", self.use_live, "TButton")):
            ttk.Button(btns, text=text, style=sty, command=cmd).pack(side="left", padx=(0, 8))
        self._flash_job = None
        ttk.Button(btns, text="PDF report...", style="Accent.TButton", command=self.export_pdf).pack(side="right")
        ttk.Button(btns, text="Export CSV...", style="Teal.TButton",
                   command=self.export_csv).pack(side="right", padx=(0, 8))

        flt = ttk.Frame(self)
        flt.grid(row=2, column=0, sticky="ew", pady=(16, 14))
        self.filter_boxes = {}
        for i, (key, label, width) in enumerate((("problem", "Problem", 7), ("size", "Size", 7), ("k", "K", 3),
                                                 ("workers", "Workers", 4), ("chunk", "Chunk", 6),
                                                 ("sched", "Sched.", 7))):
            ttk.Label(flt, text=label).pack(side="left", padx=(0 if i == 0 else 16, 7))
            var = tk.StringVar(value=ALL)
            box = ttk.Combobox(flt, textvariable=var, values=[ALL], width=width, state="readonly")
            box.pack(side="left")
            box.bind("<<ComboboxSelected>>", lambda _e: self._filters_changed())
            self._filter_vars[key], self.filter_boxes[key] = var, box

        self.pane = pane = ttk.PanedWindow(self, orient="vertical")
        self._sash_set = False
        pane.bind("<Configure>", self._place_sash)
        pane.grid(row=3, column=0, sticky="nsew")
        self.nb = ttk.Notebook(pane)
        pane.add(self.nb, weight=3)
        self.figs, self.canvases = {}, {}
        for key, title in (("time", "1  Execution time"), ("speedup", "2  Speedup & efficiency"),
                           ("chunk", "3  Chunk size"), ("timeline", "4  Worker timeline")):
            tab = ttk.Frame(self.nb)
            self.nb.add(tab, text=title)
            fig = Figure(figsize=(8, 4), dpi=100, layout="constrained", facecolor=theme.CARD)
            canvas = FigureCanvasTkAgg(fig, master=tab)
            canvas.get_tk_widget().configure(highlightthickness=0)
            canvas.get_tk_widget().pack(side="top", fill="both", expand=True)
            self.figs[key], self.canvases[key] = fig, canvas
        self.nb.bind("<<NotebookTabChanged>>", lambda _e: self._draw_visible())

        table = ttk.Frame(pane)
        pane.add(table, weight=2)
        table.columnconfigure(0, weight=1)
        table.rowconfigure(1, weight=1)
        self.hint = ttk.Label(table, style="Muted.TLabel", text="History of past experiments (newest first). Select "
                              "a run to see its worker timeline, or two runs to compare them.")
        self.hint.grid(row=0, column=0, sticky="w", pady=(6, 8))
        self.tree = ttk.Treeview(table, columns=[c[0] for c in TABLE_COLUMNS], show="headings",
                                 selectmode="extended")
        head_font, cell_font = fonts["bold"], fonts["base"]
        for key, text, sample in TABLE_COLUMNS:
            self.tree.heading(key, text=text)
            width = max(head_font.measure(text) + 26, cell_font.measure(sample) + 24)
            self.tree.column(key, width=width, minwidth=width, anchor="w" if key in ("problem", "mode", "error", "when") else "e",
                             stretch=key == "error")
        vs = ttk.Scrollbar(table, command=self.tree.yview)
        hs = ttk.Scrollbar(table, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=vs.set, xscrollcommand=hs.set)
        self.tree.grid(row=1, column=0, sticky="nsew")
        vs.grid(row=1, column=1, sticky="ns")
        hs.grid(row=2, column=0, sticky="ew")
        self.tree.tag_configure("odd", background=theme.STRIPE)
        self.tree.tag_configure("bad", foreground=theme.BAD)
        self.tree.tag_configure("seq", foreground=theme.MUTED)
        self.tree.bind("<<TreeviewSelect>>", lambda _e: self._selection_changed())
        self.refresh()

    def flash(self, text: str) -> None:
        """Short confirmation next to the toolbar, so a button never looks dead."""
        if self._flash_job:
            self.after_cancel(self._flash_job)
        self.flash_label.configure(text=text)
        self._flash_job = self.after(3000, lambda: self.flash_label.configure(text=""))

    def _place_sash(self, event):
        """Give the charts about 60 % of the height the first time the screen is shown."""
        if self._sash_set or event.height < 200:
            return
        self._sash_set = True
        self.pane.sashpos(0, int(event.height * 0.60))

    # ------------------------------------------------------------------ data
    def refresh(self, announce: bool = False):
        before = len(self.all_rows)
        self.all_rows = data.load_history(self.source)
        self.source_label.configure(text=f"Source: {self.source}" + ("" if os.path.isfile(self.source)
                                                                     else "   (no results yet)"))
        self._update_filter_values()
        self._apply()
        if announce:
            new = len(self.all_rows) - before
            self.flash(f"Reloaded: {len(self.all_rows)} runs" + (f", {new} new" if new > 0 else ", nothing new"))

    def use_live(self):
        self.source = self.live_history
        self.refresh()

    def load_csv(self):
        path = filedialog.askopenfilename(title="Open a history CSV", filetypes=[("CSV", "*.csv"), ("All", "*.*")],
                                          initialdir=os.path.dirname(self.live_history))
        if not path:
            return
        self.source = path
        self.refresh()
        if not self.all_rows:
            messagebox.showinfo("Load CSV", "No runs found. The file must have the columns of "
                                "experiments/history.csv.", parent=self)

    def _update_filter_values(self):
        sets = {"problem": data.unique(self.all_rows, "problem"), "size": data.unique(self.all_rows, "size"),
                "k": data.unique(self.all_rows, "K"), "workers": data.unique(self.all_rows, "workers"),
                "chunk": data.unique(self.all_rows, "chunk_size"), "sched": data.unique(self.all_rows, "scheduling")}
        for key, values in sets.items():
            texts = [ALL] + [f"{v:,}" if key in ("size", "chunk") else str(v) for v in values]
            self.filter_boxes[key].configure(values=texts)
            if self._filter_vars[key].get() not in texts:
                self._filter_vars[key].set(ALL)

    def _filter_value(self, key, cast=int):
        v = self._filter_vars[key].get()
        return None if v == ALL else (cast(v.replace(",", "")) if cast else v)

    def current_filtered(self) -> list:
        return data.apply_filters(self.all_rows, problem=self._filter_value("problem", None),
                                  size=self._filter_value("size"), k=self._filter_value("k"),
                                  workers=self._filter_value("workers"), chunk=self._filter_value("chunk"),
                                  sched=self._filter_value("sched", None))

    def reset_filters(self):
        changed = [k for k, var in self._filter_vars.items() if var.get() != ALL]
        for var in self._filter_vars.values():
            var.set(ALL)
        self._filters_changed()
        self.flash(f"Filters cleared ({', '.join(changed)})" if changed else "No filter was set")

    def _filters_changed(self):
        self._apply()

    def _apply(self):
        self.rows = self.current_filtered()
        self.count_label.configure(text=f"{len(self.rows)} / {len(self.all_rows)} runs")
        self._fill_table()
        self._dirty = set(self.figs)
        self._draw_visible()

    # ------------------------------------------------------------------ table
    def _fill_table(self):
        self.tree.delete(*self.tree.get_children())
        for i, r in reversed(list(enumerate(self.rows))):           # newest on top
            when = time.strftime("%H:%M:%S", time.localtime(r["timestamp"])) if r["timestamp"] else ""
            f = lambda v, spec: "" if v is None else format(v, spec)
            tags = ("bad",) if r["error"] else (("seq",) if r["mode"] == "sequential" else ())
            if i % 2:
                tags += ("odd",)
            self.tree.insert("", "end", iid=str(i), tags=tags, values=(
                when, r["problem"], r["mode"], f"{r['size']:,}", "" if r["K"] is None else r["K"],
                r["workers"] if r["mode"] != "sequential" else 1, f"{r['chunk_size']:,}",
                r["scheduling"] if r["mode"] != "sequential" else "-", r["rep"], f(r["time"], ".3f"),
                f(r["speedup"], ".2f"), f(r["efficiency"], ".2f"),
                f(r["peak_ram"] / 1e6 if r["peak_ram"] else None, ".0f"), r["iterations"] or "",
                f(r["quality"], ".6g"), r["error"]))

    def focus_problem(self, problem: str) -> None:
        """Show the problem that was just run, so the charts follow the experiment."""
        if not problem or self._filter_vars["problem"].get() == problem:
            return
        if problem in self.filter_boxes["problem"].cget("values"):
            self._filter_vars["problem"].set(problem)
            self._apply()
            self.flash(f"Showing {problem} runs")

    def select_last(self, n: int = 1):
        """Select the last n runs (used after an experiment finishes)."""
        ids = [str(i) for i in range(max(0, len(self.rows) - n), len(self.rows))]
        if ids:
            self.tree.selection_set(ids)
            self.tree.see(ids[-1])

    def _selection_changed(self):
        self._dirty.add("timeline")
        if self.nb.index(self.nb.select()) == 3:
            self._draw_visible()

    # ------------------------------------------------------------------ charts
    def _selected_runs(self) -> list:
        sel = sorted(int(i) for i in self.tree.selection())
        runs = [self.rows[i] for i in sel if i < len(self.rows)]
        return runs[-2:] if len(runs) > 2 else runs

    def timeline_items(self) -> list:
        runs = self._selected_runs()
        if not runs:                                 # default: the newest run that has task events
            for r in reversed(self.rows):
                if os.path.isfile(data.events_path(self.source, r["run_id"])) and not r["error"]:
                    runs = [r]
                    break
        items = []
        for r in runs:
            ev = data.load_events(data.events_path(self.source, r["run_id"]))
            title = (f"{r['mode']}" + (f", {r['workers']} workers, {r['scheduling']}" if r["mode"] != "sequential"
                                      else "") + f", chunk {r['chunk_size']:,}")
            if r["problem"] == "load_balancer":
                title = "load-balancing demo: " + title
            items.append((title, ev))
        return items

    def _draw_visible(self):
        keys = ("time", "speedup", "chunk", "timeline")
        key = keys[self.nb.index(self.nb.select())]
        if key not in self._dirty:
            return
        self._dirty.discard(key)
        if key == "timeline":
            items = self.timeline_items()
            if items and not any(ev for _, ev in items):
                charts._message(self.figs[key], "No task events were saved for this run\n"
                                "(expected in experiments/events/<run_id>.csv).")
            else:
                charts.chart_timeline(self.figs[key], items)
        else:
            {"time": charts.chart_time, "speedup": charts.chart_speedup, "chunk": charts.chart_chunk}[key](
                self.figs[key], self.rows)
        self.canvases[key].draw_idle()

    def show_tab(self, index: int):
        self.nb.select(index)
        self._draw_visible()

    # ------------------------------------------------------------------ exports
    def export_csv(self):
        if not self.rows:
            messagebox.showinfo("Export CSV", "There are no runs to export.", parent=self)
            return
        path = filedialog.asksaveasfilename(title=f"Export the {len(self.rows)} runs shown in the table",
                                            defaultextension=".csv", initialfile="results.csv",
                                            filetypes=[("CSV", "*.csv")])
        if not path:
            return
        try:
            n = data.export_csv(path, self.rows)
            messagebox.showinfo("Export CSV", f"{n} runs saved to\n{path}", parent=self)
        except OSError as exc:
            messagebox.showerror("Export CSV", f"Could not write the file:\n{exc}", parent=self)

    def export_pdf(self):
        if not self.rows:
            messagebox.showinfo("PDF report", "There are no runs to report.", parent=self)
            return
        path = filedialog.asksaveasfilename(title="Save the PDF performance report", defaultextension=".pdf",
                                            initialfile="performance_report.pdf", filetypes=[("PDF", "*.pdf")])
        if not path:
            return
        try:
            pages = report.make_pdf(path, self.rows, self.source, self.timeline_items())
            messagebox.showinfo("PDF report", f"Report with {pages} pages saved to\n{path}", parent=self)
        except Exception as exc:
            messagebox.showerror("PDF report", f"Could not create the report:\n{exc}", parent=self)

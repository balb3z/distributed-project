"""Screen 2 - Live Monitor (Role 8).

Shows what the engine process reports: progress bar, current mode, active workers, completed
and failed tasks, CPU and RAM, elapsed time, and the fault-tolerance banner (worker lost,
tasks rescheduled, recovered). Everything is updated from the queue, never from a worker."""
from __future__ import annotations

import time
import tkinter as tk
from tkinter import ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from gui import plan as P

SHORT_MODE = {"sequential": "Sequential", "multicore": "Multi-core", "dask": "Dask"}
from gui import theme

STAGES = (("killed", "1 worker killed"), ("detected", "2 failure detected"),
          ("rescheduled", "3 tasks rescheduled"), ("recovered", "4 run finished, result verified"))


class Stat(ttk.Frame):
    """One tile: a colour strip on the left, a small name and a big value."""

    def __init__(self, master, name, color):
        super().__init__(master, style="Tile.TFrame")
        self.color = color
        strip = tk.Frame(self, bg=color, width=7)
        strip._noskin = True
        strip.grid(row=0, column=0, sticky="ns")
        body = ttk.Frame(self, style="Tile.TFrame", padding=(14, 11))
        body.grid(row=0, column=1, sticky="nsew")
        self.columnconfigure(1, weight=1)
        ttk.Label(body, text=name, style="TileName.TLabel").pack(anchor="w")
        self.value = ttk.Label(body, text="-", style="TileValue.TLabel", foreground=color)
        self.value.pack(anchor="w")

    def set(self, text, color=None):
        self.value.configure(text=text, foreground=color or self.color)


def _clock(seconds: float) -> str:
    m, s = divmod(max(0.0, seconds), 60)
    return f"{int(m):02d}:{s:04.1f}"


class MonitorScreen(ttk.Frame):
    def __init__(self, master, on_stop, on_view_results, fonts):
        super().__init__(master, padding=(22, 16))
        self.fonts, self.on_stop = fonts, on_stop
        self.total_reps = 1
        self._cpu, self._ram, self._t = [], [], []
        self._last_draw = 0.0
        self._dirty = False
        self._last_message = None

        self.columnconfigure(0, weight=1)
        self.rowconfigure(5, weight=1)
        head = ttk.Frame(self)
        head.grid(row=0, column=0, sticky="ew")
        head.columnconfigure(1, weight=1)
        ttk.Label(head, text="Live Monitor", font=fonts["title"]).grid(row=0, column=0, sticky="w")
        self.state_label = ttk.Label(head, text="Idle", font=fonts["bold"], foreground=theme.MUTED)
        self.state_label.grid(row=0, column=1, sticky="e")
        self.step_label = ttk.Label(self, text="No experiment running. Start one on the Configure & Run screen.",
                                    wraplength=1000)
        self.step_label.grid(row=1, column=0, sticky="w", pady=(8, 10))

        bar = ttk.Frame(self)
        bar.grid(row=2, column=0, sticky="ew")
        bar.columnconfigure(0, weight=1)
        self.bar = ttk.Progressbar(bar, mode="determinate", maximum=1000)
        self.bar.grid(row=0, column=0, sticky="ew")
        self.pct = ttk.Label(bar, text="0 %", width=7, anchor="e", font=fonts["bold"])
        self.pct.grid(row=0, column=1, padx=(8, 0))

        tiles = ttk.Frame(self)
        tiles.grid(row=3, column=0, sticky="ew", pady=12)
        self.tiles = {}
        names = (("mode", "Current mode", theme.INDIGO), ("workers", "Active workers", theme.SKY),
                 ("done", "Completed tasks", theme.GREEN), ("failed", "Failed tasks", theme.ROSE),
                 ("elapsed", "Elapsed time", theme.INK), ("cpu", "CPU usage (system)", theme.AMBER),
                 ("ram", "RAM usage", theme.VIOLET), ("peak", "Peak RAM", theme.VIOLET),
                 ("rep", "Repetition / iteration", theme.TEAL), ("task", "Mean task time", theme.SLATE))
        for i, (key, text, color) in enumerate(names):
            t = Stat(tiles, text, color)
            t.grid(row=i // 5, column=i % 5, sticky="nsew", padx=5, pady=5)
            tiles.columnconfigure(i % 5, weight=1, uniform="t")
            self.tiles[key] = t

        # fault banner (hidden until the engine reports a fault)
        self.banner = tk.Frame(self, bg=theme.BANNER_BAD)
        self.banner._noskin = True
        self.banner.columnconfigure(0, weight=1)
        self.banner_text = tk.Label(self.banner, text="", bg=theme.BANNER_BAD, fg="white", font=fonts["bold"],
                                    anchor="w", padx=12, pady=6)
        self.banner_text.grid(row=0, column=0, sticky="ew")
        self.stage_frame = tk.Frame(self.banner, bg=theme.BANNER_BAD)
        self.stage_frame.grid(row=1, column=0, sticky="ew", padx=12)
        self.stage_labels = {}
        for key, text in STAGES:
            lab = tk.Label(self.stage_frame, text=text, bg=theme.BANNER_BAD, fg="#ffd6ea", font=fonts["small"],
                           padx=6)
            lab.pack(side="left")
            self.stage_labels[key] = lab
        self.banner_detail = tk.Label(self.banner, text="", bg=theme.BANNER_BAD, fg="white", font=fonts["small"],
                                      anchor="w", padx=12, pady=4, justify="left")
        self.banner_detail.grid(row=2, column=0, sticky="ew")
        self.banner.grid(row=4, column=0, sticky="ew", pady=(0, 8))
        self.banner.grid_remove()

        mid = ttk.Frame(self)
        mid.grid(row=5, column=0, sticky="nsew")
        mid.columnconfigure(0, weight=3, uniform="m")
        mid.columnconfigure(1, weight=2, uniform="m")
        mid.rowconfigure(0, weight=1)
        self.fig = Figure(figsize=(6, 3), dpi=100, layout="constrained", facecolor=theme.CARD)
        self.ax_cpu, self.ax_ram = self.fig.subplots(2, 1, sharex=True)
        (self.line_cpu,) = self.ax_cpu.plot([], [], color=theme.AMBER, lw=1.8)
        (self.line_ram,) = self.ax_ram.plot([], [], color=theme.VIOLET, lw=1.8)
        self.ax_cpu.set_ylabel("CPU %", fontsize=8)
        self.ax_cpu.set_ylim(0, 100)
        self.ax_cpu.set_xlim(0, 10)
        self.ax_ram.set_ylim(0, 100)
        self.ax_ram.set_ylabel("RAM MB", fontsize=8)
        self.ax_ram.set_xlabel("seconds since Start", fontsize=8)
        for ax in (self.ax_cpu, self.ax_ram):
            ax.tick_params(labelsize=8, colors=theme.MUTED)
            ax.grid(True, color="#eedcf8")
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set_color("#dcc4ee")
        self.canvas = FigureCanvasTkAgg(self.fig, master=mid)
        self.canvas.get_tk_widget().configure(highlightthickness=1, highlightbackground=theme.BORDER)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew", padx=(0, 8))

        logbox = ttk.Frame(mid)
        logbox.grid(row=0, column=1, sticky="nsew")
        logbox.rowconfigure(0, weight=1)
        logbox.columnconfigure(0, weight=1)
        self.log_text = tk.Text(logbox, height=8, wrap="word", font=fonts["mono"], bg=theme.CARD, fg=theme.TEXT,
                                relief="flat", borderwidth=0, highlightthickness=1,
                                highlightbackground=theme.BORDER, highlightcolor=theme.INDIGO, padx=8, pady=6,
                                state="disabled")
        sb = ttk.Scrollbar(logbox, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=sb.set)
        self.log_text.grid(row=0, column=0, sticky="nsew")
        sb.grid(row=0, column=1, sticky="ns")
        self.log_text.tag_configure("good", foreground=theme.GOOD)
        self.log_text.tag_configure("bad", foreground=theme.BAD)
        self.log_text.tag_configure("head", foreground=theme.INDIGO, font=fonts["bold"])

        foot = ttk.Frame(self)
        foot.grid(row=6, column=0, sticky="ew", pady=(14, 0))
        self.stop_btn = ttk.Button(foot, text="Stop", style="Stop.TButton", command=on_stop, state="disabled")
        self.stop_btn.pack(side="left")
        self.results_btn = ttk.Button(foot, text="View results  >", style="Teal.TButton", command=on_view_results)
        self.results_btn.pack(side="right")
        self.verdict = ttk.Label(foot, text="", font=fonts["bold"])
        self.verdict.pack(side="left", padx=16)

    # ------------------------------------------------------------------ run lifecycle
    def reset(self):
        self._cpu, self._ram, self._t = [], [], []
        self._last_message = None
        self.line_cpu.set_data([], [])
        self.line_ram.set_data([], [])
        for ax in (self.ax_cpu, self.ax_ram):
            for ln in list(ax.lines)[1:]:
                ln.remove()
        self.canvas.draw_idle()
        self.bar["value"] = 0
        self.pct.configure(text="0 %")
        for t in self.tiles.values():
            t.set("-")
        self.tiles["elapsed"].set("00:00.0")
        self.banner.grid_remove()
        self.verdict.configure(text="")
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")
        self.set_state("Running", theme.ACCENT)
        self.stop_btn.configure(state="normal")

    def set_state(self, text, color=theme.MUTED):
        self.state_label.configure(text=text, foreground=color)

    def finished(self, text, color):
        self.set_state(text, color)
        self.stop_btn.configure(state="disabled")
        self.tiles["workers"].set("0")
        self.flush_chart(force=True)

    def set_step(self, i, total, label, desc, elapsed):
        self.total_reps = max(1, int(desc.get("repetitions", 1)))
        self.step_label.configure(text=f"Step {i + 1} of {total}:  {label}")
        self.tiles["mode"].set(SHORT_MODE.get(desc.get("mode"), "-"))
        self.log(f"Step {i + 1}/{total}: {label}", "head")
        if i > 0 and self._t:
            for ax in (self.ax_cpu, self.ax_ram):
                ax.axvline(elapsed, color="#e0cdf0", lw=0.8, ls="--")

    def update_status(self, overall: float, status: dict, elapsed: float):
        self.bar["value"] = int(max(0.0, min(1.0, overall)) * 1000)
        self.pct.configure(text=f"{overall * 100:.0f} %")
        g = status.get
        if g("mode"):
            self.tiles["mode"].set(SHORT_MODE.get(g("mode"), g("mode")))
        if g("active_workers") is not None:
            self.tiles["workers"].set(str(int(g("active_workers"))))
        done = g("completed", g("completed_tasks"))
        failed = g("failed", g("failed_tasks"))
        if done is not None:
            self.tiles["done"].set(f"{int(done):,}")
        if failed is not None:
            self.tiles["failed"].set(f"{int(failed):,}")
            self.tiles["failed"].value.configure(foreground=theme.ROSE if failed else theme.SLATE)
        if g("cpu_percent") is not None:
            self.tiles["cpu"].set(f"{g('cpu_percent'):.0f} %")
        if g("ram_bytes") is not None:
            self.tiles["ram"].set(f"{g('ram_bytes') / 1e6:,.0f} MB")
        if g("peak_ram"):
            self.tiles["peak"].set(f"{g('peak_ram') / 1e6:,.0f} MB")
        if g("rep") is not None:
            it = f" / it {int(g('iteration'))}" if g("iteration") is not None else ""
            self.tiles["rep"].set(f"{int(g('rep')) + 1} of {self.total_reps}{it}")
        if g("compute_time") and done:
            self.tiles["task"].set(f"{g('compute_time') / done * 1000:.1f} ms")
        msg = g("message")
        if msg and msg != self._last_message:
            self._last_message = msg
            self.log(msg, "bad" if g("failed") and "Error" in str(msg) else None)
        if g("fault"):
            self.show_fault(g("fault"), g("fault_event") or {})
        if g("cpu_percent") is not None and g("ram_bytes") is not None:
            self._t.append(elapsed)
            self._cpu.append(g("cpu_percent"))
            self._ram.append(g("ram_bytes") / 1e6)
            self._dirty = True
            self.flush_chart()

    def tick_elapsed(self, seconds: float):
        self.tiles["elapsed"].set(_clock(seconds))

    # ------------------------------------------------------------------ chart
    def flush_chart(self, force=False):
        if not self._dirty or (not force and time.time() - self._last_draw < 0.8):
            return
        self._last_draw = time.time()
        self._dirty = False
        self.line_cpu.set_data(self._t, self._cpu)
        self.line_ram.set_data(self._t, self._ram)
        self.ax_cpu.set_xlim(0, max(self._t[-1], 5))
        self.ax_ram.set_ylim(0, max(max(self._ram) * 1.15, 50))
        self.canvas.draw_idle()

    # ------------------------------------------------------------------ fault banner
    def show_fault(self, text: str, ev: dict):
        stage = ev.get("stage")
        recovered = stage == "recovered"
        color = theme.BANNER_GOOD if recovered else theme.BANNER_BAD
        self.banner.grid()
        for w in (self.banner, self.banner_text, self.stage_frame, self.banner_detail, *self.stage_labels.values()):
            w.configure(bg=color)
        self.banner_text.configure(text=("RECOVERED:  " if recovered else "FAULT:  ") + text)
        order = [k for k, _ in STAGES]
        reached = order.index(stage) if stage in order else -1
        for i, (key, label) in enumerate(STAGES):
            self.stage_labels[key].configure(fg="white" if i <= reached else "#ffd6ea" if not recovered else "#bbf7d0",
                                             font=self.fonts["bold"] if i <= reached else self.fonts["small"])
        bits = []
        if ev.get("worker") is not None:
            bits.append(f"worker {ev['worker']} (process {ev.get('pid')}) killed with "
                        f"{ev.get('tasks_running', 0)} task(s) running")
        if ev.get("detect_delay") is not None:
            bits.append(f"detected by the scheduler after {ev['detect_delay'] * 1000:.0f} ms")
        if ev.get("tasks_rescheduled") is not None:
            bits.append(f"{ev['tasks_rescheduled']} task(s) rescheduled")
        if ev.get("workers_alive") is not None:
            bits.append(f"{ev['workers_alive']} worker(s) alive")
        self.banner_detail.configure(text="   |   ".join(bits))
        key = ("fault", text)
        if key != getattr(self, "_last_fault_log", None):
            self._last_fault_log = key
            self.log(("RECOVERED: " if recovered else "FAULT: ") + text, "good" if recovered else "bad")

    def show_fault_report(self, report: dict):
        """Verdict of the fault tolerance demo (task check + comparison with the golden result)."""
        if report.get("error"):
            self.verdict.configure(text=f"Fault demo failed: {report['error']}", foreground=theme.BAD)
            self.log(f"Fault demo error: {report['error']}", "bad")
            return
        t, gld = report.get("tasks", {}), report.get("golden", {})
        ok = bool(report.get("passed"))
        fired = report.get("fault_fired")
        if not fired:
            msg = "The run finished before the worker could be killed: use a smaller chunk size or a lower 'kill after' value."
            self.verdict.configure(text="Worker was not killed", foreground=theme.WARN)
            self.log(msg, "bad")
            return
        self.verdict.configure(text="Fault tolerance: " + ("PASSED" if ok else "FAILED"),
                               foreground=theme.GOOD if ok else theme.BAD)
        g_ok = {True: "matches the golden result", False: "DIFFERS from the golden result",
                None: "no golden result for these settings"}[gld.get("ok")]
        self.log(f"Check: {t.get('tasks', 0):,} tasks each finished exactly once = "
                 f"{'yes' if t.get('ok') else 'NO'} ({t.get('failed', 0)} failed, {t.get('retried', 0)} retried, "
                 f"{t.get('counted_twice', 0)} counted twice); final result {g_ok}.", "good" if ok else "bad")
        if gld.get("detail"):
            self.log("   " + gld["detail"])

    # ------------------------------------------------------------------ log
    def log(self, text: str, tag=None):
        self.log_text.configure(state="normal")
        self.log_text.insert("end", text + "\n", tag or ())
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def log_summary(self, s: dict):
        if s.get("error"):
            tag = "bad"
            self.log(f"  {s['mode']}: {s['error']}", tag)
            return
        line = (f"  {s['mode']}: {s['total_time']:.3f} s total, {s['n_tasks']:,} tasks "
                f"(mean {s['mean_task'] * 1000:.1f} ms, max {s['max_task'] * 1000:.1f} ms), "
                f"{s['iterations']} iteration(s), peak RAM {s['peak_ram'] / 1e6:,.0f} MB")
        if s.get("quality") is not None:
            line += f", quality {s['quality']:.6g}"
        self.log(line)
        line = f"      overhead estimate {s['overhead_est']:.3f} s (total time minus compute time per worker)"
        di = s.get("dask_info")
        if di:
            line += (f"; Dask: cluster start-up {di['cluster_startup_time']:.2f} s, scatter {di['scatter_time']:.2f} s, "
                     f"task creation {di['task_creation_time']:.2f} s")
        self.log(line)

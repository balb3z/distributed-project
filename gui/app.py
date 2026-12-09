"""Main window (Role 8): three screens, one engine process.

    Configure & Run  --Start-->  engine process (multiprocessing, spawn)  --queue-->  Live Monitor
                                                                                  --> Results

The window only reads the queue (every 100 ms) and never computes, so it stays responsive
during a 10M-simulation run. Stop sets a shared flag; if the engine has not stopped after a
few seconds the whole process tree is killed."""
from __future__ import annotations

import multiprocessing as mp
import os
import queue
import sys
import time
import tkinter as tk
from tkinter import messagebox, ttk

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import psutil                                          # noqa: E402

from gui import runner, theme                          # noqa: E402
from gui.screen_config import ConfigScreen             # noqa: E402
from gui.screen_monitor import MonitorScreen           # noqa: E402
from gui.screen_results import ResultsScreen           # noqa: E402

HISTORY_PATH = os.path.join(ROOT, "experiments", "history.csv")
FORCE_KILL_AFTER_MS = 10_000


def kill_tree(pid: int) -> None:
    """Kills a process and every child (Pool workers, Dask workers and nannies)."""
    try:
        parent = psutil.Process(pid)
        procs = parent.children(recursive=True) + [parent]
    except psutil.NoSuchProcess:
        return
    for p in procs:
        try:
            p.kill()
        except psutil.NoSuchProcess:
            pass


class Sidebar(tk.Frame):
    """Vertical navigation on the left: brand, the three screens, and the run status."""

    W = 290
    ITEMS = (("config", "1", "Configure & Run", "problem, mode, workers"),
             ("monitor", "2", "Live Monitor", "progress, CPU and RAM"),
             ("results", "3", "Results", "charts, history, export"))

    def __init__(self, master, on_select, fonts):
        super().__init__(master, bg=theme.NAVY, width=self.W)
        self._noskin = True
        self.pack_propagate(False)
        self.on_select, self.fonts = on_select, fonts
        self.items, self.current = {}, None

        brand = tk.Frame(self, bg=theme.NAVY)
        brand.pack(fill="x", padx=24, pady=(26, 10))
        tk.Label(brand, text="Experiment Studio", bg=theme.NAVY, fg="white",
                 font=(fonts["base"].cget("family"), 17, "bold")).pack(anchor="w")
        tk.Label(brand, text="Distributed Processing", bg=theme.NAVY, fg="#e9a6ff",
                 font=fonts["small"]).pack(anchor="w")
        tk.Frame(self, bg="#4d2069", height=1).pack(fill="x", padx=20, pady=(16, 14))

        for key, number, title, subtitle in self.ITEMS:
            self.items[key] = self._item(key, number, title, subtitle)

        foot = tk.Frame(self, bg=theme.NAVY)
        foot.pack(side="bottom", fill="x", padx=24, pady=22)
        tk.Frame(foot, bg="#4d2069", height=1).pack(fill="x", pady=(0, 12))
        tk.Label(foot, text="K-Means  ·  Monte Carlo", bg=theme.NAVY, fg="#e879f9",
                 font=fonts["small"]).pack(anchor="w")
        tk.Label(foot, text="Sequential · Multi-core · Dask", bg=theme.NAVY, fg="#b26fd0",
                 font=fonts["small"]).pack(anchor="w", pady=(2, 12))
        self.dot = tk.Canvas(foot, width=10, height=10, bg=theme.NAVY, highlightthickness=0)
        self.dot.create_oval(1, 1, 9, 9, fill="#e9a6ff", outline="", tags="dot")
        self.dot.pack(side="left")
        self.status = tk.Label(foot, text="READY", bg=theme.NAVY, fg="white", font=fonts["small"])
        self.status.pack(side="left", padx=6)

    def _item(self, key, number, title, subtitle):
        row = tk.Frame(self, bg=theme.NAVY, cursor="hand2")
        row.pack(fill="x")
        accent = tk.Frame(row, bg=theme.NAVY, width=5)
        accent.pack(side="left", fill="y")
        body = tk.Frame(row, bg=theme.NAVY)
        body.pack(side="left", fill="x", expand=True, padx=(16, 14), pady=13)
        num = tk.Label(body, text=number, bg="#4d2069", fg="#eccdfa", width=2, font=self.fonts["bold"])
        num.pack(side="left", padx=(0, 13), ipady=5)
        texts = tk.Frame(body, bg=theme.NAVY)
        texts.pack(side="left", fill="x", expand=True)
        name = tk.Label(texts, text=title, bg=theme.NAVY, fg="#eccdfa", font=self.fonts["nav"], anchor="w")
        name.pack(fill="x")
        sub = tk.Label(texts, text=subtitle, bg=theme.NAVY, fg="#b26fd0", font=self.fonts["small"], anchor="w")
        sub.pack(fill="x")
        widgets = (row, accent, body, num, texts, name, sub)
        for w in widgets:
            w._noskin = True
            w.bind("<Button-1>", lambda _e, k=key: self.on_select(k))
            w.bind("<Enter>", lambda _e, k=key: self._hover(k, True))
            w.bind("<Leave>", lambda _e, k=key: self._hover(k, False))
        return {"row": row, "accent": accent, "body": body, "num": num, "texts": texts, "name": name, "sub": sub}

    def _paint(self, key, bg, accent, name_fg, sub_fg, num_bg, num_fg):
        it = self.items[key]
        for part in ("row", "body", "texts", "name", "sub"):
            it[part].configure(bg=bg)
        it["accent"].configure(bg=accent)
        it["name"].configure(fg=name_fg)
        it["sub"].configure(fg=sub_fg)
        it["num"].configure(bg=num_bg, fg=num_fg)

    def _hover(self, key, entering):
        if key == self.current:
            return
        if entering:
            self._paint(key, theme.PLUM, theme.NAVY, "white", "#d8a6ef", theme.INDIGO_DARK, "white")
        else:
            self._paint(key, theme.NAVY, theme.NAVY, "#eccdfa", "#b26fd0", "#4d2069", "#eccdfa")

    def select(self, key):
        self.current = key
        for k in self.items:
            if k == key:
                self._paint(k, theme.PLUM, "#f472b6", "white", "#e9a6ff", theme.INDIGO, "white")
            else:
                self._paint(k, theme.NAVY, theme.NAVY, "#eccdfa", "#b26fd0", "#4d2069", "#eccdfa")

    def set_status(self, text: str, color: str):
        self.status.configure(text=text)
        self.dot.itemconfigure("dot", fill=color)


class App(tk.Tk):
    def __init__(self, history_path: str = HISTORY_PATH):
        super().__init__()
        self.title("Distributed Processing - Experiment Studio")
        self.fonts = theme.apply(self)
        w, h = self.winfo_screenwidth(), self.winfo_screenheight()
        self.geometry(f"{min(1320, w - 60)}x{min(860, h - 70)}+{max(0, (w - 1320) // 2)}+10")
        self.minsize(1000, 640)
        self.history_path = history_path
        os.makedirs(os.path.dirname(history_path), exist_ok=True)

        self.ctx = mp.get_context("spawn")             # never fork a process that runs Tk
        self.proc = self.queue = self.stop_event = None
        self.last_problem = None
        self.t_start = 0.0
        self.step_index = 0
        self.step_total = 1
        self.dead_since = None
        self.done_info = None
        self.stopping = False
        self.last_fault_report = None
        self._force_job = None

        self.sidebar = Sidebar(self, self.show, self.fonts)
        self.sidebar.pack(side="left", fill="y")
        body = ttk.Frame(self, style="Page.TFrame")
        body.pack(side="right", fill="both", expand=True)
        body.rowconfigure(0, weight=1)
        body.columnconfigure(0, weight=1)
        self.config_screen = ConfigScreen(body, self.start, self.stop, self.fonts)
        self.monitor = MonitorScreen(body, self.stop, lambda: self.show_results(), self.fonts)
        self.results = ResultsScreen(body, history_path, self.fonts)
        self.screens = {"config": self.config_screen, "monitor": self.monitor, "results": self.results}
        for screen in self.screens.values():
            screen.grid(row=0, column=0, sticky="nsew")
        theme.skin(body)
        self.show("config")
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.after(100, self._poll)
        self.after(250, self._tick)

    # ------------------------------------------------------------------ start / stop
    @property
    def running(self) -> bool:
        return self.proc is not None

    def start(self, plan: list):
        if self.running:
            return
        self.queue = self.ctx.Queue()
        self.stop_event = self.ctx.Event()
        self.proc = self.ctx.Process(target=runner.engine_main, name="engine",
                                     args=(plan, self.history_path, self.queue, self.stop_event))
        # NOT a daemon: the engine starts its own worker processes (Pool / Dask)
        self.step_index, self.step_total = 0, len(plan)
        self.dead_since, self.done_info, self.stopping = None, None, False
        self.last_fault_report = None
        self.last_problem = plan[-1]["config"].problem if plan else None
        self.t_start = time.time()
        self.monitor.reset()
        self.sidebar.set_status("RUNNING", "#f0abfc")
        self.config_screen.set_running(True)
        self.proc.start()
        self.show("monitor")

    def stop(self):
        if not self.running or self.stopping:
            return
        self.stopping = True
        self.stop_event.set()
        self.monitor.set_state("Stopping...", theme.WARN)
        self.sidebar.set_status("STOPPING", "#fb923c")
        self.monitor.log("Stop requested: waiting for the workers to finish their current task.", "bad")
        self._force_job = self.after(FORCE_KILL_AFTER_MS, self._force_stop)

    def _force_stop(self):
        self._force_job = None
        if self.running and self.proc.is_alive():
            self.monitor.log("The engine did not stop in time: terminating all of its processes.", "bad")
            kill_tree(self.proc.pid)

    # ------------------------------------------------------------------ queue
    def _poll(self):
        if self.running:
            try:
                for _ in range(400):
                    self._handle(self.queue.get_nowait())
            except queue.Empty:
                pass
            if self.running and not self.proc.is_alive():
                if self.dead_since is None:
                    self.dead_since = time.time()
                elif time.time() - self.dead_since > 1.5:          # the queue had time to drain
                    code = self.proc.exitcode
                    self.monitor.log(f"The engine process ended unexpectedly (exit code {code}).", "bad")
                    self._finish({"stopped": self.stopping, "failed": not self.stopping})
        self.after(100, self._poll)

    def _tick(self):
        if self.running:
            self.monitor.tick_elapsed(time.time() - self.t_start)
        self.after(250, self._tick)

    def _handle(self, msg):
        kind = msg[0]
        elapsed = time.time() - self.t_start
        if kind == "progress":
            frac, status = msg[1], msg[2]
            overall = (self.step_index + frac) / max(1, self.step_total)
            self.monitor.update_status(overall, status, elapsed)
        elif kind == "plan_start":
            _, i, total, label, desc = msg
            self.step_index, self.step_total = i, total
            self.monitor.set_step(i, total, label, desc, elapsed)
        elif kind == "run_summary":
            self.monitor.log_summary(msg[2])
        elif kind == "fault_report":
            self.last_fault_report = msg[1]
            self.monitor.show_fault_report(msg[1])
        elif kind == "log":
            self.monitor.log(msg[1])
        elif kind == "plan_end":
            self.results.refresh()
        elif kind == "error":
            self.monitor.log("Error in the engine process:\n" + msg[1], "bad")
            last = msg[1].strip().splitlines()[-1] if msg[1].strip() else "unknown error"
            messagebox.showerror("The experiment failed", last, parent=self)
        elif kind == "done":
            self._finish(msg[1])

    def _finish(self, info: dict):
        if self._force_job:
            self.after_cancel(self._force_job)
            self._force_job = None
        proc, self.proc = self.proc, None
        if proc is not None:
            proc.join(timeout=2)
            if proc.is_alive():
                kill_tree(proc.pid)
        seconds = time.time() - self.t_start
        self.monitor.tick_elapsed(seconds)
        if info.get("failed"):
            self.monitor.finished("Failed", theme.BAD)
            self.sidebar.set_status("FAILED", "#fb7185")
        elif info.get("stopped"):
            self.monitor.finished("Stopped", theme.WARN)
            self.sidebar.set_status("STOPPED", "#fb923c")
            self.monitor.log("Stopped by the user. The runs that finished are in the history.", "bad")
        else:
            self.monitor.update_status(1.0, {}, seconds)
            self.monitor.finished("Finished", theme.GOOD)
            self.sidebar.set_status("FINISHED", "#4ade80")
            self.monitor.log(f"All steps finished in {seconds:.1f} s.", "good")
        self.config_screen.set_running(False)
        self.results.refresh()
        if not info.get("failed"):
            self.results.focus_problem(self.last_problem)
        if not info.get("failed") and not info.get("stopped"):
            self.results.select_last(2 if self.last_fault_report is None else 1)

    def show(self, key: str):
        """Raises one of the three screens and marks it in the sidebar."""
        self.screens[key].tkraise()
        self.sidebar.select(key)

    def show_results(self, tab: int | None = None):
        self.show("results")
        self.results.refresh()
        if tab is not None:
            self.results.show_tab(tab)

    # ------------------------------------------------------------------ close
    def on_close(self):
        if self.running:
            if not messagebox.askyesno("Experiment running", "An experiment is still running. Stop it and quit?",
                                       parent=self):
                return
            self.stop_event.set()
            kill_tree(self.proc.pid)
        self.destroy()


def main():
    try:                                               # sharp text on high-DPI Windows screens
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    App().mainloop()

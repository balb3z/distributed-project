"""Screen 1 - Configure & Run (Role 8).

Reads and validates the inputs, shows what will run (the plan table) and hands the plan to
the app with the Start button."""
from __future__ import annotations

import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from gui import plan as P
from gui import theme

SIZE_PRESETS = {"kmeans": ["10,000", "100,000", "1,000,000"],
                "montecarlo": ["100,000", "1,000,000", "10,000,000"]}
CHUNK_PRESETS = ["100", "1,000", "10,000", "50,000"]


class ConfigScreen(ttk.Frame):
    def __init__(self, master, on_start, on_stop, fonts):
        super().__init__(master, padding=(22, 16))
        self.on_start, self.on_stop, self.fonts = on_start, on_stop, fonts
        self.running = False
        self._file_info = {"path": None, "rows": 0, "dims": 0}
        self._preview_job = None
        self._inputs: dict = {}            # name -> (widget, normal_state)

        cpu = os.cpu_count() or 2
        self.v = {n: tk.StringVar(value=val) for n, val in {
            "problem": P.PROBLEM_NAMES["kmeans"], "source": "generate", "size": "100,000",
            "d": "2", "k": "5", "k_true": "5", "max_iter": "100", "tol": "0.0001", "file": "",
            "mode": P.MODE_NAMES["multicore"], "workers": str(min(4, cpu)), "chunk": "10,000",
            "sched": P.SCHED_NAMES["dynamic"], "reps": "3", "seed": "42",
            "exp": P.EXPERIMENTS["single"], "wlist": ", ".join(str(w) for w in sorted({1, 2, min(4, cpu), cpu})),
            "clist": "100, 1,000, 10,000, 50,000", "fault_after": "", "info": ""}.items()}
        self.v["baseline"] = tk.BooleanVar(value=True)
        self.v["restart"] = tk.BooleanVar(value=False)

        for c, w in enumerate((36, 31, 33)):
            self.columnconfigure(c, weight=w)
        self.rowconfigure(1, weight=0)
        self.rowconfigure(2, weight=1)
        ttk.Label(self, text="Configure & Run", font=fonts["title"]).grid(row=0, column=0, columnspan=3,
                                                                          sticky="w", pady=(0, 12))
        self._build_left().grid(row=1, column=0, sticky="nsew", padx=(0, 9))
        self._build_exec().grid(row=1, column=1, sticky="nsew", padx=9)
        self._build_experiment().grid(row=1, column=2, sticky="nsew", padx=(9, 0))
        self._build_bottom().grid(row=2, column=0, columnspan=3, sticky="nsew", pady=(6, 0))

        for name in ("problem", "source", "size", "d", "k", "k_true", "max_iter", "tol", "mode", "workers",
                     "chunk", "sched", "reps", "seed", "exp", "wlist", "clist", "fault_after", "baseline",
                     "restart", "file"):
            self.v[name].trace_add("write", lambda *_: self._changed())
        self._update_layout()
        self._schedule_preview()

    # ------------------------------------------------------------------ build
    def _field(self, parent, row, label, widget, name=None, hint=None):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 12), pady=6)
        widget.grid(row=row, column=1, sticky="ew", pady=6)
        if name:
            self._inputs[name] = (widget, "readonly" if isinstance(widget, ttk.Combobox) else "normal")
        if hint:
            ttk.Label(parent, text=hint, style="Muted.TLabel").grid(row=row, column=2, sticky="w", padx=6)

    def _combo(self, parent, var, values, readonly=True, width=14):
        return ttk.Combobox(parent, textvariable=var, values=values, width=width,
                            state="readonly" if readonly else "normal")

    def _build_left(self):
        box = ttk.LabelFrame(self, text="1. Problem and dataset", padding=16)
        box.columnconfigure(1, weight=1)
        self._field(box, 0, "Problem", self._combo(box, self.v["problem"], list(P.PROBLEM_NAMES.values())),
                    "problem")
        src = ttk.Frame(box)
        for text, val in (("Generate", "generate"), ("Load file", "source_file")):
            rb = ttk.Radiobutton(src, text=text, variable=self.v["source"],
                                 value="file" if val == "source_file" else val)
            rb.pack(side="left", padx=(0, 10))
            self._inputs["src_" + val] = (rb, "normal")
        ttk.Label(box, text="Dataset").grid(row=1, column=0, sticky="w", pady=6)
        src.grid(row=1, column=1, columnspan=2, sticky="w", pady=6)

        self.size_label = ttk.Label(box, text="Points")
        self.size_label.grid(row=2, column=0, sticky="w", pady=6)
        self.size_combo = self._combo(box, self.v["size"], SIZE_PRESETS["kmeans"], readonly=False)
        self.size_combo.grid(row=2, column=1, sticky="ew", pady=6)
        self._inputs["size"] = (self.size_combo, "normal")

        # K-Means parameters, two per row so the card stays short and the space is used
        self.km = ttk.Frame(box)
        for col in (1, 3):
            self.km.columnconfigure(col, weight=1, uniform="km")
        self.km.columnconfigure(2, minsize=18)
        places = {"d": (0, 0), "k": (0, 2), "k_true": (1, 0), "max_iter": (1, 2), "tol": (2, 0)}
        labels = {"d": "Dimensions", "k": "Clusters K", "k_true": "True clusters",
                  "max_iter": "Max iterations", "tol": "Tolerance"}
        self.km_cells = {}
        for name, (r, c) in places.items():
            lab = ttk.Label(self.km, text=labels[name])
            ent = ttk.Entry(self.km, textvariable=self.v[name], width=8)
            lab.grid(row=r, column=c, sticky="w", padx=(0, 10), pady=6)
            ent.grid(row=r, column=c + 1, sticky="ew", pady=6)
            self._inputs[name] = (ent, "normal")
            self.km_cells[name] = (lab, ent)
        self.d_row, self.ktrue_row = self.km_cells["d"], self.km_cells["k_true"]
        self.km.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(2, 0))

        self.file_frame = ttk.Frame(box)
        self.file_frame.columnconfigure(0, weight=1)
        self.file_label = ttk.Label(self.file_frame, text="Points file (.csv / .npy)")
        self.file_label.grid(row=0, column=0, sticky="w", pady=(6, 0))
        entry = ttk.Entry(self.file_frame, textvariable=self.v["file"])
        entry.grid(row=1, column=0, sticky="ew")
        btn = ttk.Button(self.file_frame, text="Browse...", command=self._browse)
        btn.grid(row=1, column=1, padx=(6, 0))
        self._inputs["file"] = (entry, "normal")
        self._inputs["browse"] = (btn, "normal")
        self.file_frame.grid(row=4, column=0, columnspan=3, sticky="ew")

        self.info_label = ttk.Label(box, textvariable=self.v["info"], style="Muted.TLabel", wraplength=430,
                                    justify="left")
        self.info_label.grid(row=5, column=0, columnspan=3, sticky="ew", pady=(6, 0))
        theme.autowrap(self.info_label, box, 40)
        return box

    def _build_exec(self):
        ex = ttk.LabelFrame(self, text="2. Execution", padding=16)
        ex.columnconfigure(1, weight=1)
        self._field(ex, 0, "Mode", self._combo(ex, self.v["mode"], list(P.MODE_NAMES.values()), width=16),
                    "mode")
        self._field(ex, 1, "Workers", ttk.Spinbox(ex, from_=1, to=64, textvariable=self.v["workers"],
                                                            width=8), "workers")
        self._field(ex, 2, "Chunk size", self._combo(ex, self.v["chunk"], CHUNK_PRESETS, readonly=False,
                                                     width=12), "chunk")
        self._field(ex, 3, "Scheduling", self._combo(ex, self.v["sched"], list(P.SCHED_NAMES.values()), width=12),
                    "sched")
        self._field(ex, 4, "Repetitions", ttk.Spinbox(ex, from_=1, to=20, textvariable=self.v["reps"], width=8),
                    "reps")
        self._field(ex, 5, "Random seed", ttk.Entry(ex, textvariable=self.v["seed"], width=12), "seed")
        note = ttk.Label(ex, text="Every repetition uses seed + repetition number.", style="Muted.TLabel",
                         justify="left")
        note.grid(row=6, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        theme.autowrap(note, ex, 40)
        return ex

    def _build_experiment(self):
        et = ttk.LabelFrame(self, text="3. Experiment", padding=16)
        et.columnconfigure(0, weight=1)
        self._inputs["exp"] = (self._combo(et, self.v["exp"], list(P.EXPERIMENTS.values()), width=22), "readonly")
        self._inputs["exp"][0].grid(row=0, column=0, sticky="ew")
        self.help_label = ttk.Label(et, style="Muted.TLabel", wraplength=300, justify="left")
        self.help_label.grid(row=1, column=0, sticky="ew", pady=(6, 6))
        theme.autowrap(self.help_label, et, 40)
        self.opt = ttk.Frame(et)
        self.opt.grid(row=2, column=0, sticky="ew")
        self.opt.columnconfigure(1, weight=1)
        self.w_row = self._opt_row(0, "Workers list", self.v["wlist"], "wlist", "e.g. 1, 2, 4")
        self.c_row = self._opt_row(1, "Chunk sizes", self.v["clist"], "clist", "e.g. 100, 1000")
        self.f_row = self._opt_row(2, "Kill after N tasks", self.v["fault_after"], "fault_after", "empty = auto")
        self.base_cb = ttk.Checkbutton(self.opt, text="Include a sequential baseline run\n(needed to compute speedup)",
                                       variable=self.v["baseline"])
        self.base_cb.grid(row=3, column=0, columnspan=3, sticky="w", pady=(4, 0))
        self._inputs["baseline"] = (self.base_cb, "normal")
        self.restart_cb = ttk.Checkbutton(self.opt, text="Let Dask restart the killed worker\n(otherwise the others "
                                          "finish the job)", variable=self.v["restart"])
        self.restart_cb.grid(row=4, column=0, columnspan=3, sticky="w", pady=(4, 0))
        self._inputs["restart"] = (self.restart_cb, "normal")
        return et

    def _opt_row(self, row, label, var, name, hint):
        lab = ttk.Label(self.opt, text=label)
        ent = ttk.Entry(self.opt, textvariable=var)
        hnt = ttk.Label(self.opt, text=hint, style="Muted.TLabel")
        lab.grid(row=row, column=0, sticky="w", padx=(0, 8), pady=2)
        ent.grid(row=row, column=1, sticky="ew", pady=2)
        hnt.grid(row=row, column=2, sticky="w", padx=6)
        self._inputs[name] = (ent, "normal")
        return (lab, ent, hnt)

    def _build_bottom(self):
        box = ttk.LabelFrame(self, text="What will run", padding=12)
        box.columnconfigure(0, weight=1)
        cols = ("n", "what", "mode", "workers", "chunk", "sched", "reps")
        self.tree = ttk.Treeview(box, columns=cols, show="headings", height=4, selectmode="none")
        head = self.fonts["bold"]
        for c, text, w, anchor in (("n", "#", 36, "center"), ("what", "Step", 360, "w"), ("mode", "Mode", 90, "w"),
                                   ("workers", "Workers", 84, "center"), ("chunk", "Chunk size", 104, "e"),
                                   ("sched", "Scheduling", 104, "center"), ("reps", "Reps", 50, "center")):
            self.tree.heading(c, text=text)
            w = max(w, head.measure(text) + 22)
            self.tree.column(c, width=w, minwidth=w, anchor=anchor, stretch=(c == "what"))
        self.tree.grid(row=0, column=0, columnspan=2, sticky="nsew")
        box.rowconfigure(0, weight=1)
        self.summary = ttk.Label(box, text="", style="Muted.TLabel")
        self.summary.grid(row=1, column=0, sticky="w", pady=(6, 0))
        self.status = ttk.Label(box, text="", style="Err.TLabel", wraplength=700, justify="left")
        self.status.grid(row=2, column=0, sticky="w")
        btns = ttk.Frame(box)
        btns.grid(row=1, column=1, rowspan=2, sticky="e", padx=(10, 0))
        self.start_btn = ttk.Button(btns, text="Start", style="Accent.TButton", command=self._start)
        self.stop_btn = ttk.Button(btns, text="Stop", style="Stop.TButton", command=self.on_stop, state="disabled")
        self.start_btn.pack(side="left", padx=(0, 8))
        self.stop_btn.pack(side="left")
        return box

    # ------------------------------------------------------------------ logic
    def problem_key(self) -> str:
        names = {v: k for k, v in P.PROBLEM_NAMES.items()}
        return names.get(self.v["problem"].get(), "kmeans")

    def _key(self, table: dict, name: str, default: str) -> str:
        rev = {v: k for k, v in table.items()}
        return rev.get(self.v[name].get(), default)

    def read_form(self) -> P.ExperimentForm:
        """Reads every field. Raises ValueError with a message the user can act on."""
        f = P.ExperimentForm()
        f.problem = self.problem_key()
        f.source = self.v["source"].get()
        km = f.problem == "kmeans"
        f.size = P.parse_int(self.v["size"].get(), "Number of points" if km else "Number of simulations")
        if km:
            f.d = P.parse_int(self.v["d"].get(), "Dimensions d")
            f.k = P.parse_int(self.v["k"].get(), "Number of clusters K")
            f.k_true = P.parse_int(self.v["k_true"].get(), "True clusters")
            f.max_iter = P.parse_int(self.v["max_iter"].get(), "Max iterations")
            f.tol = P.parse_float(self.v["tol"].get(), "Tolerance")
        if f.source == "file":
            f.file_path = self.v["file"].get().strip()
            if km and f.file_path:
                info = self._inspect(f.file_path)
                f.file_rows = info["rows"]
        f.mode = self._key(P.MODE_NAMES, "mode", "multicore")
        f.workers = P.parse_int(self.v["workers"].get(), "Number of workers", 1, 64)
        f.chunk_size = P.parse_int(self.v["chunk"].get(), "Chunk size")
        f.scheduling = self._key(P.SCHED_NAMES, "sched", "dynamic")
        f.repetitions = P.parse_int(self.v["reps"].get(), "Repetitions", 1, 50)
        f.seed = P.parse_int(self.v["seed"].get(), "Random seed", 0)
        f.experiment = self._key(P.EXPERIMENTS, "exp", "single")
        if f.experiment in ("workers",):
            f.workers_list = P.parse_int_list(self.v["wlist"].get(), "Workers list")
            if max(f.workers_list) > 64:
                raise ValueError("Workers list: at most 64 workers")
        if f.experiment == "chunks":
            f.chunks_list = P.parse_int_list(self.v["clist"].get(), "Chunk sizes list")
        f.baseline = bool(self.v["baseline"].get())
        if f.experiment == "fault":
            txt = self.v["fault_after"].get().strip()
            f.fault_after = P.parse_int(txt, "Kill after N tasks") if txt else None
            f.fault_restart = bool(self.v["restart"].get())
        return f

    def _inspect(self, path: str) -> dict:
        info = self._file_info
        if info["path"] != path or info.get("mtime") != _mtime(path):
            rows, dims = P.inspect_points_file(path)
            self._file_info = {"path": path, "rows": rows, "dims": dims, "mtime": _mtime(path)}
        return self._file_info

    def _browse(self):
        km = self.problem_key() == "kmeans"
        types = ([("Points", "*.csv *.npy"), ("All files", "*.*")] if km
                 else [("Portfolio JSON", "*.json"), ("All files", "*.*")])
        path = filedialog.askopenfilename(title="Choose the points file" if km else "Choose the portfolio file",
                                          filetypes=types)
        if not path:
            return
        self.v["file"].set(path)
        self._describe_file()

    def _describe_file(self):
        path = self.v["file"].get().strip()
        if self.v["source"].get() != "file" or not path:
            self.v["info"].set(self._default_info())
            return
        try:
            if self.problem_key() == "kmeans":
                if self._file_info["path"] != path or self._file_info.get("mtime") != _mtime(path):
                    self.v["info"].set("Reading the file...")
                    self.update_idletasks()
                info = self._inspect(path)
                self.v["info"].set(f"{os.path.basename(path)}: {info['rows']:,} points x {info['dims']} dimensions")
            else:
                from problems import montecarlo_problem as mc
                p = mc.load_params(path)
                self.v["info"].set(f"{os.path.basename(path)}: {len(p['assets'])} assets ({', '.join(p['assets'])})")
            self.status.configure(text="")
        except ValueError as exc:
            self.v["info"].set("")
            self.status.configure(text=str(exc))

    def _default_info(self) -> str:
        if self.v["source"].get() == "generate":
            if self.problem_key() == "kmeans":
                return "Synthetic data: Gaussian blobs (standard deviation 1), centers uniform in [-10, 10]^d."
            return ("Default portfolio (problems/montecarlo_params.json): 4 assets (Equities, Bonds, Gold, "
                    "Real estate), 1-year horizon, simulated with correlated random scenarios.")
        return ""

    def _changed(self):
        self._update_layout()
        self._schedule_preview()

    def _update_layout(self):
        km = self.problem_key() == "kmeans"
        gen = self.v["source"].get() == "generate"
        exp = self._key(P.EXPERIMENTS, "exp", "single")
        self.size_label.configure(text="Points" if km else "Simulations")
        self.size_combo.configure(values=SIZE_PRESETS["kmeans" if km else "montecarlo"])
        if km:
            self.km.grid()
        else:
            self.km.grid_remove()
        for lab, ent in (self.d_row, self.ktrue_row):
            (lab.grid if gen else lab.grid_remove)()
            (ent.grid if gen else ent.grid_remove)()
        if gen:
            self.file_frame.grid_remove()
        else:
            self.file_frame.grid()
            self.file_label.configure(text="Points file (.csv / .npy)" if km else "Portfolio file (.json)")
        self.size_label.grid_remove() if (not gen and km) else self.size_label.grid()
        if not gen and km:
            self.size_combo.grid_remove()
        else:
            self.size_combo.grid()
        if gen:
            self.v["info"].set(self._default_info())
        elif self.v["file"].get().strip():
            self._describe_file()
        else:
            self.v["info"].set("")
        # which option rows apply to the chosen experiment
        for row, show in ((self.w_row, exp == "workers"), (self.c_row, exp == "chunks"), (self.f_row, exp == "fault")):
            for w in row:
                (w.grid if show else w.grid_remove)()
        (self.base_cb.grid if exp in ("workers", "chunks", "scheduling") else self.base_cb.grid_remove)()
        (self.restart_cb.grid if exp == "fault" else self.restart_cb.grid_remove)()
        extra = {"workers": " Choose 'Sequential' as the mode to sweep both parallel modes.",
                 "chunks": " Choose 'Sequential' as the mode to sweep both parallel modes."}.get(exp, "")
        self.help_label.configure(text=P.EXPERIMENT_HELP[exp] + extra)
        self._apply_states(exp)

    def _apply_states(self, exp=None):
        exp = exp or self._key(P.EXPERIMENTS, "exp", "single")
        off = {"mode": exp in ("compare", "scheduling", "fault"),
               "workers": exp == "workers",
               "chunk": exp in ("chunks", "loadbalance"),
               "sched": exp in ("scheduling", "loadbalance"),
               "reps": exp == "fault"}
        for name, (w, normal) in self._inputs.items():
            disabled = self.running or off.get(name, False)
            w.configure(state="disabled" if disabled else normal)

    def _schedule_preview(self):
        if self._preview_job:
            self.after_cancel(self._preview_job)
        self._preview_job = self.after(250, self.refresh_preview)

    def refresh_preview(self):
        self._preview_job = None
        for i in self.tree.get_children():
            self.tree.delete(i)
        try:
            plan = P.build_plan(self.read_form())
        except ValueError as exc:
            self.summary.configure(text="")
            self.status.configure(text=str(exc))
            return None
        self.status.configure(text="")
        for n, item in enumerate(plan, 1):
            c = item["config"]
            self.tree.insert("", "end", values=(n, item["label"], c.mode, c.n_workers if c.mode != "sequential" else 1,
                                               f"{c.chunk_size:,}", c.scheduling if c.mode != "sequential" else "-",
                                               c.repetitions))
        self.summary.configure(text=P.describe_plan(plan))
        return plan

    def _start(self):
        try:
            plan = P.build_plan(self.read_form())
        except ValueError as exc:
            self.status.configure(text=str(exc))
            messagebox.showerror("Cannot start", str(exc), parent=self)
            return
        self.status.configure(text="")
        self.on_start(plan)

    def set_running(self, running: bool):
        self.running = running
        self.start_btn.configure(state="disabled" if running else "normal")
        self.stop_btn.configure(state="normal" if running else "disabled")
        self._apply_states()


def _mtime(path):
    try:
        return os.path.getmtime(path)
    except OSError:
        return None

"""Shared live iteration plots and numerical console for studies and normal runs."""
from collections import deque
from pathlib import Path
import queue
import tkinter as tk
from tkinter import ttk
import time

from .cfd_study_live import LiveSolverFiles
from .cfd_live_progress import budget_progress, capsule_outcome, live_metrics, residual_target


class StudyIterationsFrame(ttk.Frame):
    def __init__(self, parent, *, standalone=False):
        super().__init__(parent)
        self.cases = {}
        self.reader = None
        self.dirty = True
        self.last_draw = 0
        self.standalone = standalone
        self.selected = tk.StringVar(master=self)
        self.follow = tk.BooleanVar(master=self, value=True)
        self.status = tk.StringVar(master=self, value="Waiting for a solver case.")
        controls = ttk.Frame(self)
        controls.pack(fill="x")
        ttk.Label(controls, text="Solver case:").pack(side="left")
        self.selector = ttk.Combobox(controls, textvariable=self.selected, state="readonly", width=65)
        self.selector.pack(side="left", fill="x", expand=True, padx=5)
        self.selector.bind("<<ComboboxSelected>>", self._choose)
        ttk.Checkbutton(controls, text="Follow newest case", variable=self.follow,
                        command=self._follow).pack(side="left")
        if standalone:
            controls.pack_forget()
        self.status_label = ttk.Label(self, textvariable=self.status, wraplength=1100)
        self.status_label.pack(fill="x", pady=4)
        self.forces = tk.StringVar(master=self)
        self.force_label = ttk.Label(self, textvariable=self.forces, wraplength=1100)
        self.force_label.pack(fill="x", pady=(0, 4))
        plot_parent = self
        self.wall_frame = None
        if standalone:
            from .cfd_wall_live_ui import LiveWallYPlusFrame
            self.live_tabs = ttk.Notebook(self)
            self.live_tabs.pack(fill="both", expand=True)
            plot_parent = self.flow_tab = ttk.Frame(self.live_tabs)
            self.wall_frame = LiveWallYPlusFrame(self.live_tabs)
            self.live_tabs.add(plot_parent, text="Coefficients, residuals and console")
            self.live_tabs.add(self.wall_frame, text="Wall y+")
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        self.figure = Figure(figsize=(10, 2.5), dpi=90, layout="constrained")
        self.axes = self.figure.subplots(1, 3)
        self.canvas = FigureCanvasTkAgg(self.figure, master=plot_parent)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        console_area = ttk.Frame(plot_parent)
        console_area.pack(fill="both", expand=True, pady=4)
        console_area.columnconfigure(0, weight=1)
        console_area.rowconfigure(1, weight=1)
        self.console_header_text = ""
        self.console_line_widths = deque(maxlen=5000)
        self.console_header = tk.Text(console_area, height=1, wrap="none", state="disabled",
                                      font="TkFixedFont", takefocus=False)
        self.console_header.grid(row=0, column=0, sticky="ew")
        self.console_header.bind("<MouseWheel>", lambda event: "break")
        self.console_header.bind("<Button-1>", lambda event: "break")
        self.console = tk.Text(console_area, height=10, wrap="none", state="disabled", font="TkFixedFont")
        self.console.grid(row=1, column=0, sticky="nsew")
        vertical = ttk.Scrollbar(console_area, orient="vertical", command=self.console.yview)
        vertical.grid(row=1, column=1, sticky="ns")
        self.console.configure(yscrollcommand=vertical.set)
        self.console_horizontal = ttk.Scrollbar(console_area, orient="horizontal", command=self.console.xview)
        self.console_horizontal.grid(row=2, column=0, sticky="ew")
        self.console.configure(xscrollcommand=self._scroll_console_header)
        ttk.Label(plot_parent, text="Preview shows up to 5,000 samples and console lines. Full history and logs stay in the run folder.",
                  wraplength=900).pack(anchor="w")
        self._draw()
        self.timer = self.after(250, self._poll)

    def reset(self):
        self.cases.clear()
        self.selector.configure(values=())
        self.selected.set("")
        self.reader = None
        self.forces.set("")
        if self.wall_frame is not None:
            self.wall_frame.clear_run()
        self.status.set("Waiting for a solver case.")
        self._console("", clear=True)
        self._draw()

    def register(self, info, *, finished=False):
        label = (info["point"] if info.get("manual") else
                 f"Case {info['number']} / {info['point']} / mesh {info['level']} / budget {info['budget']}")
        if info.get("transient"):
            label += f" / dt {info['time_step']:g} s"
        previous = next((key for key, case in self.cases.items()
                         if case["directory"] == info["directory"] and case["number"] == info["number"]), None)
        if previous is not None and previous != label:
            self.cases = {label if key == previous else key: value for key, value in self.cases.items()}
            if self.selected.get() == previous:
                self.selected.set(label)
        new = label not in self.cases
        self.cases[label] = {**self.cases.get(label, {}), **info, "finished": finished}
        self.selector.configure(values=tuple(self.cases))
        if not self.selected.get() or (new and self.follow.get()):
            self.selected.set(label)
            self._select()
        elif self.selected.get() == label:
            self._status()

    def _choose(self, _event=None):
        self.follow.set(False)
        self._select()

    def _follow(self):
        if self.follow.get() and self.cases:
            self.selected.set(next(reversed(self.cases)))
            self._select()

    def _select(self):
        info = self.cases.get(self.selected.get())
        self.force_config = info.get("force_config", info.get("wall_config", {})) if info else {}
        self.reader = LiveSolverFiles(Path(info["directory"]), numerical_console=True,
            transient=info.get("transient", False), history_filename=info.get("history_filename", "history.csv"),
            fresh_history=info.get("fresh_history", False), config=self.force_config,
            capsule=info.get("capsule", False)) if info else None
        self.forces.set("")
        if info and self.reader.force_multiplier is None:
            self.forces.set("Lift and drag in newtons are unavailable for this case's units or reference scaling.")
        if self.wall_frame is not None and info:
            self.wall_frame.watch(info["directory"], info.get("wall_config", {}), fresh=info.get("fresh_history", False))
        self._console("", clear=True)
        self.dirty = True
        self._draw()
        self.refresh()

    def selected_directory(self):
        info = self.cases.get(self.selected.get())
        return info["directory"] if info else None

    def _status(self):
        info = self.cases.get(self.selected.get())
        if not info:
            return
        state = "Running"
        if info.get("manual"):
            state = info.get("message", state)
        elif info.get("finished"):
            state = ("Cancelled" if info.get("cancelled") else
                     f"Solver exited with code {info['return_code']}; see study progress for convergence.")
        unit = "physical step" if info.get("transient") else "iteration"
        latest = f" / latest {unit} {self.reader.rows[-1]['iteration']:g}" if self.reader and self.reader.rows and not info.get("capsule") else ""
        mesh = "" if info.get("manual") else f" / mesh level {info['level']}"
        if info.get("cells") is not None:
            mesh += f" / cells (elements): {info['cells']:,}"
        if info.get("nodes") is not None:
            mesh += f" / nodes: {info['nodes']:,}"
        self.status.set(state + latest + mesh)

    def _console(self, text, *, clear=False):
        at_bottom = self.console.yview()[1] >= .99
        horizontal = self.console.xview()[0]
        self.console.configure(state="normal")
        if clear:
            self.console.delete("1.0", "end")
            self.console_header_text = ""
            self.console_line_widths.clear()
            horizontal = 0
        for line in text.splitlines():
            self.console_line_widths.append(len(line))
            if line.lstrip().startswith("|") and "Inner_Iter" in [column.strip() for column in line.split("|")]:
                self.console_header_text = line
        self.console.insert("end", text)
        lines = int(self.console.index("end-1c").split(".")[0])
        if lines > 5000:
            self.console.delete("1.0", f"{lines - 5000 + 1}.0")
        if at_bottom or clear:
            self.console.see("end")
        # Match the two text widgets' scroll widths so horizontal fractions align.
        header = self.console_header_text.ljust(max(self.console_line_widths, default=0))
        self.console_header.configure(state="normal")
        self.console_header.delete("1.0", "end")
        self.console_header.insert("1.0", header)
        self.console_header.configure(state="disabled")
        self.console.xview_moveto(horizontal)
        self.console_header.xview_moveto(self.console.xview()[0])
        self.console.configure(state="disabled")

    def _scroll_console_header(self, first, last):
        self.console_horizontal.set(first, last)
        self.console_header.xview_moveto(first)

    def refresh(self):
        changed = False
        if self.wall_frame is not None and self.wall_frame.winfo_ismapped():
            self.wall_frame.refresh_snapshot()
        if self.reader:
            text, changed = self.reader.poll()
            if text:
                self._console(text)
            self.dirty = self.dirty or changed
            if self.reader.header_error:
                self.forces.set(self.reader.header_error)
            if self.reader.rows and self.reader.force_multiplier is not None:
                latest = self.reader.rows[-1]
                if "lift_n" in latest and "drag_n" in latest:
                    config = self.force_config
                    note = " Euler excludes skin-friction drag." if config.get("SOLVER") in {"EULER", "INC_EULER"} else ""
                    scope = "All monitored surfaces" if self.cases[self.selected.get()].get("capsule") else "All monitored surfaces · 2D forces use the model's unit span"
                    self.forces.set(f"Lift {latest['lift_n']:.6g} N    ·    Drag {latest['drag_n']:.6g} N    ·    {scope}." + note)
                else:
                    self.forces.set("Lift and drag: waiting for a valid RefForce, CL and CD in solver history.")
            self._status()
        if self.dirty and time.monotonic() - self.last_draw >= .5:
            self._draw()
        return changed

    def _draw(self):
        for axis in self.axes:
            axis.clear()
        rows = list(self.reader.rows) if self.reader else []
        x = [row["iteration"] for row in rows]
        for key in ("cl", "cd", "cmz", "cm", "tavgcl", "tavgcd", "tavgcmz", "tavgcm"):
            if rows and key in rows[0]:
                self.axes[0].plot(x, [row.get(key, float("nan")) for row in rows], label=key.upper())
        names = {"rmsrho": "Density", "rmsrhou": "ρu", "rmsrhov": "ρv", "rmsrhow": "ρw",
                 "rmsrhoe": "Energy", "rmsp": "Pressure"}
        for key in (rows[0] if rows else {}):
            if key.startswith("rms"):
                self.axes[1].plot(x, [row.get(key, float("nan")) for row in rows], label=names.get(key, key))
        info = self.cases.get(self.selected.get(), {})
        if rows and info.get("manual") and not info.get("accuracy"):
            target = residual_target(self.force_config)
            if target is not None and self.axes[1].lines:
                self.axes[1].axhline(target, color="#546575", linestyle="--", linewidth=1, label=f"Target {target:g}")
        for key, label in (("lift_n", "Lift (N)"), ("drag_n", "Drag (N)")):
            if any(key in row for row in rows):
                self.axes[2].plot(x, [row.get(key, float("nan")) for row in rows], label=label)
        xlabel = "Physical step" if self.cases.get(self.selected.get(), {}).get("transient") else "Solver iteration"
        self.axes[0].set(xlabel=xlabel, ylabel="Aerodynamic coefficients")
        self.axes[1].set(xlabel=xlabel, ylabel="log10 RMS residual")
        self.axes[2].set(xlabel=xlabel, ylabel="Force (N)")
        if not self.axes[2].lines:
            self.axes[2].text(.5, .5, "Lift / drag unavailable\nRequires valid RefForce and supported scaling",
                              ha="center", va="center", transform=self.axes[2].transAxes, fontsize=8)
        for axis in self.axes:
            if axis.lines:
                if info.get("manual"):
                    axis.legend(fontsize=7, ncol=3, loc="lower center", bbox_to_anchor=(.5, 1),
                                handlelength=1.2, columnspacing=1, handletextpad=.4, frameon=False)
                    axis.grid(axis="y", alpha=.18)
                else:
                    axis.legend(fontsize=7)
        self.canvas.draw_idle()
        self.dirty = False
        self.last_draw = time.monotonic()

    def _poll(self):
        if self.winfo_ismapped():
            self.refresh()
        delay = 20 if self.reader and self.reader.catching_up and self.winfo_ismapped() else 250
        self.timer = self.after(delay, self._poll)

    def destroy(self):
        if self.timer is not None:
            self.after_cancel(self.timer)
            self.timer = None
        if self.canvas is not None:
            # The canvas has its own idle redraw in addition to our poll timer.
            # Cancel it before Tk deletes the registered Python command.
            from .workflow_ui import dispose_canvas
            dispose_canvas(self.canvas)
            self.canvas = None
        super().destroy()


class RunIterationsFrame(StudyIterationsFrame):
    """The same single-case display for a normal run, without study selectors."""
    phases = {
        "probing": "Checking SU2_CFD",
        "running": "SU2_CFD running",
        "canceling": "Stopping SU2_CFD",
        "unresolved": "Waiting for solver cleanup",
        "finalizing": "Finalizing run files",
    }

    def __init__(self, parent):
        super().__init__(parent, standalone=True)
        self.status_label.configure(font="TkHeadingFont")
        self.updates = None
        self.started = self.ended = self.last_sample = None
        self.budget_text = tk.StringVar(self)
        self.metrics = tk.StringVar(self)
        self.clock = tk.StringVar(self)
        summary = ttk.Frame(self)
        summary.pack(fill="x", before=self.force_label, pady=(0, 3))
        summary.columnconfigure(1, weight=1)
        ttk.Label(summary, textvariable=self.budget_text).grid(row=0, column=0, sticky="w")
        self.bar = ttk.Progressbar(summary, maximum=100, style="Whisper.Run.Horizontal.TProgressbar")
        self.bar.grid(row=0, column=1, sticky="ew", padx=(8, 12))
        ttk.Label(summary, textvariable=self.clock).grid(row=0, column=2, sticky="e")
        metrics = ttk.Label(summary, textvariable=self.metrics)
        metrics.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(3, 0))
        for label in (self.status_label, self.force_label, metrics):
            label.bind("<Configure>", lambda e: e.widget.configure(wraplength=max(1, e.width)))
        self.status.set("Start a run to watch coefficients, residuals and iteration values.")

    def _begin(self):
        self.reset()
        self.started = time.monotonic()
        self.ended = self.last_sample = None
        self.updates = None
        self.live_tabs.select(self.flow_tab)
        self.metrics.set("")
        self.clock.set("")
        self.budget_text.set("Preparing run")
        self.bar.stop()
        self.bar.configure(mode="indeterminate", value=0)
        self.bar.start(45)

    def begin_owned(self):
        self._begin()
        self.status.set("Checking saved settings and mesh")
        self.updates = queue.SimpleQueue()
        return self.updates

    def _sync_owned(self):
        while self.updates is not None:
            try:
                update = self.updates.get_nowait()
            except queue.Empty:
                break
            if isinstance(update, tuple):
                from .cfd_run import parse_config
                directory, raw = update
                self.start(directory / "native_case" / "case.cfg", parse_config(raw.decode("ascii")), capsule=True)
            else:
                self.phase(self.phases[update])

    def phase(self, message):
        info = self.cases.get(self.selected.get())
        if info is not None:
            info["message"] = message
        self.status.set(message)

    def start(self, path, config, *, accuracy=False, capsule=False):
        path = Path(path)
        if not capsule:
            self._begin()
        transient = config.get("TIME_DOMAIN") == "YES"
        suffix = ".csv" if accuracy or config.get("TABULAR_FORMAT", "CSV") == "CSV" else ".dat"
        history = config.get("CONV_FILENAME", "history").strip('"') + suffix
        budget = config.get("TIME_ITER" if transient else "ITER", "")
        if transient and config.get("MAX_TIME") and config.get("TIME_STEP"):
            from .cfd_time import physical_steps
            try:
                budget = physical_steps(config)
            except (ValueError, ZeroDivisionError, OverflowError):
                budget = ""
        self.register({"manual": True, "number": 1, "point": path.name, "level": 0,
            "directory": str(path.parent), "budget": budget,
            "transient": transient, "time_step": float(config.get("TIME_STEP", "0")) if transient else 0,
            "history_filename": history, "fresh_history": not capsule, "wall_config": dict(config),
            "accuracy": accuracy, "capsule": capsule,
            "message": "Starting SU2_CFD" if capsule else "Running with accuracy checks" if accuracy else "Running"})

    def _poll(self):
        self._sync_owned()
        super()._poll()

    def refresh(self):
        changed = super().refresh()
        if self.started is None:
            return
        now = self.ended or time.monotonic()
        elapsed = int(now - self.started)
        clock = f"Elapsed {elapsed // 3600:02d}:{elapsed // 60 % 60:02d}:{elapsed % 60:02d}"
        if self.reader is not None:
            info = self.cases[self.selected.get()]
            rows = self.reader.rows
            if changed and rows:
                self.last_sample = now
            if self.ended is None and self.last_sample is not None:
                clock += f"   ·   Last sample {int(now - self.last_sample)}s ago"
            percent, caption = budget_progress(rows, info["budget"], info["transient"])
            self.budget_text.set(caption)
            if percent is not None or self.ended is not None:
                if str(self.bar.cget("mode")) == "indeterminate":
                    self.bar.stop()
                self.bar.configure(mode="determinate", value=percent or 0)
            if self.reader.header_error:
                self.metrics.set("History unavailable. Check the run folder for solver diagnostics.")
            elif self.reader.invalid_sample:
                self.metrics.set("Non-finite solver output. Plots show the last valid samples.")
            elif rows:
                if changed:
                    self.metrics.set(live_metrics(rows, self.force_config,
                        transient=info["transient"], accuracy=info["accuracy"]))
            else:
                self.metrics.set("No iteration data recorded." if self.ended else "Waiting for the first iteration…")
        self.clock.set(clock)

    def progress(self, event):
        info = self.cases.get(self.selected.get())
        if info is not None:
            info["message"] = event.message + (f" / next check at {event.target}" if event.target else "")
            self._status()

    def finish(self, message):
        self.updates = None
        self.ended = time.monotonic()
        info = self.cases.get(self.selected.get())
        if info is not None:
            info.update(message=message, finished=True)
            if self.wall_frame is not None:
                self.wall_frame.refresh_snapshot(final=True)
            self.refresh()
            self._status()
        else:
            self.bar.stop()
            self.bar.configure(mode="determinate", value=0)
            self.budget_text.set("No iteration data")
            self.status.set(message)
            self.refresh()

    def finish_owned(self, task):
        # Fast runs can finish before Tk's first scheduled poll.
        self._sync_owned()
        if task.error:
            message = "Run stopped. " + task.error
        else:
            message = capsule_outcome(Path(task.result["directory"]), task.result["execution"])
        self.finish(message)
        self.diagnostic(message)
        return message

    def diagnostic(self, text):
        self._console(text.rstrip() + "\n")

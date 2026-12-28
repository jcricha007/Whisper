"""Embedded plots, numerical summaries, and paged data for CFD result tables."""

from __future__ import annotations

import csv
import math
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from .cfd_results import (CHORD_AXIS, COMPUTED_EFFICIENCY, SAMPLE_AXIS, ResultTable, describe_column,
                          export_summary, is_y_plus, normalized, plot_sample_indices, read_result_table,
                          summarize, y_plus_summary)
from .interactive_chart_ui import ChartPanel


PAGE_SIZE = 200


def display_number(value: float) -> str:
    return f"{value:.7g}" if math.isfinite(value) else "Unavailable"


class ResultTableFrame(ttk.Frame):
    """One viewer shared by the 2D and 3D View tab; reads files off the UI thread."""

    def __init__(self, parent, *, integrated=False):
        super().__init__(parent)
        self.integrated = integrated
        self.on_loaded = None
        self._retain_on_error = False
        self._retained_wall_only = False
        self._requested_signature = None
        self.table: ResultTable | None = None
        self.path: Path | None = None
        self._signature = None
        self._generation = 0
        self._loading = False
        self._wall_only = False
        self._keep_last = False
        self._events = queue.Queue()
        self._poll_id = None
        self._live_id = None
        self.page = 0
        self.indices: list[int] = []
        self.axis = tk.StringVar(master=self, value=SAMPLE_AXIS)
        self.preset = tk.StringVar(master=self, value="Lift and drag")
        self.window = tk.StringVar(master=self, value="100")
        self.chord_origin = tk.StringVar(master=self, value="0")
        self.chord_length = tk.StringVar(master=self, value="1")
        self.endpoints = tk.BooleanVar(master=self, value=False)
        self.live = tk.BooleanVar(master=self, value=False)
        self.message = tk.StringVar(master=self, value="Select a table or ASCII surface VTK, or use Load results.")
        self.page_label = tk.StringVar(master=self)
        self.metric_text = tk.StringVar(master=self, value="Latest aerodynamic coefficients appear here.")
        self.column_help = tk.StringVar(master=self)
        actions = ttk.Frame(self)
        actions.pack(fill="x", pady=(0, 4))
        self.load_button = ttk.Button(actions, text="Load results…", command=self.choose_table)
        self.load_button.pack(side="left")
        self.reload_button = ttk.Button(actions, text="Reload results", command=self.reload)
        self.reload_button.pack(side="left", padx=5)
        self.live_check = ttk.Checkbutton(actions, text="Auto-refresh (2 s)", variable=self.live,
                                         command=self._toggle_live)
        self.live_check.pack(side="left")
        ttk.Button(actions, text="Results readiness…", command=self.open_readiness).pack(side="left", padx=5)
        ttk.Button(actions, text="Wall loads…", command=self.open_wall_loads).pack(side="left", padx=5)
        ttk.Button(actions, text="Export statistics…", command=self.export_statistics).pack(side="right")
        ttk.Button(actions, text="Export data…", command=self.export_data).pack(side="right", padx=5)
        self.result_details = ttk.Frame(self)
        self.result_details.pack(fill="x")
        ttk.Label(self.result_details, textvariable=self.metric_text, font=("TkDefaultFont", 11, "bold"),
                  padding=(6, 7), wraplength=1050).pack(fill="x")

        if integrated:
            actions.pack_forget()

        controls = ttk.Frame(self)
        controls.pack(fill="x", pady=(0, 3))
        if integrated:
            self.result_details.pack_forget()
            self.details_button = ttk.Button(controls, text="Details", command=self._toggle_details)
            self.details_button.pack(side="right", padx=4)
        ttk.Label(self, textvariable=self.message, wraplength=1050).pack(side="bottom", fill="x")
        ttk.Label(controls, text="Plot").pack(side="left")
        self.preset_box = ttk.Combobox(controls, textvariable=self.preset, state="readonly", width=23)
        self.preset_box.pack(side="left", padx=(5, 12))
        self.preset_box.bind("<<ComboboxSelected>>", self._select_preset)
        ttk.Label(controls, text="X axis").pack(side="left")
        self.axis_box = ttk.Combobox(controls, textvariable=self.axis, state="readonly", width=22)
        self.axis_box.pack(side="left", padx=5)
        self.axis_box.bind("<<ComboboxSelected>>", lambda _event: self.redraw())
        self.endpoint_check = ttk.Checkbutton(controls, text="Last row per time step", variable=self.endpoints,
                                              command=self._sampling_changed)
        self.endpoint_check.pack(side="left", padx=8)
        self.chord_controls = ttk.Frame(self)
        self.chord_entries = []
        ttk.Label(self.chord_controls, text="Leading-edge x").pack(side="left")
        for variable in (self.chord_origin, self.chord_length):
            if variable is self.chord_length:
                ttk.Label(self.chord_controls, text="Chord length").pack(side="left", padx=(10, 0))
            chord_entry = ttk.Entry(self.chord_controls, textvariable=variable, width=20)
            self.chord_entries.append(chord_entry)
            chord_entry.pack(side="left", padx=5)
            chord_entry.bind("<Return>", lambda _event: self.redraw())
        for entry in self.chord_entries:
            entry.bind("<FocusOut>", lambda _event: self.redraw())
        ttk.Label(self.chord_controls, text="Mesh units; x/c = (x − leading-edge x) / chord").pack(side="left", padx=8)

        if integrated:
            self.tabs = parent
            chart_tab = ttk.Frame(self)
            chart_tab.pack(fill="both", expand=True)
            stats_tab, data_tab = ttk.Frame(parent), ttk.Frame(parent)
            parent.add(self, text="Plots")
            parent.add(stats_tab, text="Statistics")
            parent.add(data_tab, text="Data table")
            self.content = chart_tab
        else:
            self.tabs = ttk.Notebook(self)
            self.tabs.pack(fill="both", expand=True)
            chart_tab, stats_tab, data_tab = (ttk.Frame(self.tabs) for _ in range(3))
            self.tabs.add(chart_tab, text="Graphs")
            self.tabs.add(stats_tab, text="Metrics and stability")
            self.tabs.add(data_tab, text="Data table")
            self.content = self.tabs
        self.stats_tab, self.data_tab = stats_tab, data_tab
        stats_controls = ttk.Frame(stats_tab)
        stats_controls.pack(fill="x", pady=5)
        self.window_label = ttk.Label(stats_controls, text="Statistics: last")
        self.window_label.pack(side="left")
        entry = self.window_entry = ttk.Entry(stats_controls, textvariable=self.window, width=6)
        entry.pack(side="left", padx=5)
        entry.bind("<Return>", lambda _event: self.redraw())
        entry.bind("<FocusOut>", lambda _event: self.redraw())

        selector = self.selector = ttk.Frame(chart_tab)
        selector.pack(side="left", fill="y", padx=(0, 5))
        ttk.Label(selector, text="Select plotted columns").pack(anchor="w", pady=4)
        self.columns = tk.Listbox(selector, selectmode="extended", exportselection=False, width=23)
        self.columns.pack(side="left", fill="both", expand=True)
        scroll = ttk.Scrollbar(selector, orient="vertical", command=self.columns.yview)
        scroll.pack(side="right", fill="y")
        self.columns.configure(yscrollcommand=scroll.set)
        self.columns.bind("<<ListboxSelect>>", self._custom_selection)
        self.chart = ChartPanel(chart_tab, figsize=(8, 4), compact=integrated, dark=integrated,
                                toolbar_parent=controls if integrated else None)
        self.chart.frame.pack(side="left", fill="both", expand=True)
        ttk.Label(self, textvariable=self.column_help, wraplength=1050).pack(
            side="bottom", fill="x", pady=4, before=self.content)

        self.stats_note = ttk.Label(stats_tab, text=("Sample-weighted statistics over the last N selected rows. Std dev is population standard deviation. "
                                  "Mean change compares two adjacent full windows; unavailable until both exist. "
                                  "These measurements do not certify convergence."), wraplength=1000)
        self.stats_note.pack(fill="x", pady=6)
        stats_columns = ("column", "latest", "count", "mean", "std", "min", "max", "range", "change")
        self.stats_tree = self._tree(stats_tab, stats_columns)
        for column, heading in zip(stats_columns, ("Column", "Latest", "Valid samples", "Mean", "Std dev", "Minimum", "Maximum", "Range", "Mean change")):
            self.stats_tree.heading(column, text=heading)
            self.stats_tree.column(column, width=130 if column == "column" else 105, stretch=True)
        self.stats_tree.bind("<<TreeviewSelect>>", self._stats_help)

        pager = ttk.Frame(data_tab)
        pager.pack(fill="x", pady=5)
        ttk.Button(pager, text="First", command=lambda: self._set_page(0)).pack(side="left")
        ttk.Button(pager, text="Previous", command=lambda: self._set_page(self.page - 1)).pack(side="left", padx=5)
        ttk.Button(pager, text="Next", command=lambda: self._set_page(self.page + 1)).pack(side="left")
        ttk.Button(pager, text="Last", command=lambda: self._set_page(max(0, (len(self.indices) - 1) // PAGE_SIZE))).pack(side="left", padx=5)
        ttk.Label(pager, textvariable=self.page_label).pack(side="left", padx=12)
        self.data_tree = self._tree(data_tab, ())
        self.bind("<Destroy>", self._destroyed, add="+")
        self.clear()
        self._sync_column_selector()
        if integrated:
            self.endpoint_check.pack_forget()

    def _toggle_details(self):
        if self.result_details.winfo_manager():
            self.result_details.pack_forget()
            self.details_button.configure(text="Details")
        else:
            self.result_details.pack(fill="x", before=self.content)
            self.details_button.configure(text="Hide details")

    def open_readiness(self):
        from .results_readiness_ui import ResultsReadinessWindow
        ResultsReadinessWindow(self.winfo_toplevel(), self.table)

    def open_wall_loads(self):
        from .wall_loads_ui import open_wall_loads
        open_wall_loads(self.winfo_toplevel())

    @staticmethod
    def _tree(parent, columns):
        frame = ttk.Frame(parent)
        frame.pack(fill="both", expand=True)
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)
        tree = ttk.Treeview(frame, columns=columns, show="headings", selectmode="browse")
        tree.grid(row=0, column=0, sticky="nsew")
        vertical = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        horizontal = ttk.Scrollbar(frame, orient="horizontal", command=tree.xview)
        vertical.grid(row=0, column=1, sticky="ns")
        horizontal.grid(row=1, column=0, sticky="ew")
        tree.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        return tree

    def clear(self, message="Select a table or ASCII surface VTK, or use Load results."):
        self._generation += 1
        self._loading = False
        self._wall_only = False
        self._keep_last = False
        self._retain_on_error = False
        self._requested_signature = None
        self.table = None
        self.path = None
        self.indices = []
        self._signature = None
        self.chord_controls.pack_forget()
        if self.integrated and message == "Select a table or ASCII surface VTK, or use Load results.":
            message = "Choose a result from the file list, or use More > Add result file."
        self.message.set(message)
        self.metric_text.set("Latest aerodynamic coefficients appear here.")
        self.column_help.set("")
        self.columns.delete(0, "end")
        for tree in (self.stats_tree, self.data_tree):
            tree.delete(*tree.get_children())
        self.page_label.set("")
        self.chart.draw(lambda ax: ax.text(.5, .5, "Select a result to plot", ha="center", va="center", transform=ax.transAxes))

    def choose_table(self):
        selected = filedialog.askopenfilename(parent=self.winfo_toplevel(), title="Load CFD results",
                                              filetypes=(("Tables / SU2 wall output", "*.csv *.tsv *.vtk *.vtu"), ("All files", "*.*")))
        if selected:
            self.load(Path(selected), wall_only=False)

    def load(self, path: Path, *, force=False, wall_only=None, keep_last=False, retain_on_error=False):
        path = path.expanduser().resolve()
        wall_only = (self.path == path and self._wall_only) if wall_only is None else wall_only
        try:
            stat = path.stat()
            sources = self.table.source_paths if self.table is not None and self.path == path else ()
            from .cfd_results import force_config_stamp
            config_stamp = force_config_stamp(path) if path.suffix.lower() not in {".vtk", ".vtu"} and not keep_last else ()
            signature = ((stat.st_mtime_ns, stat.st_size), config_stamp,
                         *((source.stat().st_mtime_ns, source.stat().st_size) for source in sources))
        except OSError as exc:
            if (keep_last or retain_on_error) and self.table is not None:
                self._signature = None
                self.message.set(f"Waiting for accessible output: {exc} Showing previous saved snapshot: {self.table.path.name}.")
                return
            self.clear(f"Unable to read {path.name}: {exc}")
            return
        if not force and self.path == path and self._signature == signature and wall_only == self._wall_only:
            return
        if not force and self._loading and self._requested_signature == (path, signature, wall_only):
            return
        retained_wall_only = self._wall_only
        preserve = self.table is not None and (self.path == path or keep_last or retain_on_error)
        if not preserve:
            self.clear()
        self._retain_on_error = retain_on_error
        self._retained_wall_only = retained_wall_only
        self._requested_signature = (path, signature, wall_only)
        self.path = path
        self._wall_only = wall_only
        self._keep_last = keep_last
        self._generation += 1
        generation = self._generation
        self._loading = True
        self.message.set(f"Loading {path.name}…")
        events = self._events
        def worker():
            try:
                if keep_last:
                    from .cfd_wall_live import read_wall_snapshot
                    result = read_wall_snapshot(path)
                else:
                    result = read_result_table(path)
                if wall_only and result.y_plus is None:
                    raise ValueError("This table contains no y+ field. Select the viscous surface .vtk output; lift/drag history does not contain local wall y+.")
            except (OSError, ValueError) as exc:
                result = exc
            events.put((generation, result, signature, preserve))
        threading.Thread(target=worker, daemon=True).start()
        if self._poll_id is None:
            self._poll_id = self.after(75, self._poll)

    def _poll(self):
        self._poll_id = None
        while True:
            try:
                generation, result, signature, preserve = self._events.get_nowait()
            except queue.Empty:
                break
            if generation != self._generation:
                continue
            self._loading = False
            if isinstance(result, Exception):
                if self._retain_on_error and self.table is not None:
                    self.path = self.table.path
                    self._wall_only = self._retained_wall_only
                    self._signature = None
                    self.message.set(f"{result} Previous result retained: {self.path.name}.")
                    self._retain_on_error = False
                    continue
                if self._keep_last and self.table is not None:
                    self._signature = None
                    self.message.set(f"Latest output is not readable yet: {result} Showing previous saved snapshot: {self.table.path.name}.")
                    continue
                path = self.path
                wall_only = self._wall_only
                self.clear(f"Unable to load result: {result}")
                self.path = path
                self._wall_only = wall_only
            else:
                self._signature = signature
                if result.source_paths:
                    try:
                        self._signature = (*signature[:2], *((source.stat().st_mtime_ns, source.stat().st_size)
                                                          for source in result.source_paths))
                    except OSError:
                        self._signature = None
                retain_controls = preserve and not (self._retain_on_error and self.table is not None and self.table.path != result.path)
                self._retain_on_error = False
                self._accept_table(result, preserve=retain_controls)
                if self.on_loaded is not None:
                    self.on_loaded(result)
        if self._loading:
            self._poll_id = self.after(75, self._poll)

    def _accept_table(self, table: ResultTable, *, preserve=False):
        selected = self.selected_columns() if preserve else []
        self.table = table
        self.path = table.path
        if not preserve:
            self.endpoints.set(table.transient)
        self.endpoint_check.configure(state="normal" if table.transient else "disabled")
        if self.integrated:
            if table.transient:
                self.endpoint_check.pack(side="left", padx=8)
            else:
                self.endpoint_check.pack_forget()
        self.indices = table.indices(self.endpoints.get())
        self.window_entry.configure(state="disabled" if table.spatial else "normal")
        self.window_label.configure(text="Statistics: all" if table.spatial else "Statistics: last")
        self.stats_tree.heading("latest", text="Final point" if table.spatial else "Latest")
        self.stats_tree.heading("count", text="Valid points" if table.spatial else "Valid samples")
        if table.spatial:
            self.window.set(str(len(self.indices)))
            self.chord_controls.pack(fill="x", pady=(0, 5), before=self.content)
            if not preserve:
                try:
                    origin, chord = table.chord_extent()
                    self.chord_origin.set(f"{origin:.12g}")
                    self.chord_length.set(f"{chord:.12g}")
                except ValueError:
                    self.chord_origin.set("0")
                    self.chord_length.set("1")
                for entry in self.chord_entries:
                    entry.icursor(0)
                    entry.xview_moveto(0)
        elif not preserve:
            self.window.set("100")
            self.chord_controls.pack_forget()
        self.stats_note.configure(text=("Surface statistics use all selected points, equally weighted by point rather than surface area. The final point is not the maximum. These values do not certify convergence or mesh independence."
            if table.spatial else "Sample-weighted statistics over the last N selected rows. Std dev is population standard deviation. Mean change compares two adjacent full windows; unavailable until both exist. These measurements do not certify convergence."))
        self.columns.delete(0, "end")
        names = list(table.numeric)
        for name in names:
            self.columns.insert("end", name)
        axes = (SAMPLE_AXIS, CHORD_AXIS, *names) if table.spatial else (SAMPLE_AXIS, *names)
        self.axis_box.configure(values=axes)
        if not preserve or self.axis.get() not in axes:
            self.axis.set(table.default_axis(self.indices))
        groups = table.groups()
        self.preset_box.configure(values=(*groups, "Custom columns"))
        if selected:
            for i, name in enumerate(names):
                if name in selected:
                    self.columns.selection_set(i)
        else:
            self.preset.set(next(iter(groups), "Custom columns"))
            self._select_preset(redraw=False)
        identifiers = tuple(f"column-{i}" for i in range(len(table.headers) + 1))
        self.data_tree.configure(columns=identifiers)
        for identifier, name in zip(identifiers, ("#", *table.headers)):
            self.data_tree.heading(identifier, text=name)
            self.data_tree.column(identifier, width=125, minwidth=70, stretch=False)
        self.page = max(0, (len(self.indices) - 1) // PAGE_SIZE)
        self.redraw()

    def selected_columns(self):
        return [self.columns.get(i) for i in self.columns.curselection()]

    def _sync_column_selector(self):
        if self.integrated:
            if self.preset.get() == "Custom columns":
                self.selector.pack(side="left", fill="y", padx=(0, 5), before=self.chart.frame)
            else:
                self.selector.pack_forget()

    def _select_preset(self, _event=None, *, redraw=True):
        if self.table is None:
            return
        names = list(self.table.numeric)
        selected = self.table.groups().get(self.preset.get(), names[:1])
        self.columns.selection_clear(0, "end")
        for i, name in enumerate(names):
            if name in selected:
                self.columns.selection_set(i)
        self._sync_column_selector()
        if redraw:
            self.redraw()

    def _custom_selection(self, _event=None):
        self.preset.set("Custom columns")
        self._sync_column_selector()
        self.redraw()

    def _sampling_changed(self):
        if self.table is not None:
            self.indices = self.table.indices(self.endpoints.get())
            self.axis.set(self.table.default_axis(self.indices))
            self.page = max(0, (len(self.indices) - 1) // PAGE_SIZE)
            self.redraw()

    def _window(self):
        try:
            window = int(self.window.get())
            if window < 1:
                raise ValueError
            return window
        except ValueError:
            raise ValueError("Enter a positive whole number for the statistics window.") from None

    def redraw(self):
        table = self.table
        if table is None:
            return
        try:
            window = self._window()
        except ValueError as exc:
            self.message.set(str(exc))
            return
        self.indices = table.indices(self.endpoints.get())
        names = self.selected_columns()
        axis = self.axis.get()
        try:
            chord_x = table.chord_positions(float(self.chord_origin.get()), float(self.chord_length.get())) if axis == CHORD_AXIS else None
        except ValueError as exc:
            self.message.set(str(exc) if "Chord" in str(exc) or "Enter" in str(exc) else "Enter numeric leading-edge x and chord length.")
            return
        def draw(ax):
            for name in names:
                # Preserve gaps and break lines when an iteration axis resets.
                sampled = plot_sample_indices(table.numeric[name], self.indices)
                x = ([i + 1 for i in sampled] if axis == SAMPLE_AXIS else
                     [chord_x[i] for i in sampled] if chord_x is not None else [table.numeric[axis][i] for i in sampled])
                xp, yp = [], []
                for position, index in enumerate(sampled):
                    if not table.spatial and position and x[position] <= x[position - 1]:
                        xp.append(math.nan)
                        yp.append(math.nan)
                    xp.append(x[position])
                    yp.append(table.numeric[name][index])
                ax.plot(xp, yp, label=name, linewidth=1.3, linestyle="none" if table.spatial else "-",
                        marker="." if table.spatial or len(x) < 50 else None)
            ax.set_xlabel(axis)
            residuals = names and all(normalized(n).startswith(("rms", "maxres", "bgs")) for n in names)
            forces = names and all(normalized(n) in {"liftn", "dragn"} for n in names)
            ax.set_ylabel("Force (N)" if forces else "Wall y+ (dimensionless)" if names and all(is_y_plus(n) for n in names) else ("log10 residual (as written)" if residuals else "Value (source units)"))
            ax.set_title(table.path.name)
            ax.grid(True, alpha=.25)
            if names:
                ax.legend(loc="best", fontsize=8)
            else:
                ax.text(.5, .5, "Select one or more columns", ha="center", transform=ax.transAxes)
        self.chart.draw(draw)
        self.stats_tree.delete(*self.stats_tree.get_children())
        # Put aerodynamic results ahead of counters in the metrics tab while
        # the raw table retains the source column order.
        aerodynamic = {"cl", "lift", "cd", "drag", "csf", "ceff", "cmx", "cmy", "cmz", "cfx", "cfy", "cfz"}
        metric_names = sorted(table.numeric, key=lambda n: (
            0 if is_y_plus(n) or normalized(n) in aerodynamic or n == COMPUTED_EFFICIENCY else
            1 if normalized(n).startswith(("rms", "tavg")) else 2))
        for name in metric_names:
            values = table.numeric[name]
            stats = summarize(values, self.indices, len(self.indices) if table.spatial else window)
            self.stats_tree.insert("", "end", values=(name, display_number(stats.latest), stats.count,
                *(display_number(v) for v in (stats.mean, stats.standard_deviation, stats.minimum,
                                              stats.maximum, stats.spread, stats.mean_change))))
        highlights = []
        if table.y_plus:
            stats, percentile, invalid = y_plus_summary(table, self.indices)
            highlights.append(f"y+ all points: min {display_number(stats.minimum)} / max {display_number(stats.maximum)} / mean {display_number(stats.mean)} / P95 {display_number(percentile)}")
            highlights.append(f"Valid y+ points: {stats.count:,}/{len(self.indices):,}")
            if invalid:
                highlights.append(f"Invalid y+: {invalid:,} (excluded)")
        for aliases in (("Lift (N)",), ("Drag (N)",), ("CL", "Lift"), ("CD", "Drag"), ("CMz",), ("CMy",), ("CEff", COMPUTED_EFFICIENCY)):
            name = table.column(*aliases)
            if name:
                highlights.append(f"{name}: {display_number(table.numeric[name][self.indices[-1]])}")
        residual_names = table.groups().get("Residuals", [])
        residual_values = [table.numeric[n][self.indices[-1]] for n in residual_names]
        if residual_values:
            worst = max(residual_values) if all(math.isfinite(v) for v in residual_values) else math.nan
            highlights.append(f"Largest log10 residual: {display_number(worst)}")
        self.metric_text.set("   |   ".join(highlights) or ("Select Statistics for column statistics." if self.integrated else "Select Metrics and stability for column statistics."))
        mode = "all surface points; point-weighted" if table.spatial else ("last written row per physical step" if self.endpoints.get() and table.transient else "all written rows")
        warnings = " ".join(table.warnings)
        if len(self.indices) > 8000:
            warnings += " Plots use sampled extrema; statistics and exports use all selected rows."
        window_text = "all points" if table.spatial else f"last {min(window, len(self.indices)):,} samples"
        self.message.set(f"{table.path.name} • {len(table.rows):,} rows • {len(self.indices):,} selected ({mode}) • "
                         f"window: {window_text}. {warnings}")
        self.column_help.set(describe_column(names[0]) if len(names) == 1 else
                             "Choose a single plotted column or a metric row to read its definition. Coefficients are dimensionless; RefForce is not automatically a value in newtons.")
        if axis == CHORD_AXIS:
            self.column_help.set(self.column_help.get() + " Chord uses global mesh X; defaults use the surface X extent. Set actual chord/origin for other geometry. Points include both airfoil sides; they are not connected in file order.")
        self._set_page(self.page)

    def _stats_help(self, _event=None):
        selection = self.stats_tree.selection()
        if selection:
            self.column_help.set(describe_column(self.stats_tree.item(selection[0], "values")[0]))

    def _set_page(self, page):
        if self.table is None:
            return
        self.page = max(0, min(page, (len(self.indices) - 1) // PAGE_SIZE))
        start = self.page * PAGE_SIZE
        self.data_tree.delete(*self.data_tree.get_children())
        for index in self.indices[start:start + PAGE_SIZE]:
            self.data_tree.insert("", "end", values=(index + 1, *self.table.rows[index]))
        self.page_label.set(f"Rows {start + 1:,}–{min(start + PAGE_SIZE, len(self.indices)):,} of {len(self.indices):,} selected rows")

    def reload(self):
        if self.path is not None:
            self.load(self.path, force=True)

    def _toggle_live(self):
        if self._live_id is not None:
            self.after_cancel(self._live_id)
            self._live_id = None
        if self.live.get():
            self._live_id = self.after(2000, self._refresh_live)

    def _refresh_live(self):
        self._live_id = None
        if self.live.get():
            if self.path is not None and not self._loading:
                self.load(self.path)
            self._live_id = self.after(2000, self._refresh_live)

    def _export_path(self, title, suffix):
        if self.table is None:
            return None
        selected = filedialog.asksaveasfilename(parent=self.winfo_toplevel(), title=title,
            initialfile=f"{self.table.path.stem}_{suffix}.csv", defaultextension=".csv", filetypes=(("CSV", "*.csv"),))
        if not selected:
            return None
        path = Path(selected).resolve()
        if path == self.table.path:
            raise ValueError("Choose a different filename to preserve the solver output.")
        if path in self.table.source_paths:
            raise ValueError("Choose a different filename to preserve the surface source used by this plot.")
        return path

    def export_statistics(self):
        try:
            path = self._export_path("Export CFD statistics", "statistics")
            if path:
                export_summary(self.table, path, self.indices, self._window())
                self.message.set(f"Exported statistics to {path}")
        except (OSError, ValueError) as exc:
            messagebox.showerror("Unable to export statistics", str(exc), parent=self.winfo_toplevel())

    def export_data(self):
        try:
            path = self._export_path("Export selected CFD data", "selected")
            if path:
                derived = [name for name in self.table.numeric if name not in self.table.headers]
                chord_x = self.table.chord_positions(float(self.chord_origin.get()), float(self.chord_length.get())) if self.table.spatial and self.axis.get() == CHORD_AXIS else None
                with path.open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow((*self.table.headers, *derived, *((CHORD_AXIS,) if chord_x is not None else ())))
                    for index in self.indices:
                        writer.writerow((*self.table.rows[index], *(self.table.numeric[n][index] for n in derived),
                                         *((chord_x[index],) if chord_x is not None else ())))
                self.message.set(f"Exported {len(self.indices):,} selected rows to {path}")
        except (OSError, ValueError) as exc:
            messagebox.showerror("Unable to export data", str(exc), parent=self.winfo_toplevel())

    def _destroyed(self, event):
        if event.widget is self:
            self.on_loaded = None
            self._generation += 1
            for timer in (self._poll_id, self._live_id):
                if timer is not None:
                    self.after_cancel(timer)


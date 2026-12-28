"""Tk calibration-study editor and progress/results view for the CFD workspace."""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import queue
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText
import uuid

from .cfd_form_ui import WrappingRow
from .verify_ui import VerifyPage, actions, field, note, scroll_table
from .cfd_mesh import read_airfoil_file
from .cfd_run import parse_config, update_config
from .cfd_study import (PARAMETER_MODELS, Parameter, QUANTITIES, SignificantTolerance, StudyOptions, Tolerance,
                        MeshStudyEngine, StudyEngine, mesh_point_from_config, read_observations, rounded_significant)
from .cfd_study_run import Su2StudyBackend, execute_study, validate_study
from .cfd_study_help import coefficient_help, decimal_precision_help, significant_precision_help, setting_help, tolerance_help
from .cfd_study_setup import (capture_workspace, prepare_workspace, recover_legacy_setup,
                              recover_study_setup, restore_workspace)


class StudyFrame(ttk.Frame):
    def __init__(self, master, host, *, mesh_only: bool = False):
        super().__init__(master, padding=8)
        self.host = host
        self.mesh_only = mesh_only
        self.monitor_moment = tk.BooleanVar(value=False)
        self.running = False
        self._study_poll = None
        self.cancel = threading.Event()
        self.events = queue.Queue()
        self.result = None
        self.directory: Path | None = None
        self.loaded_report_path: Path | None = None
        self.figure_canvas = None
        self.overview_layout = None
        self.overview_axes = {}
        self.live_cases = []
        self.table_rows = {}
        self.case_previews = {}
        self.plot_dirty = False
        self.last_plot = 0.0
        self.message = tk.StringVar(value=(
            "Compare successive grids at one airfoil operating point." if mesh_only else
            "Fit selected turbulence inputs against measurements, then check the mesh and validation rows."))
        self.output = tk.StringVar()
        self.notes = tk.StringVar()
        self.data_summary = tk.StringVar(value="Minimum: alpha_deg and cl or cd. Moment is optional.")
        self.options = StudyOptions()
        self.settings: dict[str, tk.Variable] = {}
        self.tolerances: dict[tuple[str, str, str], tk.StringVar] = {}
        self.accuracy_mode = tk.StringVar(value="Tolerance values")
        self.decimal_places = {q: tk.StringVar(value=str(n)) for q, n in zip(QUANTITIES, (2, 4, 3))}
        self.significant_figures = {q: tk.StringVar(value="3") for q in QUANTITIES}
        self._significant_floors = dict(StudyOptions().significant_floors)
        self.significant_previews = {q: tk.StringVar() for q in QUANTITIES}
        self.precision_previews = {q: tk.StringVar() for q in QUANTITIES}
        self.tolerance_entries = {}
        self.parameters: dict[str, tuple] = {}
        toolbar = WrappingRow(self)
        toolbar.pack(fill="x", pady=(0, 3))
        title = "Mesh refinement" if mesh_only else "Mesh + flow study"
        toolbar.add(ttk.Label(toolbar, text=title, font=("TkDefaultFont", 13, "bold")))
        self.start_button = toolbar.add(ttk.Button(toolbar, text="Start study", command=self.start), gap=14)
        self.stop_button = toolbar.add(ttk.Button(toolbar, text="Cancel", state="disabled", command=self.stop))
        toolbar.add(ttk.Button(toolbar, text="Load setup", command=self.load_setup), align_right=True)
        toolbar.add(ttk.Button(toolbar, text="Save setup", command=self.save_setup))
        toolbar.add(ttk.Button(toolbar, text="Open results folder", command=self.open_results))
        note(self, variable=self.message)
        self.tabs = ttk.Notebook(self, style="Whisper.Verify.TNotebook")
        self.tabs.pack(fill="both", expand=True, pady=(5, 0))
        self.data_tab = VerifyPage(self.tabs)
        self.tabs.add(self.data_tab, text="Setup")
        if not mesh_only:
            self.fit_tab = VerifyPage(self.tabs)
            self.tabs.add(self.fit_tab, text="Data & fit")
        self.controls_tab = VerifyPage(self.tabs)
        self.limits_tab = VerifyPage(self.tabs)
        self.results_tab = ttk.Frame(self.tabs, padding=8)
        self.log_tab = ttk.Frame(self.tabs, padding=8)
        self.tabs.add(self.controls_tab, text="Accuracy")
        self.tabs.add(self.limits_tab, text="Limits")
        self.tabs.add(self.results_tab, text="Progress & results")
        self.tabs.add(self.log_tab, text="Run log")
        self._data_widgets()
        self._control_widgets()
        self._result_widgets()

    def _airfoil_page(self, target=None):
        if self.host.dimension.get() != "2D":
            self.host.dimension.set("2D")
            self.host._refresh_tabs()
        if self.host.dimension.get() != "2D":
            self.message.set("Finish the active operation before switching to 2D.")
            return
        if target is not None:
            self.host.notebook.select(target)

    def _data_widgets(self):
        files = self.data_tab.group("2D airfoil study", 0, span=2)
        field(files, "Airfoil coordinates", self.host.airfoil_file, browse=self.host._choose_airfoil)
        field(files, "SU2 executable", self.host.run_su2_executable,
              browse=lambda: self.host._choose_executable(self.host.run_su2_executable))
        field(files, "Results folder", self.output, browse=self.choose_output)
        note(files, "The study captures the current 2D Mesh and Cases & studies settings at launch. "
             "Each study gets its own subfolder.")
        links = actions(files, ("Switch to 2D", self._airfoil_page),
                        ("Edit 2D mesh", lambda: self._airfoil_page(self.host.mesh_tab)),
                        ("Edit 2D case", lambda: self._airfoil_page(self.host.run_tab)))
        self.dimension_button = links["Switch to 2D"]
        def dimension(*_):
            active = self.host.dimension.get() == "2D"
            self.dimension_button.configure(text="2D active" if active else "Switch to 2D",
                                            state="disabled" if active else "normal")
        token = self.host.dimension.trace_add("write", dimension)
        self.bind("<Destroy>", lambda event: self.host.dimension.trace_remove("write", token)
                  if event.widget is self else None, add="+")
        dimension()
        execution = self.data_tab.group("Execution", 1, span=2)
        from .cfd_execution_ui import OpenMPControls
        self.openmp_controls = OpenMPControls(execution, self.host.run_openmp_enabled, self.host.run_threads)
        self.openmp_controls.pack(fill="x", pady=2)
        notes = self.data_tab.group("Mesh checks" if self.mesh_only else "Calibration plan", 2, span=2)
        if self.mesh_only:
            note(notes, "Refine coarse, medium and fine grids until lift and drag pass the accuracy checks. "
                 "Viscous cases also check wall y+. The study saves the selected mesh, configuration and report.")
            ttk.Checkbutton(notes, text="Also require moment (CMz) grid convergence",
                            variable=self.monitor_moment).pack(anchor="w", pady=5)
            field(notes, "Study notes", self.notes)
        else:
            note(notes, "Select a RANS model in the 2D case. In Data & fit, import a CSV and select the inputs to fit. "
                 "Transient studies compare time-averaged forces.")
            actions(notes, ("Set up data & fit", lambda: self.tabs.select(self.fit_tab)))
        self.data_tab.finish()
        if self.mesh_only:
            return
        body = self.fit_tab.group("Experimental data", 0, span=2)
        actions(body, ("Import experimental CSV", self.import_csv), ("Check data", self.check_data),
                ("Save CSV template", self.save_template))
        note(body, "Include alpha_deg and cl or cd. Optional columns are cm, mach, re, cl_tol, cd_tol, cm_tol, split and name. "
             "Use split=validation to reserve a row. Leave unknown coefficients blank.")
        self.data = ScrolledText(body, height=6, width=1, wrap="none")
        self.data.pack(fill="x", pady=(3, 0))
        horizontal = ttk.Scrollbar(body, orient="horizontal", command=self.data.xview)
        horizontal.pack(fill="x")
        self.data.configure(xscrollcommand=horizontal.set)
        self.data.insert("1.0", "alpha_deg,cl,cd,mach,re,split\n")
        note(body, variable=self.data_summary)
        note(body, "Missing Mach and Re use case values. For incompressible flow omit Mach. Re sets the speed. "
             "Row tolerances are absolute. Record the data source, trip conditions and basis for fit bounds below.")
        field(body, "Source & conditions", self.notes)
        body = self.fit_tab.group("Calibration inputs", 1, span=2)
        note(body, "Only enable uncertain physical inputs. The case fixes the solver family and operating conditions.")
        table = ttk.Frame(body)
        table.pack(fill="x")
        table.columnconfigure(1, weight=1)
        for col, label in enumerate(("Fit", "SU2 parameter", "Initial", "Lower", "Upper", "Log")):
            ttk.Label(table, text=label).grid(row=0, column=col, sticky="w", padx=4)
        defaults = {"FREESTREAM_NU_FACTOR": (3, .1, 20),
                    "FREESTREAM_TURBULENCEINTENSITY": (.05, .0001, .1),
                    "FREESTREAM_TURB2LAMVISCRATIO": (10, .1, 100)}
        self.parameter_widgets = {}
        for row, (key, numbers) in enumerate(defaults.items(), 1):
            enabled, log = tk.BooleanVar(value=key == "FREESTREAM_NU_FACTOR"), tk.BooleanVar(value=True)
            variables = [tk.StringVar(value=str(value)) for value in numbers]
            self.parameters[key] = (enabled, *variables, log)
            widgets = [ttk.Checkbutton(table, variable=enabled)]
            widgets[0].grid(row=row, column=0)
            ttk.Label(table, text=key, wraplength=260).grid(row=row, column=1, sticky="w", padx=4)
            for column, variable in enumerate(variables, 2):
                widget = ttk.Entry(table, textvariable=variable, width=9)
                widget.grid(row=row, column=column, padx=4, pady=3)
                widgets.append(widget)
            widget = ttk.Checkbutton(table, variable=log)
            widget.grid(row=row, column=5)
            widgets.append(widget)
            self.parameter_widgets[key] = widgets
        self._parameter_model = self.host.run_values["KIND_TURB_MODEL"].get()
        model_traces = [(self.host.run_values[key], self.host.run_values[key].trace_add("write", self._update_model_inputs))
                        for key in ("SOLVER", "KIND_TURB_MODEL")]
        def remove_model_traces(event):
            if event.widget is self:
                for variable, trace in model_traces:
                    variable.trace_remove("write", trace)
        self.bind("<Destroy>", remove_model_traces, add=True)
        self._update_model_inputs()
        actions(body, ("Select inputs for current model", self.model_defaults))
        note(body, "SA and SA_NEG use the freestream nu factor. SST uses turbulence intensity and viscosity ratio. "
             "Enter intensity as a fraction. One coefficient can fit one input. Multiple points help test transfer.")
        self.fit_tab.finish()

    def _update_model_inputs(self, *_args):
        model = self.host.run_values["KIND_TURB_MODEL"].get()
        rans = self.host.run_values["SOLVER"].get() in {"RANS", "INC_RANS"}
        changed = model != self._parameter_model
        for key, widgets in self.parameter_widgets.items():
            available = rans and model in PARAMETER_MODELS[key]
            for widget in widgets:
                widget.configure(state="normal" if available else "disabled")
            if changed and model not in PARAMETER_MODELS[key]:
                self.parameters[key][0].set(False)
        if changed and rans and not any(row[0].get() for row in self.parameters.values()):
            key = "FREESTREAM_TURBULENCEINTENSITY" if model == "SST" else "FREESTREAM_NU_FACTOR"
            self.parameters[key][0].set(True)
            self.parameters[key][1].set(self.host.run_values[key].get())
        self._parameter_model = model

    def _control_widgets(self):
        self.accuracy_help_buttons = {}
        body = self.controls_tab.group("Convergence targets", 0, span=2)
        note(body, "A case can stop when its accuracy checks pass. Reaching a limit alone does not establish convergence.")
        choice = ttk.Frame(body)
        choice.pack(anchor="w", pady=(0, 8))
        ttk.Label(choice, text="Accuracy input").pack(side="left", padx=(0, 8))
        self.accuracy_selector = ttk.Combobox(choice, textvariable=self.accuracy_mode, state="readonly",
            values=("Tolerance values", "Decimal places", "Significant figures"), width=22)
        self.accuracy_selector.pack(side="left")
        accuracy = ttk.Frame(body)
        accuracy.pack(fill="x")
        self.decimal_panel = precision = ttk.Frame(accuracy)
        self.tolerance_panel = ttk.Frame(accuracy)
        self.significant_panel = ttk.Frame(accuracy)
        for col, label in enumerate(("Output", "Decimal places", "Example")):
            ttk.Label(precision, text=label).grid(row=0, column=col, sticky="w", padx=4)
        for row, q in enumerate(QUANTITIES, 1):
            ttk.Label(precision, text=q.upper()).grid(row=row, column=0, padx=4)
            ttk.Entry(precision, textvariable=self.decimal_places[q], width=5).grid(
                row=row, column=1, padx=4, pady=3)
            ttk.Label(precision, textvariable=self.precision_previews[q]).grid(row=row, column=2, sticky="w", padx=4)
        button = self._accuracy_help_button(precision, "Decimal-place precision", decimal_precision_help(mesh_only=self.mesh_only))
        button.grid(row=0, column=3, padx=4)
        self.accuracy_help_buttons["decimal_places"] = button
        decimal_note = ("Choose precision separately for lift, drag and optional moment. "
                        "Residual and mesh checks still apply.")
        if not self.mesh_only:
            decimal_note += " Experimental fit allowances are retained from tolerance mode and any CSV overrides."
        ttk.Label(precision, text=decimal_note, wraplength=530).grid(
            row=4, column=0, columnspan=4, sticky="w", pady=6)
        for col, label in enumerate(("Output", "Significant figures", "Example grid allowance")):
            ttk.Label(self.significant_panel, text=label).grid(row=0, column=col, sticky="w", padx=4)
        for row, q in enumerate(QUANTITIES, 1):
            ttk.Label(self.significant_panel, text=q.upper()).grid(row=row, column=0, padx=4)
            ttk.Entry(self.significant_panel, textvariable=self.significant_figures[q],
                        width=5).grid(row=row, column=1, padx=4, pady=3)
            ttk.Label(self.significant_panel, textvariable=self.significant_previews[q]).grid(
                row=row, column=2, sticky="w", padx=4)
        button = self._accuracy_help_button(self.significant_panel, "Significant-figure precision",
                                            significant_precision_help(mesh_only=self.mesh_only))
        button.grid(row=0, column=3, padx=4)
        self.accuracy_help_buttons["significant_figures"] = button
        precision_note = ("Choose precision separately for lift, drag and optional moment. "
                "Run stability allowance is one tenth of the grid allowance. Residual and mesh checks still apply.")
        if not self.mesh_only:
            precision_note += " Experimental fit allowances are retained from tolerance mode and any CSV overrides."
        ttk.Label(self.significant_panel, text=precision_note, wraplength=530).grid(
            row=4, column=0, columnspan=4, sticky="w", pady=6)
        table = ttk.Frame(self.tolerance_panel)
        table.pack(fill="x")
        groups = ("grid", "iteration") if self.mesh_only else ("fit", "grid", "iteration")
        headings = ("Output", "Grid abs", "Grid rel", "Run abs", "Run rel") if self.mesh_only else (
            "Output", "Fit abs", "Fit rel", "Grid abs", "Grid rel", "Run abs", "Run rel")
        for col, label in enumerate(headings):
            ttk.Label(table, text=label).grid(row=0, column=col, padx=6)
        for row, q in enumerate(QUANTITIES, 1):
            output = ttk.Frame(table)
            output.grid(row=row, column=0)
            ttk.Label(output, text=q.upper()).pack(side="left")
            self.accuracy_help_buttons[q] = self._accuracy_help_button(
                output, f"{q.upper()} coefficient", coefficient_help(q, mesh_only=self.mesh_only))
            self.accuracy_help_buttons[q].pack(side="left", padx=(4, 0))
            for group_index, group in enumerate(groups):
                tol = getattr(self.options, group)[q]
                for index, part in enumerate(("absolute", "relative")):
                    variable = tk.StringVar(value=str(getattr(tol, part)))
                    self.tolerances[(group, q, part)] = variable
                    cell = ttk.Frame(table)
                    cell.grid(row=row, column=1 + 2 * group_index + index, padx=4, pady=3)
                    entry = ttk.Entry(cell, textvariable=variable, width=8)
                    entry.pack(side="left")
                    self.tolerance_entries[(group, q, part)] = entry
                    title = f"{q.upper()} — {dict(fit='Fit', grid='Grid', iteration='Run')[group]} {part} tolerance"
                    button = self._accuracy_help_button(cell, title,
                        tolerance_help(group, part, q, mesh_only=self.mesh_only))
                    button.pack(side="left", padx=(3, 0))
                    self.accuracy_help_buttons[(group, q, part)] = button
        for q in QUANTITIES:
            self.decimal_places[q].trace_add("write", lambda *_args, q=q: self._update_decimal_preview(q))
            self._update_decimal_preview(q)
            self.significant_figures[q].trace_add("write", lambda *_args, q=q: self._update_significant_preview(q))
            self._update_significant_preview(q)
        explanation = ("Threshold = absolute + relative × |CFD coefficient|; relative 0.01 means 1%.\n"
                       "CL and CD are monitored; CM is included only when selected in Setup.\n"
                       "Run stability tolerance must be ≤10% of grid tolerance. No experimental fit tolerance is used.\n"
                       "Two successive triplets must pass. Domain size stays fixed; check farfield sensitivity separately."
                       if self.mesh_only else
                       "Threshold = absolute + relative × |coefficient|; relative 0.01 means 1%.\n"
                  "Cm is used only where supplied. Run stability always monitors CL and CD.\n"
                  "Grid tolerance is also capped at 25% of each fit tolerance; run tolerance must be ≤10% of that grid limit.\n"
                  "Mesh acceptance requires two passing rolling triplets. GCI uses measured node-count ratios; flat sequences\n"
                  "use a conservative range check. Domain size remains fixed: check farfield sensitivity separately.")
        note(self.tolerance_panel, explanation.replace("\n", " "))
        self.accuracy_mode.trace_add("write", lambda *_args: self._update_accuracy_mode())
        self._update_accuracy_mode()
        fields = [
            ("residual_log10", "RMS residual threshold (log10)", "All RMS residuals must be at or below this value; more negative is stricter."),
            ("residual_reduction", "Required residual reduction (orders)", "Unless the residual starts below the absolute threshold."),
            ("stability_window", "Force stability window (iterations)", "Compares two windows and bounds recent peak-to-peak oscillation."),
            ("convergence_check_interval", "Convergence check interval (iterations)", "Default 100. Larger intervals reduce pauses; smaller intervals can accept convergence sooner."),
            ("refinement_ratio", "Mesh spacing refinement ratio", "Refines surface, volume and wall spacing; keeps layer thickness."),
            ("max_y_plus", "Maximum wall y+", "Required for viscous flow; ignored for Euler. 1 suits wall-resolved RANS."),
            ("max_iterations", "Maximum iterations per case", "One total ceiling. Checks use the selected interval; accepted cases stop early."),
            ("max_time_levels", "Maximum time-step levels", "Transient only: at least four; each run uses the same physical duration."),
            ("time_refinement_ratio", "Time-step refinement ratio", "Transient only: divides the time step by 2–4; checks temporal uncertainty."),
            ("fd_step", "Finite-difference step (normalized)", "Fraction of parameter range, in log space when enabled."),
            ("workers", "Concurrent operating points", "CPU demand is workers × MPI processes × OpenMP threads from Run; serial mode uses one process."),
            ("max_evaluations", "Maximum calibration evaluations", "Across all calibration cycles; each evaluates all training rows."),
            ("max_levels", "Maximum mesh levels", "At least four; initial and final stages share the generated family."),
            ("max_mesh_cycles", "Maximum calibration / verification cycles", "A finer final mesh triggers recalibration."),
            ("max_cells", "Maximum mesh cells", "Checked after generation; meshing itself cannot be interrupted."),
            ("case_timeout_s", "Maximum seconds per case", "Includes any saved-solution continuations."),
            ("total_timeout_s", "Maximum seconds per study", "Includes meshing, solves, calibration and verification."),
        ]
        if self.mesh_only:
            fields = [field for field in fields if field[0] not in {"fd_step", "workers", "max_evaluations", "max_mesh_cycles"}]
            fields = [(key, label, "At least four; rolling triplets continue until convergence." if key == "max_levels" else
                       "Caps total iterations per case. Each case must pass before mesh assessment." if key == "max_iterations" else
                       "Includes meshing and solves." if key == "total_timeout_s" else help_text)
                      for key, label, help_text in fields]
        stability = self.controls_tab.group("Residuals & force stability", 1)
        grid = self.controls_tab.group("Mesh & wall checks", 1, 1)
        limits = self.limits_tab.group("Run limits", 0)
        meshes = self.limits_tab.group("Mesh limits", 0, 1)
        calibration = None if self.mesh_only else self.limits_tab.group("Calibration budget", 1, span=2)
        self.limit_widgets = {}
        for key, label, help_text in fields:
            if key in {"residual_log10", "residual_reduction", "stability_window", "convergence_check_interval"}:
                controls = stability
            elif key in {"refinement_ratio", "max_y_plus"}:
                controls = grid
            elif key in {"max_levels", "max_cells", "max_time_levels", "time_refinement_ratio"}:
                controls = meshes
            elif key in {"fd_step", "workers", "max_evaluations", "max_mesh_cycles"}:
                controls = calibration
            else:
                controls = limits
            row = controls.grid_size()[1]
            controls.columnconfigure(0, weight=1)
            variable = tk.StringVar(value=str(getattr(self.options, key)))
            self.settings[key] = variable
            label_widget = ttk.Label(controls, text=label, wraplength=235)
            label_widget.grid(row=row, column=0, sticky="w", pady=(6, 1))
            entry = ttk.Entry(controls, textvariable=variable, width=10)
            entry.grid(row=row, column=1, padx=5)
            button = self._accuracy_help_button(controls, label, setting_help(key, mesh_only=self.mesh_only))
            button.grid(row=row, column=2)
            self.accuracy_help_buttons[key] = button
            explanation = ttk.Label(controls, text=help_text, wraplength=370)
            explanation.grid(row=row+1, column=0, columnspan=3, sticky="w", pady=(0, 6))
            self.limit_widgets[key] = (label_widget, entry, button, explanation)
        key = "initialize_from_previous_mesh"
        self.settings[key] = tk.BooleanVar(value=self.options.initialize_from_previous_mesh)
        row = grid.grid_size()[1]
        self.previous_mesh_toggle = ttk.Checkbutton(grid,
            text="Initialize from previous mesh solution", variable=self.settings[key])
        self.previous_mesh_toggle.grid(row=row, column=0, columnspan=2, sticky="w", pady=4)
        button = self._accuracy_help_button(grid, "Initialize from previous mesh solution",
                                            setting_help(key, mesh_only=self.mesh_only))
        button.grid(row=row, column=2)
        self.accuracy_help_buttons[key] = button
        ttk.Label(grid, text="Reuse a compatible, converged solution on a coarser mesh.",
                  wraplength=370).grid(row=row+1, column=0, columnspan=3, sticky="w", pady=4)
        self.time_note = note(self.controls_tab.group("Time integration", 2, span=2))
        self.controls_tab.finish()
        self.limits_tab.finish()
        time_variable = self.host.run_values["TIME_DOMAIN"]
        time_trace = time_variable.trace_add("write", self._update_time_controls)
        def remove_time_trace(event):
            if event.widget is self:
                time_variable.trace_remove("write", time_trace)
        self.bind("<Destroy>", remove_time_trace, add=True)
        self._update_time_controls()

    def _update_time_controls(self, *_args):
        transient = self.host.run_values["TIME_DOMAIN"].get() == "YES"
        for key, widgets in self.limit_widgets.items():
            temporal = key in {"max_time_levels", "time_refinement_ratio"}
            steady = key in {"max_iterations", "convergence_check_interval"}
            active = (transient if temporal else not transient if steady else True)
            for widget in widgets:
                if temporal:
                    widget.grid() if transient else widget.grid_remove()
            widgets[1].configure(state="normal" if active else "disabled")
        self.limit_widgets["stability_window"][0].configure(text="Average stability window (physical steps)" if transient else "Force stability window (iterations)")
        self.limit_widgets["stability_window"][3].configure(text="Compares post-start running averages; physical duration stays fixed during time-step refinement." if transient else "Compares two windows and bounds recent peak-to-peak oscillation.")
        self.previous_mesh_toggle.configure(state="disabled" if transient else "normal")
        if transient:
            self.settings["initialize_from_previous_mesh"].set(False)
        self.time_note.configure(text=("Transient studies use the physical time step, duration, inner iteration limit and startup exclusion from Run. "
            "Each mesh and time-step level starts from freestream. Every step must converge; force averages and two successive time-step triplets must pass. "
            "Instantaneous forces may oscillate. Choose enough post-start duration to cover the flow's cycles; averages are not a general uncertainty estimate for random turbulence."
            if transient else "Steady studies compare settled force coefficients. Select Transient in Run to study time-averaged forces."))

    def _accuracy_help_button(self, parent, title, text):
        return ttk.Button(parent, text="?", width=3,
                          command=lambda: messagebox.showinfo(title, text, parent=self))

    def _result_widgets(self):
        controls = WrappingRow(self.results_tab)
        controls.pack(fill="x")
        controls.add(ttk.Button(controls, text="Load report", command=self.load_report))
        controls.add(ttk.Button(controls, text="View selected case", command=self.show_case))
        if not self.mesh_only:
            controls.add(ttk.Button(controls, text="Transfer fit to 3D", command=self.transfer_fit))
        self.plot_mode = tk.StringVar(value="Grid refinement" if self.mesh_only else "Experimental comparison")
        selector = ttk.Combobox(controls, textvariable=self.plot_mode, state="readonly", width=27,
                               values=("Grid refinement", "Mesh coefficients", "Individual iterations") if self.mesh_only else
                               ("Experimental comparison", "Grid refinement", "Mesh coefficients", "Calibration error", "Individual iterations"))
        controls.add(selector, align_right=True)
        selector.bind("<<ComboboxSelected>>", lambda e: self.plot())
        columns = ("point", "level", "cells", "nodes", "q", "cfd", "yplus", "status") if self.mesh_only else ("point", "split", "q", "exp", "cfd", "error", "pass")
        labels = ("Point", "Mesh level", "Cells (elements)", "Nodes", "Output", "CFD", "Maximum y+", "Case status") if self.mesh_only else (
            "Point", "Use", "Output", "Experiment", "CFD", "Error", "Within tolerance")
        self.overview = ttk.Frame(self.results_tab)
        self.overview.pack(fill="both", expand=True)
        widths = (110, 90, 125, 75, 70, 90, 100, 105) if self.mesh_only else (110, 90, 75, 95, 85, 85, 120)
        table = ttk.Frame(self.overview)
        table.pack(fill="x", pady=3)
        self.results = scroll_table(table, list(zip(columns, labels, widths)), height=5)
        self.plot_frame = ttk.Frame(self.overview)
        self.plot_frame.pack(fill="both", expand=True)
        self._iteration_view = None
        self.console = ScrolledText(self.log_tab, width=1, height=8, wrap="word", state="disabled")
        self.console.pack(fill="both", expand=True)

    @property
    def iteration_view(self):
        if self._iteration_view is None:
            from .cfd_study_live_ui import StudyIterationsFrame
            self._iteration_view = StudyIterationsFrame(self.results_tab)
        return self._iteration_view

    def _log(self, text):
        self.console.configure(state="normal")
        self.console.insert("end", text + "\n")
        self.console.see("end")
        self.console.configure(state="disabled")

    def choose_output(self):
        path = filedialog.askdirectory(parent=self, title="Study results parent folder")
        if path:
            self.output.set(path)

    def import_csv(self):
        path = filedialog.askopenfilename(parent=self, filetypes=(("CSV", "*.csv"),))
        if path:
            try:
                text = Path(path).read_text(encoding="utf-8-sig")
                self.data.delete("1.0", "end")
                self.data.insert("1.0", text)
                self.check_data()
            except OSError as exc:
                messagebox.showerror("CSV import", str(exc), parent=self)

    def save_template(self):
        path = filedialog.asksaveasfilename(parent=self, defaultextension=".csv", initialfile="experimental_data.csv")
        if path:
            try:
                Path(path).write_text("alpha_deg,cl,cd,mach,re,split\n", encoding="utf-8")
            except OSError as exc:
                messagebox.showerror("CSV template", str(exc), parent=self)

    def observations(self):
        config = parse_config(update_config(self.host.run_config_text, self.host._run_form_updates()))
        if self.mesh_only:
            return [mesh_point_from_config(config, moment=self.monitor_moment.get())]
        if config.get("SOLVER") == "INC_RANS":
            point = mesh_point_from_config(config)
            return read_observations(self.data.get("1.0", "end"), mach=None, reynolds=point.reynolds)
        return read_observations(self.data.get("1.0", "end"),
            mach=float(self.host.run_values["MACH_NUMBER"].get()),
            reynolds=float(self.host.run_values["REYNOLDS_NUMBER"].get()))

    def check_data(self):
        try:
            rows = self.observations()
            counts = {q: sum(q in row.values for row in rows) for q in QUANTITIES}
            self.data_summary.set(f"{len(rows)} operating points; " +
                ", ".join(f"{q.upper()}: {n}" for q, n in counts.items()) +
                f". {sum(r.split == 'validation' for r in rows)} held out. Missing values are excluded.")
        except ValueError as exc:
            self.data_summary.set(str(exc))
            messagebox.showerror("Experimental data", str(exc), parent=self)

    def model_defaults(self):
        model = self.host.run_values["KIND_TURB_MODEL"].get()
        config = parse_config(update_config(self.host.run_config_text, self.host._run_form_updates()))
        for key, (enabled, initial, lower, upper, log) in self.parameters.items():
            enabled.set(model in PARAMETER_MODELS[key] and key != "FREESTREAM_TURB2LAMVISCRATIO")
            if key in config:
                initial.set(config[key])
        self.message.set(f"Inputs selected for {model}. Review bounds against the experimental facility conditions.")

    def _update_accuracy_mode(self):
        panels = {"Tolerance values": self.tolerance_panel, "Decimal places": self.decimal_panel,
                  "Significant figures": self.significant_panel}
        for panel in panels.values():
            panel.pack_forget()
        panels.get(self.accuracy_mode.get(), self.tolerance_panel).pack(fill="x")

    def _update_decimal_preview(self, q):
        try:
            places = int(self.decimal_places[q].get())
            if not 0 <= places <= 8:
                raise ValueError
            text = "0" if places == 0 else "0." + "0" * places
        except ValueError:
            text = "Enter a whole number from 0 to 8."
        self.precision_previews[q].set(text)

    def _update_significant_preview(self, q):
        try:
            tolerance = SignificantTolerance(float(self._significant_floors[q]),
                                             figures=int(self.significant_figures[q].get()))
            tolerance.validate()
            example = 1.23 if q == "cl" else .0123
            text = f"{example:g} → {rounded_significant(example, tolerance.figures)}"
        except ValueError:
            text = "Use 1–8 figures."
        self.significant_previews[q].set(text)

    def collect_options(self):
        options = StudyOptions()
        transient = self.host.run_values["TIME_DOMAIN"].get() == "YES"
        for key, variable in self.settings.items():
            if (transient and key in {"max_iterations", "convergence_check_interval"}) or (
                    not transient and key in {"max_time_levels", "time_refinement_ratio"}):
                continue
            if isinstance(getattr(options, key), bool):
                setattr(options, key, variable.get())
                continue
            convert = int if isinstance(getattr(options, key), int) else float
            setattr(options, key, convert(variable.get()))
        if transient:
            # The steady budget is inactive; keep generic option validation valid
            # even when the physical averaging window exceeds that unused cap.
            options.max_iterations = max(options.max_iterations, 2 * options.stability_window)
        options.decimal_places = ({q: int(self.decimal_places[q].get()) for q in QUANTITIES}
                                 if self.accuracy_mode.get() == "Decimal places" else {})
        options.significant_figures = ({q: int(self.significant_figures[q].get()) for q in QUANTITIES}
                                       if self.accuracy_mode.get() == "Significant figures" else {})
        if options.significant_figures:
            options.significant_floors = {q: float(self._significant_floors[q]) for q in QUANTITIES}
        if self.accuracy_mode.get() not in {"Tolerance values", "Decimal places", "Significant figures"}:
            raise ValueError("Unknown accuracy input mode.")
        for group in (("grid", "iteration") if self.mesh_only else ("fit", "grid", "iteration")):
            tolerances = dict(getattr(options, group))
            for q in QUANTITIES:
                if group == "fit" or q not in options.decimal_places.keys() | options.significant_figures.keys():
                    tolerances[q] = Tolerance(*[float(self.tolerances[(group, q, part)].get())
                                               for part in ("absolute", "relative")])
            setattr(options, group, tolerances)
        options.validate()
        options = options.resolved_precision(self.observations() if
            (options.decimal_places or options.significant_figures) and not self.mesh_only else ())
        return options

    def start(self):
        if self.running:
            return
        try:
            if self.host._optimization_running():
                raise ValueError("Stop the other optimization study before starting this one.")
            if self.host.dimension.get() != "2D":
                raise ValueError("Select the 2D CFD workspace.")
            if self.host.run_process is not None:
                raise ValueError("Stop the manual SU2 run before starting a study.")
            if not self.output.get().strip():
                raise ValueError("Choose a results folder.")
            airfoil_path = Path(self.host.airfoil_file.get())
            if not airfoil_path.is_file():
                raise ValueError("Choose an airfoil coordinate file in Mesh.")
            coordinates = read_airfoil_file(airfoil_path, chord_m=float(self.host.chord_m.get())).points_m
            mesh = self.host._settings()
            config = update_config(self.host.run_config_text, self.host._run_form_updates())
            values = parse_config(config)
            if self.host.run_airfoil_marker.get() != mesh.airfoil_marker or self.host.run_farfield_marker.get() != mesh.farfield_marker:
                raise ValueError("Mesh and Run airfoil/farfield marker names must match.")
            chord = max(p[0] for p in coordinates) - min(p[0] for p in coordinates)
            reference_keys = ("REF_LENGTH", "REF_AREA") if values["SOLVER"] in {"EULER", "INC_RANS"} else ("REF_LENGTH", "REF_AREA", "REYNOLDS_LENGTH")
            for key in reference_keys:
                if abs(float(values[key]) - chord) > 1e-6 * chord:
                    raise ValueError(f"For this 2D unit-span study, set {key} to airfoil chord {chord:g} in Run.")
            options = self.collect_options()
            observations = self.observations()
            parameters = [Parameter(key, float(initial.get()), float(lower.get()), float(upper.get()), log.get())
                for key, (enabled, initial, lower, upper, log) in self.parameters.items() if enabled.get()]
            validate_study(config, mesh, parameters, observations, options, mesh_only=self.mesh_only)
            # Check numerical tolerance ordering before launching expensive work.
            checker = MeshStudyEngine(None, observations, options) if self.mesh_only else StudyEngine(None, observations, parameters, options)
            for obs in observations:
                for q in obs.quantities:
                    checker._grid_tolerance(obs, q)
            executable = self.host._resolved_executable(self.host.run_su2_executable.get())
            mpi = self.host._resolved_executable(self.host.run_mpi_executable.get())
            from .cfd_run import build_su2_command, openmp_thread_count
            processes = int(self.host.run_processes.get())
            threads = openmp_thread_count(self.host.run_openmp_enabled.get(), self.host.run_threads.get())
            build_su2_command(Path("case.cfg"), executable, execution_mode=self.host.run_execution_mode.get(),
                              mpi_executable=mpi, processes=processes, threads=threads)
            import importlib.util
            if importlib.util.find_spec("gmsh") is None:
                raise ValueError('Install the CFD extra in this Python environment: pip install -e ".[cfd]".')
            self.directory = Path(self.output.get()).resolve() / (
                ("mesh_study_" if self.mesh_only else "study_") + datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6])
            self.cancel.clear()
            self.result = {"status": "running", "directory": str(self.directory),
                           "grid_history": [], "fit_history": [], "mesh_results": [], "comparisons": []}
            self.live_cases.clear()
            self.case_previews.clear()
            self.iteration_view.reset()
            self.loaded_report_path = None
            self.results.delete(*self.results.get_children())
            self.table_rows.clear()
            self.plot()
            backend = Su2StudyBackend(self.directory, list(coordinates), mesh, config, options, executable,
                execution_mode=self.host.run_execution_mode.get(), mpi=mpi, processes=processes, threads=threads,
                cancel=self.cancel, emit=self.events.put)
            metadata = {"experimental_notes": self.notes.get(), "source_airfoil": str(airfoil_path.resolve()),
                        "source_config": self.host.run_config_path.get()}
            setup = self._setup_payload()
            self.running = True
            self.start_button.configure(state="disabled")
            self.stop_button.configure(state="normal")
            self.tabs.select(self.results_tab)
            self._log(f"Study: {self.directory}\nSettings captured; {len(observations)} operating points, "
                      f"{threads} OpenMP thread(s) per solver process.")
            def worker():
                try:
                    result = execute_study(self.directory, backend, observations, parameters, options, metadata,
                                           mesh_only=self.mesh_only, setup=setup)
                except Exception as exc:
                    result = {"status": "failed", "reason": str(exc), "directory": str(self.directory)}
                self.events.put({"done": result})
            threading.Thread(target=worker, daemon=True).start()
            self._study_poll = self.after(100, self.poll)
        except (ValueError, OSError, KeyError) as exc:
            messagebox.showerror("Cannot start optimization study", str(exc), parent=self)

    def stop(self):
        self.cancel.set()
        self.message.set("Cancelling. Running solver processes will stop; active mesh generation finishes first.")

    def poll(self):
        if not self.winfo_exists():
            return
        changed = False
        for _ in range(200):
            try:
                event = self.events.get_nowait()
            except queue.Empty:
                break
            if "done" in event:
                self.running = False
                self.start_button.configure(state="normal")
                self.stop_button.configure(state="disabled")
                self.show_report(event["done"])
                changed = False
            elif "solver_started" in event:
                self.iteration_view.register(event["solver_started"])
            elif "solver_finished" in event:
                self.iteration_view.register(event["solver_finished"], finished=True)
            elif "case_progress" in event:
                preview = event["case_progress"]
                if preview.get("transient"):
                    self.case_previews = {key: value for key, value in self.case_previews.items()
                        if value.get("number") != preview.get("number") or value.get("level") != preview.get("level")}
                self.case_previews[preview["directory"]] = preview
                if self.result is None:
                    self.result = {"grid_history": [], "fit_history": []}
                changed = True
            else:
                if self.result is None:
                    self.result = {"grid_history": [], "fit_history": []}
                for key, history in (("grid", "grid_history"), ("fit", "fit_history")):
                    if key in event:
                        self.result.setdefault(history, []).append(event[key])
                        changed = True
                if "case" in event:
                    self.live_cases.append(event["case"])
                    self.case_previews.pop(event["case"].get("directory"), None)
                    if event["case"].get("time_step") is not None:
                        self.case_previews = {key: value for key, value in self.case_previews.items()
                            if value.get("point") != event["case"].get("point") or value.get("level") != event["case"].get("level")}
                    if self.mesh_only:
                        self._upsert_mesh_case(event["case"])
                    changed = True
                text = f"{event.get('stage', '')}: {event.get('message', '')}"
                self.message.set(text)
                if not event.get("quiet"):
                    self._log(text)
        self.plot_dirty |= changed
        if self.plot_dirty and (not self.running or self.winfo_ismapped()) and (
                not self.running or time.monotonic() - self.last_plot >= .5):
            self.plot()
        if self.running:
            self._study_poll = self.after(100, self.poll)

    def _upsert_mesh_case(self, case, *, selected=False):
        """Update completed-case rows without disturbing table selection or scrolling."""
        for quantity, coefficient in case["values"].items():
            item = json.dumps([case["point"], case["level"], case.get("directory", ""), quantity])
            row = {"case_directory": case.get("directory", ""), "quantity": quantity}
            self.table_rows[item] = row
            values = (case["point"], case["level"],
                      f"{case['cells']:,}" if case.get("cells") is not None else "n/a",
                      f"{case['nodes']:,}" if case.get("nodes") is not None else "n/a",
                      quantity.upper(), f"{coefficient:.7g}",
                      "n/a" if case.get("max_y_plus") is None else f"{case['max_y_plus']:.3g}",
                      "Selected mesh" if selected else "Converged")
            if self.results.exists(item):
                self.results.item(item, values=values)
            else:
                self.results.insert("", "end", iid=item, values=values)

    def show_report(self, report):
        self.result = report
        self.directory = Path(report["directory"]) if report.get("directory") else self.directory
        status = report.get("status", "unknown").replace("_", " ")
        self.message.set(status + ": " + report.get("reason", report.get("fit_reason", "")))
        if report.get("simulation_type") == "transient":
            self.message.set("Transient, time-averaged forces: " + self.message.get())
        self._log(self.message.get())
        for warning in report.get("warnings", []):
            self._log(warning)
        self.results.delete(*self.results.get_children())
        self.table_rows.clear()
        if self.mesh_only:
            self.live_cases = list(report.get("completed_cases", self.live_cases))
            for case in self.live_cases:
                self._upsert_mesh_case(case, selected=case["level"] == report.get("mesh_level"))
            # Older reports contain only the selected mesh's result rows.
            for row in report.get("mesh_results", []):
                self._upsert_mesh_case({"point": row["point"], "level": row["mesh_level"],
                    "directory": row["case_directory"], "values": {row["quantity"]: row["cfd"]},
                    "max_y_plus": row.get("max_y_plus"), "cells": report.get("cells"),
                    "nodes": report.get("nodes")}, selected=True)
        else:
            for index, row in enumerate(report.get("comparisons", [])):
                values = (row["point"], row["split"], row["quantity"].upper(), f"{row['experimental']:.7g}",
                          f"{row['cfd']:.7g}", f"{row['error']:.3g}", "yes" if row["pass"] else "no")
                self.table_rows[str(index)] = row
                self.results.insert("", "end", iid=str(index), values=values)
        self.plot()

    def destroy(self):
        if self._study_poll is not None:
            self.after_cancel(self._study_poll)
            self._study_poll = None
        if self.figure_canvas is not None:
            from .workflow_ui import dispose_canvas
            dispose_canvas(self.figure_canvas)
            self.figure_canvas = None
            self.overview_axes.clear()
        super().destroy()

    def plot(self):
        self.plot_dirty = False
        self.last_plot = time.monotonic()
        if self.plot_mode.get() == "Individual iterations":
            if self.overview.winfo_manager():
                self.overview.pack_forget()
            if not self.iteration_view.winfo_manager():
                self.iteration_view.pack(fill="both", expand=True)
            self.iteration_view.refresh()
            return
        if self._iteration_view is not None and self._iteration_view.winfo_manager():
            self._iteration_view.pack_forget()
        if not self.overview.winfo_manager():
            self.overview.pack(fill="both", expand=True)
        if not self.result:
            return
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        mode = self.plot_mode.get()
        traces, quantities = self._coefficient_data()
        comparison_quantities = [q for q in QUANTITIES if any(
            r["quantity"] == q for r in self.result.get("comparisons", []))]
        layout = (mode, tuple(quantities if mode in {"Mesh coefficients", "Grid refinement"}
                              else comparison_quantities if mode == "Experimental comparison" else ()))
        if self.figure_canvas is None:
            figure = Figure(figsize=(8, 2.5), dpi=90)
            figure.subplots_adjust(left=.09, right=.98, bottom=.2, top=.95, wspace=.45, hspace=.85)
            self.figure_canvas = FigureCanvasTkAgg(figure, master=self.plot_frame)
            self.figure_canvas.get_tk_widget().pack(fill="both", expand=True)
        figure = self.figure_canvas.figure
        if self.overview_layout != layout:
            figure.clear()
            self.overview_axes.clear()
            self.overview_layout = layout
        else:
            for axis in figure.axes:
                axis.clear()
        if mode == "Calibration error":
            ax = self._overview_axis(figure, 111)
            rows = self.result.get("fit_history", [])
            ax.plot([r["evaluation"] for r in rows], [r["max_normalized_error"] for r in rows], "o-")
            ax.axhline(1, color="green", linestyle="--", label="Requested tolerance")
            ax.set(xlabel="Evaluation (includes probes)", ylabel="Maximum error / tolerance")
            ax.legend()
        elif mode == "Mesh coefficients":
            self._plot_coefficients(figure, traces, quantities)
        elif mode == "Grid refinement":
            ax = self._overview_axis(figure, 211)
            grid_traces = {}
            for grid in self.result.get("grid_history", []):
                for metric in grid["metrics"]:
                    label = f"{grid['stage']} / {metric['point']} / {metric['quantity']}"
                    value = metric.get("fine_uncertainty")
                    if value is not None:
                        grid_traces.setdefault(label, []).append((grid["levels"][-1], value / metric["limit"]))
            for label, points in grid_traces.items():
                ax.plot(*zip(*points), "o-", label=label)
            ax.axhline(1, color="green", linestyle="--")
            ax.set(xlabel="Finest level in triplet", ylabel="Grid uncertainty /\ntolerance")
            if grid_traces:
                ax.legend(fontsize=6)
            else:
                waiting = ("Grid uncertainty is not yet available from the completed triplets." if self.result.get("grid_history")
                           else "Grid uncertainty needs three converged mesh levels.")
                ax.text(.5, .5, waiting + "\n"
                        "Live coefficients are shown below; running values are provisional.",
                        ha="center", va="center", transform=ax.transAxes, fontsize=8)
            self._plot_coefficients(figure, traces, quantities, lower=True)
        else:
            rows = self.result.get("comparisons", [])
            for index, q in enumerate(comparison_quantities, 1):
                ax = self._overview_axis(figure, 1, len(comparison_quantities), index)
                points = [r for r in rows if r["quantity"] == q]
                # Scatter avoids implying a single polar when Mach/Re differ.
                ax.errorbar([r["alpha_deg"] for r in points], [r["experimental"] for r in points],
                            yerr=[r["tolerance"] for r in points], fmt="o", label="Data ± acceptance tolerance")
                ax.scatter([r["alpha_deg"] for r in points], [r["cfd"] for r in points], marker="x", label="CFD")
                ax.set(xlabel="Angle of attack (deg)", ylabel=q.upper())
                ax.legend(fontsize=6)
        self.figure_canvas.draw_idle()

    def _overview_axis(self, figure, *position):
        if position not in self.overview_axes:
            self.overview_axes[position] = figure.add_subplot(*position)
        return self.overview_axes[position]

    def _coefficient_data(self):
        traces = {}
        for grid in self.result.get("grid_history", []):
            for metric in grid["metrics"]:
                points = traces.setdefault(metric["quantity"].upper(), {}).setdefault(metric["point"], {})
                points.update(zip(grid["levels"], metric["values"]))
        for case in self.live_cases:
            for q, value in case["values"].items():
                traces.setdefault(q.upper(), {}).setdefault(case["point"], {})[case["level"]] = value
        quantities = list(dict.fromkeys([*traces, *(q.upper() for preview in self.case_previews.values()
                                                   for q in preview["values"])]))
        return traces, quantities

    def _plot_coefficients(self, figure, traces, quantities, *, lower=False):
        if not quantities:
            ax = self._overview_axis(figure, 212 if lower else 111)
            ax.text(.5, .5, "Waiting for solver coefficients…", ha="center", va="center", transform=ax.transAxes)
            ax.set(xlabel="Mesh level", ylabel="Coefficient")
            return
        for index, label in enumerate(quantities):
            ax = self._overview_axis(figure, 2 if lower else 1, len(quantities),
                                    len(quantities) + index + 1 if lower else index + 1)
            for point, points in traces.get(label, {}).items():
                ax.plot(*zip(*sorted(points.items())), "o-", label=f"{point} (converged)")
            for preview in self.case_previews.values():
                if label.lower() in preview["values"]:
                    state = "running" if self.running else "unaccepted"
                    ax.plot([preview["level"]], [preview["values"][label.lower()]], "o", color="orange",
                            markerfacecolor="none", label=f"{preview['point']} ({state}, iter {preview['iteration']})")
            ax.set(xlabel="Mesh level", ylabel=label)
            ax.legend(fontsize=6)

    def transfer_fit(self):
        if self.running or not self.directory:
            return
        try:
            from .cfd_transfer import profile_from_study
            report_path = self.loaded_report_path or self.directory / "report.json"
            self.host.transfer_frame.set_profile(profile_from_study(report_path))
            self.host.notebook.select(self.host.transfer_frame)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            messagebox.showerror("Cannot transfer fit", str(exc), parent=self)

    def open_results(self):
        if self.directory and self.directory.is_dir():
            from .cfd_view import open_with_default_application
            open_with_default_application(self.directory)

    def show_case(self):
        if self.plot_mode.get() == "Individual iterations":
            directory = self.iteration_view.selected_directory()
            if directory:
                self.host.view_case_directory.set(directory)
                self.host._refresh_view_results(show_errors=True)
                self.host.notebook.select(self.host.view_tab)
            return
        selected = self.results.selection()
        if selected and (row := self.table_rows.get(selected[0])) and row.get("case_directory"):
            self.host.view_case_directory.set(row["case_directory"])
            self.host._refresh_view_results(show_errors=True)
            self.host.notebook.select(self.host.view_tab)

    def load_report(self):
        if self.running:
            return
        path = filedialog.askopenfilename(parent=self, filetypes=(("Study report", "*.json"),))
        if path:
            try:
                report = json.loads(Path(path).read_text(encoding="utf-8"))
                if not isinstance(report, dict) or "status" not in report:
                    raise ValueError("Choose a study report.json.")
                if (report.get("mode", "full_pipeline") == "mesh_only") != self.mesh_only:
                    raise ValueError("Open this report in the matching optimization tab.")
                self.live_cases.clear()
                self.case_previews.clear()
                self.iteration_view.reset()
                self.show_report(report)
                self.loaded_report_path = Path(path).resolve()
                self.tabs.select(self.results_tab)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                messagebox.showerror("Study report", str(exc), parent=self)

    def _setup_payload(self, *, include_workspace=True):
        payload = {"schema_version": 2, "mode": "mesh_only" if self.mesh_only else "full_pipeline",
            "monitor_moment": self.monitor_moment.get(),
            "csv": "" if self.mesh_only else self.data.get("1.0", "end-1c"), "notes": self.notes.get(),
            "output": self.output.get(), "settings": {k: v.get() for k, v in self.settings.items()},
            "tolerances": {"/".join(k): v.get() for k, v in self.tolerances.items()},
            "accuracy_mode": self.accuracy_mode.get(),
            "decimal_places": {q: v.get() for q, v in self.decimal_places.items()},
            "significant_figures": {q: v.get() for q, v in self.significant_figures.items()},
            "significant_floors": {q: str(v) for q, v in self._significant_floors.items()},
            "parameters": {k: [v.get() for v in row] for k, row in self.parameters.items()}}
        if include_workspace:
            payload["workspace"] = capture_workspace(self.host)
        return payload

    def save_setup(self):
        path = filedialog.asksaveasfilename(parent=self, defaultextension=".json", initialfile="study_setup.json")
        if not path:
            return
        try:
            if not self.output.get().strip():
                raise ValueError("Choose a results folder before saving a complete study setup.")
            self.host._settings()
            self.host._run_form_updates()
            self.collect_options()
            payload = self._setup_payload()
            Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
            self.message.set("Complete study setup saved, including Mesh, Run, thread settings and airfoil coordinates.")
        except (OSError, ValueError, tk.TclError) as exc:
            messagebox.showerror("Save setup", str(exc), parent=self)

    def load_setup(self):
        if self.running or self.host._optimization_running() or self.host.run_process is not None:
            messagebox.showinfo("Run active", "Stop active meshing, solver or optimization before loading a study setup.", parent=self)
            return
        path = filedialog.askopenfilename(parent=self, title="Load study setup or previous study",
                                          filetypes=(("Study setup / study record", "*.json"),))
        if not path:
            return
        try:
            path = Path(path).resolve()
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
            recovered = False
            if isinstance(payload, dict) and ("options" in payload or "status" in payload):
                complete_setup = path.parent / "study_setup.json"
                if complete_setup.is_file():
                    path = complete_setup
                    payload = json.loads(path.read_text(encoding="utf-8-sig"))
                else:
                    if "status" in payload:
                        payload = json.loads((path.parent / "study.json").read_text(encoding="utf-8-sig"))
                    if (payload.get("mode", "full_pipeline") == "mesh_only") != self.mesh_only:
                        raise ValueError("Load this study in the matching optimization tab.")
                    payload = recover_study_setup(self.host, payload, path, self._setup_payload(include_workspace=False))
                    recovered = True
            if not isinstance(payload, dict) or payload.get("schema_version") not in {1, 2} or "csv" not in payload:
                raise ValueError("Not a supported study setup file.")
            if (payload.get("mode", "full_pipeline") == "mesh_only") != self.mesh_only:
                raise ValueError("Load this setup in the matching optimization tab.")
            self._validate_setup_payload(payload)
            if "workspace" not in payload and payload["schema_version"] == 1:
                payload = recover_legacy_setup(self.host, payload, path, self._setup_payload(include_workspace=False))
                recovered = True
            workspace = prepare_workspace(self.host, payload["workspace"], path) if "workspace" in payload else None
            if payload["schema_version"] == 2 and workspace is None:
                raise ValueError("Complete study setup is missing its Mesh and Run settings.")
            if workspace is not None:
                restore_workspace(self.host, workspace)
            self.monitor_moment.set(payload.get("monitor_moment", False))
            if not self.mesh_only:
                self.data.delete("1.0", "end")
                self.data.insert("1.0", payload["csv"])
            self.notes.set(payload.get("notes", ""))
            self.output.set(payload.get("output", ""))
            self.settings["convergence_check_interval"].set("100")
            self.settings["initialize_from_previous_mesh"].set(False)
            for key in ("max_time_levels", "time_refinement_ratio"):
                self.settings[key].set(str(getattr(StudyOptions(), key)))
            for k, value in payload["settings"].items():
                if k == "initial_iterations":
                    continue  # Legacy setups used staged ceilings; keep their maximum instead.
                self.settings[k].set(value)
            for k, value in payload["tolerances"].items():
                self.tolerances[tuple(k.split("/"))].set(value)
            for q, default in zip(QUANTITIES, (2, 4, 3)):
                self.decimal_places[q].set(payload.get("decimal_places", {}).get(q, str(default)))
                self._significant_floors[q] = payload.get("significant_floors", {}).get(
                    q, StudyOptions().significant_floors[q])
                self.significant_figures[q].set(payload.get("significant_figures", {}).get(q, "3"))
            accuracy_mode = payload.get("accuracy_mode")
            migrated = False
            if accuracy_mode is None:
                legacy_modes = payload.get("precision_modes", {})
                if any(mode not in {"Tolerance values", "Decimal places"} for mode in legacy_modes.values()):
                    raise ValueError("Unknown accuracy input mode.")
                selected = {q: int(self.decimal_places[q].get()) for q in QUANTITIES
                            if legacy_modes.get(q) == "Decimal places"}
                accuracy_mode = "Decimal places" if len(selected) == len(QUANTITIES) else "Tolerance values"
                if selected and len(selected) < len(QUANTITIES):
                    # Preserve the acceptance limits from old mixed-mode setups.
                    self.accuracy_mode.set("Tolerance values")
                    options = self.collect_options()
                    options.decimal_places = selected
                    options = options.resolved_precision(self.observations() if not self.mesh_only else ())
                    for q in selected:
                        for group in ("grid", "iteration"):
                            for part in ("absolute", "relative"):
                                self.tolerances[(group, q, part)].set(str(getattr(getattr(options, group)[q], part)))
                    migrated = True
            if accuracy_mode not in {"Tolerance values", "Decimal places", "Significant figures"}:
                raise ValueError("Unknown accuracy input mode.")
            self.accuracy_mode.set(accuracy_mode)
            for k, values in payload["parameters"].items():
                for variable, value in zip(self.parameters[k], values):
                    variable.set(value)
            message = "Complete study setup loaded, including Mesh and Run. Ready to start with the saved inputs."
            if recovered:
                message = ("Previous study airfoil, Mesh and Run inputs restored. Ready to start. "
                           "Save this setup to keep the complete inputs together.")
            if migrated:
                message += " Mixed-mode precision restored using equivalent tolerance values."
            self.message.set(message)
        except (OSError, ValueError, KeyError, TypeError, IndexError, tk.TclError) as exc:
            messagebox.showerror("Load setup", str(exc), parent=self)

    def _validate_setup_payload(self, payload):
        """Reject malformed inputs before replacing shared Mesh and Run state."""
        if payload["schema_version"] == 2 and (not isinstance(payload.get("output"), str) or not payload["output"].strip()):
            raise ValueError("Complete study setup is missing its results folder.")
        if not isinstance(payload["csv"], str):
            raise ValueError("Study setup has invalid experimental data.")
        for key in ("settings", "tolerances", "parameters"):
            if not isinstance(payload[key], dict):
                raise ValueError(f"Study setup has invalid {key}.")
        for key, value in payload["settings"].items():
            if key == "initial_iterations":
                continue
            variable = self.settings[key]
            if isinstance(variable, tk.BooleanVar):
                self.tk.getboolean(value)
            elif not isinstance(value, (str, int, float)):
                raise ValueError(f"Study setup has invalid {key}.")
        for key, value in payload["tolerances"].items():
            if tuple(key.split("/")) not in self.tolerances or not isinstance(value, (str, int, float)):
                raise ValueError("Study setup has invalid tolerance fields.")
        for key, values in payload["parameters"].items():
            if key not in self.parameters or not isinstance(values, list) or len(values) != len(self.parameters[key]):
                raise ValueError("Study setup has invalid calibration inputs.")
            self.tk.getboolean(values[0])
            self.tk.getboolean(values[-1])
        mode = payload.get("accuracy_mode")
        if mode is not None and mode not in {"Tolerance values", "Decimal places", "Significant figures"}:
            raise ValueError("Unknown accuracy input mode.")
        for key in ("decimal_places", "significant_figures", "significant_floors"):
            values = payload.get(key, {})
            if not isinstance(values, dict) or any(q not in QUANTITIES or
                    not isinstance(value, (str, int, float)) for q, value in values.items()):
                raise ValueError(f"Study setup has invalid {key}.")
        for mode in payload.get("precision_modes", {}).values():
            if mode not in {"Tolerance values", "Decimal places"}:
                raise ValueError("Unknown accuracy input mode.")

"""Standalone 3D Run tab. No imported CFG or calibration profile is required."""
from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText
from pathlib import Path
import queue
import hashlib
import os
import sys
import subprocess

from .cfd_run3d import (CHOICES, DEFAULT_VALUES, build_run3d_case, read_design_references,
                      suggest_boundary_assignments, ReferenceInputError, validate_reference_inputs)
from .cfd_3d_help import RUN3D_HELP
from .cfd_form_ui import ParameterRow, ParameterPage, WrappingRow, section, bind_parameter_scrolling
from .cfd_numerics import (INC_FLOW_SCHEMES, flow_numerics_fields,
                          TURB_NUMERICS_DEFAULTS, TURB_NUMERICS_LABELS,
                          turbulence_convective_choices, turbulence_numerics_fields)
from .cfd_transfer_ui import TransferFrame
from .cfd_execution_ui import OpenMPControls
from .cfd_freestream_ui import FreestreamControls
from .cfd_time_ui import TimeControls
from .cfd_run_stop import STOP_DEFAULTS, RunStopOptions, config_with_stopping
from .cfd_run_stop_ui import RunStopControls
from .cfd_study_live_ui import RunIterationsFrame


class Run3dFrame(TransferFrame):
    """Reuse case file/execution helpers, while constructing an independent form."""
    manifest_name = "case.json"

    def __init__(self, parent, host):
        ttk.Frame.__init__(self, parent, padding=8)
        self.host = host
        self.process = None
        self.events = queue.Queue()
        self.prepared = None
        self.config_path = getattr(host, "_run3d_config_path", None)
        variables = getattr(host, "_run3d_variables", {})
        def variable(key, default="", boolean=False):
            if key not in variables:
                variables[key] = (tk.BooleanVar if boolean else tk.StringVar)(master=host.container, value=default)
            return variables[key]
        host._run3d_variables = variables
        from .workspace_paths import path_field
        for key in ("mesh", "output"):
            if key not in variables:
                variables[key] = path_field(host, "case_" + key, self)
        self.mesh, self.output = variables["mesh"], variables["output"]
        self.walls = variable("walls")
        self.farfield = variable("farfield")
        self.symmetry = variable("symmetry")
        self.wall_mode = variable("wall_mode", "adiabatic")
        self.wall_temperature = variable("wall_temperature", "288.15")
        self.output_fields = variable("output_fields", True, True)
        self.output_surface = variable("output_surface", True, True)
        self.output_restart = variable("output_restart", True, True)
        self.inputs = {key: variable(key, value) for key, value in DEFAULT_VALUES.items()}
        self.stop_values = {key: variable("stop_" + key, value) for key, value in STOP_DEFAULTS.items()}
        self.message = tk.StringVar(master=self, value="Choose a 3D SU2 mesh and enter case parameters. No 2D configuration or profile is needed.")
        self.widgets = {}
        self.help_buttons, self.field_rows, self.sections = {}, {}, {}
        self._updating_fields = False
        actions = self.actions = WrappingRow(self)
        actions.pack(fill="x")
        self.run_button = actions.add(ttk.Button(actions, text="Run SU2_CFD", command=self.generate_and_run))
        actions.add(ttk.Button(actions, text="Cancel", command=self.cancel))
        actions.add(ttk.Button(actions, text="View results", command=self.view_results))
        actions.add(ttk.Button(actions, text="Visual preflight", command=self.visual_preflight), gap=16, align_right=True)
        actions.add(ttk.Button(actions, text="Review configuration", command=self.review))
        case_button = actions.add(ttk.Menubutton(actions, text="Case actions"))
        self.case_menu = tk.Menu(case_button, tearoff=False)
        case_button.configure(menu=self.case_menu)
        for label, command in (("Save new case", self.save_case), ("Run saved case", self.run_case),
                               ("Open Case Folder", self.open_case_folder)):
            self.case_menu.add_command(label=label, command=command)
        self.case_menu.add_separator()
        self.case_menu.add_command(label="Finalize capsule evidence", command=self.finalize_capsule)
        self.status_label = ttk.Label(self, textvariable=self.message, wraplength=1000)
        self.status_label.pack(fill="x", pady=(3, 5))
        self.status_label.bind("<Configure>", lambda event: self.status_label.configure(wraplength=max(1, event.width)))
        self.tabs = ttk.Notebook(self)
        self.tabs.pack(fill="both", expand=True)
        pages = {}
        self.parameter_pages = {}
        self.parameter_canvases = {}
        parameter_scrollbars = {}
        for title in ("Case & execution", "Physics & references", "Numerics", "Convergence & output"):
            page = ParameterPage(self.tabs)
            self.tabs.add(page, text=title)
            self.parameter_pages[title] = page
            self.parameter_canvases[title] = page.canvas
            parameter_scrollbars[title] = page.scrollbar
            pages[title] = page.form
        self.console_tab = ttk.Frame(self.tabs)
        self.tabs.add(self.console_tab, text="Run monitor")
        self.display_tabs = ttk.Notebook(self.console_tab)
        self.display_tabs.pack(fill="both", expand=True)
        self.live_tab = ttk.Frame(self.display_tabs)
        self.configuration_tab = ttk.Frame(self.display_tabs)
        self.display_tabs.add(self.live_tab, text="Live run")
        self.display_tabs.add(self.configuration_tab, text="Configuration preview")
        self.run_iterations = RunIterationsFrame(self.live_tab)
        self.run_iterations.pack(fill="both", expand=True)
        self.console = ScrolledText(self.configuration_tab)
        self.console.pack(fill="both", expand=True)
        def group(page, title, row, column=0, span=1):
            self.form = section(pages[page], title, row, column, span)
            self.parameter_pages[page].add(self.form, row, column, span)
            self.sections[title] = self.form
            self.row = 0
            return self.form
        def inputs(fields):
            for key, label in fields:
                self._input(label, key, self.inputs[key], CHOICES.get(key))
        group("Case & execution", "Files", 0, span=2)
        self._field("3D SU2 mesh", self.mesh, self.choose_mesh, help_key="mesh")
        self._field("New case parent folder", self.output, self.choose_output, help_key="output")
        ttk.Button(self.form, text="Load saved mesh from Mesh panel", command=self.load_saved_mesh).grid(
            row=self.row, column=0, sticky="w", pady=4)
        self.row += 1
        group("Case & execution", "Boundary assignments", 1)
        self._field("Wall markers", self.walls, help_key="walls")
        self._field("Farfield markers", self.farfield, help_key="farfield")
        self._field("Symmetry markers (optional)", self.symmetry, help_key="symmetry")
        ttk.Button(self.form, text="Autofill markers from mesh", command=self.autofill_markers).grid(
            row=self.row, column=0, sticky="w", pady=4)
        self.row += 1
        execution = group("Case & execution", "Execution", 1, 1)
        self._input("Execution mode", "execution_mode", host.run_execution_mode, ("serial", "MPI"))
        self._field("SU2 executable", host.run_su2_executable, lambda: host._choose_executable(host.run_su2_executable), help_key="su2_executable")
        self._field("MPI executable", host.run_mpi_executable, lambda: host._choose_executable(host.run_mpi_executable), help_key="mpi_executable")
        self._field("MPI processes", host.run_processes, help_key="processes")
        self.openmp_controls = OpenMPControls(execution, host.run_openmp_enabled, host.run_threads, help_button=self._help_button)
        self.openmp_controls.grid(row=self.row, column=0, sticky="ew", pady=4)
        fluid = group("Physics & references", "Flow conditions", 0)
        inputs((("SOLVER", "Flow model"), ("FLUID_MODEL", "Gas model"), ("MACH_NUMBER", "Mach number"),
                ("AOA", "Angle of attack (deg)"), ("SIDESLIP_ANGLE", "Sideslip (deg)"),
                ("INC_SPEED", "Speed (m/s)"), ("INC_DENSITY_INIT", "Density (kg/m³)"),
                ("MU_CONSTANT", "Dynamic viscosity (Pa·s)"), ("FREESTREAM_TEMPERATURE", "Temperature (K)"),
                ("FREESTREAM_PRESSURE", "Pressure (Pa)"), ("REYNOLDS_NUMBER", "Reynolds number"),
                ("REYNOLDS_LENGTH", "Reynolds length (m)"), ("GAMMA_VALUE", "Ideal-gas gamma"),
                ("GAS_CONSTANT", "Gas constant (J/kg/K)")))
        freestream_row = self.row
        group("Physics & references", "Turbulence & transition", 1)
        inputs((("KIND_TURB_MODEL", "Turbulence model"), ("KIND_TRANS_MODEL", "Transition model"),
                ("FREESTREAM_NU_FACTOR", "SA incoming viscosity factor"), ("SA_OPTIONS", "SA model options"),
                ("FREESTREAM_TURBULENCEINTENSITY", "Turbulence intensity (fraction)"),
                ("FREESTREAM_TURB2LAMVISCRATIO", "Turbulent / laminar viscosity ratio"), ("SST_OPTIONS", "SST model options")))
        self.sizing_button = ttk.Button(self.form, text="Size boundary layers from target y+…",
                                        command=lambda: self.host.mesh3d_frame.size_layers())
        self.sizing_button.grid(row=self.row, column=0, sticky="w", pady=4)
        group("Physics & references", "Force & moment references", 0, 1)
        inputs((("REF_AREA", "Force reference area (m²)"), ("REF_LENGTH", "Moment reference length (m)"),
                ("REF_ORIGIN_MOMENT_X", "Moment origin X (m)"), ("REF_ORIGIN_MOMENT_Y", "Moment origin Y (m)"),
                ("REF_ORIGIN_MOMENT_Z", "Moment origin Z (m)")))
        self.import_design_button = ttk.Button(self.form, text="Import HELIX / design references…", command=self.import_design_references)
        self.import_design_button.grid(row=self.row, column=0, sticky="w", pady=4)
        self.row += 1
        ttk.Label(self.form, text="Area and reference length are required. For older STEP files, export JSON + CSV from the matching HELIX design and import its geometry JSON here.",
                  wraplength=370).grid(row=self.row, column=0, sticky="w", pady=4)
        self.row += 1
        group("Physics & references", "Wall conditions", 1, 1)
        self._input("Thermal condition", "wall_mode", self.wall_mode, ("adiabatic", "isothermal"))
        self._input("Wall temperature (K)", "wall_temperature", self.wall_temperature)
        group("Numerics", "Flow discretization", 0)
        inputs((("NUM_METHOD_GRAD", "Gradient method"), ("CONV_NUM_METHOD_FLOW", "Flow flux scheme"),
                ("JST_SENSOR_COEFF", "JST dissipation coefficients"), ("ENTROPY_FIX_COEFF", "Entropy fix coefficient"),
                ("CENTRAL_JACOBIAN_FIX_FACTOR", "Central Jacobian factor"), ("MUSCL_FLOW", "Second-order reconstruction"),
                ("SLOPE_LIMITER_FLOW", "Flow slope limiter")))
        group("Numerics", "Solver iteration", 0, 1)
        inputs((("TIME_DISCRE_FLOW", "Flow iteration method"), ("CFL_NUMBER", "CFL number"),
                ("LINEAR_SOLVER", "Linear solver"), ("LINEAR_SOLVER_PREC", "Preconditioner"),
                ("LINEAR_SOLVER_ERROR", "Linear solve tolerance"), ("LINEAR_SOLVER_ITER", "Maximum linear iterations"),
                ("MGLEVEL", "Multigrid levels")))
        group("Numerics", "Turbulence & transition transport", 1, span=2)
        inputs(tuple(TURB_NUMERICS_LABELS.items()))
        time_parent = pages["Numerics"]
        self.time_controls = TimeControls(time_parent, self.inputs, help_button=self._help_button, hide_inactive=True)
        self.parameter_pages["Numerics"].add(self.time_controls, 2, span=2)
        stopping_parent = pages["Convergence & output"]
        self.stop_controls = RunStopControls(stopping_parent, self.stop_values, self.inputs, compact=True)
        self.parameter_pages["Convergence & output"].add(self.stop_controls, 0)
        self.widgets["ITER"] = self.stop_controls.iteration_widget
        group("Convergence & output", "SU2 convergence criteria", 0, 1)
        inputs((("CONV_FIELD", "Quantity to monitor"), ("CONV_RESIDUAL_MINVAL", "Residual threshold (log10)"),
                ("CONV_STARTITER", "Earliest convergence iteration"), ("CONV_CAUCHY_ELEMS", "Coefficient sample count"),
                ("CONV_CAUCHY_EPS", "Coefficient stability tolerance")))
        group("Convergence & output", "Saved results", 1, span=2)
        self._input("Write output every N iterations / steps", "OUTPUT_WRT_FREQ", self.inputs["OUTPUT_WRT_FREQ"])
        for key, label, var in (("output_fields", "Volume ParaView fields", self.output_fields),
                                ("output_surface", "Surface fields and CSV", self.output_surface),
                                ("output_restart", "Restart output (cold start)", self.output_restart)):
            row = ParameterRow(self.form, label, var, key=key, help_button=self._help_button, toggle=True)
            row.grid(row=self.row, column=0, sticky="ew")
            self.field_rows[key] = row
            self.row += 1
        self.time_controls.steady_iteration = self.widgets["ITER"]
        self.time_controls.refresh()
        self.freestream_controls = FreestreamControls(fluid, self.inputs["SOLVER"], self.inputs["INIT_OPTION"],
                                                      lambda reynolds: self._update_fields(), help_button=self._help_button)
        self.freestream_controls.grid(row=freestream_row, column=0, sticky="w", pady=5)
        watched = [self.inputs[key] for key in ("SOLVER", "KIND_TURB_MODEL", "KIND_TRANS_MODEL", "FLUID_MODEL",
                   "INIT_OPTION", "CONV_NUM_METHOD_FLOW", "MUSCL_FLOW", "TIME_DISCRE_FLOW", "MUSCL_TURB",
                   "TIME_DISCRE_TURB", "TIME_DOMAIN", "CONV_FIELD")]
        watched += [self.wall_mode, host.run_execution_mode, self.stop_values["mode"]]
        self.visibility_traces = [(var, var.trace_add("write", self._update_fields)) for var in watched]
        self._update_fields()
        # Scope the compact layout to Single case; other shared forms retain their layout.
        pending = list(pages.values())
        while pending:
            widget = pending.pop()
            if isinstance(widget, ParameterRow):
                widget.use_inline_layout()
            pending.extend(widget.winfo_children())
        # Bind after constructing every field, including nested execution/time controls.
        for title, canvas in self.parameter_canvases.items():
            bind_parameter_scrolling(canvas, parameter_scrollbars[title])
        from .cfd_parameter_study_ui import ParameterStudyControls, open_analysis_tool
        self.study_controls = ParameterStudyControls(self)
        self.case_menu.add_separator()
        for label, page in (("Attached-shock reference", "shock"), ("Field diagnostics", "fields"),
                            ("Open legacy supersonic study", "legacy")):
            self.case_menu.add_command(label=label, command=lambda p=page: open_analysis_tool(self.host, p))
        self.bind("<Destroy>", self._destroy)

    def import_design_references(self):
        selected = filedialog.askopenfilename(parent=self, title="Import aircraft design references",
                                             filetypes=(("HELIX geometry JSON or design YAML", "*.json *.yaml *.yml"),))
        if not selected:
            return
        try:
            references = read_design_references(Path(selected))
            for key, value in references.items():
                self.inputs[key].set(value)
            self.prepared = None
            self.message.set(f"Imported wing reference area {references['REF_AREA']} m² and MAC {references['REF_LENGTH']} m from {Path(selected).name}. "
                             "Confirm this design matches your mesh. "
                             + ("Moment origin imported from HELIX. " if 'REF_ORIGIN_MOMENT_X' in references else "Moment origin is unchanged. ")
                             + "Run saved case still uses its saved snapshot.")
        except (OSError, ValueError) as exc:
            self._error(exc)

    def choose_mesh(self):
        selected = filedialog.askopenfilename(parent=self, filetypes=(("SU2 mesh", "*.su2"),))
        if selected:
            self.autofill_markers(Path(selected))

    def autofill_markers(self, path=None):
        from .cfd_transfer import inspect_3d_mesh
        try:
            if path is None and not self.mesh.get().strip():
                raise ValueError("Choose a 3D SU2 mesh first.")
            path = Path(path if path is not None else self.mesh.get())
            topology = inspect_3d_mesh(path)
            assignments, unknown = suggest_boundary_assignments(topology["markers"])
            self.mesh.set(str(path))
            for role, variable in (("wall", self.walls), ("farfield", self.farfield), ("symmetry", self.symmetry)):
                variable.set(", ".join(assignments[role]))
            if not self.output.get().strip():
                self.output.set(str(path.resolve().parent))
            self.prepared = None
            self.message.set(f"3D mesh: {topology['nodes']} nodes, {topology['cells']} cells. "
                             + "Markers: " + ", ".join(topology["markers"])
                             + (". Assign unrecognized/ambiguous markers manually: " + ", ".join(unknown)
                                if unknown else ". Confirm the autofilled boundary assignments."))
        except (ValueError, OSError) as exc:
            self._error(exc)

    def load_saved_mesh(self):
        try:
            if self.host.run_process is not None or self.host._optimization_running() or getattr(self.host, "session_busy", False):
                raise ValueError("Wait for the current mesher, solver, study or session operation to finish first.")
            drafts = getattr(self.host, "_mesh_drafts", {}).get("3d")
            if drafts is None:
                raise ValueError("Save a completed mesh in the 3D Mesh panel first, or browse to an existing SU2 mesh.")
            result = drafts.result or {}
            if result.get("status") == "incomplete" or (result.get("owned_step") and not result.get("eligible_for_run")):
                raise ValueError("This mesh was saved for inspection only.")
            path = drafts.saved()
            self.accept_generated_mesh(dict(drafts.result, mesh_path=str(path)))
        except (ValueError, OSError, KeyError, TypeError) as exc:
            self._error(exc)

    def open_case_folder(self):
        try:
            if self.config_path is None:
                raise ValueError("Save a new case first.")
            directory = self.config_path.resolve().parent
            if os.name == "nt":
                os.startfile(str(directory))
            else:
                subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(directory)])
        except (OSError, ValueError) as exc:
            self._error(exc)

    def _help_button(self, parent, key, row, column=2):
        text = RUN3D_HELP[key]
        button = ttk.Button(parent, text="?", width=3,
                            command=lambda: messagebox.showinfo("3D run setting help", text, parent=self))
        if column is None:
            button.pack(side="left", padx=(5, 0))
        else:
            button.grid(row=row, column=column, sticky="w", padx=(4, 0))
        self.help_buttons[key] = button

    def _field(self, label, variable, browse=None, *, help_key):
        row = ParameterRow(self.form, label, variable, key=help_key, help_button=self._help_button, browse=browse)
        row.grid(row=self.row, column=0, sticky="ew")
        self.field_rows[help_key] = row
        self.row += 1

    def _input(self, label, key, variable, choices=None):
        row = ParameterRow(self.form, label, variable, key=key, help_button=self._help_button, choices=choices)
        row.grid(row=self.row, column=0, sticky="ew")
        self.field_rows[key] = row
        self.widgets[key] = row.widget
        self.row += 1

    def _update_fields(self, *_args):
        if self._updating_fields:
            return
        self._updating_fields = True
        try:
            solver = self.inputs["SOLVER"].get()
            inc = solver == "INC_RANS"
            viscous = solver != "EULER"
            rans = solver in {"RANS", "INC_RANS"}
            reynolds = viscous and not inc and self.inputs["INIT_OPTION"].get() == "REYNOLDS"
            family = self.inputs["KIND_TURB_MODEL"].get()
            self.widgets["CONV_NUM_METHOD_FLOW"].configure(values=INC_FLOW_SCHEMES if inc else CHOICES["CONV_NUM_METHOD_FLOW"])
            self.widgets["TIME_DISCRE_FLOW"].configure(values=("EULER_IMPLICIT",) if inc else CHOICES["TIME_DISCRE_FLOW"])
            self.widgets["CONV_FIELD"].configure(values=("RMS_PRESSURE", "LIFT", "DRAG") if inc else CHOICES["CONV_FIELD"])
            if inc:
                if self.inputs["CONV_NUM_METHOD_FLOW"].get() not in INC_FLOW_SCHEMES:
                    self.inputs["CONV_NUM_METHOD_FLOW"].set("FDS")
                self.inputs["TIME_DISCRE_FLOW"].set("EULER_IMPLICIT")
                if self.inputs["CONV_FIELD"].get() == "RMS_DENSITY":
                    self.inputs["CONV_FIELD"].set("RMS_PRESSURE")
            else:
                if self.inputs["CONV_NUM_METHOD_FLOW"].get() == "FDS":
                    self.inputs["CONV_NUM_METHOD_FLOW"].set("ROE")
                if self.inputs["CONV_FIELD"].get() == "RMS_PRESSURE":
                    self.inputs["CONV_FIELD"].set("RMS_DENSITY")
            if not rans or family != "SST":
                self.inputs["KIND_TRANS_MODEL"].set("NONE")
            lm = rans and self.inputs["KIND_TRANS_MODEL"].get() == "LM"
            if lm:
                self.inputs["SST_OPTIONS"].set("V2003m")
            turb_choices = turbulence_convective_choices({"SOLVER": solver, "KIND_TRANS_MODEL": self.inputs["KIND_TRANS_MODEL"].get()})
            self.widgets["CONV_NUM_METHOD_TURB"].configure(values=turb_choices)
            if "BOUNDED_SCALAR" not in turb_choices and self.inputs["CONV_NUM_METHOD_TURB"].get() == "BOUNDED_SCALAR":
                self.inputs["CONV_NUM_METHOD_TURB"].set("SCALAR_UPWIND")
            enabled = {"KIND_TURB_MODEL": rans, "KIND_TRANS_MODEL": rans and family == "SST",
                       "FLUID_MODEL": not inc, "MACH_NUMBER": not inc, "FREESTREAM_TEMPERATURE": not inc,
                       "INC_SPEED": inc, "INC_DENSITY_INIT": inc, "MU_CONSTANT": inc,
                       "FREESTREAM_PRESSURE": not inc and not reynolds, "REYNOLDS_NUMBER": reynolds, "REYNOLDS_LENGTH": reynolds,
                       "GAMMA_VALUE": not inc and self.inputs["FLUID_MODEL"].get() == "IDEAL_GAS",
                       "GAS_CONSTANT": not inc and self.inputs["FLUID_MODEL"].get() == "IDEAL_GAS",
                       "FREESTREAM_NU_FACTOR": rans and family != "SST", "SA_OPTIONS": rans and family != "SST",
                       "FREESTREAM_TURBULENCEINTENSITY": rans and family == "SST",
                       "FREESTREAM_TURB2LAMVISCRATIO": rans and family == "SST", "SST_OPTIONS": rans and family == "SST" and not lm,
                       "wall_mode": viscous and not inc, "wall_temperature": viscous and not inc and self.wall_mode.get() == "isothermal"}
            enabled.update(flow_numerics_fields({key: var.get() for key, var in self.inputs.items()}))
            enabled.update(turbulence_numerics_fields({key: var.get() for key, var in self.inputs.items()}))
            transient = self.inputs["TIME_DOMAIN"].get() == "YES"
            native = transient or self.stop_values["mode"].get() == "SU2 criteria"
            residual = self.inputs["CONV_FIELD"].get().startswith("RMS_")
            implicit = self.inputs["TIME_DISCRE_FLOW"].get() == "EULER_IMPLICIT" or (rans and self.inputs["TIME_DISCRE_TURB"].get() == "EULER_IMPLICIT")
            enabled.update({key: implicit for key in ("LINEAR_SOLVER", "LINEAR_SOLVER_PREC", "LINEAR_SOLVER_ERROR", "LINEAR_SOLVER_ITER")})
            enabled.update(CONV_FIELD=native, CONV_STARTITER=native,
                           CONV_RESIDUAL_MINVAL=native and residual,
                           CONV_CAUCHY_ELEMS=native and not residual, CONV_CAUCHY_EPS=native and not residual)
            for key, active in enabled.items():
                self.widgets[key].configure(state=("readonly" if isinstance(self.widgets[key], ttk.Combobox) else "normal") if active else "disabled")

            for key, row in self.field_rows.items():
                active = enabled.get(key, True)
                if key in {"mpi_executable", "processes"}:
                    active = self.host.run_execution_mode.get() == "MPI"
                row.grid() if active else row.grid_remove()
            for title, active in (("Turbulence & transition", rans), ("Turbulence & transition transport", rans),
                                   ("Wall conditions", viscous and not inc), ("SU2 convergence criteria", native)):
                self.sections[title].grid() if active else self.sections[title].grid_remove()
            if hasattr(self, "freestream_controls"):
                self.freestream_controls.grid() if viscous and not inc else self.freestream_controls.grid_remove()
        finally:
            self._updating_fields = False

    def _destroy(self, event):
        if event.widget is self:
            if hasattr(self, "study_controls"):
                self.study_controls.destroy()
            for var, trace in getattr(self, "visibility_traces", []):
                var.trace_remove("write", trace)
        super()._destroy(event)

    def visual_preflight(self):
        from .cfd_preflight_ui import PreflightWindow
        # Capture Tk state once; the background worker never accesses widgets.
        names = lambda variable: [name.strip() for name in variable.get().split(",") if name.strip()]
        inputs = {key: (DEFAULT_VALUES[key] if key in self.field_rows and not self.field_rows[key].winfo_manager()
                        else var.get()) for key, var in self.inputs.items()}
        mesh = Path(self.mesh.get())
        options = dict(walls=names(self.walls), farfield=names(self.farfield), symmetry=names(self.symmetry),
                       wall_mode=self.wall_mode.get(), wall_temperature=self.wall_temperature.get(),
                       output_fields=self.output_fields.get(), output_surface=self.output_surface.get(),
                       output_restart=self.output_restart.get())
        stopping = self.stop_controls.snapshot()
        all_inputs = {key: var.get() for key, var in self.inputs.items()}
        threshold = self.host._mesh3d_variables["minimum_quality"].get()
        def prepare():
            config, audit = build_run3d_case(mesh, inputs, **options)
            audit["tetrahedron_warning_level"] = threshold
            RunStopOptions.from_values(stopping, all_inputs)
            config = config_with_stopping(config, stopping)
            audit["run_stopping"] = stopping
            audit["config_sha256"] = hashlib.sha256(config.encode("utf-8")).hexdigest()
            return config, audit
        PreflightWindow(self, mesh, prepare)

    def case_snapshot(self):
        """Capture the active shared form once for a single case or a study."""
        names = lambda var: [name.strip() for name in var.get().split(",") if name.strip()]
        return dict(inputs={key: (DEFAULT_VALUES[key] if key in self.field_rows and not self.field_rows[key].winfo_manager()
                                  else var.get()) for key, var in self.inputs.items()},
                    stopping=self.stop_controls.snapshot(), options=dict(
                        walls=names(self.walls), farfield=names(self.farfield), symmetry=names(self.symmetry),
                        wall_mode=self.wall_mode.get(), wall_temperature=self.wall_temperature.get(),
                        output_fields=self.output_fields.get(), output_surface=self.output_surface.get(),
                        output_restart=self.output_restart.get()))

    def review(self):
        self.prepared = None
        try:
            from .cfd_parameter_study import build_case
            self.prepared = build_case(Path(self.mesh.get()), self.case_snapshot())
            config, audit = self.prepared
            self.console.delete("1.0", "end")
            from .cfd_resources import review_text
            self.console.insert("end", review_text(audit, config))
            self.tabs.select(self.console_tab)
            self.display_tabs.select(self.configuration_tab)
            self.message.set("Standalone 3D configuration reviewed. No solver run or files written.")
            return True
        except (ValueError, OSError, KeyError, TypeError) as exc:
            self._error(exc)
            return False

    def save_case(self):
        previous = self.config_path
        super().save_case()
        self.host._run3d_config_path = self.config_path
        if self.config_path is not None and self.config_path != previous:
            from copy import deepcopy
            bridge = getattr(self.host, '_skyfall_design_bridge', None)
            self._skyfall_case_revision = deepcopy(bridge.state['installed']) if bridge else None

    def _error(self, error):
        if isinstance(error, ReferenceInputError):
            canvas = self.parameter_canvases['Physics & references']
            self.tabs.select(canvas.master)
            self.update_idletasks()
            row = self.field_rows[error.key]
            form = row.master.master
            offset = row.master.winfo_y() + row.winfo_y()
            canvas.yview_moveto(max(0, offset - 20) / max(1, form.winfo_reqheight()))
            self.widgets[error.key].focus_set()
            self.message.set(str(error))
        messagebox.showerror("3D Run", str(error), parent=self)

    def _show_capsule_console(self):
        self.tabs.select(self.console_tab)
        self.display_tabs.select(self.configuration_tab)
        self.console.see('end')

    def show_live_run(self):
        self.tabs.select(self.console_tab)
        self.display_tabs.select(self.live_tab)

    def run_case(self):
        self.show_live_run()
        super().run_case()

    def view_results(self):
        controls = getattr(self, 'study_controls', None)
        if controls is not None and controls.mode.get() == 'Parameter study' and controls.study is not None:
            controls.results()
        else:
            super().view_results()

    def generate_and_run(self):
        if getattr(self, "study_controls", None) is not None and self.study_controls.mode.get() == "Parameter study":
            self.study_controls.prepare()
            return
        if self.host._optimization_running() or self.host.run_process is not None:
            self._error("Stop the current solver or study first.")
            return
        if hasattr(self, "run_iterations"):
            self.message.set("Checking the mesh and saving the case before launch…")
            self.show_live_run()
            self.update_idletasks()
        previous = self.config_path
        self.save_case()
        if self.config_path is not None and self.config_path != previous:
            self.run_case()
        elif hasattr(self, "run_iterations") and self.tabs.select() == str(self.console_tab):
            self.message.set("The case could not be saved. SU2_CFD did not start.")

    def accept_generated_mesh(self, result, *, expected_job_id=None, expected_previous_mesh=None):
        from .cfd_mesh3d import validate_mesh_result
        path, settings, topology = validate_mesh_result(result, expected_job_id=expected_job_id)
        Run3dFrame.apply_generated_mesh(self, path, settings, topology, expected_previous_mesh=expected_previous_mesh)

    def apply_generated_mesh(self, path, settings, topology, *, expected_previous_mesh=None):
        """Apply an already validated mesh snapshot on the UI thread."""
        if expected_previous_mesh is not None and self.mesh.get() != expected_previous_mesh:
            raise ValueError("Run mesh selection changed while meshing; automatic handoff left it untouched.")
        self.mesh.set(str(path))
        self.walls.set(settings.wall_marker)
        self.farfield.set(settings.farfield_marker)
        self.symmetry.set("")
        if not self.output.get().strip():
            self.output.set(str(path.parent))
        self.prepared = None
        self.config_path = None
        self.host._run3d_config_path = None
        self.message.set(f"Generated 3D mesh loaded: {topology['nodes']} nodes, {topology['cells']} cells. Set or confirm your physical/reference inputs before running.")


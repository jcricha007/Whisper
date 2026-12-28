"""Integrated CFD workspace with a functional 2D mesh editor."""

from __future__ import annotations

import os
import math
import queue
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

from .cfd_mesh import MeshSettings, read_airfoil_file, validate_settings
from .cfd_execution_ui import OpenMPControls
from .cfd_parameter_help import RUN_HELP
from .cfd_freestream_ui import FreestreamControls
from .cfd_models import MODEL_DEFAULTS, SOLVERS, model_updates, residual_fields, velocity_state
from .cfd_numerics import (FLOW_SCHEMES, INC_FLOW_SCHEMES, JST_SCHEMES, NEW_NUMERICS_DEFAULTS,
                           NUMERICS_HELP, flow_numerics_fields, flow_numerics_updates,
                           TURB_NUMERICS_DEFAULTS, TURB_NUMERICS_CHOICES, TURB_NUMERICS_LABELS,
                           turbulence_convective_choices, turbulence_numerics_fields, turbulence_numerics_updates)
from .cfd_time import TIME_DEFAULTS, time_updates, validate_restart_files
from .cfd_time_ui import TimeControls
from .cfd_run_stop import (STOP_DEFAULTS, RunStopOptions, RunStopResult, AccuracyRun,
                           stopping_from_config, config_with_stopping, watch_runtime)
from .cfd_run_stop import RunProgress
from .cfd_study_live_ui import RunIterationsFrame
from .cfd_run_stop_ui import RunStopControls
from .cfd_run import (
    DEFAULT_CONFIG,
    build_su2_command,
    openmp_thread_count,
    find_executable,
    parse_config,
    relative_mesh_value,
    safe_su2_filename,
    strip_generated_settings,
    update_config,
    wall_visualization_updates,
)
from .cfd_view import (
    PARAVIEW_EXTENSIONS,
    build_paraview_command,
    find_paraview_executable,
    open_with_default_application,
    scan_case_results,
    classify_result,
)


HELP_TEXT = {
    "KIND_TRANS_MODEL": "With SST, select LM to predict laminar-to-turbulent transition using SST-2003 and Langtry–Menter correlations. NONE uses fully turbulent RANS. Transition onset depends on the incoming turbulence and mesh resolution; use representative experiment or flight conditions.",
    "FREESTREAM_NU_FACTOR": "SA variable divided by freestream kinematic viscosity. Used only with SA/SA-negative.",
    "FREESTREAM_TURBULENCEINTENSITY": "Incoming turbulence intensity as a fraction: 0.0015 means 0.15%. Used by SST and SST + LM. Transition onset can be sensitive to this input; use measured or justified conditions.",
    "FREESTREAM_TURB2LAMVISCRATIO": "Incoming turbulent-to-laminar viscosity ratio for SST and SST + LM. Together with intensity it defines the incoming turbulence state.",
    "INC_SPEED": "Dimensional freestream speed in metres per second. Speed and flow angle define SU2's incompressible velocity vector.",
    "INC_DENSITY_INIT": "Constant fluid density in kg/m³ for incompressible RANS. Used with speed and dynamic viscosity to derive Reynolds number.",
    "MU_CONSTANT": "Constant dynamic viscosity in Pa·s for incompressible RANS. Reynolds number equals density times speed times reference length divided by viscosity.",
    "airfoil_file": "Coordinate file describing the airfoil. Standard NACA/UIUC two-column files, Lednicer files with separate surface counts, and the older three-column millimetre export are accepted.",
    "output_dir": "Optional default folder for Save mesh. Generated meshes stay temporary until you save one explicitly.",
    "chord_m": "Physical chord used to scale normalized NACA/UIUC coordinates. A value of 1 makes the leading-edge-to-trailing-edge distance one metre. Legacy XYZ-millimetre files are already dimensional.",
    "farfield_shape": "Outer boundary of the 2D flow domain. A circle is a simple general choice. A rectangle gives separate inlet, outlet, upper, and lower distances.",
    "farfield_radius_chords": "Radius of a circular farfield in chord lengths. A larger domain reduces outer-boundary influence but generally creates more cells.",
    "upstream_chords": "Distance from the leading edge to the rectangular inlet, in chord lengths. This gives the incoming flow room to settle.",
    "downstream_chords": "Distance from the leading edge to the rectangular outlet, in chord lengths. Increase it for long wakes, separation, or high angle of attack.",
    "top_chords": "Distance from the chord line to the rectangular upper boundary, in chord lengths.",
    "bottom_chords": "Distance from the chord line to the rectangular lower boundary, in chord lengths.",
    "farfield_size_fraction": "Target element size at the outer boundary divided by chord. Larger values are coarser and cheaper; smaller values retain more farfield detail.",
    "airfoil_size_fraction": "Target element size on the airfoil divided by chord. Smaller values resolve curvature and pressure gradients better but increase cell count.",
    "distance_sampling": "Number of samples used to measure distance from the airfoil. Higher values make refinement follow the shape more accurately; 100–300 is usually sufficient.",
    "distance_min_chords": "Distance from the airfoil, in chords, over which the smallest surface-scale elements are retained.",
    "distance_max_chords": "Distance from the airfoil, in chords, by which cells have grown to the farfield size. A larger value creates a gentler transition.",
    "curvature_points": "Curvature-based boundary resolution. Higher values place more elements around tightly curved geometry.",
    "boundary_layer_enabled": "Adds thin wall-normal layers around the airfoil. Enable this for viscous CFD when wall shear and near-wall flow matter; it is normally unnecessary for inviscid analysis.",
    "boundary_layer_first_height_fraction": "First cell height off the wall divided by chord. Choose this from Reynolds number and target y+. This is usually the most important viscous-mesh setting.",
    "boundary_layer_growth_ratio": "Ratio between successive wall-normal cell heights. Roughly 1.1–1.25 is common. Lower values are smoother but need more layers.",
    "boundary_layer_extent_mode": "Choose whether the boundary-layer extent is controlled by a requested layer count or by a total physical thickness. Gmsh uses first-cell height, growth ratio, and thickness internally; layer-count mode calculates the matching thickness for you.",
    "boundary_layer_layers": "Number of cells through the boundary layer. Use enough to reach the outer flow without a sudden jump in cell size.",
    "boundary_layer_thickness_fraction": "Total boundary-layer mesh thickness divided by chord. It should cover the expected physical boundary layer.",
    "boundary_layer_quads": "Creates quadrilateral boundary-layer cells. Quads are usually preferred because they align with strong wall-normal gradients.",
    "mesh_algorithm": "Gmsh's 2D triangle-generation method. Algorithm 6, Frontal-Delaunay, is a reliable external-flow default.",
    "element_order": "Order 1 produces robust straight-sided linear elements. Order 2 produces curved quadratic elements and requires solver support.",
    "extend_size_from_boundary": "Allows boundary sizes to spread into the domain. Usually leave this off when the distance field is controlling growth.",
    "size_from_points": "Allows point characteristic sizes to refine nearby cells. Usually leave this off because the distance field already controls sizing.",
    "airfoil_marker": "Exported name for the airfoil boundary. It does not alter the mesh; the solver uses it to assign a wall condition.",
    "farfield_marker": "Exported name for the outer boundary. It does not alter the mesh; the solver uses it for farfield or inlet/outlet conditions.",
    "fluid_marker": "Exported name for the fluid region. It is an organizational and solver-facing label, not a mesh-quality setting.",
    "show_gmsh": "Opens the Gmsh viewer after generation so the mesh can be inspected before running a solver.",
}


VIEW_HELP = {
    "case_directory": "Folder containing the CFG and files written by SU2. Refresh scans this folder for ParaView datasets and SU2 history/surface tables. Keeping each case in its own folder prevents results from different runs from being mixed.",
    "paraview_executable": "Path to paraview.exe. The embedded 3D panel uses pvpython from the same installation. ParaView displays SU2 volume and surface datasets, including pressure, Mach number, density, and other fields written by the solver. The executable is detected automatically when possible; Browse can select another installation.",
    "result_filter": "Limits the result list to all supported files, ParaView field datasets, or tabular history/surface files. Filtering changes only what is shown here; it does not alter or delete solver output.",
    "result_files": "Files detected in the case folder. Selecting a table or an ASCII surface VTK shows graphs, metrics and data here. View wall y+ opens a surface snapshot, or recovers saved y+ from volume VTU using its matching surface CSV. Minimum, maximum, mean and P95 use all wall points. Open in ParaView still displays field datasets. Newest files appear first.",
}


class CfdUI:
    """CFD page hosted by the Whisper launcher."""

    def __init__(self, master: tk.Misc, *, standalone: bool = True, hosted: bool = False) -> None:
        self.container = master
        self.toplevel = master.winfo_toplevel()
        self.toplevel.title("Whisper — CFD")
        if standalone:
            self.toplevel.geometry("1180x860")
            self.toplevel.minsize(980, 720)

        defaults = MeshSettings()
        self.dimension = tk.StringVar(value="3D" if hosted else "2D")
        self.airfoil_file = tk.StringVar()
        self.output_dir = tk.StringVar()
        self.chord_m = tk.StringVar(value="1.0")
        self.show_gmsh = tk.BooleanVar(value=True)
        self.farfield_shape = tk.StringVar(value=defaults.farfield_shape)
        self.extend_size_from_boundary = tk.BooleanVar(value=defaults.extend_size_from_boundary)
        self.size_from_points = tk.BooleanVar(value=defaults.size_from_points)
        self.boundary_layer_enabled = tk.BooleanVar(value=defaults.boundary_layer_enabled)
        self.boundary_layer_extent_mode = tk.StringVar(value=defaults.boundary_layer_extent_mode)
        self.boundary_layer_quads = tk.BooleanVar(value=defaults.boundary_layer_quads)
        self.status = tk.StringVar(value="Ready")
        self.values = {
            "airfoil_size_fraction": tk.StringVar(value=str(defaults.airfoil_size_fraction)),
            "farfield_radius_chords": tk.StringVar(value=str(defaults.farfield_radius_chords)),
            "farfield_size_fraction": tk.StringVar(value=str(defaults.farfield_size_fraction)),
            "distance_sampling": tk.StringVar(value=str(defaults.distance_sampling)),
            "distance_min_chords": tk.StringVar(value=str(defaults.distance_min_chords)),
            "distance_max_chords": tk.StringVar(value=str(defaults.distance_max_chords)),
            "curvature_points": tk.StringVar(value=str(defaults.curvature_points)),
            "mesh_algorithm": tk.StringVar(value=str(defaults.mesh_algorithm)),
            "element_order": tk.StringVar(value=str(defaults.element_order)),
            "upstream_chords": tk.StringVar(value=str(defaults.upstream_chords)),
            "downstream_chords": tk.StringVar(value=str(defaults.downstream_chords)),
            "top_chords": tk.StringVar(value=str(defaults.top_chords)),
            "bottom_chords": tk.StringVar(value=str(defaults.bottom_chords)),
            "boundary_layer_first_height_fraction": tk.StringVar(
                value=str(defaults.boundary_layer_first_height_fraction)
            ),
            "boundary_layer_growth_ratio": tk.StringVar(
                value=str(defaults.boundary_layer_growth_ratio)
            ),
            "boundary_layer_layers": tk.StringVar(value=str(defaults.boundary_layer_layers)),
            "boundary_layer_thickness_fraction": tk.StringVar(
                value=str(defaults.boundary_layer_thickness_fraction)
            ),
            "airfoil_marker": tk.StringVar(value=defaults.airfoil_marker),
            "farfield_marker": tk.StringVar(value=defaults.farfield_marker),
            "fluid_marker": tk.StringVar(value=defaults.fluid_marker),
        }
        run_defaults = parse_config(DEFAULT_CONFIG)
        run_keys = (
            "SOLVER", "KIND_TURB_MODEL", "RESTART_SOL", "SOLUTION_FILENAME", "MACH_NUMBER", "AOA",
            "INIT_OPTION", "FREESTREAM_OPTION", "FREESTREAM_DENSITY",
            "FREESTREAM_PRESSURE", "FREESTREAM_TEMPERATURE", "GAMMA_VALUE",
            "GAS_CONSTANT", "REYNOLDS_NUMBER", "REYNOLDS_LENGTH", "REF_LENGTH",
            "REF_AREA", "REF_ORIGIN_MOMENT_X", "REF_ORIGIN_MOMENT_Y",
            "REF_DIMENSIONALIZATION", "NUM_METHOD_GRAD", "CONV_NUM_METHOD_FLOW",
            "JST_SENSOR_COEFF", "MUSCL_FLOW",
            "SLOPE_LIMITER_FLOW", "TIME_DISCRE_FLOW", "CFL_NUMBER", "CFL_ADAPT",
            "CFL_ADAPT_PARAM", "ITER", "LINEAR_SOLVER", "LINEAR_SOLVER_PREC",
            "LINEAR_SOLVER_ERROR", "LINEAR_SOLVER_ITER", "MGLEVEL", "MGCYCLE",
            "CONV_FIELD", "CONV_RESIDUAL_MINVAL", "CONV_STARTITER",
            "CONV_CAUCHY_ELEMS", "CONV_CAUCHY_EPS", "TIME_DOMAIN",
            "TIME_MARCHING", "TIME_STEP", "MAX_TIME", "TIME_ITER", "TABULAR_FORMAT",
            "CONV_FILENAME", "RESTART_FILENAME", "VOLUME_FILENAME", "SURFACE_FILENAME",
            "OUTPUT_WRT_FREQ", "OUTPUT_FILES", "SCREEN_OUTPUT",
        )
        run_keys += tuple(MODEL_DEFAULTS) + tuple(NEW_NUMERICS_DEFAULTS) + tuple(TURB_NUMERICS_DEFAULTS) + tuple(key for key in TIME_DEFAULTS if key not in run_keys)
        fallback_values = {
            "KIND_TURB_MODEL": "SA",
            "INIT_OPTION": "REYNOLDS",
            "FREESTREAM_OPTION": "TEMPERATURE_FS",
            "FREESTREAM_DENSITY": "1.225",
            "REYNOLDS_NUMBER": "6.5E6",
            "REYNOLDS_LENGTH": "1.0",
            "TIME_DOMAIN": "NO",
            "TIME_MARCHING": "DUAL_TIME_STEPPING-2ND_ORDER",
            "TIME_STEP": "0.001",
            "MAX_TIME": "1.0",
            "TIME_ITER": "1000",
            "REF_DIMENSIONALIZATION": "DIMENSIONAL",
            "JST_SENSOR_COEFF": "( 0.5, 0.02 )",
        }
        fallback_values.update(MODEL_DEFAULTS)
        fallback_values.update(NEW_NUMERICS_DEFAULTS)
        fallback_values.update(TURB_NUMERICS_DEFAULTS)
        fallback_values.update(TIME_DEFAULTS)
        self.run_default_values = {
            key: run_defaults.get(key, fallback_values.get(key, "")) for key in run_keys
        }
        self.run_values = {
            key: tk.StringVar(value=value) for key, value in self.run_default_values.items()
        }
        self.run_form_baseline = dict(self.run_default_values)
        self.run_stop_values = {key: tk.StringVar(value=value) for key, value in STOP_DEFAULTS.items()}
        self.run_config_path = tk.StringVar()
        self.run_mesh_path = tk.StringVar()
        self.run_su2_executable = tk.StringVar(value=find_executable("SU2_CFD"))
        self._file_paths = {"su2": self.run_su2_executable}
        self.run_execution_mode = tk.StringVar(value="serial")
        self.run_mpi_executable = tk.StringVar(
            value=find_executable("mpiexec") or find_executable("mpirun")
        )
        self.run_processes = tk.StringVar(value="1" if os.name == "nt" else "2")
        self.run_openmp_enabled = tk.BooleanVar(value=False)
        self.run_threads = tk.StringVar(value=str(min(4, os.cpu_count() or 1)))
        self.run_copy_mesh = tk.BooleanVar(value=True)
        self.run_airfoil_marker = tk.StringVar(value="airfoil")
        self.run_farfield_marker = tk.StringVar(value="farfield")
        self.run_wall_thermal_type = tk.StringVar(value="adiabatic")
        self.run_wall_temperature = tk.StringVar(value="300.0")
        self.run_config_text = DEFAULT_CONFIG
        self.run_process: subprocess.Popen[str] | AccuracyRun | None = None
        self.run_output_queue: queue.Queue[str | RunProgress | RunStopResult | int | None] = queue.Queue()
        self.run_console: tk.Text | None = None
        self.view_case_directory = tk.StringVar()
        self.view_paraview_executable = tk.StringVar(
            value=find_paraview_executable(Path(r"D:\Applications\Paraview"))
        )
        self.view_filter = tk.StringVar(value="All supported results")
        self.view_selection_details = tk.StringVar(value="Select a result to inspect or open.")
        self.view_tree: ttk.Treeview | None = None
        self.view_result_paths: dict[str, Path] = {}
        self.session_path = None
        self.session_busy = False
        self.session_events = queue.Queue()
        self._session_after_ids = set()
        self.session_label = tk.StringVar(master=self.container, value="Session not saved")
        self._hosted = hosted
        self._build_window()
        from whisper.branding import apply_tk_brand
        apply_tk_brand(self.container)
        self.container.bind("<Destroy>", self._on_destroy, add="+")

    def _build_window(self) -> None:
        from .workflow_ui import style_workbench
        self.ui_font = style_workbench(self.container)
        header = ttk.Frame(self.container, padding=(14, 12, 14, 6))
        self.header = header
        if not self._hosted:
            header.pack(fill="x")
        if not self._hosted:
            from whisper.branding import load_logo
            self.brand_image = load_logo(header, width=95, height=55)
            ttk.Label(header, image=self.brand_image, text="" if self.brand_image else "WHISPER",
                      font=(self.ui_font, 18, "bold")).pack(side="left")
            if self.brand_image is not None and self.container is self.toplevel:
                self.toplevel.iconphoto(False, self.brand_image)
        sessions = ttk.Frame(header)
        sessions.pack(side="left", padx=0 if self._hosted else 20)
        self.session_buttons = []
        for label, command in (("Open session…", self._open_session), ("Save session", self._save_session),
                               ("Save session as…", lambda: self._save_session(save_as=True))):
            button = ttk.Button(sessions, text=label, command=command)
            button.pack(side="left", padx=3)
            self.session_buttons.append(button)
        ttk.Label(sessions, textvariable=self.session_label).pack(side="left", padx=8)
        selector = ttk.Frame(header)
        selector.pack(side="right")
        ttk.Label(selector, text="Analysis dimension:").pack(side="left", padx=(0, 8))
        for dimension in ("2D", "3D"):
            ttk.Radiobutton(
                selector,
                text=dimension,
                value=dimension,
                variable=self.dimension,
                command=self._refresh_tabs,
            ).pack(side="left", padx=3)

        from .workspace_layout import WorkspaceLayout
        self.workspace_layout = WorkspaceLayout(
            self.container, status=self.status, session=self.session_label, dimension=self.dimension)
        self.workspace_layout.pack(fill="both", expand=True, padx=10, pady=(0, 8))
        self.sidebar = self.workspace_layout.navigation
        self.sidebar.configure(bg="#141619")
        style = ttk.Style(self.container)
        style.layout("Workflow.TNotebook.Tab", [])
        self.notebook = ttk.Notebook(self.workspace_layout.content, style="Workflow.TNotebook")
        self.notebook.pack(fill="both", expand=True)
        self.notebook.bind("<<NotebookTabChanged>>", self._update_workspace_context, add="+")
        self.mesh_tab = ttk.Frame(self.notebook, padding=12)
        self.run_tab = ttk.Frame(self.notebook, padding=12)
        self.view_tab = ttk.Frame(self.notebook, padding=12)
        self.notebook.add(self.mesh_tab, text="Mesh")
        self.notebook.add(self.run_tab, text="Run")
        self.notebook.add(self.view_tab, text="View")
        from .cfd_study_ui import StudyFrame
        self.study_frame = StudyFrame(self.notebook, self)
        self.notebook.add(self.study_frame, text="Full pipeline optimization")
        self.mesh_study_frame = StudyFrame(self.notebook, self, mesh_only=True)
        self.notebook.add(self.mesh_study_frame, text="Mesh optimization")
        from .workspace_paths import link_study_folders
        link_study_folders(self)
        from .cfd_transfer_ui import TransferFrame
        self.transfer_frame = TransferFrame(self.notebook, self)
        self.notebook.add(self.transfer_frame, text="3D case transfer")
        from .project_ui import ProjectFrame
        self.project_frame = ProjectFrame(self.notebook, self)
        self.notebook.add(self.project_frame, text="Projects & jobs")
        from .slipstream_ui import SlipstreamFrame
        self.slipstream_frame = SlipstreamFrame(self.notebook, self)
        self.notebook.add(self.slipstream_frame, text="Slipstream")
        from .qualification_ui import QualificationFrame
        self.qualification_frame = QualificationFrame(self.notebook, self)
        self.notebook.add(self.qualification_frame, text="Benchmarks & studies")
        from .workflow_ui import install_navigation
        install_navigation(self)
        for button in self.navigation_buttons.values():
            button.configure(highlightthickness=2, highlightcolor="#b6c2d0")
            button.bind("<FocusIn>", lambda event: self.workspace_layout.reveal_navigation(event.widget), add="+")
        self._refresh_tabs()

    def _update_workspace_context(self, event=None):
        selected = self.notebook.select()
        if selected:
            self.workspace_layout.workflow.set(self.notebook.tab(selected, "text"))

    def _optimization_running(self) -> bool:
        slipstream = getattr(self, "slipstream_frame", None)
        return bool(slipstream is not None and slipstream.active) or any(frame is not None and frame.running for frame in (
            getattr(self, "study_frame", None), getattr(self, "mesh_study_frame", None),
            getattr(self, "project_frame", None), getattr(self, "qualification_frame", None),
            getattr(self, "supersonic_frame", None)))

    def _session_loading_allowed(self) -> bool:
        if self.run_process is not None or self._optimization_running():
            messagebox.showinfo("Run active", "Stop the current mesher, solver or optimization before opening another session.", parent=self.toplevel)
            return False
        return True

    def _session_task(self, kind, path, task):
        self.session_busy = True
        for button in self.session_buttons:
            button.configure(state="disabled")
        self.status.set(f"{'Saving' if kind == 'save' else 'Opening'} session {path.name}…")
        events = self.session_events
        def worker():
            try:
                result = task()
            except Exception as exc:
                result = exc
            events.put((kind, path, result))
        threading.Thread(target=worker, daemon=True).start()
        self._session_after(75, self._poll_session)

    def _session_after(self, delay, callback):
        def invoke():
            self._session_after_ids.discard(timer)
            callback()
        timer = self.container.after_idle(invoke) if delay is None else self.container.after(delay, invoke)
        self._session_after_ids.add(timer)

    def _save_session(self, *, save_as=False):
        if getattr(self, '_skyfall_project_action', None):
            return self._skyfall_project_action('save_as' if save_as else 'save')
        if self.session_busy:
            return
        from .cfd_session import capture_session, write_session, EXTENSION
        path = self.session_path
        if path is None or save_as:
            case = self.run_config_path.get().strip()
            selected = filedialog.asksaveasfilename(parent=self.toplevel, title="Save complete CFD session",
                defaultextension=EXTENSION, initialfile=path.name if path else (Path(case).stem if case else "cfd_session") + EXTENSION,
                filetypes=(("Oxcart CFD session", "*" + EXTENSION),))
            if not selected:
                return
            path = Path(selected).resolve()
        try:
            payload = capture_session(self)
        except (ValueError, tk.TclError) as exc:
            messagebox.showerror("Unable to save session", str(exc), parent=self.toplevel)
            return
        self._session_task("save", path, lambda: write_session(path, payload))

    def _open_session(self):
        if getattr(self, '_skyfall_project_action', None):
            return self._skyfall_project_action('open')
        if self.session_busy or not self._session_loading_allowed():
            return
        from .cfd_session import read_session, EXTENSION
        selected = filedialog.askopenfilename(parent=self.toplevel, title="Open complete CFD session",
            filetypes=(("Oxcart CFD session", "*" + EXTENSION),))
        if selected:
            path = Path(selected).resolve()
            self._session_task("read", path, lambda: read_session(path))

    def _poll_session(self):
        try:
            kind, path, result = self.session_events.get_nowait()
        except queue.Empty:
            self._session_after(75, self._poll_session)
            return
        self.session_busy = False
        for button in self.session_buttons:
            button.configure(state="normal")
        try:
            if isinstance(result, Exception):
                raise result
            if kind == "read":
                from .cfd_session import prepare_inputs, validate_session
                payload = validate_session(self, result)
                if not self._session_loading_allowed():
                    return
                self._session_task("restore", path, lambda: prepare_inputs(path, payload))
                return
            if kind == "restore":
                from .cfd_session import restore_session
                if not self._session_loading_allowed():
                    return
                payload, missing = result
                restore_session(self, payload)
                verb = "Opened"
            else:
                missing = result
                verb = "Saved"
            self.session_path = path
            self.session_label.set(path.name if len(path.name) <= 30 else path.name[:27] + "…")
            message = f"{verb} complete CFD session: {path.name}. Mesh, Run, View and optimization settings preserved."
            if missing:
                message += " Some referenced inputs were unavailable: " + "; ".join(missing)
            if kind == "restore" and self.view_case_directory.get() and not Path(self.view_case_directory.get()).is_dir():
                message += " Results folder is missing; select its new location in View."
            elif kind == "restore" and payload["state"]["plot"]["path"] and not Path(payload["state"]["plot"]["path"]).is_file():
                message += " Saved result file is missing; select another available result in View."
            if kind == "restore" and payload.get("restore_notice"):
                message += " " + payload["restore_notice"]
            self.status.set(message)
        except Exception as exc:
            self.status.set("Session could not be saved or opened; see the error details.")
            messagebox.showerror("CFD session", str(exc), parent=self.toplevel)

    def invalidate_geometry_results(self):
        """Detach queued plots, tables and rendered fields from a replaced HELIX revision."""
        self.invalidate_case_results("HELIX geometry changed. Generate a new mesh and reselect results.")

    def invalidate_case_results(self, notice):
        """Retire the active case and its pending views while preserving files and form inputs."""
        self._plot_revision = object()
        self.run3d_frame.prepared = None
        self.run3d_frame.config_path = None
        self.run3d_frame._skyfall_case_revision = None
        self._run3d_config_path = None
        self.view_case_directory.set("")
        self.view_result_paths.clear()
        for item in self.view_tree.get_children():
            self.view_tree.delete(item)
        self.view_selection_details.set(notice)
        self.results_workspace.clear_view(notice, clear_case=True)

    def _restore_session_plot(self, state):
        revision = self._plot_revision = object()
        path = Path(state["path"]) if state["path"] else None
        if path is None or not path.is_file():
            return
        frame = self.view_table_frame
        for item, result in self.view_result_paths.items():
            if result == path:
                self.view_tree.selection_set(item)
                self.view_tree.see(item)
                break
        def apply(attempt=0):
            if (revision is not self._plot_revision or not frame.winfo_exists()
                    or frame is not self.view_table_frame):
                return
            if frame._loading and attempt < 150:
                self._session_after(100, lambda: apply(attempt + 1))
                return
            if frame.table is None or frame.table.path != path:
                return
            frame.endpoints.set(state["endpoints"])
            frame._sampling_changed()
            for key in ("axis", "preset", "window", "chord_origin", "chord_length"):
                getattr(frame, key).set(state[key])
            frame.columns.selection_clear(0, "end")
            for i, name in enumerate(frame.table.numeric):
                if name in state["columns"]:
                    frame.columns.selection_set(i)
            for tab in frame.tabs.tabs():
                if frame.tabs.tab(tab, "text") == state["tab"]:
                    frame.tabs.select(tab)
                    break
            frame.redraw()
        def load():
            if revision is self._plot_revision and frame.winfo_exists() and frame is self.view_table_frame:
                frame.load(path)
                self._session_after(100, apply)
        # Let queued tree-selection events finish before restoring an embedded
        # wall plot of a volume dataset normally opened externally.
        self._session_after(None, load)

    def _refresh_tabs(self) -> None:
        if any(getattr(getattr(self, name, None), "running", False)
               for name in ("project_frame", "qualification_frame", "supersonic_frame")):
            self.dimension.set(getattr(self, "_display_dimension", "2D"))
            return
        if self.run_process is not None:
            self.dimension.set(getattr(self, "_display_dimension", "2D"))
            return
        if self._optimization_running():
            self.dimension.set("2D")
            return
        for tab in (self.mesh_tab, self.run_tab, self.view_tab):
            for child in tab.winfo_children():
                child.destroy()
        if self.dimension.get() == "2D":
            self._build_2d_mesh(self.mesh_tab)
            self._build_2d_run(self.run_tab)
            self._build_2d_view(self.view_tab)
        else:
            from .cfd_run3d_ui import Run3dFrame
            self.run3d_frame = Run3dFrame(self.run_tab, self)
            self.run3d_frame.pack(fill="both", expand=True)
            from .cfd_mesh3d_ui import Mesh3dFrame
            self.mesh3d_frame = Mesh3dFrame(self.mesh_tab, self)
            self.mesh3d_frame.pack(fill="both", expand=True)
            self._build_2d_view(self.view_tab)

        self._display_dimension = self.dimension.get()
        # Dimension changes rebuild these pages after the initial brand pass.
        from whisper.branding import apply_tk_brand
        for tab in (self.mesh_tab, self.run_tab, self.view_tab):
            apply_tk_brand(tab)

    @staticmethod
    def _placeholder(parent: tk.Misc, message: str) -> None:
        ttk.Label(parent, text="Coming soon", font=("TkDefaultFont", 16, "bold")).pack(
            anchor="center", pady=(80, 10)
        )
        ttk.Label(parent, text=message, foreground="#b8bec6").pack(anchor="center")

    def _show_help(self, key: str) -> None:
        messagebox.showinfo("Mesh setting help", HELP_TEXT[key], parent=self.toplevel)

    def _help_button(self, parent: tk.Misc, key: str, row: int, column: int = 2) -> None:
        ttk.Button(parent, text="?", width=3, command=lambda: self._show_help(key)).grid(
            row=row, column=column, sticky="e", padx=(6, 0), pady=2
        )

    def _add_fields(self, parent: tk.Misc, fields, *, start_row: int = 0) -> None:
        for row, (label, key) in enumerate(fields, start=start_row):
            ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=2)
            ttk.Entry(parent, textvariable=self.values[key], width=13).grid(
                row=row, column=1, sticky="e", padx=(12, 0), pady=2
            )
            self._help_button(parent, key, row)

    def _skyfall_workspace_menus(self):
        busy = self.session_busy or self.run_process is not None or self._optimization_running()
        return [dict(title='Analysis', items=[dict(label=f'{dim} analysis' +
            (' (active)' if self.dimension.get() == dim else ''), enabled=not busy) for dim in ('2D', '3D')]),
            dict(title='Cases', items=[dict(label='Native cases / quality gates...', enabled=not busy)])]

    def _skyfall_workspace_invoke(self, group, index):
        if self.session_busy or self.run_process is not None or self._optimization_running():
            raise ValueError('Finish the active operation before changing workspaces')
        if group == 'Analysis':
            self.dimension.set(('2D', '3D')[index])
            self._refresh_tabs()
        elif group == 'Cases':
            self._skyfall_native_cases()

    def _build_2d_mesh(self, tab: tk.Misc) -> None:
        from .mesh_presets import build_preset_bar
        variables = dict(self.values)
        for key in ('farfield_shape', 'extend_size_from_boundary', 'size_from_points',
                    'boundary_layer_enabled', 'boundary_layer_extent_mode', 'boundary_layer_quads'):
            variables[key] = getattr(self, key)
        self.mesh_preset_bar = build_preset_bar(tab, variables, dimension=2,
            busy=lambda: self.session_busy or self.run_process is not None or self._optimization_running())
        self.mesh_preset_bar.pack(fill='x')
        actions = ttk.Frame(tab)
        actions.pack(fill="x", pady=(0, 8))
        ttk.Checkbutton(actions, text="Open Gmsh viewer after generating", variable=self.show_gmsh).pack(side="left")
        ttk.Button(actions, text="?", width=3, command=lambda: self._show_help("show_gmsh")).pack(side="left", padx=6)
        self.generate_mesh_button = ttk.Button(actions, text="Generate SU2 Mesh", command=self._generate)
        self.generate_mesh_button.pack(side="left", padx=6)
        ttk.Button(actions, text="View mesh…", command=self._view_mesh).pack(side="right", padx=6)
        self.load_mesh_button = ttk.Button(actions, text="Load saved mesh into Run", command=lambda: self.mesh_progress.load_saved(), state="disabled")
        self.load_mesh_button.pack(side="right", padx=3)
        self.save_mesh_button = ttk.Button(actions, text="Save mesh…", command=lambda: self.mesh_progress.save_mesh(), state="disabled")
        self.save_mesh_button.pack(side="right", padx=3)
        self.preview_mesh_button = ttk.Button(actions, text="Preview mesh", command=lambda: self.mesh_progress.preview_mesh(), state="disabled")
        self.preview_mesh_button.pack(side="right", padx=3)
        self.mesh_pages = ttk.Notebook(tab)
        self.mesh_pages.pack(fill="both", expand=True)
        setup = ttk.Frame(self.mesh_pages)
        self.mesh_pages.add(setup, text="Mesh settings")
        from .cfd_mesh_progress_ui import MeshProgressFrame
        self.mesh_progress = MeshProgressFrame(self.mesh_pages, self)
        self.mesh_pages.add(self.mesh_progress, text="Progress / logs")
        canvas = tk.Canvas(setup, highlightthickness=0)
        scrollbar = ttk.Scrollbar(setup, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        canvas.pack(fill="both", expand=True)
        tab = ttk.Frame(canvas, padding=10)
        inner = canvas.create_window((0, 0), window=tab, anchor="nw")
        tab.bind("<Configure>", lambda event: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda event: canvas.itemconfigure(inner, width=event.width))
        inputs = ttk.LabelFrame(tab, text="Files and scale", padding=10)
        inputs.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 8))
        ttk.Label(inputs, text="Airfoil coordinate file").grid(row=0, column=0, sticky="w")
        ttk.Entry(inputs, textvariable=self.airfoil_file, width=58).grid(
            row=1, column=0, sticky="ew", padx=(0, 8)
        )
        ttk.Button(inputs, text="Browse…", command=self._choose_airfoil).grid(row=1, column=1)
        self._help_button(inputs, "airfoil_file", 0, 2)
        ttk.Label(inputs, text="Default save folder (optional)").grid(row=2, column=0, sticky="w", pady=(8, 0))
        ttk.Entry(inputs, textvariable=self.output_dir, width=58).grid(
            row=3, column=0, sticky="ew", padx=(0, 8)
        )
        ttk.Button(inputs, text="Browse…", command=self._choose_output).grid(row=3, column=1)
        self._help_button(inputs, "output_dir", 2, 2)
        ttk.Label(inputs, text="Airfoil chord [m] (NACA/UIUC only)").grid(
            row=4, column=0, sticky="w", pady=(8, 0)
        )
        ttk.Entry(inputs, textvariable=self.chord_m, width=13).grid(row=5, column=0, sticky="w")
        self._help_button(inputs, "chord_m", 4, 2)

        farfield = ttk.LabelFrame(tab, text="Farfield", padding=10)
        farfield.grid(row=1, column=0, sticky="nsew", padx=(0, 4), pady=4)
        ttk.Label(farfield, text="Shape").grid(row=0, column=0, sticky="w")
        shape_selector = ttk.Combobox(
            farfield,
            textvariable=self.farfield_shape,
            values=("circle", "rectangle"),
            state="readonly",
            width=11,
        )
        shape_selector.grid(row=0, column=1, sticky="e", padx=(12, 0))
        self._help_button(farfield, "farfield_shape", 0)
        circle = ttk.Frame(farfield)
        rectangle = ttk.Frame(farfield)
        self._add_fields(circle, (("Circle radius / chord", "farfield_radius_chords"),))
        self._add_fields(
            rectangle,
            (
                ("Upstream / chord", "upstream_chords"),
                ("Downstream / chord", "downstream_chords"),
                ("Top / chord", "top_chords"),
                ("Bottom / chord", "bottom_chords"),
            ),
        )

        def update_farfield(*_unused) -> None:
            circle.grid_remove()
            rectangle.grid_remove()
            selected = circle if self.farfield_shape.get() == "circle" else rectangle
            selected.grid(row=1, column=0, columnspan=3, sticky="ew")

        shape_selector.bind("<<ComboboxSelected>>", update_farfield)
        update_farfield()
        self._add_fields(farfield, (("Element size / chord", "farfield_size_fraction"),), start_row=2)

        sizing = ttk.LabelFrame(tab, text="Surface sizing", padding=10)
        sizing.grid(row=1, column=1, sticky="nsew", padx=(4, 0), pady=4)
        self._add_fields(
            sizing,
            (
                ("Surface size / chord", "airfoil_size_fraction"),
                ("Distance samples", "distance_sampling"),
                ("Fine-zone distance / chord", "distance_min_chords"),
                ("Coarse-zone distance / chord", "distance_max_chords"),
                ("Curvature resolution", "curvature_points"),
            ),
        )

        boundary = ttk.LabelFrame(tab, text="Boundary layer", padding=10)
        boundary.grid(row=2, column=0, sticky="nsew", padx=(0, 4), pady=4)
        boundary_toggle = ttk.Checkbutton(
            boundary, text="Generate boundary layer", variable=self.boundary_layer_enabled
        )
        boundary_toggle.grid(row=0, column=0, columnspan=2, sticky="w")
        self._help_button(boundary, "boundary_layer_enabled", 0)
        layer_options = ttk.Frame(boundary)
        self._add_fields(
            layer_options,
            (
                ("First-cell height / chord", "boundary_layer_first_height_fraction"),
                ("Growth ratio", "boundary_layer_growth_ratio"),
            ),
        )
        ttk.Label(layer_options, text="Extent defined by").grid(row=2, column=0, sticky="w")
        extent_selector = ttk.Combobox(
            layer_options,
            textvariable=self.boundary_layer_extent_mode,
            values=("layer count", "total thickness"),
            state="readonly",
            width=15,
        )
        extent_selector.grid(row=2, column=1, sticky="e", padx=(12, 0))
        self._help_button(layer_options, "boundary_layer_extent_mode", 2)
        layer_count = ttk.Frame(layer_options)
        total_thickness = ttk.Frame(layer_options)
        self._add_fields(layer_count, (("Number of layers", "boundary_layer_layers"),))
        self._add_fields(
            total_thickness,
            (("Total thickness / chord", "boundary_layer_thickness_fraction"),),
        )

        def update_extent(*_unused) -> None:
            layer_count.grid_remove()
            total_thickness.grid_remove()
            selected = (
                layer_count
                if self.boundary_layer_extent_mode.get() == "layer count"
                else total_thickness
            )
            selected.grid(row=3, column=0, columnspan=3, sticky="ew")

        extent_selector.bind("<<ComboboxSelected>>", update_extent)
        update_extent()
        ttk.Checkbutton(
            layer_options, text="Use quadrilateral layers", variable=self.boundary_layer_quads
        ).grid(row=4, column=0, columnspan=2, sticky="w")
        self._help_button(layer_options, "boundary_layer_quads", 4)

        def update_boundary_layer() -> None:
            if self.boundary_layer_enabled.get():
                layer_options.grid(row=1, column=0, columnspan=3, sticky="ew")
            else:
                layer_options.grid_remove()

        boundary_toggle.configure(command=update_boundary_layer)
        update_boundary_layer()

        advanced = ttk.LabelFrame(tab, text="Advanced and export labels", padding=10)
        advanced.grid(row=2, column=1, sticky="nsew", padx=(4, 0), pady=4)
        self._add_fields(
            advanced,
            (
                ("Gmsh algorithm", "mesh_algorithm"),
                ("Element order (1 or 2)", "element_order"),
                ("Airfoil marker", "airfoil_marker"),
                ("Farfield marker", "farfield_marker"),
                ("Fluid marker", "fluid_marker"),
            ),
        )
        ttk.Checkbutton(
            advanced,
            text="Extend size from boundaries",
            variable=self.extend_size_from_boundary,
        ).grid(row=5, column=0, columnspan=2, sticky="w")
        self._help_button(advanced, "extend_size_from_boundary", 5)
        ttk.Checkbutton(
            advanced, text="Use point-based sizing", variable=self.size_from_points
        ).grid(row=6, column=0, columnspan=2, sticky="w")
        self._help_button(advanced, "size_from_points", 6)

        tab.columnconfigure(0, weight=1, uniform="cfd-column")
        tab.columnconfigure(1, weight=1, uniform="cfd-column")

    def _run_help_button(self, parent: tk.Misc, key: str, row: int, column: int = 2) -> None:
        ttk.Button(
            parent,
            text="?",
            width=3,
            command=lambda: messagebox.showinfo(
                "SU2 setting help", RUN_HELP[key], parent=self.toplevel
            ),
        ).grid(row=row, column=column, sticky="e", padx=(6, 0), pady=3)

    def _run_field(
        self,
        parent: tk.Misc,
        label: str,
        key: str,
        row: int,
        choices: tuple[str, ...] | None = None,
    ) -> tk.Widget:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=3)
        if choices:
            widget: tk.Widget = ttk.Combobox(
                parent, textvariable=self.run_values[key], values=choices, width=23
            )
        else:
            widget = ttk.Entry(parent, textvariable=self.run_values[key], width=26)
        widget.grid(row=row, column=1, sticky="ew", padx=(10, 0), pady=3)
        self._run_help_button(parent, key, row)
        parent.columnconfigure(1, weight=1)
        return widget

    def _build_2d_run(self, tab: tk.Misc) -> None:
        toolbar = ttk.Frame(tab)
        toolbar.pack(fill="x", pady=(0, 8))
        ttk.Button(toolbar, text="New CFG", command=self._new_run_config).pack(side="left")
        ttk.Button(toolbar, text="Open CFG…", command=self._open_run_config).pack(
            side="left", padx=(6, 0)
        )
        ttk.Button(toolbar, text="Save CFG", command=self._save_run_config).pack(
            side="left", padx=(6, 0)
        )
        ttk.Button(toolbar, text="Save CFG as…", command=lambda: self._save_run_config(save_as=True)).pack(
            side="left", padx=(6, 0)
        )
        ttk.Button(toolbar, text="Open Case Folder", command=self._open_case_folder).pack(
            side="left", padx=(6, 0)
        )
        self.run_button = ttk.Button(toolbar, text="Run SU2_CFD", command=self._start_su2_run)
        self.run_button.pack(side="right")
        self.cancel_run_button = ttk.Button(
            toolbar, text="Cancel", command=self._cancel_su2_run, state="disabled"
        )
        self.cancel_run_button.pack(side="right", padx=(0, 6))
        if self.run_process is not None:
            self.run_button.configure(state="disabled")
            self.cancel_run_button.configure(state="normal")

        notebook = ttk.Notebook(tab)
        notebook.pack(fill="both", expand=True)
        case_tab = ttk.Frame(notebook, padding=12)
        physics_tab = ttk.Frame(notebook, padding=12)
        numerics_page = ttk.Frame(notebook)
        numerics_canvas = tk.Canvas(numerics_page, highlightthickness=0)
        numerics_scrollbar = ttk.Scrollbar(numerics_page, orient="vertical", command=numerics_canvas.yview)
        numerics_canvas.configure(yscrollcommand=numerics_scrollbar.set)
        numerics_scrollbar.pack(side="right", fill="y")
        numerics_canvas.pack(fill="both", expand=True)
        numerics_tab = ttk.Frame(numerics_canvas, padding=12)
        numerics_window = numerics_canvas.create_window((0, 0), window=numerics_tab, anchor="nw")
        numerics_tab.bind("<Configure>", lambda _event: numerics_canvas.configure(scrollregion=numerics_canvas.bbox("all")))
        numerics_canvas.bind("<Configure>", lambda event: numerics_canvas.itemconfigure(numerics_window, width=event.width))
        output_page = ttk.Frame(notebook)
        output_canvas = tk.Canvas(output_page, highlightthickness=0)
        output_scroll = ttk.Scrollbar(output_page, orient="vertical", command=output_canvas.yview)
        output_canvas.configure(yscrollcommand=output_scroll.set)
        output_scroll.pack(side="right", fill="y")
        output_canvas.pack(fill="both", expand=True)
        output_tab = ttk.Frame(output_canvas, padding=12)
        output_window = output_canvas.create_window((0, 0), window=output_tab, anchor="nw")
        output_tab.bind("<Configure>", lambda _event: output_canvas.configure(scrollregion=output_canvas.bbox("all")))
        output_canvas.bind("<Configure>", lambda event: output_canvas.itemconfigure(output_window, width=event.width))
        console_tab = ttk.Frame(notebook, padding=8)
        notebook.add(case_tab, text="Case & execution")
        notebook.add(physics_tab, text="Physics")
        notebook.add(numerics_page, text="Numerics")
        notebook.add(output_page, text="Stopping & output")
        notebook.add(console_tab, text="Console")
        self.run_notebook = notebook
        self.run_console_tab = console_tab

        case = ttk.LabelFrame(case_tab, text="Case files", padding=10)
        case.pack(fill="x")
        ttk.Label(case, text="Configuration file").grid(row=0, column=0, sticky="w", pady=3)
        ttk.Entry(case, textvariable=self.run_config_path, width=72).grid(
            row=0, column=1, sticky="ew", padx=(10, 0), pady=3
        )
        self._run_help_button(case, "config_path", 0)
        ttk.Label(case, text="Mesh file").grid(row=1, column=0, sticky="w", pady=3)
        ttk.Entry(case, textvariable=self.run_mesh_path, width=72).grid(
            row=1, column=1, sticky="ew", padx=(10, 0), pady=3
        )
        ttk.Button(case, text="Browse…", command=self._choose_run_mesh).grid(
            row=1, column=2, padx=(6, 0)
        )
        self._run_help_button(case, "mesh_path", 1, 3)
        ttk.Checkbutton(case, text="Copy mesh beside CFG", variable=self.run_copy_mesh).grid(
            row=2, column=1, sticky="w", pady=3
        )
        self._run_help_button(case, "copy_mesh", 2, 3)
        case.columnconfigure(1, weight=1)

        execution = ttk.LabelFrame(case_tab, text="SU2 execution", padding=10)
        execution.pack(fill="x", pady=(10, 0))
        ttk.Label(execution, text="SU2_CFD executable").grid(row=0, column=0, sticky="w", pady=3)
        ttk.Entry(execution, textvariable=self.run_su2_executable, width=72).grid(
            row=0, column=1, sticky="ew", padx=(10, 0), pady=3
        )
        ttk.Button(
            execution,
            text="Browse…",
            command=lambda: self._choose_executable(self.run_su2_executable),
        ).grid(row=0, column=2, padx=(6, 0))
        self._run_help_button(execution, "su2_executable", 0, 3)
        ttk.Label(execution, text="Execution mode").grid(row=1, column=0, sticky="w", pady=3)
        mode_selector = ttk.Combobox(
            execution,
            textvariable=self.run_execution_mode,
            values=("serial", "MPI"),
            state="readonly",
            width=18,
        )
        mode_selector.grid(row=1, column=1, sticky="w", padx=(10, 0), pady=3)
        self._run_help_button(execution, "execution_mode", 1, 3)
        mpi = ttk.Frame(execution)
        ttk.Label(mpi, text="MPI executable").grid(row=0, column=0, sticky="w", pady=3)
        ttk.Entry(mpi, textvariable=self.run_mpi_executable, width=58).grid(
            row=0, column=1, sticky="ew", padx=(10, 0), pady=3
        )
        ttk.Button(
            mpi, text="Browse…", command=lambda: self._choose_executable(self.run_mpi_executable)
        ).grid(row=0, column=2, padx=(6, 0))
        self._run_help_button(mpi, "mpi_executable", 0, 3)
        ttk.Label(mpi, text="Processes").grid(row=1, column=0, sticky="w", pady=3)
        ttk.Entry(mpi, textvariable=self.run_processes, width=12).grid(
            row=1, column=1, sticky="w", padx=(10, 0), pady=3
        )
        self._run_help_button(mpi, "processes", 1, 3)
        mpi.columnconfigure(1, weight=1)

        def update_mpi(*_unused) -> None:
            if self.run_execution_mode.get() == "MPI":
                mpi.grid(row=2, column=0, columnspan=4, sticky="ew", pady=(4, 0))
            else:
                mpi.grid_remove()

        mode_selector.bind("<<ComboboxSelected>>", update_mpi)
        update_mpi()
        self.run_openmp_controls = OpenMPControls(execution, self.run_openmp_enabled, self.run_threads)
        self.run_openmp_controls.grid(row=3, column=0, columnspan=4, sticky="ew", pady=(8, 0))
        execution.columnconfigure(1, weight=1)

        problem = ttk.LabelFrame(physics_tab, text="Governing equations", padding=10)
        problem.grid(row=0, column=0, sticky="nsew", padx=(0, 5), pady=5)
        solver_selector = self._run_field(
            problem, "Solver", "SOLVER", 0, SOLVERS
        )
        restart_selector = self._run_field(
            problem, "Restart solution", "RESTART_SOL", 1, ("NO", "YES")
        )
        restart_file = ttk.Frame(problem)
        self._run_field(restart_file, "Restart input basename", "SOLUTION_FILENAME", 0)
        turbulence = ttk.Frame(problem)
        self._run_field(turbulence, "Turbulence model", "KIND_TURB_MODEL", 0, ("SA", "SA_NEG", "SST"))
        self.run_model_widgets = {}
        for row, (label, key, choices) in enumerate((
            ("Transition (SST)", "KIND_TRANS_MODEL", ("NONE", "LM")),
            ("SA viscosity factor", "FREESTREAM_NU_FACTOR", None),
            ("Turbulence intensity [fraction]", "FREESTREAM_TURBULENCEINTENSITY", None),
            ("Turbulent/laminar viscosity ratio", "FREESTREAM_TURB2LAMVISCRATIO", None)), 1):
            self.run_model_widgets[key] = self._run_field(turbulence, label, key, row, choices)
        ttk.Label(turbulence, text="LM predicts transition using SST-2003 and Langtry–Menter correlations.\n"
                  "Intensity is a fraction: 0.0015 = 0.15%. Use your facility/flight conditions.",
                  wraplength=400).grid(row=5, column=0, columnspan=3, sticky="w", pady=5)

        def update_restart(*_unused) -> None:
            if self.run_values["RESTART_SOL"].get() == "YES":
                restart_file.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(4, 0))
            else:
                restart_file.grid_remove()

        restart_selector.bind("<<ComboboxSelected>>", update_restart)
        update_restart()

        freestream = ttk.LabelFrame(physics_tab, text="Freestream", padding=10)
        freestream.grid(row=0, column=1, sticky="nsew", padx=(5, 0), pady=5)
        self.run_freestream_widgets = {}
        for row, (label, key) in enumerate(
            (
                ("Mach number", "MACH_NUMBER"), ("Angle of attack [deg]", "AOA"),
                ("Pressure [Pa]", "FREESTREAM_PRESSURE"),
                ("Temperature [K]", "FREESTREAM_TEMPERATURE"),
                ("Specific-heat ratio", "GAMMA_VALUE"),
                ("Gas constant [J/(kg·K)]", "GAS_CONSTANT"),
            )
        ):
            self.run_freestream_widgets[key] = self._run_field(freestream, label, key, row + 1)
        viscous = ttk.Frame(freestream)
        for row, (label, key) in enumerate((("Reynolds number", "REYNOLDS_NUMBER"),
                                          ("Reynolds length [m]", "REYNOLDS_LENGTH"))):
            self.run_freestream_widgets[key] = self._run_field(viscous, label, key, row)
        viscous.grid(row=7, column=0, columnspan=3, sticky="ew", pady=(4, 0))
        state_selector = self._run_field(freestream, "Thermodynamic input", "FREESTREAM_OPTION", 8,
                                        ("TEMPERATURE_FS", "DENSITY_FS"))
        state_selector.configure(state="readonly")
        self.run_freestream_widgets["FREESTREAM_DENSITY"] = self._run_field(
            freestream, "Density [kg/m³]", "FREESTREAM_DENSITY", 9)
        def update_freestream(reynolds):
            temperature = self.run_values["FREESTREAM_OPTION"].get() == "TEMPERATURE_FS"
            active = {"FREESTREAM_PRESSURE": not reynolds or not temperature,
                      "FREESTREAM_TEMPERATURE": temperature, "FREESTREAM_DENSITY": not temperature,
                      "REYNOLDS_NUMBER": reynolds, "REYNOLDS_LENGTH": reynolds}
            for key, enabled in active.items():
                self.run_freestream_widgets[key].configure(state="normal" if enabled else "disabled")
        self.run_freestream_controls = FreestreamControls(
            freestream, self.run_values["SOLVER"], self.run_values["INIT_OPTION"], update_freestream,
            self.run_values["FREESTREAM_OPTION"])
        self.run_freestream_controls.grid(row=0, column=0, columnspan=3, sticky="ew")
        incompressible = ttk.LabelFrame(physics_tab, text="Incompressible freestream", padding=10)
        for row, (label, key) in enumerate((("Speed [m/s]", "INC_SPEED"),
                ("Angle of attack [deg]", "AOA"), ("Density [kg/m³]", "INC_DENSITY_INIT"),
                ("Dynamic viscosity [Pa·s]", "MU_CONSTANT"))):
            self.run_freestream_widgets[key] = self._run_field(incompressible, label, key, row)
        ttk.Label(incompressible, text="Constant density and viscosity; no thermal equation.\n"
                  "Reynolds number = density × speed × reference length / viscosity.\n"
                  "SU2 obtains the flow angle from the velocity vector.", wraplength=400).grid(
                      row=4, column=0, columnspan=3, sticky="w", pady=5)
        self.run_reynolds_preview = tk.StringVar(master=incompressible)
        ttk.Label(incompressible, textvariable=self.run_reynolds_preview).grid(
            row=5, column=0, columnspan=3, sticky="w", pady=5)
        def update_reynolds_preview(*_unused):
            try:
                speed, density, viscosity, length = (float(self.run_values[key].get()) for key in
                    ("INC_SPEED", "INC_DENSITY_INIT", "MU_CONSTANT", "REF_LENGTH"))
                if not all(math.isfinite(v) and v > 0 for v in (speed, density, viscosity, length)):
                    raise ValueError
                self.run_reynolds_preview.set(f"Reynolds number at reference length: {density*speed*length/viscosity:,.6g}")
            except (ValueError, ZeroDivisionError):
                self.run_reynolds_preview.set("Enter positive speed, density, viscosity and reference length to calculate Re.")
        preview_traces = [(self.run_values[key], self.run_values[key].trace_add("write", update_reynolds_preview))
                          for key in ("INC_SPEED", "INC_DENSITY_INIT", "MU_CONSTANT", "REF_LENGTH")]
        def remove_preview_traces(event):
            if event.widget is incompressible:
                for variable, trace in preview_traces:
                    variable.trace_remove("write", trace)
        incompressible.bind("<Destroy>", remove_preview_traces)
        update_reynolds_preview()

        reference = ttk.LabelFrame(physics_tab, text="Reference values", padding=10)
        reference.grid(row=1, column=0, sticky="nsew", padx=(0, 5), pady=5)
        for row, (label, key) in enumerate(
            (
                ("Reference length [m]", "REF_LENGTH"), ("Reference area [m²]", "REF_AREA"),
                ("Moment origin X [m]", "REF_ORIGIN_MOMENT_X"),
                ("Moment origin Y [m]", "REF_ORIGIN_MOMENT_Y"),
            )
        ):
            self._run_field(reference, label, key, row)
        nondimensionalization = self._run_field(
            reference,
            "Nondimensionalization",
            "REF_DIMENSIONALIZATION",
            4,
            ("DIMENSIONAL", "FREESTREAM_PRESS_EQ_ONE", "FREESTREAM_VEL_EQ_MACH", "FREESTREAM_VEL_EQ_ONE"),
        )

        boundaries = ttk.LabelFrame(physics_tab, text="Boundary markers", padding=10)
        boundaries.grid(row=1, column=1, sticky="nsew", padx=(5, 0), pady=5)
        ttk.Label(boundaries, text="Airfoil marker").grid(row=0, column=0, sticky="w", pady=3)
        ttk.Entry(boundaries, textvariable=self.run_airfoil_marker, width=26).grid(
            row=0, column=1, sticky="ew", padx=(10, 0), pady=3
        )
        self._run_help_button(boundaries, "airfoil_marker", 0)
        ttk.Label(boundaries, text="Farfield marker").grid(row=1, column=0, sticky="w", pady=3)
        ttk.Entry(boundaries, textvariable=self.run_farfield_marker, width=26).grid(
            row=1, column=1, sticky="ew", padx=(10, 0), pady=3
        )
        self._run_help_button(boundaries, "farfield_marker", 1)
        thermal = ttk.Frame(boundaries)
        ttk.Label(thermal, text="Wall thermal condition").grid(row=0, column=0, sticky="w", pady=3)
        thermal_selector = ttk.Combobox(
            thermal,
            textvariable=self.run_wall_thermal_type,
            values=("adiabatic", "isothermal"),
            state="readonly",
            width=23,
        )
        thermal_selector.grid(row=0, column=1, sticky="ew", padx=(10, 0), pady=3)
        self._run_help_button(thermal, "wall_thermal_type", 0)
        temperature = ttk.Frame(thermal)
        ttk.Label(temperature, text="Wall temperature [K]").grid(row=0, column=0, sticky="w", pady=3)
        ttk.Entry(temperature, textvariable=self.run_wall_temperature, width=26).grid(
            row=0, column=1, sticky="ew", padx=(10, 0), pady=3
        )
        self._run_help_button(temperature, "wall_temperature", 0)

        def update_thermal(*_unused) -> None:
            if self.run_wall_thermal_type.get() == "isothermal":
                temperature.grid(row=1, column=0, columnspan=3, sticky="ew")
            else:
                temperature.grid_remove()

        thermal_selector.bind("<<ComboboxSelected>>", update_thermal)
        update_thermal()

        def update_solver(*_unused) -> None:
            solver = self.run_values["SOLVER"].get()
            inc = solver == "INC_RANS"
            rans = solver in {"RANS", "INC_RANS"}
            sst = self.run_values["KIND_TURB_MODEL"].get() == "SST"
            if (not rans or not sst) and self.run_values["KIND_TRANS_MODEL"].get() != "NONE":
                self.run_values["KIND_TRANS_MODEL"].set("NONE")
            if rans and sst and self.run_values["KIND_TRANS_MODEL"].get() == "LM":
                self.run_values["SST_OPTIONS"].set("V2003m")
            if rans:
                turbulence.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(4, 0))
            else:
                turbulence.grid_remove()
            if solver in {"NAVIER_STOKES", "RANS"}:
                thermal.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(4, 0))
            else:
                thermal.grid_remove()
            for key, widget in self.run_model_widgets.items():
                active = rans and (sst if key != "FREESTREAM_NU_FACTOR" else not sst)
                widget.configure(state=("readonly" if isinstance(widget, ttk.Combobox) else "normal") if active else "disabled")
            if inc:
                freestream.grid_remove()
                incompressible.grid(row=0, column=1, sticky="nsew", padx=(5, 0), pady=5)
            else:
                incompressible.grid_remove()
                freestream.grid()
            nondimensionalization.configure(state="disabled" if inc else "readonly")
            # These widgets are constructed after the physics controls.
            if hasattr(self, "run_convective_selector") and self.run_convective_selector.winfo_exists():
                self.run_convective_selector.configure(values=INC_FLOW_SCHEMES if inc else FLOW_SCHEMES)
                self.run_time_scheme_selector.configure(values=("EULER_IMPLICIT",) if inc else ("EULER_IMPLICIT", "EULER_EXPLICIT", "RUNGE-KUTTA_EXPLICIT"))
                if inc:
                    if self.run_values["CONV_NUM_METHOD_FLOW"].get() not in INC_FLOW_SCHEMES:
                        self.run_values["CONV_NUM_METHOD_FLOW"].set("FDS")
                    self.run_values["TIME_DISCRE_FLOW"].set("EULER_IMPLICIT")
                elif self.run_values["CONV_NUM_METHOD_FLOW"].get() == "FDS":
                    self.run_values["CONV_NUM_METHOD_FLOW"].set("ROE")
            fields = self.run_values["CONV_FIELD"].get().strip("() ").split(",")
            available = residual_fields({key: var.get() for key, var in self.run_values.items()})
            if any(field.strip().startswith("RMS_") and field.strip() not in {*available, "RMS_RES"} for field in fields):
                self.run_values["CONV_FIELD"].set("RMS_PRESSURE" if inc else "RMS_DENSITY")

        self._run_model_refresh = update_solver
        model_traces = [(self.run_values[key], self.run_values[key].trace_add("write", update_solver))
                        for key in ("SOLVER", "KIND_TURB_MODEL", "KIND_TRANS_MODEL")]
        def remove_model_traces(event):
            if event.widget is problem:
                for variable, trace in model_traces:
                    variable.trace_remove("write", trace)
        problem.bind("<Destroy>", remove_model_traces)
        update_solver()
        physics_tab.columnconfigure((0, 1), weight=1, uniform="physics")

        spatial = ttk.LabelFrame(numerics_tab, text="Spatial discretization", padding=10)
        spatial.grid(row=0, column=0, sticky="nsew", padx=(0, 5), pady=5)
        self._run_field(
            spatial, "Gradient method", "NUM_METHOD_GRAD", 0,
            ("GREEN_GAUSS", "WEIGHTED_LEAST_SQUARES"),
        )
        convective_selector = self._run_field(
            spatial, "Convective method", "CONV_NUM_METHOD_FLOW", 1,
            FLOW_SCHEMES,
        )
        self.run_convective_selector = convective_selector
        self.run_spatial_widgets = {}
        self.run_spatial_frames = {}
        for label, key, choices in (
            ("JST sensor coefficients", "JST_SENSOR_COEFF", None),
            ("Entropy fix coefficient", "ENTROPY_FIX_COEFF", None),
            ("Central Jacobian factor", "CENTRAL_JACOBIAN_FIX_FACTOR", None),
            ("Second-order MUSCL", "MUSCL_FLOW", ("YES", "NO")),
            ("Slope limiter", "SLOPE_LIMITER_FLOW", ("VENKATAKRISHNAN", "BARTH_JESPERSEN", "NONE")),
        ):
            frame = ttk.Frame(spatial)
            self.run_spatial_frames[key] = frame
            self.run_spatial_widgets[key] = self._run_field(frame, label, key, 0, choices)

        def update_convective(*_unused) -> None:
            if (self.run_values["CONV_NUM_METHOD_FLOW"].get() in JST_SCHEMES
                    and self.run_values["MUSCL_FLOW"].get() != "NO"):
                self.run_values["MUSCL_FLOW"].set("NO")
            active = flow_numerics_fields({key: var.get() for key, var in self.run_values.items()})
            for row, (key, frame) in enumerate(self.run_spatial_frames.items(), start=2):
                if active[key]:
                    frame.grid(row=row, column=0, columnspan=3, sticky="ew")
                else:
                    frame.grid_remove()

        spatial_traces = [(self.run_values[key], self.run_values[key].trace_add("write", update_convective))
                          for key in ("CONV_NUM_METHOD_FLOW", "SOLVER", "TIME_DISCRE_FLOW", "MUSCL_FLOW")]
        def remove_spatial_traces(event):
            if event.widget is spatial:
                for variable, trace in spatial_traces:
                    variable.trace_remove("write", trace)
        spatial.bind("<Destroy>", remove_spatial_traces)
        update_convective()

        iteration = ttk.LabelFrame(numerics_tab, text="Iteration control", padding=10)
        iteration.grid(row=0, column=1, sticky="nsew", padx=(5, 0), pady=5)
        time_discretization_selector = self._run_field(
            iteration, "Pseudo-time scheme", "TIME_DISCRE_FLOW", 0,
            ("EULER_IMPLICIT", "EULER_EXPLICIT", "RUNGE-KUTTA_EXPLICIT"),
        )
        self.run_time_scheme_selector = time_discretization_selector
        update_solver()
        self._run_field(iteration, "CFL number", "CFL_NUMBER", 1)
        adaptive_selector = self._run_field(
            iteration, "Adaptive CFL", "CFL_ADAPT", 2, ("NO", "YES")
        )
        adaptive_options = ttk.Frame(iteration)
        self._run_field(adaptive_options, "Adaptive CFL parameters", "CFL_ADAPT_PARAM", 0)
        steady_iteration = self._run_field(iteration, "Maximum steady iterations", "ITER", 4)

        def update_adaptive_cfl(*_unused) -> None:
            if self.run_values["CFL_ADAPT"].get() == "YES":
                adaptive_options.grid(row=3, column=0, columnspan=3, sticky="ew")
            else:
                adaptive_options.grid_remove()

        adaptive_selector.bind("<<ComboboxSelected>>", update_adaptive_cfl)
        update_adaptive_cfl()

        linear = ttk.LabelFrame(numerics_tab, text="Implicit linear solver", padding=10)
        self.run_linear_frame = linear
        linear.grid(row=1, column=0, sticky="nsew", padx=(0, 5), pady=5)
        linear_fields = (
            ("Linear solver", "LINEAR_SOLVER", ("FGMRES", "BCGSTAB")),
            ("Preconditioner", "LINEAR_SOLVER_PREC", ("ILU", "LU_SGS", "JACOBI", "LINELET")),
            ("Linear tolerance", "LINEAR_SOLVER_ERROR", None),
            ("Linear iterations", "LINEAR_SOLVER_ITER", None),
            ("Multigrid levels", "MGLEVEL", None),
            ("Multigrid cycle", "MGCYCLE", ("V_CYCLE", "W_CYCLE", "FULLMG_CYCLE")),
        )
        for row, (label, key, choices) in enumerate(linear_fields):
            self._run_field(linear, label, key, row, choices)

        def update_linear_solver(*_unused) -> None:
            implicit_transport = (self.run_values["SOLVER"].get() in {"RANS", "INC_RANS"}
                                  and self.run_values["TIME_DISCRE_TURB"].get() == "EULER_IMPLICIT")
            if self.run_values["TIME_DISCRE_FLOW"].get() == "EULER_IMPLICIT" or implicit_transport:
                linear.grid()
            else:
                linear.grid_remove()

        linear_traces = [(self.run_values[key], self.run_values[key].trace_add("write", update_linear_solver))
                         for key in ("SOLVER", "TIME_DISCRE_FLOW", "TIME_DISCRE_TURB")]
        def remove_linear_traces(event):
            if event.widget is linear:
                for variable, trace in linear_traces:
                    variable.trace_remove("write", trace)
        linear.bind("<Destroy>", remove_linear_traces)
        update_linear_solver()

        physical_time = TimeControls(numerics_tab, self.run_values, restart=True, steady_iteration=steady_iteration)
        physical_time.grid(row=1, column=1, sticky="nsew", padx=(5, 0), pady=5)
        transport = ttk.LabelFrame(numerics_tab, text="Turbulence & transition transport", padding=10)
        self.run_transport_frame = transport
        ttk.Label(transport, text="Independent of the flow scheme; SST+LM shares these controls.",
                  wraplength=650).grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 5))
        self.run_transport_frames = {}
        self.run_transport_widgets = {}
        for key in TURB_NUMERICS_DEFAULTS:
            frame = ttk.Frame(transport)
            self.run_transport_frames[key] = frame
            self.run_transport_widgets[key] = self._run_field(
                frame, TURB_NUMERICS_LABELS[key], key, 0, TURB_NUMERICS_CHOICES.get(key))

        def update_transport(*_unused):
            values = {key: var.get() for key, var in self.run_values.items()}
            choices = turbulence_convective_choices(values)
            self.run_transport_widgets["CONV_NUM_METHOD_TURB"].configure(values=choices)
            if values["CONV_NUM_METHOD_TURB"] == "BOUNDED_SCALAR" and "BOUNDED_SCALAR" not in choices:
                self.run_values["CONV_NUM_METHOD_TURB"].set("SCALAR_UPWIND")
            active = turbulence_numerics_fields(values)
            if values["SOLVER"] in {"RANS", "INC_RANS"}:
                transport.grid(row=2, column=0, columnspan=2, sticky="ew", pady=5)
            else:
                transport.grid_remove()
            for row, (key, frame) in enumerate(self.run_transport_frames.items(), start=1):
                if active[key]:
                    frame.grid(row=row, column=0, columnspan=3, sticky="ew")
                else:
                    frame.grid_remove()

        transport_traces = [(self.run_values[key], self.run_values[key].trace_add("write", update_transport))
                            for key in ("SOLVER", "KIND_TRANS_MODEL", "MUSCL_TURB", "CONV_NUM_METHOD_TURB")]
        def remove_transport_traces(event):
            if event.widget is transport:
                for variable, trace in transport_traces:
                    variable.trace_remove("write", trace)
        transport.bind("<Destroy>", remove_transport_traces)
        update_transport()
        numerics_tab.columnconfigure((0, 1), weight=1, uniform="numerics")

        self.run_stop_controls = RunStopControls(output_tab, self.run_stop_values, self.run_values)
        self.run_stop_controls.grid(row=0, column=0, columnspan=2, sticky="ew", pady=5)
        convergence = ttk.LabelFrame(output_tab, text="Native SU2 criteria (SU2 criteria mode)", padding=10)
        convergence.grid(row=1, column=0, sticky="nsew", padx=(0, 5), pady=5)
        for row, (label, key) in enumerate(
            (
                ("Convergence field", "CONV_FIELD"),
                ("Minimum log10 residual", "CONV_RESIDUAL_MINVAL"),
                ("Earliest convergence iteration", "CONV_STARTITER"),
                ("Cauchy sample count", "CONV_CAUCHY_ELEMS"),
                ("Cauchy tolerance", "CONV_CAUCHY_EPS"),
            )
        ):
            self._run_field(convergence, label, key, row)

        outputs = ttk.LabelFrame(output_tab, text="Output", padding=10)
        outputs.grid(row=1, column=1, sticky="nsew", padx=(5, 0), pady=5)
        for row, (label, key, choices) in enumerate(
            (
                ("Table format", "TABULAR_FORMAT", ("CSV", "TECPLOT")),
                ("History basename", "CONV_FILENAME", None),
                ("Restart basename", "RESTART_FILENAME", None),
                ("Volume basename", "VOLUME_FILENAME", None),
                ("Surface basename", "SURFACE_FILENAME", None),
                ("Write frequency", "OUTPUT_WRT_FREQ", None),
                ("Output files", "OUTPUT_FILES", None),
                ("Screen output", "SCREEN_OUTPUT", None),
            )
        ):
            self._run_field(outputs, label, key, row, choices)
        output_tab.columnconfigure((0, 1), weight=1, uniform="output")

        self.run_iterations = RunIterationsFrame(console_tab)
        self.run_iterations.pack(fill="both", expand=True)
        self.run_console = self.run_iterations.console

    def _show_view_help(self, key: str) -> None:
        messagebox.showinfo("Result-viewing help", VIEW_HELP[key], parent=self.toplevel)

    def _view_help_button(self, parent: tk.Misc, key: str, row: int, column: int) -> None:
        ttk.Button(parent, text="?", width=3, command=lambda: self._show_view_help(key)).grid(
            row=row, column=column, sticky="e", padx=(6, 0), pady=3
        )

    def _build_2d_view(self, tab: tk.Misc) -> None:
        from .results_workspace_ui import ResultsWorkspace
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(0, weight=1)
        self.results_workspace = ResultsWorkspace(tab, self)
        self.results_workspace.grid(row=0, column=0, sticky="nsew")
        if not getattr(self, "_skip_session_scan", False):
            self._refresh_view_results(show_errors=False)

    @staticmethod
    def _format_file_size(size_bytes: int) -> str:
        size = float(size_bytes)
        for unit in ("B", "KB", "MB", "GB", "TB"):
            if size < 1024.0 or unit == "TB":
                return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
            size /= 1024.0
        return f"{size_bytes} B"

    def _choose_view_case_directory(self) -> None:
        initial = self.view_case_directory.get().strip() or self.output_dir.get().strip()
        selected = filedialog.askdirectory(
            title="Choose CFD case folder",
            initialdir=initial if initial and Path(initial).is_dir() else None,
        )
        if selected:
            self.view_case_directory.set(selected)
            self._refresh_view_results()

    def _choose_paraview_executable(self) -> None:
        configured = self.view_paraview_executable.get().strip()
        initial = str(Path(configured).parent) if configured and Path(configured).is_file() else None
        selected = filedialog.askopenfilename(
            title="Choose ParaView executable",
            initialdir=initial,
            filetypes=(("ParaView", "paraview.exe"), ("Executables", "*.exe"), ("All files", "*.*")),
        )
        if selected:
            self.view_paraview_executable.set(selected)

    def _refresh_view_results(self, *, show_errors: bool = True) -> None:
        tree = self.view_tree
        if tree is None or not tree.winfo_exists():
            return
        previous = self.view_result_paths.get(tree.selection()[0]) if tree.selection() else None
        for item in tree.get_children():
            tree.delete(item)
        self.view_result_paths.clear()
        configured = self.view_case_directory.get().strip()
        if not configured:
            run_config = self.run_config_path.get().strip()
            if run_config:
                configured = str(Path(run_config).resolve().parent)
                self.view_case_directory.set(configured)
        if not configured:
            self.view_selection_details.set("Choose a case folder to find SU2 result files.")
            self.results_workspace.clear_view("Choose a case folder to find SU2 result files.", clear_case=True)
            return
        try:
            case_directory = Path(configured).expanduser().resolve()
            result_filter = self.view_filter.get()
            result_files = scan_case_results(
                case_directory,
                expected_surface_stems=(self.run_values["SURFACE_FILENAME"].get(),),
                expected_table_stems=(
                    self.run_values["CONV_FILENAME"].get(),
                    self.run_values["SURFACE_FILENAME"].get(),
                    self.run_values["VOLUME_FILENAME"].get(),
                ),
            )
            result_files = self.results_workspace.prepare_results(case_directory, result_files)
            if result_filter == "ParaView datasets":
                result_files = [result for result in result_files if result.path.suffix.lower() in PARAVIEW_EXTENSIONS]
            elif result_filter == "Tables":
                result_files = [result for result in result_files if result.path.suffix.lower() not in PARAVIEW_EXTENSIONS]
            for index, result in enumerate(result_files):
                item_id = f"result-{index}"
                try:
                    location = str(result.path.relative_to(case_directory))
                except ValueError:
                    location = str(result.path)
                tree.insert(
                    "",
                    "end",
                    iid=item_id,
                    text=f"{result.kind}: {result.path.name}",
                    values=(
                        result.kind,
                        self._format_file_size(result.size_bytes),
                        result.modified.strftime("%Y-%m-%d %H:%M:%S"),
                        location,
                    ),
                )
                self.view_result_paths[item_id] = result.path
            if result_files:
                preferred = next((r.path for r in result_files if r.kind == "Convergence table"), result_files[0].path)
                chosen = previous if previous in self.view_result_paths.values() else preferred
                first = next(item for item, path in self.view_result_paths.items() if path == chosen)
                tree.selection_set(first)
                tree.focus(first)
                self._update_view_selection()
                self.status.set(f"Found {len(result_files)} CFD result file(s)")
            else:
                self.results_workspace.clear_view("No results found. Use More > Add result file to select output.")
                self.view_selection_details.set(
                    "No supported results found. Ensure SU2 writes PARAVIEW and/or CSV output, then refresh."
                )
        except (OSError, ValueError) as exc:
            self.results_workspace.clear_view(str(exc), clear_case=True)
            self.view_selection_details.set(str(exc))
            if show_errors:
                messagebox.showerror("Unable to scan results", str(exc), parent=self.toplevel)

    def _selected_view_result(self) -> Path:
        tree = self.view_tree
        if tree is None or not tree.winfo_exists() or not tree.selection():
            raise ValueError("Select a result file first.")
        selected = tree.selection()[0]
        path = self.view_result_paths.get(selected)
        if path is None or not path.is_file():
            raise ValueError("The selected result file no longer exists. Refresh the result list.")
        return path

    def _update_view_selection(self, _event=None) -> None:
        self.results_workspace.selection_changed()

    def _view_result_tab_changed(self, event=None) -> None:
        if event is None or event.widget is self.view_result_tabs:
            self.results_workspace.tab_changed()

    def _is_wall_dataset(self, path: Path) -> bool:
        return path.suffix.lower() == ".vtk" and classify_result(
            path, expected_surface_stems=(self.run_values["SURFACE_FILENAME"].get(),)) == "Surface dataset"

    def _view_wall_y_plus(self) -> None:
        self.results_workspace.wall_y_plus()

    def _open_selected_external(self) -> None:
        try:
            open_with_default_application(self._selected_view_result())
        except (OSError, ValueError) as exc:
            messagebox.showerror("Unable to open result", str(exc), parent=self.toplevel)

    def _launch_selected_paraview(self) -> None:
        try:
            self._launch_paraview(self._selected_view_result())
        except (OSError, ValueError) as exc:
            messagebox.showerror("Unable to open ParaView", str(exc), parent=self.toplevel)

    def _launch_paraview(self, result_path: Path) -> None:
        command = build_paraview_command(self.view_paraview_executable.get(), result_path)
        subprocess.Popen(command, cwd=result_path.parent)
        self.status.set(f"Opened {result_path.name} in ParaView")

    def _open_view_case_folder(self) -> None:
        try:
            configured = self.view_case_directory.get().strip()
            if not configured:
                raise ValueError("Choose a CFD case folder first.")
            open_with_default_application(Path(configured))
        except (OSError, ValueError) as exc:
            messagebox.showerror("Unable to open case folder", str(exc), parent=self.toplevel)

    @staticmethod
    def _first_marker(value: str) -> str:
        cleaned = value.strip().strip("()").strip()
        if not cleaned or cleaned.upper() == "NONE":
            return ""
        return cleaned.split(",", 1)[0].strip()

    def _populate_run_form(self, values: dict[str, str], config_path: Path | None) -> None:
        for key, value in stopping_from_config(self.run_config_text).items():
            self.run_stop_values[key].set(value)
        for key, variable in self.run_values.items():
            variable.set(values.get(key, self.run_default_values[key]))
        if values.get("TIME_DOMAIN", "NO") == "NO" and "INNER_ITER" in values:
            self.run_values["ITER"].set(values["INNER_ITER"])
        if values.get("SOLVER") in {"RANS", "INC_RANS"} and values.get("KIND_TURB_MODEL") == "SST" and "FREESTREAM_TURBULENCEINTENSITY" not in values:
            self.run_values["FREESTREAM_TURBULENCEINTENSITY"].set("0.05")
        if values.get("SOLVER") == "INC_RANS" and "INC_VELOCITY_INIT" in values:
            speed, alpha = velocity_state(values)
            self.run_values["INC_SPEED"].set(f"{speed:.16g}")
            self.run_values["AOA"].set(f"{alpha:.16g}")
        if hasattr(self, "_run_model_refresh"):
            self._run_model_refresh()
        airfoil = self._first_marker(values.get("MARKER_EULER", ""))
        if not airfoil:
            airfoil = self._first_marker(values.get("MARKER_HEATFLUX", ""))
        if not airfoil:
            airfoil = self._first_marker(values.get("MARKER_ISOTHERMAL", ""))
        if airfoil:
            self.run_airfoil_marker.set(airfoil)
        farfield = self._first_marker(values.get("MARKER_FAR", ""))
        if farfield:
            self.run_farfield_marker.set(farfield)
        if self._first_marker(values.get("MARKER_ISOTHERMAL", "")):
            self.run_wall_thermal_type.set("isothermal")
            fields = values["MARKER_ISOTHERMAL"].strip().strip("()").split(",")
            if len(fields) > 1:
                self.run_wall_temperature.set(fields[1].strip())
        else:
            self.run_wall_thermal_type.set("adiabatic")
        mesh_value = values.get("MESH_FILENAME", "").strip().strip('"')
        if mesh_value:
            mesh = Path(mesh_value)
            if config_path is not None and not mesh.is_absolute():
                mesh = config_path.parent / mesh
            if mesh.is_absolute() or config_path is not None:
                self.run_mesh_path.set(str(mesh.resolve()))
        self.run_form_baseline = {
            key: variable.get().strip() for key, variable in self.run_values.items()
        }

    def _new_run_config(self) -> None:
        if self.run_process is not None:
            messagebox.showwarning("SU2 is running", "Cancel the current run before starting a new case.")
            return
        self.run_config_text = DEFAULT_CONFIG
        self.run_config_path.set("")
        self.view_case_directory.set("")
        self._populate_run_form(parse_config(DEFAULT_CONFIG), None)
        if self.dimension.get() == "2D":
            self._refresh_tabs()
        self.status.set("New SU2 case")

    def _open_run_config(self) -> None:
        selected = filedialog.askopenfilename(
            title="Open SU2 configuration",
            filetypes=(("SU2 configuration", "*.cfg"), ("All files", "*.*")),
        )
        if not selected:
            return
        try:
            path = Path(selected).resolve()
            text = path.read_text(encoding="utf-8-sig")
            stopping_from_config(text)
            self.run_config_text = text
            self.run_config_path.set(str(path))
            self.view_case_directory.set(str(path.parent))
            self._populate_run_form(parse_config(text), path)
            if self.dimension.get() == "2D":
                self._refresh_tabs()
            self.status.set(f"Loaded {path.name}")
        except (OSError, ValueError) as exc:
            messagebox.showerror("Unable to open CFG", str(exc), parent=self.toplevel)

    def _choose_run_mesh(self) -> None:
        selected = filedialog.askopenfilename(
            title="Choose SU2 mesh",
            filetypes=(("SU2 mesh", "*.su2"), ("All files", "*.*")),
        )
        if selected:
            self.run_mesh_path.set(selected)

    def _choose_executable(self, variable: tk.StringVar) -> None:
        selected = filedialog.askopenfilename(
            title="Choose executable",
            filetypes=(("Executables", "*.exe"), ("All files", "*.*")),
        )
        if selected:
            variable.set(selected)

    def _open_case_folder(self) -> None:
        configured = self.run_config_path.get().strip()
        if not configured:
            messagebox.showinfo("No case folder", "Save the CFG first.", parent=self.toplevel)
            return
        directory = Path(configured).resolve().parent
        if platform.system() == "Windows":
            subprocess.Popen(["explorer", str(directory)])
        elif platform.system() == "Darwin":
            subprocess.Popen(["open", str(directory)])
        else:
            subprocess.Popen(["xdg-open", str(directory)])

    @staticmethod
    def _resolved_executable(value: str) -> str:
        candidate = value.strip().strip('"')
        if not candidate:
            return ""
        path = Path(candidate)
        if path.is_file():
            return str(path.resolve())
        return find_executable(candidate)

    def _validate_run_values(self) -> None:
        inc = self.run_values["SOLVER"].get() == "INC_RANS"
        positive_float_keys = (
            "MACH_NUMBER",
            "GAMMA_VALUE", "GAS_CONSTANT", "REF_LENGTH", "REF_AREA",
        )
        initialization = self.run_values["INIT_OPTION"].get()
        if initialization not in {"REYNOLDS", "TD_CONDITIONS"}:
            raise ValueError("Choose Reynolds number or freestream conditions.")
        state = self.run_values["FREESTREAM_OPTION"].get()
        if state not in {"TEMPERATURE_FS", "DENSITY_FS"}:
            raise ValueError("Choose temperature or density for the thermodynamic input.")
        reynolds = (self.run_values["SOLVER"].get() in {"NAVIER_STOKES", "RANS"}
                    and initialization == "REYNOLDS")
        positive_float_keys += ("FREESTREAM_TEMPERATURE",) if state == "TEMPERATURE_FS" else ("FREESTREAM_DENSITY",)
        if not reynolds or state == "DENSITY_FS":
            positive_float_keys += ("FREESTREAM_PRESSURE",)
        if reynolds:
            positive_float_keys += ("REYNOLDS_NUMBER", "REYNOLDS_LENGTH")
        if inc:
            positive_float_keys = ("INC_SPEED", "INC_DENSITY_INIT", "MU_CONSTANT", "REF_LENGTH", "REF_AREA")
        for key in positive_float_keys:
            value = float(self.run_values[key].get())
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{key} must be finite and greater than zero.")
        float(self.run_values["AOA"].get())
        float(self.run_values["REF_ORIGIN_MOMENT_X"].get())
        float(self.run_values["REF_ORIGIN_MOMENT_Y"].get())
        for key in (
            "LINEAR_SOLVER_ITER", "MGLEVEL", "CONV_STARTITER", "CONV_CAUCHY_ELEMS",
        ):
            if int(self.run_values[key].get()) < 0:
                raise ValueError(f"{key} cannot be negative.")
        if self.run_values["TIME_DOMAIN"].get() != "YES" and int(self.run_values["ITER"].get()) <= 0:
            raise ValueError("ITER must be greater than zero.")
        write_frequencies = self.run_values["OUTPUT_WRT_FREQ"].get().strip().strip("()")
        if not write_frequencies or any(int(value.strip()) <= 0 for value in write_frequencies.split(",")):
            raise ValueError("OUTPUT_WRT_FREQ must contain positive integer frequencies.")
        time_updates({key: variable.get() for key, variable in self.run_values.items()})
        if not self.run_airfoil_marker.get().strip() or not self.run_farfield_marker.get().strip():
            raise ValueError("Airfoil and farfield marker names cannot be blank.")

    def _run_updates(self, config_path: Path) -> dict[str, str | None]:
        self._validate_run_values()
        mesh = Path(self.run_mesh_path.get().strip().strip('"'))
        if not mesh.is_file():
            raise ValueError("Choose an existing SU2 mesh file.")
        config_path.parent.mkdir(parents=True, exist_ok=True)
        if self.run_copy_mesh.get():
            case_mesh = config_path.parent / safe_su2_filename(mesh.name)
            if mesh.resolve() != case_mesh.resolve():
                shutil.copy2(mesh, case_mesh)
            mesh_value = case_mesh.name
            self.run_mesh_path.set(str(case_mesh.resolve()))
        else:
            mesh_value = relative_mesh_value(mesh, config_path)
            if any(character.isspace() for character in mesh_value) or '"' in mesh_value:
                raise ValueError(
                    "The mesh path contains whitespace or quotes, which SU2 cannot parse as a "
                    "single MESH_FILENAME value. Enable 'Copy mesh beside CFG' to create an "
                    "SU2-safe local filename."
                )

        return self._run_form_updates(mesh_value)

    def _run_form_updates(self, mesh_value: str = "mesh.su2") -> dict[str, str | None]:
        """Snapshot form settings without copying files or requiring an existing mesh."""
        self._validate_run_values()
        original = parse_config(strip_generated_settings(self.run_config_text))
        current = {key: variable.get().strip() for key, variable in self.run_values.items()}
        changed = {
            key for key, value in current.items()
            if value != self.run_form_baseline.get(key, self.run_default_values.get(key, ""))
        }
        updates = {
            key: value for key, value in current.items() if key in original or key in changed
        }
        solver = current["SOLVER"].upper()
        if solver not in SOLVERS:
            raise ValueError("Choose Euler, Navier–Stokes, RANS or incompressible RANS.")
        updates["SOLVER"] = solver
        updates["MATH_PROBLEM"] = "DIRECT"
        if solver != "INC_RANS":
            updates["MACH_NUMBER"] = current["MACH_NUMBER"]
            updates["AOA"] = current["AOA"]
        if solver in {"RANS", "INC_RANS"}:
            updates["KIND_TURB_MODEL"] = current["KIND_TURB_MODEL"]
        elif "KIND_TURB_MODEL" in original:
            updates["KIND_TURB_MODEL"] = "NONE"
        initialization = current["INIT_OPTION"] if solver != "EULER" else "TD_CONDITIONS"
        updates["INIT_OPTION"] = initialization
        updates["FREESTREAM_OPTION"] = current["FREESTREAM_OPTION"]
        state_key = ("FREESTREAM_TEMPERATURE" if current["FREESTREAM_OPTION"] == "TEMPERATURE_FS"
                     else "FREESTREAM_DENSITY")
        active = {state_key}
        if initialization == "REYNOLDS":
            active.update({"REYNOLDS_NUMBER", "REYNOLDS_LENGTH"})
        if initialization != "REYNOLDS" or current["FREESTREAM_OPTION"] == "DENSITY_FS":
            active.add("FREESTREAM_PRESSURE")
        # Preserve inactive assignments already in a loaded CFG, but do not
        # append unused values (including blank cached inputs) to new cases.
        for key in {"FREESTREAM_DENSITY", "FREESTREAM_TEMPERATURE", "FREESTREAM_PRESSURE",
                    "REYNOLDS_NUMBER", "REYNOLDS_LENGTH"}:
            if key in active:
                updates[key] = current[key]
            elif key in original:
                updates[key] = original[key]
            else:
                updates.pop(key, None)

        updates.update(flow_numerics_updates(current))
        updates.update(turbulence_numerics_updates(current))

        updates.update(time_updates({**original, **current}))
        history_fields = [field.strip() for field in original.get("HISTORY_OUTPUT", "").strip("() ").split(",")
                          if field.strip() and field.strip() != "NONE"]
        required_history = ["ITER", "RMS_RES", "AERO_COEFF"]
        if current["TIME_DOMAIN"] == "YES":
            updates["ITER"] = None
            required_history += ["CUR_TIME", "TIME_STEP", "TAVG_AERO_COEFF"]
            updates["HISTORY_WRT_FREQ_TIME"] = "1"
        updates["HISTORY_OUTPUT"] = "( " + ", ".join(dict.fromkeys([*history_fields, *required_history])) + " )"
        updates["HISTORY_WRT_FREQ_INNER"] = "1"

        if current["CFL_ADAPT"] == "YES":
            updates["CFL_ADAPT_PARAM"] = current["CFL_ADAPT_PARAM"]
        elif "CFL_ADAPT_PARAM" not in original and "CFL_ADAPT_PARAM" not in changed:
            updates.pop("CFL_ADAPT_PARAM", None)
        updates["MESH_FILENAME"] = mesh_value
        updates["MESH_FORMAT"] = "SU2"
        airfoil = self.run_airfoil_marker.get().strip()
        farfield = self.run_farfield_marker.get().strip()
        updates["MARKER_FAR"] = f"( {farfield} )"
        for key in ("MARKER_PLOTTING", "MARKER_MONITORING"):
            if key in original:
                updates[key] = f"( {airfoil} )"
        if solver == "EULER":
            updates["MARKER_EULER"] = f"( {airfoil} )"
            for key in ("MARKER_HEATFLUX", "MARKER_ISOTHERMAL"):
                if key in original:
                    updates[key] = "( NONE )"
        elif solver != "INC_RANS" and self.run_wall_thermal_type.get() == "isothermal":
            temperature = float(self.run_wall_temperature.get())
            if temperature <= 0:
                raise ValueError("Wall temperature must be greater than zero kelvin.")
            if "MARKER_EULER" in original:
                updates["MARKER_EULER"] = "( NONE )"
            if "MARKER_HEATFLUX" in original:
                updates["MARKER_HEATFLUX"] = "( NONE )"
            updates["MARKER_ISOTHERMAL"] = f"( {airfoil}, {temperature:g} )"
        else:
            if "MARKER_EULER" in original:
                updates["MARKER_EULER"] = "( NONE )"
            updates["MARKER_HEATFLUX"] = f"( {airfoil}, 0.0 )"
            if "MARKER_ISOTHERMAL" in original:
                updates["MARKER_ISOTHERMAL"] = "( NONE )"
        updates.update(model_updates({**original, **current}))
        if solver != "INC_RANS":
            # The new constant-viscosity input belongs to the incompressible
            # preset. A compressible CFG keeps its own viscosity definition.
            updates["MU_CONSTANT"] = original.get("MU_CONSTANT")
        if solver != "INC_RANS" and original.get("SOLVER") == "INC_RANS":
            updates.update(FLUID_MODEL="STANDARD_AIR", VISCOSITY_MODEL="SUTHERLAND", MU_CONSTANT=None)
        updates.update(wall_visualization_updates({**original, **current}))
        return updates

    def _save_run_config(self, *, save_as: bool = False) -> Path | None:
        selected = self.run_config_path.get().strip()
        if save_as or not selected:
            selected = filedialog.asksaveasfilename(
                title="Save SU2 configuration",
                defaultextension=".cfg",
                filetypes=(("SU2 configuration", "*.cfg"), ("All files", "*.*")),
            )
        if not selected:
            return None
        try:
            path = Path(selected).resolve()
            updated = update_config(self.run_config_text, self._run_updates(path))
            stopping = self.run_stop_controls.snapshot()
            RunStopOptions.from_values(stopping, parse_config(updated))
            updated = config_with_stopping(updated, stopping)
            path.write_text(updated, encoding="utf-8")
            self.run_config_text = updated
            self.run_config_path.set(str(path))
            self.view_case_directory.set(str(path.parent))
            self.run_form_baseline = {
                key: variable.get().strip() for key, variable in self.run_values.items()
            }
            self._refresh_view_results(show_errors=False)
            self.status.set(f"Saved {path.name}")
            return path
        except (OSError, ValueError) as exc:
            messagebox.showerror("Unable to save CFG", str(exc), parent=self.toplevel)
            return None

    def _start_su2_run(self) -> None:
        if os.name == 'nt':
            messagebox.showinfo('Owned Windows execution required',
                'Raw/manual runs are not admitted by the Windows owned serial workflow. Editing and Save/Save As remain available. Use a supported saved 3D/Transfer case or canonical Projects & jobs; unsupported settings are never silently downgraded.')
            return
        if self._optimization_running():
            messagebox.showinfo("Study running", "Stop the optimization study before starting a manual run.")
            return
        if self.run_process is not None:
            return
        config_path = self._save_run_config()
        if config_path is None:
            return
        try:
            stop_options = RunStopOptions.from_values(self.run_stop_controls.snapshot(),
                {key: variable.get() for key, variable in self.run_values.items()})
            if self.run_values["TIME_DOMAIN"].get() == "YES" and self.run_values["RESTART_SOL"].get() == "YES":
                validate_restart_files(config_path, parse_config(config_path.read_text(encoding="utf-8")))
            su2 = self._resolved_executable(self.run_su2_executable.get())
            mpi = self._resolved_executable(self.run_mpi_executable.get())
            processes = int(self.run_processes.get())
            command = build_su2_command(
                config_path,
                su2,
                execution_mode=self.run_execution_mode.get(),
                mpi_executable=mpi,
                processes=processes,
                threads=openmp_thread_count(self.run_openmp_enabled.get(), self.run_threads.get()),
            )
            self.run_iterations.start(config_path,
                parse_config(config_path.read_text(encoding="utf-8")),
                accuracy=stop_options.acceptance is not None)
            self.run_notebook.select(self.run_console_tab)
            if stop_options.acceptance is not None:
                builder = lambda path: build_su2_command(path, su2,
                    execution_mode=execution_mode, mpi_executable=mpi, processes=processes, threads=threads)
                execution_mode = self.run_execution_mode.get()
                threads = openmp_thread_count(self.run_openmp_enabled.get(), self.run_threads.get())
                self.run_process = AccuracyRun(config_path, stop_options, builder, self.run_output_queue.put)
                self.run_button.configure(state="disabled")
                self.cancel_run_button.configure(state="normal")
                self.status.set(f"Running {config_path.name} with accuracy targets")
                threading.Thread(target=self.run_process.run, daemon=True).start()
                self.toplevel.after(50, self._poll_su2_output)
                return
            creation_flags = subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0
            self.run_process = subprocess.Popen(
                command,
                cwd=config_path.parent,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=creation_flags,
                start_new_session=os.name != "nt",
            )
            self.run_log_path = config_path.parent / "solver.log"
            self.run_button.configure(state="disabled")
            self.cancel_run_button.configure(state="normal")
            self.status.set(f"Running {config_path.name}")
            threading.Thread(target=self._read_su2_output, daemon=True).start()
            threading.Thread(target=watch_runtime, args=(self.run_process, stop_options.seconds), daemon=True).start()
            self.toplevel.after(50, self._poll_su2_output)
        except (OSError, ValueError) as exc:
            self.run_process = None
            self.run_iterations.finish("Unable to start SU2: " + str(exc))
            messagebox.showerror("Unable to start SU2", str(exc), parent=self.toplevel)

    def _read_su2_output(self) -> None:
        process = self.run_process
        if process is None or process.stdout is None:
            return
        from .cfd_transfer_ui import _capture_solver_output
        _capture_solver_output(process, self.run_log_path, self.run_output_queue, forward_output=False)

    def _poll_su2_output(self) -> None:
        finished = False
        stop_result = None
        while True:
            try:
                item = self.run_output_queue.get_nowait()
            except queue.Empty:
                break
            if item is None or isinstance(item, int):
                finished = True
                break
            if isinstance(item, RunStopResult):
                stop_result = item
                finished = True
                break
            if isinstance(item, RunProgress):
                self.run_iterations.progress(item)
            elif isinstance(item, str):
                self.run_iterations.diagnostic(item)
        if finished:
            process = self.run_process
            return_code = None if process is None else process.returncode
            self.run_process = None
            if hasattr(self, "run_button") and self.run_button.winfo_exists():
                self.run_button.configure(state="normal")
                self.cancel_run_button.configure(state="disabled")
            self.status.set(stop_result.message if stop_result else
                ("SU2 finished; review convergence in solver output" if return_code == 0 else "SU2 run failed or was cancelled"))
            self.run_iterations.finish(self.status.get())
            self._refresh_view_results(show_errors=False)
        elif self.run_process is not None:
            self.toplevel.after(50, self._poll_su2_output)

    def _cancel_su2_run(self) -> None:
        if hasattr(self, "mesh_progress") and self.mesh_progress.process is self.run_process and self.run_process is not None:
            self.mesh_progress.cancel()
            return
        if self.run_process is not None and self.run_process.poll() is None:
            from whisper.legacy_owned_run import CapsuleTask
            from whisper.owned_step import StepTask
            from whisper.salome_run import SalomeTask
            if isinstance(self.run_process, SalomeTask):
                self.run_process.terminate()
                self.status.set("Stopping SALOME meshing.")
                return
            if isinstance(self.run_process, (AccuracyRun,CapsuleTask,StepTask)):
                self.run_process.terminate()
            else:
                from .cfd_study_run import stop_process_tree
                stop_process_tree(self.run_process)
            self.status.set("Stopping SU2…")

    def _on_destroy(self, event: tk.Event) -> None:
        if event.widget is self.container:
            for timer in self._session_after_ids:
                self.container.after_cancel(timer)
            self._session_after_ids.clear()
            if hasattr(self, "mesh3d_frame"):
                self.mesh3d_frame.cancel()
            if hasattr(self, "transfer_frame"):
                self.transfer_frame.cancel()
            if hasattr(self, "run3d_frame"):
                self.run3d_frame.cancel()
            for name in ("study_frame", "mesh_study_frame"):
                if hasattr(self, name):
                    getattr(self, name).cancel.set()
        if event.widget is self.container and self.run_process is not None:
            if self.run_process.poll() is None:
                self._cancel_su2_run()

    def _choose_airfoil(self) -> None:
        selected = filedialog.askopenfilename(
            title="Choose airfoil coordinate file",
            filetypes=(("Airfoil data", "*.dat *.txt *.xyz"), ("All files", "*.*")),
        )
        if selected:
            self.airfoil_file.set(selected)

    def _choose_output(self) -> None:
        selected = filedialog.askdirectory(title="Choose default mesh save folder")
        if selected:
            self.output_dir.set(selected)

    def _settings(self) -> MeshSettings:
        try:
            defaults = MeshSettings()
            circle_selected = self.farfield_shape.get() == "circle"
            boundary_layer_selected = self.boundary_layer_enabled.get()
            settings = MeshSettings(
                airfoil_size_fraction=float(self.values["airfoil_size_fraction"].get()),
                farfield_radius_chords=(
                    float(self.values["farfield_radius_chords"].get())
                    if circle_selected
                    else defaults.farfield_radius_chords
                ),
                farfield_size_fraction=float(self.values["farfield_size_fraction"].get()),
                distance_sampling=int(self.values["distance_sampling"].get()),
                distance_min_chords=float(self.values["distance_min_chords"].get()),
                distance_max_chords=float(self.values["distance_max_chords"].get()),
                curvature_points=int(self.values["curvature_points"].get()),
                mesh_algorithm=int(self.values["mesh_algorithm"].get()),
                element_order=int(self.values["element_order"].get()),
                extend_size_from_boundary=self.extend_size_from_boundary.get(),
                size_from_points=self.size_from_points.get(),
                farfield_shape=self.farfield_shape.get(),
                upstream_chords=(
                    defaults.upstream_chords
                    if circle_selected
                    else float(self.values["upstream_chords"].get())
                ),
                downstream_chords=(
                    defaults.downstream_chords
                    if circle_selected
                    else float(self.values["downstream_chords"].get())
                ),
                top_chords=(
                    defaults.top_chords
                    if circle_selected
                    else float(self.values["top_chords"].get())
                ),
                bottom_chords=(
                    defaults.bottom_chords
                    if circle_selected
                    else float(self.values["bottom_chords"].get())
                ),
                boundary_layer_enabled=boundary_layer_selected,
                boundary_layer_first_height_fraction=(
                    float(self.values["boundary_layer_first_height_fraction"].get())
                    if boundary_layer_selected
                    else defaults.boundary_layer_first_height_fraction
                ),
                boundary_layer_growth_ratio=(
                    float(self.values["boundary_layer_growth_ratio"].get())
                    if boundary_layer_selected
                    else defaults.boundary_layer_growth_ratio
                ),
                boundary_layer_extent_mode=self.boundary_layer_extent_mode.get(),
                boundary_layer_layers=(
                    int(self.values["boundary_layer_layers"].get())
                    if boundary_layer_selected
                    and self.boundary_layer_extent_mode.get() == "layer count"
                    else defaults.boundary_layer_layers
                ),
                boundary_layer_thickness_fraction=(
                    float(self.values["boundary_layer_thickness_fraction"].get())
                    if boundary_layer_selected
                    and self.boundary_layer_extent_mode.get() == "total thickness"
                    else defaults.boundary_layer_thickness_fraction
                ),
                boundary_layer_quads=self.boundary_layer_quads.get(),
                airfoil_marker=self.values["airfoil_marker"].get().strip(),
                farfield_marker=self.values["farfield_marker"].get().strip(),
                fluid_marker=self.values["fluid_marker"].get().strip(),
            )
        except ValueError as exc:
            raise ValueError("Mesh settings must contain valid numbers.") from exc
        validate_settings(settings)
        return settings

    def _view_mesh(self, path=None) -> None:
        try:
            if not path:
                path = filedialog.askopenfilename(parent=self.toplevel, title="View an existing mesh",
                                                  filetypes=(("SU2 mesh", "*.su2"),))
            if not path:
                return
            from .cfd_mesh_view import MeshViewer
            if not hasattr(self, "mesh_viewer"):
                self.mesh_viewer = MeshViewer(self.container, self.status)
            self.mesh_viewer.open(Path(path))
        except (OSError, RuntimeError, ValueError) as exc:
            messagebox.showerror("Unable to view mesh", str(exc), parent=self.toplevel)

    def _generate(self) -> None:
        if self.session_busy:
            messagebox.showinfo("Session busy", "Wait for the session to finish saving or opening before generating a mesh.", parent=self.toplevel)
            return
        if self.run_process is not None:
            messagebox.showinfo("Run active", "Stop the current mesher or solver before generating a separate mesh.")
            return
        if self._optimization_running():
            messagebox.showinfo("Study running", "Stop the study before generating a separate mesh.")
            return
        try:
            source = Path(self.airfoil_file.get()).expanduser()
            if not source.is_file():
                raise ValueError("Choose an existing airfoil coordinate file.")
            destination = Path(self.output_dir.get()).expanduser() if self.output_dir.get().strip() else source.parent
            parsed = read_airfoil_file(source, chord_m=float(self.chord_m.get()))
            output = (destination / f"{source.stem}.su2").resolve()
            self.mesh_progress.start(parsed, output, self._settings(), self.show_gmsh.get())
        except (OSError, RuntimeError, ValueError) as exc:
            self.status.set("Mesh generation failed")
            messagebox.showerror("Unable to generate mesh", str(exc), parent=self.toplevel)


def main() -> int:
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        print(f"Unable to start the WHISPER desktop: {exc}", file=sys.stderr)
        print("Start it from a graphical desktop session. To check the installation without a display, run "
              "python -m whisper.cli --version.", file=sys.stderr)
        return 1
    workbench = CfdUI(root)
    workbench.dimension.set("3D")
    workbench._refresh_tabs()
    from whisper import __version__
    root.title(f"Whisper CFD {__version__} — 3D analysis workbench")
    root.geometry(f"{min(1440, root.winfo_screenwidth()-40)}x{min(920, root.winfo_screenheight()-80)}")
    root.minsize(1050, 700)
    workbench.notebook.select(workbench.home_frame)
    menu = tk.Menu(root)
    tools = tk.Menu(menu, tearoff=False)
    def native_runs():
        from whisper.gui import WhisperGUI
        window = tk.Toplevel(root)
        WhisperGUI(window)
    tools.add_command(label="Native case + quality gates…", command=native_runs)
    menu.add_cascade(label="Analysis", menu=tools)
    root.configure(menu=menu)
    workbench.status.set("Ready — native Gmsh meshing and SU2 analysis. Numerical/physical validation must be established separately.")
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())



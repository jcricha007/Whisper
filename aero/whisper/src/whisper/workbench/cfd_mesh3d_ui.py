"""Responsive 3D STEP meshing with temporary previews and explicit save/load."""
from __future__ import annotations

from dataclasses import asdict
import importlib.util
import json
import math
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText
import uuid

from .cfd_mesh3d import (Mesh3dSettings, validate_settings, worker_command,
                         LEGACY_SIZE_FIELDS, LEGACY_LAYER_FIELDS)
from .cfd_transfer_ui import _stop_solver
from .cfd_mesh_drafts import mesh_drafts
from .cfd_3d_help import MESH3D_HELP
from .cfd_form_ui import ParameterRow, ParameterPage, WrappingRow, section, bind_parameter_scrolling


class Mesh3dFrame(ttk.Frame):
    def __init__(self, parent, host=None, *, embedding=None):
        super().__init__(parent, padding=10)
        self.host = host
        self.embedding = embedding
        self.drafts = embedding.drafts if embedding is not None else mesh_drafts(host, "3d")
        self.process = None
        self.timer = None
        self.validation_pending = False
        self.validation_results = queue.Queue()
        self.cancelled = False
        self.job_id = None
        self.directory = None
        self.latest_result = self.drafts.result
        variables = embedding.variables if embedding is not None else getattr(host, "_mesh3d_variables", {})
        def variable(key, default="", boolean=False):
            if key not in variables:
                variables[key] = (tk.BooleanVar if boolean else tk.StringVar)(master=self if embedding is not None else host.container, value=default)
            return variables[key]
        if embedding is None:host._mesh3d_variables = variables
        self.source = variable("source")
        self.output = variable("output")
        self.optimize = variable("optimize", True, True)
        # Preserve the legacy session field. Saving never starts a solver.
        self.open_run = variable("open_run", True, True)
        defaults = asdict(Mesh3dSettings())
        self.settings = {key: variable(key, value if isinstance(value, bool) else str(value),
                                       boolean=isinstance(value, bool))
                         for key, value in defaults.items() if key != "optimize"}
        self.mesh_actions = WrappingRow(self)
        self.mesh_actions.pack(fill="x")
        self.mesh_context = WrappingRow(self)
        self.mesh_context.pack(fill="x", pady=(2, 4))
        from .mesh_presets import build_preset_bar
        self.preset_bar = build_preset_bar(self.mesh_context, dict(self.settings, optimize=self.optimize),
            dimension=3, busy=lambda: self.process is not None or self._busy() or bool(self.legacy_values), compact=True)
        self.mesh_context.add(self.preset_bar)
        self.message = tk.StringVar(master=self, value="Mesh sizes use mm; air-domain padding uses body lengths (L). Native Gmsh tetrahedra only. Import a qualified external boundary-layer mesh for 3D RANS.")
        self.message_label = self.mesh_context.add(ttk.Label(self.mesh_context, textvariable=self.message, wraplength=1000), gap=12)
        self.message_trace = self.message.trace_add("write", self.mesh_context.reflow)
        tabs = ttk.Notebook(self)
        tabs.pack(fill="both", expand=True)
        self.parameter_pages = {}
        for title in ("Geometry", "Refinement", "Quality & limits"):
            page = ParameterPage(tabs)
            tabs.add(page, text=title)
            self.parameter_pages[title] = page
        self.parameter_canvas = self.parameter_pages["Geometry"].canvas
        if embedding is None:
            from .salome_ui import SalomeFrame
            self.salome_frame = SalomeFrame(tabs, host, self.source)
            tabs.add(self.salome_frame, text="SALOME / SMESH")
        console_tab = ttk.Frame(tabs)
        tabs.add(console_tab, text="Progress / logs")
        self.help_buttons, self.field_rows, self.sections = {}, {}, {}
        def group(page_name, title, row, column=0, span=1):
            page = self.parameter_pages[page_name]
            frame = section(page.form, title, row, column, span)
            page.add(frame, row, column, span)
            self.sections[title] = frame
            return frame
        def field(parent, key, label, var=None, browse=None, choices=None, toggle=False):
            row = ParameterRow(parent, label, self.settings[key] if var is None else var,
                               key=key, help_button=self._help_button, choices=choices, browse=browse, toggle=toggle)
            row.grid(row=len(parent.grid_slaves()), column=0, sticky="ew")
            self.field_rows[key] = row
            row.use_inline_layout()
        files = group("Geometry", "Files", 0, span=2)
        field(files, "source", "Linked CFD STEP (single solid)", self.source, self.choose_source)
        if embedding is None:
            self.field_rows['source'].widget.configure(state='readonly')
            self.field_rows['source'].browse.configure(text='Link CFD STEP...')
        field(files, "output", "Mesh saves & STEP evidence folder" if os.name == "nt" else "Default save folder (optional)", self.output, self.choose_output)
        domain = group("Geometry", "Air domain", 1)
        for key, label in (("upstream_lengths", "Upstream padding (L)"), ("downstream_lengths", "Downstream padding (L)"),
                           ("lateral_lengths", "Padding on each side (L)"), ("vertical_lengths", "Padding above and below (L)")):
            field(domain, key, label)
        sizing = group("Refinement", "Mesh resolution", 0)
        for key, label in (("body_size_mm", "Body spacing (mm)"), ("farfield_size_mm", "Farfield spacing (mm)"),
                           ("refinement_distance_mm", "Refinement transition distance (mm)"),
                           ("distance_sampling", "Surface-distance samples")):
            field(sizing, key, label)
        feature_left = group("Refinement", "Edges & curvature", 1)
        feature_right = group("Refinement", "Thin features", 1, 1)
        field(feature_left, "minimum_size_mm", "Minimum local spacing (mm)")
        field(feature_left, "curvature_points", "Curvature points per circle")
        field(feature_left, "refine_edges", "Refine CAD edges and corners", toggle=True)
        field(feature_left, "edge_size_mm", "CAD edge spacing (mm)")
        field(feature_right, "refine_narrow_features", "Refine thin rings and short CAD bands", toggle=True)
        field(feature_right, "narrow_feature_width_mm", "Detect bands narrower than (mm)")
        field(feature_right, "narrow_feature_size_mm", "Narrow-feature spacing (mm)")
        field(feature_right, "feature_transition_mm", "Feature sizing transition distance (mm)")
        self.feature_visibility = {
            "edge_size_mm": lambda: self.settings["refine_edges"].get(),
            "narrow_feature_width_mm": lambda: self.settings["refine_narrow_features"].get(),
            "narrow_feature_size_mm": lambda: self.settings["refine_narrow_features"].get(),
            "feature_transition_mm": lambda: self.settings["refine_edges"].get() or self.settings["refine_narrow_features"].get(),
        }
        layers = group("Refinement", "Near-wall layers", 0, 1)
        field(layers, "layer_mode", "Near-wall mesh", choices=("tetrahedra",))
        labels = (("layer_wall_surfaces", "Wall CAD tags"),
                    ("first_layer_height_mm", "Target first layer height (mm)"), ("layer_count", "Number of layers"),
                    ("layer_growth", "Layer growth ratio"), ("layer_total_thickness_mm", "Target total layer thickness (mm)"),
                  ("minimum_prism_scaled_jacobian", "Prism quality warning level"))
        self.layer_keys = {key for key, _ in labels}
        for key, label in labels:
            field(layers, key, label)
        self.thickness_button = ttk.Button(layers, text="Calculate total thickness", command=self.calculate_thickness)
        self.thickness_button.grid(row=7, column=0, sticky="w", pady=5)
        self.layer_adjustment_note = ttk.Label(layers, wraplength=440,
            text="Custom prism construction is not admitted. Supply an external near-wall mesh for 3D RANS.")
        self.layer_adjustment_note.grid(row=8, column=0, sticky="w", pady=5)
        self.sizing_button = ttk.Button(layers, text="Size boundary layers from target y+…", command=self.size_layers)
        self.sizing_button.grid(row=9, column=0, sticky="w", pady=5)
        ttk.Button(layers, text="Review external near-wall mesh…", command=self.review_layers).grid(
            row=10, column=0, sticky="w", pady=5)
        ttk.Button(layers, text="Generate OpenCFD layer mesh…", command=self.generate_layers).grid(
            row=11, column=0, sticky="w", pady=5)
        quality = group("Quality & limits", "Meshing & quality", 0)
        field(quality, "algorithm_3d", "3D algorithm (1 Delaunay, 10 HXT)", choices=("1", "10"))
        for key, label in (("threads", "Meshing threads"), ("minimum_quality", "Tetrahedron quality warning level")):
            field(quality, key, label)
        field(quality, "optimize", "Optimize tetrahedron quality", self.optimize, toggle=True)
        limits = group("Quality & limits", "Resource limits", 0, 1)
        for key, label in (("max_nodes", "Maximum nodes"), ("max_cells", "Maximum volume cells"),
                           ("max_seconds", "Maximum elapsed time (s)")):
            field(limits, key, label)
        markers = group("Geometry", "Boundary & volume names", 1, 1)
        for key, label in (("wall_marker", "Body wall marker"), ("farfield_marker", "Farfield marker"),
                           ("fluid_marker", "Fluid volume marker")):
            field(markers, key, label)
        from .cfd_session import LEGACY_REFERENCE_FIELD
        self.legacy_section = None
        self.legacy_values = {}
        if LEGACY_REFERENCE_FIELD in variables:
            self.legacy_section = group("Quality & limits", "Resolve saved body-relative mesh sizes", 1, span=2)
            legacy_note = ttk.Label(self.legacy_section, wraplength=800, text=(
                "This session's reference length is unknown. No geometry was measured. "
                "Enter the original body reference length in metres and review the original values below. "
                "Conversion changes only these saved settings; it does not run a mesher." ))
            legacy_note.grid(row=0, column=0, sticky="ew")
            legacy_note.bind("<Configure>", lambda event: legacy_note.configure(wraplength=max(1, event.width)))
            labels = {
                LEGACY_REFERENCE_FIELD: "Original body reference length (m)",
                "body_size_fraction": "Original body spacing / body length",
                "farfield_size_fraction": "Original farfield spacing / body length",
                "refinement_distance_lengths": "Original refinement distance / body length",
                "first_layer_height_m": "Original first layer height (m)",
                "layer_total_thickness_m": "Original layer total thickness (m)",
            }
            for index, (key, label) in enumerate(labels.items(), 1):
                self.legacy_values[key] = variables[key]
                row = ParameterRow(self.legacy_section, label, variables[key], key=key,
                                   help_button=lambda *args, **kwargs: None)
                row.grid(row=index, column=0, sticky="ew", pady=2)
                row.use_inline_layout()
            self.legacy_convert_button = ttk.Button(self.legacy_section,
                text="Confirm scale and convert saved sizes to mm", command=self.resolve_legacy_sizes)
            self.legacy_convert_button.grid(row=len(labels) + 1, column=0, sticky="w", pady=5)
            for key in (*LEGACY_SIZE_FIELDS.values(), *LEGACY_LAYER_FIELDS.values()):
                self.field_rows[key].widget.configure(state="disabled")
            self.message.set("Legacy sizing is unresolved: supply the original reference length in Quality & limits before meshing. No geometry has been measured.")
            tabs.select(self.parameter_pages["Quality & limits"])
        self.visibility_trace = self.settings["layer_mode"].trace_add("write", self._refresh_fields)
        self.feature_traces = [(key, self.settings[key].trace_add("write", self._refresh_fields))
                               for key in ("refine_edges", "refine_narrow_features")]
        self._refresh_fields()
        for page in self.parameter_pages.values():
            bind_parameter_scrolling(page.canvas, page.scrollbar)
        from .mesh_progress import MeshProgressbar
        self.bar = MeshProgressbar(console_tab, dimension=3)
        self.bar.pack(fill="x", pady=(0, 8))
        ttk.Label(console_tab, textvariable=self.bar.caption).pack(anchor="w")
        self.console = ScrolledText(console_tab, wrap="none", state="disabled")
        self.console.pack(fill="both", expand=True)
        horizontal = ttk.Scrollbar(console_tab, orient="horizontal", command=self.console.xview)
        self.console.configure(xscrollcommand=horizontal.set)
        horizontal.pack(fill="x")
        self.log_label = tk.StringVar(master=self)
        evidence_label = ttk.Label(console_tab, textvariable=self.log_label, wraplength=900)
        evidence_label.pack(fill="x", pady=5)
        evidence_label.bind("<Configure>", lambda event: evidence_label.configure(wraplength=max(1, event.width)))
        self.tabs, self.console_tab = tabs, console_tab
        actions = self.mesh_actions
        self.start_button = actions.add(ttk.Button(actions, text="Generate 3D SU2 mesh", command=self.start))
        self.cancel_button = actions.add(ttk.Button(actions, text="Cancel meshing", command=self.cancel, state="disabled"))
        self.preview_button = ttk.Button(actions, text="Preview mesh", command=self.preview_mesh, state="disabled")
        self.save_button = ttk.Button(actions, text="Save mesh…", command=self.save_mesh, state="disabled")
        self.load_button = ttk.Button(actions, text="Load saved mesh into Run", command=self.use_latest, state="disabled")
        if embedding is None:
            for button in (self.preview_button, self.save_button, self.load_button):
                actions.add(button)
        tools = actions.add(ttk.Menubutton(actions, text="Mesh tools"), gap=16, align_right=True)
        self.tools_menu = tk.Menu(tools, tearoff=False)
        tools.configure(menu=self.tools_menu)
        if embedding is None:
            self.tools_menu.add_command(label="View mesh...", command=self.view_mesh)
        self.tools_menu.add_command(label="Measure STEP reference (retains evidence)", command=self.measure_step)
        tabs.bind("<<NotebookTabChanged>>", self.select_mesher_page, add="+")
        self.bind("<Destroy>", self._destroy)
        self.refresh_buttons()
        if embedding is not None:
            for row in (self.field_rows['source'],self.field_rows['output']):
                row.widget.configure(state='disabled')
                if hasattr(row,'browse'):row.browse.configure(state='disabled')
            ttk.Label(self,text='Project-bound STEP. Save/accept mesh in SKYFALL. External preview and standalone Run navigation are unavailable here.',wraplength=900).pack(fill='x')
        if self.drafts.path is not None:
            self.message.set("Saved mesh ready to load into Run." if self.drafts.saved_path else
                             "Temporary mesh ready. Preview it, then choose Save mesh to keep it.")
            if self.drafts.owner is not None:
                self.log_label.set(f"Full log: {Path(self.drafts.owner.name) / 'mesher.log'}")

    def _busy(self):
        if self.embedding is not None:return self.process is not None or self.embedding.closed or self.embedding._outcome is not None
        return getattr(self.host,'session_busy',False) or self.host._optimization_running() or self.host.run_process is not None

    def select_mesher_page(self, event=None):
        salome = getattr(self, "salome_frame", None)
        selected = salome is not None and self.tabs.select() == str(salome)
        if selected and self.process is not None:
            # Keep an active job's progress and cancellation controls visible.
            self.tabs.select(self.console_tab)
            return
        if selected:
            self.mesh_actions.pack_forget()
            self.mesh_context.pack_forget()
        else:
            self.mesh_actions.pack(fill="x", before=self.tabs)
            self.mesh_context.pack(fill="x", pady=(2, 4), before=self.tabs)

    def _claim_task(self,task):
        self.process=task
        if self.embedding is None:self.host.run_process=task

    def _release_task(self,task):
        if self.embedding is None and self.host.run_process is task:self.host.run_process=None
        if self.process is task:self.process=None

    def _help_button(self, parent, key, row, column=2):
        text = MESH3D_HELP[key]
        button = ttk.Button(parent, text="?", width=3,
                            command=lambda: messagebox.showinfo("3D mesh setting help", text, parent=self))
        if column is None:
            button.pack(side="left", padx=(5, 0))
        else:
            button.grid(row=row, column=column, sticky="w", padx=(4, 0))
        self.help_buttons[key] = button

    def _refresh_fields(self, *_args):
        prisms = False  # Legacy draft slots remain readable; no custom mesher is exposed.
        for key in self.layer_keys:
            self.field_rows[key].grid() if prisms else self.field_rows[key].grid_remove()
        self.thickness_button.grid() if prisms else self.thickness_button.grid_remove()
        self.layer_adjustment_note.grid() if prisms else self.layer_adjustment_note.grid_remove()
        for key, enabled in self.feature_visibility.items():
            self.field_rows[key].grid() if enabled() else self.field_rows[key].grid_remove()

    def refresh_buttons(self):
        busy = self.process is not None
        incomplete = self._inspection_only()
        self.save_button.configure(state="normal" if self.drafts.path and not busy else "disabled")
        self.load_button.configure(state="normal" if self.drafts.saved_path and not busy and not incomplete else "disabled")
        self.preview_button.configure(state="normal" if self.drafts.path and not busy else "disabled")

    def choose_source(self):
        if self.embedding is not None:
            self._error('Use the project source/acceptance controls; standalone file selection, preview and Run handoff are unavailable here.');return
        path = filedialog.askopenfilename(parent=self, title="Link CFD STEP exported from HELIX", filetypes=(("STEP solids", "*.step *.stp"),))
        if path:
            from .cfd_geometry_link import link_step
            try:
                link_step(self.host, path)
            except (ValueError, OSError) as exc:
                self._error(exc)

    def choose_output(self):
        if self.embedding is not None:
            self._error('Use the project source/acceptance controls; standalone file selection, preview and Run handoff are unavailable here.');return
        path = filedialog.askdirectory(parent=self, title="Choose default mesh save folder")
        if path:
            self.output.set(path)

    def _error(self, error):
        messagebox.showerror("3D Mesh", str(error), parent=self)

    def resolve_legacy_sizes(self):
        if self.embedding is not None:return  # Embedded form starts with explicit dimensional settings.
        from .cfd_session import LEGACY_REFERENCE_FIELD, resolve_legacy_mesh3d_form
        if LEGACY_REFERENCE_FIELD not in self.host._mesh3d_variables:
            return  # Repeated confirmation never scales already converted values.
        if getattr(self.host, "session_busy", False) or self.process is not None:
            self._error("Wait for saving, opening or meshing to finish before converting settings.")
            return
        try:
            captured = {key: variable.get() for key, variable in self.host._mesh3d_variables.items()}
            converted = resolve_legacy_mesh3d_form(captured)
        except (ValueError, TypeError, OverflowError) as exc:
            self._error(exc)
            return
        for key in (*LEGACY_SIZE_FIELDS.values(), *LEGACY_LAYER_FIELDS.values(), "minimum_size_mm"):
            self.settings[key].set(converted[key])
        for key in (LEGACY_REFERENCE_FIELD, *LEGACY_SIZE_FIELDS, *LEGACY_LAYER_FIELDS):
            self.host._mesh3d_variables.pop(key)
        for key in (*LEGACY_SIZE_FIELDS.values(), *LEGACY_LAYER_FIELDS.values()):
            self.field_rows[key].widget.configure(state="normal")
        self.legacy_section.grid_remove()
        self.legacy_values.clear()
        self.message.set("Saved relative sizes converted using your reference length. Review all mm settings before meshing; no geometry was measured or mesher started.")

    def collect_settings(self):
        from .cfd_session import LEGACY_REFERENCE_FIELD
        if LEGACY_REFERENCE_FIELD in (self.embedding.variables if self.embedding is not None else self.host._mesh3d_variables):
            raise ValueError("Legacy mesh sizing has an unknown reference length. Complete and confirm the saved-size conversion in metres before meshing.")
        defaults = asdict(Mesh3dSettings())
        values = {}
        for key, variable in self.settings.items():
            if key in self.feature_visibility and not self.feature_visibility[key]():
                values[key] = defaults[key]
                continue
            if key in self.layer_keys and self.settings["layer_mode"].get() != "prisms":
                values[key] = defaults[key]
                continue
            original = defaults[key]
            values[key] = (bool(variable.get()) if isinstance(original, bool) else
                           int(variable.get()) if isinstance(original, int) else
                           float(variable.get()) if isinstance(original, float) else variable.get().strip())
        values["optimize"] = self.optimize.get()
        values["layer_geometry_policy"] = "gmsh"
        settings = Mesh3dSettings(**values)
        validate_settings(settings)
        return settings

    def size_layers(self):
        from .cfd_layer_sizing_ui import LayerSizingWindow
        window = getattr(self, "sizing_window", None)
        if window is None or not window.winfo_exists():
            self.sizing_window = LayerSizingWindow(self)
        else:
            window.deiconify()
            window.lift()
        return self.sizing_window

    def review_layers(self):
        from .cfd_layer_review_ui import LayerReviewWindow
        LayerReviewWindow(self)

    def generate_layers(self):
        from .cfd_layer_generate_ui import LayerGenerateWindow
        LayerGenerateWindow(self, self.source.get())

    def calculate_thickness(self):
        try:
            from .cfd_layers3d import layer_heights
            first = float(self.settings["first_layer_height_mm"].get())
            count = int(self.settings["layer_count"].get())
            growth = float(self.settings["layer_growth"].get())
            if count < 1 or not math.isfinite(growth) or growth <= 0:
                raise ValueError("Use a positive layer count and growth multiplier.")
            total = sum(first * growth ** index for index in range(count))
            layer_heights(first, count, growth, total, unit="mm")
            self.settings["layer_total_thickness_mm"].set(f"{total:.12g}")
        except (ValueError, OverflowError) as exc:
            self._error(exc)

    def start(self):
        if self.embedding is not None or os.name=='nt':
            self._start_owned_step('mesh3d');return
        try:
            if getattr(self.host, "session_busy", False):
                raise ValueError("Wait for the session to finish saving or opening first.")
            if self.host._optimization_running() or self.host.run_process is not None:
                raise ValueError("Stop the current mesher, solver or optimization study first.")
            self.captured_settings = self.collect_settings()
            source = Path(self.source.get()).resolve()
            if not source.is_file() or source.suffix.lower() not in {".step", ".stp"}:
                raise ValueError("Choose an existing closed-solid STEP file.")
            if importlib.util.find_spec("gmsh") is None:
                raise ValueError("Gmsh is not available in this application's Python environment.")
            if self.captured_settings.layer_mode == "prisms" and importlib.util.find_spec("scipy") is None:
                raise ValueError("Automatic prism layers require SciPy. Update the application's CFD dependencies and restart.")
            self.job_id = uuid.uuid4().hex
            self.directory = self.drafts.begin()
            self.suggested_name = source.stem + ".su2"
            self.previous_run_mesh = self.host.run3d_frame.mesh.get()
            request_path = self.directory / "request.json"
            request_path.write_text(json.dumps({"source": str(source), "settings": asdict(self.captured_settings), "job_id": self.job_id}, indent=2), encoding="utf-8")
            environment = os.environ.copy()
            if not getattr(sys, "frozen", False):
                package_root = str(Path(__file__).resolve().parents[1])
                environment["PYTHONPATH"] = package_root + os.pathsep + environment.get("PYTHONPATH", "")
            command = worker_command(request_path)
            (self.directory / "command.json").write_text(json.dumps(command, indent=2), encoding="utf-8")
            with (self.directory / "mesher.log").open("w", encoding="utf-8") as log:
                self.process = subprocess.Popen(command, cwd=self.directory, stdout=log, stderr=subprocess.STDOUT,
                    env=environment, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), start_new_session=os.name != "nt")
            self.host.run_process = self.process
            self.cancelled = False
            self.started = time.monotonic()
            self.event_offset = self.log_offset = 0
            self.event_partial = ""
            self.last_stage = "Starting 3D mesher"
            self.validation_pending = False
            self.validation_results = queue.Queue()
            self.console.configure(state="normal")
            self.console.delete("1.0", "end")
            self.console.configure(state="disabled")
            self.append(f"Generating mesh in {self.directory}\n")
            self.log_label.set(f"Full log: {self.directory / 'mesher.log'}")
            self.tabs.select(self.console_tab)
            self.start_button.configure(state="disabled")
            self.cancel_button.configure(state="normal")
            self.bar.reset()
            self.refresh_buttons()
            self.message.set("3D meshing worker started; CAD import, surfaces and volume stages will be reported.")
            self.timer = self.after(100, self.poll)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            self._error(exc)

    def measure_step(self):
        if self.embedding is None and os.name!='nt':
            self._error('Owned STEP measurement currently requires the supported Windows runtime. No geometry was imported.');return
        self._start_owned_step('measure_step')

    def _start_owned_step(self,operation, *, automatic_parent=None):
        from whisper.owned_step import StepTask,execute_step,owner_api,source_identity,coalesce_progress
        task=None
        try:
            if self._busy():
                raise ValueError('Wait for the current operation and owned cleanup to finish.')
            settings=self.collect_settings() if operation=='mesh3d' else None
            source=self.source.get()
            if not source:raise ValueError('Choose a local solid STEP file first.')
            identity=source_identity(source)
            owner_api()  # An absent capability does not create a draft or launch anything.
            values=asdict(settings) if settings is not None else None
            if self.embedding is not None:
                binding=self.embedding.binding
                if binding is None or source!=binding.path:raise ValueError('Select a fresh accepted STEP reference.')
                attempt=self.embedding.reserve_attempt(operation,values)
                if attempt is None or attempt is False:return
                from whisper.mesh_embedding import MeshAttempt
                if not isinstance(attempt,MeshAttempt):raise ValueError('Host must provide an explicit MeshAttempt.')
                if self.embedding.binding is not binding:raise ValueError('Accepted source changed during confirmation.')
                directory=Path(attempt.directory);job_id=attempt.job_id
                expected_sha=binding.sha256;authority_guard=attempt.pre_launch_guard;retain_outcome=attempt.retain_outcome
                self.embedding.attempt=attempt
            else:
                parent = automatic_parent or self.output.get().strip()
                if not parent:
                    parent = filedialog.askdirectory(parent=self, title="Parent folder for retained STEP evidence (new child created)")
                    if not parent:
                        return
                    self.output.set(parent)
                if not Path(parent).is_dir():
                    raise ValueError("Choose an existing folder for STEP evidence and mesh saves.")
                job_id=uuid.uuid4().hex;directory=Path(parent)/('whisper-step-'+job_id)
                expected_sha=None;authority_guard=lambda:None;retain_outcome=None
            if not self.winfo_exists():return
            if source!=self.source.get() or source_identity(source)!=identity or (operation=='mesh3d' and asdict(settings)!=asdict(self.collect_settings())):
                raise ValueError('Selected STEP/settings changed during confirmation; review and try again.')
            if self._busy():raise ValueError('Another operation started during confirmation.')
            self.drafts.begin();release=self.drafts.lease()
            # Only captured values and the non-Tk draft lease enter the worker.
            values=asdict(settings) if settings is not None else None
            diagnostics=queue.Queue(maxsize=1)
            task=StepTask(lambda cancel:execute_step(source,directory,operation=operation,settings=values,job_id=job_id,cancel=cancel,expected_source_identity=identity,on_progress=lambda value:coalesce_progress(diagnostics,value),expected_source_sha256=expected_sha,pre_launch_guard=authority_guard),release=release,retain_outcome=retain_outcome)
            task.diagnostics=diagnostics;self._diagnostic_counts=None
            self._claim_task(task)
            self.job_id=job_id;self.directory=directory;self.cancelled=False
            self.captured_settings=settings;self.suggested_name=Path(source).stem+'.su2'
            self._owned_operation=operation;self._owned_source=source
            self.start_button.configure(state='disabled');self.cancel_button.configure(state='normal');self.bar.reset()
            self.message.set('Capturing STEP and explicit settings; retained evidence: '+str(directory))
            self.log_label.set('Retained logs/evidence: '+str(directory));self.tabs.select(self.console_tab)
            try:task.start()
            except BaseException:
                if task.thread.ident is None:
                    self._release_task(task)
                    self.start_button.configure(state='normal');self.cancel_button.configure(state='disabled')
                else:task.cancel()
                raise
            try:self.timer=self.after(100,self.poll)
            except (RuntimeError,tk.TclError):
                task.cancel();raise RuntimeError('UI scheduling failed; owned STEP cancellation/cleanup retained.')
            self.refresh_buttons()
        except (ValueError,OSError,TypeError,RuntimeError,ImportError,tk.TclError) as exc:
            if task is not None:
                if task.thread.ident is None:
                    task.release()
                    if self.process is task:self._release_task(task)
                elif task.thread.is_alive():task.cancel()
            try:
                if self.winfo_exists():self._error(exc)
            except tk.TclError:pass

    def _poll_owned_step(self):
        task=self.process
        try:self._deliver_owned_step()
        except Exception:
            # Delivery loss cannot release a live owner's authority or draft lease.
            task.cancel()
            self.cancelled=True
            self.timer=None
            # No retry through a broken/destroyed Tk surface. The task remains
            # independently owned until cleanup; a later poll may deliver it.

    def _deliver_owned_step(self):
        self.timer=None;task=self.process
        self.bar.read_events(self.directory/'outputs'/'events.jsonl')
        try:
            diagnostic=task.diagnostics.get_nowait()
            counts=(diagnostic['stdout_bytes'],diagnostic['stderr_bytes'])
            if counts!=self._diagnostic_counts:
                self.append('\n[Owned worker diagnostic tails; bytes captured stdout/stderr: '+str(counts)+']\n'+diagnostic['stdout']+'\n'+diagnostic['stderr']+'\n')
                self._diagnostic_counts=counts
        except (queue.Empty,AttributeError,KeyError,TypeError):pass
        if task.poll() is None:
            self.message.set(('Stopping owned STEP operation; waiting for cleanup. ' if self.cancelled else 'Owned STEP operation in progress. ')+str(self.directory))
            self.timer=self.after(100,self.poll);return
        task.thread.join()  # Worker owns no Tk state and is already terminal.
        if self.embedding is not None:self.embedding.record(task.result,task.error)
        self._release_task(task)
        self.start_button.configure(state='normal');self.cancel_button.configure(state='disabled')
        if self.embedding is not None:
            report = (task.result or {}).get('report', {})
            if (task.error is None and not self.cancelled and report.get('execution') == 'completed'
                    and report.get('integrity') == 'passed'
                    and (report.get('result') or {}).get('status') == 'completed'):
                self.bar.complete()
            self.message.set('Owned STEP attempt retained for explicit project acceptance.' if task.error is None else 'Owned STEP attempt refused: '+task.error)
            self.refresh_buttons();return
        try:
            if task.error:raise ValueError(task.error+' Retained evidence (if capture began): '+str(self.directory))
            report=task.result['report'];result=report.get('result')
            if result is None:raise ValueError('No admitted completed result; inspect retained ownership evidence.')
            if self.cancelled:raise ValueError('Operation was cancelled; previous Run mesh remains unchanged. Retained evidence: '+str(self.directory))
            if self._owned_operation=='measure_step':
                if result.get('status')!='completed' or report.get('execution')!='completed' or report.get('integrity')!='passed':
                    raise ValueError('STEP measurement execution/integrity did not complete successfully; retained evidence: '+str(self.directory))
                length=result['payload']['reference_length_m']
                self.bar.complete()
                self.message.set(f'Measured STEP maximum bounding-box extent: {length:.16g} m (STEP units → metres). No mesh settings changed. Evidence: {self.directory}')
                self.append('\n'+self.message.get()+'\n')
                # Legacy conversion remains a separate explicit user action.
                return
            metadata=report.get('mesh_metadata')
            if not metadata or result.get('status') not in {'completed','incomplete'}:
                raise ValueError('No hash-verified mesh output is available; original Run selection preserved.')
            mesh=self.directory/'outputs'/'mesh.su2'
            retained=dict(metadata,mesh_path=str(mesh),owned_step=True,eligible_for_run=bool(report.get('eligible_for_run')))
            options=Mesh3dSettings(**result['settings'])
            self.latest_result=retained;self.host._mesh3d_last_result=retained
            self.drafts.promote(mesh,options,self.suggested_name,result=retained)
            if (result.get('status') == 'completed' and report.get('execution') == 'completed'
                    and report.get('integrity') == 'passed'):
                self.bar.complete()
            detail=('Save the inspected mesh to fill an empty Run mesh field.' if retained['eligible_for_run'] else
                    'Retained mesh is not admitted for Run. '+report.get('structural_detail','Structural checks not completed.')+' Review completion and quality; Save/preview only.')
            self.message.set(detail+' STEP evidence: '+str(self.directory))
            self.append('\n'+self.message.get()+'\n')
        except (ValueError,OSError,KeyError,TypeError) as exc:
            self.message.set('Owned STEP operation stopped/refused; prior Run selection preserved. '+str(exc))
            self.append('\n'+self.message.get()+'\n')
        finally:self.refresh_buttons()

    def append(self, text):
        self.bar.feed(text)
        follow = self.console.yview()[1] >= .999
        self.console.configure(state="normal")
        self.console.insert("end", text)
        lines = int(self.console.index("end-1c").split(".")[0])
        if lines > 6000:
            self.console.delete("1.0", f"{lines - 6000}.0")
        if follow:
            self.console.see("end")
        self.console.configure(state="disabled")

    def poll(self):
        from whisper.owned_step import StepTask
        if isinstance(self.process,StepTask):
            self._poll_owned_step();return
        self.timer = None
        if self.process is None:
            return
        backlog = False
        for filename, offset_name in (("events.jsonl", "event_offset"), ("mesher.log", "log_offset")):
            path = self.directory / filename
            if path.is_file():
                try:
                    with path.open(encoding="utf-8", errors="replace") as stream:
                        stream.seek(getattr(self, offset_name))
                        addition = stream.read(65536)
                        setattr(self, offset_name, stream.tell())
                    backlog = backlog or bool(addition)
                    if filename == "events.jsonl":
                        lines = (self.event_partial + addition).split("\n")
                        self.event_partial = lines.pop()
                        for line in lines:
                            try:
                                event = json.loads(line)
                                self.last_stage = event["stage"]
                                self.bar.stage(self.last_stage)
                                self.append(f"{event['seconds']:.1f}s: {self.last_stage}\n")
                            except (ValueError, KeyError, TypeError):
                                pass
                    else:
                        if addition:
                            self.append(addition)
                except OSError as exc:
                    self.append(f"\nCannot read live log: {exc}\n")
        elapsed = time.monotonic() - self.started
        if elapsed > self.captured_settings.max_seconds and self.process.poll() is None:
            self.cancelled = True
            _stop_solver(self.process)
            self.message.set("Meshing time limit reached; Run mesh selection preserved.")
        code = self.process.poll()
        if code is None or backlog:
            self.message.set(f"{'Stopping mesher' if self.cancelled else self.last_stage} ({elapsed:.0f} s)")
            self.timer = self.after(100, self.poll)
            return
        if not self.cancelled and not self.validation_pending:
            self.validation_pending = True
            self.last_stage = "Checking completed mesh"
            self.bar.stage(self.last_stage)
            directory, job_id, results = self.directory, self.job_id, self.validation_results
            def validate():
                try:
                    result = json.loads((directory / "result.json").read_text(encoding="utf-8"))
                    partial = isinstance(result, dict) and result.get("status") == "incomplete" and code in {0, 2}
                    if not partial and (not isinstance(result, dict) or code != 0 or result.get("status") != "completed"):
                        reason = result.get("reason") if isinstance(result, dict) else None
                        raise ValueError(reason or f"Mesher exited with code {code}; see mesher.log.")
                    from .cfd_mesh3d import validate_mesh_result
                    snapshot = validate_mesh_result(result, expected_job_id=job_id, allow_incomplete=partial)
                    results.put((result, snapshot, None))
                except Exception as exc:
                    results.put((None, None, str(exc)))
            threading.Thread(target=validate, daemon=True).start()
        if not self.cancelled:
            try:
                outcome = self.validation_results.get_nowait()
            except queue.Empty:
                self.message.set(f"{self.last_stage} ({elapsed:.0f} s)")
                self.timer = self.after(100, self.poll)
                return
        else:
            outcome = (None, None, None)
        self.complete(outcome)

    def complete(self, outcome):
        if self.host.run_process is self.process:
            self.host.run_process = None
        self.process = None
        self.start_button.configure(state="normal")
        self.cancel_button.configure(state="disabled")
        self.refresh_buttons()
        if self.cancelled:
            self.message.set("3D meshing cancelled or timed out; previous Run mesh preserved.")
            self.append("\n" + self.message.get() + "\n")
            return
        try:
            result, snapshot, error = outcome
            if error:
                raise ValueError(error)
            self.latest_result = result
            self.host._mesh3d_last_result = result
            self.drafts.promote(snapshot[0], snapshot[1], getattr(self, "suggested_name", "mesh.su2"), result=result)
            self.refresh_buttons()
            if result.get("status") == "incomplete":
                self.message.set("Incomplete fluid mesh. Preview or save it for inspection; the air core/layers are unmeshed. Run selection unchanged.")
            else:
                self.bar.complete()
                self.message.set("3D mesh completed. Preview it, then choose Save mesh to keep it. Run selection unchanged.")
            self.append("\n" + self.message.get() + "\n")
            quality = result.get("tetrahedral_quality")
            if quality:
                self.append(f"Worst tetrahedron {quality['worst_element']} at {quality['center_m']} m; "
                            f"{quality['below_warning']} of {quality['cells']} below the warning level. "
                            f"1st percentile / median minSICN: {quality['p01']:.4g} / {quality['median']:.4g}\n")
            for warning in result.get("warnings", []):
                self.append("Warning: " + warning + "\n")
        except (ValueError, OSError, KeyError, TypeError) as exc:
            self.message.set(f"Mesh generation failed; previous Run mesh preserved. {exc}")
            self.append(f"\n{exc}\n")

    def view_mesh(self):
        if self.embedding is not None:
            self._error('Use the project source/acceptance controls; standalone file selection, preview and Run handoff are unavailable here.');return
        self.host._view_mesh()

    def preview_mesh(self):
        if self.embedding is not None:
            self._error('Use the project source/acceptance controls; standalone file selection, preview and Run handoff are unavailable here.');return
        if self.drafts.path is not None and self.process is None:
            self.host._view_mesh(self.drafts.path)

    def save_mesh(self):
        if self.embedding is not None:
            self._error('Use the project source/acceptance controls; standalone file selection, preview and Run handoff are unavailable here.');return
        try:
            if self.host.run_process is not None or self.host._optimization_running() or getattr(self.host, "session_busy", False):
                raise ValueError("Wait for the current mesher, solver, study or session operation to finish first.")
            if self.drafts.path is None:
                raise ValueError("Generate a successful mesh before saving it.")
            suggested = self.drafts.last_save_path or Path(self.output.get() or ".") / self.drafts.name
            options = dict(parent=self, title="Save mesh", defaultextension=".su2",
                           filetypes=(("SU2 mesh", "*.su2"),), initialfile=suggested.name)
            if suggested.parent.is_dir():
                options["initialdir"] = str(suggested.parent)
            selected = filedialog.asksaveasfilename(**options)
            if not selected:
                return
            path = self.drafts.save(Path(selected))
            self.output.set(str(path.parent))
            run = self.host.run3d_frame
            if self._inspection_only():
                self.message.set(f"Mesh saved for inspection only. Run is unchanged. {path}")
            elif not run.mesh.get().strip() and run.config_path is None:
                # Only a verified save can populate Run. Stay on the Mesh page.
                try:
                    self._handoff(path)
                    self.message.set(f"Mesh saved and filled in Cases & studies. {path}")
                except (ValueError, OSError, KeyError, TypeError) as exc:
                    self.message.set(f"Saved {path}. Unable to load into Run. {exc}")
            else:
                self.message.set(f"Mesh saved. Use Load saved mesh to replace the current Run mesh. {path}")
            self.append("\n" + self.message.get() + "\n")
        except (ValueError, OSError) as exc:
            self._error(exc)
        finally:
            self.refresh_buttons()

    def _inspection_only(self):
        result = self.drafts.result or {}
        return result.get("status") == "incomplete" or (result.get("owned_step") and not result.get("eligible_for_run"))

    def _handoff(self, path):
        result = dict(self.drafts.result, mesh_path=str(path))
        self.host.run3d_frame.accept_generated_mesh(result)
        if (getattr(self.host, '_skyfall_geometry_binding', None)
                and self.source.get() == getattr(self.host, '_skyfall_source_path', None)):
            self.host._skyfall_mesh_path = str(path)
            self.host._skyfall_mesh_sha256 = self.drafts.sha256
        else:
            self.host._skyfall_mesh_path = self.host._skyfall_mesh_sha256 = None

    def use_latest(self):
        if self.embedding is not None:
            self._error('Use the project source/acceptance controls; standalone file selection, preview and Run handoff are unavailable here.');return
        try:
            if self.process is not None or self.host.run_process is not None or self.host._optimization_running() or getattr(self.host, "session_busy", False):
                raise ValueError("Wait for the current mesher, solver, study or session operation to finish first.")
            if self._inspection_only():
                raise ValueError('Owned mesh is retained for inspection/save only; Run requires completed structural admission within the high-capacity limits.')
            path = self.drafts.saved()
            self._handoff(path)
            self.host.notebook.select(self.host.run_tab)
            self.message.set(f"Saved mesh loaded into Run: {path}")
        except (ValueError, OSError, KeyError, TypeError) as exc:
            self._error(exc)

    def cancel(self):
        from whisper.owned_step import StepTask
        if isinstance(self.process,StepTask):
            self.cancelled=True;self.process.cancel()
            self.message.set('Stopping owned STEP worker; exact cleanup remains in progress.');return
        if self.process is not None:
            self.cancelled = True
            _stop_solver(self.process)
            self.message.set("Stopping 3D mesh worker; previous Run mesh will be preserved.")

    def _destroy(self, event):
        if event.widget is self:
            self.message.trace_remove("write", self.message_trace)
            self.settings["layer_mode"].trace_remove("write", self.visibility_trace)
            for key, trace in self.feature_traces:
                self.settings[key].trace_remove("write", trace)
            self.cancel()
            if self.timer is not None:
                self.after_cancel(self.timer)
                self.timer = None
            from whisper.owned_step import StepTask
            if self.embedding is None and self.host.run_process is self.process and not isinstance(self.process,StepTask):
                self.host.run_process = None



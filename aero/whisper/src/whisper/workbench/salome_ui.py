"""Managed SALOME meshing, portable job preparation and export inspection."""
from dataclasses import asdict
from pathlib import Path
import os
import queue
import threading
import tkinter as tk
from tkinter import filedialog, ttk

from whisper.salome_job import SalomeSettings, inspect_job, prepare_job
from whisper.salome_run import SalomeRuntime, SalomeTask, DEFAULT_WSL_LAUNCHER, log_tail
from .cfd_form_ui import ParameterRow, ParameterPage, WrappingRow, section, bind_parameter_scrolling


def release_after_close(root, host, task):
    """Release a rebuilt tab's operation slot on the Tk thread after cleanup."""
    timer = None

    def stop(event):
        if event.widget is root and timer is not None:
            root.after_cancel(timer)

    def poll():
        nonlocal timer
        timer = None
        if task.poll() is None:
            timer = root.after(100, poll)
        else:
            if getattr(host, "run_process", None) is task:
                host.run_process = None
            root.unbind("<Destroy>", binding)

    binding = root.bind("<Destroy>", stop, add="+")
    poll()


class SalomeFrame(ttk.Frame):
    def __init__(self, parent, host, source):
        super().__init__(parent, padding=8)
        self.host, self.source = host, source
        self.events = queue.Queue()
        self.busy = False
        self.timer = None
        self.job_directory = None
        self.process = None
        values = getattr(host, "_salome_draft", {})
        self.values = {key: tk.StringVar(self, value=values.get(key, str(value)))
                       for key, value in asdict(SalomeSettings()).items()}
        self.message = tk.StringVar(self, value="Generate a SALOME mesh here, or prepare a portable job.")
        actions = self.actions = WrappingRow(self)
        actions.pack(fill="x")
        self.run_button = actions.add(ttk.Button(actions, text="Generate SALOME mesh", command=self.generate))
        self.cancel_button = actions.add(ttk.Button(actions, text="Cancel meshing", command=self.cancel, state="disabled"))
        self.export_button = actions.add(ttk.Button(actions, text="Prepare SALOME job…", command=self.prepare), gap=16, align_right=True)
        self.inspect_button = actions.add(ttk.Button(actions, text="Inspect completed job…", command=self.inspect))
        context = ttk.Label(self, text="Experimental NETGEN tetrahedral meshing · external SALOME installation", wraplength=750)
        context.pack(fill="x", pady=4)
        context.bind("<Configure>", lambda event: context.configure(wraplength=max(1, event.width)))
        status = ttk.Label(self, textvariable=self.message, wraplength=750)
        status.pack(fill="x", pady=(0, 4))
        status.bind("<Configure>", lambda event: status.configure(wraplength=max(1, event.width)))
        self.pages = ttk.Notebook(self)
        self.pages.pack(fill="both", expand=True)
        setup = self.setup_page = ParameterPage(self.pages)
        self.pages.add(setup, text="Setup")
        self.log_page = ttk.Frame(self.pages)
        self.pages.add(self.log_page, text="Progress / logs")
        self.parameter_canvas = setup.canvas
        self.field_rows = {}

        def group(title, row, column=0, span=1):
            frame = section(setup.form, title, row, column, span)
            setup.add(frame, row, column, span)
            return frame

        geometry = group("Geometry", 0, span=2)
        self._field(geometry, "source", "Closed-solid STEP", source, browse=self.choose_source)
        resolution = group("Mesh spacing & refinement", 1)
        self._fields(resolution, (("body_size_mm", "Body spacing (mm)"), ("farfield_size_mm", "Farfield spacing (mm)"),
            ("minimum_size_mm", "Minimum spacing (mm)"), ("growth_rate", "NETGEN growth rate"),
            ("chordal_error_mm", "Chordal error (mm; 0 = default)"),
            ("thin_ring_size_mm", "Thin-ring spacing (mm; 0 = off)")))
        self.options = group("Air domain & boundary names", 1, 1)
        self._fields(self.options, (("upstream_lengths", "Upstream (body lengths)"),
            ("downstream_lengths", "Downstream (body lengths)"), ("lateral_lengths", "Each side (body lengths)"),
            ("vertical_lengths", "Above / below (body lengths)"), ("wall_marker", "Wall name"),
            ("farfield_marker", "Farfield name")))
        runtime = getattr(host, "_salome_runtime_draft", {})
        defaults = dict(mode="wsl" if os.name == "nt" else "native",
                        distribution=os.environ.get("WHISPER_SALOME_WSL_DISTRIBUTION", "Ubuntu-24.04"),
                        launcher=os.environ.get("WHISPER_SALOME_LAUNCHER", DEFAULT_WSL_LAUNCHER if os.name == "nt" else ""),
                        timeout_minutes="120")
        self.runtime_values = {key: tk.StringVar(self, value=runtime.get(key, value)) for key, value in defaults.items()}
        runtime_group = group("SALOME runtime", 2)
        for key, label in (("mode", "Runtime (WSL on Windows)"), ("distribution", "WSL distribution"),
                           ("launcher", "SALOME launcher path inside Linux / WSL"), ("timeout_minutes", "Time limit (minutes)")):
            self._field(runtime_group, key, label, self.runtime_values[key], choices=("wsl", "native") if key == "mode" else None)
        note = ttk.Label(runtime_group, text="Uses your installed SALOME / NETGEN environment. No separate terminal is required.", wraplength=400)
        note.grid(row=4, column=0, sticky="ew", pady=5)
        note.bind("<Configure>", lambda event: note.configure(wraplength=max(1, event.width)))
        limits = group("Export limits", 2, 1)
        self._fields(limits, (("max_nodes", "Post-compute node limit"), ("max_cells", "Post-compute cell limit")))
        bind_parameter_scrolling(setup.canvas, setup.scrollbar)
        self.progress = ttk.Progressbar(self.log_page, mode="indeterminate")
        self.progress.pack(fill="x", pady=(0, 4))
        from tkinter.scrolledtext import ScrolledText
        self.instructions = ScrolledText(self.log_page, height=6, wrap="word", relief="flat", padx=10, pady=8)
        self.instructions.pack(fill="both", expand=True)
        self.show_instructions("Generate SALOME mesh captures the STEP and settings, runs SALOME in the selected environment, "
                               "and checks the completed MED / UNV exports. Live logs appear here.\n\n"
                               "Tetrahedral meshing only; viscous layers and direct SU2 handoff are not available yet.")
        self.bind("<Destroy>", self.destroyed, add="+")

    def _field(self, frame, key, label, variable, *, browse=None, choices=None):
        field = ParameterRow(frame, label, variable, key=key, help_button=lambda *args, **kwargs: None,
                             browse=browse, choices=choices)
        field.grid(row=len(frame.grid_slaves()), column=0, sticky="ew")
        field.use_inline_layout()
        self.field_rows[key] = field

    def _fields(self, frame, fields):
        for key, label in fields:
            self._field(frame, key, label, self.values[key])

    def choose_source(self):
        selected = filedialog.askopenfilename(parent=self, title="Closed-solid STEP", filetypes=[("STEP", "*.step *.stp")])
        if selected:
            self.source.set(selected)

    def collect(self):
        values = {key: variable.get() for key, variable in self.values.items()}
        self.host._salome_draft = values
        return SalomeSettings(**{key: value if key.endswith("marker") else int(value) if key.startswith("max_") else float(value)
                                 for key, value in values.items()})

    def start_task(self, task):
        self.pages.select(self.log_page)
        self.busy = True
        self.export_button.configure(state="disabled")
        self.inspect_button.configure(state="disabled")
        self.run_button.configure(state="disabled")
        events = self.events
        def run():
            try:
                events.put((True, task()))
            except Exception as exc:
                events.put((False, str(exc)))
        threading.Thread(target=run, name="whisper-salome-files", daemon=False).start()
        self.timer = self.after(100, self.poll)

    def generate(self):
        if self.busy:
            return
        if (getattr(self.host, "session_busy", False) or getattr(self.host, "run_process", None) is not None
                or getattr(self.host, "_optimization_running", lambda: False)()):
            self.message.set("Wait for the current operation to finish before meshing.")
            return
        try:
            from whisper.salome_job import validate_settings
            import uuid
            settings, source = self.collect(), self.source.get()
            validate_settings(settings)
            runtime_values = {key: value.get() for key, value in self.runtime_values.items()}
            self.host._salome_runtime_draft = runtime_values
            runtime = SalomeRuntime(**{**runtime_values, "timeout_minutes": float(runtime_values["timeout_minutes"])})
            runtime.validate()
            if not source:
                raise ValueError("Choose a closed-solid STEP file first.")
            parent = filedialog.askdirectory(parent=self, title="Save new SALOME mesh job in")
            if not parent:
                return
            directory = Path(parent) / ("whisper-salome-" + uuid.uuid4().hex[:12])
            task = SalomeTask(source, directory, settings, runtime)
            self.process = self.host.run_process = task
            self.job_directory = directory
            self.busy = True
            for button in (self.run_button, self.export_button, self.inspect_button):
                button.configure(state="disabled")
            self.cancel_button.configure(state="normal")
            self.pages.select(self.log_page)
            self.progress.start(12)
            self.show_instructions(f"Job folder: {directory}\nStarting SALOME...")
            task.start()
            self.timer = self.after(100, self.poll_run)
        except (ValueError, OSError) as exc:
            self.message.set(str(exc))

    def cancel(self):
        if self.process is not None:
            self.process.terminate()
            self.message.set("Stopping the owned SALOME job; retaining its evidence.")
            self.cancel_button.configure(state="disabled")

    def poll_run(self):
        self.timer = None
        task = self.process
        self.message.set(task.message)
        try:
            output = log_tail(task.directory)
            if output:
                self.show_instructions(output)
                self.instructions.see("end")
        except OSError:
            pass
        if task.poll() is None:
            self.timer = self.after(250, self.poll_run)
            return
        if self.host.run_process is task:
            self.host.run_process = None
        self.process = None
        self.busy = False
        self.progress.stop()
        self.cancel_button.configure(state="disabled")
        for button in (self.run_button, self.export_button, self.inspect_button):
            button.configure(state="normal")
        if task.returncode == 0:
            self.show_result(task.directory, task.result)

    def show_result(self, directory, result):
        self.message.set("Export files verified. Mesh quality and solver compatibility still require review.")
        self.show_instructions(f"{directory}\n\nSMESH reports {result['nodes']:,} nodes and {result['cells']:,} tetrahedra.\n"
                               f"Boundary face counts: {result['boundary_faces']}\n"
                               "MED / UNV file hashes match. Coordinates: metres.\n"
                               "This checks export integrity, not mesh topology, convergence or physical validity.")

    def prepare(self):
        if self.busy:
            return
        if getattr(self.host, "session_busy", False) or getattr(self.host, "run_process", None) is not None:
            self.message.set("Wait for the current operation to finish before exporting a meshing job.")
            return
        try:
            from whisper.salome_job import validate_settings
            settings, source = self.collect(), self.source.get()
            validate_settings(settings)
            if not source:
                raise ValueError("Choose a closed-solid STEP file first.")
            parent = filedialog.askdirectory(parent=self, title="Parent folder for a new SALOME job")
            if not parent:
                return
            import uuid
            directory = Path(parent) / ("whisper-salome-" + uuid.uuid4().hex[:12])
            self.message.set("Capturing geometry and settings…")
            self.start_task(lambda: ("prepared", prepare_job(source, directory, settings)))
        except (ValueError, OSError) as exc:
            self.message.set(str(exc))

    def inspect(self):
        if self.busy:
            return
        directory = filedialog.askdirectory(parent=self, title="Select a SALOME job folder")
        if directory:
            self.message.set("Checking captured files and exported mesh hashes…")
            self.start_task(lambda: ("inspected", (directory, inspect_job(directory))))

    def poll(self):
        self.timer = None
        try:
            success, payload = self.events.get_nowait()
        except queue.Empty:
            self.timer = self.after(100, self.poll)
            return
        self.busy = False
        self.export_button.configure(state="normal")
        self.inspect_button.configure(state="normal")
        self.run_button.configure(state="normal")
        if not success:
            self.message.set("Job could not be completed: " + payload)
            return
        action, value = payload
        if action == "prepared":
            self.job_directory = value
            self.message.set("Job prepared. Run it in SALOME, then inspect its exports here.")
            self.show_instructions(f"Job folder\n{value}\n\nIn a SALOME-configured terminal, open that folder and run:\n"
                                   "salome shell -- python mesh_job.py\n\n"
                                   "Or use SALOME → File → Load Script → mesh_job.py. Keep the complete job folder together.")
        else:
            directory, result = value
            self.job_directory = Path(directory)
            status = result["status"]
            if status == "exports_verified":
                self.show_result(directory, result)
            else:
                self.message.set("Job prepared; no result yet." if status == "prepared" else "SALOME failed: " + result["reason"])

    def show_instructions(self, text):
        self.instructions.configure(state="normal")
        self.instructions.delete("1.0", "end")
        self.instructions.insert("1.0", text)
        self.instructions.configure(state="disabled")

    def destroyed(self, event):
        if event.widget is self:
            if self.process is not None:
                self.process.terminate()
                release_after_close(self.winfo_toplevel(), self.host, self.process)
            self.host._salome_runtime_draft = {key: value.get() for key, value in self.runtime_values.items()}
            self.host._salome_draft = {key: value.get() for key, value in self.values.items()}
            if self.timer is not None:
                self.after_cancel(self.timer)
                self.timer = None

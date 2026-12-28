"""Explicit 2D calibration to external 3D product-case workspace."""
from __future__ import annotations

import json
import os
from pathlib import Path
import queue
from collections import deque
import subprocess
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
from tkinter.scrolledtext import ScrolledText
from datetime import datetime
import uuid

from .cfd_run import build_su2_command, openmp_thread_count
from .cfd_execution_ui import OpenMPControls
from .cfd_time import TIME_DEFAULTS
from .cfd_time_ui import TimeControls
from .cfd_run_stop import (AccuracyRun, RunStopOptions, RunStopResult, RunProgress,
                           stopping_from_config, watch_runtime, native_iteration_limit)
from .cfd_transfer import (TARGET_KEYS, build_3d_case, inspect_3d_mesh,
                           profile_from_study, read_profile, write_3d_case)


def _stop_solver(process):
    from whisper.legacy_owned_run import CapsuleTask
    if isinstance(process,CapsuleTask):
        process.cancel();return
    if isinstance(process, AccuracyRun):
        process.terminate()
        return
    from .cfd_study_run import stop_process_tree
    stop_process_tree(process)


def _capture_solver_output(process, log_path, events, *, forward_output=True):
    tail = deque(maxlen=160)
    try:
        with log_path.open("w", encoding="utf-8") as log:
            for line in process.stdout:
                tail.append(line)
                log.write(line)
                log.flush()
                if forward_output:
                    events.put(line)
    except (OSError, ValueError) as exc:
        events.put(f"\nSolver output capture failed: {exc}. Stopping the process tree.\n")
        _stop_solver(process)
    finally:
        code = process.wait()
        result = getattr(process, "whisper_stop_result", None)
        if not isinstance(result, RunStopResult):
            result = native_iteration_limit(code, tail)
        events.put(result if isinstance(result, RunStopResult) else code)


class TransferFrame(ttk.Frame):
    manifest_name = "transfer.json"
    def __init__(self, parent, host):
        super().__init__(parent, padding=10)
        self.host = host
        self.profile = None
        self.prepared = None
        self.config_path = None
        self.process = None
        self.events = queue.Queue()
        self.message = tk.StringVar(value="Load a successful 2D study report or saved calibration profile.")
        from .workspace_paths import path_field
        self.mesh = path_field(host, "case_mesh", self)
        self.output = path_field(host, "case_output", self)
        self.walls = tk.StringVar()
        self.farfield = tk.StringVar()
        self.symmetry = tk.StringVar()
        self.reason = tk.StringVar()
        self.reuse = tk.BooleanVar(value=False)
        self.carry = tk.BooleanVar(value=False)
        self.wall_mode = tk.StringVar(value="adiabatic")
        self.wall_temperature = tk.StringVar()
        self.iterations = tk.StringVar(value="1000")
        self.target = {key: tk.StringVar() for key in TARGET_KEYS}
        self.turbulence = {}
        toolbar = ttk.Frame(self)
        toolbar.pack(fill="x")
        ttk.Button(toolbar, text="Load 2D study report", command=self.load_report).pack(side="left")
        ttk.Button(toolbar, text="Load profile", command=self.load_profile).pack(side="left", padx=5)
        ttk.Button(toolbar, text="Save profile", command=self.save_profile).pack(side="left")
        ttk.Label(self, textvariable=self.message, wraplength=950).pack(fill="x", pady=6)
        ttk.Label(self, text="Prepare a 3D product case using a separate, externally generated ASCII SU2 mesh. A 2D fit does not validate 3D predictions.", wraplength=950).pack(fill="x")
        area = ttk.Frame(self)
        area.pack(fill="both", expand=True, pady=6)
        canvas = tk.Canvas(area, highlightthickness=0)
        scroll = ttk.Scrollbar(area, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        form = ttk.Frame(canvas, padding=4)
        window = canvas.create_window((0, 0), window=form, anchor="nw")
        form.bind("<Configure>", lambda event: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda event: canvas.itemconfigure(window, width=event.width))
        self.form = form
        self.row = 0
        self._field("3D mesh (.su2)", self.mesh, self.choose_mesh)
        self._field("New case parent folder", self.output, self.choose_output)
        self._field("Wall markers (comma separated)", self.walls)
        self._field("Farfield markers", self.farfield)
        self._field("Symmetry markers (optional)", self.symmetry)
        labels = {"MACH_NUMBER": "Mach", "AOA": "Angle of attack (deg)", "SIDESLIP_ANGLE": "Sideslip (deg)",
                  "FREESTREAM_TEMPERATURE": "Freestream temperature (K)", "REYNOLDS_NUMBER": "Reynolds number",
                  "REYNOLDS_LENGTH": "Reynolds length (m)", "REF_AREA": "3D force reference area (m²)",
                  "REF_LENGTH": "3D moment reference length (m)"}
        for key, variable in self.target.items():
            self._field(labels.get(key, key.replace("REF_ORIGIN_MOMENT_", "Moment origin ") + " (m)"), variable)
        ttk.Label(form, text="SI mesh coordinates required. Reynolds initialization determines density/pressure; confirm target coordinate axes and reference-area convention.", wraplength=850).grid(row=self.row, column=0, columnspan=3, sticky="w", pady=6)
        self.row += 1
        ttk.Combobox(form, textvariable=self.wall_mode, values=("adiabatic", "isothermal"), state="readonly").grid(row=self.row, column=1, sticky="ew")
        ttk.Label(form, text="Target wall condition").grid(row=self.row, column=0, sticky="w")
        self.row += 1
        self._field("Wall temperature (K, isothermal only)", self.wall_temperature)
        ttk.Checkbutton(form, text="Reuse fitted turbulence inputs (explicit inflow assumption)", variable=self.reuse, command=self._policy).grid(row=self.row, column=0, columnspan=3, sticky="w")
        self.row += 1
        self.parameter_frame = ttk.Frame(form)
        self.parameter_frame.grid(row=self.row, column=0, columnspan=3, sticky="ew")
        self.row += 1
        ttk.Checkbutton(form, text="Carry source numerical methods as starting settings", variable=self.carry).grid(row=self.row, column=0, columnspan=3, sticky="w")
        self.row += 1
        self._field("Geometry / inflow / transition rationale", self.reason)
        self._field("Iteration budget", self.iterations)
        self.time_values = {key: tk.StringVar(master=self, value=value) for key, value in TIME_DEFAULTS.items()}
        self.time_values.update(SOLVER=tk.StringVar(master=self, value="RANS"), TIME_DISCRE_FLOW=tk.StringVar(master=self, value="EULER_IMPLICIT"))
        self.time_controls = TimeControls(form, self.time_values)
        self.time_controls.grid(row=self.row, column=0, columnspan=3, sticky="ew", pady=8)
        self.row += 1
        ttk.Label(form, text="Numerical overrides (JSON object; allowed numerical keys only)").grid(row=self.row, column=0, columnspan=3, sticky="w")
        self.row += 1
        self.overrides = ScrolledText(form, height=3)
        self.overrides.grid(row=self.row, column=0, columnspan=3, sticky="ew")
        self.overrides.insert("1.0", "{}")
        self.row += 1
        self._field("SU2 executable", host.run_su2_executable, lambda: host._choose_executable(host.run_su2_executable))
        self._field("MPI executable (MPI mode)", host.run_mpi_executable, lambda: host._choose_executable(host.run_mpi_executable))
        ttk.Label(form, text="Execution mode").grid(row=self.row, column=0, sticky="w")
        ttk.Combobox(form, textvariable=host.run_execution_mode, values=("serial", "MPI"), state="readonly").grid(row=self.row, column=1, sticky="ew")
        self.row += 1
        self._field("MPI processes", host.run_processes)
        self.openmp_controls = OpenMPControls(form, host.run_openmp_enabled, host.run_threads)
        self.openmp_controls.grid(row=self.row, column=0, columnspan=3, sticky="ew", pady=6)
        self.row += 1
        form.columnconfigure(1, weight=1)
        actions = ttk.Frame(self)
        actions.pack(fill="x")
        ttk.Button(actions, text="Review 3D case", command=self.review).pack(side="left")
        ttk.Button(actions, text="Save new 3D case", command=self.save_case).pack(side="left", padx=5)
        ttk.Button(actions, text="Run saved 3D case", command=self.run_case).pack(side="left")
        ttk.Button(actions, text="Cancel", command=self.cancel).pack(side="left", padx=5)
        ttk.Button(actions, text="View results", command=self.view_results).pack(side="left")
        ttk.Button(actions,text="Finalize capsule evidence",command=self.finalize_capsule).pack(side="left",padx=5)
        self.console = ScrolledText(self, height=7)
        self.console.pack(fill="x", pady=5)
        self.bind("<Destroy>", self._destroy)

    def _field(self, label, variable, browse=None):
        ttk.Label(self.form, text=label).grid(row=self.row, column=0, sticky="w", pady=3)
        ttk.Entry(self.form, textvariable=variable).grid(row=self.row, column=1, sticky="ew", padx=5)
        if browse:
            ttk.Button(self.form, text="Browse", command=browse).grid(row=self.row, column=2)
        self.row += 1

    def _error(self, error):
        messagebox.showerror("3D case transfer", str(error), parent=self)

    def set_profile(self, profile):
        self.profile = profile
        self.prepared = None
        for child in self.parameter_frame.winfo_children():
            child.destroy()
        self.turbulence = {}
        self.parameter_entries = []
        for row, (key, value) in enumerate(profile["turbulence"].items()):
            ttk.Label(self.parameter_frame, text=f"{key} (source: {value:g})").grid(row=row, column=0, sticky="w")
            variable = tk.StringVar()  # Target overrides must be deliberate.
            entry = ttk.Entry(self.parameter_frame, textvariable=variable)
            entry.grid(row=row, column=1, sticky="ew", padx=5)
            self.parameter_entries.append(entry)
            self.turbulence[key] = variable
        self._policy()
        self.message.set(f"Source: {profile['source']['status']} | {profile['model']['KIND_TURB_MODEL']} | 3D remains unvalidated")
        self.console.delete("1.0", "end")
        self.console.insert("end", json.dumps(profile, indent=2) + "\n")

    def _policy(self):
        for entry in getattr(self, "parameter_entries", []):
            entry.configure(state="disabled" if self.reuse.get() else "normal")

    def load_report(self):
        path = filedialog.askopenfilename(parent=self, title="Choose retained 2D report.json", filetypes=(("JSON", "*.json"),))
        if path:
            try:
                self.set_profile(profile_from_study(Path(path)))
            except (ValueError, OSError, KeyError, TypeError) as exc:
                self._error(exc)

    def load_profile(self):
        path = filedialog.askopenfilename(parent=self, filetypes=(("Calibration profile", "*.json"),))
        if path:
            try:
                self.set_profile(read_profile(Path(path)))
            except (ValueError, OSError, KeyError, TypeError) as exc:
                self._error(exc)

    def save_profile(self):
        if self.profile is None:
            self._error("Load a successful 2D calibration first.")
            return
        path = filedialog.asksaveasfilename(parent=self, defaultextension=".json", initialfile="calibration_profile.json")
        if path:
            try:
                with Path(path).open("x", encoding="utf-8") as stream:
                    stream.write(json.dumps(self.profile, indent=2, allow_nan=False) + "\n")
            except (OSError, ValueError) as exc:
                self._error(exc)

    def choose_mesh(self):
        path = filedialog.askopenfilename(parent=self, filetypes=(("SU2 mesh", "*.su2"),))
        if path:
            try:
                topology = inspect_3d_mesh(Path(path))
                self.mesh.set(path)
                self.message.set("3D mesh markers: " + ", ".join(topology["markers"]))
            except (ValueError, OSError) as exc:
                self._error(exc)

    def choose_output(self):
        path = filedialog.askdirectory(parent=self)
        if path:
            self.output.set(path)

    def review(self):
        self.prepared = None
        try:
            if self.profile is None:
                raise ValueError("Load a successful 2D calibration first.")
            names = lambda variable: [name.strip() for name in variable.get().split(",") if name.strip()]
            overrides = json.loads(self.overrides.get("1.0", "end"))
            if not isinstance(overrides, dict):
                raise ValueError("Numerical overrides must be a JSON object.")
            overrides = {key: str(value) for key, value in overrides.items()}
            self.prepared = build_3d_case(self.profile, Path(self.mesh.get()),
                {key: variable.get() for key, variable in self.target.items()},
                walls=names(self.walls), farfield=names(self.farfield), symmetry=names(self.symmetry),
                turbulence=None if self.reuse.get() else {key: variable.get() for key, variable in self.turbulence.items()},
                reuse_reason=self.reason.get(), carry_numerics=self.carry.get(), numerical_overrides=overrides,
                wall_temperature=None if self.wall_mode.get() == "adiabatic" else self.wall_temperature.get(),
                iterations=int(self.iterations.get()), time_inputs={key: self.time_values[key].get() for key in TIME_DEFAULTS})
            config, audit = self.prepared
            self.console.delete("1.0", "end")
            from .cfd_resources import review_text
            self.console.insert("end", review_text(audit, config))
            self.message.set("Case reviewed; inspect configuration and warnings below. No files written or solver run.")
            return True
        except (ValueError, OSError, KeyError, TypeError) as exc:
            self._error(exc)
            return False

    def save_case(self):
        if self.process is not None:
            self._error("Stop the running 3D case first.")
            return
        if not self.review():
            return
        try:
            parent = Path(self.output.get())
            if not self.output.get().strip() or not parent.is_dir():
                raise ValueError("Choose an existing case parent folder.")
            directory = parent / ("product_3d_" + datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6])
            self.config_path = write_3d_case(directory, Path(self.mesh.get()), *self.prepared)
            self.message.set(f"Saved {self.config_path}; Run uses this saved snapshot, including after form edits.")
        except (ValueError, OSError, KeyError) as exc:
            self._error(exc)

    def run_case(self):
        if os.name == 'nt':
            self._run_owned_case();return
        try:
            if self.host._optimization_running() or self.host.run_process is not None:
                raise ValueError("Stop the current study or manual run first.")
            if self.config_path is None:
                raise ValueError("Review and save a new 3D case first.")
            from .cfd_transfer import digest
            audit = json.loads((self.config_path.parent / getattr(self, "manifest_name", "transfer.json")).read_text(encoding="utf-8"))
            if digest(self.config_path) != audit["config_sha256"] or digest(self.config_path.parent / "mesh.su2") != audit["mesh"]["sha256"]:
                raise ValueError("Saved case changed since preparation. Review and save a new case before running.")
            stop_options = None
            if hasattr(self, "stop_values"):
                from .cfd_run import parse_config
                text = self.config_path.read_text(encoding="utf-8-sig")
                stop_options = RunStopOptions.from_values(stopping_from_config(text), parse_config(text))
                if hasattr(self, "run_iterations"):
                    self.run_iterations.start(self.config_path, parse_config(text), accuracy=stop_options.acceptance is not None)
                if stop_options.acceptance is not None:
                    su2 = self.host._resolved_executable(self.host.run_su2_executable.get())
                    mpi = self.host._resolved_executable(self.host.run_mpi_executable.get())
                    mode, processes = self.host.run_execution_mode.get(), int(self.host.run_processes.get())
                    threads = openmp_thread_count(self.host.run_openmp_enabled.get(), self.host.run_threads.get())
                    builder = lambda path: build_su2_command(path, su2, execution_mode=mode,
                        mpi_executable=mpi, processes=processes, threads=threads)
                    self.process = AccuracyRun(self.config_path, stop_options, builder, self.events.put)
                    self.host.run_process = self.process
                    self.message.set("Running saved 3D case with accuracy targets; checkpoint progress appears below.")
                    threading.Thread(target=self.process.run, daemon=True).start()
                    self._design_event('started', evidence=str(self.config_path.parent), inputs=dict(mesh_sha256=audit['mesh']['sha256']))
                    self._run_poll = self.after(100, self.poll)
                    return
            command = build_su2_command(self.config_path,
                self.host._resolved_executable(self.host.run_su2_executable.get()),
                execution_mode=self.host.run_execution_mode.get(),
                mpi_executable=self.host._resolved_executable(self.host.run_mpi_executable.get()),
                processes=int(self.host.run_processes.get()),
                threads=openmp_thread_count(self.host.run_openmp_enabled.get(), self.host.run_threads.get()))
            (self.config_path.parent / "command.json").write_text(json.dumps(command, indent=2), encoding="utf-8")
            self.process = subprocess.Popen(command, cwd=self.config_path.parent, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), start_new_session=os.name != "nt")
            self.host.run_process = self.process
            self.message.set(f"Running {self.config_path.name}; live solver output appears below.")
            self._design_event('started', evidence=str(self.config_path.parent), inputs=dict(mesh_sha256=audit['mesh']['sha256']))
            process = self.process
            log_path = self.config_path.parent / "solver.log"
            if not hasattr(self, "run_iterations"):
                self.console.insert("end", "\nRunning saved 3D case: " + str(self.config_path) + "\n")
            threading.Thread(target=_capture_solver_output,
                             args=(process, log_path, self.events),
                             kwargs={"forward_output": not hasattr(self, "run_iterations")}, daemon=True).start()
            if stop_options is not None:
                threading.Thread(target=watch_runtime, args=(process, stop_options.seconds), daemon=True).start()
            self._run_poll = self.after(100, self.poll)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            if hasattr(self, "run_iterations") and getattr(self, "process", None) is None:
                self.run_iterations.finish("Unable to start SU2: " + str(exc))
            self._error(exc)

    def _run_owned_case(self, *, automatic=None):
        from whisper.legacy_owned_run import CapsuleTask,execute_saved_case,read_saved_case
        monitor = getattr(self, 'run_iterations', None)
        def declined():
            self.message.set("Run cancelled before launch. SU2_CFD did not start.")
        try:
            if self.host._optimization_running() or self.host.run_process is not None or self.process is not None:
                raise ValueError('Stop the current study or run first.')
            if self.config_path is None:raise ValueError('Review and save a new 3D case first.')
            def selection():
                mode = self.host.run_execution_mode.get()
                # MPI count is disabled in serial mode and may retain an old
                # project/default value. It is not an input to a serial launch.
                processes = 1 if mode == 'serial' else int(self.host.run_processes.get())
                return (str(self.config_path),self.host.run_su2_executable.get(),
                    mode,processes,
                    openmp_thread_count(self.host.run_openmp_enabled.get(),self.host.run_threads.get()))
            selected=selection()
            if selected[2]!='serial' or selected[3]!=1:
                raise ValueError('This Windows 3D runner supports one process with optional OpenMP. Select serial in Case & execution > Execution; MPI is not supported.')
            from whisper.capacity import MAX_THREADS
            if not 1 <= selected[4] <= MAX_THREADS:
                raise ValueError(f'OpenMP threads must be from 1 to {MAX_THREADS}.')
            manifest_name=getattr(self,'manifest_name','transfer.json')
            from .cfd_resources import saved_memory_guidance
            raw,mesh,_,source_pins=read_saved_case(selected[0],manifest_name)
            guidance = saved_memory_guidance(raw, mesh) if automatic is None else ""
            del raw, mesh
            source_pins={str(path):pin for path,pin in source_pins.items()}
            if automatic is None and not messagebox.askyesno('Confirm saved mesh frame',
                guidance + '\n\nRun the saved snapshot in a separate owned capsule? Confirm its mesh coordinates are metres: forward -x, right +y, up +z. No transformation is performed. Numerical and physical validation remain not assessed.',parent=self):return declined()
            seconds=(automatic['timeout_seconds'] if automatic is not None else
                     simpledialog.askinteger('Owned execution budget','Maximum wall time in seconds (1-604800):',initialvalue=86400,minvalue=1,maxvalue=604800,parent=self))
            if seconds is None:return declined()
            output=(automatic['output'] if automatic is not None else
                    filedialog.asksaveasfilename(parent=self,title='Fresh capsule folder outside the saved case'))
            if not output:return declined()
            if not self.winfo_exists():return
            if selection()!=selected or self.host.run_process is not None or self.host._optimization_running():
                raise ValueError('Selection or task state changed while confirming; review and try again.')
            path,executable,mode,processes,threads=selected
            progress = monitor.begin_owned() if monitor is not None else None
            task=CapsuleTask(lambda cancel:execute_saved_case(path,output,executable=executable,
                manifest_name=manifest_name,confirmed_mesh_frame=True,
                execution_mode=mode,processes=processes,threads=threads,timeout_seconds=seconds,cancel=cancel,
                expected_source_pins=source_pins,progress=progress),self.events)
            self._capsule_directory=Path(output)
            if monitor is not None:
                self.message.set(f"SU2_CFD   ·   1 process   ·   {threads} CPU thread{'s' if threads != 1 else ''}   ·   Limit {seconds:,} s")
            else:
                self.message.set(f'Checking saved settings, then running SU2 with one process and {threads} CPU thread(s).')
            try:
                self._start_capsule_task(task)
            except RuntimeError as exc:
                if monitor is not None and self.winfo_exists():
                    monitor.finish(str(exc))
                raise
            if monitor is not None:
                self._live_task = task
                self.run_button.state(["disabled"])
            self._skyfall_execution_policy = dict(confirmed_mesh_frame=True, timeout_seconds=seconds)
            self._design_event('started', evidence=str(self._capsule_directory),
                               inputs=dict(config_path=path, source_pins=source_pins, execution=selected[1:],
                                           mesh_sha256=source_pins[str(Path(path).parent/'mesh.su2')]))
        except (ValueError,OSError,KeyError,TypeError,RuntimeError) as exc:
            if monitor is not None and self.process is None:
                self.message.set(f"SU2_CFD could not start. {exc}")
            self._error(exc)

    def _start_capsule_task(self,task):
        self.process=task;self.host.run_process=task
        try:task.start()
        except BaseException:
            if task.thread.ident is None:
                if self.process is task:self.process=None
                if self.host.run_process is task:self.host.run_process=None
            else:task.cancel()
            raise
        try:self._run_poll = self.after(100, self.poll)
        except (RuntimeError,tk.TclError):
            task.cancel()
            # A destroyed UI cannot poll; the non-daemon worker still owns cleanup
            # and retained files. Never clear a started owner's busy reference.
            raise RuntimeError('UI scheduling failed; cancellation requested and owned cleanup remains retained.')

    def poll(self):
        while True:
            try:
                value = self.events.get_nowait()
            except queue.Empty:
                break
            if isinstance(value,tuple) and len(value)==2 and value[0]=='capsule_done':
                task=value[1]
                if task.result is None or task.result.get('kind') != 'capsule_inspection':
                    self._design_event('finished', success=not task.error and (task.result or {}).get('execution') == 'completed',
                                       evidence=str(getattr(self, '_capsule_directory', '')), detail=task.error or (task.result or {}).get('execution', 'Stopped'))
                if self.host.run_process is task:self.host.run_process=None
                if self.process is task:self.process=None
                if task.error:
                    self.message.set('Owned capsule stopped/refused: '+task.error+' Retained capsule facts, if present, are not a numerical assessment.')
                elif task.result.get('kind')=='capsule_inspection':
                    self.message.set('Read-only capsule evidence. Numerical/physical validation: not assessed.')
                    self.console.delete('1.0','end');self.console.insert('end',json.dumps(task.result['report'],indent=2))
                else:
                    self._capsule_directory=Path(task.result['directory'])
                    self.message.set('Owned capsule execution: '+task.result['execution']+'. Numerical and physical validation: not assessed. Evidence: '+str(self._capsule_directory))
                if task is getattr(self, '_live_task', None):
                    self._live_task = None
                    self.run_button.state(["!disabled"])
                    outcome = self.run_iterations.finish_owned(task)
                    if not task.error:
                        self.message.set(f"{outcome} Physical validation not assessed. Run folder: {self._capsule_directory}")
                else:
                    self.console.insert('end','\n'+self.message.get()+'\n');self.console.see('end')
            elif isinstance(value, RunStopResult):
                self._design_event('finished', success=value.converged, detail=value.message)
                self.host.run_process = None
                self.process = None
                self.message.set(value.message)
                if hasattr(self, "run_iterations"):
                    self.run_iterations.finish(value.message)
                else:
                    self.console.insert("end", "\n" + value.message + "\n")
            elif isinstance(value, int):
                self._design_event('finished', success=value == 0, detail=f'SU2 exit code {value}; convergence not assessed.')
                self.host.run_process = None
                self.process = None
                self.message.set(f"SU2 exit code {value}. Execution completion does not establish convergence or 3D validation.")
                if hasattr(self, "run_iterations"):
                    self.run_iterations.finish(self.message.get())
            elif isinstance(value, RunProgress):
                if hasattr(self, "run_iterations"):
                    self.run_iterations.progress(value)
            else:
                if hasattr(self, "run_iterations"):
                    self.run_iterations.diagnostic(value)
                else:
                    self.console.insert("end", value)
                    self.console.see("end")
        if self.process is not None:
            self._run_poll = self.after(100, self.poll)

    def _design_event(self, event, **values):
        callback = getattr(self.host, '_skyfall_analysis_event', None)
        if callback and self is getattr(self.host, 'run3d_frame', None):
            callback(event, **values)

    def cancel(self):
        if self.process is not None:
            _stop_solver(self.process)
            monitor = getattr(self, "run_iterations", None)
            if monitor is not None and monitor.updates is not None and self.winfo_exists():
                self.message.set("Cancellation requested. Waiting for SU2_CFD to stop.")
                monitor.phase("Stopping SU2_CFD")

    def finalize_capsule(self):
        from whisper.legacy_owned_run import CapsuleTask,retry_saved_capsule
        if self.host.run_process is not None or self.host._optimization_running():
            self._error('Wait for owned cleanup or the current study to finish.');return
        directory=filedialog.askdirectory(parent=self,title='Retained capsule to finalize (no solver replay)')
        if not directory:return
        if not self.winfo_exists() or self.host.run_process is not None:return
        if not messagebox.askyesno('Finalize retained evidence','Complete only missing capsule evidence from saved termination facts? This does not probe or rerun a solver, and local pins establish consistency only.',parent=self):return
        if not self.winfo_exists() or self.host.run_process is not None or self.host._optimization_running():return
        def retry(cancel):
            def checkpoint():
                if cancel.is_set():raise InterruptedError('Finalization cancelled before publication.')
            return retry_saved_capsule(directory,checkpoint=checkpoint)
        task=CapsuleTask(retry,self.events)
        self._capsule_directory=Path(directory)
        try:self._start_capsule_task(task)
        except (RuntimeError,tk.TclError) as exc:
            if self.winfo_exists():self._error(exc)

    def _show_capsule_console(self):
        # Transfer has a directly packed console, not Run3d's nested notebooks.
        self.console.see('end')

    def view_results(self):
        capsule=getattr(self,'_capsule_directory',None)
        if capsule is not None:
            if self.host.run_process is not None or self.host._optimization_running():
                self._error('Wait for owned cleanup/current work before reviewing capsule evidence.');return
            from whisper.legacy_owned_run import CapsuleTask
            from whisper.legacy_capsule import inspect_capsule
            def review(cancel):
                def checkpoint():
                    if cancel.is_set():raise InterruptedError('Evidence review cancelled.')
                return {'kind':'capsule_inspection','report':inspect_capsule(capsule,checkpoint=checkpoint)}
            task=CapsuleTask(review,self.events)
            try:
                self._show_capsule_console()
                self._start_capsule_task(task)
            except (RuntimeError,tk.TclError) as exc:
                if self.winfo_exists():self._error(exc)
            return
        if self.config_path:
            self.host.view_case_directory.set(str(self.config_path.parent))
            self.host._refresh_view_results(show_errors=True)
            self.host.notebook.select(self.host.view_tab)

    def _destroy(self, event):
        if event.widget is self:
            if getattr(self, "_run_poll", None) is not None:
                self.after_cancel(self._run_poll)
                self._run_poll = None
            self.cancel()


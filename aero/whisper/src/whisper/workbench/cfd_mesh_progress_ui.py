"""Responsive manual meshing and a bounded live console."""
from __future__ import annotations

from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

from .cfd_mesh_worker import STAGE_PREFIX, worker_command
from .cfd_mesh_drafts import mesh_drafts
from .mesh_progress import MeshProgressbar


class MeshProgressFrame(ttk.Frame):
    def __init__(self, master, host):
        super().__init__(master)
        self.host = host
        self.drafts = mesh_drafts(host, "2d")
        self.destination = self.drafts.last_save_path or Path(host.output_dir.get() or ".") / self.drafts.name
        self.process = None
        self.timer = None
        self.message = tk.StringVar(master=self, value="Generate a mesh to see progress here.")
        self.log_label = tk.StringVar(master=self)
        toolbar = ttk.Frame(self)
        toolbar.pack(fill="x", pady=(0, 8))
        ttk.Label(toolbar, textvariable=self.message, wraplength=750).pack(side="left", fill="x", expand=True)
        self.cancel_button = ttk.Button(toolbar, text="Cancel meshing", command=self.cancel, state="disabled")
        self.cancel_button.pack(side="right")
        self.bar = MeshProgressbar(self, dimension=2)
        self.bar.pack(fill="x", pady=(0, 8))
        ttk.Label(self, textvariable=self.bar.caption).pack(anchor="w")
        self.console = ScrolledText(self, wrap="none", height=14, state="disabled")
        self.console.pack(fill="both", expand=True, pady=6)
        ttk.Label(self, textvariable=self.log_label, wraplength=900).pack(anchor="w")
        self.bind("<Destroy>", self._destroy, add="+")
        self.refresh_buttons()
        if self.drafts.path is not None:
            self.message.set("Saved mesh ready to load into Run." if self.drafts.saved_path else
                             "Temporary mesh ready. Preview it, then choose Save mesh to keep it.")
            if self.drafts.owner is not None:
                self.log_label.set(f"Full log: {Path(self.drafts.owner.name) / 'mesher.log'}")

    def refresh_buttons(self):
        busy = self.process is not None
        self.host.save_mesh_button.configure(state="normal" if self.drafts.path and not busy else "disabled")
        self.host.load_mesh_button.configure(state="normal" if self.drafts.saved_path and not busy else "disabled")
        self.host.preview_mesh_button.configure(state="normal" if self.drafts.path and not busy else "disabled")

    def save_mesh(self):
        try:
            if self.host.run_process is not None or self.host._optimization_running() or self.host.session_busy:
                raise ValueError("Wait for the current mesher, solver, study or session operation to finish first.")
            if self.drafts.path is None:
                raise ValueError("Generate a successful mesh before saving it.")
            suggested = self.drafts.last_save_path or self.destination
            options = dict(parent=self.host.toplevel, title="Save mesh", defaultextension=".su2",
                           filetypes=(("SU2 mesh", "*.su2"),), initialfile=suggested.name)
            if suggested.parent.is_dir():
                options["initialdir"] = str(suggested.parent)
            selected = filedialog.asksaveasfilename(**options)
            if not selected:
                return
            path = self.drafts.save(Path(selected))
            self.destination = path
            self.host.output_dir.set(str(path.parent))
            self.host._mesh2d_last_path = str(path)
            if not self.host.run_mesh_path.get().strip() and not self.host.run_config_path.get().strip():
                self._handoff(path)
                self.finish(f"Mesh saved and filled in Cases & studies. {path}")
            else:
                self.finish(f"Mesh saved. Use Load saved mesh to replace the current Run mesh. {path}")
        except (OSError, ValueError) as exc:
            messagebox.showerror("Unable to save mesh", str(exc), parent=self.host.toplevel)
        finally:
            self.refresh_buttons()

    def _handoff(self, path):
        self.host.run_mesh_path.set(str(path))
        self.host.run_airfoil_marker.set(self.drafts.settings.airfoil_marker)
        self.host.run_farfield_marker.set(self.drafts.settings.farfield_marker)

    def load_saved(self):
        try:
            if self.host.run_process is not None or self.host._optimization_running() or self.host.session_busy:
                raise ValueError("Wait for the current mesher, solver, study or session operation to finish first.")
            path = self.drafts.saved()
            self._handoff(path)
            self.host.notebook.select(self.host.run_tab)
            self.finish(f"Saved mesh loaded into Run: {path}")
        except (OSError, ValueError) as exc:
            messagebox.showerror("Unable to load mesh", str(exc), parent=self.host.toplevel)

    def preview_mesh(self):
        if self.drafts.path is not None and self.process is None:
            self.host._view_mesh(self.drafts.path)

    def append(self, text):
        self.bar.feed(text)
        follow = self.console.yview()[1] >= .999
        self.console.configure(state="normal")
        self.console.insert("end", text)
        # Keep the full log on disk; do not let a long job exhaust Tk memory.
        lines = int(self.console.index("end-1c").split(".")[0])
        if lines > 6000:
            self.console.delete("1.0", f"{lines - 6000}.0")
        if follow:
            self.console.see("end")
        self.console.configure(state="disabled")

    def start(self, parsed, destination: Path, settings, show_gui: bool):
        self.directory = self.drafts.begin()
        self.job_id = self.directory.name
        self.destination = destination
        self.settings = settings
        self.previous_mesh = self.host.run_mesh_path.get()
        self.cancelled = False
        self.started = time.monotonic()
        self.offset = 0
        self.event_offset = 0
        self.event_partial = ""
        self.log_error_reported = False
        self.partial = ""
        self.stage = "Starting mesher"
        request = self.directory / "request.json"
        request.write_text(json.dumps({"points": parsed.points_m, "settings": asdict(settings),
                                       "show_gui": show_gui, "job_id": self.job_id}), encoding="utf-8")
        environment = os.environ.copy()
        if not getattr(sys, "frozen", False):
            environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[1]) + os.pathsep + environment.get("PYTHONPATH", "")
        with (self.directory / "mesher.log").open("w", encoding="utf-8") as log:
            self.process = subprocess.Popen(worker_command(request), cwd=self.directory, stdout=log,
                stderr=subprocess.STDOUT, env=environment,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), start_new_session=os.name != "nt")
        self.host.run_process = self.process
        self.console.configure(state="normal")
        self.console.delete("1.0", "end")
        self.console.configure(state="disabled")
        self.append(f"Generating {destination.name} from {len(parsed.points_m)} coordinate points.\n")
        self.log_label.set(f"Full log: {self.directory / 'mesher.log'}")
        self.host.mesh_pages.select(self)
        self.host.generate_mesh_button.configure(state="disabled")
        self.cancel_button.configure(state="normal")
        self.bar.reset()
        self.refresh_buttons()
        self.message.set(self.stage)
        self.host.status.set(f"Generating {destination.name}…")
        self.timer = self.after(100, self.poll)

    def poll(self):
        self.timer = None
        if self.process is None:
            return
        # A fixed-size read bounds work per UI tick, including a backlog after
        # rapid native Gmsh output. Incomplete stage lines carry into the next tick.
        try:
            with (self.directory / "mesher.log").open(encoding="utf-8", errors="replace") as stream:
                stream.seek(self.offset)
                addition = stream.read(65536)
                self.offset = stream.tell()
        except OSError as exc:
            addition = ""
            if not getattr(self, "log_error_reported", False):
                self.append(f"\nUnable to read live log: {exc}\n")
                self.log_error_reported = True
        if addition:
            self.append(addition)
            lines = (self.partial + addition).split("\n")
            self.partial = lines.pop()
            for line in lines:
                if line.startswith(STAGE_PREFIX):
                    self.stage = line[len(STAGE_PREFIX):].strip()
        event_file = self.directory / "events.jsonl"
        try:
            with event_file.open(encoding="utf-8") as stream:
                stream.seek(self.event_offset)
                events = stream.read(65536)
                self.event_offset = stream.tell()
            lines = (self.event_partial + events).split("\n")
            self.event_partial = lines.pop()
            for line in lines:
                try:
                    event = json.loads(line)
                    if isinstance(event.get("stage"), str):
                        self.stage = event["stage"]
                        self.bar.stage(self.stage)
                        if event.get("silent_console"):
                            self.append(STAGE_PREFIX + self.stage + "\n")
                except (ValueError, AttributeError):
                    pass
        except OSError:
            pass
        elapsed = time.monotonic() - self.started
        self.message.set(f"{'Stopping mesher' if self.cancelled else self.stage} ({elapsed:.0f} s)")
        code = self.process.poll()
        if code is None or addition:
            self.timer = self.after(100, self.poll)
            return
        if self.host.run_process is self.process:
            self.host.run_process = None
        self.process = None
        self.host.generate_mesh_button.configure(state="normal")
        self.cancel_button.configure(state="disabled")
        self.refresh_buttons()
        if self.cancelled:
            self.finish("Meshing cancelled; previous Run mesh preserved.")
            return
        try:
            result = json.loads((self.directory / "result.json").read_text(encoding="utf-8"))
            if not isinstance(result, dict) or code != 0 or result.get("status") != "completed":
                reason = result.get("reason") if isinstance(result, dict) else None
                raise ValueError(reason or f"Mesher exited with code {code}; see the log above.")
            if result.get("job_id") != self.job_id:
                raise ValueError("Mesh result belongs to a different generation job.")
            generated = self.directory / "generated.su2"
            if not generated.is_file() or generated.stat().st_size == 0:
                raise ValueError("Mesher did not write a mesh file.")
            self.drafts.promote(generated, self.settings, self.destination.name)
            self.bar.complete()
            self.refresh_buttons()
            self.finish(f"Mesh completed in {elapsed:.1f} s. Temporary preview ready; choose Save mesh to keep it. Run selection unchanged.")
        except (OSError, ValueError, TypeError) as exc:
            self.finish(f"Mesh generation failed; previous Run mesh preserved. {exc}")

    def finish(self, text):
        self.message.set(text)
        self.host.status.set(text)
        self.append("\n" + text + "\n")

    def cancel(self):
        if self.process is not None and self.process.poll() is None:
            from .cfd_study_run import stop_process_tree
            self.cancelled = True
            stop_process_tree(self.process)
            self.message.set("Stopping mesher…")

    def _destroy(self, event):
        if event.widget is self:
            self.cancel()
            if self.timer is not None:
                self.after_cancel(self.timer)
                self.timer = None
            if self.host.run_process is self.process:
                self.host.run_process = None

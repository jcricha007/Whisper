"""Project client: captured preparation, owned jobs, review and local interchange."""
import json
import math
import queue
import threading
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from tkinter.scrolledtext import ScrolledText
from whisper.projects import create_project, run_project, review_project
from whisper.preparation import ExternalFlowRecipe
from whisper.project_bundles import export_project, import_project

class ProjectFrame(ttk.Frame):
    def __init__(self, parent, host):
        super().__init__(parent, padding=10)
        self.host, self.running = host, False
        self.active_job = None
        self.on_task_success = None
        self.cancel_event = threading.Event()
        self.events = queue.Queue()
        self.closed = False
        self._rendered_log_tail = None
        self.project = tk.StringVar(master=self)
        self._visible_folder = self.project.get()
        self._task_folder = None
        self.case = tk.StringVar(master=self)
        self.recipe = tk.StringVar(master=self)
        self.executable = host.run_su2_executable
        self.timeout = tk.StringVar(master=self, value='3600')
        self.message = tk.StringVar(master=self, value='Create a new 3D setup, import canonical JSON, or open a captured project. Inspection does not start a solver.')
        ttk.Label(self, text='Canonical projects and jobs', font=('TkDefaultFont', 14, 'bold')).pack(anchor='w')
        ttk.Label(self, textvariable=self.message, wraplength=1000).pack(fill='x', pady=6)
        form = ttk.Frame(self); form.pack(fill='x')
        for row, (label, variable, browse) in enumerate([
            ('Project folder', self.project, self.choose_project),
            ('Canonical case JSON', self.case, lambda: self.choose_file(self.case)),
            ('3D recipe JSON', self.recipe, lambda: self.choose_file(self.recipe)),
            ('SU2 executable', self.executable, lambda: self.choose_file(self.executable)),
            ('Timeout per job (seconds)', self.timeout, None)]):
            ttk.Label(form, text=label).grid(row=row, column=0, sticky='w')
            entry = ttk.Entry(form, textvariable=variable)
            entry.grid(row=row, column=1, sticky='ew', padx=6, pady=3)
            if browse:
                button = ttk.Button(form, text='Browse', command=browse)
                button.grid(row=row, column=2)
                if variable is self.project:
                    self.project_entry, self.project_browse = entry, button
        form.columnconfigure(1, weight=1)
        actions = ttk.Frame(self); actions.pack(fill='x', pady=8)
        for label, command in [('New 3D setup', self.new_setup), ('Create from JSON', self.create), ('Review history', self.review),
                               ('Run captured case', self.run), ('Cancel job', self.cancel),
                               ('Export bundle', self.export), ('Import bundle', self.unpack)]:
            ttk.Button(actions, text=label, command=command).pack(side='left', padx=3)
        self.details = ScrolledText(self, wrap='none', height=20)
        self.details.pack(fill='both', expand=True)
        self._project_trace = self.project.trace_add('write', self._project_selected)
        self.bind('<Destroy>', self.destroyed, add='+')
        self.timer = self.after(100, self.poll)

    def new_setup(self):
        from .project_setup_ui import SetupDialog
        SetupDialog(self)

    def choose_file(self, variable):
        path = filedialog.askopenfilename(parent=self)
        if path: variable.set(path)

    def _project_selected(self, *_args):
        folder = self.project.get()
        if folder == self._visible_folder:
            return
        self._visible_folder = folder
        self.details.delete('1.0', 'end')
        self._rendered_log_tail = None
        self.message.set('Project selection changed. Review the selected project for its evidence.')

    def _set_project_busy(self, value):
        self.running = value
        state = 'disabled' if value else 'normal'
        self.project_entry.configure(state=state)
        self.project_browse.configure(state=state)

    def choose_project(self):
        if self.running or self.closed:
            return
        path = filedialog.askdirectory(parent=self)
        if path and not self.running and not self.closed:
            self.project.set(path)
            self.review()

    def task(self, work, *, on_success=None):
        if self.running:
            messagebox.showinfo('Task active', 'Finish or cancel the current task first.', parent=self)
            return
        self._task_folder = self.project.get()
        self._set_project_busy(True)
        self.active_job = None
        self.on_task_success = on_success
        self.cancel_event.clear()
        self.message.set('Working on captured project evidence…')
        def worker():
            try: self.events.put(('done', work()))
            except Exception as exc: self.events.put(('error', str(exc)))
        # A live owned worker keeps Python alive until cancellation has stopped its child.
        self.worker = threading.Thread(target=worker, daemon=False)
        try:
            self.worker.start()
        except RuntimeError as exc:
            self._set_project_busy(False)
            self._task_folder = None
            self.on_task_success = None
            self.message.set('Could not start project task: ' + str(exc))

    def create(self):
        previous = self.project.get()
        destination = filedialog.asksaveasfilename(parent=self, title='New project folder (must not exist)')
        if not destination or self.closed:
            return
        case, recipe = Path(self.case.get()), Path(self.recipe.get())

        def work():
            data = ExternalFlowRecipe.model_validate_json(recipe.read_text(encoding='utf-8'))
            return create_project(case, data, Path(destination)).model_dump(mode='json')

        def select_created(_record):
            if self.project.get() == previous:
                self.project.set(destination)

        self.task(work, on_success=select_created)

    def review(self):
        path = Path(self.project.get())
        self.task(lambda: review_project(path))

    def run(self):
        if self.running or self.host.run_process is not None or self.host._optimization_running():
            messagebox.showinfo('Task active', 'Stop the current solver or study first.', parent=self); return
        try:
            timeout = float(self.timeout.get())
        except ValueError:
            timeout = math.nan
        if not math.isfinite(timeout) or timeout <= 0:
            messagebox.showerror('Project', 'Enter a finite, positive timeout in seconds.', parent=self)
            return
        path, executable = Path(self.project.get()), self.executable.get().strip() or None
        def work():
            run_project(path, executable=executable, timeout_seconds=timeout, cancel=self.cancel_event,
                        on_started=lambda directory: setattr(self, "active_job", directory))
            return review_project(path)
        self.task(work)

    def cancel(self):
        self.cancel_event.set()
        if self.running: self.message.set('Cancellation requested; waiting for the owned task to finish.')

    def export(self):
        project = self.project.get()
        if not project.strip():
            self.message.set('Choose a saved project folder before exporting a bundle.')
            return
        path = filedialog.asksaveasfilename(parent=self, defaultextension='.whisper-project')
        if not path or self.closed:
            return
        if self.project.get() != project:
            self.message.set('Project selection changed. Start the export again for the current project.')
            return
        self.task(lambda: str(export_project(Path(project), Path(path))))

    def unpack(self):
        previous = self.project.get()
        source = filedialog.askopenfilename(parent=self, filetypes=[('Whisper project', '*.whisper-project')])
        if not source: return
        destination = filedialog.asksaveasfilename(parent=self, title='New imported-project folder')
        if not destination or self.closed:
            return

        def select_imported(value):
            if self.project.get() == previous:
                self.project.set(value)

        self.task(lambda: str(import_project(Path(source), Path(destination))), on_success=select_imported)

    def poll(self):
        if self.closed: return
        try:
            while True:
                kind, value = self.events.get_nowait()
                task_folder, self._task_folder = self._task_folder, None
                self._set_project_busy(False)
                self._rendered_log_tail = None
                on_success = self.on_task_success
                self.on_task_success = None
                if task_folder != self.project.get():
                    self.details.delete('1.0', 'end')
                    self.message.set('The finished task belongs to another project. Review the selected project for its evidence.')
                    continue
                if kind == 'done' and on_success is not None:
                    on_success(value)
                self.details.delete('1.0', 'end')
                self.details.insert('end', json.dumps(value, indent=2, default=str))
                self.message.set('Evidence reviewed. Physical validation remains unassessed.' if kind == 'done' else 'Task stopped: ' + str(value))
        except queue.Empty: pass
        if (self.running and self.active_job is not None
                and self._task_folder == self.project.get()):
            log = self.active_job / 'run/stdout.log'
            try:
                with log.open('rb') as stream:
                    stream.seek(0, 2)
                    stream.seek(max(0, stream.tell() - 65536))
                    content = stream.read(65536).decode('utf-8', errors='replace')
                # Do not disturb the reader or re-layout unchanged evidence.
                if content != self._rendered_log_tail:
                    self.details.delete('1.0', 'end')
                    self.details.insert('end', content)
                    self._rendered_log_tail = content
            except OSError:
                pass
        self.timer = self.after(100, self.poll)

    def destroyed(self, event):
        if event.widget is self:
            self.closed = True
            self.cancel_event.set()
            self.project.trace_remove('write', self._project_trace)
            self.after_cancel(self.timer)

"""Desktop file client for captured benchmark qualification evidence."""
import json
from functools import partial
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import filedialog, simpledialog, ttk
from tkinter.scrolledtext import ScrolledText

from whisper.qualification.desktop import BenchmarkSession, compare_or_study
from whisper.wedge_desktop import WedgeSession
from .verify_ui import VerifyPage, actions, field, note


def _run_task(events, task_id, work):
    """Worker boundary: no Tk widgets, variables or UI callbacks cross it."""
    try:
        events.put((task_id, 'done', work()))
    except Exception as exc:
        # Never retain a traceback: it could retain arbitrary service objects.
        events.put((task_id, 'error', str(exc)))


def action_message(value):
    """Completion is not a scientific pass, including workspace import success."""
    if isinstance(value, dict) and value.get('kind') == 'native-flatplate-qualification-v1':
        return 'Plate numerical verification: '+value['numerical_verification']+'. Physical validation: not assessed.'
    if isinstance(value, dict) and value.get('kind') == 'native-onera-m6-v1':
        return 'ONERA execution: '+value['execution']+'. Numerical qualification: '+value['numerical_qualification']+'.'
    if isinstance(value, dict) and value.get('kind') == 'native-flatplate-suite-v1':
        return f"Plate suite execution {value['execution']}. Review wall, conservation, reference and grid-study results below."
    if isinstance(value, dict) and value.get('kind') == 'supersonic-wedge-run':
        return (f"Integrity verified. Execution: {value['execution']['status']}. "
                f"Analytical checks: {value['report']['status']}. Physical validation: not assessed.")
    if isinstance(value, dict) and value.get('kind') == 'supersonic-wedge-package':
        return 'Package verified. No solver run performed. Choose SU2 and Run prepared wedge to execute.'
    return 'Action completed. Inspect execution, numerical and reference states separately; physical validation unassessed.'


class QualificationFrame(ttk.Frame):
    def __init__(self, parent, host):
        super().__init__(parent, padding=12)
        self.host = host
        self.running = False
        self.closed = False
        self.cancel = threading.Event()
        self.events = queue.Queue()
        self.benchmark = tk.StringVar(master=self, value='tmr-flatplate-sa')
        self.workspace_path = None
        self.session = BenchmarkSession()
        self.wedge_session = WedgeSession()
        self.campaign_mode = tk.StringVar(master=self, value="execution")
        self.campaign_label = tk.StringVar(master=self, value="No campaign selected")
        self.task_id = 0
        self.on_success = None
        self.message = tk.StringVar(master=self, value='Capture references and exported observations before assessing a study.')
        header = ttk.Frame(self)
        header.pack(fill="x", pady=(0, 6))
        ttk.Label(header, text="Benchmarks & wall checks", font=("TkDefaultFont", 13, "bold")).pack(side="left")
        self.stop_button = ttk.Button(header, text="Stop task", command=self.stop_active, state="disabled")
        self.stop_button.pack(side="right")
        self.details_button = ttk.Button(header, text="Show details", command=self.toggle_details)
        self.details_button.pack(side="right", padx=6)
        notebook = self.benchmark_notebook = ttk.Notebook(self, style="Whisper.Verify.TNotebook")
        qualification = VerifyPage(notebook)
        native = VerifyPage(notebook)
        from .plate_ui import PlatePane
        from .wing_ui import WingPane
        from .wing_flow_ui import WingFlowPane
        from .wing_study_ui import WingStudyPane
        for pane, label in ((qualification, "References"), (native, "Wedge"),
                            (PlatePane(notebook, self), "Flat plate"), (WingPane(notebook, self), "M6 layers"),
                            (WingFlowPane(notebook, self), "M6 flow"), (WingStudyPane(notebook, self), "M6 meshes")):
            notebook.add(pane, text=label)
        self._build_references(qualification)
        self._build_wedge_controls(native)
        self.details = ScrolledText(self, wrap="word", height=7, width=1)
        self.details.insert("end", "Run or open a benchmark to inspect the recorded checks here.")
        self.activity = note(self, variable=self.message)
        self.activity.pack_configure(side="bottom")
        notebook.pack(fill="both", expand=True)
        self.bind("<Destroy>", self.destroyed, add="+")
        self.timer = self.after(100, self.poll)

    def toggle_details(self):
        # ScrolledText always packs its inner text. Visibility belongs to its wrapper.
        if self.details.frame.winfo_manager():
            self.details.pack_forget()
            self.details_button.configure(text="Show details")
        else:
            self.details.pack(side="bottom", before=self.benchmark_notebook, fill="x", pady=5)
            self.details_button.configure(text="Hide details")

    def _build_references(self, page):
        source = page.group("Reference data", 0)
        field(source, "Benchmark", self.benchmark, choices=("tmr-flatplate-sa", "tmr-onera-m6-2308"))
        actions(source, ("Reference catalog", self.catalog), ("Capture references", self.references))
        note(source, "Check streamwise coverage on the plate and root, span and tip coverage on the wing. "
             "Use y+ ≤ 1 for wall resolution or 30–300 for wall functions.")

        workspace = page.group("Workspace", 0, 1)
        self.workspace_label = tk.StringVar(master=self, value="No workspace selected")
        note(workspace, variable=self.workspace_label)
        actions(workspace, ("New workspace", self.new_workspace), ("Open workspace", self.open_workspace),
                ("Inspect", self.inspect_workspace))
        actions(workspace, ("Import capture", self.import_workspace), ("Retry import", self.retry_workspace),
                ("Recover imports", self.recover_workspace))

        runs = page.group("Runs & grid studies", 1)
        actions(runs, ("Capture exported run", self.capture), ("Review run", self.review_run))
        actions(runs, ("Run three-grid study", self.study), ("Review study", self.review_study),
                ("Evaluate pyGCS", self.evaluate))
        note(runs, "Review one export or check refinement using three grids. Keep numerical checks separate from physical validation.")

        campaigns = page.group("Campaign", 1, 1)
        field(campaigns, "Mode", self.campaign_mode, choices=("execution", "import"))
        actions(campaigns, ("Create from plan", self.create_campaign), ("Open", self.open_campaign),
                ("Inspect", self.inspect_campaign))
        actions(campaigns, ("Advance one case", self.advance_campaign), ("Retry case", self.retry_campaign),
                ("Cancel pending", self.cancel_campaign))
        note(campaigns, variable=self.campaign_label)

        comparison = page.group("Compare results", 2, span=2)
        actions(comparison, ("Compare reference", partial(self.compare, "reference")),
                ("Compare grid / domain", partial(self.compare, "campaign")),
                ("Campaign three-grid study", partial(self.compare, "three-grid")))
        page.finish()

    def _build_wedge_controls(self, page):
        self.wedge_label = tk.StringVar(master=self, value='No wedge package or run selected')
        from .workspace_paths import path_field
        self.wedge_executable = path_field(self.host, "su2", self)
        self.wedge_threads = tk.StringVar(master=self, value='2')
        self.wedge_timeout = tk.StringVar(master=self, value='900')
        self.wedge_mesh_format = tk.StringVar(master=self, value='CGNS')

        package = page.group("Mach 2 wedge · 10°", 0, span=2)
        note(package, "One inviscid grid checks the shock against the analytical solution. "
             "This benchmark does not validate an aircraft or a viscous solution.")
        actions(package, ("Prepare from CGNS mesh", self.prepare_wedge), ("Open package", self.open_wedge_package),
                ("Inspect package", self.inspect_wedge_package))
        note(package, variable=self.wedge_label)
        run = page.group("SU2 execution", 1)
        field(run, "SU2 8.5.0", self.wedge_executable, browse=self.select_wedge_solver)
        field(run, "Threads", self.wedge_threads, choices=("1", "2"))
        field(run, "Timeout (s, ≤ 900)", self.wedge_timeout)
        field(run, "Mesh format", self.wedge_mesh_format, choices=("CGNS", "SU2"))
        actions(run, ("Run prepared wedge", self.run_wedge))
        note(run, "If CGNS fails to start on Windows, choose SU2 to use the verified ASCII transcription. "
             "This requires VTK. Each run creates a new output folder.")
        review = page.group("Saved run", 1, 1)
        actions(review, ("Open sealed run", self.open_wedge_run), ("Reinspect run", self.inspect_wedge_run))
        note(review, "To add a sealed package or run to a workspace, choose References → Import capture.")
        page.finish()

    def _workspace_selected(self, path, _result):
        self.workspace_path = path
        self.workspace_label.set(str(path))

    def _wedge_selected(self, result=None):
        self.wedge_label.set(f'Package: {self.wedge_session.package_path or "none"}\n'
                             f'Run: {self.wedge_session.run_path or "none"}')

    def prepare_wedge(self):
        if self.running or self.closed:return
        mesh = filedialog.askopenfilename(parent=self, title='Pinned official wedge CGNS mesh', filetypes=[('CGNS mesh','*.cgns')])
        if not mesh:return
        output = self.output('Prepare wedge package')
        if output:self.task(partial(self.wedge_session.prepare, mesh, output), self._wedge_selected)

    def open_wedge_package(self):
        self._open_wedge('package')

    def open_wedge_run(self):
        self._open_wedge('run')

    def _open_wedge(self, kind):
        if self.running or self.closed:return
        root = filedialog.askdirectory(parent=self, title='Sealed wedge '+kind)
        service = self.wedge_session.open_package if kind == 'package' else self.wedge_session.open_run
        if root:self.task(partial(service, root), self._wedge_selected)

    def inspect_wedge_package(self):
        self.task(self.wedge_session.inspect_package)

    def inspect_wedge_run(self):
        self.task(self.wedge_session.inspect_run)

    def select_wedge_solver(self):
        if self.running or self.closed:return
        path = filedialog.askopenfilename(parent=self, title='Installed SU2_CFD executable')
        if path:self.wedge_executable.set(path)

    def run_wedge(self):
        if self.running or self.closed:return
        if self.wedge_session.package_path is None:
            self.message.set('Prepare or open a wedge package first.');return
        executable = self.wedge_executable.get().strip()
        if not executable:
            self.message.set('Choose an installed SU2 8.5.0 executable first.');return
        try:
            import math
            threads, timeout = int(self.wedge_threads.get()), float(self.wedge_timeout.get())
            if threads not in (1,2) or not math.isfinite(timeout) or not 0 < timeout <= 900:
                raise ValueError()
        except ValueError:
            self.message.set('Use one or two threads and a solver timeout greater than zero and at most 900 seconds.');return
        mesh_format = self.wedge_mesh_format.get()
        if mesh_format not in ('CGNS', 'SU2'):
            self.message.set('Select CGNS or SU2 as the native mesh format.');return
        output = self.output('Native wedge run')
        if output:
            self.task(partial(self.wedge_session.run, executable, output, threads=threads,
                              timeout_seconds=timeout, cancel=self.cancel, mesh_format=mesh_format), self._wedge_selected)

    def task(self, work, on_success=None):
        if self.running or self.closed:
            return
        self.running = True
        self.stop_button.state(['!disabled'])
        self.task_id += 1
        task_id = self.task_id
        self.cancel.clear()
        self.details.delete('1.0','end')
        self.message.set('Working… Previous results cleared. Stop retains partial evidence. New outputs require a fresh folder.')
        # Keep the UI callback on the UI object, never in the worker closure or
        # completion queue. Destroying a frame must not leave it owned by a worker.
        self.on_success = on_success
        self.worker = threading.Thread(target=_run_task,
                                       args=(self.events, task_id, work), daemon=False)
        self.worker.start()
        return True

    def stop_active(self):
        if self.running:
            self.cancel.set()
            self.message.set('Stop requested. Owned solver/import checks cancellation; evidence is retained. Non-cancellable comparison finishes its bounded action.')

    def output(self, title):
        return filedialog.asksaveasfilename(parent=self, title=title+' (new folder name)')

    def catalog(self):
        from whisper.qualification.catalog import catalog
        self.task(catalog)

    def references(self):
        if self.running:
            return
        name = self.benchmark.get()
        output = self.output('Capture reference data')
        if output:
            from whisper.qualification.capture import capture_benchmark
            self.task(partial(capture_benchmark, name, Path(output), cancel=self.cancel))

    def capture(self):
        self.input_action('Capture exported run', 'capture')

    def study(self):
        self.input_action('Run three-grid study', 'study')

    def input_action(self, title, action):
        if self.running:
            return
        path = filedialog.askopenfilename(parent=self, title=title+' request', filetypes=[('Request JSON', '*.json')])
        if not path:
            return
        output = self.output(title)
        if output:
            from whisper.qualification.capture import capture_run
            from whisper.qualification.study import run_study
            service = capture_run if action == 'capture' else run_study
            self.task(partial(service, Path(path), Path(output), cancel=self.cancel))

    def review_run(self):
        self.review('run')

    def review_study(self):
        self.review('study')

    def review(self, kind):
        if self.running:
            return
        path = filedialog.askdirectory(parent=self, title='Captured '+kind+' folder')
        if path:
            from whisper.qualification.review import review_run
            from whisper.qualification.study import review_study
            service = review_run if kind == 'run' else review_study
            self.task(partial(service, Path(path), cancel=self.cancel))

    def evaluate(self):
        if self.running:
            return
        output = self.output('Evaluate external pyGCS')
        if output:
            from whisper.qualification.pygcs import evaluate
            self.task(partial(evaluate, Path(output), cancel=self.cancel))

    def new_workspace(self):
        if self.running or self.closed:return
        output=self.output('Create qualification workspace')
        if output:
            from whisper.qualification.workspace import create_workspace
            path=Path(output)
            self.task(partial(create_workspace,path),partial(self._workspace_selected, path))

    def open_workspace(self):
        if self.running or self.closed:return
        path=filedialog.askdirectory(parent=self,title='Qualification workspace')
        if path:
            from whisper.qualification.workspace import workspace_status
            root=Path(path)
            self.task(partial(workspace_status,root),partial(self._workspace_selected, root))

    def inspect_workspace(self):
        if self.running or self.closed:return
        if self.workspace_path is None:
            self.message.set('Open or create a workspace first.');return
        from whisper.qualification.workspace import workspace_status
        root=self.workspace_path
        self.task(partial(workspace_status,root))

    def recover_workspace(self):
        if self.running or self.closed:return
        if self.workspace_path is None:
            self.message.set('Open or create a workspace first.');return
        from whisper.qualification.workspace import recover_workspace
        root=self.workspace_path
        self.task(partial(recover_workspace,root,cancel=self.cancel))

    def import_workspace(self):
        self._workspace_import(False)

    def retry_workspace(self):
        self._workspace_import(True)

    def _workspace_import(self,retry):
        if self.running or self.workspace_path is None:
            self.message.set('Open or create a workspace first.');return
        source=filedialog.askdirectory(parent=self,title='Sealed capture to import')
        if not source:return
        name=simpledialog.askstring('Workspace item','Lowercase item name:',parent=self)
        if not name:return
        from whisper.qualification.workspace import import_workspace_artifact,retry_workspace_artifact
        service=retry_workspace_artifact if retry else import_workspace_artifact
        root=self.workspace_path
        self.task(partial(service,root,Path(source),name,cancel=self.cancel))

    def _campaign_selected(self, result=None):
        self.campaign_label.set(f'{self.session.campaign_kind}: {self.session.campaign_path}')

    def create_campaign(self):
        if self.running or self.closed:return
        kind=self.campaign_mode.get()
        request=filedialog.askopenfilename(parent=self,title=f'{kind} campaign plan JSON',filetypes=[('JSON','*.json')])
        if not request:return
        output=self.output('New campaign')
        if output:self.task(partial(self.session.create,kind,request,output),self._campaign_selected)

    def open_campaign(self):
        if self.running or self.closed:return
        kind=self.campaign_mode.get()
        root=filedialog.askdirectory(parent=self,title=f'Open {kind} campaign')
        if root:self.task(partial(self.session.open,kind,root),self._campaign_selected)

    def inspect_campaign(self):
        self.task(self.session.inspect)

    def advance_campaign(self):
        self.task(partial(self.session.advance,cancel=self.cancel))

    def retry_campaign(self):
        if self.running or self.closed:return
        name=simpledialog.askstring('Retry campaign case','Exact failed case name:',parent=self)
        if name:self.task(partial(self.session.retry,name,cancel=self.cancel))

    def cancel_campaign(self):
        if self.running:
            self.message.set('Use Stop active task first; cancel pending cases after the task finishes.');return
        self.task(partial(self.session.cancel_pending,cancel=self.cancel))

    def compare(self, kind):
        if self.running or self.closed:return
        request=filedialog.askopenfilename(parent=self,title=f'{kind} comparison request JSON',filetypes=[('JSON','*.json')])
        if not request:return
        output=self.output(kind+' result')
        if output:self.task(partial(compare_or_study,kind,request,output))

    def poll(self):
        if self.closed:
            return
        try:
            while True:
                task_id, kind, value = self.events.get_nowait()
                if task_id != self.task_id:continue
                if kind == 'progress':
                    self.message.set(value)
                    continue
                self.running = False
                self.stop_button.state(['disabled'])
                if not self.details.frame.winfo_manager():
                    self.toggle_details()
                on_success, self.on_success = self.on_success, None
                if kind == 'done' and on_success is not None:on_success(value)
                self.details.delete('1.0', 'end')
                display = ({'case':value['case'],'run_checks':value['run_checks']}
                           if isinstance(value,dict) and value.get('kind')=='plate-profiles' else value)
                self.details.insert('end', json.dumps(display, indent=2, allow_nan=False))
                self.message.set(action_message(value) if kind == 'done' else 'Stopped: '+str(value))
        except queue.Empty:
            pass
        self.timer = self.after(100, self.poll)

    def destroyed(self, event):
        if event.widget is self and not self.closed:
            self.closed = True
            self.cancel.set()
            self.on_success = None
            self.after_cancel(self.timer)
            # Tk Variable destructors call Tcl. Release our last references now,
            # on the UI thread, rather than in a later worker-triggered GC cycle.
            for name in ('benchmark', 'campaign_mode', 'campaign_label', 'message',
                         'wedge_label', 'wedge_executable', 'wedge_threads', 'wedge_timeout', 'wedge_mesh_format'):
                setattr(self, name, None)
            # ScrolledText owns a wrapper whose master is this frame. Keeping
            # details after Tcl destruction forms a Python cycle which retains
            # the Tcl interpreter. A later service-thread GC could finalize that
            # interpreter off its owner thread (Tcl_AsyncDelete abort on Windows).
            # Break our owned widget/host backedges while still on the UI thread.
            self.details = self.details_button = self.stop_button = self.activity = self.workspace_label = None
            self.benchmark_notebook = None
            self.host = None

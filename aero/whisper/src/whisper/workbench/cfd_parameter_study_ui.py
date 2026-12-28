"""Study mode inside the shared Analyze case editor."""
from pathlib import Path
import os
import queue
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from .cfd_form_ui import ParameterRow, WrappingRow
from . import cfd_parameter_study as service


class ParameterStudyControls:
    def __init__(self, owner):
        self.owner, self.host = owner, owner.host
        self.events = queue.Queue()
        self.task = self.timer = None
        self.active_point = None
        self.study = None
        variables = self.host._run3d_variables
        def variable(key):
            if 'study_' + key not in variables:
                variables['study_' + key] = tk.StringVar(self.host.container, value=service.STUDY_DEFAULTS[key])
            return variables['study_' + key]
        self.mode = variable('mode')
        self.speed, self.alpha, self.beta = variable('speed'), variable('alpha'), variable('beta')
        self.seconds = variable('seconds')
        self.path = variable('path')
        self.root = Path(self.path.get()) if self.path.get() else None
        self.confirmed = tk.BooleanVar(owner, False)
        page = owner.parameter_pages['Case & execution']
        page.groups = [(widget, row + 1, column, span) for widget, row, column, span in page.groups]
        for widget, row, column, span in page.groups:
            widget.grid_configure(row=row)
        self.group = ttk.LabelFrame(page.form, text='Operating points', padding=10)
        self.group.columnconfigure(0, weight=1)
        page.add(self.group, 0, span=2)
        row = WrappingRow(self.group); row.pack(fill='x')
        row.add(ttk.Label(row, text='Run mode'))
        self.selector = row.add(ttk.Combobox(row, textvariable=self.mode,
            values=('Single case', 'Parameter study'), state='readonly', width=20))
        row.add(ttk.Button(row, text='Open prepared study…', command=self.open))
        self.summary = tk.StringVar(owner, 'One case uses the settings below.')
        row.add(ttk.Label(row, textvariable=self.summary), gap=15)
        self.matrix = ttk.Frame(self.group)
        self.matrix.columnconfigure(0, weight=1)
        def field(label, variable):
            return ParameterRow(self.matrix, label, variable, key='', help_button=lambda *args, **kwargs: None)
        self.speed_row = field('Mach values', self.speed)
        for index, widget in enumerate((self.speed_row,
                field('Angle of attack (deg)', self.alpha),
                field('Sideslip (deg)', self.beta),
                field('Wall time per point (s)', self.seconds))):
            widget.grid(row=index, column=0, sticky='ew')
            widget.use_inline_layout()
        hint = ttk.Label(self.matrix, text='Comma-separated values. All points share the mesh, physics, references, numerics and outputs below. '
            'Prepare freezes these settings; later edits require a new study.', wraplength=950)
        hint.grid(row=4, column=0, sticky='ew', pady=4)
        hint.bind('<Configure>', lambda e: hint.configure(wraplength=max(1, e.width)))
        self.page = ttk.Frame(owner.tabs)
        self.capture_label = tk.StringVar(owner, '')
        ttk.Label(self.page, textvariable=self.capture_label, wraplength=1000).pack(fill='x', pady=5)
        actions = WrappingRow(self.page); actions.pack(fill='x')
        self.run_button = actions.add(ttk.Button(actions, text='Run selected point', command=self.run))
        actions.add(ttk.Button(actions, text='Retry selected', command=lambda: self.run(retry=True)))
        actions.add(ttk.Button(actions, text='View point results', command=self.results))
        actions.add(ttk.Button(actions, text='Review point configuration', command=self.review))
        actions.add(ttk.Button(actions, text='Save selected case…', command=self.save_point))
        actions.add(ttk.Button(actions, text='Export study CSV…', command=self.export))
        actions.add(ttk.Button(actions, text='Plot coefficients', command=self.plot))
        ttk.Checkbutton(self.page, text='Mesh coordinates are metres: forward −x, right +y, up +z. No transform is applied.',
                        variable=self.confirmed).pack(anchor='w', pady=5)
        self.detail = tk.StringVar(owner, '')
        label = ttk.Label(self.page, textvariable=self.detail, wraplength=1000)
        label.pack(fill='x', pady=5)
        label.bind('<Configure>', lambda e: label.configure(wraplength=max(1, e.width)))
        table = ttk.Frame(self.page); table.pack(fill='both', expand=True)
        columns = ('speed', 'alpha', 'beta', 'execution', 'attempts', 'CL', 'CD', 'CMy', 'numerical')
        self.table = ttk.Treeview(table, columns=columns, show='tree headings', selectmode='browse')
        self.table.heading('#0', text='Point'); self.table.column('#0', width=120, minwidth=100)
        for key, title in zip(columns, ('Mach / speed', 'α (deg)', 'β (deg)', 'Execution', 'Attempts', 'CL (–)', 'CD (–)', 'CMy (–)', 'Convergence')):
            self.table.heading(key, text=title); self.table.column(key, width=115, minwidth=70)
        scroll = ttk.Scrollbar(table, command=self.table.yview)
        horizontal = ttk.Scrollbar(table, orient='horizontal', command=self.table.xview)
        self.table.configure(yscrollcommand=scroll.set, xscrollcommand=horizontal.set)
        horizontal.pack(side='bottom', fill='x')
        scroll.pack(side='right', fill='y'); self.table.pack(fill='both', expand=True)
        self.table.bind('<<TreeviewSelect>>', self.selected)
        self.table.bind('<Double-1>', lambda e: self.results())
        self.traces = [(var, var.trace_add('write', self.changed)) for var in
                       (self.mode, self.speed, self.alpha, self.beta, owner.inputs['SOLVER'])]
        self.changed()
        if self.root:
            self.detail.set('Previously prepared study: ' + str(self.root) + '. Use Open prepared study to verify and load it.')

    def changed(self, *_):
        active = self.mode.get() == 'Parameter study'
        entering = active and not getattr(self, '_active', False)
        self._active = active
        inc = self.owner.inputs['SOLVER'].get() == 'INC_RANS'
        # A changed solver family needs an explicit new speed list, never an old Mach list.
        family = 'INC_SPEED' if inc else 'MACH_NUMBER'
        changed_family = getattr(self, 'axis', family) != family
        self.axis = family
        if changed_family:
            self.speed.set(self.owner.inputs[family].get())
        self.speed_row.label.configure(text='Speed values (m/s)' if inc else 'Mach values')
        if active:
            self.matrix.pack(fill='x', pady=(5, 0))
            for var, key in ((self.speed, family), (self.alpha, 'AOA'), (self.beta, 'SIDESLIP_ANGLE')):
                if entering and not var.get():
                    var.set(self.owner.inputs[key].get())
            if str(self.page) not in self.owner.tabs.tabs():
                self.owner.tabs.add(self.page, text='Study points')
            try:
                count = len(service.matrix(self.owner.case_snapshot(), self.speed.get(), self.alpha.get(), self.beta.get()))
                self.summary.set(f'{count:,} point(s) · shared case settings')
            except ValueError as exc:
                self.summary.set(str(exc))
        else:
            self.matrix.pack_forget()
            self.summary.set('One case uses the settings below.')
        self.owner.run_button.configure(text='Prepare study…' if active else 'Run SU2_CFD')

    def prepare(self):
        if self.busy(): return
        try:
            snapshot = self.owner.case_snapshot()
            axes = (self.speed.get(), self.alpha.get(), self.beta.get())
            service.matrix(snapshot, *axes)
            seconds = int(self.seconds.get())
            from .cfd_run3d import validate_reference_inputs
            validate_reference_inputs(snapshot['inputs'])
            output = filedialog.asksaveasfilename(parent=self.owner, title='New parameter study folder', initialfile='parameter-study')
            if not output: return
            mesh = self.owner.mesh.get()
            self.launch(lambda cancel: dict(kind='prepared_study', root=output,
                study=service.prepare_study(mesh, snapshot, *axes, output, timeout_seconds=seconds, cancel=cancel)))
        except (ValueError, OSError, KeyError, TypeError) as exc:
            self.owner._error(exc)

    def busy(self):
        if self.host.run_process is not None or self.host._optimization_running():
            self.owner._error('Stop the current run or study first.')
            return True
        return False

    def launch(self, operation):
        from whisper.legacy_owned_run import CapsuleTask
        if self.busy(): return
        task = CapsuleTask(operation, self.events)
        self.task = self.owner.process = self.host.run_process = task
        try:
            task.start()
        except BaseException:
            self.task = self.owner.process = self.host.run_process = None
            raise
        self.owner.message.set('Working on the selected study. Cancel stops the active operation and retains run evidence.')
        self.timer = self.owner.after(100, self.poll)

    def poll(self):
        self.timer = None
        if self.task is None: return
        try: _, task = self.events.get_nowait()
        except queue.Empty:
            self.timer = self.owner.after(100, self.poll); return
        if self.host.run_process is task: self.host.run_process = None
        if self.owner.process is task: self.owner.process = None
        self.task = None
        if self.active_point is not None:
            if not task.error:
                self.owner._capsule_directory = Path(task.result['directory'])
            outcome = self.owner.run_iterations.finish_owned(task)
            self.owner.message.set(f"{self.active_point} · {outcome} Physical validation not assessed.")
            self.active_point = None
        elif task.error:
            self.owner.message.set('Study operation stopped: ' + task.error)
        elif task.result.get('kind') == 'prepared_study':
            self.root = Path(task.result['root'])
            self.path.set(str(self.root))
            self.study = task.result['study']
            self.confirmed.set(False)
            self.mode.set('Parameter study')
            self.owner.tabs.select(self.page)
            self.owner.message.set(f'Prepared {len(self.study["points"])} point(s) in {self.root}. Shared settings are captured.')
        try:
            self.refresh()
        except (ValueError, OSError, KeyError) as exc:
            self.owner.message.set('Cannot refresh retained study evidence: ' + str(exc))

    def open(self):
        if self.busy(): return
        path = filedialog.askdirectory(parent=self.owner, title='Open an Analyze parameter study',
                                      initialdir=str(self.root) if self.root else None)
        if path:
            self.launch(lambda cancel: dict(kind='prepared_study', root=path, study=service.inspect_study(path)))

    def refresh(self):
        if self.study is None: return
        inputs = self.study['snapshot']['inputs']
        time = 'transient' if inputs['TIME_DOMAIN'] == 'YES' else 'steady'
        self.capture_label.set(f'{self.root.name} · {inputs["SOLVER"]} · {time} · '
            f'{self.study["timeout_seconds"]:,} s per point · captured settings, independent of current form edits')
        selected = self.table.selection()
        self.table.delete(*self.table.get_children())
        for point in self.study['points']:
            row = service.point_summary(self.root, point)
            self.table.insert('', 'end', iid=point['name'], text=point['name'], values=(
                row.get('MACH_NUMBER', row.get('INC_SPEED')), row['AOA'], row['SIDESLIP_ANGLE'], row['execution'], row['attempts'],
                row['CL'], row['CD'], row['CMy'], 'Not assessed'))
        self.table.selection_set(selected[0] if selected else self.study['points'][0]['name'])
        self.selected()

    def point(self):
        selection = self.table.selection()
        if self.study is None or not selection:
            raise ValueError('Prepare or open a study and select a point.')
        return next(p for p in self.study['points'] if p['name'] == selection[0])

    def selected(self, *_):
        if not self.table.selection(): return
        point = self.point()
        issue = point['owned_run_issue']
        self.run_button.configure(state='disabled' if issue else 'normal')
        self.detail.set(('Prepared/exportable; current Windows runner cannot execute these settings: ' + issue) if issue else
            'Uses the captured case settings and current serial/OpenMP executable selection. One explicit point runs at a time. '
            'Execution completion does not establish convergence or physical validation.')

    def run(self, retry=False):
        if self.busy(): return
        try:
            point = self.point()
            if not self.confirmed.get():
                raise ValueError('Confirm the captured mesh coordinate frame before running.')
            if self.host.run_execution_mode.get() != 'serial':
                raise ValueError('Select serial execution. The owned study runner supports optional OpenMP, not MPI.')
            if os.name != 'nt':
                raise ValueError('In-app parameter study execution currently uses the Windows owned runner. Prepared cases remain portable.')
            from .cfd_run import openmp_thread_count
            threads = openmp_thread_count(self.host.run_openmp_enabled.get(), self.host.run_threads.get())
            executable = self.host.run_su2_executable.get()
            root, name = self.root, point['name']
            if point['owned_run_issue']:
                raise ValueError('Current Windows runner: ' + point['owned_run_issue'])
            self.owner.show_live_run()
            progress = self.owner.run_iterations.begin_owned()
            self.launch(lambda cancel: service.run_point(root, name, executable=executable,
                threads=threads, confirmed_mesh_frame=True, retry=retry, cancel=cancel, progress=progress))
            self.active_point = name
            self.owner.message.set(f"{name}   ·   SU2_CFD   ·   {threads} CPU thread{'s' if threads != 1 else ''}")
        except (ValueError, OSError, KeyError, TypeError, RuntimeError) as exc:
            if self.owner.run_iterations.updates is not None:
                self.owner.run_iterations.finish(str(exc))
            self.owner._error(exc)

    def review(self):
        try:
            point = self.point()
            service.inspect_study(self.root)
            self.owner.console.delete('1.0', 'end')
            self.owner.console.insert('end', (self.root / (point['name'] + '.cfg')).read_text(encoding='utf-8'))
            self.owner._show_capsule_console()
        except (ValueError, OSError) as exc: self.owner._error(exc)

    def save_point(self):
        if self.busy(): return
        try:
            point = self.point()
            path = filedialog.asksaveasfilename(parent=self.owner, title='New portable case folder', initialfile=point['name'])
            if path:
                service.save_point(self.root, point['name'], path)
                self.owner.message.set('Saved portable case: ' + path)
        except (ValueError, OSError) as exc: self.owner._error(exc)

    def plot(self):
        if self.busy(): return
        try:
            self.point()
            import uuid
            path = self.root / ('coefficients-' + uuid.uuid4().hex[:8] + '.csv')
            service.export_csv(self.root, path)
            self.host.notebook.select(self.host.view_tab)
            self.host.view_table_frame.load(path)
        except (ValueError, OSError) as exc: self.owner._error(exc)

    def results(self):
        if self.busy(): return
        try:
            point = self.point()
            rows = service.attempts(self.root, point['name'])
            if not rows or not (rows[-1][0] / 'capsule/native_case').is_dir():
                raise ValueError('This point has no solver output yet.')
            directory = rows[-1][0] / 'capsule/native_case'
            self.host.view_case_directory.set(str(directory))
            self.host._refresh_view_results(show_errors=True)
            self.host.notebook.select(self.host.view_tab)
        except (ValueError, OSError) as exc: self.owner._error(exc)

    def export(self):
        try:
            self.point()
            path = filedialog.asksaveasfilename(parent=self.owner, title='New study CSV', defaultextension='.csv')
            if path: service.export_csv(self.root, path)
        except (ValueError, OSError) as exc: self.owner._error(exc)

    def destroy(self):
        if self.task: self.task.cancel()
        if self.timer is not None: self.owner.after_cancel(self.timer)
        for var, token in self.traces: var.trace_remove('write', token)


def open_analysis_tool(host, page):
    """Retain analytical tools and existing captured studies without a second setup page."""
    titles = {'legacy': 'Saved supersonic studies', 'shock': 'Attached-shock reference', 'fields': 'Field diagnostics'}
    frame = getattr(host, 'supersonic_frame', None)
    if frame is not None and frame.winfo_exists():
        window = frame.winfo_toplevel()
        window.lift()
        if frame.running:
            messagebox.showinfo('Study active', 'Stop the active operation before changing tools.', parent=window)
            return
    else:
        from .supersonic_ui import SupersonicFrame
        window = tk.Toplevel(host.container)
        window.geometry('1100x750')
        frame = host.supersonic_frame = SupersonicFrame(window, host)
        frame.pack(fill='both', expand=True)
    window.title(titles[page])
    labels = [child for child in frame.winfo_children() if isinstance(child, ttk.Label)]
    labels[0].configure(text=titles[page])
    labels[1].configure(text='Analyze uses the shared case editor. Existing captured studies and reference tools remain available here.')
    tabs = frame.pages.tabs()
    keep = {'legacy': (1, 2), 'shock': (3,), 'fields': (4,)}[page]
    for index, tab in enumerate(tabs):
        frame.pages.tab(tab, state='normal' if index in keep else 'hidden')
    frame.pages.select(tabs[keep[0]])
    def close():
        if frame.running:
            messagebox.showinfo('Study active', 'Stop the active operation before closing.', parent=window)
            return
        host.supersonic_frame = None
        window.destroy()
    window.protocol('WM_DELETE_WINDOW', close)
    if page == 'legacy' and frame.study is None:
        window.after_idle(frame.open_study)

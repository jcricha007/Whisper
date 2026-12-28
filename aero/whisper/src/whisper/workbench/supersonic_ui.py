"""Supersonic study form; Tk owns presentation, canonical services own evidence."""
from functools import partial
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import ttk, filedialog

from whisper.project_setup import ProjectSetup
from whisper.supersonic import SupersonicStudy, prepare_study, inspect_study, advance_study, retry_point, export_csv


def _work(events, operation):
    try:
        events.put(('result', operation()))
    except Exception as exc:
        events.put(('error', f'{type(exc).__name__}: {exc}'))


class SupersonicFrame(ttk.Frame):
    def __init__(self, parent, host):
        super().__init__(parent, padding=14)
        self.host = host
        self.running = False
        self.events = queue.Queue()
        self.cancel = threading.Event()
        self.timer = None
        self.study = None
        self.pending_study = None
        from .workspace_paths import path_field
        self.variables = {"mesh": path_field(host, "case_mesh", self),
                          "executable": path_field(host, "su2", self)}
        self.buttons = []
        self.report = None
        self.revision = ''
        self.message = tk.StringVar(master=self, value='Prepare a captured study, then advance one bounded point at a time.')
        self.frame_confirmed = tk.BooleanVar(master=self, value=False)
        self.viscous_reviewed = tk.BooleanVar(master=self, value=False)
        ttk.Label(self, text='Supersonic suite', font=(getattr(self.host, 'ui_font', 'DejaVu Sans'), 21, 'bold')).pack(anchor='w')
        ttk.Label(self, text='Steady perfect-gas SU2 studies • Mach / angle matrix • captured inputs • replayable results').pack(anchor='w', pady=(4, 10))
        ttk.Label(self, textvariable=self.message, wraplength=1000).pack(side='bottom', fill='x', pady=8)
        self.pages = ttk.Notebook(self); self.pages.pack(fill='both', expand=True)
        setup = ttk.Frame(self.pages, padding=10)
        results = ttk.Frame(self.pages, padding=10)
        scope = ttk.Frame(self.pages, padding=14)
        shock = ttk.Frame(self.pages, padding=14)
        self.pages.add(setup, text='1  Configure'); self.pages.add(results, text='2  Execute & review'); self.pages.add(scope, text='Capabilities & qualification')
        self.pages.add(shock, text='Attached-shock reference')
        from .supersonic_fields_ui import SupersonicFieldsFrame
        self.fields_page = SupersonicFieldsFrame(self.pages)
        self.pages.add(self.fields_page, text='Field diagnostics')
        self.results_page = results
        canvas = tk.Canvas(setup, highlightthickness=0, background='#f3f6fa')
        scrollbar = ttk.Scrollbar(setup, orient='vertical', command=canvas.yview)
        canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side='right', fill='y'); canvas.pack(side='left', fill='both', expand=True)
        setup_body = ttk.Frame(canvas)
        window = canvas.create_window((0, 0), window=setup_body, anchor='nw')
        setup_body.bind('<Configure>', lambda e:canvas.configure(scrollregion=canvas.bbox('all')))
        canvas.bind('<Configure>', lambda e:canvas.itemconfigure(window, width=e.width))
        self._setup_form(setup_body)
        from .cfd_form_ui import bind_parameter_scrolling
        bind_parameter_scrolling(canvas, scrollbar)
        self._results(results)
        self._shock_reference(shock)
        ttk.Label(scope, text='Available in this workspace', font=(getattr(self.host, 'ui_font', 'DejaVu Sans'), 14, 'bold')).pack(anchor='w')
        ttk.Label(scope, justify='left', wraplength=850, text='• Mach > 1 through 5, with up to 10 Mach/alpha/beta combinations per local study.\n'
            '• Euler inviscid screening; RANS SA, SA_NEG and SST with an explicitly reviewed external boundary-layer mesh.\n'
            '• Explicit pressure, temperature, viscosity and reference dimensions; Reynolds number recomputed per Mach.\n'
            '• One bounded process at a time, cancellation, retained retries, portable captured meshes/configurations and CSV export.\n\n'
            'These are workflow capabilities, not a qualified aerodynamic envelope. Calorically perfect gas and constant viscosity are assumed. '
            'Real-gas chemistry, aerothermal qualification, transition modelling and unsteady buffet are outside this suite. '
            'A successful process or converged residual history does not establish physical accuracy.').pack(anchor='w', pady=12)
        ttk.Button(scope, text='Open native Mach-2 wedge benchmark', command=self.open_wedge).pack(anchor='w', pady=4)
        ttk.Button(scope, text='Open wall checks, reference capture & three-grid studies', command=lambda:host.notebook.select(host.qualification_frame)).pack(anchor='w', pady=4)
        ttk.Label(scope, text='Before relying on airframe results: review geometry and boundary placement, shock resolution, domain size, wall resolution for RANS, '
            'iterative convergence and three systematically refined grids. pyGCS remains the external convergence-analysis component.', wraplength=850).pack(anchor='w', pady=12)
        self.mesh_trace = self.variables["mesh"].trace_add("write", self._reset_confirmation)
        self.bind('<Destroy>', self._destroy, add='+')

    def _reset_confirmation(self, *_):
        self.frame_confirmed.set(False)
        self.viscous_reviewed.set(False)

    def variable(self, key, default=''):
        if key not in self.variables:
            self.variables[key] = tk.StringVar(master=self, value=default)
        return self.variables[key]

    def field(self, parent, row, label, key, default, values=None):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky='w', padx=(0, 12), pady=3)
        variable = self.variable(key, default)
        entry = (ttk.Combobox(parent, textvariable=variable, values=values, state='readonly', width=23)
            if values else ttk.Entry(parent, textvariable=variable, width=26))
        entry.grid(row=row, column=1, sticky='ew', pady=3)
        parent.columnconfigure(1, weight=1)

    def button(self, parent, label, command):
        button = ttk.Button(parent, text=label, command=command)
        button.pack(side='left', padx=(0, 6), pady=4)
        self.buttons.append(button)
        return button

    def _setup_form(self, parent):
        meshrow = ttk.Frame(parent); meshrow.pack(fill='x')
        ttk.Label(meshrow, text='3D SU2 mesh (metres)').pack(side='left', padx=(0, 8))
        ttk.Entry(meshrow, textvariable=self.variable('mesh')).pack(side='left', fill='x', expand=True)
        self.button(meshrow, 'Browse…', self.choose_mesh)
        self.button(meshrow, 'Use Run mesh', self.use_run_mesh)
        ttk.Checkbutton(parent, text='I confirm the mesh uses metres and forward −x / right +y / up +z. No transform is applied.', variable=self.frame_confirmed).pack(anchor='w', pady=6)
        columns = ttk.Frame(parent); columns.pack(fill='x')
        left = ttk.LabelFrame(columns, text='Study matrix & physics', padding=10); left.pack(side='left', fill='both', expand=True, padx=(0, 10))
        right = ttk.LabelFrame(columns, text='Freestream & reference (SI)', padding=10); right.pack(side='left', fill='both', expand=True)
        for row, (label, key, default, values) in enumerate([
            ('Mach values', 'mach', '1.5, 2, 2.5', None), ('Angle of attack °', 'alpha', '0', None),
            ('Sideslip °', 'beta', '0', None), ('Solver', 'solver', 'EULER', ['EULER', 'RANS']),
            ('Turbulence (RANS)', 'turbulence', 'SA', ['SA', 'SA_NEG', 'SST']),
            ('Iterations / point', 'iterations', '500', None), ('CFL', 'cfl', '1', None),
            ('Timeout / point (s)', 'timeout', '300', None), ('Wall markers', 'walls', 'aircraft', None),
            ('Farfield markers', 'farfield', 'farfield', None), ('Symmetry markers', 'symmetry', '', None)]):
            self.field(left, row, label, key, default, values)
        for row, (label, key, default) in enumerate([
            ('Pressure Pa', 'pressure_pa', '101325'), ('Temperature K', 'temperature_k', '288.15'),
            ('Viscosity Pa·s', 'viscosity_pa_s', '1.7894e-5'), ('Reference area m²', 'area_m2', '0.33'),
            ('Reference length m', 'length_m', '1.5'), ('Moment centre x m', 'moment_x_m', '0'),
            ('Moment centre y m', 'moment_y_m', '0'), ('Moment centre z m', 'moment_z_m', '0'),
            ('Specific heat ratio', 'gamma', '1.4'), ('Gas constant J/(kg·K)', 'gas_constant_j_kg_k', '287.058')]):
            self.field(right, row, label, key, default)
        ttk.Checkbutton(parent, text='For RANS: I reviewed the external boundary-layer mesh and wall-resolution requirements.', variable=self.viscous_reviewed).pack(anchor='w', pady=6)
        ttk.Label(parent, text='Reference defaults are for the Vulcan preview. Review them for your mesh. Values are frozen when you prepare a study.', wraplength=950).pack(anchor='w')
        actions = ttk.Frame(parent); actions.pack(fill='x', pady=6)
        self.button(actions, 'Prepare new study…', self.prepare)
        self.button(actions, 'Load setup JSON…', self.load_setup)
        self.button(actions, 'Save setup JSON…', self.save_setup)

    def _results(self, parent):
        solver = ttk.Frame(parent); solver.pack(fill='x')
        ttk.Label(solver, text='Installed SU2_CFD executable').pack(side='left', padx=(0, 8))
        ttk.Entry(solver, textvariable=self.variable('executable')).pack(side='left', fill='x', expand=True)
        self.button(solver, 'Browse…', self.choose_solver)
        actions = ttk.Frame(parent); actions.pack(fill='x')
        self.button(actions, 'Open study…', self.open_study)
        self.button(actions, 'Inspect', self.inspect)
        self.button(actions, 'Run next point', self.advance)
        self.button(actions, 'Retry selected', self.retry)
        actions = ttk.Frame(parent); actions.pack(fill='x')
        self.button(actions, 'Export CSV…', self.export)
        self.button(actions, 'Plot coefficients', self.plot)
        ttk.Button(actions, text='Stop active run', command=self.stop).pack(side='left', padx=4)
        self.selection = tk.StringVar(master=self, value='No study selected')
        ttk.Label(parent, textvariable=self.selection, wraplength=1000).pack(anchor='w', pady=8)
        footer = self.results_footer = ttk.Frame(parent)
        footer.pack(side='bottom', fill='x')
        table = ttk.Frame(parent); table.pack(fill='both', expand=True)
        fields = ('mach', 'alpha', 'beta', 'execution', 'numerics', 'attempts', 'cl', 'cd', 'cm')
        self.table = ttk.Treeview(table, columns=fields, show='tree headings', height=10)
        self.table.heading('#0', text='Point / lifecycle'); self.table.column('#0', width=250)
        for key, label in zip(fields, ['Mach', 'α °', 'β °', 'Execution', 'Numerical checks', 'Attempts', 'CL', 'CD', 'CMy']):
            self.table.heading(key, text=label); self.table.column(key, width=95, minwidth=65, stretch=True)
        scroll = self.table_scroll = ttk.Scrollbar(table, orient='horizontal', command=self.table.xview)
        self.table.configure(xscrollcommand=scroll.set)
        scroll.pack(side='bottom', fill='x'); self.table.pack(fill='both', expand=True)
        self.table.bind('<<TreeviewSelect>>', self.show_selected)
        self.detail = tk.StringVar(master=self, value='Physical validation: not assessed. Select a point to see its retained failure message.')
        ttk.Label(footer, textvariable=self.detail, wraplength=700).pack(fill='x', pady=10)
        ttk.Label(footer, text='Each click runs one pending point. Stop preserves the attempt; retry explicitly to continue that point.\n'
            'Coefficients from failed numerical checks remain labelled for diagnosis. They are not validated performance.', wraplength=700).pack(anchor='w')

    def _shock_reference(self, parent):
        ttk.Label(parent, text='Weak attached oblique shock', font=(getattr(self.host, 'ui_font', 'DejaVu Sans'), 16, 'bold')).pack(anchor='w')
        ttk.Label(parent, text='Analytical perfect-gas reference reused by the pinned wedge benchmark. This does not run CFD.', wraplength=850).pack(anchor='w', pady=8)
        form = ttk.Frame(parent); form.pack(anchor='w')
        for row, (label, key, default) in enumerate([('Upstream Mach', 'shock_mach', '2'), ('Turning angle °', 'shock_theta', '10'), ('Specific heat ratio', 'shock_gamma', '1.4')]):
            self.field(form, row, label, key, default)
        ttk.Button(parent, text='Calculate reference', command=self.calculate_shock).pack(anchor='w', pady=12)
        self.shock_result = tk.StringVar(master=self)
        ttk.Label(parent, textvariable=self.shock_result, justify='left', wraplength=850, font=(getattr(self.host, 'ui_font', 'DejaVu Sans'), 12)).pack(anchor='w')
        ttk.Label(parent, text='Scope: weak attached, two-dimensional, inviscid, calorically perfect gas. Detached and limiting shocks are rejected.\nReference: NASA Glenn oblique-shock relations (grc.nasa.gov/WWW/BGH/oblique.html).', wraplength=850).pack(anchor='w', pady=20)
        self.calculate_shock()

    def calculate_shock(self):
        from whisper.wedge import oblique_shock
        try:
            result = oblique_shock(*(float(self.variables[key].get()) for key in ('shock_mach', 'shock_theta', 'shock_gamma')))
            self.shock_result.set('\n'.join(f'{label}: {result[key]:.6g}' for key, label in [
                ('shock_angle_deg', 'Shock angle β (°)'), ('pressure_ratio', 'Pressure p₂/p₁'),
                ('density_ratio', 'Density ρ₂/ρ₁'), ('downstream_mach', 'Downstream Mach')]))
        except ValueError as exc:
            self.shock_result.set(str(exc))

    def plot(self):
        if not self.report: return
        # Re-read and verify instead of graphing a stale cached result.
        try: report = inspect_study(self.study)
        except (ValueError, OSError) as exc: self.message.set(str(exc)); return
        usable = [p for p in report['points'] if p['status'] == 'passed']
        if not usable:
            self.message.set('No points passed numerical checks. Inspect failures before plotting performance.'); return
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
        window = tk.Toplevel(self); window.title('Supersonic study — physical validation not assessed'); window.geometry('950x580')
        figure = Figure(figsize=(9, 5), layout='constrained')
        axes = figure.subplots(1, 2)
        groups = sorted({(p['alpha_deg'], p['beta_deg']) for p in usable})
        for axis, coefficient, label in zip(axes, ('lift', 'drag'), ('CL', 'CD')):
            for alpha, beta in groups:
                points = sorted([p for p in usable if (p['alpha_deg'], p['beta_deg']) == (alpha, beta) and p['coefficients'].get(coefficient) is not None], key=lambda p:p['mach'])
                if points: axis.plot([p['mach'] for p in points], [p['coefficients'][coefficient] for p in points], 'o-', label=f'α={alpha:g}°, β={beta:g}°')
            axis.set_xlabel('Mach'); axis.set_ylabel(label); axis.grid(alpha=.2)
            if axis.lines: axis.legend()
        figure.suptitle('Numerically accepted points · physical validation not assessed')
        canvas = FigureCanvasTkAgg(figure, master=window); canvas.get_tk_widget().pack(fill='both', expand=True)
        NavigationToolbar2Tk(canvas, window); canvas.draw()
        # Keep the canvas alive until its owning window is closed.
        window.canvas = canvas
        def close_plot(event):
            if event.widget is window and window.canvas is not None:
                from .workflow_ui import dispose_canvas
                dispose_canvas(window.canvas)
                window.canvas = None
        window.bind('<Destroy>', close_plot, add='+')

    def request(self):
        get = lambda key:self.variables[key].get().strip()
        values = {key:float(get(key)) for key in ('pressure_pa','temperature_k','viscosity_pa_s','area_m2','length_m','moment_x_m','moment_y_m','moment_z_m','gamma','gas_constant_j_kg_k','cfl')}
        values.update(revision=self.revision, mesh=get('mesh'), confirmed_mesh_frame=self.frame_confirmed.get(), solver=get('solver'), turbulence=get('turbulence'), iterations=int(get('iterations')))
        for key in ('walls', 'farfield', 'symmetry'):
            values[key] = [v.strip() for v in get(key).split(',') if v.strip()]
        return SupersonicStudy(setup=ProjectSetup(**values),
            mach=[float(v.strip()) for v in get('mach').split(',')],
            alpha_deg=[float(v.strip()) for v in get('alpha').split(',')],
            beta_deg=[float(v.strip()) for v in get('beta').split(',')],
            timeout_seconds=float(get('timeout')), viscous_mesh_reviewed=self.viscous_reviewed.get())

    def choose_mesh(self):
        path = filedialog.askopenfilename(parent=self, filetypes=[('SU2 mesh', '*.su2')])
        if path: self.variables['mesh'].set(path); self.frame_confirmed.set(False)

    def use_run_mesh(self):
        frame = getattr(self.host, 'run3d_frame', None)
        if frame is None or not frame.mesh.get():
            self.message.set('Load or generate a 3D mesh in Mesh / Single case first.'); return
        self.variables['mesh'].set(frame.mesh.get()); self.frame_confirmed.set(False)
        for name in ('walls', 'farfield', 'symmetry'):
            self.variables[name].set(getattr(frame, name).get())

    def choose_solver(self):
        path = filedialog.askopenfilename(parent=self, title='Select installed SU2_CFD')
        if path: self.variables['executable'].set(path)

    def launch(self, operation):
        if self.running: return False
        if getattr(self.host, 'session_busy', False):
            self.message.set('Wait for the session operation to finish.'); return False
        if not self.host._session_loading_allowed(): return False
        for name in ('mesh3d_frame', 'run3d_frame'):
            frame = getattr(self.host, name, None)
            if frame is not None and frame.process is not None:
                self.message.set('Wait for the active mesh or solver process.'); return False
        self.running = True; self.cancel.clear()
        for button in self.buttons: button.configure(state='disabled')
        self.message.set('Working locally… inputs and retained evidence will be checked.')
        threading.Thread(target=_work, args=(self.events, operation), daemon=True).start()
        self.timer = self.after(100, self.poll)
        return True

    def poll(self):
        self.timer = None
        try: kind, value = self.events.get_nowait()
        except queue.Empty:
            self.timer = self.after(100, self.poll); return
        self.running = False
        for button in self.buttons: button.configure(state='normal')
        if kind == 'error':
            self.message.set(value); self.pending_study = None
        else:
            if self.pending_study is not None: self.study = self.pending_study; self.pending_study = None
            self.render(value)

    def render(self, report):
        self.report = report
        self.selection.set(str(self.study))
        self.table.delete(*self.table.get_children())
        for point in report['points']:
            coefficients = point['coefficients']
            fmt = lambda key: '—' if coefficients.get(key) is None else f'{coefficients[key]:.6g}'
            self.table.insert('', 'end', iid=point['name'], text=f"{point['name']} · {point['status']}", values=(
                point['mach'],point['alpha_deg'],point['beta_deg'],point['execution'],point['numerical_checks'],point['attempts'],fmt('lift'),fmt('drag'),fmt('pitching_moment')))
        self.message.set(f"Study {report['status']}. Physical validation: not assessed.")
        self.pages.select(self.results_page)

    def prepare(self):
        try:
            request = self.request()
            selected = filedialog.asksaveasfilename(parent=self, title='New study folder (must not exist)', initialfile='supersonic-study')
            if selected:
                target = Path(selected)
                if self.launch(partial(prepare_study, request, target, cancel=self.cancel)): self.pending_study = target
        except (ValueError, OSError) as exc: self.message.set(str(exc))

    def open_study(self):
        selected = filedialog.askdirectory(parent=self, title='Open captured supersonic study')
        if selected:
            target = Path(selected)
            if self.launch(partial(inspect_study, target)): self.pending_study = target

    def inspect(self):
        if self.study: self.launch(partial(inspect_study, self.study))

    def advance(self):
        executable = self.variables['executable'].get().strip()
        if not self.study or not Path(executable).is_file():
            self.message.set('Open a study and choose an installed SU2_CFD executable.'); return
        self.launch(partial(advance_study, self.study, executable=executable, cancel=self.cancel))

    def retry(self):
        selected = self.table.selection()
        if self.study and selected: self.launch(partial(retry_point, self.study, selected[0], cancel=self.cancel))

    def export(self):
        if not self.study: return
        path = filedialog.asksaveasfilename(parent=self, title='New CSV export (existing files are preserved)', defaultextension='.csv')
        if path: self.launch(partial(export_csv, self.study, Path(path)))

    def stop(self):
        if self.running: self.cancel.set(); self.message.set('Stop requested; retaining the current attempt and its evidence.')

    def show_selected(self, event=None):
        selection = self.table.selection()
        if self.report and selection:
            point = next(p for p in self.report['points'] if p['name'] == selection[0])
            self.detail.set(f"{point['name']}: {point['error'] or point['status']}. Physical validation: not assessed.")

    def open_wedge(self):
        self.host.notebook.select(self.host.qualification_frame)
        self.host.qualification_frame.benchmark_notebook.select(1)

    def save_setup(self):
        try:
            request = self.request()
            # Absolute mesh reference makes the editable setup independent of the save location.
            request.setup.mesh = str(Path(request.setup.mesh).absolute())
            path = filedialog.asksaveasfilename(parent=self, title='New setup JSON', defaultextension='.json')
            if path:
                with Path(path).open('x', encoding='utf-8') as stream: stream.write(request.model_dump_json(indent=2))
                self.message.set('Setup saved; no solver run performed.')
        except (ValueError, OSError) as exc: self.message.set(str(exc))

    def load_setup(self):
        path = filedialog.askopenfilename(parent=self, title='Supersonic setup JSON', filetypes=[('JSON', '*.json')])
        if not path: return
        try:
            request = SupersonicStudy.model_validate_json(Path(path).read_text(encoding='utf-8'))
            self.revision = request.setup.revision
            for key, value in request.setup.model_dump().items():
                if key in self.variables and key != 'mach': self.variables[key].set(', '.join(value) if isinstance(value, list) else str(value))
            self.variables['mesh'].set(str((Path(path).parent / request.setup.mesh).absolute()))
            for key, values in [('mach', request.mach), ('alpha', request.alpha_deg), ('beta', request.beta_deg)]:
                self.variables[key].set(', '.join(str(v) for v in values))
            self.variables['timeout'].set(str(request.timeout_seconds))
            self.frame_confirmed.set(request.setup.confirmed_mesh_frame); self.viscous_reviewed.set(request.viscous_mesh_reviewed)
            self.message.set('Setup loaded. Review the mesh frame, references and physics before preparing.')
        except (ValueError, OSError) as exc: self.message.set(str(exc))

    def _destroy(self, event):
        if event.widget is self:
            self.cancel.set()
            if self.timer is not None: self.after_cancel(self.timer); self.timer = None
            # Child widgets point back to this frame. Drop our references now,
            # so later service-thread GC cannot finalize an old Tcl interpreter.
            self.buttons.clear()
            self.variables["mesh"].trace_remove("write", self.mesh_trace)
            self.variables.clear()
            for name in ('message', 'frame_confirmed', 'viscous_reviewed', 'selection',
                         'detail', 'shock_result', 'pages', 'results_page', 'table',
                         'table_scroll', 'results_footer', 'fields_page', 'host'):
                setattr(self, name, None)

"""Task navigation, sample airframe and the explicitly linked STEP viewport."""
from pathlib import Path
from dataclasses import asdict
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from whisper.airframe_sample import sample_preview, find_sample_step, validate_sample_step, sample_mesh_settings


def dispose_canvas(canvas):
    """Detach embedded Matplotlib backreferences on the owning Tk thread."""
    for name in ('_idle_draw_id', '_event_loop_id'):
        timer = getattr(canvas, name, None)
        if timer is not None:
            try: canvas.get_tk_widget().after_cancel(timer)
            except tk.TclError: pass
            setattr(canvas, name, None)
    toolbar = getattr(canvas, 'toolbar', None)
    if toolbar is not None:
        toolbar.canvas = None
        # NavigationToolbar2Tk keeps widget/font/variable references after its
        # Tcl frame is destroyed. Break these owner-child cycles explicitly.
        for name in ('message', '_message_label', '_label_font'):
            if hasattr(toolbar, name): setattr(toolbar, name, None)
        getattr(toolbar, '_buttons', {}).clear()
    canvas.toolbar = None
    canvas.figure.set_canvas(None)


def style_workbench(widget):
    # A host may share this interpreter. Do not change global fonts or theme.
    import sys
    return 'Segoe UI' if sys.platform == 'win32' else 'DejaVu Sans'



class AirframeHome(ttk.Frame):
    def __init__(self, parent, host):
        super().__init__(parent, padding=16)
        self.host = host
        self._preview_task = self._preview_after = None
        self.preview = sample_preview()
        ttk.Label(self, text='Your aerodynamic workspace', font=(host.ui_font, 21, 'bold')).pack(anchor='w')
        ttk.Label(self, text='In HELIX, choose Export CFD STEP (single solid). Link that file here, then prepare a mesh and run CFD.',
                  wraplength=1000).pack(anchor='w', pady=(4, 14))
        actions = ttk.Frame(self); actions.pack(fill='x')
        for title, command in [('Link CFD STEP...', self.choose_step), ('Use Vulcan STEP + mesh preset', self.load_sample),
                ('Parameter study', lambda: open_parameter_study(host)),
                ('Benchmarks & wall checks', lambda: host.notebook.select(host.qualification_frame))]:
            ttk.Button(actions, text=title, command=command).pack(side='left', padx=(0, 8))
        self.message = tk.StringVar(master=self, value='Vulcan Rev 001 • OXCART design preview • metres • forward −x / right +y / up +z')
        ttk.Label(self, textvariable=self.message, wraplength=1000).pack(anchor='w', pady=10)
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from .view_cube import ViewCube
        from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
        self.figure = Figure(figsize=(8, 4), facecolor='#202328')
        self.axes = self.figure.add_axes((0, 0, 1, 1), projection='3d', facecolor='#202328')
        # Axes3D keeps a square projection to preserve shape. Its default patch
        # also clips geometry and mouse input to that square inside a wide canvas.
        # Use the whole canvas for clipping and interaction without stretching 3D.
        self.axes.patch.set_transform(self.figure.transFigure)
        curves = self.preview['curves']
        lines = []
        for curve in curves:
            points = curve['points_m']
            points = points + points[:1] if curve['closed'] else points
            # Equal-length segments also support Matplotlib's collection autoscaling.
            lines.extend([[a, b] for a, b in zip(points, points[1:])])
        self.axes.add_collection3d(Line3DCollection(lines, colors='#a5b3c3', linewidths=.45, alpha=.65))
        groups = [sorted([c for c in curves if c['name'].startswith('fuselage.station')], key=lambda c:c['name'])]
        for side in ('left', 'right'):
            groups.append(sorted([c for c in curves if c['name'].startswith('wing.section') and c['name'].endswith(side)], key=lambda c:int(c['name'].split('.')[2])))
        groups.append(sorted([c for c in curves if c['name'].startswith('vertical_tail.1.section')], key=lambda c:c['name']))
        polygons = []
        for group in groups:
            for first, second in zip(group, group[1:]):
                a, b = first['points_m'], second['points_m']
                if len(a) != len(b): continue
                for i in range(len(a)):
                    j = (i + 1) % len(a)
                    polygons.append([a[i], a[j], b[j], b[i]])
        self.axes.add_collection3d(Poly3DCollection(polygons, facecolors='#acbac9', edgecolors='none', alpha=.78))
        for collection in self.axes.collections:
            collection.set_clip_path(None)
            collection.set_clip_box(self.figure.bbox)
        self.axes.set_axis_off(); self.axes.view_init(elev=22, azim=-125)
        self.preview_note = tk.StringVar(master=self, value=
            'Illustrative Vulcan sample. Link a STEP to inspect your own geometry. No CFD analysis has been run.')
        ttk.Label(self, textvariable=self.preview_note, wraplength=1050).pack(anchor='w', pady=(0, 6))
        self.viewport = ttk.Frame(self)
        self.viewport.pack(fill='both', expand=True)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self.viewport)
        self.fit_view()

        widget = self.canvas.get_tk_widget()
        widget.pack(fill='both', expand=True)
        self.view_cube = ViewCube(self.viewport, self)
        self.view_cube.place(relx=1, x=-10, y=10, anchor='ne')
        self._cube_draw_id = self.canvas.mpl_connect('draw_event', self.view_cube.refresh)
        self._scroll_id = self.canvas.mpl_connect('scroll_event', self.zoom_view)
        # Local bindings keep host shortcuts and other sub-apps untouched.
        widget.bind('<Button-1>', lambda event: widget.focus_set(), add='+')
        widget.bind('<KeyPress-f>', self.view_cube.fit_view, add='+')
        widget.bind('<KeyPress-F>', self.view_cube.fit_view, add='+')
        widget.bind('<Home>', self.view_cube.reset_view, add='+')
        self.view_cube.refresh()
        self.canvas.draw_idle()
        self.bind('<Destroy>', self.destroyed, add='+')

    def destroyed(self, event):
        if event.widget is self:
            if self._preview_after is not None:
                self.after_cancel(self._preview_after)
            if self._preview_task is not None:
                self._preview_task.cancel()
            self._preview_task = self._preview_after = None
            self.canvas.mpl_disconnect(self._cube_draw_id)
            self.canvas.mpl_disconnect(self._scroll_id)
            self.view_cube.destroy()
            self.view_cube = self.viewport = None
            dispose_canvas(self.canvas)
            self.canvas = self.figure = self.axes = self.message = self.preview_note = self.host = None

    def show_step(self, path):
        """Clear old geometry immediately; accept only this selection's result."""
        from .step_preview import StepPreviewTask
        if self._preview_after is not None:
            self.after_cancel(self._preview_after)
            self._preview_after = None
        if self._preview_task is not None:
            self._preview_task.cancel()
            self._preview_task = None
        self.preview = None
        self.axes.clear()
        self.axes.set_axis_off()
        self.axes.patch.set_transform(self.figure.transFigure)
        self.canvas.draw_idle()
        self.preview_note.set('STEP geometry preview for visual inspection. Meshing and CFD remain separate actions.')
        if not path:
            self.message.set('Link a CFD STEP to see your geometry here.')
            return
        self.message.set('Loading STEP preview: ' + Path(path).name)
        try:
            task = self._preview_task = StepPreviewTask(path)
        except Exception as exc:
            self.message.set('Unable to preview STEP: ' + str(exc))
            return
        self._poll_preview(task)

    def _poll_preview(self, task):
        if self._preview_task is not task:
            return
        self._preview_after = None
        if not task.done.is_set():
            self._preview_after = self.after(75, lambda: self._poll_preview(task))
            return
        self._preview_task = None
        if task.error:
            self.message.set('Unable to preview STEP: ' + task.error)
            return
        try:
            self._display_step(task.result)
        except Exception as exc:
            self.preview = None
            self.axes.clear()
            self.axes.set_axis_off()
            self.canvas.draw_idle()
            self.message.set('Unable to display STEP: ' + str(exc))

    def _display_step(self, preview):
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
        self.preview = preview
        surface = Poly3DCollection(preview['triangles'], facecolors='#acbac9',
                                   linewidths=0, shade=True)
        self.axes.add_collection3d(surface)
        surface.set_clip_path(None)
        surface.set_clip_box(self.figure.bbox)
        self.axes.view_init(elev=22, azim=-125)
        self.fit_view()
        low, high = preview['bounds_m']['minimum'], preview['bounds_m']['maximum']
        dimensions = ' x '.join(f'{(hi-lo)*1000:,.1f}' for lo, hi in zip(low, high))
        solids = preview['solids']
        self.message.set(f"{Path(preview['source']).name} | {solids} solid(s) | Preview bounds: {dimensions} mm")

    def fit_view(self):
        """Recover the complete airframe after zoom/pan, preserving orientation."""
        if self.preview is None:
            return
        low, high = self.preview['bounds_m']['minimum'], self.preview['bounds_m']['maximum']
        padding = max(max(hi-lo for lo, hi in zip(low, high)) * .03, 1e-6)
        for axis, lo, hi in zip(('x', 'y', 'z'), low, high):
            getattr(self.axes, f'set_{axis}lim')(lo - padding, hi + padding)
        self.axes.set_box_aspect([hi - lo + 2*padding for lo, hi in zip(low, high)], zoom=1)
        self.canvas.draw_idle()

    def zoom_view(self, event):
        """Wheel zoom stays available without the Matplotlib toolbar."""
        if event.inaxes is not self.axes or not event.step:
            return
        factor = 1.15 ** (-max(-10, min(10, event.step)))
        for axis in ('x', 'y', 'z'):
            lo, hi = getattr(self.axes, f'get_{axis}lim')()
            center, half = (lo + hi) / 2, (hi - lo) * factor / 2
            getattr(self.axes, f'set_{axis}lim')(center - half, center + half)
        self.canvas.draw_idle()

    def view(self, elevation, azimuth):
        self.axes.view_init(elev=elevation, azim=azimuth, roll=0)
        self.fit_view()

    def handoff(self, path, settings=None):
        from .cfd_geometry_link import link_step
        if not link_step(self.host, path): return
        if settings is not None:
            for key, value in asdict(settings).items():
                variable = (self.host.mesh3d_frame.optimize if key == 'optimize'
                            else self.host.mesh3d_frame.settings[key])
                variable.set(value if isinstance(value, bool) else str(value))
        if settings is not None:
            notice = ('Vulcan preset loaded: body 10 mm; thin rings 1 mm; transition 50 mm; HXT. '
                      'Tetrahedra only; review mesh quality before solving. No CAD repair or RANS wall qualification.')
            self.host.mesh3d_frame.message.set(notice)

    def load_sample(self):
        try:
            path = find_sample_step()
            if path is None:
                selected = filedialog.askopenfilename(parent=self, title='Select hydrated Vulcan aircraft_cfd.step', filetypes=[('STEP', '*.step *.stp')])
                if not selected: return
                path = Path(selected)
            self.handoff(validate_sample_step(path), sample_mesh_settings())
        except (ValueError, OSError) as exc:
            messagebox.showerror('Vulcan STEP', str(exc), parent=self)

    def choose_step(self):
        selected = filedialog.askopenfilename(parent=self, title='Link CFD STEP exported from HELIX', filetypes=[('STEP', '*.step *.stp')])
        if selected:
            try:
                self.handoff(Path(selected))
            except (ValueError, OSError) as exc:
                messagebox.showerror('Geometry intake', str(exc), parent=self)


def install_navigation(host):
    """Keep Notebook identity/session compatibility while replacing crowded tabs."""
    host.supersonic_frame = None  # Legacy studies and diagnostics open on demand.
    host.home_frame = AirframeHome(host.notebook, host)
    host.notebook.add(host.home_frame, text='Airframe home')
    groups = [('START', [('Airframe & geometry', host.home_frame)]),
        ('BUILD & RUN', [('1   Mesh', host.mesh_tab), ('2   Cases & studies', host.run_tab),
            ('3   Results', host.view_tab), ('OpenFOAM / Slipstream', host.slipstream_frame)]),
        ('VERIFY & COMPARE', [('Benchmarks & wall checks', host.qualification_frame),
            ('Mesh refinement', host.mesh_study_frame), ('Mesh + flow study', host.study_frame)]),
        ('ORGANIZE', [('Projects & jobs', host.project_frame), ('Case transfer', host.transfer_frame)])]
    host.navigation_buttons = {}
    host.navigation_groups = {}
    target_groups = {}
    def expand(heading, visible):
        frame, toggle = host.navigation_groups[heading]
        if visible:
            frame.pack(fill='x', after=toggle)
        else:
            frame.pack_forget()
        toggle.configure(text=('−  ' if visible else '+  ') + heading)
    # Keep the common workflow in view; specialist pages remain one click away.
    groups[1] = ('ANALYZE', groups[1][1])
    for index, (heading, items) in enumerate(groups):
        toggle = tk.Button(host.sidebar, text=heading, bg='#141619', fg='#b8bec6', anchor='w',
                           relief='flat', bd=0, padx=12, pady=9, activebackground='#303840',
                           activeforeground='white', font=(host.ui_font, 9, 'bold'))
        toggle.pack(fill='x', pady=(10, 2))
        frame = tk.Frame(host.sidebar, bg='#141619')
        host.navigation_groups[heading] = (frame, toggle)
        toggle.configure(command=lambda h=heading: expand(h, not bool(host.navigation_groups[h][0].winfo_manager())))
        expand(heading, index < 2)
        if heading == 'ANALYZE':
            host.analysis_solver = tk.StringVar(master=frame, value='SU2')
            selector = ttk.Combobox(frame, textvariable=host.analysis_solver,
                values=('SU2', 'OpenFOAM'), state='readonly', width=15)
            selector.pack(fill='x', padx=5, pady=5)
            def change_solver(event=None):
                host.notebook.select(host.slipstream_frame if host.analysis_solver.get() == 'OpenFOAM' else host.run_tab)
            selector.bind('<<ComboboxSelected>>', change_solver)
        for label, target in items:
            button = tk.Button(frame, text=label, anchor='w', relief='flat', bd=0,
                padx=12, pady=11, highlightthickness=0, bg='#141619', fg='#f2f6fa', activebackground='#303840',
                activeforeground='white', command=lambda t=target:host.notebook.select(t))
            button.pack(fill='x', padx=5, pady=1)
            host.navigation_buttons[str(target)] = button
            target_groups[str(target)] = heading
    def selected(event=None):
        current = host.notebook.select()
        if current == str(host.slipstream_frame):host.analysis_solver.set('OpenFOAM')
        elif current in {str(host.mesh_tab), str(host.run_tab), str(host.view_tab)}:host.analysis_solver.set('SU2')
        for target in (host.mesh_tab, host.run_tab, host.view_tab, host.slipstream_frame):
            button=host.navigation_buttons[str(target)]
            visible=(target is host.slipstream_frame) == (host.analysis_solver.get() == 'OpenFOAM')
            if visible:button.pack(fill='x', padx=5, pady=1)
            else:button.pack_forget()
        if current in target_groups:
            expand(target_groups[current], True)
        for target, button in host.navigation_buttons.items():
            button.configure(bg='#414c5a' if target == current else '#141619')
    host.notebook.bind('<<NotebookTabChanged>>', selected, add='+')
    host.notebook.select(host.home_frame)
    selected()



def open_parameter_study(host):
    if host.dimension.get() != '3D':
        host.dimension.set('3D')
        host._refresh_tabs()
    frame = getattr(host, 'run3d_frame', None)
    if frame is not None and frame.winfo_exists():
        host.notebook.select(host.run_tab)
        frame.study_controls.mode.set('Parameter study')
        frame.tabs.select(frame.parameter_pages['Case & execution'])

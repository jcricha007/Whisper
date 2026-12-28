"""External near-wall evidence review and optional separate corrected mesh."""
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from .cfd_layer_review import export_review, review_native_capture, review_su2_mesh


class LayerReviewWindow(tk.Toplevel):
    def __init__(self, parent, *, plan=None):
        super().__init__(parent)
        self.title('Near-wall mesh review')
        self.geometry('1050x720')
        self.plan = plan
        self.host = getattr(parent, 'host', None) if getattr(parent, 'embedding', None) is None else None
        run = getattr(self.host, 'run3d_frame', None)
        self.walls = tk.StringVar(self, run.walls.get() if run and plan else '')
        self.depth = tk.StringVar(self, str(plan.count) if plan else '')
        self.unit = tk.StringVar(self, 'm')
        self.compare = tk.BooleanVar(self, False)
        self.report = None
        self.checked_table = None
        self.correct_button = None
        self.events = queue.Queue()
        self.poll = None
        self.cancel = threading.Event()
        self.busy = False
        self._closed = False
        self.message = tk.StringVar(self, 'Inspect an external SU2 mesh or replay a retained OpenFOAM/M6 capture.')
        actions = ttk.Frame(self, padding=8)
        actions.pack(fill='x')
        self.buttons = []
        commands = [('Review SU2 mesh…', self.choose_mesh), ('Export review…', self.export)]
        if run:
            commands.insert(0, ('Review current Run mesh', self.current))
        if not plan:
            commands.insert(-1, ('Review native capture…', self.choose_capture))
        for label, command in commands:
            button = ttk.Button(actions, text=label, command=command)
            button.pack(side='left', padx=4)
            self.buttons.append(button)
        if plan and self.host:
            self.correct_button = ttk.Button(actions, text="Save corrected mesh…", state="disabled",
                                             command=self.correct)
            self.correct_button.pack(side="left", padx=4)
        inputs = ttk.Frame(self, padding=8)
        inputs.pack(fill='x')
        ttk.Label(inputs, text='SU2 wall markers (comma separated)').pack(side='left')
        markers = ttk.Entry(inputs, textvariable=self.walls, width=26)
        markers.pack(side='left', expand=True, fill='x', padx=6)
        self.buttons.append(markers)
        ttk.Label(inputs, text='Layers').pack(side='left')
        depth = ttk.Entry(inputs, width=5, textvariable=self.depth)
        depth.pack(side='left', padx=5)
        if plan:
            depth.configure(state='readonly')
        else:
            self.buttons.append(depth)
        ttk.Label(inputs, text='Mesh units').pack(side='left')
        self.units = ttk.Combobox(inputs, textvariable=self.unit, values=('m', 'mm'), state='readonly', width=4)
        self.units.pack(side='left', padx=6)
        if plan and self.host:
            compare = ttk.Checkbutton(inputs, text='Match loaded y+', variable=self.compare)
            compare.pack(side='left')
            self.buttons.append(compare)
        hint = ('Leave markers and layers blank for inventory only. Trace prisms on triangles and '
                'hexahedra on quads. Hex depth stops at the requested count.')
        if plan:
            hint = (f'Plan snapshot · first {plan.first_mm:.6g} mm · growth {plan.growth:g} · '
                    f'total {plan.total_mm:.6g} mm · target y+ {plan.target:g}. Confirm mesh units and case.')
            self.message.set('Check the wall names, then choose the mesh to review. Run remains unchanged.')
        ttk.Label(self, text=hint, wraplength=1000, padding=6).pack(fill='x')
        ttk.Label(self, textvariable=self.message, wraplength=1000, padding=6).pack(fill='x')
        for variable in (self.walls, self.depth, self.unit, self.compare):
            variable.trace_add('write', self.invalidate)
        columns = ('check', 'status', 'action')
        self.checks = ttk.Treeview(self, columns=columns, show='headings', height=7)
        for key, title, width in [('check', 'Check', 230), ('status', 'Status', 100), ('action', 'Next action', 670)]:
            self.checks.heading(key, text=title)
            self.checks.column(key, width=width, stretch=key=='action')
        self.checks.pack(fill='both', expand=True, padx=8)
        details = ttk.Frame(self, padding=8)
        details.pack(fill='both', expand=True)
        self.detail = tk.Text(details, height=13, wrap='word', state='disabled')
        scroll = ttk.Scrollbar(details, command=self.detail.yview)
        scroll.pack(side='right', fill='y')
        self.detail.configure(yscrollcommand=scroll.set)
        self.detail.pack(side='left', fill='both', expand=True)
        self.checks.bind('<<TreeviewSelect>>', self.show_action)
        self.bind('<Destroy>', self.destroyed, add='+')

    def invalidate(self, *_):
        self.checked_table = None
        if self.correct_button:
            self.correct_button.configure(state="disabled")
        if self.report is not None:
            self.report = None
            self.checks.delete(*self.checks.get_children())
            self.set_detail('')
            self.message.set('Settings changed. Review the mesh again.')

    def current(self):
        self.start(Path(self.host.run3d_frame.mesh.get()), native=False)

    def choose_mesh(self):
        if self.busy:
            return
        path = filedialog.askopenfilename(parent=self, title='Review external SU2 mesh', filetypes=[('SU2 mesh', '*.su2')])
        if path:
            self.start(Path(path), native=False)

    def choose_capture(self):
        if self.busy:
            return
        path = filedialog.askdirectory(parent=self, title='Review sealed native M6 mesh or flow capture')
        if path:
            self.start(Path(path), native=True)

    def correct(self):
        if self.busy or self.report is None:
            return
        from .cfd_layer_remesh import preview
        current = self.host.view_table_frame.table
        if current is not self.checked_table or current is None:
            self.invalidate()
            self.message.set("Results changed. Repeat the wall comparison.")
            return
        try:
            scale = preview(self.report, self.plan)
        except ValueError as exc:
            self.message.set(str(exc))
            return
        source = Path(self.report["source"])
        if not messagebox.askokcancel("Review spacing correction",
                f"{source.name}  ·  {', '.join(self.report['coverage']['markers'])}\n"
                f"Multiply each local first height by {scale:.5g} at fixed shear. "
                f"Redistribute {self.plan.count} layers with the outer interface fixed. "
                "Growth may increase. Confirm the wall, flow and result belong together.\n\n"
                "Save a separate mesh for inspection and a new solve? Run and Results stay unchanged.",
                parent=self):
            return
        target = filedialog.asksaveasfilename(parent=self, title="New corrected SU2 mesh",
                                             initialfile=source.stem+"-corrected.su2",
                                             defaultextension=".su2", confirmoverwrite=False)
        if not target:
            return
        if self._closed:
            return
        if self.report is None or current is not self.host.view_table_frame.table:
            self.invalidate()
            self.message.set("Inputs changed. Review the mesh again.")
            return
        self.start(Path(target), native=False, correction=self.report)

    def start(self, path, *, native, correction=None):
        if self.busy:
            return
        if self.correct_button:
            self.correct_button.configure(state="disabled")
        self.checked_table = None
        self.report = None
        self.checks.delete(*self.checks.get_children())
        self.set_detail('')
        options = {}
        if correction is not None:
            options = dict(review=correction, plan=self.plan, table=self.host.view_table_frame.table)
        elif not native:
            walls = tuple(self.walls.get().replace(',', ' ').split())
            depth = self.depth.get().strip()
            if walls or depth:
                if not walls or not depth.isdecimal() or len(depth) > 3:
                    self.message.set('Enter both the exact wall names and the requested number of layers.')
                    return
                table = self.host.view_table_frame.table if self.compare.get() else None
                if self.compare.get() and table is None:
                    self.message.set('Load a solved wall table in Results or clear Match loaded y+.')
                    return
                options = dict(walls=walls, requested=int(depth), unit=self.unit.get(), plan=self.plan, table=table)
                self.checked_table = table
        self.busy = True
        self.units.configure(state='disabled')
        self.message.set('Checking and writing a separate mesh…' if correction else 'Reviewing retained evidence…')
        for button in self.buttons:
            button.configure(state='disabled')
        events, cancel = self.events, self.cancel
        def checkpoint():
            if cancel.is_set():
                raise RuntimeError('Review closed')
        def worker():
            try:
                if correction is not None:
                    from .cfd_layer_remesh import remesh
                    result = remesh(target=path, checkpoint=checkpoint, **options)
                else:
                    result = review_native_capture(path) if native else review_su2_mesh(path, checkpoint=checkpoint, **options)
            except Exception as exc:
                result = exc
            events.put(result)
        threading.Thread(target=worker, daemon=True).start()
        self.poll = self.after(75, self.receive)

    def receive(self):
        self.poll = None
        if self._closed:
            return
        try:
            result = self.events.get_nowait()
        except queue.Empty:
            self.poll = self.after(75, self.receive)
            return
        self.busy = False
        self.units.configure(state='readonly')
        for button in self.buttons:
            button.configure(state='normal')
        if isinstance(result, Exception):
            self.message.set(f'Unable to review or correct the mesh. {result}')
            return
        self.report = result
        self.message.set(f'{result["source"]}\n{result["scope"]}')
        if "correction" in result:
            self.message.set(f'Saved {result["source"]}\nCheck growth and quality, then solve again for y+. '
                             'Your active mesh and results are unchanged.')
        elif self.correct_button and self.checked_table is not None and "coverage" in result:
            from .cfd_layer_remesh import preview
            try:
                scale = preview(result, self.plan)
            except ValueError as exc:
                self.message.set(f'{result["source"]}\n{exc}')
            else:
                self.correct_button.configure(state="normal")
                self.message.set(f'{result["source"]}\nA separate corrected mesh can use {scale:.5g} × local first height. '
                                 'Verify the wall and flow before saving.')
        for item in result['checks']:
            self.checks.insert('', 'end', values=(item['title'], item['status'], item['action']))
        self.set_detail(self.summary())

    def summary(self):
        report = self.report
        lines = []
        if "correction" in report:
            info = report["correction"]
            lines.extend([f"Moved {info['moved_points']:,} points. Fixed interface at layer {info['fixed_depth']}.",
                          f"Predicted peak y+ {info['expected_peak']:.5g} at fixed shear. Solve again to measure.",
                          "Affected cell Jacobians checked. Run and Results remain unchanged.", ""])
        if 'topology' in report:
            top = report['topology']
            lines += [f'Nodes: {top["nodes"]:,}  Volume cells: {top["cells"]:,}',
                      'Cell inventory: ' + ', '.join(f'{k}: {v:,}' for k,v in report['cell_types'].items()),
                      'Boundary face counts: ' + ', '.join(f'{k}: {v:,}' for k,v in top['markers'].items())]
            if 'coverage' in report:
                lines = [*coverage_summary(report['coverage']), '', *lines]
            else:
                lines.append('Prism/hex counts are not evidence of wall-adjacent layers.')
        for region in report.get('span_regions', []):
            lines.append(f'Span {region["span_bounds"]}: layer-covered area {region["layer_area_fraction"]:.2%}; required {region["required_area_fraction"]:.2%}; {region["status"]}')
        if report.get('evidence_errors'):
            lines.append('Evidence errors: ' + str(report['evidence_errors']))
        lines += ['Numerical qualification: ' + report['numerical_qualification'],
                  'Physical validation: ' + report['physical_validation']]
        return '\n'.join(lines)

    def set_detail(self, value):
        self.detail.configure(state='normal')
        self.detail.delete('1.0', 'end')
        self.detail.insert('1.0', value)
        self.detail.configure(state='disabled')

    def show_action(self, _event=None):
        selected = self.checks.selection()
        if selected and self.report:
            self.set_detail(self.checks.item(selected[0], 'values')[2] + '\n\n' + self.summary())

    def export(self):
        if self.report is None:
            return
        target = filedialog.asksaveasfilename(parent=self, title='Export review to a new file', defaultextension='.json', initialfile='near-wall-review.json')
        if target:
            try:
                export_review(self.report, target)
                self.message.set(f'Review saved: {target}')
            except (OSError, ValueError) as exc:
                messagebox.showerror('Unable to export review', str(exc), parent=self)

    def destroyed(self, event):
        if event.widget is self and not self._closed:
            self._closed = True
            self.cancel.set()
            if self.poll is not None:
                self.after_cancel(self.poll)
                self.poll = None
            # Tcl-owned wrappers must be released on the UI thread, even when
            # Python later collects the destroyed window from a worker thread.
            self.message = None
            self.walls = self.depth = self.unit = self.compare = self.units = self.host = None
            self.buttons.clear()
            self.checks = self.detail = self.correct_button = self.checked_table = None


def coverage_summary(coverage):
    solved = coverage.get("solved")
    for marker, row in coverage["markers"].items():
        yield (f"{marker}   ·   {row['faces']:,} faces   ·   {row['area_m2']:.6g} m²   ·   "
               f"{row['requested_area']:.3%} of area reaches {coverage['requested_layers']} layers "
               f"({row['requested_faces']:,} faces)")
        yield (f"Connected columns {row['covered_area']:.3%}   ·   missing {row['missing_area']:.3%}   ·   "
               f"short {row['short_area']:.3%}   ·   unassessed {row['unsupported_area']:.3%}")
        if row.get("hex_faces"):
            yield (f"{row['hex_faces']:,} quad faces enter hex columns ({row['hex_area']:.3%} of area). "
                   "Depth stops at the requested count. Confirm the physical layer extent.")
        if row["depth"]:
            yield "Column depth by area   ·   " + "   ·   ".join(
                f"{r['layers']} layers {r['area']:.3%}" for r in row["depth"])
        if 'example_gap' in row:
            sample = row['example_gap']
            xyz = ', '.join(f'{x:.6g}' for x in sample['xyz'])
            yield f"Largest deficient face at ({xyz}) {coverage['unit']} has {sample['layers']} layers."
        if row['first_mm']:
            for key, title in (('first_mm', 'First layer'), ('total_mm', 'Stack')):
                v = row[key]
                yield (f"{title} on covered faces (mm)   ·   min {v['min']:.6g}   ·   "
                       f"area mean {v['mean']:.6g}   ·   max {v['max']:.6g}")
            if row['max_growth'] is not None:
                yield f"Maximum local growth {row['max_growth']:.5g}"
            if 'plan' in coverage:
                yield (f"Area above first height {row['above_first_area']:.3%}   ·   "
                       f"above growth {row['above_growth_area']:.3%}   ·   "
                       f"below total {row['below_total_area']:.3%}")
        if solved:
            yield (f"{solved['source']}   ·   {row['y_plus_area']:.3%} of area meets target at every "
                   f"face vertex   ·   peak y+ {row['peak_y_plus']:.5g}")
        yield ""

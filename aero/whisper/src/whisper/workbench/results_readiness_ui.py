"""Results review window; evidence replay runs away from Tk's event loop."""
import json
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk

from .results_readiness import TrendCriteria, replay_benchmark, review_table


class ResultsReadinessWindow(tk.Toplevel):
    def __init__(self, parent, table):
        super().__init__(parent)
        self.title('Results readiness')
        self.geometry('1100x720')
        self.table = table
        self.report = None
        self.verified_report = None
        self.events = queue.Queue()
        self.poll_id = None
        self.attempt_poll_id = None
        self.closed = False
        self.bind('<Destroy>', self._destroyed, add='+')
        self.message = tk.StringVar(self, 'History diagnostics do not certify convergence or physical validation.')
        ttk.Label(self, textvariable=self.message, wraplength=1050).pack(fill='x', padx=10, pady=6)
        ttk.Label(self, text=f'Loaded snapshot: {table.path if table else "none"}', wraplength=1050).pack(fill='x', padx=10)
        controls = ttk.Frame(self)
        controls.pack(fill='x', padx=10, pady=8)
        self.values = {}
        for name, label, value in (('samples', 'Rows per window', '100'), ('residual', 'Max log10 RMS', '-6'),
                                   ('change', 'Relative mean/range limit', '0.01'), ('floor', 'Coefficient floor', '0.01')):
            ttk.Label(controls, text=label).pack(side='left')
            variable = self.values[name] = tk.StringVar(self, value)
            ttk.Entry(controls, textvariable=variable, width=8).pack(side='left', padx=(3,10))
        ttk.Button(controls, text='Review', command=self.refresh).pack(side='left')
        self.tabs = ttk.Notebook(self)
        self.tabs.pack(fill='both', expand=True, padx=10)
        summary = ttk.Frame(self.tabs)
        native = ttk.Frame(self.tabs)
        self.tabs.add(summary, text='Selected table · advisory')
        self.tabs.add(native, text='Separate benchmark capture · replay')
        link = ttk.Frame(summary)
        link.pack(fill='x', pady=4)
        self.attempt_button = ttk.Button(link, text='Verify selected run', command=self.verify_attempt,
                                         state='normal' if table is not None else 'disabled')
        self.attempt_button.pack(side='left')
        self.mesh_button = ttk.Button(link, text='Verify with mesh', command=self.verify_with_mesh,
                                      state='normal' if table is not None else 'disabled')
        self.mesh_button.pack(side='left', padx=4)
        self.pressure_button = ttk.Button(link, text='Verify pressure', command=self.verify_with_pressure,
                                          state='normal' if table is not None else 'disabled')
        self.pressure_button.pack(side='left', padx=4)
        self.boundary_mass = tk.BooleanVar(self, value=False)
        self.flux_toggle = ttk.Checkbutton(link, text='Estimate mass flow', variable=self.boundary_mass,
                                          command=self.refresh)
        self.flux_toggle.pack(side='left', padx=4)
        self.attempt_status = tk.StringVar(self)
        ttk.Label(summary, textvariable=self.attempt_status, wraplength=995).pack(fill='x', pady=(0, 4))
        self.tree = ttk.Treeview(summary, columns=('check', 'status', 'detail'), show='headings', height=9)
        for name, width in (('check', 160), ('status', 130), ('detail', 700)):
            self.tree.heading(name, text=name.capitalize())
            self.tree.column(name, width=width)
        self.tree.pack(fill='both', expand=True)
        self.tree.bind('<<TreeviewSelect>>', self._selected)
        self.action = tk.StringVar(self)
        ttk.Label(summary, textvariable=self.action, wraplength=1000, padding=10).pack(fill='x')
        ttk.Label(native, text='Review a sealed benchmark capture independently. It is never silently combined with the selected table.',
                  wraplength=1000).pack(fill='x', pady=5)
        self.replay_button = ttk.Button(native, text='Choose benchmark capture…', command=self.choose_capture)
        self.replay_button.pack(anchor='w')
        self.native_text = scrolledtext.ScrolledText(native, wrap='word', state='disabled')
        self.native_text.pack(fill='both', expand=True)
        self.export_button = ttk.Button(self, text='Export displayed report…',
                                        command=self.export, state='disabled')
        self.export_button.pack(anchor='e', padx=10, pady=8)
        self.tabs.bind('<<NotebookTabChanged>>', self._sync_export_state)
        self.refresh()

    def refresh(self):
        self.mesh_directory = None
        self.pressure_directory = None
        if getattr(self, 'attempt_status', None) is not None:
            self.attempt_status.set('Select a retained SU2 history to check the solver stop reason.')
        try:
            criteria = TrendCriteria(int(self.values['samples'].get()), float(self.values['residual'].get()),
                                     float(self.values['change'].get()), float(self.values['floor'].get()))
            self.report = review_table(self.table, criteria)
        except ValueError as exc:
            self.report = None
            self.tree.delete(*self.tree.get_children())
            self.message.set(f'Review unavailable: {exc}')
            self.action.set('Correct the review criteria and select Review again.')
            self._sync_export_state()
            return
        self._show_checks()

    def _show_checks(self):
        self.tree.delete(*self.tree.get_children())
        for index, row in enumerate(self.report['checks']):
            self.tree.insert('', 'end', iid=str(index), values=(row['key'].replace('_', ' '), row['status'], row['detail']))
        self.message.set('Readiness incomplete. ' + self.report['scope'])
        self.action.set(self.report['next_action'])
        self._sync_export_state()

    def verify_with_mesh(self):
        folder = filedialog.askdirectory(parent=self, title='Choose the retained mesh evidence directory')
        if folder:
            self.verify_attempt(mesh_evidence=folder, pressure_bundle=self.pressure_directory)

    def verify_with_pressure(self):
        folder = filedialog.askdirectory(parent=self, title='Choose the exported WHISPER pressure bundle')
        if folder:
            self.verify_attempt(mesh_evidence=self.mesh_directory, pressure_bundle=folder)

    def verify_attempt(self, *, mesh_evidence=None, pressure_bundle=None):
        from .attempt_review import review_attempt
        if self.attempt_poll_id is not None:
            return
        self.refresh()
        if self.report is None:
            return
        self.mesh_directory = Path(mesh_evidence).resolve() if mesh_evidence else None
        self.pressure_directory = Path(pressure_bundle).resolve() if pressure_bundle else None
        baseline, table = self.report, self.table
        boundary_mass = self.boundary_mass.get()
        criteria = TrendCriteria(**baseline['criteria'])
        results = queue.Queue()
        self.attempt_button.configure(state='disabled')
        self.mesh_button.configure(state='disabled')
        self.pressure_button.configure(state='disabled')
        self.flux_toggle.configure(state='disabled')
        self.attempt_status.set('Checking the retained receipt, inputs and outputs...')

        def worker():
            try:
                result = review_attempt(table, criteria, mesh_evidence=mesh_evidence, boundary_mass=boundary_mass,
                                        pressure_bundle=pressure_bundle)
            except Exception as exc:
                result = str(exc)
            results.put(result)

        threading.Thread(target=worker, daemon=True).start()
        self.attempt_poll_id = self.after(100, self._poll_attempt, results, baseline, table)

    def _poll_attempt(self, results, baseline, table):
        try:
            result = results.get_nowait()
        except queue.Empty:
            self.attempt_poll_id = self.after(100, self._poll_attempt, results, baseline, table)
            return
        self.attempt_poll_id = None
        self.attempt_button.configure(state='normal')
        self.mesh_button.configure(state='normal')
        self.pressure_button.configure(state='normal')
        self.flux_toggle.configure(state='normal')
        if self.report is not baseline or self.table is not table:
            return
        if isinstance(result, str):
            self.mesh_directory = self.pressure_directory = None
            self.attempt_status.set('No run linked. ' + result)
            return
        self.report = result
        self._show_checks()
        attempt = result['attempt']
        self.attempt_status.set(f"Receipt {attempt['receipt_sha256'][:12]}  |  {attempt['stop_reason']}")

    def _selected(self, _event=None):
        if self.tree.selection():
            row = self.report['checks'][int(self.tree.selection()[0])]
            self.action.set(row['detail'] + '\n' + row['action'])

    def choose_capture(self):
        selected = filedialog.askdirectory(parent=self, title='Choose sealed benchmark capture')
        if not selected:
            return
        self.verified_report = None
        self.replay_button.configure(state='disabled')
        self.message.set('Replaying benchmark evidence; no solver is started.')
        self._sync_export_state()
        events = self.events
        def worker():
            try:
                result = dict(source=str(Path(selected).resolve()), report=replay_benchmark(selected))
            except Exception as exc:
                result = exc
            events.put(result)
        threading.Thread(target=worker, daemon=True).start()
        self.poll_id = self.after(100, self._poll)

    def _poll(self):
        self.poll_id = None
        try:
            result = self.events.get_nowait()
        except queue.Empty:
            self.poll_id = self.after(100, self._poll)
            return
        self.replay_button.configure(state='normal')
        self.native_text.configure(state='normal')
        self.native_text.delete('1.0', 'end')
        if isinstance(result, Exception):
            self.native_text.insert('1.0', str(result))
            self.message.set('Benchmark replay failed; no evidence accepted.')
        else:
            self.verified_report = result
            self.native_text.insert('1.0', json.dumps(result, indent=2, allow_nan=False))
            self.message.set('Benchmark replay complete. Review the returned gates; successful replay does not mean they passed.')
        self.native_text.configure(state='disabled')
        self._sync_export_state()

    def _displayed_report(self):
        selected = self.tabs.select()
        if not selected:
            return None
        return self.report if self.tabs.index(selected) == 0 else self.verified_report

    def _sync_export_state(self, _event=None):
        state = 'normal' if self._displayed_report() is not None else 'disabled'
        self.export_button.configure(state=state)

    def export(self):
        report = self._displayed_report()
        if report is None:
            return
        selected = filedialog.asksaveasfilename(parent=self, title='Export readiness report',
            defaultextension='.json', initialfile='readiness-review.json', filetypes=[('JSON', '*.json')])
        if selected:
            try:
                destination = Path(selected).resolve()
                if getattr(self, 'pressure_directory', None) and destination.is_relative_to(self.pressure_directory):
                    raise ValueError('Save the review outside the retained pressure bundle.')
                if getattr(self, 'mesh_directory', None) and destination.is_relative_to(self.mesh_directory):
                    raise ValueError('Save the review outside the retained mesh evidence.')
                if (self.table is not None and self.table.path.parts[-2:] == ('native_case', 'history.csv')
                        and destination.is_relative_to(self.table.path.resolve().parents[1])):
                    raise ValueError('Save the review outside the retained solver run.')
                if self.table is not None and destination in {self.table.path.resolve(), *(p.resolve() for p in self.table.source_paths)}:
                    raise ValueError('Choose another filename to preserve the result sources.')
                if self.verified_report is not None and destination.is_relative_to(Path(self.verified_report['source'])):
                    raise ValueError('Export outside the sealed benchmark capture to preserve its evidence.')
                destination.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
            except (OSError, ValueError) as exc:
                messagebox.showerror('Unable to export report', str(exc), parent=self)

    def _destroyed(self, event):
        if event.widget is self:
            self.closed = True
            if self.attempt_poll_id is not None:
                self.after_cancel(self.attempt_poll_id)
                self.attempt_poll_id = None
            self.attempt_button = self.attempt_status = self.mesh_button = None
            self.pressure_button = None
            self.boundary_mass = self.flux_toggle = None
            if self.poll_id is not None:
                self.after_cancel(self.poll_id)
                self.poll_id = None
            # Destroy is delivered on Tk's thread; do not defer these wrappers to GC.
            for name in ('message', 'values', 'action', 'tabs', 'tree',
                         'replay_button', 'native_text', 'export_button'):
                setattr(self, name, None)

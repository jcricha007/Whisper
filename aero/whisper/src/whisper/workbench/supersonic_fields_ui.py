"""Desktop review of conservative samples; no solver execution or topology inference."""
from __future__ import annotations

import json
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import ttk, filedialog

from whisper.supersonic_fields import SupersonicFieldRequest, analyze_fields, export_fields, replay_fields
from whisper.qualification.capture import read_json


class SupersonicFieldsFrame(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent, padding=12)
        self.events = queue.Queue()
        self.running = False
        self.closed = False
        self.timer = None
        self.report = None
        self.capture = None
        self.variables = {}
        self.controls = []
        self.status = tk.StringVar(self, value='Explicit SI conservative data. No CFD is run; numerical and physical acceptance are not assessed.')
        ttk.Label(self, text='Supersonic field diagnostics', font=('', 16, 'bold')).pack(anchor='w')
        ttk.Label(self, text='Inspect pressure, Mach, total-pressure loss and entropy; export a source-bound ParaView point cloud.', wraplength=1000).pack(anchor='w', pady=5)
        form = ttk.Frame(self); form.pack(fill='x')
        for row, (key, label, default) in enumerate([
            ('source', 'Native conservative CSV', ''),
            ('gamma', 'Gamma', '1.4'), ('gas_constant_j_kg_k', 'Gas constant J/(kg K)', '287.058'),
            ('reference_pressure_pa', 'Reference pressure Pa', '100000'),
            ('reference_density_kg_m3', 'Reference density kg/m^3', '1.1612055171196534'),
            ('upstream_min', 'Upstream minimum x,y[,z] m', ''), ('upstream_max', 'Upstream maximum x,y[,z] m', ''),
            ('downstream_min', 'Downstream minimum x,y[,z] m', ''), ('downstream_max', 'Downstream maximum x,y[,z] m', ''),
            ('expected_upstream_mach', 'Optional reference upstream Mach', ''), ('expected_turn_deg', 'Optional reference turn degrees', '')]):
            ttk.Label(form, text=label).grid(row=row, column=0, sticky='w', padx=(0,10))
            variable = self.variables[key] = tk.StringVar(self, value=default)
            entry = ttk.Entry(form, textvariable=variable)
            entry.grid(row=row, column=1, sticky='ew', pady=2)
            self.controls.append(entry)
        form.columnconfigure(1, weight=1)
        actions = ttk.Frame(self); actions.pack(fill='x', pady=6)
        for label, command in [('Browse CSV', self.browse), ('Load request', self.load_request),
                               ('Inspect fields', self.inspect), ('Export capture', self.export), ('Replay capture', self.replay)]:
            button = ttk.Button(actions, text=label, command=command)
            button.pack(side='left', padx=3); self.controls.append(button)
        ttk.Label(self, text='Regions are optional paired boxes with inclusive bounds. Statistics are unweighted point samples. VTP has VERTEX cells only, not a volume mesh.', wraplength=1000).pack(anchor='w')
        ttk.Label(self, textvariable=self.status, wraplength=1000).pack(side='bottom', fill='x', pady=6)
        self.results = ttk.Notebook(self); self.results.pack(fill='both', expand=True, pady=6)
        summary = ttk.Frame(self.results); raw = ttk.Frame(self.results)
        self.results.add(summary, text='Field ranges'); self.results.add(raw, text='Complete evidence report')
        self.table = ttk.Treeview(summary, columns=('minimum', 'median', 'maximum'), height=7)
        self.table.heading('#0', text='Quantity / SI unit')
        self.table.column('#0', width=290)
        for key in ('minimum', 'median', 'maximum'):
            self.table.heading(key, text=key.title()); self.table.column(key, width=130)
        self.table.pack(fill='both', expand=True)
        scroll = ttk.Scrollbar(raw, orient='vertical'); scroll.pack(side='right', fill='y')
        self.details = tk.Text(raw, height=10, wrap='word', state='disabled', yscrollcommand=scroll.set)
        scroll.configure(command=self.details.yview)
        self.details.pack(fill='both', expand=True)
        self.bind('<Destroy>', self._destroyed, add='+')
        self.traces = [(variable, variable.trace_add('write', self._changed))
                       for variable in self.variables.values()]

    def _changed(self, *_):
        if not self.running:
            self.report = None; self.capture = None
            self._display('')
            self.status.set('Inputs changed. Inspect or export again; no previous result is current.')

    def _destroyed(self, event):
        if event.widget is not self:
            return
        self.closed = True
        if self.timer is not None:
            self.after_cancel(self.timer)
            self.timer = None
        for variable, token in self.traces:
            variable.trace_remove('write', token)
        self.traces.clear()
        self.variables.clear()
        self.controls.clear()
        self.details = self.status = self.table = self.results = None

    def _display(self, text):
        if not text: self.table.delete(*self.table.get_children())
        self.details.configure(state='normal')
        self.details.delete('1.0', 'end')
        self.details.insert('1.0', text)
        self.details.configure(state='disabled')

    def request(self):
        values = {key: float(self.variables[key].get()) for key in
                  ('gamma', 'gas_constant_j_kg_k', 'reference_pressure_pa', 'reference_density_kg_m3')}
        for region in ('upstream', 'downstream'):
            low, high = (self.variables[f'{region}_{suffix}'].get().strip() for suffix in ('min', 'max'))
            if low or high:
                values[region] = {'minimum_m': [float(x) for x in low.split(',')],
                                  'maximum_m': [float(x) for x in high.split(',')]}
        for key in ('expected_upstream_mach', 'expected_turn_deg'):
            if value := self.variables[key].get().strip():
                values[key] = float(value)
        return SupersonicFieldRequest.model_validate(values)

    def set_request(self, request):
        request = SupersonicFieldRequest.model_validate(request.model_dump())
        for key in ('gamma', 'gas_constant_j_kg_k', 'reference_pressure_pa', 'reference_density_kg_m3',
                    'expected_upstream_mach', 'expected_turn_deg'):
            value = getattr(request, key)
            self.variables[key].set('' if value is None else str(value))
        for key in ('upstream', 'downstream'):
            region = getattr(request, key)
            for suffix, attr in [('min', 'minimum_m'), ('max', 'maximum_m')]:
                self.variables[f'{key}_{suffix}'].set('' if region is None else ', '.join(map(str, getattr(region, attr))))

    def browse(self):
        if self.running: return
        path = filedialog.askopenfilename(parent=self, title='Native conservative CSV', filetypes=[('CSV', '*.csv')])
        if path: self.variables['source'].set(path)

    def load_request(self):
        if self.running: return
        path = filedialog.askopenfilename(parent=self, title='Field request JSON', filetypes=[('JSON', '*.json')])
        if not path: return
        try:
            self.set_request(SupersonicFieldRequest.model_validate(read_json(Path(path))))
            self.report = None; self.capture = None; self._display('')
            self.status.set('Request loaded. Inspect the selected source again.')
        except (ValueError, OSError) as exc:
            self.status.set(str(exc))

    def _start(self, operation):
        if self.running or self.closed: return
        self.running = True; self.report = None; self.capture = None
        self._display('')
        self.status.set('Reading and reconstructing fields. This does not execute a solver.')
        for control in self.controls: control.configure(state='disabled')
        events = self.events
        def work():
            try: events.put(('result', operation()))
            except Exception as exc: events.put(('error', f'{type(exc).__name__}: {exc}'))
        threading.Thread(target=work, daemon=True).start()
        self.timer = self.after(50, self._poll)

    def _poll(self):
        self.timer = None
        if self.closed: return
        try: kind, value = self.events.get_nowait()
        except queue.Empty:
            self.timer = self.after(50, self._poll); return
        self.running = False
        for control in self.controls: control.configure(state='normal')
        if kind == 'error':
            self.status.set(value); return
        capture = value.get('capture')
        report = value.get('report', value)
        if capture:
            self.set_request(SupersonicFieldRequest.model_validate(report['request']))
            self.variables['source'].set(str(Path(capture) / 'source.csv'))
        self.capture = capture
        self.report = report
        self.table.delete(*self.table.get_children())
        for key, stats in report['summary']['fields'].items():
            self.table.insert('', 'end', text=key, values=[f'{stats[name]:.7g}' for name in ('minimum', 'median', 'maximum')])
        audit = report.get('region_audit')
        if audit:
            for key, value in audit['sampled_ratios'].items():
                self.table.insert('', 'end', text='Region ' + key, values=('', f'{value:.7g}', ''))
        self._display(json.dumps(self.report, indent=2, allow_nan=False))
        self.status.set((f'Capture: {self.capture}. ' if self.capture else 'Inspection complete. ')
                        + 'Numerical and physical acceptance: not assessed. Point cloud only.')

    def _inputs(self):
        source = self.variables['source'].get().strip()
        if not source: raise ValueError('Select a conservative CSV source first.')
        return Path(source), self.request()

    def inspect(self):
        if self.running: return
        try: source, request = self._inputs()
        except (ValueError, OSError) as exc:
            self.report = None; self._display(''); self.status.set(str(exc)); return
        self._start(lambda: analyze_fields(source, request))

    def export(self):
        if self.running: return
        try: source, request = self._inputs()
        except (ValueError, OSError) as exc:
            self.report = None; self._display(''); self.status.set(str(exc)); return
        output = filedialog.asksaveasfilename(parent=self, title='New capture directory (must not exist)', initialfile='supersonic-field-capture')
        if output: self._start(lambda: export_fields(source, request, output))

    def replay(self):
        if self.running: return
        path = filedialog.askdirectory(parent=self, title='Open portable field capture')
        if path: self._start(lambda: replay_fields(path))

"""Background mesh-only generation with explicit evidence and cancellation."""
from __future__ import annotations

import json
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import filedialog, ttk
from tkinter.scrolledtext import ScrolledText

from .cfd_layer_generate import LayerMeshSettings, generate_layer_mesh


class LayerGenerateWindow(tk.Toplevel):
    def __init__(self, parent, source=''):
        super().__init__(parent)
        self.title('External OpenCFD boundary-layer mesh')
        self.geometry('820x720')
        self.events = queue.Queue()
        self.cancelled = threading.Event()
        self.worker = None
        self._closed = False
        self.source = tk.StringVar(value=source)
        self.destination = tk.StringVar()
        frame = ttk.Frame(self, padding=12)
        frame.pack(fill='both', expand=True)
        ttk.Label(frame, wraplength=760, text='Experimental native Linux mesh generation. One closed STEP/STL body in an external-flow domain. OpenCFD generates the cells; full mesh checks and actual layer-face counts decide acceptance. No flow solution or y+ validation.').pack(fill='x')
        for label, variable, browse in (('Source STEP/STL', self.source, self._source), ('New output folder', self.destination, self._destination)):
            row = ttk.Frame(frame)
            row.pack(fill='x', pady=4)
            ttk.Label(row, text=label, width=20).pack(side='left')
            ttk.Entry(row, textvariable=variable).pack(side='left', fill='x', expand=True)
            ttk.Button(row, text='Browse…', command=browse).pack(side='left')
        self.values = {}
        for name, label, default in (('unit', 'Source units (m/cm/mm/in)', 'mm'), ('count', 'Requested layers', '3'),
            ('first_layer_m', 'First layer thickness (m)', '.005'), ('expansion', 'Expansion ratio', '1.2'),
            ('refinement', 'Refinement (adaptive/uniform)', 'adaptive'),
            ('surface_level', 'Adaptive surface level (1–6)', '2'),
            ('uniform_cells_per_body_length', 'Uniform cells across body length', '10'),
            ('max_cells', 'Mesh cell budget', '2000000'), ('timeout_seconds', 'Time limit (s)', '1800')):
            row = ttk.Frame(frame)
            row.pack(fill='x', pady=2)
            ttk.Label(row, text=label, width=34).pack(side='left')
            value = self.values[name] = tk.StringVar(value=default)
            if name in ('unit', 'refinement'):
                choices = ('m', 'cm', 'mm', 'in') if name == 'unit' else ('adaptive', 'uniform')
                ttk.Combobox(row, textvariable=value, values=choices, state='readonly', width=15).pack(side='left')
            else:
                ttk.Entry(row, textvariable=value, width=15).pack(side='left')
        buttons = ttk.Frame(frame)
        buttons.pack(fill='x', pady=8)
        self.start = ttk.Button(buttons, text='Generate layer mesh', command=self._start)
        self.start.pack(side='left')
        ttk.Button(buttons, text='Cancel', command=self.cancelled.set).pack(side='left', padx=8)
        self.status = tk.StringVar(value='Start WHISPER from a configured OpenCFD v1912/v2606 environment.')
        ttk.Label(frame, textvariable=self.status, wraplength=760).pack(fill='x')
        self.details = ScrolledText(frame, wrap='word', height=20)
        self.details.pack(fill='both', expand=True, pady=8)
        self.protocol('WM_DELETE_WINDOW', self._close)
        self.bind('<Destroy>', self._destroyed, add='+')
        self.timer = self.after(100, self._poll)

    def _source(self):
        value = filedialog.askopenfilename(parent=self, filetypes=[('Closed surfaces', '*.step *.stp *.stl')])
        if value:
            self.source.set(value)

    def _destination(self):
        parent = filedialog.askdirectory(parent=self, title='Choose parent folder; enter a new child folder below')
        if parent:
            self.destination.set(str(Path(parent) / 'layer-mesh'))

    def _start(self):
        if self._closed:
            return
        if self.worker and self.worker.is_alive():
            return
        try:
            values = {name: var.get() for name, var in self.values.items()}
            for name in ('count', 'surface_level', 'uniform_cells_per_body_length', 'max_cells'):
                values[name] = int(values[name])
            for name in ('first_layer_m', 'expansion', 'timeout_seconds'):
                values[name] = float(values[name])
            settings = LayerMeshSettings(**values)
            settings.validate()
            if not self.source.get().strip() or not self.destination.get().strip():
                raise ValueError('Select a source and a new output folder.')
        except ValueError as exc:
            self.status.set(str(exc))
            return
        source, destination = self.source.get(), self.destination.get()
        self.cancelled.clear()
        self.start.configure(state='disabled')
        self.details.delete('1.0', 'end')
        events, cancel = self.events, self.cancelled
        def work():
            try:
                result = generate_layer_mesh(source, destination, settings, cancel=cancel,
                    progress=lambda value: events.put(('progress', value)))
                events.put(('result', (destination, result)))
            except Exception as exc:
                events.put(('error', f'{exc}\nOutput: {destination}'))
        self.worker = threading.Thread(target=work)
        self.worker.start()

    def _poll(self):
        self.timer = None
        if self._closed:
            return
        while not self.events.empty():
            kind, value = self.events.get()
            if kind == 'progress':
                self.status.set(value)
            elif kind == 'error':
                self.status.set('Generation stopped; inspect retained logs.')
                self.details.insert('end', value)
                self.start.configure(state='normal')
            else:
                destination, result = value
                passed = result['mesh_checks_passed']
                self.status.set('Mesh checks passed; physical validation remains unassessed.' if passed else
                    'Generated for inspection. Acceptance FAILED; inspect quality and layer coverage before use.')
                summary = {key: result[key] for key in ('status', 'settings', 'layers', 'mesh_quality', 'y_plus', 'limitations')}
                self.details.insert('end', f'Native mesh: {destination}/case/mesh.foam\nReport: {destination}/layer-generation.json\n\n' + json.dumps(summary, indent=2))
                self.start.configure(state='normal')
        self.timer = self.after(100, self._poll)

    def _close(self):
        self.destroy()

    def _destroyed(self, event):
        if event.widget is not self or self._closed:
            return
        self._closed = True
        self.cancelled.set()
        if self.timer is not None:
            self.after_cancel(self.timer)
            self.timer = None
        # Drop owned Tcl wrappers on the UI thread. A running worker owns only
        # plain settings, its queue and cancellation event, never this window.
        self.values.clear()
        self.source = self.destination = self.status = None
        self.start = self.details = None

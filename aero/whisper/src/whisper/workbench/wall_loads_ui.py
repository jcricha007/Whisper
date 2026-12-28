"""Explicit wall-facet statistics dialog for the CFD results workspace."""
from __future__ import annotations

import json
from pathlib import Path
import queue
import shutil
import subprocess
import tempfile
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from .wall_loads import integrate, read_facets


def open_wall_loads(parent):
    selected = filedialog.askopenfilename(parent=parent, title='Load wall surface or facet CSV',
                                          filetypes=[('Wall surface / facets', '*.vtk *.vtp *.vtu *.csv')])
    if selected:
        return WallLoadsDialog(parent, Path(selected))
    return None


class WallLoadsDialog(tk.Toplevel):
    def __init__(self, parent, path):
        super().__init__(parent)
        self.title('Area-weighted wall statistics and loads')
        self.geometry('900x680')
        self.path, self.report, self.timer = path, None, None
        self.events = queue.Queue()
        self.normal = tk.StringVar(self, '')
        self.pref = tk.StringVar(self, '0')
        self.origin = tk.StringVar(self, '0 0 0')
        self.solver_force = tk.StringVar(self, '')
        self.solver_moment = tk.StringVar(self, '')
        self.runtime = tk.StringVar(self, shutil.which('pvpython') or '')
        self.pressure_field = tk.StringVar(self, 'Pressure')
        self.shear_field = tk.StringVar(self, '')
        self.association = tk.StringVar(self, 'POINTS')
        self.coordinate_scale = tk.StringVar(self, '1')
        self.confirmed = tk.BooleanVar(self, False)
        self.message = tk.StringVar(self, 'Declare normals and units, then Calculate.')
        form = ttk.Frame(self, padding=10)
        form.pack(fill='x')
        form.columnconfigure(1, weight=1)
        ttk.Label(form, text=str(path), wraplength=850).grid(row=0,column=0,columnspan=2,sticky='w')
        ttk.Label(form,text='Normals point out of').grid(row=1,column=0,sticky='w')
        ttk.Combobox(form,textvariable=self.normal,values=['body_outward','fluid_outward'],state='readonly').grid(row=1,column=1,sticky='ew')
        for row, (label, variable) in enumerate((('Pressure reference (Pa)',self.pref),
               ('Moment origin X Y Z (m)',self.origin),('Solver force X Y Z (N), optional',self.solver_force),
               ('Solver moment X Y Z (N·m), optional',self.solver_moment)), 2):
            ttk.Label(form,text=label).grid(row=row,column=0,sticky='w',pady=3)
            ttk.Entry(form,textvariable=variable).grid(row=row,column=1,sticky='ew')
        if path.suffix.lower() != '.csv':
            for row,(label,variable) in enumerate((('pvpython executable',self.runtime),('Pressure field (Pa)',self.pressure_field),
                      ('Shear traction field (Pa), optional',self.shear_field),('Coordinate scale to metres',self.coordinate_scale)),7):
                ttk.Label(form,text=label).grid(row=row,column=0,sticky='w',pady=3)
                ttk.Entry(form,textvariable=variable).grid(row=row,column=1,sticky='ew')
            ttk.Label(form,text='Field association').grid(row=11,column=0,sticky='w')
            ttk.Combobox(form,textvariable=self.association,values=['POINTS','CELLS'],state='readonly').grid(row=11,column=1,sticky='ew')
        ttk.Checkbutton(form,text='I confirm SI face areas/centroids, pressure in Pa, fluid-on-body shear traction, and matching axes/origin for solver loads.',
                        variable=self.confirmed).grid(row=12,column=0,columnspan=2,sticky='w',pady=8)
        actions = ttk.Frame(self,padding=(10,0))
        actions.pack(fill='x')
        self.calculate = ttk.Button(actions,text='Calculate',command=self.start)
        self.calculate.pack(side='left')
        self.export = ttk.Button(actions,text='Export report…',command=self.save,state='disabled')
        self.export.pack(side='left',padx=5)
        ttk.Label(self,textvariable=self.message,wraplength=850,padding=10).pack(fill='x')
        self.output = tk.Text(self,wrap='none',font='TkFixedFont')
        self.output.pack(fill='both',expand=True,padx=10,pady=(0,10))
        self.bind('<Destroy>',self.destroyed,add='+')

    @staticmethod
    def xyz(text, optional=False):
        if optional and not text.strip():
            return None
        values = text.replace(',',' ').split()
        if len(values) != 3:
            raise ValueError('Enter three X Y Z components separated by spaces.')
        return tuple(float(v) for v in values)

    def start(self):
        try:
            if not self.confirmed.get():
                raise ValueError('Confirm units, traction convention and matching solver references first.')
            options = dict(normals=self.normal.get(), pressure_reference_pa=float(self.pref.get()),
                           moment_origin_m=self.xyz(self.origin.get()),
                           solver_force_n=self.xyz(self.solver_force.get(),True),
                           solver_moment_nm=self.xyz(self.solver_moment.get(),True))
            native = None
            if self.path.suffix.lower() != '.csv':
                executable = Path(self.runtime.get().strip().strip('"')).expanduser()
                if not executable.is_file():
                    raise ValueError('Select the pvpython executable from your ParaView installation.')
                native = dict(executable=str(executable.resolve()),pressure_field=self.pressure_field.get(),
                              shear_field=self.shear_field.get(),association=self.association.get(),
                              coordinate_scale_m=float(self.coordinate_scale.get()))
        except ValueError as exc:
            self.message.set(str(exc))
            return
        self.report = None
        self.export.configure(state='disabled')
        self.calculate.configure(state='disabled')
        self.message.set('Reading and integrating selected wall facets…')
        path, events = self.path, self.events
        def worker():
            try:
                if native is None:
                    facets, source = read_facets(path)
                else:
                    with tempfile.TemporaryDirectory(prefix='whisper-wall-') as directory:
                        csv_path = Path(directory)/'facets.csv'
                        command = [native['executable'],str(Path(__file__).with_name('wall_surface.py')),str(path),str(csv_path),
                                   '--pressure-field',native['pressure_field'],'--association',native['association'],
                                   '--coordinate-scale-m',str(native['coordinate_scale_m'])]
                        if native['shear_field']:
                            command.extend(['--shear-field',native['shear_field']])
                        result = subprocess.run(command,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=120)
                        if result.returncode:
                            raise ValueError('Surface extraction failed: '+result.stderr[-3000:])
                        metadata = [line.removeprefix('WHISPER_SURFACE ') for line in result.stdout.splitlines() if line.startswith('WHISPER_SURFACE ')]
                        if len(metadata)!=1:
                            raise ValueError('Surface extraction returned no unique receipt')
                        source = json.loads(metadata[0])
                        facets, _ = read_facets(csv_path)
                report = integrate(facets,**options)
                report['source'] = source
                events.put(report)
            except (OSError,ValueError,OverflowError,subprocess.TimeoutExpired) as exc:
                events.put(exc)
        threading.Thread(target=worker,daemon=True).start()
        self.timer = self.after(100,self.poll)

    def poll(self):
        self.timer = None
        try:
            result = self.events.get_nowait()
        except queue.Empty:
            self.timer = self.after(100,self.poll)
            return
        self.calculate.configure(state='normal')
        if isinstance(result,Exception):
            self.message.set(str(result))
            return
        self.report = result
        self.output.delete('1.0','end')
        self.output.insert('1.0',json.dumps(result,indent=2,allow_nan=False))
        self.message.set(f'{result["facets"]:,} wall facets; {result["load_scope"]}. Statistics are area weighted. No convergence or validation decision is inferred.')
        self.export.configure(state='normal')

    def save(self):
        if self.report is None:
            return
        selected = filedialog.asksaveasfilename(parent=self,title='Export wall load report',defaultextension='.json',
                                               filetypes=[('JSON report','*.json')])
        if selected:
            try:
                path = Path(selected).resolve()
                if path == self.path.resolve():
                    raise ValueError('Choose a different file to preserve source data.')
                path.write_text(json.dumps(self.report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
            except (OSError,ValueError) as exc:
                messagebox.showerror('Unable to export',str(exc),parent=self)

    def destroyed(self,event):
        if event.widget is self:
            if self.timer is not None:
                self.after_cancel(self.timer)
                self.timer = None
            # Explicitly release Tk-owned wrappers before background work can collect them.
            for name in ('normal', 'pref', 'origin', 'solver_force', 'solver_moment',
                         'runtime', 'pressure_field', 'shear_field', 'association',
                         'coordinate_scale', 'confirmed', 'message', 'calculate',
                         'export', 'output'):
                setattr(self, name, None)


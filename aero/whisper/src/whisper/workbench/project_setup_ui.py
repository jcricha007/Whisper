"""Form-only draft editing; explicit capture is the only write operation."""
from pathlib import Path
import tkinter as tk
from tkinter import ttk,filedialog,messagebox
from whisper.project_setup import ProjectSetup,create_from_setup

FIELDS = [
 ('case_id','Case identifier','external-flow'),('mesh','SU2 mesh file',''),
 ('revision','Geometry revision',''),('walls','Wall markers','aircraft'),
 ('farfield','Farfield markers','farfield'),('symmetry','Symmetry markers',''),
 ('mach','Mach','.3'),('alpha_deg','Angle of attack (deg)','0'),('beta_deg','Sideslip (deg)','0'),
 ('pressure_pa','Pressure (Pa)','101325'),('temperature_k','Temperature (K)','288.15'),
 ('viscosity_pa_s','Constant viscosity (Pa s)','1.7894e-5'),('area_m2','Reference area (m²)','1'),
 ('length_m','Moment reference length (m)','1'),('moment_x_m','Moment centre x (m)','0'),
 ('moment_y_m','Moment centre y (m)','0'),('moment_z_m','Moment centre z (m)','0'),
 ('gamma','Heat capacity ratio','1.4'),('gas_constant_j_kg_k','Gas constant (J/kg/K)','287.058'),
 ('solver','Solver','EULER'),('turbulence','Turbulence model','SA'),
 ('iterations','Iteration budget','1000'),('cfl','CFL','3')]

class SetupDialog(tk.Toplevel):
    def __init__(self, parent):
        super().__init__(parent)
        self.client = parent
        self.transient(parent.winfo_toplevel())
        self.title('New canonical 3D project')
        self.after_idle(self.lift)
        self.geometry('1000x650')
        self.values = {}
        self.inspection = None
        self.marker_dialog = None
        ttk.Label(self,text='Steady ideal-gas external flow • constant viscosity • adiabatic walls',font=('TkDefaultFont',12,'bold')).pack(anchor='w',padx=12,pady=8)
        ttk.Label(self,text='Density is derived from the explicit pressure, temperature and gas constant. No CAD repair, frame transform or lower-fidelity fallback.',wraplength=950).pack(anchor='w',padx=12)
        form=ttk.Frame(self,padding=12);form.pack(fill='both',expand=True)
        for index,(key,label,default) in enumerate(FIELDS):
            row,column=divmod(index,2);column*=2
            if key == "mesh":
                from .workspace_paths import path_field
                variable = path_field(getattr(parent, "host", None), "case_mesh", self)
            else:
                variable = tk.StringVar(master=self, value=default)
            self.values[key] = variable
            ttk.Label(form,text=label).grid(row=row,column=column,sticky='w',padx=5,pady=5)
            if key in {'solver','turbulence'}:
                widget=ttk.Combobox(form,textvariable=variable,state='readonly',values=('EULER','RANS') if key=='solver' else ('SA','SA_NEG','SST'))
            else: widget=ttk.Entry(form,textvariable=variable)
            widget.grid(row=row,column=column+1,sticky='ew',padx=5)
        form.columnconfigure(1,weight=1);form.columnconfigure(3,weight=1)
        self.confirm=tk.BooleanVar(master=self,value=False)
        token = self.values['mesh'].trace_add('write', self._mesh_changed)
        def detach(event):
            if event.widget is self:
                self.values['mesh'].trace_remove('write', token)
        self.bind('<Destroy>', detach, add='+')
        ttk.Checkbutton(self,text='I confirm mesh coordinates are metres: forward -x, right +y, up +z.',variable=self.confirm).pack(anchor='w',padx=12)
        actions=ttk.Frame(self,padding=12);actions.pack(fill='x')
        ttk.Button(actions,text='Inspect mesh / assign markers',command=self.inspect).pack(side='left',padx=6)
        ttk.Button(actions,text='Choose mesh',command=self.mesh).pack(side='left')
        ttk.Button(actions,text='Use current 3D mesh',command=self.current_mesh).pack(side='left',padx=6)
        ttk.Button(actions,text='Create captured project…',command=self.capture).pack(side='right')

    def mesh(self):
        path=filedialog.askopenfilename(parent=self,filetypes=[('SU2 mesh','*.su2')])
        if path:self.values['mesh'].set(path)

    def current_mesh(self):
        frame=getattr(self.client.host,'run3d_frame',None)
        if frame is None:
            messagebox.showinfo('Mesh','Select 3D and load a saved mesh first.',parent=self);return
        for key,variable in [('mesh',frame.mesh),('walls',frame.walls),('farfield',frame.farfield),('symmetry',frame.symmetry)]:
            self.values[key].set(variable.get())

    def setup(self):
        data={k:v.get() for k,v in self.values.items()}
        for key in ['walls','farfield','symmetry']:
            data[key]=[v.strip() for v in data[key].split(',') if v.strip()]
        data['confirmed_mesh_frame']=self.confirm.get()
        return ProjectSetup.model_validate(data)

    def _mesh_changed(self,*_):
        self.inspection=None
        self.confirm.set(False)

    def inspect(self):
        if self.marker_dialog is not None and self.marker_dialog.winfo_exists():
            self.marker_dialog.lift();return
        worker=getattr(self.client,'_mesh_inspection_worker',None)
        if worker is not None and worker.is_alive():
            messagebox.showinfo('Inspection stopping','Wait for the previous bounded inspection to stop.',parent=self);return
        if not self.values['mesh'].get():
            messagebox.showinfo('Mesh','Choose a mesh first.',parent=self);return
        self.marker_dialog=MarkerDialog(self)

    def apply_inspection(self,path,report,roles):
        if path!=self.values['mesh'].get():raise ValueError('Mesh selection changed; inspect again.')
        names={marker['name'] for marker in report['markers']}
        if set(roles)!=names or not {'wall','farfield'}<=set(roles.values()) or any(role not in {'wall','farfield','symmetry'} for role in roles.values()):
            raise ValueError('Assign every marker explicitly; wall and farfield are required.')
        for key,role in [('walls','wall'),('farfield','farfield'),('symmetry','symmetry')]:
            self.values[key].set(','.join(name for name,value in roles.items() if value==role))
        self.inspection=(path,report['mesh_sha256'],roles.copy())
        self.confirm.set(False)

    def inspected_setup(self):
        setup=self.setup()
        if self.inspection is None or self.inspection[0]!=setup.mesh:
            raise ValueError('Inspect the selected mesh and apply explicit marker roles first.')
        pairs=[(name,role) for role,names in [('wall',setup.walls),('farfield',setup.farfield),('symmetry',setup.symmetry)] for name in names]
        if len(pairs)!=len(dict(pairs)) or dict(pairs)!=self.inspection[2]:
            raise ValueError('Marker roles changed; inspect and apply them again.')
        return setup,self.inspection[1]

    def capture(self):
        try: setup,digest=self.inspected_setup()
        except ValueError as exc:
            messagebox.showerror('3D setup',str(exc),parent=self);return
        if self.client.running:
            messagebox.showinfo('Task active','Finish the current project task first.',parent=self);return
        output=filedialog.asksaveasfilename(parent=self,title='New project folder (must not exist)')
        if not output:return
        if not self.winfo_exists():return
        try:
            current,current_digest=self.inspected_setup()
            if current.model_dump()!=setup.model_dump() or current_digest!=digest:
                raise ValueError('Setup changed while choosing a destination; review and try again.')
            if self.client.running:raise ValueError('Another project task started; wait for it to finish.')
        except ValueError as exc:
            messagebox.showerror('3D setup',str(exc),parent=self);return
        self.client.project.set(output)
        self.client.task(lambda:create_from_setup(setup,Path(output),expected_mesh_sha256=digest,checkpoint=self._capture_checkpoint).model_dump(mode='json'))
        self.destroy()

    def _capture_checkpoint(self):
        if self.client.cancel_event.is_set():raise InterruptedError('Preparation cancelled before capture.')


class MarkerDialog(tk.Toplevel):
    """Read-only inspection worker; only an explicit Apply changes the setup draft."""
    def __init__(self, setup):
        import queue, threading
        super().__init__(setup)
        self.setup_dialog=setup; self.path=setup.values['mesh'].get()
        self.title('Inspect mesh and assign markers'); self.geometry('760x560')
        self.events=queue.Queue(); self.cancel_event=threading.Event(); self.closed=False
        self.report=None; self.roles={}
        self.message=tk.StringVar(master=self,value='Inspecting bounded mesh structure…')
        ttk.Label(self,textvariable=self.message,wraplength=720).pack(fill='x',padx=12,pady=12)
        ttk.Label(self,text='Suggestions are hints only. Assign every role explicitly. Units and axes cannot be inferred.',wraplength=720).pack(fill='x',padx=12)
        canvas=tk.Canvas(self,highlightthickness=0);bar=ttk.Scrollbar(self,orient='vertical',command=canvas.yview)
        canvas.configure(yscrollcommand=bar.set);bar.pack(side='right',fill='y');canvas.pack(fill='both',expand=True)
        self.rows=ttk.Frame(canvas);canvas.create_window((0,0),window=self.rows,anchor='nw')
        self.rows.bind('<Configure>',lambda event:canvas.configure(scrollregion=canvas.bbox('all')))
        actions=ttk.Frame(self);actions.pack(fill='x',padx=12,pady=12)
        self.apply_button=ttk.Button(actions,text='Apply explicit marker roles',command=self.apply,state='disabled');self.apply_button.pack(side='right')
        ttk.Button(actions,text='Cancel',command=self.close).pack(side='left')
        self.protocol('WM_DELETE_WINDOW',self.close)
        self.bind('<Destroy>', self.destroyed, add='+')
        def checkpoint():
            if self.cancel_event.is_set():raise InterruptedError('Inspection cancelled.')
        def work():
            from whisper.mesh_inspection import read_mesh_bytes,inspect_mesh_bytes
            try:
                checkpoint();raw=read_mesh_bytes(self.path)
                self.events.put(('done',inspect_mesh_bytes(raw,checkpoint=checkpoint)))
            except Exception as exc:self.events.put(('error',str(exc)))
        self.worker=threading.Thread(target=work,daemon=True)
        setup.client._mesh_inspection_worker=self.worker
        self.worker.start()
        self.poll_timer = self.after(30,self.poll)

    def poll(self):
        import queue
        self.poll_timer = None
        if self.closed:return
        try:kind,value=self.events.get_nowait()
        except queue.Empty:
            self.poll_timer = self.after(30,self.poll)
            return
        if kind=='error':self.message.set(value);return
        if self.setup_dialog.values['mesh'].get()!=self.path:
            self.message.set('Mesh selection changed. Close and inspect the new selection.');return
        self.report=value
        self.message.set(f"3D structure: {value['nodes']} points, {value['cells']} cells, {len(value['markers'])} markers.\nSHA-256: {value['mesh_sha256']}\nNot a mesh-quality or physical validation.")
        for row,marker in enumerate(value['markers']):
            variable=tk.StringVar(master=self,value='unassigned');self.roles[marker['name']]=variable
            ttk.Label(self.rows,text=f"{marker['name']} ({marker['element_count']} faces); suggestion: {marker['suggested_role'] or 'none'}").grid(row=row,column=0,sticky='w',padx=12,pady=4)
            ttk.Combobox(self.rows,textvariable=variable,state='readonly',values=('unassigned','wall','farfield','symmetry')).grid(row=row,column=1,padx=12)
        self.apply_button.configure(state='normal')

    def apply(self):
        if not self.report:return
        roles={name:value.get() for name,value in self.roles.items()}
        try:self.setup_dialog.apply_inspection(self.path,self.report,roles)
        except ValueError as exc:self.message.set(str(exc));return
        self.close()

    def destroyed(self, event):
        if event.widget is self:
            self.closed = True
            self.cancel_event.set()
            if self.poll_timer is not None:
                self.after_cancel(self.poll_timer)
                self.poll_timer = None

    def close(self):
        self.destroy()

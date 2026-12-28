"""Analyze workspace owning the OpenFOAM engine and embedded Slipstream UI."""
import json
import os
from pathlib import Path
import queue
import sys
import threading
import tkinter as tk
from tkinter import ttk,filedialog,messagebox
from tkinter.scrolledtext import ScrolledText

_SETUP_GUIDE = "docs/WHISPER_EMBEDDED_SLIPSTREAM.md"
_SETTINGS_GUIDANCE = (
    "Physical validation remains unassessed for every model. Native Slipstream units, "
    "model centring and attitude signs are preserved. This is a separate fluid workflow; "
    "PRISM integration remains versioned.\n\n"
    "Windows: the WSL engine must use the same WHISPER version as the desktop. "
    "Use Start-Whisper.ps1 -SetupSlipstream from the matching Oxcart checkout. "
    f"See aero/whisper/{_SETUP_GUIDE} in that checkout for setup and recovery.\n"
)


class SlipstreamFrame(ttk.Frame):
    def __init__(self,parent,host):
        super().__init__(parent,padding=12)
        self.host=host;self.running=False;self.operation=None;self.session=None;self.closed=False;self.events=queue.Queue();self.cancel=threading.Event()
        self.config=tk.StringVar(master=self,value=os.environ.get("WHISPER_SLIPSTREAM_CONFIG",""));self.message=tk.StringVar(master=self,value='OpenFOAM / Slipstream | Start the engine to open the workspace here.')
        actions=ttk.Frame(self);actions.pack(fill='x')
        for label,method in [('Start / reopen',self.launch),('Stop engine',self.stop),('Settings & evidence',self.toggle_settings)]:
            ttk.Button(actions,text=label,command=method).pack(side='left',padx=3)
        ttk.Label(self,textvariable=self.message,wraplength=900).pack(fill='x',pady=4)
        self.settings_panel=ttk.Frame(self)
        row=ttk.Frame(self.settings_panel);row.pack(fill='x')
        ttk.Label(row,text='Engine configuration').pack(side='left')
        ttk.Entry(row,textvariable=self.config).pack(side='left',fill='x',expand=True,padx=8)
        ttk.Button(row,text='Browse',command=self.browse).pack(side='left')
        tools=ttk.Frame(self.settings_panel);tools.pack(fill='x',pady=4)
        for label,method in [('Create configuration',self.new_config),('Check installation',self.doctor),('Review saved evidence',self.review),('Import evidence bundle',self.unpack)]:
            ttk.Button(tools,text=label,command=method).pack(side='left',padx=3)
        self.details=ScrolledText(self.settings_panel,wrap='word',height=6);self.details.pack(fill='x')
        from .slipstream_viewer import EmbeddedSlipstream
        self.viewer=EmbeddedSlipstream(self,notify=self.message.set)
        self.viewer.pack(fill='both',expand=True)
        if not self.config.get():self.toggle_settings()
        self.details.insert('end', _SETTINGS_GUIDANCE)
        self.bind('<Destroy>',self.destroyed,add='+');self.timer=self.after(100,self.poll)

    def toggle_settings(self):
        if self.settings_panel.winfo_manager():self.settings_panel.pack_forget()
        else:self.settings_panel.pack(fill='x',before=self.viewer)

    @property
    def active(self):
        return self.running or self.session is not None

    def open_viewer(self):
        try:self.viewer.open(self.session.url)
        except Exception as exc:self.message.set(str(exc))

    def browse(self):
        p=filedialog.askopenfilename(parent=self,filetypes=[('Engine configuration','*.json')])
        if p:self.config.set(p)

    def task(self,work,operation="review"):
        if self.running: return
        self.running=True;self.operation=operation
        def worker():
            try:self.events.put(('done',work()))
            except Exception as exc:self.events.put(('error',str(exc)))
        self.worker=threading.Thread(target=worker,daemon=False);self.worker.start()

    def settings(self):
        from whisper.slipstream.models import SlipstreamConfig

        selected = self.config.get()
        hint = 'Choose an engine configuration JSON in Settings & evidence > Browse.'
        if not selected.strip():
            raise ValueError(hint)
        path = Path(selected)
        if not path.is_file():
            raise ValueError('The selected engine configuration is not a file. ' + hint)
        return SlipstreamConfig.model_validate_json(path.read_text(encoding='utf-8-sig'))

    def new_config(self):
        from tkinter.simpledialog import askstring
        root=askstring('OpenCFD installation','Linux installation root',initialvalue='/usr/lib/openfoam/openfoam2606',parent=self)
        if not root:return
        workspace=askstring('Workspace','Absolute Linux workspace (without spaces)',initialvalue='/home/'+os.environ.get('USERNAME','user')+'/whisper-slipstream',parent=self)
        if not workspace:return
        python=askstring('Engine Python','Linux Python with whisper-cfd[slipstream]',initialvalue=workspace+'/.venv/bin/python' if os.name=='nt' else sys.executable,parent=self)
        if not python:return
        distribution=askstring('WSL distribution','Installed WSL distribution name',initialvalue='Ubuntu-24.04',parent=self) if os.name=='nt' else 'Ubuntu-24.04'
        if not distribution:return
        destination=filedialog.asksaveasfilename(parent=self,defaultextension='.json',title='Save engine configuration')
        if destination:
            from whisper.slipstream.models import SlipstreamConfig,FoamRuntime
            try:
                cfg=SlipstreamConfig(runtime=FoamRuntime(mode='wsl' if os.name=='nt' else 'native',root=root,distribution=distribution),workspace=workspace,python=python)
                Path(destination).write_text(cfg.model_dump_json(indent=2)+'\n');self.config.set(destination)
            except ValueError as exc:messagebox.showerror('Slipstream configuration',str(exc),parent=self)

    def doctor(self):
        try:cfg=self.settings()
        except (ValueError,OSError) as exc:messagebox.showerror('Slipstream',str(exc),parent=self);return
        def work():
            from whisper.slipstream.runtime import probe
            from whisper.slipstream import verify_vendor
            receipt=verify_vendor()
            return {'component_commit':receipt['upstream_commit'],'runtime':probe(cfg.runtime)}
        self.task(work)

    def launch(self):
        if self.running:return
        if self.session is not None:
            self.open_viewer();return
        if self.host.run_process is not None or self.host._optimization_running():
            messagebox.showinfo('Task active','Finish the active WHISPER solver or study first.',parent=self);return
        try:cfg=self.settings()
        except (ValueError,OSError) as exc:messagebox.showerror('Slipstream',str(exc),parent=self);return
        from whisper.slipstream.client import Session
        session=Session(cfg);self.session=session;self.cancel.clear()
        log=Path(self.config.get()).resolve().with_suffix('.log')
        self.details.insert('end', '\nEngine log: '+str(log)+'\n')
        self.message.set('Starting OpenFOAM engine...')
        self.task(lambda:session.start(log,open_browser=False,cancel=self.cancel), 'start')

    def stop(self):
        self.cancel.set()
        self.viewer.stop()
        if self.running:return  # poll completes the pending start before stopping.
        session=self.session
        if session:
            self.message.set('Stopping OpenFOAM engine...')
            self.task(session.stop,'stop')

    def review(self):
        p=filedialog.askdirectory(parent=self,title='Saved Slipstream evidence folder')
        if p:
            from whisper.slipstream.evidence import review
            self.task(lambda:review(Path(p)))

    def unpack(self):
        source=filedialog.askopenfilename(parent=self,filetypes=[('Slipstream evidence','*.whisper-slipstream')])
        if not source:return
        destination=filedialog.asksaveasfilename(parent=self,title='Fresh evidence folder (offline review only)')
        if destination:
            from whisper.slipstream.bundles import import_evidence
            self.task(lambda:str(import_evidence(Path(source),Path(destination))))

    def poll(self):
        if self.closed:return
        try:
            while True:
                kind,value=self.events.get_nowait();self.running=False
                operation,self.operation=self.operation,None
                self.details.insert('end','\n'+json.dumps(value,indent=2,default=str)+'\n');self.details.see('end')
                self.message.set('Ready. Physical validation unassessed.' if kind=='done' else 'Stopped: '+str(value))
                if operation=='start':
                    if kind=='error':
                        process=getattr(self.session,'process',None)
                        if process is None or process.poll() is not None:self.session=None
                        else:self.message.set('Engine startup failed; Stop engine remains available. '+str(value))
                    elif self.cancel.is_set():self.stop()
                    else:self.open_viewer()
                elif operation=='stop':
                    if kind=='done':self.session=None
                    else:self.message.set('Engine cleanup failed; retry Stop engine. '+str(value))
                elif self.cancel.is_set() and self.session is not None:self.stop()
        except queue.Empty:pass
        if not self.running and self.session is not None and self.session.process is not None and self.session.process.poll() is not None:
            ended=self.session;self.session=None;self.viewer.stop()
            self.task(ended.stop,'stop')
            self.message.set('Slipstream engine stopped. Inspect its launch log for details.')
        self.timer=self.after(100,self.poll)

    def destroyed(self,event):
        if event.widget is self:
            self.closed=True;self.cancel.set();self.after_cancel(self.timer)
            if self.session is not None:
                session=self.session
                worker=getattr(self,'worker',None)
                def finish():
                    if worker is not None:worker.join()
                    session.stop()
                threading.Thread(target=finish,daemon=False).start()

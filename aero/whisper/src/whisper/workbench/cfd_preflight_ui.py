"""A frozen, read-only preflight window. Mesh work stays off Tk's event loop."""
import queue
import threading
import tkinter as tk
from tkinter import ttk
from tkinter.scrolledtext import ScrolledText

from .cfd_preflight import ROLE_COLORS, build_preflight


class PreflightWindow(tk.Toplevel):
    def __init__(self, parent, mesh, prepare):
        super().__init__(parent)
        self.title('3D case preflight - snapshot')
        self.geometry('1050x760')
        self.events = queue.Queue()
        self.cancelled = threading.Event()
        self.timer = None
        self.status = tk.StringVar(self, 'Preparing configuration and inspecting mesh.')
        ttk.Label(self, textvariable=self.status, wraplength=1000).pack(fill='x', padx=10, pady=8)
        self.tabs = ttk.Notebook(self)
        self.tabs.pack(fill='both', expand=True)
        self.overview = ttk.Frame(self.tabs)
        self.tabs.add(self.overview, text='Geometry and boundaries')
        self.configuration = ScrolledText(self.tabs)
        self.tabs.add(self.configuration, text='Exact solver configuration')
        self.details = ScrolledText(self.tabs)
        self.tabs.add(self.details, text='References and assumptions')
        self.canvas = tk.Canvas(self.overview, background='#141a24', height=360)
        self.canvas.pack(fill='both', expand=True)
        self.canvas.bind('<Configure>', lambda _: self.draw() if hasattr(self, 'report') else None)
        columns = ('marker', 'role', 'faces', 'sample')
        self.boundaries = ttk.Treeview(self.overview, columns=columns, show='headings', height=6)
        for name in columns:
            self.boundaries.heading(name, text=name.title())
        self.boundaries.pack(fill='x')
        ttk.Label(self.overview, text='Dots are sampled boundary vertices, not a surface mesh. Boxes show full mesh bounds; they do not certify CAD extent or domain clearance.').pack(fill='x', pady=6)
        self.bind('<Destroy>', self.destroyed, add='+')
        # Workers may outlive this window; retain only non-Tk state.
        cancelled, events = self.cancelled, self.events
        def checkpoint():
            if cancelled.is_set():
                raise ValueError('Preflight closed')
        def work():
            try:
                config, audit = prepare()
                checkpoint()
                report = build_preflight(mesh, config, audit, checkpoint=checkpoint)
                events.put(report)
            except Exception as exc:
                events.put(exc)
        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()
        self.timer = self.after(75, self.poll)

    def poll(self):
        self.timer = None
        try:
            report = self.events.get_nowait()
        except queue.Empty:
            self.timer = self.after(75, self.poll)
            return
        if isinstance(report, Exception):
            self.status.set(f'Preflight unavailable: {report}')
            return
        self.report = report
        warning = report.get("quality_warning")
        dims = ' x '.join(f'{v:.7g}' for v in report['dimensions'])
        self.status.set(f'Mesh extent X x Y x Z: {dims} m | {report["nodes"]:,} points, {report["cells"]:,} cells. Snapshot only; reopen after editing inputs.')
        if warning:
            self.status.set(warning + "\n" + self.status.get())
        self.configuration.insert('end', report['config'])
        self.configuration.configure(state='disabled')
        keys = ('SOLVER', 'KIND_TURB_MODEL', 'MACH_NUMBER', 'AOA', 'SIDESLIP_ANGLE', 'INC_VELOCITY_INIT',
                'REF_AREA', 'REF_LENGTH', 'REF_ORIGIN_MOMENT_X', 'REF_ORIGIN_MOMENT_Y', 'REF_ORIGIN_MOMENT_Z',
                'FREESTREAM_PRESSURE', 'FREESTREAM_TEMPERATURE', 'REYNOLDS_NUMBER', 'REYNOLDS_LENGTH', 'INIT_OPTION')
        text = f'Mesh: {report["mesh"]}\nMesh SHA-256: {report["mesh_sha256"]}\nConfiguration SHA-256: {report["config_sha256"]}\n\nUnits: {report["units"]}\nAxes: solver X/Y/Z; CAD orientation is not inferred.\nFlow direction: {report["flow_direction"]}\n\n'
        text += '\n'.join(f'{key}: {report["settings"][key]}' for key in keys if key in report['settings'])
        quality = report.get("tetrahedral_quality")
        if quality:
            text += (f'\n\nSU2 tetrahedra only · minimum minSICN {quality["minimum"]:.6g}'
                     f' · {quality["below_warning"]:,} of {quality["cells"]:,} below {quality["warning_threshold"]:g}')
        text += '\n\n' + '\n'.join(report['warnings'])
        from .cfd_resources import memory_guidance
        self.details.insert('end', memory_guidance(report['memory_plan']) + '\n\n' + text)
        self.details.configure(state='disabled')
        for marker in report['markers']:
            self.boundaries.insert('', 'end', values=(marker['name'], marker['role'], marker['faces'], len(marker['sample'])), tags=(marker['role'],))
        for role, color in ROLE_COLORS.items():
            self.boundaries.tag_configure(role, foreground=color)
        self.draw()

    def draw(self):
        self.canvas.delete('all')
        report = self.report
        width, height = max(300, self.canvas.winfo_width()), max(180, self.canvas.winfo_height())
        for panel, (a, b) in enumerate(((0, 1), (0, 2), (1, 2))):
            left, top = panel*width/3+25, 35
            w, h = width/3-50, height-80
            span = max(report['dimensions'][a], report['dimensions'][b], 1e-20)
            scale = min(w, h)/span
            center = [(v[0]+v[1])/2 for v in report['bounds']]
            def project(point):
                return left+w/2+(point[a]-center[a])*scale, top+h/2-(point[b]-center[b])*scale
            self.canvas.create_text(left+w/2, 15, text=f'{"XYZ"[a]} / {"XYZ"[b]} - metres', fill='white')
            low = [v[0] for v in report['bounds']]
            high = [v[1] for v in report['bounds']]
            self.canvas.create_rectangle(*project(low), *project(high), outline='#8290a5')
            for marker in report['markers']:
                color = ROLE_COLORS[marker['role']]
                for point in marker['sample']:
                    x, y = project(point)
                    self.canvas.create_oval(x-2,y-2,x+2,y+2,fill=color,outline='')
            x, y = left+w/2, top+h/2
            direction = report['flow_direction']
            self.canvas.create_line(x,y,x+direction[a]*45,y-direction[b]*45,fill='#61e294',width=3,arrow='last')
            self.canvas.create_text(x, height-20, text='Green: flow direction', fill='#61e294')

    def destroyed(self, event):
        if event.widget is self:
            self.cancelled.set()
            if self.timer is not None:
                self.after_cancel(self.timer)
                self.timer = None
            for name in ('status', 'tabs', 'overview', 'configuration',
                         'details', 'canvas', 'boundaries'):
                setattr(self, name, None)

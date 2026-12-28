"""Tk panel displaying frames from a persistent ParaView pipeline."""
from pathlib import Path
import queue
import shutil
import time
import tkinter as tk
from tkinter import filedialog, ttk

from .paraview_embedded import ParaViewRenderer, find_pvpython
from .paraview_comparison import comparison_status, save_comparison
from .paraview_view_state import MODES, validate_state, load_state, save_state


class ParaViewFrame(ttk.Frame):
    def __init__(self, parent, executable):
        super().__init__(parent)
        self.executable = executable
        self.renderer = None
        self.path = None
        self.comparison_changed = None
        self.displayed_frame = None
        self.pending = None
        self.timer = None
        self.resize_timer = None
        self.interaction_timer = None
        self.render_again = False
        self.pan = [0., 0.]
        self.drag = None
        self.requested_size = None
        self.image_path = None
        self.fields = [None]
        self.yaw, self.pitch, self.zoom = 45, 25, 1
        self.field = tk.StringVar(self, "Solid color")
        self.mode = tk.StringVar(self, "Surface")
        self.position = tk.StringVar(self, "50")
        self.fixed_range = tk.BooleanVar(self, False)
        self.range_min = tk.StringVar(self, "0")
        self.range_max = tk.StringVar(self, "1")
        self.deferred_state = None
        self.probe_requested = False
        self.seed = [tk.StringVar(self, "0") for _ in range(3)]
        self.seed_radius = tk.StringVar(self, "0.1")
        self.stream_length = tk.StringVar(self, "1")
        self.time_value = tk.StringVar(self, "")
        self.message = tk.StringVar(self, "Open the 3D fields tab to view a field dataset. Requires ParaView with pvpython.")
        bar = ttk.Frame(self)
        bar.pack(fill="x")
        self.field_box = ttk.Combobox(bar, textvariable=self.field, state="readonly", values=["Solid color"], width=28)
        self.field_box.pack(side="left", padx=3)
        self.field_box.bind("<<ComboboxSelected>>", lambda _: self.render())
        mode = ttk.Combobox(bar, textvariable=self.mode, state="readonly", width=13,
                            values=MODES)
        mode.pack(side="left")
        mode.bind("<<ComboboxSelected>>", lambda _: self.render())
        ttk.Button(bar, text="Fit", command=self.fit).pack(side="left", padx=3)
        self.tools_button = ttk.Button(bar, text="Tools", command=self._toggle_tools)
        self.tools_button.pack(side="left", padx=3)
        ttk.Button(bar, text="Stop viewer", command=self.stop).pack(side="right", padx=3)
        self.tools = ttk.Frame(self)
        options = ttk.Frame(self.tools)
        options.pack(fill="x", pady=3)
        ttk.Label(options, text="Slice %").pack(side="left", padx=(6, 0))
        ttk.Spinbox(options, from_=0, to=100, textvariable=self.position, width=5).pack(side="left")
        ttk.Label(options, text="Time").pack(side="left", padx=(6, 0))
        self.time_box = ttk.Combobox(options, textvariable=self.time_value, state="readonly", width=12)
        self.time_box.pack(side="left")
        self.time_box.bind("<<ComboboxSelected>>", lambda _: self.render())
        ttk.Button(options, text="Apply", command=self.render).pack(side="left", padx=3)
        ranges = ttk.Frame(self.tools)
        ranges.pack(fill="x", pady=3)
        ttk.Checkbutton(ranges, text="Fixed color range", variable=self.fixed_range).pack(side="left")
        for variable in (self.range_min, self.range_max):
            ttk.Entry(ranges, textvariable=variable, width=12).pack(side="left", padx=2)
        ttk.Button(ranges, text="Save view…", command=self.save_view).pack(side="left", padx=3)
        ttk.Button(ranges, text="Load view…", command=self.load_view).pack(side="left", padx=3)
        ttk.Button(ranges, text="Compare…", command=self.compare).pack(side="left", padx=3)
        probing = ttk.Frame(self.tools)
        probing.pack(fill="x", pady=3)
        ttk.Label(probing, text="Probe / streamline seed X Y Z").pack(side="left")
        for variable in self.seed:
            ttk.Entry(probing, textvariable=variable, width=10).pack(side="left", padx=2)
        ttk.Button(probing, text="Probe field", command=self.probe).pack(side="left", padx=3)
        ttk.Label(probing, text="Seed radius / max length").pack(side="left")
        for variable in (self.seed_radius, self.stream_length):
            ttk.Entry(probing, textvariable=variable, width=10).pack(side="left", padx=2)
        camera = ttk.Frame(self.tools)
        camera.pack(fill="x", pady=3)
        for label, action in (("↶", lambda: self.rotate(-20, 0)), ("↷", lambda: self.rotate(20, 0)),
                              ("↑", lambda: self.rotate(0, 15)), ("↓", lambda: self.rotate(0, -15)),
                              ("Zoom +", lambda: self.zoom_by(1.25)), ("Zoom −", lambda: self.zoom_by(.8)),
                              ("Fit", self.fit), ("Save image…", self.save_image), ("Stop viewer", self.stop)):
            ttk.Button(camera, text=label, command=action).pack(side="left", padx=2)
        self.canvas = tk.Canvas(self, background="#141a24", highlightthickness=0, height=340)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self._resized)
        self.canvas.bind("<ButtonPress-1>", self._drag_start)
        self.canvas.bind("<B1-Motion>", self._drag_move)
        self.canvas.bind("<ButtonRelease-1>", self._drag_end)
        for button in (2, 3):
            self.canvas.bind(f"<ButtonPress-{button}>", self._drag_start)
            self.canvas.bind(f"<B{button}-Motion>", self._drag_move)
            self.canvas.bind(f"<ButtonRelease-{button}>", self._drag_end)
        self.canvas.bind("<MouseWheel>", self._wheel)
        self.canvas.bind("<Button-4>", self._wheel)
        self.canvas.bind("<Button-5>", self._wheel)
        ttk.Label(self.tools, text="Mouse: left-drag pan | right/middle-drag orbit | wheel zoom. Coordinates and seed lengths use mesh units.").pack(fill="x")
        ttk.Label(self, textvariable=self.message, wraplength=1000).pack(fill="x", pady=4)
        def controls(parent):
            for widget in parent.winfo_children():
                if isinstance(widget, (ttk.Entry, ttk.Combobox, ttk.Spinbox, ttk.Checkbutton, ttk.Button)):
                    if not isinstance(widget, ttk.Button) or widget.cget("text") not in {"Stop viewer", "Tools"}:
                        yield widget
                yield from controls(widget)
        self.controls = list(controls(self))
        self.bind("<Destroy>", self._destroyed, add="+")
        self.bind("<Unmap>", self._unmapped, add="+")

    def _toggle_tools(self):
        if self.tools.winfo_manager():
            self.tools.pack_forget()
            self.tools_button.configure(text="Tools")
        else:
            self.tools.pack(fill="x", before=self.canvas)
            self.tools_button.configure(text="Hide tools")

    def load(self, path):
        self.stop()
        self.path = Path(path)
        self.field.set("Solid color")
        self.fields = [None]
        self.field_box.configure(values=["Solid color"])
        self.time_value.set("")
        self.mode.set("Surface")
        self.fixed_range.set(False)
        self.position.set("50")
        self.yaw, self.pitch, self.zoom = 45, 25, 1
        self.pan = [0., 0.]
        self.render()

    def render(self):
        if self.path is None:
            return
        if self.pending is not None:
            self.render_again = True
            return
        # Tab-change notifications can precede Tk's geometry pass. Finish that
        # pass before requesting the first image instead of rendering at 1x1.
        self.canvas.update_idletasks()
        try:
            fraction = float(self.position.get())
            if not 0 <= fraction <= 100:
                raise ValueError("Slice position must be between 0 and 100 percent")
            view_state = self.view_state()
            if self.renderer is None:
                self.renderer = ParaViewRenderer(find_pvpython(self.executable()))
            options = dict(field=self.fields[max(0, self.field_box.current())], mode=self.mode.get(),
                           slice=fraction, yaw=self.yaw, pitch=self.pitch, zoom=self.zoom, pan=list(self.pan), color_range=view_state["color_range"])
            options.update(seed=view_state['seed'], radius=view_state['radius'], length=view_state['length'])
            size = self._viewport_size()
            options['size'] = size
            if self.comparison_changed is not None:
                options["comparison"] = True
            if self.probe_requested:
                options['probe'] = view_state['seed']
            if self.time_value.get():
                options["time"] = float(self.time_value.get())
            self.pending = self.renderer.submit(self.path, **options)
            self.requested_view = view_state
            self._comparison_frame(None)
            self.requested_size = size
            self._set_busy(True)
            self.started = time.monotonic()
            self.message.set(f"Rendering {self.path.name}… Previous frame remains visible until rendering finishes.")
            self.timer = self.after(75, self._poll)
        except (OSError, ValueError) as exc:
            self.stop()
            self.message.set(str(exc))

    def _poll(self):
        self.timer = None
        if self.renderer is None:
            return
        try:
            result = self.renderer.events.get_nowait()
        except queue.Empty:
            if time.monotonic() - self.started > 120:
                self.stop()
                self.message.set("Rendering timed out after 120 seconds. The viewer was stopped; solver data is unchanged.")
            else:
                self.timer = self.after(75, self._poll)
            return
        if "error" in result:
            error = result["error"]
            self.stop()
            self.message.set(error)
            return
        if result["id"] != self.pending:
            self.timer = self.after(75, self._poll)
            return
        self.pending = None
        self._set_busy(False)
        try:
            image_path = Path(result["image"])
            self.photo = tk.PhotoImage(master=self, file=str(image_path))
            if self.image_path is not None:
                self.image_path.unlink(missing_ok=True)
            self.image_path = image_path
            self._display()
            old = result["field"]
            self.fields = [None] + [[f["association"], f["name"]] for f in result["fields"]]
            labels = ["Solid color"] + [f'{f["association"]}: {f["name"]}' +
                     (" (magnitude)" if f["components"] > 1 else "") + f" [{f.get('units', 'units unspecified')}]" for f in result["fields"]]
            self.field_box.configure(values=labels)
            self.field_box.current(self.fields.index(old) if old in self.fields else 0)
            self.time_box.configure(values=[str(t) for t in result["times"]])
            self.time_value.set(str(result["time"]) if result["times"] else "")
            self.message.set(f'{self.path.name} • {result["mode"]} • {self.field.get()} • time {result["time"]:g}. '
                             f'Color range: {result.get("color_range") or "automatic per frame"}. Units: {result.get("units") or "not applicable"}.')
            if result.get('probe') is not None:
                probe = result['probe']
                details = str(probe['values']) if probe['valid'] else 'Outside dataset: no valid sample'
                self.message.set(f"Probe {probe['position']} at time {probe['time']}: {details}. Units: {result.get('units') or 'units unspecified'}.")
            self.probe_requested = False
            self._comparison_frame((self.requested_view, result))
            if self.deferred_state is not None:
                state, self.deferred_state = self.deferred_state, None
                try:
                    self.apply_view(state)
                except ValueError as exc:
                    self.message.set(f"Preset not applied: {exc}. Previous frame retained.")
            if self.render_again:
                self.render_again = False
                self.render()
            self._queue_resize()
        except (OSError, tk.TclError, ValueError) as exc:
            self.stop()
            self.message.set(f"Unable to display ParaView frame: {exc}")

    def _viewport_size(self):
        return [max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())]

    def _resized(self, _event=None):
        self._display()
        self._queue_resize()

    def _queue_resize(self):
        if self.resize_timer is not None:
            self.after_cancel(self.resize_timer)
            self.resize_timer = None
        if self.renderer is not None and self._viewport_size() != self.requested_size:
            # Collapse resize bursts; an in-flight frame schedules another check
            # on completion so the latest size is never lost or queued repeatedly.
            self.resize_timer = self.after(250, self._render_resized)

    def _render_resized(self):
        self.resize_timer = None
        if (self.renderer is not None and self.pending is None
                and self._viewport_size() != self.requested_size):
            self.render()

    def _display(self, _event=None):
        if not hasattr(self, "photo"):
            return
        self.canvas.delete("all")
        # Completed frames match the viewport pixel-for-pixel. Only downsample
        # the previous frame temporarily while a smaller replacement renders.
        factor = max(1, (self.photo.width() + max(1, self.canvas.winfo_width()) - 1) // max(1, self.canvas.winfo_width()),
                     (self.photo.height() + max(1, self.canvas.winfo_height()) - 1) // max(1, self.canvas.winfo_height()))
        self.display_photo = self.photo.subsample(factor)
        self.canvas.create_image(self.canvas.winfo_width() // 2, self.canvas.winfo_height() // 2,
                                 image=self.display_photo, anchor="center")

    def _queue_interaction(self):
        # Throttle while dragging, rather than waiting for the gesture to end.
        if self.interaction_timer is None:
            self.interaction_timer = self.after(60, self._render_interaction)

    def _render_interaction(self):
        self.interaction_timer = None
        if self.renderer is not None:
            self.render()

    def _drag_start(self, event):
        if self.renderer is not None:
            self.canvas.focus_set()
            self.drag = (event.x, event.y, event.num)
        return "break"

    def _drag_move(self, event):
        if self.drag is not None and self.renderer is not None:
            x, y, button = self.drag
            dx, dy = event.x-x, event.y-y
            self.drag = (event.x, event.y, button)
            if button == 1:
                width, height = self._viewport_size()
                self.pan = [max(-10, min(10, self.pan[0]+dx/width)),
                            max(-10, min(10, self.pan[1]+dy/height))]
            else:
                self.yaw = (self.yaw + dx*.4) % 360
                self.pitch = max(-85, min(85, self.pitch + dy*.4))
            self._queue_interaction()
        return "break"

    def _drag_end(self, event):
        self._drag_move(event)
        self.drag = None
        return "break"

    def _wheel(self, event):
        if self.renderer is None:
            return "break"
        button = getattr(event, 'num', None)
        delta = getattr(event, 'delta', 0)
        steps = 1 if button == 4 else -1 if button == 5 else delta/120 if abs(delta) >= 120 else delta
        if steps:
            self.zoom = max(.05, min(20, self.zoom * 1.2**max(-4, min(4, steps))))
            self._queue_interaction()
        return "break"

    def rotate(self, yaw, pitch):
        self.yaw = (self.yaw + yaw) % 360
        self.pitch = max(-85, min(85, self.pitch + pitch))
        self.render()

    def zoom_by(self, factor):
        self.zoom = max(.05, min(20, self.zoom * factor))
        self.render()

    def fit(self):
        self.yaw, self.pitch, self.zoom = 45, 25, 1
        self.pan = [0., 0.]
        self.render()

    def save_image(self):
        if self.image_path is None:
            return
        path = filedialog.asksaveasfilename(parent=self.winfo_toplevel(), title="Save rendered view",
                                           defaultextension=".png", filetypes=[("PNG image", "*.png")])
        if path:
            try:
                shutil.copyfile(self.image_path, path)
            except OSError as exc:
                self.message.set(str(exc))

    def stop(self):
        self._comparison_frame(None)
        if self.interaction_timer is not None:
            self.after_cancel(self.interaction_timer)
            self.interaction_timer = None
        self.render_again = False
        self.drag = None
        if self.resize_timer is not None:
            self.after_cancel(self.resize_timer)
            self.resize_timer = None
        self.requested_size = None
        if self.timer is not None:
            self.after_cancel(self.timer)
            self.timer = None
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
        self.pending = None
        self._set_busy(False)
        self.probe_requested = False
        self.deferred_state = None
        self.image_path = None
        if self.canvas.winfo_exists():
            self.canvas.delete("all")
        for name in ("photo", "display_photo"):
            if hasattr(self, name):
                delattr(self, name)
        self.message.set("Viewer stopped. Reopen 3D Fields or select a dataset to start it.")

    def _destroyed(self, event):
        if event.widget is self:
            self.comparison_changed = None
            self.stop()
            # Release Tk wrappers on their owning thread. Child-widget attributes
            # otherwise form Python cycles whose finalizers can run in a worker.
            for name in ("field", "mode", "position", "fixed_range", "range_min",
                         "range_max", "seed", "seed_radius", "stream_length",
                         "time_value", "message", "field_box", "time_box", "canvas",
                         "controls", "executable", "tools", "tools_button"):
                setattr(self, name, None)

    def _unmapped(self, event):
        if event.widget is self and self.renderer is not None:
            self.stop()

    def view_state(self):
        limits = [float(self.range_min.get()), float(self.range_max.get())] if self.fixed_range.get() else None
        return validate_state(dict(schema_version=1, field=self.fields[max(0, self.field_box.current())],
                                   mode=self.mode.get(), slice=float(self.position.get()), yaw=self.yaw,
                                   pitch=self.pitch, zoom=self.zoom, pan=list(self.pan), color_range=limits,
                                   time=float(self.time_value.get()) if self.time_value.get() else None,
                                   seed=[float(v.get()) for v in self.seed], radius=float(self.seed_radius.get()), length=float(self.stream_length.get())))

    def apply_view(self, state):
        state = validate_state(state)
        if self.pending is not None:
            self.deferred_state = state
            return
        if state['field'] not in self.fields:
            raise ValueError('Preset field is unavailable in this dataset; no field was substituted')
        available_times = [float(v) for v in self.time_box.cget('values')]
        if state['time'] is not None and state['time'] not in available_times:
            raise ValueError('Preset time is unavailable in this dataset; no time was substituted')
        self.time_value.set(str(state['time']) if state['time'] is not None else '')
        self.field_box.current(self.fields.index(state['field']))
        for variable, value in zip(self.seed, state['seed']):
            variable.set(str(value))
        self.seed_radius.set(str(state['radius']))
        self.stream_length.set(str(state['length']))
        self.mode.set(state['mode'])
        self.position.set(str(state['slice']))
        self.yaw, self.pitch, self.zoom = (state[k] for k in ('yaw', 'pitch', 'zoom'))
        self.pan = list(state['pan'])
        self.fixed_range.set(state['color_range'] is not None)
        if state['color_range'] is not None:
            self.range_min.set(str(state['color_range'][0]))
            self.range_max.set(str(state['color_range'][1]))
        self.render()

    def save_view(self):
        try:
            state = self.view_state()
            path = filedialog.asksaveasfilename(parent=self.winfo_toplevel(), title='Save view preset',
                defaultextension='.json', filetypes=[('WHISPER view preset', '*.json')])
            if path:
                save_state(path, state)
        except (ValueError, OSError) as exc:
            self.message.set(str(exc))

    def load_view(self):
        path = filedialog.askopenfilename(parent=self.winfo_toplevel(), title='Load view preset',
                                          filetypes=[('WHISPER view preset', '*.json')])
        if path:
            try:
                self.apply_view(load_state(path))
            except (ValueError, OSError) as exc:
                self.message.set(str(exc))

    def _comparison_frame(self, frame):
        if self.comparison_changed is not None:
            self.displayed_frame = frame
            self.comparison_changed()

    def compare(self):
        if self.path is None or self.pending is not None:
            return
        selected = filedialog.askopenfilename(parent=self.winfo_toplevel(), title='Compare field dataset',
            filetypes=[('CFD datasets', '*.vtu *.vtk *.vtp *.pvtu *.pvtp *.vtm *.pvd *.foam *.case')])
        if not selected:
            return
        try:
            state = self.view_state()
            if state['color_range'] is None or state['field'] is None:
                raise ValueError('Select a field and fixed color range before comparing datasets')
            window = tk.Toplevel(self)
            window.title('WHISPER field comparison')
            window.geometry('1500x800')
            status = ttk.Label(window, text='Unverified. Waiting for both renders.', wraplength=1160)
            status.pack(fill='x')
            def save():
                destination = filedialog.asksaveasfilename(parent=window, title="Save comparison and view",
                    defaultextension=".json", initialfile="whisper-comparison.json",
                    filetypes=[("Comparison JSON", "*.json")])
                if not destination:
                    return
                try:
                    save_comparison(destination, state, *(f.displayed_frame for f in frames))
                except (ValueError, OSError) as exc:
                    status.configure(text="Comparison not saved. " + str(exc))
                    return
                status.configure(text="Saved both VTU identities and the shared view. Use Load view to reuse the settings.")

            export = ttk.Button(window, text="Save VTU comparison", command=save, state="disabled")
            export.pack(anchor="e", padx=8, pady=2)
            panes = ttk.Panedwindow(window, orient='horizontal')
            panes.pack(fill='both', expand=True)
            frames = []

            def changed():
                if len(frames) == 2 and status.winfo_exists():
                    shown = [f.displayed_frame for f in frames]
                    message = comparison_status(state, *shown)
                    status.configure(text=message)
                    available = message.startswith("Matched") and all(item[1].get("source_pin") for item in shown)
                    export.configure(state="normal" if available else "disabled")

            for path in (self.path, Path(selected)):
                frame = ParaViewFrame(panes, self.executable)
                frames.append(frame)
                frame.comparison_changed = changed
                panes.add(frame, weight=1)
                frame.load(path)
                frame.deferred_state = state
            return window
        except (ValueError, OSError) as exc:
            self.message.set(str(exc))

    def _set_busy(self, busy):
        for widget in getattr(self, 'controls', []):
            if widget.winfo_exists():
                widget.state(['disabled' if busy else '!disabled'])

    def probe(self):
        if self.path is not None and self.pending is None:
            self.probe_requested = True
            self.render()

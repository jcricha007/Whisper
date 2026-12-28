"""Native, instance-scoped engineering workspace chrome.

This owns geometry only: workflow pages, project state and solver actions remain
owned by the application. No global key bindings or host theme changes.
"""
import tkinter as tk
from tkinter import ttk


class WorkspaceLayout(ttk.Frame):
    def __init__(self, parent, *, status, session, dimension):
        super().__init__(parent)
        self.workflow = tk.StringVar(master=self, value="Workspace")
        # Existing native pages are not all responsive. Preserve their default
        # width; users can open contextual information when space permits.
        self.context_visible = False
        controls = ttk.Frame(self)
        controls.pack(side="top", fill="x")
        self.context_button = ttk.Button(controls, text="Show context", command=self.toggle_context)
        self.context_button.pack(side="right", padx=2)
        ttk.Button(controls, text="Reset layout", command=self.reset_layout).pack(side="right", padx=2)
        ttk.Label(controls, textvariable=self.workflow, font=("TkDefaultFont", 12, "bold")).pack(side="left", padx=4, pady=6)
        self.layout_button = ttk.Button(controls, text="Layout options", command=self.toggle_layout_options)
        self.layout_button.pack(side="right", padx=2)
        sizing = self.sizing = ttk.Frame(self)
        for text, command in (
            ("Narrow workflow", lambda: self.resize_navigation(-32)),
            ("Widen workflow", lambda: self.resize_navigation(32)),
        ):
            ttk.Button(sizing, text=text, command=command).pack(side="left", padx=2)
        self.context_resize_buttons = []
        for text, amount in (("Narrow context", 32), ("Widen context", -32)):
            button = ttk.Button(sizing, text=text, state="disabled",
                                command=lambda delta=amount: self.resize_context(delta))
            button.pack(side="left", padx=2)
            self.context_resize_buttons.append(button)

        # Pack the bottom before the expanding body so status never disappears
        # below a native page's requested height in a smaller host container.
        footer = ttk.Frame(self, padding=(4, 3))
        footer.pack(side="bottom", fill="x")
        self.status_label = ttk.Label(footer, textvariable=status, anchor="w")
        self.status_label.bind("<Configure>", lambda e: self.status_label.configure(wraplength=max(80, e.width)))
        self.detail_button = ttk.Button(footer, text="Show status details", command=self.toggle_details)
        self.detail_button.pack(side="right")
        self.status_label.pack(side="left", fill="x", expand=True)
        self.details = ttk.Frame(self, padding=6)
        ttk.Label(self.details, text="Session", font=("TkDefaultFont", 10, "bold")).pack(anchor="w")
        ttk.Label(self.details, textvariable=session).pack(anchor="w")
        ttk.Label(self.details, text="Solver logs and evidence remain in their owning Run, Projects & jobs, and study pages.",
                  wraplength=600).pack(anchor="w")

        self.panes = ttk.Panedwindow(self, orient="horizontal")
        self.panes.pack(fill="both", expand=True)
        self.navigation_container = ttk.Frame(self.panes, width=215)
        self.navigation_canvas = tk.Canvas(self.navigation_container, width=215, highlightthickness=0, bd=0, background="#141619")
        scrollbar = ttk.Scrollbar(self.navigation_container, orient="vertical", command=self.navigation_canvas.yview)
        scrollbar.pack(side="right", fill="y")
        self.navigation_canvas.pack(side="left", fill="both", expand=True)
        self.navigation_canvas.configure(yscrollcommand=scrollbar.set)
        self.navigation = tk.Frame(self.navigation_canvas)
        self._navigation_window = self.navigation_canvas.create_window(0, 0, anchor="nw", window=self.navigation)
        self.navigation.bind("<Configure>", lambda e: self.navigation_canvas.configure(scrollregion=self.navigation_canvas.bbox("all")))
        self.navigation_canvas.bind("<Configure>", lambda e: self.navigation_canvas.itemconfigure(self._navigation_window, width=e.width))
        self.content = ttk.Frame(self.panes)
        self.context = ttk.Frame(self.panes, width=210, padding=10)
        self.context.bind("<Map>", self._context_mapped, add="+")
        self.panes.add(self.navigation_container, weight=0)
        self.panes.add(self.content, weight=1)
        ttk.Label(self.context, text="Workspace context").pack(anchor="w", pady=(0, 10))
        for title, variable in (("Workflow", self.workflow), ("Analysis dimension", dimension), ("Session", session)):
            ttk.Label(self.context, text=title).pack(anchor="w", pady=(8, 0))
            label = ttk.Label(self.context, textvariable=variable, wraplength=185)
            label.pack(fill="x", anchor="w")
            label.bind("<Configure>", lambda e, w=label: w.configure(wraplength=max(60, e.width)))
        ttk.Label(self.context, text="Edit properties in the selected workflow.\nReady status is not CFD qualification.",
                  wraplength=185).pack(anchor="w", pady=16)
        # Runs after first geometry allocation; canceled by Tk with this widget.
        self._reset_id = self.after_idle(self._initial_layout)
        self.bind("<Destroy>", self._destroyed, add="+")

    def _initial_layout(self):
        self._reset_id = None
        self.reset_layout()

    def toggle_layout_options(self):
        if self.sizing.winfo_manager():
            self.sizing.pack_forget()
            self.layout_button.configure(text="Layout options")
        else:
            self.sizing.pack(side="top", fill="x", before=self.panes)
            self.layout_button.configure(text="Hide layout options")

    def _destroyed(self, event):
        if event.widget is self and self._reset_id is not None:
            self.after_cancel(self._reset_id)
            self._reset_id = None

    def _context_mapped(self, event):
        if event.widget is self.context and self.context_visible:
            self.reset_layout()

    def reset_layout(self):
        width = self.panes.winfo_width()
        if width < 100:
            return
        left = min(215, width // 4)
        self.panes.sashpos(0, left)
        if self.context_visible:
            self.panes.sashpos(1, max(left + 80, width - min(210, width // 4)))

    def resize_navigation(self, delta):
        width = self.panes.winfo_width()
        limit = self.panes.sashpos(1) if self.context_visible else width
        self.panes.sashpos(0, max(80, min(limit - 80, self.panes.sashpos(0) + delta)))

    def resize_context(self, delta):
        if self.context_visible:
            width = self.panes.winfo_width()
            position = self.panes.sashpos(1) + delta
            self.panes.sashpos(1, max(self.panes.sashpos(0) + 80, min(width - 80, position)))

    def reveal_navigation(self, widget):
        """Keep keyboard-focused workflow buttons visible without global hooks."""
        canvas = self.navigation_canvas
        total = max(1, self.navigation.winfo_height())
        top = canvas.canvasy(0)
        bottom = top + canvas.winfo_height()
        y = widget.winfo_rooty() - self.navigation.winfo_rooty()
        if y < top:
            canvas.yview_moveto(y / total)
        elif y + widget.winfo_height() > bottom:
            canvas.yview_moveto((y + widget.winfo_height() - canvas.winfo_height()) / total)

    def toggle_context(self):
        if self.context_visible:
            self.panes.forget(self.context)
        else:
            self.panes.add(self.context, weight=0)
        self.context_visible = not self.context_visible
        self.context_button.configure(text="Hide context" if self.context_visible else "Show context")
        for button in self.context_resize_buttons:
            button.configure(state="normal" if self.context_visible else "disabled")
        # A newly added ttk pane has no second sash until it maps. Resetting
        # before <Map> clamps that sash to the far edge and leaves a 1x1 pane.
        if not self.context_visible:
            self.reset_layout()

    def toggle_details(self):
        if self.details.winfo_manager():
            self.details.pack_forget()
            self.detail_button.configure(text="Show status details")
        else:
            self.details.pack(side="bottom", fill="x", before=self.panes)
            self.detail_button.configure(text="Hide status details")


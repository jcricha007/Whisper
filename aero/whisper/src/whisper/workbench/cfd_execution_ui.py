"""Shared OpenMP controls for the CFD execution forms."""
from tkinter import ttk
from .cfd_form_ui import ParameterRow


class OpenMPControls(ttk.Frame):
    def __init__(self, parent, enabled, threads, *, help_button=None):
        super().__init__(parent)
        self.enabled = enabled
        self.thread_row = None
        if help_button:
            toggle_row = ParameterRow(self, "Enable OpenMP", enabled, key="openmp_enabled", help_button=help_button, toggle=True)
            toggle_row.grid(row=0, column=0, sticky="ew")
            self.toggle = toggle_row.widget
            self.thread_row = ParameterRow(self, "Threads per solver process", threads, key="threads", help_button=help_button)
            self.thread_row.grid(row=1, column=0, sticky="ew")
            self.count = self.thread_row.widget
            self.columnconfigure(0, weight=1)
        else:
            self.toggle = ttk.Checkbutton(self, text="Enable OpenMP", variable=enabled)
            self.toggle.grid(row=0, column=0, sticky="w", pady=3)
            ttk.Label(self, text="Threads per solver process").grid(row=0, column=1, padx=(16, 6))
            self.count = ttk.Entry(self, textvariable=threads, width=8)
            self.count.grid(row=0, column=2, sticky="w")
            ttk.Label(self, text="Off uses one thread. Shared by manual runs and optimization. "
                      "Requires an OpenMP-enabled SU2 build; serial mode uses one process.",
                      wraplength=650).grid(row=1, column=0, columnspan=3, sticky="w", pady=(0, 5))
        self.trace = enabled.trace_add("write", self._update)
        self._update()

    def _update(self, *_args):
        self.count.configure(state="normal" if self.enabled.get() else "disabled")
        if self.thread_row is not None:
            self.thread_row.grid() if self.enabled.get() else self.thread_row.grid_remove()

    def destroy(self):
        self.enabled.trace_remove("write", self.trace)
        super().destroy()

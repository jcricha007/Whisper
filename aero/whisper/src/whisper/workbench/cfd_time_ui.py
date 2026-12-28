"""Plain-language physical-time form with SU2 values kept in the saved setup."""
import tkinter as tk
from tkinter import ttk

from .cfd_time import TIME_CHOICES, TIME_DEFAULTS, TIME_LABELS
from .cfd_form_ui import ParameterRow


class TimeControls(ttk.LabelFrame):
    def __init__(self, parent, values, *, restart=False, steady_iteration=None, help_button=None, hide_inactive=False):
        super().__init__(parent, text="Simulation time", padding=10)
        self.hide_inactive = hide_inactive
        self.field_rows = {}
        self.values = values
        self.steady_iteration = steady_iteration
        self.mode = tk.StringVar(master=self)
        if help_button:
            mode_row = ParameterRow(self, "Simulation type", self.mode, key="TIME_DOMAIN", help_button=help_button,
                                    choices=("Steady", "Transient"))
            mode_row.grid(row=0, column=0, columnspan=2, sticky="ew")
            selector = mode_row.widget
        else:
            ttk.Label(self, text="Simulation type").grid(row=0, column=0, sticky="w")
            selector = ttk.Combobox(self, textvariable=self.mode, values=("Steady", "Transient"), state="readonly")
            selector.grid(row=0, column=1, sticky="ew", padx=8)
        selector.bind("<<ComboboxSelected>>", lambda _event: values["TIME_DOMAIN"].set("YES" if self.mode.get() == "Transient" else "NO"))
        self.fields = ttk.Frame(self)
        self.widgets = {}
        for row, key in enumerate(key for key in TIME_DEFAULTS if key != "TIME_DOMAIN" and (restart or key != "RESTART_ITER")):
            choices = TIME_CHOICES.get(key)
            if help_button:
                field = ParameterRow(self.fields, TIME_LABELS[key], values[key], key=key, help_button=help_button, choices=choices)
                field.grid(row=row, column=0, columnspan=2, sticky="ew")
                self.field_rows[key] = field
                widget = field.widget
            else:
                ttk.Label(self.fields, text=TIME_LABELS[key]).grid(row=row, column=0, sticky="w", pady=3)
                widget = (ttk.Combobox(self.fields, textvariable=values[key], values=choices, state="readonly")
                          if choices else ttk.Entry(self.fields, textvariable=values[key]))
                widget.grid(row=row, column=1, sticky="ew", padx=8, pady=3)
            self.widgets[key] = widget
        if not hide_inactive:
            ttk.Label(self.fields, text="The run ends at the time or step limit, whichever comes first.\n"
                      "Residual convergence applies within each step. Choose an averaging start after startup has passed.\n"
                      "Transient restart needs the matching numbered SU2 snapshots; second order needs two earlier states.",
                      wraplength=440).grid(row=len(self.widgets), column=0, columnspan=2, sticky="w", pady=6)
        self.columnconfigure(1, weight=1)
        self.fields.columnconfigure(1, weight=1)
        keys = ["TIME_DOMAIN", "TIME_MARCHING", "WINDOW_CAUCHY_CRIT", "SOLVER", "TIME_DISCRE_FLOW"]
        if "RESTART_SOL" in values:
            keys.append("RESTART_SOL")
        self.traces = [(values[key], values[key].trace_add("write", self.refresh)) for key in keys]
        self.bind("<Destroy>", self.destroy_traces)
        self.refresh()

    def refresh(self, *_args):
        transient = self.values["TIME_DOMAIN"].get() == "YES"
        if self.steady_iteration is not None:
            self.steady_iteration.configure(state="disabled" if transient else "normal")
        self.mode.set("Transient" if transient else "Steady")
        if transient:
            self.fields.grid(row=1, column=0, columnspan=3, sticky="ew", pady=6)
        else:
            self.fields.grid_remove()
        explicit_allowed = self.values["SOLVER"].get() != "INC_RANS" and self.values["TIME_DISCRE_FLOW"].get() in {"RUNGE-KUTTA_EXPLICIT", "EULER_EXPLICIT"}
        self.widgets["TIME_MARCHING"].configure(values=TIME_CHOICES["TIME_MARCHING"] if explicit_allowed else TIME_CHOICES["TIME_MARCHING"][:2])
        for key, widget in self.widgets.items():
            enabled = True
            if key == "INNER_ITER":
                enabled = self.values["TIME_MARCHING"].get() != "TIME_STEPPING"
            elif key == "RESTART_ITER":
                enabled = self.values.get("RESTART_SOL") is not None and self.values["RESTART_SOL"].get() == "YES"
            elif key.startswith("CONV_WINDOW"):
                enabled = self.values["WINDOW_CAUCHY_CRIT"].get() == "YES"
            widget.configure(state=("readonly" if key in TIME_CHOICES else "normal") if enabled else "disabled")
            if self.hide_inactive and key in self.field_rows:
                self.field_rows[key].grid() if enabled else self.field_rows[key].grid_remove()

    def destroy_traces(self, event):
        if event.widget is self:
            for variable, trace in self.traces:
                variable.trace_remove("write", trace)

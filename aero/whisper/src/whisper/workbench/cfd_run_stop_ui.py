"""Shared, plain-language stopping controls for standalone 2D and 3D runs."""
import tkinter as tk
from tkinter import ttk, messagebox

from .cfd_run_stop import STOP_MODES, ACCURACY_MODES
from .cfd_form_ui import ParameterRow

HELP = {
    "mode": "SU2 criteria uses the native residual/Cauchy settings below. Accuracy targets checks every selected coefficient AND every active flow, turbulence and transition residual. These are numerical stability checks on the current mesh, not agreement with experiments or a mesh-independence test. Accuracy targets currently applies to steady runs.",
    "minutes": "Elapsed real time, including checkpoint restarts. Default 120 minutes. Set 0 for no elapsed-time cap. Reaching this cap stops the process tree and reports a time limit, not convergence. A forced stop may leave current output incomplete; accuracy mode retains the last completed restart checkpoint.",
    "maximum": "Hard upper bound on steady solver iterations, including all checkpoint segments. Reaching the bound does not mean convergence. Physical-time runs instead use the limits in Physical time.",
    "accuracy": "Tolerance values: limit = absolute tolerance + relative tolerance × |recent mean| (0.01 relative = 1%). Decimal places: use half a unit in the last decimal place as the absolute tolerance, e.g. 4 places gives 0.00005. Significant figures: every value in both recent windows must round to the same value. More figures require greater stability; values near zero may be difficult to stabilize. These settings control run stability only; optimization also tests other meshes.",
    "window": "Number of iterations per stability window. Two adjacent windows are required. Tolerance and decimal modes require the change between their means to be within tolerance, and the recent peak-to-peak range to be within twice the tolerance. Significant figures requires every sample in both windows to have the same rounded value.",
    "interval": "Iterations between accuracy checks. The first check also waits for the minimum iteration count and two full windows. SU2 exits normally and saves the solution at each checkpoint, then continues from that solution if needed. Smaller intervals save/check more often but incur restart overhead; adaptive CFL resets at restarts. The last check occurs at the maximum iteration count.",
    "minimum": "Do not accept convergence before this many total steady iterations. Two complete stability windows are also required.",
    "residual": "Every active equation must meet this absolute log10 RMS residual level throughout the recent window. -6 means 10^-6, not a six-order drop from the initial value. Flow, turbulence and transition residuals are included.",
    "reduction": "Required drop in log10 RMS residual from the peak in the first window to the worst value in the recent window. 3 means a thousand-fold reduction. Both this drop and the absolute level are required. An equation already below the absolute level initially does not need to drop further. Set 0 to use the absolute level alone.",
    "coefficients": "Select the coefficients that must stabilize; at least one is required. CL is lift, CD drag, CM moment about the configured reference origin (CMz, including in 3D). A coefficient is not compared with an experimental target. Unselected coefficients do not control stopping.",
}


class RunStopControls(ttk.LabelFrame):
    def __init__(self, parent, variables, run_values, *, compact=False):
        super().__init__(parent, text="When should this run stop?", padding=10)
        self.compact = compact
        self.field_rows = {}
        self.variables, self.run_values = variables, run_values
        self.columnconfigure(1, weight=1)
        self.widgets = {}
        self._field(self, 0, "Stop when", "mode", STOP_MODES)
        self._field(self, 1, "Maximum elapsed time (minutes; 0 = unlimited)", "minutes")
        self.iteration_widget = self._field(self, 2, "Maximum steady iterations", "maximum", variable=run_values["ITER"])
        self.accuracy_frame = ttk.Frame(self)
        self.accuracy_frame.grid(row=3, column=0, columnspan=3, sticky="ew", pady=5)
        self.accuracy_frame.columnconfigure(1, weight=1)
        self._field(self.accuracy_frame, 0, "Accuracy format", "accuracy", ACCURACY_MODES)
        self.coefficients = ttk.Frame(self.accuracy_frame)
        self.coefficients.grid(row=1, column=0, columnspan=3, sticky="ew", pady=8)
        offset = 1 if compact else 0
        if compact:
            title = ttk.Frame(self.coefficients)
            title.grid(row=0, column=0, columnspan=5, sticky="w", pady=(0, 5))
            ttk.Label(title, text="Coefficients to check").pack(side="left")
            ttk.Button(title, text="?", width=3, command=lambda: self.help("coefficients")).pack(side="left", padx=(5, 0))
        else:
            ttk.Button(self.coefficients, text="?", width=3, command=lambda: self.help("coefficients")).grid(row=0, column=0)
        self.precision_widgets = {}
        for row, q in enumerate(("cl", "cd", "cm"), 1):
            ttk.Checkbutton(self.coefficients, text=q.upper(), variable=variables[q + "_enabled"],
                onvalue="YES", offvalue="NO").grid(row=row+offset, column=0, sticky="w", padx=(0, 10))
            for column, suffix in enumerate(("absolute", "relative", "decimals", "figures"), 1):
                widget = ttk.Entry(self.coefficients, textvariable=variables[q + "_" + suffix], width=14)
                widget.grid(row=row+offset, column=column, sticky="w", pady=3, padx=3)
                self.precision_widgets[q, suffix] = widget
        self.headings = {}
        for column, suffix in enumerate(("absolute", "relative", "decimals", "figures"), 1):
            label = ttk.Label(self.coefficients, text={"absolute": "Absolute tolerance", "relative": "Relative fraction",
                              "decimals": "Decimal places", "figures": "Significant figures"}[suffix])
            label.grid(row=offset, column=column, sticky="w", padx=3)
            self.headings[suffix] = label
        for row, (label, key) in enumerate((("Iterations per stability window", "window"),
                ("Check every N iterations", "interval"), ("Minimum iterations before acceptance", "minimum"),
                ("Residual log10 level", "residual"), ("Residual reduction (orders)", "reduction")), 2):
            self._field(self.accuracy_frame, row, label, key)
        self.note = ttk.Label(self, wraplength=820)
        self.note.grid(row=4, column=0, columnspan=3, sticky="w", pady=6)
        watched = [variables[key] for key in ("mode", "accuracy", "cl_enabled", "cd_enabled", "cm_enabled")]
        watched.append(run_values["TIME_DOMAIN"])
        self.traces = [(var, var.trace_add("write", self.refresh)) for var in watched]
        self.bind("<Destroy>", self.destroy_traces)
        self.refresh()

    def _field(self, parent, row, label, key, choices=None, variable=None):
        if self.compact:
            def help_button(title, key, _row, column=None):
                ttk.Button(title, text="?", width=3, command=lambda: self.help(key)).pack(side="left", padx=(5, 0))
            field = ParameterRow(parent, label, self.variables[key] if variable is None else variable,
                                 key=key, help_button=help_button, choices=choices)
            field.grid(row=row, column=0, columnspan=3, sticky="ew")
            self.field_rows[key] = field
            self.widgets[key] = field.widget
            return field.widget
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=3)
        variable = self.variables[key] if variable is None else variable
        widget = (ttk.Combobox(parent, textvariable=variable, values=choices, state="readonly", width=24)
                  if choices else ttk.Entry(parent, textvariable=variable, width=26))
        widget.grid(row=row, column=1, sticky="ew", padx=8, pady=3)
        ttk.Button(parent, text="?", width=3, command=lambda: self.help(key)).grid(row=row, column=2)
        self.widgets[key] = widget
        return widget

    def help(self, key):
        messagebox.showinfo("Run stopping help", HELP[key], parent=self)

    def refresh(self, *_):
        transient = self.run_values["TIME_DOMAIN"].get() == "YES"
        # Retain the chosen steady mode while physical-time settings are active.
        self.widgets["mode"].configure(state="disabled" if transient else "readonly")
        self.iteration_widget.configure(state="disabled" if transient else "normal")
        accuracy = not transient and self.variables["mode"].get() == "Accuracy targets"
        if accuracy:
            self.accuracy_frame.grid()
        else:
            self.accuracy_frame.grid_remove()
        mode = self.variables["accuracy"].get()
        active = ("absolute", "relative") if mode == "Tolerance values" else (("decimals",) if mode == "Decimal places" else ("figures",))
        for suffix, heading in self.headings.items():
            heading.grid() if suffix in active else heading.grid_remove()
        for (q, suffix), widget in self.precision_widgets.items():
            visible = suffix in active and (not self.compact or self.variables[q + "_enabled"].get() == "YES")
            widget.grid() if visible else widget.grid_remove()
            widget.configure(state="normal" if self.variables[q + "_enabled"].get() == "YES" else "disabled")
        if self.compact:
            for key in ("mode", "maximum"):
                self.field_rows[key].grid_remove() if transient else self.field_rows[key].grid()
            self.note.grid_remove()
        self.note.configure(text=("Physical-time runs use the Physical time and averaging controls. The elapsed-time cap still applies."
            if transient else ("All selected coefficients and active residuals must pass. Each check saves a restart checkpoint; a budget exit is reported separately."
            if accuracy else "SU2 uses the residual/Cauchy settings below. The elapsed-time and iteration caps are hard limits, not convergence tests.")))

    def snapshot(self):
        values = {key: var.get() for key, var in self.variables.items()}
        if self.run_values["TIME_DOMAIN"].get() == "YES":
            values["mode"] = "SU2 criteria"
        return values

    def destroy_traces(self, event):
        if event.widget is self:
            for var, token in self.traces:
                var.trace_remove("write", token)

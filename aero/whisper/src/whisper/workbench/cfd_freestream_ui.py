"""Human-readable selection of SU2's freestream initialization method."""
import tkinter as tk
from tkinter import ttk


class FreestreamControls(ttk.Frame):
    def __init__(self, parent, solver, initialization, on_change, thermodynamic_input=None, *, help_button=None):
        super().__init__(parent)
        self.solver = solver
        self.initialization = initialization
        self.on_change = on_change
        self.thermodynamic_input = thermodynamic_input
        self.selection = tk.StringVar(master=self)
        self.note = tk.StringVar(master=self)
        title = ttk.Frame(self)
        title.grid(row=0, column=0, columnspan=2, sticky="w")
        ttk.Label(title, text="Define freestream using").pack(side="left")
        if help_button:
            help_button(title, "INIT_OPTION", 0, column=None)
        self.reynolds = ttk.Radiobutton(self, text="Reynolds number", value="REYNOLDS",
                                       variable=self.selection, command=self._select)
        self.reynolds.grid(row=1, column=0, sticky="w", pady=3)
        self.conditions = ttk.Radiobutton(self, text="Freestream conditions", value="TD_CONDITIONS",
                                         variable=self.selection, command=self._select)
        self.conditions.grid(row=1, column=1, sticky="w", padx=(12, 0), pady=3)
        if not help_button:
            ttk.Label(self, textvariable=self.note, wraplength=440).grid(
                row=2, column=0, columnspan=2, sticky="w", pady=(0, 6))
        watched = (solver, initialization) + ((thermodynamic_input,) if thermodynamic_input is not None else ())
        self.traces = [(variable, variable.trace_add("write", self._update)) for variable in watched]
        self.bind("<Destroy>", self._destroy)
        self._update()

    def _select(self):
        self.initialization.set(self.selection.get())

    def _update(self, *_args):
        viscous = self.solver.get() in {"NAVIER_STOKES", "RANS"}
        reynolds = viscous and self.initialization.get() == "REYNOLDS"
        self.selection.set("REYNOLDS" if reynolds else "TD_CONDITIONS")
        self.reynolds.configure(state="normal" if viscous else "disabled")
        if not viscous:
            note = "Euler ignores viscosity, so Reynolds number has no effect. Use freestream conditions; select Navier–Stokes or RANS to use Reynolds number."
        elif reynolds:
            note = "Enter Re, Reynolds length, Mach and temperature. SU2 derives density and pressure using its viscosity model. Re alone does not define the flow."
        else:
            note = "Enter Mach, pressure and temperature. SU2 determines the viscous flow state using its viscosity model. Re input is inactive."
        if self.thermodynamic_input is not None and self.thermodynamic_input.get() == "DENSITY_FS":
            if reynolds:
                note = "Pressure and density first determine temperature. SU2 then derives the final density and pressure from Re, Reynolds length, Mach and its viscosity model. Temperature input is normally simpler."
            elif viscous:
                note = "Enter Mach, pressure and density. SU2 derives temperature and the viscous flow state using its gas and viscosity models. Re input is inactive."
        self.note.set(note)
        if self.solver.get() == "INC_RANS":
            self.conditions.configure(state="disabled")
            self.note.set("Incompressible flow uses speed, density and dynamic viscosity. Reynolds number is derived from these inputs and reference length.")
        else:
            self.conditions.configure(state="normal")
        self.on_change(reynolds)

    def _destroy(self, event):
        if event.widget is self:
            for variable, trace in self.traces:
                variable.trace_remove("write", trace)

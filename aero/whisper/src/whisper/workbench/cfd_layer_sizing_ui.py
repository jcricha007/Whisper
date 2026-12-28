"""Live sizing for an external near-wall mesh. No solver or mesher is launched."""
from __future__ import annotations

import math
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, ttk

from .cfd_form_ui import ParameterPage, WrappingRow
from .cfd_layer_sizing import (DEFAULT_PLAN, LOG, MANUAL, METHODS, NODE, RUN, compare_wall,
                               correction_factor, corrective_plan, size_layers, wall_stats)


class LayerSizingWindow(tk.Toplevel):
    def __init__(self, parent):
        super().__init__(parent)
        self.owner = parent
        self.host = parent.host if parent.embedding is None else None
        self.title("Boundary-layer sizing  ·  target y+")
        self.geometry("680x650")
        self.minsize(430, 360)
        self.transient(parent.winfo_toplevel())
        self.run = getattr(getattr(self.host, "run3d_frame", None), "inputs", {})
        saved = getattr(self.host, "_layer_sizing", None)
        initial = saved or dict(DEFAULT_PLAN, source=RUN if self.run else MANUAL,
                                growth=parent.settings["layer_growth"].get() or "1.2")
        self.inputs = {key: tk.StringVar(self, value) for key, value in initial.items()}
        self.preview = tk.StringVar(self)
        self.status = tk.StringVar(self)
        self.guidance = tk.StringVar(self)
        self.actual = tk.StringVar(self)
        self.revised = self.checked_table = None
        self.actions = actions = WrappingRow(self)
        actions.pack(side="bottom", fill="x", padx=10, pady=8)

        def button(text, command):
            return actions.add(ttk.Button(actions, text=text, command=command))

        self.apply_button = button("Save plan to draft", self.apply)
        self.copy_button = button("Copy sizing", self.copy)
        self.export_button = button("Export layers…", self.export)
        self.check_button = button("Check loaded y+", self.check_wall)
        self.coverage_button = button("Check SU2 coverage…", self.coverage)
        self.revise_button = button("Export correction…", self.export_correction)
        self.send_button = button("OpenCFD settings…", self.transfer)
        button("Close", self.destroy)
        page = ParameterPage(self)
        page.pack(fill="both", expand=True)
        form = ttk.Frame(page.form, padding=7)
        page.add(form, 0)
        form.columnconfigure(1, weight=1)
        labels = []

        def note(row, **options):
            label = ttk.Label(form, wraplength=590, justify="left", **options)
            label.grid(row=row, column=0, columnspan=2, sticky="ew", pady=5)
            labels.append(label)

        note(0, text="Plan an external turbulent mesh. Native Gmsh still generates tetrahedra. "
                     "Saving updates the draft only and leaves geometry, results and solver settings unchanged.")
        self.fields = {}
        for row, (key, text, options) in enumerate((
                ("source", "Flow conditions", (RUN, MANUAL) if self.run else (MANUAL,)),
                ("reynolds", "Re at sizing length", ()),
                ("length", "Sizing length x (m)", ()),
                ("method", "Wall treatment", METHODS),
                ("target", "Target y+", ()),
                ("growth", "Layer growth ratio", ()),
                ("count", "Layer count (blank for auto)", ())), 1):
            ttk.Label(form, text=text).grid(row=row, column=0, sticky="w", padx=(0, 10), pady=3)
            if options:
                field = ttk.Combobox(form, textvariable=self.inputs[key], state="readonly", values=options)
            else:
                field = ttk.Entry(form, textvariable=self.inputs[key])
            field.grid(row=row, column=1, sticky="ew")
            self.fields[key] = field

        self.fields["method"].bind("<<ComboboxSelected>>", self._suggest)
        note(8, textvariable=self.guidance)
        ttk.Separator(form).grid(row=9, column=0, columnspan=2, sticky="ew", pady=4)
        note(10, textvariable=self.preview)
        if self.host:
            ttk.Label(form, text="Actual first layer (mm)").grid(row=11, column=0, sticky="w", pady=3)
            ttk.Entry(form, textvariable=self.actual).grid(row=11, column=1, sticky="ew")
            note(12, text="Optional for Check loaded y+. Enter only a uniform height measured on the "
                          "solved mesh. Confirm the same flow, wall treatment and wall selection.")
        note(13, textvariable=self.status)
        note(14, text="To save a corrected SU2 mesh, specify the depth to redistribute, then use Check SU2 "
                      "coverage and Match loaded y+. Keep the outer interface fixed. "
                      "Smooth turbulent flat plate, local friction. Automatic count covers the estimated "
                      "boundary layer. Curvature, shocks, heating and separation can change wall shear. "
                      "Inspect layer survival, then check solved wall y+ across the surface.")
        form.bind("<Configure>", lambda e: [label.configure(wraplength=max(300, e.width-24)) for label in labels])
        observed = [*self.inputs.values(), *self.run.values(), parent.settings["first_layer_height_mm"], self.actual]
        if self.host:
            observed.append(self.host.view_table_frame.message)
        self.traces = [(var, var.trace_add("write", self.refresh)) for var in observed]
        self.bind("<Destroy>", self._release, add="+")
        self.refresh()

    def _release(self, event):
        if event.widget is self:
            for variable, token in self.traces:
                variable.trace_remove("write", token)
            self.traces.clear()

    def _suggest(self, event):
        self.inputs["target"].set("50" if self.inputs["method"].get() == LOG else "1")

    def values(self):
        return {key: var.get().strip() for key, var in self.inputs.items()}

    def refresh(self, *_):
        values = self.values()
        self.status.set("")
        self.revised = self.checked_table = None
        self.revise_button.configure(state="disabled")
        manual = values["source"] == MANUAL
        self.fields["reynolds"].configure(state="normal" if manual else "disabled")
        guidance = ("Use 30–300 only with a compatible wall function." if values["method"] == LOG
                    else "Aim for y+ at or below 1. Choose a lower value for margin.")
        run = {k: v.get() for k, v in self.run.items()}
        if not manual and run.get("SOLVER") == "RANS" and run.get("INIT_OPTION") == "REYNOLDS":
            guidance += " Blank x uses the Reynolds reference length from 3D Run."
        else:
            guidance += " Enter x in metres from the leading edge."
        self.guidance.set(guidance)
        self.plan = None
        try:
            p = self.plan = size_layers(run, values)
        except ValueError as exc:
            self.preview.set(str(exc))
        else:
            location = "First node" if p.method == NODE else "First centre"
            lines = [f"{p.basis}    ·    x = {p.length_m:.5g} m    ·    Re = {p.reynolds:.5g}",
                     f"{p.method}    ·    target y+ {p.target:g}    ·    local Cf {p.friction:.4g}",
                     f"{location} {p.distance_mm*1000:.5g} µm    ·    First layer {p.first_mm:.8g} mm",
                     f"{p.count} layers    ·    Growth {p.growth:g}    ·    Last layer {p.last_mm:.6g} mm",
                     f"Total {p.total_mm:.7g} mm    ·    Estimated boundary layer {p.delta_mm:.6g} mm"]
            try:
                current = float(self.owner.settings["first_layer_height_mm"].get())
                estimate = p.target * current / p.first_mm
                if math.isfinite(estimate) and estimate > 0 and not self.owner.legacy_values:
                    lines.append(f"Draft {current:.5g} mm would give y+ ≈ {estimate:.4g} under this model.")
            except (ValueError, OverflowError):
                pass
            self.preview.set("\n".join([*lines, *p.warnings]))
        for widget, enabled in ((self.apply_button, self.host is not None),
                                (self.copy_button, True), (self.export_button, True),
                                (self.check_button, self.host is not None),
                                (self.coverage_button, values["method"] == NODE),
                                (self.send_button, values["method"] != NODE)):
            widget.configure(state="normal" if self.plan and enabled else "disabled")
        return self.plan

    def apply(self):
        plan = self.refresh()
        if not plan or not self.host:
            return
        if self.owner.legacy_values or self.owner.process is not None or self.owner._busy():
            self.status.set("Finish the active task or confirm legacy units before updating the draft.")
            return
        self.host._layer_sizing = self.values()
        for key, value in plan.mesh_fields().items():
            self.owner.settings[key].set(value)
        self.owner.message.set(f"External layer plan saved. First {plan.first_mm:.6g} mm, "
                               f"{plan.count} layers, total {plan.total_mm:.6g} mm. Gmsh remains tetrahedral.")
        self.status.set("Plan saved. Save the CFD session to keep it. Recalculate after changing the flow.")

    def copy(self):
        plan = self.refresh()
        if plan:
            self.clipboard_clear()
            self.clipboard_append("External mesh estimate only\n" + self.preview.get())
            self.status.set("Sizing copied.")

    def export(self):
        plan = self.refresh()
        if not plan:
            return
        path = filedialog.asksaveasfilename(parent=self, title="Export layer plan to a new file",
                                           initialfile="layer-plan.json", defaultextension=".json",
                                           filetypes=[("Layer plan", "*.json")], confirmoverwrite=False)
        if path:
            try:
                if plan != self.refresh():
                    raise ValueError("Inputs changed. Review the new estimate before exporting.")
                plan.export(Path(path))
                self.status.set(f"Saved {plan.count} requested layers in metres to {path}")
            except FileExistsError:
                self.status.set("Choose a new filename. The existing file is unchanged.")
            except (ValueError, OSError) as exc:
                self.status.set(str(exc))

    def check_wall(self):
        plan = self.refresh()
        if plan:
            table = self.host.view_table_frame.table
            message = ""
            try:
                message = compare_wall(table, plan) + "\n"
                stats, _ = wall_stats(table)
                factor = correction_factor(plan, stats.minimum, stats.maximum)
                if factor is None:
                    message += "Keep the spacing. Confirm coverage and convergence."
                else:
                    message += (f"At fixed shear try {factor:.5g} × the achieved height. "
                                + ("Respect both log-layer bounds." if plan.method == LOG else
                                   "This aims for 90% of target at the peak."))
                    if self.actual.get().strip():
                        p = self.revised = corrective_plan(table, plan, self.actual.get())
                        self.checked_table = table
                        message += (f"\nRevised first {p.first_mm:.8g} mm, auto count {p.count}, "
                                    f"growth {p.growth:g}, total {p.total_mm:.6g} mm. " + " ".join(p.warnings))
                        self.revise_button.configure(state="normal")
            except ValueError as exc:
                message += str(exc)
            self.status.set(message)

    def export_correction(self):
        revised, table = self.revised, self.checked_table
        if revised is None:
            return
        path = filedialog.asksaveasfilename(parent=self, title="Export corrected request to a new file",
                                            initialfile="corrected-layers.json", defaultextension=".json",
                                            confirmoverwrite=False)
        if not path:
            return
        if revised is not self.revised or table is not self.host.view_table_frame.table:
            self.refresh()
            self.status.set("Inputs or results changed. Check loaded y+ again.")
            return
        try:
            revised.export(Path(path))
            self.status.set(f"Saved correction to {path}. Regenerate and solve again to check y+.")
        except (ValueError, OSError) as exc:
            self.status.set(str(exc))

    def coverage(self):
        from .cfd_layer_review_ui import LayerReviewWindow
        plan = self.refresh()
        if plan and plan.method == NODE:
            return LayerReviewWindow(self, plan=plan)

    def transfer(self):
        plan = self.refresh()
        if plan:
            try:
                fields = plan.open_cfd_fields()
            except ValueError as exc:
                self.status.set(str(exc))
                return
            from .cfd_layer_generate_ui import LayerGenerateWindow
            window = LayerGenerateWindow(self.owner, self.owner.source.get())
            for key, value in fields.items():
                window.values[key].set(value)
            return window

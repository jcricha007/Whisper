"""Desktop inspection and Linux execution client for the native ONERA campaign."""

import os
import tkinter as tk
from functools import partial
from pathlib import Path
from tkinter import filedialog, ttk
from .verify_ui import VerifyPage, actions, field, note

from whisper.qualification.native_wing import WingPlan, acquire_wing, inspect_wing
from whisper.qualification.wing_mesh_study import compare_wing_meshes, mesh_summary


def stage_progress(events, task_id, stage):
    events.put((task_id, "progress", "ONERA M6 — " + stage))


class WingPane(VerifyPage):
    def __init__(self, parent, owner):
        super().__init__(parent)
        self.owner = owner
        self.report = None
        self.path = None
        from .workspace_paths import path_field
        self.runtime = path_field(getattr(owner, "host", None), "opencfd", self, "/usr/lib/openfoam/openfoam2606")
        self.mode = tk.StringVar(master=self, value="mesh")
        self.treatment = tk.StringVar(master=self, value="wall_resolved")
        self.budget = tk.StringVar(master=self, value="1000")
        self.shrinker = tk.StringVar(master=self, value="medial_axis")
        self.level = tk.StringVar(master=self, value="4")
        setup = self.group("ONERA M6 · native layers and transonic Cp", 0, span=2)
        field(setup, "OpenCFD root", self.runtime)
        note(setup, "Sharp trailing edge, OpenCFD v2606 and SST. Review layer coverage and all seven Cp stations.")
        if os.name == "nt":
            note(setup, "Run the validation script in WSL, then open the saved campaign here.")
        run = self.group("Campaign setup", 1)
        field(run, "Action", self.mode, choices=("mesh", "solve"))
        field(run, "Iterations", self.budget, choices=("100", "400", "1000", "3000"))
        layers = self.group("Boundary layers", 1, 1)
        field(layers, "Wall treatment", self.treatment, choices=("wall_resolved", "wall_function"))
        field(layers, "Layer shrinker", self.shrinker, choices=("medial_axis", "displacement_laplacian"))
        field(layers, "Surface level", self.level, choices=("4", "5", "6"))
        buttons = actions(run, ("Run native campaign", self.run), ("Open saved M6 campaign", self.open_results))
        if os.name == "nt":
            buttons["Run native campaign"].state(["disabled"])
        results = self.group("Campaign results", 2, span=2)
        self.summary = tk.StringVar(master=self, value="No campaign opened.")
        note(results, variable=self.summary)
        actions(results, ("Inspect span / Cp plots", self.plot), ("Compare layer shrinker", self.compare),
                ("Review readiness", self.readiness))
        self.finish()

    def run(self):
        if self.owner.closed or self.owner.running:
            return
        path = self.owner.output("Save a new native ONERA M6 campaign")
        if not path:
            return
        plan = WingPlan(
            runtime={"root": self.runtime.get()},
            mode=self.mode.get(),
            wall_treatment=self.treatment.get(),
            iterations=int(self.budget.get()),
            layer_shrinker=self.shrinker.get(),
            surface_level=int(self.level.get()),
        )
        self.owner.task(
            partial(
                acquire_wing,
                path,
                plan,
                cancel=self.owner.cancel,
                progress=partial(
                    stage_progress, self.owner.events, self.owner.task_id + 1
                ),
            ),
            partial(self.show, Path(path)),
        )

    def open_results(self):
        if self.owner.closed or self.owner.running:
            return
        path = filedialog.askdirectory(
            parent=self, title="Sealed native ONERA M6 campaign"
        )
        if path:
            self.owner.task(partial(inspect_wing, path), partial(self.show, Path(path)))

    def show(self, path, report):
        self.path = path
        self.report = report
        if report.get("mode") == "mesh":
            from .workspace_paths import offer_wing_mesh
            offer_wing_mesh(self.owner, path)
        failed = ", ".join(k for k, v in report["gates"].items() if not v)
        mesh = mesh_summary(report)
        self.summary.set(
            f"Execution: {report['execution']}. Mesh screening: {mesh['mesh_screening']}. "
            f"Qualification: {report['numerical_qualification']}. Failed or missing gates: {failed}. Physical validation: not assessed."
        )

    def readiness(self):
        from whisper.qualification.wing_readiness import review_wing_readiness
        if self.owner.closed or self.owner.running:
            return
        if self.path is None:
            self.owner.message.set("Open an M6 capture first.")
            return
        self.owner.task(partial(review_wing_readiness, self.path), self._show_readiness)

    def _show_readiness(self, report):
        show_readiness(self, self.path, report)

    def compare(self):
        if self.owner.closed or self.owner.running:
            return
        if self.path is None:
            self.owner.message.set("Open the candidate M6 campaign first.")
            return
        baseline = filedialog.askdirectory(
            parent=self, title="Baseline with the other layer shrinker"
        )
        if not baseline:
            return
        output = self.owner.output("Save a new portable wing mesh comparison")
        if output:
            self.owner.task(
                partial(
                    compare_wing_meshes,
                    baseline,
                    self.path,
                    output,
                    cancel=self.owner.cancel,
                ),
                self._show_comparison,
            )

    def _show_comparison(self, report):
        window = tk.Toplevel(self)
        window.title("WHISPER | Layer shrinker comparison")
        ttk.Label(
            window, text="Mesh screening only. Wing qualification remains blocked."
        ).pack(anchor="w", padx=8, pady=8)
        frame = ttk.Frame(window)
        frame.pack(fill="both", expand=True, padx=8, pady=8)
        table = ttk.Treeview(
            frame,
            columns=("metric", "baseline", "candidate"),
            show="headings",
            height=14,
        )
        for name in ("metric", "baseline", "candidate"):
            table.heading(name, text=name.capitalize())
            table.column(name, width=270 if name == "metric" else 200)
        scroll = ttk.Scrollbar(frame, orient="vertical", command=table.yview)
        table.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        table.pack(side="left", fill="both", expand=True)
        table.insert(
            "",
            "end",
            values=(
                "Shrinker",
                report["baseline_shrinker"],
                report["candidate_shrinker"],
            ),
        )
        for key in (
            "mesh_screening",
            "native_wall_faces",
            "unsupported_wall_faces",
            "y_plus_assessed",
        ):
            table.insert(
                "",
                "end",
                values=(
                    key.replace("_", " "),
                    report["baseline"][key],
                    report["candidate"][key],
                ),
            )
        for key in report["baseline"]["gates"]:
            table.insert(
                "",
                "end",
                values=(
                    key.replace("_", " "),
                    report["baseline"]["gates"][key],
                    report["candidate"]["gates"][key],
                ),
            )
        old = {tuple(r["span_bounds"]): r for r in report["baseline"]["regions"]}
        new = {tuple(r["span_bounds"]): r for r in report["candidate"]["regions"]}
        for bounds in sorted(old.keys() | new.keys()):
            a = (
                f"{old[bounds]['layer_area_fraction']:.2%}"
                if bounds in old
                else "missing"
            )
            b = (
                f"{new[bounds]['layer_area_fraction']:.2%}"
                if bounds in new
                else "missing"
            )
            table.insert(
                "",
                "end",
                values=(
                    f"Span {list(bounds)}: ≥10 layers",
                    a,
                    b,
                ),
            )

    def plot(self):
        if self.owner.closed or self.owner.running:
            return
        if self.path is None:
            self.owner.message.set("Open a native M6 campaign first.")
            return
        self.owner.task(partial(inspect_wing, self.path), self._plot)

    def _plot(self, report):
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.figure import Figure

        window = tk.Toplevel(self)
        window.title("WHISPER | ONERA M6 | native evidence")
        window.geometry("1200x850")
        ttk.Label(
            window,
            text="Diagnostic view — qualification "
            + report["numerical_qualification"]
            + "; experimental geometry difference retained",
        ).pack(anchor="w")
        figure = Figure(figsize=(12, 8), layout="constrained")
        axes = figure.subplots(2, 4).ravel()
        wall = report.get("wall")
        if wall:
            regions = wall["regions"][1:]
            xs = [sum(r["span_bounds"]) / 2 for r in regions]
            widths = [r["span_bounds"][1] - r["span_bounds"][0] for r in regions]
            axes[0].bar(
                xs,
                [r["layer_area_fraction"] for r in regions],
                width=widths,
                label="≥10 actual layers",
            )
            axes[0].plot(
                list(xs),
                [r["wall_compliant_area_fraction"] for r in regions],
                "o-",
                label="layers + y+",
            )
            axes[0].axhline(0.99, color="k", linestyle="--")
            axes[0].set_ylim(0, 1.05)
            axes[0].set_title("Full physical semispan bins")
            axes[0].set_ylabel("Area fraction")
            axes[0].set_xlabel("y / full physical semispan")
            axes[0].set_xlim(0, 1)
            axes[0].legend(fontsize=7)
        else:
            axes[0].set_title("Wall evidence unavailable")
        if report.get("cp"):
            for axis, eta in zip(axes[1:], [0.2, 0.44, 0.65, 0.8, 0.9, 0.96, 0.99]):
                for s in report["cp"]["sections"]:
                    if s["eta"] != eta:
                        continue
                    axis.plot(*zip(*s["native"]), label="native " + s["side"])
                    axis.plot(
                        *zip(*s["reference"]),
                        "k.",
                        markersize=3,
                        label="TMR experiment" if s["side"] == "upper" else None,
                    )
                axis.set_title(f"Cp η={eta}")
                axis.set_xlabel("x / local chord")
                axis.invert_yaxis()
            axes[1].legend(fontsize=7)
        else:
            for axis in axes[1:]:
                axis.set_title("Cp unavailable")
                axis.set_axis_off()
        canvas = FigureCanvasTkAgg(figure, master=window)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)
        window._whisper_canvas = canvas


def show_readiness(pane, source, report):
    """Text-only child window; export always replays the source, never cached UI data."""
    from whisper.qualification.wing_readiness import export_wing_readiness
    window = tk.Toplevel(pane)
    window.title("WHISPER | M6 readiness review")
    window.geometry("900x620")
    ttk.Label(window, text="Evidence review only. Numerical qualification remains blocked.").pack(anchor="w", padx=8, pady=8)
    frame = ttk.Frame(window)
    frame.pack(fill="both", expand=True, padx=8)
    text = tk.Text(frame, wrap="word", width=100, height=24)
    scroll = ttk.Scrollbar(frame, command=text.yview)
    text.configure(yscrollcommand=scroll.set)
    scroll.pack(side="right", fill="y")
    text.pack(fill="both", expand=True)
    lines = ["NEXT: " + report["next_action"]["title"], report["next_action"]["action"], ""]
    for check in report["checks"]:
        lines.extend([check["status"].upper() + " | " + check["title"], check["action"], ""])
    lines.append("SPAN REGIONS (may overlap; do not sum areas)")
    for region in report["span_regions"]:
        lines.append(f"{region['span_bounds']}: {region['status']}; coverage {region['layer_area_fraction']:.2%}; required 99%; shortfall {region['area_shortfall_m2']:.6g} m2")
    for name, error in report["evidence_errors"].items():
        lines.append(name + ": " + error)
    text.insert("1.0", "\n".join(lines))
    text.configure(state="disabled")

    owner = pane.owner

    def export():
        if owner.closed or owner.running:
            return
        output = owner.output("Save a portable M6 readiness review")
        if output:
            def completed(_):
                # A separately closable study pane may be gone while its owner
                # finishes the export. Never dereference the disposed child.
                if not owner.closed and owner.message is not None:
                    owner.message.set("Readiness review exported with source evidence and checks.csv: " + str(output))
            owner.task(partial(export_wing_readiness, source, output, cancel=owner.cancel), completed)
    ttk.Button(window, text="Export portable review...", command=export).pack(side="left", padx=8, pady=8)
    ttk.Button(window, text="Close", command=window.destroy).pack(side="right", padx=8, pady=8)
    return window

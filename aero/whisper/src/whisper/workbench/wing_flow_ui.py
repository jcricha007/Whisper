"""Desktop client for saved-mesh flow and matched iteration evidence."""

import os
import tkinter as tk
from functools import partial
from pathlib import Path
from tkinter import filedialog, ttk
from .verify_ui import VerifyPage, actions, field, note, scroll_table

from whisper.qualification.wing_flow import (
    WingFlowPlan,
    compare_wing_flows,
    inspect_wing_flow,
    inspect_wing_flow_comparison,
    run_wing_flow,
)

from .wing_ui import WingPane, stage_progress


class WingFlowPane(VerifyPage):
    def __init__(self, parent, owner):
        super().__init__(parent)
        self.owner = owner
        self.path = self.report = self.comparison = None
        from .workspace_paths import path_field
        self.source = path_field(getattr(owner, "host", None), "m6_mesh", self)
        self.budget = tk.StringVar(master=self, value="1000")
        self.diagnostic = tk.BooleanVar(master=self, value=False)
        self.summary = tk.StringVar(
            master=self, value="Select a saved mesh, or open a flow result."
        )
        setup = self.group("M6 flow · saved mesh", 0, span=2)
        field(setup, "Saved mesh", self.source, browse=self.browse)
        field(setup, "Iterations", self.budget, choices=("400", "1000", "2000", "4000", "8000"))
        ttk.Checkbutton(setup, text="Diagnostic run with blocked layer or extended mesh checks",
                        variable=self.diagnostic).pack(anchor="w", pady=3)
        note(setup, "Each run starts at time zero on a mesh-only M6 capture or an exported M6 mesh study case.")
        if os.name == "nt":
            note(setup, "Use Test-WHISPER-WingFlow.ps1 to run the solver, then open the saved result here.")
        self.buttons = actions(setup, ("Run saved mesh", self.run), ("Open flow result", self.open),
                               ("Flow-budget studies", self.studies))
        if os.name == "nt":
            self.buttons["Run saved mesh"].state(["disabled"])
        comparison = self.group("Compare runs", 1)
        self.buttons.update(actions(comparison, ("Compare longer run", self.compare),
                                    ("Open comparison", self.open_comparison)))
        inspect = self.group("Inspect flow", 1, 1)
        self.buttons.update(actions(inspect, ("Plot coefficient histories", self.plot),
                                    ("Inspect span / Cp", self.plot_native), ("Review readiness", self.readiness)))
        results = self.group("Flow comparison", 2, span=2)
        note(results, variable=self.summary)
        self.table = scroll_table(results, [(key, key.capitalize(), 100)
            for key in ("quantity", "baseline", "longer", "change", "limit", "status")], height=5)
        self.finish()
        self.bind("<Destroy>", self.destroyed, add="+")

    def studies(self):
        if not self.available():
            return
        from .wing_flow_study_ui import WingFlowStudyPane
        window = getattr(self, '_study_window', None)
        if window is not None and window.winfo_exists():
            window.lift()
            return
        window = self._study_window = tk.Toplevel(self)
        window.title('WHISPER | M6 flow-budget studies')
        window.geometry('1000x720')
        pane = WingFlowStudyPane(window, self.owner)
        pane.pack(fill='both', expand=True)
        from whisper.branding import apply_tk_brand
        apply_tk_brand(pane)
        if self.source.get():
            pane.source.set(self.source.get())

    def readiness(self):
        from whisper.qualification.wing_readiness import review_wing_readiness
        from .wing_ui import show_readiness
        if self.owner.closed or self.owner.running:
            return
        if self.path is None:
            self.owner.message.set("Open a saved-mesh flow result first.")
            return
        source = self.path
        self.owner.task(partial(review_wing_readiness, source),
                        lambda report: show_readiness(self, source, report))

    def destroyed(self, event):
        if event.widget is self:
            for name in ("source", "budget", "diagnostic", "summary"):
                setattr(self, name, None)
            self.owner = self.buttons = self.table = None

    def available(self):
        return not self.owner.closed and not self.owner.running

    def browse(self):
        if self.available():
            path = filedialog.askdirectory(
                parent=self, title="Saved mesh-only M6 capture"
            )
            if path:
                self.source.set(path)

    def run(self):
        if not self.available() or os.name == "nt":
            return
        if not self.source.get():
            self.owner.message.set("Choose a saved mesh first.")
            return
        output = self.owner.output("Save a new flow run on this mesh")
        if output:
            request = WingFlowPlan(
                iterations=int(self.budget.get()), diagnostic=self.diagnostic.get()
            )
            self.owner.task(
                partial(
                    run_wing_flow,
                    self.source.get(),
                    output,
                    request,
                    cancel=self.owner.cancel,
                    progress=partial(
                        stage_progress, self.owner.events, self.owner.task_id + 1
                    ),
                ),
                partial(self.show, Path(output)),
            )

    def open(self):
        if self.available():
            path = filedialog.askdirectory(parent=self, title="Saved-mesh flow result")
            if path:
                self.owner.task(
                    partial(inspect_wing_flow, path), partial(self.show, Path(path))
                )

    def show(self, path, report):
        self.path, self.report, self.comparison = path, report, None
        self.table.delete(*self.table.get_children())
        history = report["native"]["history"]
        if history:
            for name, value in history["tail_mean"].items():
                self.table.insert(
                    "", "end", values=(name, f"{value:.8g}", "", "", "", "tail mean")
                )
        failed = ", ".join(k for k, v in report["native"]["gates"].items() if not v)
        self.summary.set(
            f"{path}\n{report['iterations_requested']} iterations; {report['mode']}; execution {report['execution']}. "
            f"Source mesh screen: {report['mesh_screening']['mesh_screening']}.\n"
            f"Failed or missing gates: {failed}. Numerical qualification blocked; physical validation not assessed."
        )

    def compare(self):
        if not self.available():
            return
        if self.path is None:
            self.owner.message.set("Open the baseline flow result first.")
            return
        longer = filedialog.askdirectory(
            parent=self, title="Longer flow run on the identical saved mesh"
        )
        if not longer:
            return
        output = self.owner.output("Save portable iteration comparison and CSV")
        if output:
            self.owner.task(
                partial(
                    compare_wing_flows,
                    self.path,
                    longer,
                    output,
                    cancel=self.owner.cancel,
                ),
                partial(self.show_comparison, Path(output)),
            )

    def open_comparison(self):
        if self.available():
            path = filedialog.askdirectory(
                parent=self, title="Saved flow-budget comparison"
            )
            if path:
                self.owner.task(
                    partial(inspect_wing_flow_comparison, path),
                    partial(self.show_comparison, Path(path)),
                )

    def show_comparison(self, path, report):
        self.path = self.report = None
        self.comparison = (path, report)
        self.table.delete(*self.table.get_children())
        for row in report["coefficients"]:
            self.table.insert(
                "",
                "end",
                values=(
                    row["coefficient"],
                    *(
                        f"{row[k]:.8g}"
                        for k in (
                            "baseline_tail_mean",
                            "longer_tail_mean",
                            "signed_change",
                            "effective_limit",
                        )
                    ),
                    "within limit" if row["within_limit"] else "exceeds limit",
                ),
            )
        failed = ", ".join(k for k, v in report["gates"].items() if not v) or "none"
        self.summary.set(
            f"{path}\n{report['baseline_iterations']} → {report['longer_iterations']} iterations; "
            f"iteration sensitivity {report['iteration_sensitivity']}; failed gates: {failed}.\n"
            "Coefficient limits: max(0.5% of baseline magnitude, 1e-6). Numerical qualification blocked; grid/domain studies remain open."
        )

    def plot(self):
        if not self.available():
            return
        if self.comparison:
            path = self.comparison[0]

            def paired_histories():
                inspect_wing_flow_comparison(path)
                reports = [
                    inspect_wing_flow(path / name) for name in ("baseline", "longer")
                ]
                return [(f"{r['iterations_requested']} iterations", r) for r in reports]

            self.owner.task(
                paired_histories,
                self._plot,
            )
        elif self.path:
            self.owner.task(
                partial(inspect_wing_flow, self.path),
                lambda r: self._plot([("flow", r)]),
            )
        else:
            self.owner.message.set("Open a flow result or comparison first.")

    def _plot(self, reports):
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.figure import Figure

        window = tk.Toplevel(self)
        window.title("WHISPER | Saved-mesh coefficient histories")
        ttk.Label(
            window,
            text="Full retained histories; stable coefficients alone do not qualify the wing.",
        ).pack(anchor="w")
        figure = Figure(figsize=(10, 7), layout="constrained")
        for axis, quantity in zip(figure.subplots(3, 1), ("cd", "cl", "cm")):
            for label, report in reports:
                history = report["native"]["history"]
                if history:
                    axis.plot(
                        [r["iteration"] for r in history["rows"]],
                        [r[quantity] for r in history["rows"]],
                        label=label,
                    )
            axis.set_ylabel(quantity.upper())
            axis.set_xlabel("Iteration")
            if axis.lines:
                axis.legend()
        canvas = FigureCanvasTkAgg(figure, master=window)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)
        window._whisper_canvas = canvas

    def plot_native(self):
        if not self.available():
            return
        path = self.comparison[0] / "longer" if self.comparison else self.path
        if path:
            self.owner.task(
                partial(inspect_wing_flow, path),
                lambda r: WingPane._plot(self, r["native"]),
            )
        else:
            self.owner.message.set("Open a flow result or comparison first.")

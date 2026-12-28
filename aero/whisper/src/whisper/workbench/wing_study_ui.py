"""Thin Tk client for the persistent native wing study service."""

import os
import tkinter as tk
from functools import partial
from pathlib import Path
from tkinter import filedialog, ttk
from .verify_ui import VerifyPage, actions, field, note, scroll_table

from whisper.qualification.wing_study import (
    WingStudyPlan,
    advance_wing_study,
    export_wing_study,
    export_wing_study_case,
    import_wing_study_case,
    inspect_wing_study,
    prepare_wing_study,
    recover_wing_study,
    retry_wing_study_case,
)

from .wing_ui import stage_progress


class WingStudyPane(VerifyPage):
    def __init__(self, parent, owner):
        super().__init__(parent)
        self.owner = owner
        self.path = None
        self.report = None
        self.readonly = False
        from .workspace_paths import path_field
        self.runtime = path_field(getattr(owner, "host", None), "opencfd", self, "/usr/lib/openfoam/openfoam2606")
        self.levels = tk.StringVar(master=self, value="4")
        self.shrinkers = tk.StringVar(master=self, value="both")
        self.treatment = tk.StringVar(master=self, value="wall_resolved")
        self.summary = tk.StringVar(
            master=self,
            value="Prepare or open a study. No native run starts during preparation.",
        )
        setup = self.group("M6 mesh study · OpenCFD", 0, span=2)
        field(setup, "OpenCFD root", self.runtime)
        note(setup, "Prepare one to six mesh cases. A refinement level alone cannot establish grid independence.")
        if os.name == "nt":
            note(setup, "Acquire cases in WSL or import existing captures. Snapshots are read-only.")
        options = self.group("Mesh settings", 1)
        field(options, "Surface levels", self.levels, choices=("4", "4,5", "4,5,6", "5", "6"))
        field(options, "Layer shrinkers", self.shrinkers, choices=("both", "medial_axis", "displacement_laplacian"))
        field(options, "Wall treatment", self.treatment, choices=("wall_resolved", "wall_function"))
        workflow = self.group("Study controls", 1, 1)
        self.buttons = actions(workflow, ("Prepare study", self.prepare), ("Open study / snapshot", self.open))
        self.buttons.update(actions(workflow, ("Run next / recover", self.advance),
                                    ("Refresh evidence", self.refresh), ("Recover interruption", self.recover)))
        if os.name == "nt":
            self.buttons["Run next / recover"].state(["disabled"])
        results = self.group("Study cases", 2, span=2)
        note(results, variable=self.summary)
        self.table = scroll_table(results, [
            ("case", "Case", 195), ("state", "State", 85), ("attempts", "Attempts", 75),
            ("screening", "Last mesh screen", 130), ("cells", "Cells", 85), ("failures", "Failures", 195)], height=5)
        self.buttons.update(actions(results, ("Import selected case", self.import_case),
                                    ("Retry selected case", self.retry), ("Export selected mesh for flow", self.export_case),
                                    ("Export snapshot + CSV", self.export)))
        self.finish()
        self.table.bind("<<TreeviewSelect>>", self.selected)
        self.bind("<Destroy>", self.destroyed, add="+")

    def available(self, *, write=False):
        if self.owner.closed or self.owner.running:
            return False
        if write and (self.path is None or self.readonly):
            self.owner.message.set(
                "Open a working study first. Exported snapshots are read-only."
            )
            return False
        return True

    def show(self, path, report):
        self.path, self.report = Path(path), report
        self.readonly = (self.path / "receipt.json").exists()
        self.table.delete(*self.table.get_children())
        for row in report["cases"]:
            mesh = (row["mesh"] or {}).get("mesh") or {}
            self.table.insert(
                "",
                "end",
                iid=row["name"],
                values=(
                    row["name"],
                    row["status"],
                    row["attempts"],
                    row["mesh_screening"],
                    mesh.get("cells", ""),
                    ", ".join(row["failed_gates"]) or row["error"] or "",
                ),
            )
        self.summary.set(
            f"{self.path}\n{report['captured_cases']}/{report['total_cases']} captured; study {report['status']}; "
            f"mesh screening {report['mesh_screening']}. Numerical qualification blocked; physical validation not assessed."
        )

    def prepare(self):
        if not self.available():
            return
        path = self.owner.output("Prepare a new mesh investigation")
        if not path:
            return
        shrinkers = (
            ["medial_axis", "displacement_laplacian"]
            if self.shrinkers.get() == "both"
            else [self.shrinkers.get()]
        )
        plan = WingStudyPlan(
            runtime={"root": self.runtime.get()},
            surface_levels=[int(v) for v in self.levels.get().split(",")],
            layer_shrinkers=shrinkers,
            wall_treatment=self.treatment.get(),
        )
        self.owner.task(
            partial(prepare_wing_study, plan, path), partial(self.show, path)
        )

    def open(self):
        if not self.available():
            return
        path = filedialog.askdirectory(
            parent=self, title="Working wing study or sealed snapshot"
        )
        if path:
            self.owner.task(partial(inspect_wing_study, path), partial(self.show, path))

    def refresh(self):
        if self.available() and self.path is not None:
            self.owner.task(
                partial(inspect_wing_study, self.path), partial(self.show, self.path)
            )

    def advance(self):
        if not self.available(write=True) or os.name == "nt":
            return
        self.owner.task(
            partial(
                advance_wing_study,
                self.path,
                cancel=self.owner.cancel,
                progress=partial(
                    stage_progress, self.owner.events, self.owner.task_id + 1
                ),
            ),
            partial(self.show, self.path),
        )

    def recover(self):
        if self.available(write=True):
            self.owner.task(
                partial(recover_wing_study, self.path), partial(self.show, self.path)
            )

    def name(self):
        selected = self.table.selection()
        if not selected:
            self.owner.message.set("Select a study case first.")
            return None
        return selected[0]

    def retry(self):
        if not self.available(write=True):
            return
        name = self.name()
        if name:
            self.owner.task(
                partial(retry_wing_study_case, self.path, name),
                partial(self.show, self.path),
            )

    def import_case(self):
        if not self.available(write=True):
            return
        name = self.name()
        if not name:
            return
        source = filedialog.askdirectory(
            parent=self, title="Matching sealed native M6 mesh capture"
        )
        if source:
            self.owner.task(
                partial(
                    import_wing_study_case,
                    self.path,
                    name,
                    source,
                    cancel=self.owner.cancel,
                ),
                partial(self.show, self.path),
            )

    def export(self):
        if not self.available(write=True):
            return
        output = self.owner.output("Export portable study and CSV tables")
        if output:
            # Keep the working study selected so a later run can resume it.
            self.owner.task(
                partial(export_wing_study, self.path, output, cancel=self.owner.cancel)
            )

    def export_case(self):
        if not self.available() or self.path is None:
            return
        name = self.name()
        if not name:
            return
        output = self.owner.output("Export selected mesh for saved-mesh flow")
        if output:
            self.owner.task(
                partial(
                    export_wing_study_case,
                    self.path,
                    name,
                    output,
                    cancel=self.owner.cancel,
                ),
                partial(self._offer_mesh, output),
            )

    def _offer_mesh(self, output, _report):
        from .workspace_paths import offer_wing_mesh
        offer_wing_mesh(self.owner, output)

    def selected(self, event=None):
        if self.report is None or not self.table.selection():
            return
        name = self.table.selection()[0]
        row = next(r for r in self.report["cases"] if r["name"] == name)
        mesh = row["mesh"] or {}
        regions = mesh.get("regions", [])
        details = [
            f"{r['span_bounds']}: {r['layer_area_fraction']:.1%}" for r in regions
        ]
        self.summary.set(
            name
            + "\n"
            + (row["error"] or "Layer area coverage: " + "; ".join(details))
            + "\nAttempts: "
            + "; ".join(f"{a['number']}: {a['status']}" for a in row["history"])
            + "\nMesh screening: "
            + row["mesh_screening"]
            + "; numerical qualification blocked."
        )

    def destroyed(self, event):
        if event.widget is self:
            for name in ("runtime", "levels", "shrinkers", "treatment", "summary"):
                setattr(self, name, None)
            self.owner = self.table = self.buttons = None

"""Desktop controls for the native plate acquisition and result review."""

from functools import partial
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog
from .verify_ui import VerifyPage, actions, field, note, scroll_table

from whisper.qualification.native_plate import PlatePlan, acquire_plate, inspect_plate, plot_data


def case_progress(queue, task_id, case):
    queue.put((task_id, "progress", "Solving native flat plate — " + case))


class PlatePane(VerifyPage):
    def __init__(self, parent, owner):
        super().__init__(parent)
        self.owner = owner
        self.path = None
        from .workspace_paths import path_field
        self.exe = path_field(getattr(owner, "host", None), "su2", self)
        self.mirror = tk.StringVar(master=self)
        self.mode = tk.StringVar(master=self, value="single")
        self.family = tk.StringVar(master=self, value="wall-focused")
        self.iterations = tk.StringVar(master=self, value="6000")
        self.field = tk.StringVar(master=self, value="Mach")
        self.selected = tk.StringVar(master=self, value="coarse")
        setup = self.group("Flat plate · SU2 8.5.0", 0, span=2)
        field(setup, "SU2 executable", self.exe, browse=self.choose_solver)
        field(setup, "Offline TMR folder", self.mirror, browse=self.choose_mirror)
        note(setup, "Leave the folder blank to download the pinned TMR grids and reference curves.")
        grid = self.group("Benchmark setup", 1)
        field(grid, "Run", self.mode, choices=("single", "study"))
        field(grid, "Grid family", self.family, choices=("published", "wall-focused"))
        field(grid, "Iteration budget", self.iterations, choices=("6000", "12000", "20000"))
        actions(grid, ("Run benchmark", self.run), ("Open saved results", self.open_results))
        suite = self.group("Eight-case qualification", 1, 1)
        note(suite, "TMR SA advection with a pressure outlet. Check the 16,000 and 20,000 iteration results.")
        actions(suite, ("Run plate qualification", self.qualify), ("Open decision", self.open_qualification))
        results = self.group("Grid results", 2, span=2)
        self.table = scroll_table(results, [
            ("grid", "Grid", 96), ("cells", "Cells", 70), ("cd", "Mean CD", 80),
            ("wall", "Wall area in band", 130), ("mass", "Tail mass imbalance", 150),
            ("review", "Run checks", 100)])
        self.table.bind("<<TreeviewSelect>>", self._selected)
        from whisper.qualification.plate_view import FIELDS
        fields = self.group("Fields & wall profiles", 3)
        field(fields, "Field", self.field, choices=tuple(FIELDS))
        actions(fields, ("Inspect wall profiles", self.plot), ("Export field map", self.render))
        drag = self.group("Drag audit", 3, 1)
        actions(drag, ("Inspect drag budget", self.audit), ("Save drag audit", self.save_audit),
                ("Compare longer run", partial(self.save_audit, True)))
        self.finish()
        self.bind("<Destroy>", self._destroy, add="+")

    def qualify(self):
        if self.owner.closed or self.owner.running:
            return
        if not Path(self.exe.get()).is_file():
            self.owner.message.set("Select the installed SU2_CFD executable first.")
            return
        path = self.owner.output("Save new eight-case plate qualification")
        if path:
            from whisper.qualification.plate_qualification import qualify_plate
            self.owner.task(partial(qualify_plate, path, self.exe.get(), sources=self.mirror.get() or None,
                                   cancel=self.owner.cancel, progress=partial(case_progress, self.owner.events, self.owner.task_id + 1)))

    def open_qualification(self):
        if self.owner.closed or self.owner.running:
            return
        path = filedialog.askdirectory(parent=self, title="Sealed eight-case plate qualification")
        if path:
            from whisper.qualification.plate_qualification import inspect_plate_qualification
            self.owner.task(partial(inspect_plate_qualification, path))

    def choose_solver(self):
        value = filedialog.askopenfilename(parent=self, title="Installed SU2_CFD executable")
        if value:
            self.exe.set(value)

    def choose_mirror(self):
        value = filedialog.askdirectory(
            parent=self, title="Folder containing FlatPlate/Grids and FlatPlate/SA"
        )
        if value:
            self.mirror.set(value)

    def run(self):
        owner = self.owner
        if owner.closed or owner.running:
            return
        if not Path(self.exe.get()).is_file():
            owner.message.set("Select the installed SU2_CFD executable first.")
            return
        path = owner.output("Save new flat-plate benchmark")
        if not path:
            return
        budget = int(self.iterations.get())
        plan = PlatePlan(
            mode=self.mode.get(),
            family=self.family.get(),
            iterations=budget,
            timeout_seconds=1200 if budget > 6000 else 600,
        )
        work = partial(
            acquire_plate,
            Path(path),
            self.exe.get(),
            plan,
            sources=self.mirror.get() or None,
            cancel=owner.cancel,
            progress=partial(case_progress, owner.events, owner.task_id + 1),
        )
        owner.task(work, partial(self.show, Path(path)))

    def open_results(self):
        if self.owner.closed or self.owner.running:
            return
        path = filedialog.askdirectory(parent=self, title="Sealed native plate suite")
        if path:
            self.owner.task(partial(inspect_plate, Path(path)), partial(self.show, Path(path)))

    def show(self, path, report):
        self.path = path
        self.table.delete(*self.table.get_children())
        for item in report["cases"]:
            name = item["case"]
            if item["status"] == "captured":
                values = (
                    name,
                    item["mesh"]["cells"],
                    f"{item['iterations']['qoi_mean']:.6g}",
                    f"{item['wall']['compliant_area_fraction']:.1%}",
                    f"{item['iterations']['maximum_tail_mass_imbalance_fraction']:.3g}",
                    item["exported_evidence_checks"],
                )
            else:
                values = (name, "—", "—", "—", "—", item["status"])
            self.table.insert("", "end", iid=name, values=values)
        self.table.selection_set(report["cases"][0]["case"])

    def _selected(self, _event):
        selection = self.table.selection()
        if selection:
            self.selected.set(selection[0])

    def plot(self):
        if self.owner.closed or self.owner.running:
            return
        if self.path is None:
            self.owner.message.set("Run or open a native flat-plate suite first.")
            return
        case = self.selected.get()
        self.owner.task(partial(plot_data, self.path, case), self._plot_window)

    def render(self):
        if self.owner.closed or self.owner.running:
            return
        if self.path is None:
            self.owner.message.set("Run or open a native flat-plate suite first.")
            return
        output = self.owner.output("Save native field map and image")
        if not output:
            return
        from whisper.qualification.plate_view import export_field_map

        self.owner.task(
            partial(
                export_field_map,
                self.path,
                self.selected.get(),
                self.field.get(),
                output,
                cancel=self.owner.cancel,
            ),
            partial(self._show_map, Path(output)),
        )

    def _show_map(self, folder, report):
        win = tk.Toplevel(self)
        win.title("WHISPER | " + report["range"]["quantity"])
        image = tk.PhotoImage(master=win, file=str(folder / report["image"]))
        label = ttk.Label(win, image=image)
        label.image = image
        label.pack()
        label.bind(
            "<Destroy>", lambda e: setattr(label, "image", None) if e.widget is label else None, add="+"
        )

    def audit(self):
        if self.owner.closed or self.owner.running:
            return
        if self.path is None:
            self.owner.message.set("Run or open a native flat-plate suite first.")
            return
        from whisper.qualification.plate_audit import analyze_plate

        self.owner.task(partial(analyze_plate, self.path, cancel=self.owner.cancel), self._audit_window)

    def save_audit(self, compare_longer=False):
        if self.owner.closed or self.owner.running:
            return
        if self.path is None:
            self.owner.message.set("Open the baseline native suite first.")
            return
        longer = None
        if compare_longer:
            longer = filedialog.askdirectory(
                parent=self, title="Same recipe with a larger iteration budget"
            )
            if not longer:
                return
        output = self.owner.output("Save portable drag audit")
        if not output:
            return
        from whisper.qualification.plate_audit import export_plate_audit

        self.owner.task(
            partial(export_plate_audit, self.path, output, longer=longer, cancel=self.owner.cancel),
            self._audit_window,
        )

    def _audit_window(self, report):
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from .workflow_ui import dispose_canvas

        win = tk.Toplevel(self)
        win.title(f"WHISPER | Drag audit | {report['plan']['iterations']} iteration budget")
        ttk.Label(win, text="Diagnostic view | Original reference and grid gates retained").pack(
            anchor="w", padx=8, pady=4
        )
        table = ttk.Treeview(
            win,
            columns=("case", "surface", "final", "match", "worst", "station"),
            show="headings",
            height=len(report["cases"]),
        )
        for key, title in zip(
            table["columns"],
            (
                "Grid",
                "Surface CD",
                "Final solver CD",
                "Reconciled",
                "Worst Cf error x (m)",
                "Cf at 0.97008 m",
            ),
        ):
            table.heading(key, text=title)
            table.column(key, width=145, stretch=True)
        for row in report["cases"]:
            drag = row["drag"]
            table.insert(
                "",
                "end",
                values=(
                    row["case"],
                    f"{drag['surface_cd']:.8g}",
                    f"{drag['final_history_cd']:.8g}",
                    drag["reconciliation"]["status"],
                    f"{row['existing_face_comparison']['worst_x_m']:.6g}",
                    f"{row['station']['native_cf']:.8g}",
                ),
            )
        table.pack(fill="x", padx=8)
        comparison = report.get("iteration_comparison")
        if comparison:
            text = "Longer-run mean CD changes — " + ", ".join(
                r["case"]
                + (
                    f" {r['relative_tail_cd_change']:.3%}"
                    if r["relative_tail_cd_change"] is not None
                    else " undefined"
                )
                + (" (no additional iterations)" if not r["additional_iterations_completed"] else "")
                for r in comparison["cases"]
            )
            ttk.Label(win, text=text, wraplength=900).pack(anchor="w", padx=8)
            ttk.Button(
                win,
                text="Inspect longer-run drag…",
                command=partial(self._audit_window, report["longer_analysis"]),
            ).pack(anchor="w", padx=8)
        fig = Figure(figsize=(10, 6), layout="constrained")
        cf_ax, cumulative_ax, error_ax, region_ax = fig.subplots(2, 2).flat
        for idx, row in enumerate(report["cases"]):
            name, drag = row["case"], row["drag"]
            cf_ax.plot(*zip(*row["nodal_cf"]), label=name)
            cumulative_ax.plot(
                [0] + [f["x_end_m"] for f in drag["faces"]],
                [0] + [f["cumulative_cd"] for f in drag["faces"]],
                label=name,
            )
            error_ax.plot(*zip(*row["existing_face_comparison"]["errors"]), label=name)
            width = 0.8 / len(report["cases"])
            region_ax.bar(
                [i - 0.4 + width * (idx + 0.5) for i in range(3)],
                [r["native_cd"] for r in drag["regions"]],
                width=width,
                label=name,
            )
        cf_ax.plot(*zip(*report["reference_cf"]), "k--", label="TMR CFL3D")
        cf_ax.set(xlabel="x (m)", ylabel="Native nodal Cf")
        cf_ax.legend(fontsize="small")
        cumulative_ax.set(xlabel="x (m)", ylabel="Cumulative CD, full wall")
        error_ax.axhline(0, color="black", linewidth=0.5)
        error_ax.set(xlabel="x (m), common support only", ylabel="Existing face Cf minus reference")
        region_ax.set(
            xticks=[0, 1, 2],
            xticklabels=["0–0.1 m", "0.1–1.9 m", "1.9–2 m"],
            ylabel="Regional native CD",
        )
        fig.suptitle("Full-wall drag accounting by grid")
        canvas = FigureCanvasTkAgg(fig, master=win)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        canvas.draw()
        win.bind(
            "<Destroy>", lambda event: dispose_canvas(canvas) if event.widget is win else None, add="+"
        )

    def _plot_window(self, data):
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from .workflow_ui import dispose_canvas

        win = tk.Toplevel(self)
        win.title("WHISPER | Flat plate — " + data["case"])
        fig = Figure(figsize=(9, 5), layout="constrained")
        ax, ay = fig.subplots(1, 2)
        ax.plot(*zip(*data["cf"]), label="SU2 face means")
        ax.plot(*zip(*data["cf_reference"]), label="TMR CFL3D", linestyle="--")
        ax.set(xlabel="Streamwise x (m)", ylabel="Skin friction coefficient")
        ax.legend()
        ay.plot(*zip(*data["y_plus"]), label="SU2 face means")
        ay.axhline(1, color="darkred", linestyle="--", label="Wall-resolved limit")
        ay.set(xlabel="Streamwise x/L", ylabel="Wall y+")
        ay.legend()
        fig.suptitle("Run checks: " + data["run_checks"] + "    |    " + data["case"])
        canvas = FigureCanvasTkAgg(fig, master=win)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        canvas.draw()
        win.bind(
            "<Destroy>", lambda event: dispose_canvas(canvas) if event.widget is win else None, add="+"
        )

    def _destroy(self, event):
        if event.widget is self:
            self.exe = self.mirror = self.mode = self.family = self.iterations = self.selected = (
                self.field
            ) = self.table = self.owner = None

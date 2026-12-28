"""Show the completed SU2 aircraft surface in the standalone WHISPER workbench."""
import json
import tkinter as tk
from tkinter import ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from vtkmodules.vtkIOLegacy import vtkUnstructuredGridReader
from vtkmodules.util.numpy_support import vtk_to_numpy

from whisper.evidence import verify_execution
from whisper.workbench.cfd_ui import CfdUI


def surface_data(path):
    reader = vtkUnstructuredGridReader()
    reader.SetFileName(str(path))
    reader.ReadAllScalarsOn()
    reader.Update()
    grid = reader.GetOutput()
    field = grid.GetPointData().GetArray("Pressure_Coefficient")
    if reader.GetErrorCode() or field is None or grid.GetNumberOfCells() == 0:
        raise ValueError(f"Missing solver surface pressure coefficient in {path}")
    # SU2 writes the plotting marker as VTK_TRIANGLE cells (type 5).
    if any(grid.GetCellType(i) != 5 for i in range(grid.GetNumberOfCells())):
        raise ValueError("Expected triangular aircraft surface cells.")
    points = vtk_to_numpy(grid.GetPoints().GetData()).copy()
    triangles = vtk_to_numpy(grid.GetCells().GetConnectivityArray()).reshape(-1, 3).copy()
    cp = vtk_to_numpy(field).copy()
    if cp.shape != (len(points),) or not np.isfinite(points).all() or not np.isfinite(cp).all():
        raise ValueError("Incomplete or nonfinite surface coordinates or pressure coefficients.")
    return points, triangles, cp


def surface_plot(page, points, triangles, cp):
    fig = Figure(figsize=(8, 4), layout="constrained", facecolor="#171b23")
    ax = fig.add_subplot(projection="3d", facecolor=fig.get_facecolor())
    mapper = ScalarMappable(norm=Normalize(vmin=cp.min(), vmax=cp.max()), cmap="coolwarm")
    colors = mapper.to_rgba(cp[triangles].mean(axis=1))
    ax.add_collection3d(Poly3DCollection(points[triangles], facecolors=colors,
                                         edgecolors="none", antialiased=False))
    ax.auto_scale_xyz(*points.T)
    ax.set_box_aspect(np.ptp(points, axis=0), zoom=1.15)
    ax.set_proj_type("ortho")
    ax.view_init(elev=25, azim=-128)
    ax.set_axis_off()
    scale = fig.colorbar(mapper, ax=ax, fraction=0.035, pad=0.02, shrink=0.84)
    scale.set_label("Surface pressure coefficient, Cp", color="#eef2f8")
    scale.ax.tick_params(colors="#eef2f8")
    canvas = FigureCanvasTkAgg(fig, master=page)
    toolbar = NavigationToolbar2Tk(canvas, page, pack_toolbar=False)
    toolbar.pack(side="bottom", fill="x")
    canvas.get_tk_widget().pack(fill="both", expand=True)
    return canvas


def checked_case(output):
    run = output / "solve"
    if not verify_execution(run)["passed"]:
        raise ValueError("WHISPER could not verify the completed native execution.")
    record = json.loads((run / "execution.json").read_text(encoding="utf-8"))
    recorded = {item["path"] for item in record["output_artifacts"]}
    if (record["status"] != "completed" or
            not {"native_case/surface_flow.vtk", "native_case/history.csv"} <= recorded):
        raise ValueError("Missing verified Vulcan surface and history")
    case = json.loads((run / "manifest.json").read_text(encoding="utf-8"))["case"]
    if case["case_id"] != "vulcan-mach070" or case["flow"]["mach"] != 0.7:
        raise ValueError("Choose a completed Vulcan Mach 0.70 case.")
    return case


def show(output):
    native = output / "solve" / "native_case"
    case = checked_case(output)
    root, table, page, canvas, triangles, cp = results_window(
        native, case["flow"]["angle_of_attack_deg"])
    root.deiconify()
    root.update_idletasks()
    canvas.draw()
    root.lift()
    def ready():
        if not root.winfo_viewable() or not page.winfo_viewable():
            root.after(150, ready)
            return
        if table.table is None or table.table.path.resolve() != (native / "history.csv").resolve():
            root.after(150, ready)
            return
        print(f"WHISPER results displayed: {len(triangles):,} aircraft triangles, "
              f"{len(table.table.rows):,} history rows, Cp {cp.min():.4f} to {cp.max():.4f}.", flush=True)
    root.after(200, ready)
    root.mainloop()


def results_window(native, incidence):
    points, triangles, cp = surface_data(native / "surface_flow.vtk")
    root = tk.Tk()
    root.withdraw()
    ui = CfdUI(root)
    ui.dimension.set("3D")
    ui._refresh_tabs()
    ui.view_case_directory.set(str(native))
    ui._refresh_view_results()
    ui.notebook.select(ui.view_tab)
    table = ui.view_table_frame
    table.load(native / "history.csv")
    page = ttk.Frame(table.tabs)
    table.tabs.insert(0, page, text="Vulcan surface pressure")
    table.tabs.select(page)
    canvas = surface_plot(page, points, triangles, cp)
    root.title("WHISPER | Vulcan Rev 001 | Mach 0.70")
    root.geometry(f"{min(1600, root.winfo_screenwidth()-40)}x{min(1100, root.winfo_screenheight()-80)}")
    ui.status.set(f"Vulcan Rev 001   |   Mach 0.70   |   AoA {incidence:g}°   |   Recorded run, physical validation pending")
    return root, table, page, canvas, triangles, cp

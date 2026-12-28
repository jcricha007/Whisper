"""Optional, isolated PyVista rendering of a verified plate volume field."""

import importlib.metadata
import importlib.util
from pathlib import Path
import struct
import sys

from whisper.execution import run_process
from whisper.models import ExecutionStatus
from whisper.service import write_json
from .capture import copy_file, digest, fresh, local, read_json, seal, verify
from .native_plate import inspect_plate

FIELDS = {
    "Mach": "local Mach number",
    "Pressure_Coefficient": "pressure coefficient",
    "Velocity": "speed / freestream speed",
    "Density": "density / freestream density",
}


def _render(root):
    import numpy as np
    import pyvista as pv
    import vtk

    request = read_json(root / "view.json")
    field = request["field"]
    dataset = pv.read(root / "field.vtk")
    if dataset.n_points != request["points"] or dataset.n_cells != request["cells"]:
        raise ValueError("Viewer grid differs from the verified native grid.")
    values = np.asarray(dataset.point_data[field])
    if field == "Velocity" and values.shape == (dataset.n_points, 3):
        values = np.linalg.norm(values, axis=1)
    if values.shape != (dataset.n_points,) or not np.isfinite(values).all():
        raise ValueError("Viewer requires one finite value per native point.")
    label = FIELDS[field]
    dataset.point_data[label] = values
    plotter = pv.Plotter(off_screen=True, shape=(2, 1), window_size=(960, 500))
    try:
        clim = (float(values.min()), float(values.max()))
        plotter.subplot(0, 0)
        plotter.set_background("white")
        plotter.add_mesh(
            dataset, scalars=label, cmap="viridis", clim=clim, lighting=False, show_scalar_bar=False
        )
        plotter.view_xy()
        plotter.enable_parallel_projection()
        plotter.camera.zoom(1.7)
        plotter.add_text(
            f"Flat plate / {request['case']} / {request['run_checks']} run checks",
            font_size=9,
            color="black",
        )
        plotter.subplot(1, 0)
        plotter.set_background("white")
        detail = dataset.clip_box(bounds=(-0.34, 2.01, -0.001, 0.04, -1.0, 1.0), invert=False)
        detail.points[:, 1] *= 8
        plotter.add_mesh(
            detail,
            scalars=label,
            cmap="viridis",
            clim=clim,
            lighting=False,
            scalar_bar_args={"title": label, "color": "black", "fmt": "%.3g", "position_y": 0.02},
        )
        plotter.view_xy()
        plotter.enable_parallel_projection()
        plotter.camera.zoom(2.65)
        plotter.add_text("Wall detail: 0 to 0.04 m; vertical scale x8", font_size=9, color="black")
        plotter.screenshot(root / "field.png")
    finally:
        plotter.close()
    stats = dict(
        field=field,
        association="point",
        quantity=label,
        minimum=float(values.min()),
        maximum=float(values.max()),
        points=dataset.n_points,
        cells=dataset.n_cells,
        pyvista_version=pv.__version__,
        vtk_version=vtk.vtkVersion.GetVTKVersion(),
    )
    write_json(root / "range.json", stats)


def export_field_map(suite, case, field, output, *, cancel=None):
    root = Path(suite).absolute()
    target = Path(output).absolute()
    if target.resolve().is_relative_to(root.resolve()) or field not in FIELDS:
        raise ValueError("Choose a supported field and a fresh output outside the suite.")
    if importlib.util.find_spec("pyvista") is None:
        raise ValueError("Install WHISPER with its optional [viewer] extra for field maps.")
    versions = {"pyvista": "0.49.2", "vtk": "9.7.2"}
    for package, version in versions.items():
        try:
            installed = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            installed = None
        if installed != version:
            raise ValueError(f"Field maps require {package} {version}. Install the [viewer] extra.")
    result = inspect_plate(root)
    chosen = next((r for r in result["cases"] if r["case"] == case and r["status"] == "captured"), None)
    if chosen is None:
        raise ValueError("Select a captured case.")
    source = root / "cases" / case / "field.vtk"
    # Bind the copied bytes to the suite inventory, including after the copy.
    receipt = verify(root, "native-flatplate-suite-v1")
    sha = receipt["artifacts"][source.relative_to(root).as_posix()]
    output = fresh(local(target.parent, target.name))
    copy_file(source, output / "field.vtk", cancel)
    if digest(output / "field.vtk") != sha:
        raise ValueError("Native field changed during capture.")
    ni, nj = chosen["mesh_diagnostics"]["dimensions"]
    request = dict(
        case=case,
        field=field,
        points=ni * nj,
        cells=chosen["mesh"]["cells"],
        source_field_sha256=sha,
        suite_receipt_sha256=digest(root / "receipt.json"),
        run_checks=chosen["exported_evidence_checks"],
    )
    write_json(output / "view.json", request)
    outcome = run_process(
        command=[sys.executable, "-m", "whisper.qualification.plate_view", str(output)],
        working_directory=output,
        stdout_path=output / "viewer.stdout",
        stderr_path=output / "viewer.stderr",
        timeout_seconds=90,
        cancel=cancel,
    )
    if outcome.status != ExecutionStatus.COMPLETED:
        raise ValueError(
            "Field renderer " + outcome.status.value + ". See " + str(output / "viewer.stderr")
        )
    with (output / "field.png").open("rb") as stream:
        header = stream.read(24)
    if header[:8] != b"\x89PNG\r\n\x1a\n" or struct.unpack(">II", header[16:24]) != (960, 500):
        raise ValueError("Renderer did not produce the expected PNG.")
    report = dict(
        kind="flatplate-field-map",
        source=request,
        range=read_json(output / "range.json"),
        display=dict(wall_detail_height_m=0.04, wall_detail_vertical_scale=8),
        image="field.png",
        image_sha256=digest(output / "field.png"),
    )
    write_json(output / "report.json", report)
    seal(output, "native-plate-field-map")
    return report


if __name__ == "__main__":
    _render(Path(sys.argv[1]))

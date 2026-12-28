import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from whisper.qualification.plate_fields import history_export, read_fields
from whisper.qualification.native_plate import PlatePlan, acquire_plate, inspect_plate, plot_data
from whisper.qualification.plate_grid import quality, study_grid
from whisper.qualification.capture import seal
from whisper.workbench.cfd_mesh3d import tetrahedral_quality


def test_mesh_diagnostics_measure_interior_alignment():
    points = [[(0, 0), (1, 0), (2, 0)], [(0.5, 1), (1.5, 1), (2.5, 1)]]
    metrics, report = quality(points)
    assert metrics["maximum_nonorthogonality_deg"] == pytest.approx(26.565051177)
    assert metrics["measure"] == 2 and report["minimum_area_cell_center_m"] == [0.75, 0.5]
    with pytest.raises(ValueError, match="Invalid structured cell"):
        quality([[(0, 0), (1, 0)], [(1, 1), (0, 1)]])
    with pytest.raises(ValueError, match="exact published"):
        study_grid(b"changed", "coarse", "wall-focused")


def test_similar_cell_counts_cannot_hide_loss_of_nesting():
    from whisper.qualification.native_plate import _nested

    coarse = [[(0, 0), (1, 0)], [(0, 1), (1, 1)]]
    fine = [[(i / 2, j / 2) for i in range(3)] for j in range(3)]
    _nested(coarse, fine)
    fine[-1][-1] = (1.0, 1.0001)
    with pytest.raises(ValueError, match="preserve every coarse node"):
        _nested(coarse, fine)


def test_signed_top_flux_and_turbulence_residual_participate_in_history(tmp_path):
    path = tmp_path / "history.csv"
    header = "Inner_Iter,CD,rms[Rho],rms[RhoU],rms[RhoV],rms[RhoE],rms[nu],Avg_Massflow(inlet),Avg_Massflow(top),Avg_Massflow(outlet)"
    path.write_text(header + "\n" + "\n".join(f"{i},.003,-8,-8,-8,-8,-4,10,-2,-7.9" for i in range(41)))
    row = history_export(path).splitlines()[-1].split(",")
    assert float(row[1]) == pytest.approx(1e-4)
    assert float(row[-1]) == pytest.approx(0.01)
    path.write_text(path.read_text().replace("Avg_Massflow(top)", "unrelated"))
    with pytest.raises(ValueError, match="flux"):
        history_export(path)


def test_same_size_field_on_different_wall_cannot_supply_samples(tmp_path):
    header = "# vtk DataFile Version 3.0\nfixture\nASCII\nDATASET UNSTRUCTURED_GRID\nPOINTS 2 double\n"
    path = tmp_path / "wall.vtk"
    path.write_text(header + "0 0 0 2 0 0\n")
    with pytest.raises(ValueError, match="point does not match"):
        read_fields(path, [(0, 0), (1, 0)], 2, surface=True)
    path.write_text(header + "0 0 0 1 0 0\nCELLS 1 3\n2 0 0\n")
    with pytest.raises(ValueError, match="topology"):
        read_fields(path, [(0, 0), (1, 0)], 2, surface=True)


def test_quality_summary_records_bad_tetrahedron_location_and_incomplete_metrics():
    from types import SimpleNamespace as NS

    mesh = NS(
        getElementQualities=lambda *_: [0.7, -0.01, 0.2],
        getElement=lambda _: (4, [1, 2, 3, 4], 3, 1),
        getNode=lambda i: ([i, 2 * i, 0], [], 3, 1),
    )
    gmsh = NS(model=NS(mesh=mesh))
    report = tetrahedral_quality(gmsh, [10, 20, 30], 0.05, [])
    assert (report["worst_element"], report["nonpositive"], report["below_warning"]) == (20, 1, 1)
    assert report["center_m"] == [2.5, 5.0, 0.0]
    mesh.getElementQualities = lambda *_: [float("nan")]
    assert tetrahedral_quality(gmsh, [10], 0.05, []) is None


def test_native_single_capture_replay_and_detached_export(tmp_path):
    exe = os.environ.get("WHISPER_PLATE_SU2")
    if not exe:
        pytest.skip("Set WHISPER_PLATE_SU2 to installed SU2 8.5.0 for native plate acceptance.")
    root = tmp_path / "suite"
    result = acquire_plate(
        root,
        exe,
        PlatePlan(family="wall-focused"),
        sources=os.environ.get("WHISPER_PLATE_SOURCES") or None,
    )
    assert result["execution"] == "completed", result
    assert inspect_plate(root) == result
    assert result["cases"][0]["mesh"]["cells"] == 816
    assert len(plot_data(root, "coarse")["y_plus"]) == 28
    path = root / "cases/coarse/samples.csv"
    path.write_bytes(path.read_bytes() + b"\n")
    (root / "receipt.json").unlink()
    seal(root, "native-flatplate-suite-v1")
    with pytest.raises(ValueError, match="does not reproduce"):
        inspect_plate(root)


def test_desktop_plate_tab_dispatches_selected_family_and_offline_source(tmp_path, monkeypatch):
    import tkinter as tk
    from tkinter import ttk
    from whisper.workbench.plate_ui import PlatePane

    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Desktop display required.")
    try:
        solver = tmp_path / "SU2_CFD"
        solver.touch()
        jobs = []
        owner = SimpleNamespace(
            running=False,
            closed=False,
            output=lambda _: str(tmp_path / "run"),
            events=None,
            task_id=0,
            cancel=None,
            task=lambda work, done: jobs.append(work),
        )
        pane = PlatePane(ttk.Notebook(root), owner)
        pane.exe.set(str(solver))
        pane.mode.set("study")
        pane.family.set("published")
        pane.mirror.set(str(tmp_path / "sources"))
        pane.run()
        assert len(jobs) == 1 and jobs[0].args[2] == PlatePlan(mode="study", family="published")
        assert jobs[0].keywords["sources"] == str(tmp_path / "sources")
    finally:
        root.destroy()


def test_desktop_opens_sealed_suite_and_plots_actual_wall(tmp_path, monkeypatch):
    import tkinter as tk
    import time
    from whisper.workbench.qualification_ui import QualificationFrame
    from whisper.workbench.plate_ui import PlatePane

    suite = os.environ.get("WHISPER_PLATE_REPLAY")
    if not suite:
        pytest.skip("Set WHISPER_PLATE_REPLAY to a native suite for installed desktop acceptance.")
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Desktop display required.")
    errors = []
    root.report_callback_exception = lambda typ, value, tb: errors.append(value)
    frame = QualificationFrame(root, SimpleNamespace())
    frame.pack()
    pane = next(
        child for child in frame.benchmark_notebook.winfo_children() if isinstance(child, PlatePane)
    )

    def finish():
        deadline = time.monotonic() + 45
        while frame.running and time.monotonic() < deadline:
            root.update()
            time.sleep(0.01)
        assert not frame.running and not errors

    try:
        frame.benchmark_notebook.select(pane)
        monkeypatch.setattr("tkinter.filedialog.askdirectory", lambda **kw: suite)
        pane.open_results()
        finish()
        assert pane.table.exists("coarse") and pane.path == Path(suite)
        pane.plot()
        finish()
        assert any(isinstance(w, tk.Toplevel) for w in pane.winfo_children())
        if os.environ.get("WHISPER_PLATE_VIEWER"):
            path = tmp_path / "rendered"
            monkeypatch.setattr(frame, "output", lambda title: str(path))
            pane.field.set("Velocity")
            pane.render()
            finish()
            assert (path / "field.png").is_file()
            stats = json.loads((path / "range.json").read_text())
            assert stats["points"] == 875 and stats["minimum"] == 0 and stats["maximum"] > 0
    finally:
        root.destroy()


def test_solver_failure_is_replayable_and_output_cannot_overwrite(tmp_path, monkeypatch):
    from whisper.execution import ProcessOutcome
    from whisper.models import ExecutionStatus
    import whisper.qualification.native_plate as service

    mirror = os.environ.get("WHISPER_PLATE_SOURCES")
    if not mirror:
        pytest.skip("Pinned offline TMR mirror required for retained failure test.")
    fake = tmp_path / "solver"
    fake.write_text("fixture")

    def process(**kw):
        version = "--help" in kw["command"]
        kw["stdout_path"].write_text("SU2 v8.5.0 fixture version" if version else "Failed case")
        kw["stderr_path"].write_text("")
        return ProcessOutcome(
            ExecutionStatus.COMPLETED if version else ExecutionStatus.FAILED,
            0 if version else 9,
            0.1,
            False,
        )

    monkeypatch.setattr(service, "run_process", process)
    output = tmp_path / "failed"
    report = service.acquire_plate(output, fake, sources=mirror)
    assert report["execution"] == "incomplete" and report["cases"][0]["status"] == "failed"
    assert service.inspect_plate(output) == report
    with pytest.raises(ValueError, match="fresh"):
        service.acquire_plate(output, fake, sources=mirror)

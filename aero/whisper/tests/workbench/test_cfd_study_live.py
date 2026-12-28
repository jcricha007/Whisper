"""Live file tails, concurrent solver lifecycle events and view switching."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import queue
import sys
import time

import pytest

from whisper.workbench.cfd_study import MeshResult, Observation
from whisper.workbench.cfd_study_live import LiveSolverFiles
from test_cfd_openmp import ui
from test_cfd_study_run import backend, FAKE_SOLVER


def test_hosted_workspace_starts_in_3d_and_defers_unused_study_plots(monkeypatch):
    import tkinter as tk
    from whisper.workbench.cfd_ui import CfdUI
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Tk display unavailable")
    root.withdraw()
    builds = []
    original = CfdUI._refresh_tabs
    def refresh(app):
        builds.append(app.dimension.get())
        original(app)
    monkeypatch.setattr(CfdUI, "_refresh_tabs", refresh)
    try:
        app = CfdUI(root, hosted=True)
        assert builds == ["3D"]
        assert app.study_frame._iteration_view is None
        assert app.study_frame.iteration_view is app.study_frame.iteration_view
    finally:
        root.destroy()


def test_partial_history_and_log_lines_are_delivered_once(tmp_path):
    reader = LiveSolverFiles(tmp_path)
    assert reader.poll() == ("", False)
    history = tmp_path / "history.csv"
    history.write_text('\ufeff"Inner_Iter",    "CL"    ,    "CD"    ,    "rms[Rho]"    \n0,.3', encoding="utf-8")
    log = tmp_path / "solver.log"
    log.write_text("Starting\nIter 0")
    assert reader.poll() == ("Starting\n", False)
    with history.open("a") as stream:
        stream.write(",.01,-5\n1,.31,.011,-6\n")
    with log.open("a") as stream:
        stream.write(" complete\n")
    assert reader.poll() == ("Iter 0 complete\n", True)
    assert [r["iteration"] for r in reader.rows] == [0, 1]
    assert reader.rows[-1]["rmsrho"] == -6
    assert reader.poll() == ("", False)
    assert len(reader.rows) == 2


def test_preview_is_bounded_and_handles_file_truncation(tmp_path):
    path = tmp_path / "history.csv"
    path.write_text("Inner_Iter,CL,CD\n" + "".join(f"{i},.3,.01\n" for i in range(8)))
    reader = LiveSolverFiles(tmp_path, max_points=3)
    reader.poll()
    assert [r["iteration"] for r in reader.rows] == [5, 6, 7]
    path.write_text("Inner_Iter,CL,CD\n0,.2,.02\n")
    reader.poll()
    assert len(reader.rows) == 1
    assert reader.rows[0]["cl"] == .2


def test_incomplete_or_invalid_numeric_records_do_not_break_preview(tmp_path):
    (tmp_path / "history.csv").write_text("Inner_Iter,CL,CD\n0,.3\n1,nan,.01\n2,invalid,.01\n3,.4,.02\n")
    reader = LiveSolverFiles(tmp_path)
    reader.poll()
    assert [r["iteration"] for r in reader.rows] == [3]


@pytest.mark.parametrize("markers", [False, True])
def test_numerical_console_preserves_stream_across_continuations(tmp_path, markers):
    path = tmp_path / "solver.log"
    header = "|  Inner_Iter|    rms[Rho]|          CL|"
    path.write_text("SU2 startup banner\n" + header + "\n|           0|        -1.0|         0.3|\n"
                    "|           1|        -2.0|         0.3|\n% WHISPER_ITERATION_OFF")
    reader = LiveSolverFiles(tmp_path, numerical_console=True)
    first, _ = reader.poll()
    assert "startup" not in first and first.count("Inner_Iter") == 1
    with path.open("a") as stream:
        stream.write(("SET=2\n" if markers else " ignored\n") + "SU2 repeated setup\n" + header + "\n"
                     "|           0|        -3.0|         0.3|\n"
                     "|           1|        -4.0|         0.3|\nWarning: example diagnostic\n")
    second, _ = reader.poll()
    assert "Inner_Iter" not in second and "setup" not in second
    assert "Warning: example diagnostic" in second
    numbers = [int(line.split("|")[1]) for line in (first + second).splitlines()
               if line.startswith("|") and "Inner_Iter" not in line]
    assert numbers == [0, 1, 2, 3]
    assert reader.poll() == ("", False)
    assert "SU2 repeated setup" in path.read_text()  # Full diagnostics stay available.


def test_concurrent_cases_can_be_monitored_before_they_finish(tmp_path, monkeypatch):
    script = tmp_path / "live_solver.py"
    script.write_text(FAKE_SOLVER.replace("import csv", "import csv\nimport time").replace(
        "w.writerow([i, .3, .01, residual, residual])",
        "w.writerow([i, .3, .01, residual, residual])\n"
        "        f.flush()\n"
        "        print(f'Iteration {i}: CL=.3 CD=.01', flush=True)\n"
        "        if i == 0:\n"
        "            Path('ready').touch()\n"
        "            while not Path('release').exists(): time.sleep(.02)"))
    monkeypatch.setattr("whisper.workbench.cfd_study_run.build_su2_command", lambda *a, **k: [sys.executable, str(script)])
    runner = backend(tmp_path)
    runner.options.workers = 2
    events = queue.Queue()
    runner.emit = events.put
    mesh_path = tmp_path / "input.su2"
    mesh_path.write_text("dummy mesh")
    mesh = MeshResult(0, mesh_path, 100, 60, runner.base_mesh)
    observations = [Observation(name, alpha, .15, 6e6, {"cd": .01}) for name, alpha in (("A", 0), ("B", 3))]
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(runner.evaluate, mesh, {}, observations)
        monitors = []
        try:
            deadline = time.monotonic() + 5
            while len(monitors) < 2:
                event = events.get(timeout=max(.01, deadline - time.monotonic()))
                if "solver_started" in event:
                    monitors.append(event["solver_started"])
            while not all((Path(m["directory"]) / "ready").exists() for m in monitors):
                assert time.monotonic() < deadline
                time.sleep(.02)
            # The worker publishes complete native records on its next poll.
            while not all((Path(m["directory"]) / "history.csv").exists()
                          and len((Path(m["directory"]) / "history.csv").read_text().splitlines()) >= 2
                          for m in monitors):
                assert time.monotonic() < deadline
                time.sleep(.02)
            assert not future.done()
            assert {m["point"] for m in monitors} == {"A", "B"}
            assert all(m["cells"] == 100 and m["nodes"] == 60 for m in monitors)
            assert len({m["directory"] for m in monitors}) == 2
            progress = []
            while len([event for event in progress if "case_progress" in event]) < 2:
                progress.append(events.get(timeout=max(.01, deadline - time.monotonic())))
            assert {event["case_progress"]["point"] for event in progress if "case_progress" in event} == {"A", "B"}
            assert not any("case" in event for event in progress)
            for monitor in monitors:
                reader = LiveSolverFiles(Path(monitor["directory"]))
                text, changed = reader.poll()
                assert "Iteration 0" in text and changed
                assert reader.rows[-1]["cl"] == .3
        finally:
            # Release even on assertion failure so executor cleanup cannot hang.
            if len(monitors) < 2:
                runner.cancel.set()
            for monitor in monitors:
                (Path(monitor["directory"]) / "release").touch()
        assert len(future.result(timeout=5)) == 2
    remaining = []
    while not events.empty():
        remaining.append(events.get_nowait())
    finishes = [event["solver_finished"] for event in remaining if "solver_finished" in event]
    assert len(finishes) == 2 and all(m["return_code"] == 0 for m in finishes)


@pytest.mark.parametrize("mesh_only", [False, True])
def test_live_views_switch_and_pin_individual_cases(ui, tmp_path, monkeypatch, mesh_only):
    frame = ui.mesh_study_frame if mesh_only else ui.study_frame
    first = tmp_path / "first"
    second = tmp_path / "second"
    for directory, cl in ((first, .3), (second, .8)):
        directory.mkdir()
        (directory / "history.csv").write_text(f"Inner_Iter,CL,CD,rms[Rho]\n0,{cl},.01,-4\n")
        (directory / "solver.log").write_text(f"Iteration 0: CL={cl}\n")
    def monitor(number, directory, point):
        cells, nodes = (70577, 35840) if number == 1 else (353979, 178228)
        return {"number": number, "directory": str(directory), "point": point, "level": number - 1,
                "cells": cells, "nodes": nodes,
                "budget": 40, "command": ["SU2_CFD", "case.cfg"]}
    info = monitor(1, first, "A")
    frame.events.put({"solver_started": info})
    grid = {"stage": "initial", "levels": [0, 1, 2], "metrics": [
        {"point": "A", "quantity": "cl", "values": [.3, .31, .32], "fine_uncertainty": .001, "limit": .002}]}
    frame.events.put({"stage": "initial", "grid": grid, "message": "Grid progress"})
    frame.events.put({"stage": "solve", "case": {"point": "A", "level": 0, "values": {"cl": .3, "cd": .01}}})
    frame.events.put({"stage": "calibration", "fit": {"evaluation": 1, "max_normalized_error": .5}})
    frame.poll()
    assert frame.result["grid_history"] == [grid]
    assert frame.result["fit_history"][0]["evaluation"] == 1
    frame.plot_mode.set("Mesh coefficients")
    frame.plot()
    assert len(frame.figure_canvas.figure.axes) == 2
    frame.plot_mode.set("Individual iterations")
    frame.plot()
    viewer = frame.iteration_view
    assert viewer.reader.rows[-1]["cl"] == .3
    assert "mesh level 0 / cells (elements): 70,577 / nodes: 35,840" in viewer.status.get()
    assert "CL=0.3" in viewer.console.get("1.0", "end")
    assert "cells" not in viewer.console.get("1.0", "end")
    viewer._choose()  # User pins the first case.
    frame.events.put({"solver_started": monitor(2, second, "B")})
    finish = {k: v for k, v in info.items() if k not in {"nodes", "cells"}}
    frame.events.put({"solver_finished": dict(finish, return_code=0, cancelled=False)})
    frame.poll()
    assert viewer.selected_directory() == str(first)
    assert "exited with code 0" in viewer.status.get()
    assert "cells (elements): 70,577 / nodes: 35,840" in viewer.status.get()
    frame.plot_mode.set("Grid refinement")
    frame.plot()
    assert frame.figure_canvas.figure.axes[0].lines
    frame.plot_mode.set("Individual iterations")
    frame.plot()
    assert viewer.selected_directory() == str(first)
    with (first / "history.csv").open("a") as stream:
        stream.write("1,.4,.012,-5\n")
    viewer.last_draw = 0
    viewer.refresh()
    assert viewer.reader.rows[-1]["cl"] == .4
    assert len(viewer.axes[0].lines[0].get_xdata()) == 2
    viewer.follow.set(True)
    viewer._follow()
    assert viewer.reader.rows[-1]["cl"] == .8
    assert "mesh level 1 / cells (elements): 353,979 / nodes: 178,228" in viewer.status.get()
    viewer.reset()
    assert viewer.status.get() == "Waiting for a solver case."
    viewer.register(monitor(2, second, "B"))
    monkeypatch.setattr(ui, "_refresh_view_results", lambda **kw: None)
    frame.show_case()
    assert ui.view_case_directory.get() == str(second)


@pytest.mark.parametrize("mesh_only", [False, True])
def test_live_overviews_and_extended_budget_keep_same_case(ui, tmp_path, mesh_only):
    frame = ui.mesh_study_frame if mesh_only else ui.study_frame
    (tmp_path / "history.csv").write_text("Inner_Iter,CL,CD\n0,.3,.01\n")
    info = {"number": 1, "directory": str(tmp_path), "point": "A", "level": 0,
            "budget": 20, "command": ["SU2_CFD", "case.cfg"]}
    preview = dict(info, iteration=0, values={"cl": .3, "cd": .01})
    frame.events.put({"solver_started": info})
    frame.events.put({"case_progress": preview})
    frame.poll()
    frame.plot_mode.set("Mesh coefficients")
    frame.plot()
    axes = frame.figure_canvas.figure.axes
    assert len(axes) == 2
    assert axes[0].lines[0].get_ydata().tolist() == [.3]
    assert "unaccepted" in axes[0].lines[0].get_label()
    frame.plot_mode.set("Grid refinement")
    frame.plot()
    axes = frame.figure_canvas.figure.axes
    assert "three converged mesh levels" in axes[0].texts[0].get_text()
    assert len(axes[0].lines) == 1  # Tolerance line only, no invented uncertainty.
    assert axes[1].lines[0].get_ydata().tolist() == [.3]
    viewer = frame.iteration_view
    viewer._choose()
    reader = viewer.reader
    frame.events.put({"solver_started": dict(info, budget=40, completed_iterations=20)})
    frame.events.put({"case_progress": dict(preview, iteration=20, values={"cl": .4, "cd": .012})})
    frame.poll()
    assert len(viewer.cases) == 1 and "budget 40" in viewer.selected.get()
    assert viewer.reader is reader and not viewer.follow.get()
    assert frame.figure_canvas.figure.axes[1].lines[0].get_ydata().tolist() == [.4]
    frame.events.put({"stage": "solve", "case": dict(preview, values={"cl": .4, "cd": .012})})
    frame.poll()
    assert not frame.case_previews
    assert "converged" in frame.figure_canvas.figure.axes[1].lines[0].get_label()


@pytest.mark.parametrize("mesh_only", [False, True])
@pytest.mark.parametrize("mode", ["Mesh coefficients", "Grid refinement"])
def test_overview_updates_preserve_widgets_axes_geometry_and_bindings(ui, tmp_path, mesh_only, mode):
    frame = ui.mesh_study_frame if mesh_only else ui.study_frame
    preview = {"directory": str(tmp_path), "point": "A", "level": 0,
               "iteration": 0, "values": {"cl": .3, "cd": .01}}
    frame.events.put({"case_progress": preview})
    frame.poll()
    frame.plot_mode.set(mode)
    frame.plot()
    canvas = frame.figure_canvas
    canvas.draw()
    widget = canvas.get_tk_widget()
    axes = tuple(canvas.figure.axes)
    positions = [axis.get_position().bounds for axis in axes]
    size = (widget.winfo_reqwidth(), widget.winfo_reqheight())
    binding = widget.bind("<<OverviewClick>>", lambda event: None, add=True)
    for iteration in range(1, 6):
        frame.events.put({"case_progress": dict(preview, iteration=iteration,
                         values={"cl": .3 + .001 * iteration, "cd": .01})})
        frame.poll()
        assert frame.figure_canvas is canvas
        assert tuple(canvas.figure.axes) == axes
        assert canvas.get_tk_widget() is widget and widget.winfo_exists()
        assert len(frame.plot_frame.winfo_children()) == 1
        assert (widget.winfo_reqwidth(), widget.winfo_reqheight()) == size
        assert binding in widget.bind("<<OverviewClick>>")
        assert frame.plot_mode.get() == mode
    canvas.draw()
    assert [axis.get_position().bounds for axis in axes] == positions
    assert axes[-2].lines[-1].get_ydata().tolist() == [pytest.approx(.305)]
    frame.plot_mode.set("Individual iterations")
    frame.plot()
    frame.plot_mode.set(mode)
    frame.plot()
    assert frame.figure_canvas is canvas and tuple(canvas.figure.axes) == axes

"""Mesh result rows arrive live and survive unsuccessful studies and report reloads."""
import json
import sys

import pytest

from whisper.workbench.cfd_mesh import MeshSettings
from whisper.workbench.cfd_run import DEFAULT_CONFIG, parse_config
from whisper.workbench.cfd_study import CaseFailed, StudyOptions, StudyStopped, mesh_point_from_config
from whisper.workbench.cfd_study_run import Su2StudyBackend, execute_study
from test_cfd_study_setup import root, ui


def completed_case(tmp_path, level):
    return {"point": "Run", "level": level, "directory": str(tmp_path / f"mesh_{level}" / "run"),
            "cells": 1000 * 2 ** level, "nodes": 600 * 2 ** level,
            "values": {"cl": .3 + level * .01, "cd": .01}, "max_y_plus": None, "seconds": 2}


def test_completed_cases_update_both_views_and_preserve_selection(ui, tmp_path, monkeypatch):
    frame = ui.mesh_study_frame
    # This test pumps poll() manually four times on a simulated active case.
    # Do not start four independent background loops on the shared Tk root.
    monkeypatch.setattr(frame, "after", lambda *args: None)
    frame.running = True
    first = completed_case(tmp_path, 0)
    frame.events.put({"case_progress": dict(first, iteration=10)})
    frame.poll()
    assert not frame.results.get_children()  # Provisional coefficients are not accepted results.
    frame.events.put({"stage": "solve", "case": first})
    frame.poll()
    items = frame.results.get_children()
    assert len(items) == 2
    assert frame.results.set(items[0], "cells") == "1,000"
    assert frame.results.set(items[0], "nodes") == "600"
    assert frame.results.set(items[0], "status") == "Converged"
    assert frame.results.set(items[0], "yplus") == "n/a"
    frame.results.selection_set(items[0])
    table = frame.results
    for mode in ("Mesh coefficients", "Grid refinement"):
        frame.plot_mode.set(mode)
        frame.plot()
        assert frame.results is table and frame.results.selection() == (items[0],)
    second = completed_case(tmp_path, 1)
    frame.events.put({"stage": "solve", "case": second})
    frame.poll()
    assert len(frame.results.get_children()) == 4  # No grid triplet required.
    assert frame.results.selection() == (items[0],)
    # Updating an existing case does not duplicate or recreate its rows.
    frame.events.put({"stage": "solve", "case": dict(first, values={"cl": .32, "cd": .012})})
    frame.poll()
    assert len(frame.results.get_children()) == 4
    assert frame.results.selection() == (items[0],)
    assert frame.results.set(items[0], "cfd") == "0.32"
    monkeypatch.setattr(ui, "_refresh_view_results", lambda **kwargs: None)
    frame.show_case()
    assert ui.view_case_directory.get() == first["directory"]
    frame.running = False


@pytest.mark.parametrize("status", ["failed", "limit_reached", "cancelled", "mesh_converged"])
def test_report_preserves_all_cases_and_can_reload_them(ui, tmp_path, monkeypatch, status):
    frame = ui.mesh_study_frame
    cases = [completed_case(tmp_path, level) for level in range(2)]
    for case in cases:
        frame.events.put({"stage": "solve", "case": case})
    frame.poll()
    report = {"mode": "mesh_only", "status": status, "directory": str(tmp_path),
              "grid_history": [], "completed_cases": cases}
    if status == "mesh_converged":
        selected = cases[0]  # The selected production mesh need not be the finest mesh.
        report.update(mesh_level=0, cells=selected["cells"], nodes=selected["nodes"], mesh_results=[
            {"point": "Run", "mesh_level": 0, "quantity": q, "cfd": v,
             "max_y_plus": None, "case_directory": selected["directory"]}
            for q, v in selected["values"].items()])
    frame.events.put({"done": report})
    frame.poll()
    items = frame.results.get_children()
    assert len(items) == 4
    assert [frame.results.set(item, "status") for item in items] == [
        *(2 * ["Selected mesh" if status == "mesh_converged" else "Converged"]),
        "Converged", "Converged"]
    saved_rows = [frame.results.item(item, "values") for item in items]
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    # Simulate loading into a fresh session, with no remembered live events.
    frame.live_cases.clear()
    monkeypatch.setattr("whisper.workbench.cfd_study_ui.filedialog.askopenfilename", lambda **kwargs: str(path))
    frame.load_report()
    assert [frame.results.item(item, "values") for item in frame.results.get_children()] == saved_rows
    assert frame._coefficient_data()[0]["CL"]["Run"] == {0: .3, 1: .31}


def test_completion_without_case_history_keeps_live_results(ui, tmp_path):
    frame = ui.mesh_study_frame
    frame.events.put({"stage": "solve", "case": completed_case(tmp_path, 0)})
    frame.events.put({"done": {"status": "failed", "reason": "Unexpected worker error"}})
    frame.poll()
    assert len(frame.results.get_children()) == 2


@pytest.mark.parametrize("mesh_only", [False, True])
def test_legacy_final_report_rows_still_open_the_correct_case(ui, tmp_path, monkeypatch, mesh_only):
    frame = ui.mesh_study_frame if mesh_only else ui.study_frame
    report = {"status": "mesh_converged" if mesh_only else "converged", "grid_history": []}
    row = {"point": "Run", "quantity": "cl", "cfd": .3, "case_directory": str(tmp_path)}
    if mesh_only:
        report.update(cells=1000, nodes=600, mesh_results=[dict(row, mesh_level=0, max_y_plus=.5)])
    else:
        report["comparisons"] = [dict(row, split="train", experimental=.3, error=0,
                                      alpha_deg=0, tolerance=.01, **{"pass": True})]
    frame.show_report(report)
    item, = frame.results.get_children()
    if mesh_only:
        assert frame.results.set(item, "cells") == "1,000"
        assert frame.results.set(item, "status") == "Selected mesh"
        assert frame.results.set(item, "yplus") == "0.5"
    frame.results.selection_set(item)
    monkeypatch.setattr(ui, "_refresh_view_results", lambda **kwargs: None)
    frame.show_case()
    assert ui.view_case_directory.get() == str(tmp_path)


@pytest.mark.parametrize("status", ["failed", "limit_reached", "cancelled"])
def test_execute_study_saves_completed_cases_even_on_failure(tmp_path, monkeypatch, status):
    directory = tmp_path / "study"
    runner = Su2StudyBackend(directory, [(0, 0), (1, 0), (.5, .1)], MeshSettings(),
                             DEFAULT_CONFIG, StudyOptions(), sys.executable)
    case = completed_case(directory, 0)
    def run(engine):
        engine.emit({"stage": "solve", "case": case})
        if status == "cancelled":
            runner.cancel.set()
        raise (StudyStopped if status == "limit_reached" else CaseFailed)("Second mesh stopped")
    monkeypatch.setattr("whisper.workbench.cfd_study_run.MeshStudyEngine.run", run)
    point = mesh_point_from_config(parse_config(DEFAULT_CONFIG))
    report = execute_study(directory, runner, [point], [], runner.options, {}, mesh_only=True)
    assert report["status"] == status
    assert report["completed_cases"] == [case]
    assert json.loads((directory / "report.json").read_text())["completed_cases"] == [case]

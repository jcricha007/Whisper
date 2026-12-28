"""Runner contract, GUI smoke checks, and optional installed SU2 integration."""
from dataclasses import replace
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import threading

import numpy as np
import pytest

from whisper.workbench.cfd_mesh import MeshSettings, generate_mesh
from whisper.workbench.cfd_run import DEFAULT_CONFIG, parse_config, update_config
from whisper.workbench.cfd_study import CaseFailed, CaseResult, MeshResult, Observation, Parameter, StudyOptions, StudyStopped, Tolerance, mesh_point_from_config, read_history
from whisper.workbench.cfd_study_run import Su2StudyBackend, _CaseHistory, execute_study, surface_y_plus


def config(model="SA"):
    return update_config(DEFAULT_CONFIG, {"SOLVER": "RANS", "KIND_TURB_MODEL": model,
        "MACH_NUMBER": ".15", "REYNOLDS_NUMBER": "6000000", "REYNOLDS_LENGTH": "1",
        "MARKER_EULER": "( NONE )", "MARKER_HEATFLUX": "( airfoil, 0 )",
        "CONV_NUM_METHOD_FLOW": "ROE", "MUSCL_FLOW": "YES", "CFL_NUMBER": "1"})


def backend(tmp_path, **kwargs):
    return Su2StudyBackend(tmp_path, [(0, 0), (1, 0), (.5, .1)],
        MeshSettings(boundary_layer_enabled=True), config(),
        StudyOptions(stability_window=5, max_iterations=40), sys.executable, **kwargs)


def test_case_config_preserves_fixed_model_and_conditions(tmp_path):
    runner = backend(tmp_path)
    row = Observation("one", 3, .2, 5e6, {"cd": .01})
    values = parse_config(runner.case_config("mesh.su2", {"FREESTREAM_NU_FACTOR": 4}, row, 500))
    assert values["SOLVER"] == "RANS"
    assert values["KIND_TURB_MODEL"] == "SA"
    assert values["AOA"] == "3"
    assert values["MACH_NUMBER"] == "0.2"
    assert values["REYNOLDS_NUMBER"] == "5000000"
    assert values["REF_AREA"] == "1.0"
    assert values["FREESTREAM_NU_FACTOR"] == "4"
    assert values["CONV_STARTITER"] == "10"
    assert values["CONV_RESIDUAL_MINVAL"] == "-7"
    assert "RMS_ENERGY" in values["CONV_FIELD"] and "RMS_NU_TILDE" in values["CONV_FIELD"]
    assert "AERO_COEFF" in values["HISTORY_OUTPUT"]


FAKE_SOLVER = '''import csv
from pathlib import Path
text = Path("case.cfg").read_text()
iterations = int(next(line.split("=")[1] for line in text.splitlines() if line.startswith("ITER=")))
history_name = next(line.split("=")[1].strip() for line in text.splitlines() if line.startswith("CONV_FILENAME="))
restarted = "RESTART_SOL= YES" in text
previous = max(0, len(Path("history.csv").read_text().splitlines()) - 1) if restarted else 0
if restarted:
    assert Path("restart_flow.dat").read_text() == "saved solution"
with Path(history_name + ".csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["Inner_Iter", "CL", "CD", "rms[Rho]", "rms[nu]"])
    for i in range(iterations):
        residual = -1 if i + previous < 5 or iterations + previous < 40 else -9
        w.writerow([i, .3, .01, residual, residual])
Path("surface_flow.vtk").write_text('# vtk DataFile Version 3.0\\ntest\\nASCII\\nPOINT_DATA 1\\nSCALARS Y_Plus double 1\\nLOOKUP_TABLE default\\n0.5\\n')
for name in ("restart_flow.dat", "flow.vtu", "surface_flow.csv"):
    Path(name).write_text("saved solution")
'''


EARLY_SOLVER = '''import csv
from pathlib import Path
text = Path("case.cfg").read_text()
settings = {line.split("=", 1)[0].strip(): line.split("=", 1)[1].strip()
            for line in text.splitlines() if "=" in line and not line.startswith("%")}
restarted = settings["RESTART_SOL"] == "YES"
if restarted:
    assert settings["SOLUTION_FILENAME"] == "restart_flow"
    assert Path("restart_flow.dat").read_text() == "saved solution"
with Path(settings["CONV_FILENAME"] + ".csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["Inner_Iter", "CL", "CD", "CMz", "rms[Rho]", "rms[RhoE]"])
    for i in range(min(12, int(settings["ITER"]))):
        residual = -1 if i < 5 and not restarted else -9
        # Native convergence can stop before the application's window is stable.
        cl = .3 if restarted else (.3 + .01*i if DRIFT else .3)
        energy = -5 if BAD_ENERGY else residual
        moment = .001*i if BAD_MOMENT else .01
        w.writerow([i, cl, .01, moment, residual, energy])
Path("surface_flow.vtk").write_text('# vtk DataFile Version 3.0\\ntest\\nASCII\\nPOINT_DATA 1\\nSCALARS Y_Plus double 1\\nLOOKUP_TABLE default\\n0.5\\n')
for name in ("restart_flow.dat", "flow.vtu", "surface_flow.csv"):
    if name != MISSING_OUTPUT:
        Path(name).write_text("saved solution")
'''


def early_runner(tmp_path, monkeypatch, *, mesh_only=False, drift=False,
                 bad_energy=False, bad_moment=False, missing_output=""):
    script = tmp_path / "early_solver.py"
    script.write_text(f"DRIFT={drift!r}\nBAD_ENERGY={bad_energy!r}\nBAD_MOMENT={bad_moment!r}\n"
                      f"MISSING_OUTPUT={missing_output!r}\n" + EARLY_SOLVER)
    monkeypatch.setattr("whisper.workbench.cfd_study_run.build_su2_command", lambda *a, **k: [sys.executable, str(script)])
    runner = backend(tmp_path)
    runner.options.max_iterations = 60
    if mesh_only:
        runner.config = DEFAULT_CONFIG
        runner.requires_wall_resolution = False
        point = mesh_point_from_config(parse_config(runner.config), moment=bad_moment)
    else:
        point = Observation("point", 0, .15, 6e6, {"cd": .01, **({"cm": .01} if bad_moment else {})})
    mesh_path = tmp_path / "input.su2"
    mesh_path.write_text("dummy mesh")
    mesh = MeshResult(0, mesh_path, 100, 60, runner.base_mesh)
    return runner, mesh, point


@pytest.mark.parametrize("mesh_only", [False, True])
def test_native_early_exit_accepts_both_modes_with_solution_files(tmp_path, monkeypatch, mesh_only):
    runner, mesh, point = early_runner(tmp_path, monkeypatch, mesh_only=mesh_only)
    events = []
    runner.emit = events.append
    result = runner.evaluate(mesh, {}, [point])[0]
    convergence = json.loads((Path(result.directory) / "convergence.json").read_text())
    assert convergence["early_stop"] and convergence["iterations"] == 12
    assert convergence["iteration_budget"] == 60 and convergence["solver_runs"] == 1
    assert len(read_history(Path(result.directory) / "history.csv")["cd"]) == 12
    assert all((Path(result.directory) / name).is_file() for name in
               ("restart_flow.dat", "flow.vtu", "surface_flow.vtk", "surface_flow.csv"))
    assert any("after 12 of 60" in event.get("message", "") for event in events)


@pytest.mark.parametrize("mesh_only", [False, True])
def test_case_with_4000_ceiling_accepts_1900_iterations_without_budget_stages(tmp_path, monkeypatch, mesh_only):
    runner, mesh, point = early_runner(tmp_path, monkeypatch, mesh_only=mesh_only)
    runner.options.max_iterations = 4000
    runner.options.convergence_check_interval = 1900
    script = tmp_path / "early_solver.py"
    script.write_text(script.read_text().replace("min(12,", "min(1900,"))
    events = []
    runner.emit = events.append
    result = runner.evaluate(mesh, {}, [point])[0]
    directory = Path(result.directory)
    convergence = json.loads((directory / "convergence.json").read_text())
    assert convergence["iterations"] == 1900 and convergence["iteration_budget"] == 4000
    assert convergence["solver_runs"] == 1 and convergence["early_stop"]
    assert parse_config((directory / "case.cfg").read_text())["ITER"] == "1900"
    starts = [event["solver_started"] for event in events if "solver_started" in event]
    assert len(starts) == 1 and starts[0]["budget"] == 4000
    assert len(read_history(directory / "history.csv")["cd"]) == 1900


def test_native_candidate_with_drifting_lift_resumes_without_resetting_history(tmp_path, monkeypatch):
    runner, mesh, point = early_runner(tmp_path, monkeypatch, drift=True)
    result = runner.evaluate(mesh, {}, [point])[0]
    directory = Path(result.directory)
    convergence = json.loads((directory / "convergence.json").read_text())
    assert convergence["pass"] and convergence["iterations"] == 24
    assert convergence["solver_runs"] == 2 and convergence["early_stop"]
    history = read_history(directory / "history.csv")
    assert history["cl"][11] == pytest.approx(.41) and history["cl"][12] == .3
    assert history["rmsrho"][:5] == [-1] * 5
    with (directory / "history.csv").open(newline="") as stream:
        import csv
        assert [float(row["Inner_Iter"]) for row in csv.DictReader(stream)] == list(range(24))


@pytest.mark.parametrize("adaptive", [False, True])
def test_restart_diagnostic_only_reports_adaptive_controller_once(tmp_path, monkeypatch, adaptive):
    runner, mesh, point = early_runner(tmp_path, monkeypatch, bad_energy=True)
    runner.config = update_config(runner.config, {"CFL_ADAPT": "YES" if adaptive else "NO"})
    events = []
    runner.emit = events.append
    with pytest.raises(CaseFailed, match="Iteration budget exhausted"):
        runner.evaluate(mesh, {}, [point])
    messages = [event for event in events if "adaptive controller" in event.get("message", "")]
    assert len(messages) == int(adaptive)
    starts = [event["solver_started"] for event in events if "solver_started" in event]
    assert len(starts) > 2  # The diagnostic does not repeat at every restart.
    settings = parse_config((Path(starts[-1]["directory"]) / "case.cfg").read_text())
    assert settings["CFL_ADAPT"] == ("YES" if adaptive else "NO")


@pytest.mark.parametrize("failure", ["energy", "moment", "output"])
def test_native_early_exit_never_accepts_failed_metrics_or_missing_files(tmp_path, monkeypatch, failure):
    runner, mesh, point = early_runner(tmp_path, monkeypatch, bad_energy=failure == "energy",
        bad_moment=failure == "moment", missing_output="flow.vtu" if failure == "output" else "")
    match = "required solution files" if failure == "output" else "Iteration budget exhausted"
    with pytest.raises(CaseFailed, match=match):
        runner.evaluate(mesh, {}, [point])
    assert not runner.cache


def test_partial_live_history_is_not_used_until_record_is_complete(tmp_path):
    history = _CaseHistory(tmp_path)
    history.begin()
    history.source.write_text('"Inner_Iter", "CL", "CD", "rms[Rho]"\n0,.3,.01,-1\n1,.3')
    history.poll()
    assert history.rows == 1
    with history.source.open("a") as stream:
        stream.write(",.01,-9\n")
    history.poll(final=True)
    assert history.rows == 2
    assert read_history(history.path)["rmsrho"] == [-1, -9]


def test_nonfinite_native_history_is_rejected_before_acceptance(tmp_path, monkeypatch):
    runner, mesh, point = early_runner(tmp_path, monkeypatch)
    script = tmp_path / "early_solver.py"
    script.write_text(script.read_text().replace("energy = -5 if BAD_ENERGY else residual", "energy = float('nan')"))
    with pytest.raises(CaseFailed, match="non-finite history"):
        runner.evaluate(mesh, {}, [point])
    assert not runner.cache


def test_continuations_cannot_reset_the_required_residual_reduction(tmp_path, monkeypatch):
    runner, mesh, point = early_runner(tmp_path, monkeypatch)
    runner.options.residual_reduction = 10
    with pytest.raises(CaseFailed, match="requested residual reduction"):
        runner.evaluate(mesh, {}, [point])
    assert not runner.cache


def test_case_timeout_stops_solver_without_accepting_or_caching(tmp_path, monkeypatch):
    runner, mesh, point = early_runner(tmp_path, monkeypatch)
    (tmp_path / "early_solver.py").write_text("import time\ntime.sleep(30)\n")
    runner.options.case_timeout_s = .1
    with pytest.raises(CaseFailed, match="Case runtime limit"):
        runner.evaluate(mesh, {}, [point])
    assert not runner.cache


def test_continuation_cannot_accept_stale_solution_files(tmp_path, monkeypatch):
    runner, mesh, point = early_runner(tmp_path, monkeypatch, drift=True)
    script = tmp_path / "early_solver.py"
    script.write_text(script.read_text().replace("if name != MISSING_OUTPUT:",
                      "if name != MISSING_OUTPUT and not (restarted and name == 'flow.vtu'):"))
    with pytest.raises(CaseFailed, match="refresh final solution files"):
        runner.evaluate(mesh, {}, [point])
    assert not runner.cache


def test_unconverged_continuation_cannot_reuse_a_stale_restart(tmp_path, monkeypatch):
    runner, mesh, point = early_runner(tmp_path, monkeypatch, bad_energy=True)
    script = tmp_path / "early_solver.py"
    script.write_text(script.read_text().replace("if name != MISSING_OUTPUT:",
                      "if name != MISSING_OUTPUT and not (restarted and name == 'restart_flow.dat'):"))
    with pytest.raises(CaseFailed, match="refresh final solution files: restart_flow.dat"):
        runner.evaluate(mesh, {}, [point])
    assert not runner.cache


def test_case_uses_full_ceiling_from_first_launch_and_caches_converged_result(tmp_path, monkeypatch):
    script = tmp_path / "fake_solver.py"
    script.write_text(FAKE_SOLVER)
    monkeypatch.setattr("whisper.workbench.cfd_study_run.build_su2_command", lambda *a, **k: [sys.executable, str(script)])
    runner = backend(tmp_path)
    mesh_path = tmp_path / "input.su2"
    mesh_path.write_text("dummy mesh")
    mesh = MeshResult(0, mesh_path, 100, 60, runner.base_mesh)
    events = []
    runner.emit = events.append
    obs = Observation("drag_only", 0, .15, 6e6, {"cd": .01})
    first = runner.evaluate(mesh, {"FREESTREAM_NU_FACTOR": 3}, [obs])[0]
    assert first.values == {"cl": pytest.approx(.3), "cd": pytest.approx(.01)}
    assert Path(first.directory).name == "run"
    convergence = json.loads((Path(first.directory) / "convergence.json").read_text())
    assert convergence["iterations"] == 40 and convergence["solver_runs"] == 1
    history = read_history(Path(first.directory) / "history.csv")
    assert history["rmsrho"][:5] == [-1] * 5
    assert history["rmsrho"][5:] == [-9] * 35
    settings = parse_config((Path(first.directory) / "case.cfg").read_text())
    assert settings["RESTART_SOL"] == "NO" and settings["ITER"] == "40"
    assert runner.evaluate(mesh, {"FREESTREAM_NU_FACTOR": 3}, [obs])[0] is first
    assert runner.case_number == 1
    starts = [event["solver_started"] for event in events if "solver_started" in event]
    assert [event["budget"] for event in starts] == [40]
    assert len({event["directory"] for event in starts}) == 1
    assert [event["completed_iterations"] for event in starts] == [0]
    assert len([event for event in events if "solver_finished" in event]) == 1
    accepted = [event["case"] for event in events if "case" in event]
    assert len(accepted) == 1 and accepted[0]["cells"] == 100 and accepted[0]["nodes"] == 60
    assert not any("Extending" in event.get("message", "") for event in events)


def test_exhausted_case_fails_at_one_ceiling_without_another_launch(tmp_path, monkeypatch):
    runner, mesh, point = early_runner(tmp_path, monkeypatch)
    script = tmp_path / "early_solver.py"
    script.write_text(script.read_text().replace("min(12,", "min(60,").replace(
        "residual = -1 if i < 5 and not restarted else -9", "residual = -1"))
    events = []
    runner.emit = events.append
    with pytest.raises(CaseFailed, match="Iteration budget exhausted"):
        runner.evaluate(mesh, {}, [point])
    assert not runner.cache
    starts = [event["solver_started"] for event in events if "solver_started" in event]
    assert len(starts) == 1 and starts[0]["budget"] == 60
    convergence = json.loads((Path(starts[0]["directory"]) / "convergence.json").read_text())
    assert not convergence["pass"] and convergence["iterations"] == 60


@pytest.mark.parametrize("mesh_only", [False, True])
def test_legacy_setup_loads_maximum_and_ignores_initial_budget(ui, tmp_path, monkeypatch, mesh_only, study_assets):
    frame = ui.mesh_study_frame if mesh_only else ui.study_frame
    assert "initial_iterations" not in frame.settings
    path = tmp_path / "legacy_setup.json"
    monkeypatch.setattr("whisper.workbench.cfd_study_ui.filedialog.asksaveasfilename", lambda **kw: str(path))
    monkeypatch.setattr("whisper.workbench.cfd_study_ui.filedialog.askopenfilename", lambda **kw: str(path))
    frame.save_setup()
    payload = json.loads(path.read_text())
    assert "initial_iterations" not in payload["settings"]
    payload["settings"].update(initial_iterations="6000", max_iterations="4000")
    payload["settings"].pop("convergence_check_interval", None)
    path.write_text(json.dumps(payload))
    frame.settings["convergence_check_interval"].set("250")
    errors = []
    monkeypatch.setattr("whisper.workbench.cfd_study_ui.messagebox.showerror", lambda *args, **kw: errors.append(args))
    frame.load_setup()
    assert not errors
    assert frame.collect_options().max_iterations == 4000
    assert frame.collect_options().convergence_check_interval == 100
    assert "initial_iterations" not in frame.accuracy_help_buttons


@pytest.mark.parametrize("mesh_only", [False, True])
@pytest.mark.parametrize("interval, expected", [(100, [100, 200]), (150, [150, 300]),
                                                (200, [200]), (1000, [400])])
def test_scheduled_checks_use_interval_under_one_ceiling(tmp_path, monkeypatch, mesh_only, interval, expected):
    runner, mesh, point = early_runner(tmp_path, monkeypatch, mesh_only=mesh_only)
    runner.options.max_iterations = 400
    runner.options.convergence_check_interval = interval
    (tmp_path / "early_solver.py").write_text(FAKE_SOLVER.replace(
        "residual = -1 if i + previous < 5 or iterations + previous < 40 else -9",
        "residual = -1 if i + previous < 170 else -9"))
    events = []
    runner.emit = events.append
    result = runner.evaluate(mesh, {}, [point])[0]
    starts = [event["solver_started"] for event in events if "solver_started" in event]
    assert [event["check_at_iteration"] for event in starts] == expected
    assert {event["budget"] for event in starts} == {400}
    assert {event["directory"] for event in starts} == {result.directory}
    assert [event["completed_iterations"] for event in starts] == [0, *expected[:-1]]
    convergence = json.loads((Path(result.directory) / "convergence.json").read_text())
    assert convergence["pass"] and convergence["iterations"] == expected[-1]
    assert convergence["check_interval"] == interval
    assert len(read_history(Path(result.directory) / "history.csv")["cd"]) == expected[-1]
    settings = parse_config((Path(result.directory) / "case.cfg").read_text())
    assert int(settings["CONV_STARTITER"]) > int(settings["ITER"])


@pytest.mark.parametrize("interval, expected", [(3, [12, 15, 18, 20]), (15, [15, 20])])
def test_interval_waits_for_windows_and_checks_partial_final_block(tmp_path, monkeypatch, interval, expected):
    runner, mesh, point = early_runner(tmp_path, monkeypatch)
    runner.options.max_iterations = 20
    runner.options.convergence_check_interval = interval
    (tmp_path / "early_solver.py").write_text(FAKE_SOLVER.replace(
        "residual = -1 if i + previous < 5 or iterations + previous < 40 else -9", "residual = -1"))
    events = []
    runner.emit = events.append
    with pytest.raises(CaseFailed, match="Iteration budget exhausted"):
        runner.evaluate(mesh, {}, [point])
    starts = [event["solver_started"] for event in events if "solver_started" in event]
    assert [event["check_at_iteration"] for event in starts] == expected
    assert not runner.cache
    convergence = json.loads((Path(starts[-1]["directory"]) / "convergence.json").read_text())
    assert convergence["iterations"] == 20 and not convergence["pass"]


@pytest.mark.parametrize("mesh_only", [False, True])
def test_check_interval_is_editable_and_saved_in_both_workflows(ui, tmp_path, monkeypatch, mesh_only, study_assets):
    frame = ui.mesh_study_frame if mesh_only else ui.study_frame
    assert frame.collect_options().convergence_check_interval == 100
    assert "convergence_check_interval" in frame.accuracy_help_buttons
    frame.settings["convergence_check_interval"].set("200")
    path = tmp_path / "setup.json"
    monkeypatch.setattr("whisper.workbench.cfd_study_ui.filedialog.asksaveasfilename", lambda **kw: str(path))
    monkeypatch.setattr("whisper.workbench.cfd_study_ui.filedialog.askopenfilename", lambda **kw: str(path))
    frame.save_setup()
    assert json.loads(path.read_text())["settings"]["convergence_check_interval"] == "200"
    frame.settings["convergence_check_interval"].set("150")
    frame.load_setup()
    assert frame.collect_options().convergence_check_interval == 200


def test_cancellation_stops_child_process_and_does_not_cache(tmp_path, monkeypatch):
    script = tmp_path / "wait_solver.py"
    script.write_text("import time\ntime.sleep(30)\n")
    monkeypatch.setattr("whisper.workbench.cfd_study_run.build_su2_command", lambda *a, **k: [sys.executable, str(script)])
    runner = backend(tmp_path)
    events = []
    runner.emit = events.append
    mesh_path = tmp_path / "input.su2"
    mesh_path.write_text("dummy mesh")
    timer = threading.Timer(.4, runner.cancel.set)
    timer.start()
    try:
        with pytest.raises(StudyStopped, match="cancelled"):
            runner.evaluate(MeshResult(0, mesh_path, 100, 60, runner.base_mesh), {},
                            [Observation("point", 0, .15, 6e6, {"cd": .01})])
    finally:
        timer.cancel()
    assert not runner.cache
    finish = next(event["solver_finished"] for event in events if "solver_finished" in event)
    assert finish["cancelled"] and finish["return_code"] is not None


def test_failure_report_preserves_inputs_and_does_not_export_candidate(tmp_path, monkeypatch):
    directory = tmp_path / "study"
    runner = backend(directory, threads=3)
    monkeypatch.setattr(runner, "mesh", lambda level: (_ for _ in ()).throw(CaseFailed("bad mesh")))
    report = execute_study(directory, runner, [Observation("p", 0, .15, 6e6, {"cd": .01})],
        [Parameter("FREESTREAM_NU_FACTOR", 3, .1, 20)], runner.options, {})
    assert report["status"] == "failed"
    assert "bad mesh" in report["reason"]
    assert (directory / "study.json").exists()
    assert json.loads((directory / "study.json").read_text())["threads"] == 3
    assert (directory / "report.json").exists()
    assert not (directory / "candidate").exists()


def test_completed_study_exports_portable_candidate_and_comparisons(tmp_path, monkeypatch):
    directory = tmp_path / "study"
    runner = backend(directory)
    original = runner.config
    def mesh(level):
        if level not in runner.meshes:
            path = directory / f"mesh_{level}.su2"
            path.write_text("NDIME= 2\n")
            runner.meshes[level] = MeshResult(level, path, 2 ** (level + 6), 2 ** (level + 5), runner.base_mesh)
        return runner.meshes[level]
    monkeypatch.setattr(runner, "mesh", mesh)
    monkeypatch.setattr(runner, "evaluate", lambda mesh, params, obs: [
        CaseResult({"cl": 0, "cd": .01 + .002 * params["FREESTREAM_NU_FACTOR"]}, max_y_plus=.5) for _ in obs])
    report = execute_study(directory, runner, [Observation("p", 0, .15, 6e6, {"cd": .016})],
        [Parameter("FREESTREAM_NU_FACTOR", 1, .1, 5)], runner.options, {})
    assert report["status"] == "calibrated_no_holdout"
    assert (directory / "comparison.csv").exists()
    candidate = parse_config((directory / "candidate" / "point_001.cfg").read_text())
    assert candidate["MESH_FILENAME"] == "mesh.su2"
    assert (directory / "candidate" / candidate["MESH_FILENAME"]).exists()
    assert float(candidate["FREESTREAM_NU_FACTOR"]) == pytest.approx(report["parameters"]["FREESTREAM_NU_FACTOR"])
    assert runner.config == original
    assert json.loads((directory / "study.json").read_text())["software"]["solver_executable_sha256"]


@pytest.mark.parametrize("text", [
    "# vtk DataFile Version 3.0\ntest\nASCII\nPOINT_DATA 1\nSCALARS Y_Plus double 1\nLOOKUP_TABLE default\nnan\n",
    "# vtk DataFile Version 3.0\ntest\nASCII\nPOINT_DATA 2\nSCALARS Y_Plus double 1\nLOOKUP_TABLE default\n.5\n",
    "# vtk DataFile Version 3.0\ntest\nBINARY\n",
])
def test_bad_wall_output_rejected(tmp_path, text):
    path = tmp_path / "surface.vtk"
    path.write_text(text)
    with pytest.raises(CaseFailed, match="near-wall"):
        surface_y_plus(path)


@pytest.fixture
def ui():
    import tkinter as tk
    from whisper.workbench.cfd_ui import CfdUI
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Tk display unavailable")
    root.withdraw()
    app = CfdUI(root)
    yield app
    root.destroy()


def test_gui_tab_and_drag_only_import(ui):
    study = ui.study_frame
    assert "Full pipeline optimization" in [ui.notebook.tab(t, "text") for t in ui.notebook.tabs()]
    study.data.delete("1.0", "end")
    study.data.insert("1.0", "alpha_deg,cd\n0,.01\n")
    study.check_data()
    assert "CM: 0" in study.data_summary.get()
    study.collect_options().validate()
    # A settings snapshot does not require a mesh on disk.
    ui.run_values["SOLVER"].set("RANS")
    assert ui._run_form_updates()["SOLVER"] == "RANS"
    ui.run_values["KIND_TURB_MODEL"].set("SST")
    study.model_defaults()
    assert study.parameters["FREESTREAM_TURBULENCEINTENSITY"][0].get()
    assert not study.parameters["FREESTREAM_NU_FACTOR"][0].get()


@pytest.mark.parametrize("mesh_only", [False, True])
def test_decimal_precision_ui_preserves_custom_values_and_saved_modes(ui, tmp_path, monkeypatch, mesh_only, study_assets):
    frame = ui.mesh_study_frame if mesh_only else ui.study_frame
    if not mesh_only:
        frame.data.delete("1.0", "end")
        frame.data.insert("1.0", "alpha_deg,cl,cd\n0,.3,.01\n")
    custom = frame.tolerances[("grid", "cl", "absolute")].get()
    assert frame.tolerance_panel.winfo_manager() == "pack"
    assert frame.decimal_panel.winfo_manager() == ""
    frame.accuracy_mode.set("Decimal places")
    frame.decimal_places["cl"].set("2")
    frame.decimal_places["cd"].set("4")
    options = frame.collect_options()
    assert options.decimal_places == {"cl": 2, "cd": 4, "cm": 3}
    assert options.grid["cl"].absolute == .005
    assert options.grid["cd"].absolute == pytest.approx(.00005)
    assert options.iteration["cd"].absolute == pytest.approx(.000005)
    assert frame.decimal_panel.winfo_manager() == "pack"
    assert frame.tolerance_panel.winfo_manager() == ""
    assert frame.precision_previews["cl"].get() == "0.00"
    assert frame.tolerances[("grid", "cl", "absolute")].get() == custom
    path = tmp_path / "precision_setup.json"
    monkeypatch.setattr("whisper.workbench.cfd_study_ui.filedialog.asksaveasfilename", lambda **kw: str(path))
    monkeypatch.setattr("whisper.workbench.cfd_study_ui.filedialog.askopenfilename", lambda **kw: str(path))
    frame.save_setup()
    frame.accuracy_mode.set("Tolerance values")
    frame.decimal_places["cd"].set("2")
    frame.load_setup()
    assert frame.collect_options().decimal_places == {"cl": 2, "cd": 4, "cm": 3}
    frame.accuracy_mode.set("Tolerance values")
    assert frame.tolerances[("grid", "cl", "absolute")].get() == custom
    assert frame.tolerance_panel.winfo_manager() == "pack"
    assert frame.decimal_panel.winfo_manager() == ""
    # Old setups must not inherit whichever decimal mode was last used.
    payload = json.loads(path.read_text())
    payload.pop("accuracy_mode")
    payload.pop("decimal_places")
    path.write_text(json.dumps(payload))
    frame.load_setup()
    assert frame.collect_options().decimal_places == {}
    # Previous mixed per-output setups retain their effective acceptance limits.
    payload["precision_modes"] = {"cl": "Decimal places", "cd": "Decimal places", "cm": "Tolerance values"}
    payload["decimal_places"] = {"cl": "2", "cd": "4", "cm": "3"}
    path.write_text(json.dumps(payload))
    frame.load_setup()
    migrated = frame.collect_options()
    assert frame.accuracy_mode.get() == "Tolerance values"
    assert migrated.grid["cl"].absolute == .005
    assert migrated.grid["cd"].absolute == pytest.approx(.00005)
    assert "equivalent tolerance values" in frame.message.get()
    payload["precision_modes"]["cm"] = "Decimal places"
    path.write_text(json.dumps(payload))
    frame.load_setup()
    assert frame.accuracy_mode.get() == "Decimal places"


@pytest.mark.parametrize("mesh_only", [False, True])
def test_decimal_precision_ignores_hidden_custom_fields_and_validates_places(ui, mesh_only):
    frame = ui.mesh_study_frame if mesh_only else ui.study_frame
    if not mesh_only:
        frame.data.delete("1.0", "end")
        frame.data.insert("1.0", "alpha_deg,cd,cd_tol\n0,.01,.00001\n")
    frame.accuracy_mode.set("Decimal places")
    frame.decimal_places["cd"].set("2")
    frame.tolerances[("grid", "cd", "absolute")].set("unused")
    resolved = frame.collect_options()
    expected = .0005 if mesh_only else 2.5e-7
    assert resolved.iteration["cd"].absolute == pytest.approx(expected)
    frame.decimal_places["cd"].set("9")
    with pytest.raises(ValueError, match="decimal places"):
        frame.collect_options()
    frame.decimal_places["cd"].set("2.5")
    with pytest.raises(ValueError):
        frame.collect_options()


@pytest.mark.parametrize("mesh_only", [False, True])
def test_solver_uses_decimal_precision_for_acceptance(tmp_path, monkeypatch, mesh_only):
    runner, mesh, point = early_runner(tmp_path, monkeypatch, mesh_only=mesh_only)
    runner.options.decimal_places = {"cl": 2, "cd": 4}
    script = tmp_path / "early_solver.py"
    script.write_text(script.read_text().replace(
        "cl = .3 if restarted else (.3 + .01*i if DRIFT else .3)", "cl = .3 + .00002*i"))
    result = runner.evaluate(mesh, {}, [point])[0]
    convergence = json.loads((Path(result.directory) / "convergence.json").read_text())
    assert convergence["pass"] and convergence["solver_runs"] == 1
    assert convergence["decimal_places"] == {"cl": 2, "cd": 4}
    assert convergence["run_tolerances"]["cl"]["absolute"] == pytest.approx(.0005)
    assert convergence["run_tolerances"]["cd"]["absolute"] == pytest.approx(.000005)


@pytest.mark.parametrize("mesh_only", [False, True])
def test_decimal_solver_acceptance_retains_experimental_fit_budget(tmp_path, monkeypatch, mesh_only):
    runner, mesh, point = early_runner(tmp_path, monkeypatch, mesh_only=mesh_only)
    runner.options.decimal_places = {"cd": 2}
    script = tmp_path / "early_solver.py"
    script.write_text(script.read_text().replace("[i, cl, .01, moment", "[i, cl, .01 + .000006*i, moment"))
    if mesh_only:
        assert runner.evaluate(mesh, {}, [point])[0].values["cd"] > .01
    else:
        with pytest.raises(CaseFailed, match="CD still drifting"):
            runner.evaluate(mesh, {}, [point])


def test_gui_report_plot_and_case_view(ui, tmp_path):
    report = {"status": "calibrated_no_holdout", "directory": str(tmp_path), "fit_reason": "done",
              "comparisons": [{"point": "p", "split": "train", "quantity": "cd", "alpha_deg": 0,
                  "experimental": .01, "cfd": .0101, "error": .0001, "tolerance": .0005,
                  "pass": True, "case_directory": str(tmp_path)}]}
    study = ui.study_frame
    study.show_report(report)
    assert study.results.get_children() == ("0",)
    assert study.figure_canvas is not None
    study.results.selection_set("0")
    study.show_case()
    assert ui.view_case_directory.get() == str(tmp_path)


SU2 = os.environ.get("WHISPER_TEST_SU2")


@pytest.mark.skipif(not SU2, reason="Set WHISPER_TEST_SU2 for real installed-solver checks")
@pytest.mark.parametrize("model,params", [
    ("EULER", {}),
    ("SA", {"FREESTREAM_NU_FACTOR": 3}),
    ("SST", {"FREESTREAM_TURBULENCEINTENSITY": .005, "FREESTREAM_TURB2LAMVISCRATIO": 10}),
])
def test_real_su2_accepts_study_config(tmp_path, model, params):
    runner = backend(tmp_path)
    runner.config = DEFAULT_CONFIG if model == "EULER" else config(model)
    path = tmp_path / "case.cfg"
    (tmp_path / "mesh.su2").write_text("NDIME= 2\n")
    point = mesh_point_from_config(parse_config(runner.config)) if model == "EULER" else Observation("p", 0, .15, 6e6, {"cd": .01})
    path.write_text(runner.case_config("mesh.su2", params, point, 20))
    process = subprocess.run([SU2, "-d", str(path)], cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert process.returncode == 0, process.stdout + process.stderr


@pytest.mark.skipif(not SU2, reason="Set WHISPER_TEST_SU2 for actual Gmsh/SU2 smoke run")
@pytest.mark.parametrize("confirm_continuation", [False, True])
def test_real_su2_stops_early_and_saves_final_solution(tmp_path, monkeypatch, confirm_continuation):
    pytest.importorskip("gmsh")
    x = (1 - np.cos(np.linspace(0, np.pi, 31))) / 2
    y = .6 * (.2969 * np.sqrt(x) - .1260*x - .3516*x*x + .2843*x**3 - .1036*x**4)
    coords = list(zip(x[::-1], y[::-1])) + list(zip(x[1:-1], -y[1:-1]))
    runner = Su2StudyBackend(tmp_path, coords,
        MeshSettings(airfoil_size_fraction=.04, farfield_radius_chords=3, farfield_size_fraction=.5),
        update_config(DEFAULT_CONFIG, {"MACH_NUMBER": ".15", "CFL_NUMBER": "1",
                      "REF_DIMENSIONALIZATION": "FREESTREAM_VEL_EQ_MACH"}),
        StudyOptions(stability_window=5, max_iterations=200, convergence_check_interval=25,
                     residual_log10=-.01, residual_reduction=.01,
                     iteration={q: Tolerance(1) for q in ("cl", "cd", "cm")}), SU2)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(1) as pool:
        mesh = pool.submit(runner.mesh, 0).result(timeout=60)
    if confirm_continuation:
        from whisper.workbench.cfd_study_run import assess_history as original_assess
        checks = []
        def confirm(history, required, options):
            result = original_assess(history, required, options)
            checks.append(len(history["cd"]))
            return (False, result[1], "Additional confirmation required.") if len(checks) == 1 else result
        monkeypatch.setattr("whisper.workbench.cfd_study_run.assess_history", confirm)
    result = runner.evaluate(mesh, {}, [mesh_point_from_config(parse_config(runner.config))])[0]
    directory = Path(result.directory)
    convergence = json.loads((directory / "convergence.json").read_text())
    assert convergence["pass"]
    assert convergence["early_stop"]
    assert 10 <= convergence["iterations"] < 200
    if confirm_continuation:
        assert convergence["solver_runs"] >= 2
        assert checks == [25, 50]
    assert convergence["iterations"] == (50 if confirm_continuation else 25)
    assert convergence["check_interval"] == 25
    assert "Exit Success" in (directory / "solver.log").read_text()
    assert all((directory / name).stat().st_size > 0 for name in
               ("restart_flow.dat", "flow.vtu", "surface_flow.vtk", "surface_flow.csv"))
    assert convergence["iteration_budget"] == 200
    from whisper.workbench.cfd_study_live import LiveSolverFiles
    reader = LiveSolverFiles(directory, numerical_console=True)
    output = ""
    while reader.offsets["solver.log"] < (directory / "solver.log").stat().st_size:
        output += reader.poll()[0]
    assert output.count("Inner_Iter") == 1 and "Exit Success" not in output
    iterations = [int(line.split("|")[1]) for line in output.splitlines()
                  if line.startswith("|") and "Inner_Iter" not in line]
    assert iterations == list(range(convergence["iterations"]))
    if confirm_continuation:
        # Fixed-CFL check/restart boundaries must not invent residual changes.
        baseline = tmp_path / "uninterrupted"
        baseline.mkdir()
        import shutil
        shutil.copy2(mesh.path, baseline / "mesh.su2")
        count = convergence["iterations"]
        (baseline / "case.cfg").write_text(update_config(runner.case_config(
            "mesh.su2", {}, mesh_point_from_config(parse_config(runner.config)), count),
            {"CONV_STARTITER": str(count + 1)}))
        with (baseline / "solver.log").open("w") as log:
            process = subprocess.run([SU2, "-t", "1", "case.cfg"], cwd=baseline,
                                     stdout=log, stderr=subprocess.STDOUT, timeout=30)
        assert process.returncode == 0
        uninterrupted = read_history(baseline / "history.csv")
        resumed = read_history(directory / "history.csv")
        for key in uninterrupted:
            assert resumed[key] == pytest.approx(uninterrupted[key], rel=0, abs=1e-12)


@pytest.mark.skipif(not SU2, reason="Set WHISPER_TEST_SU2 for actual Gmsh/SU2 smoke run")
def test_real_gmsh_worker_and_su2_history_contract(tmp_path):
    pytest.importorskip("gmsh")
    x = (1 - np.cos(np.linspace(0, np.pi, 51))) / 2
    y = .6 * (.2969 * np.sqrt(x) - .1260*x - .3516*x*x + .2843*x**3 - .1036*x**4)
    coords = list(zip(x[::-1], y[::-1])) + list(zip(x[1:-1], -y[1:-1]))
    runner = backend(tmp_path, threads=2)
    runner.coordinates = coords
    runner.base_mesh = MeshSettings(airfoil_size_fraction=.03, farfield_radius_chords=3,
        farfield_size_fraction=.5, boundary_layer_enabled=True, boundary_layer_layers=8,
        boundary_layer_first_height_fraction=.0001)
    runner.executable = SU2
    runner.options.max_iterations = 20
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(1) as pool:
        mesh = pool.submit(runner.mesh, 0).result(timeout=60)
    assert mesh.cells > 100
    with pytest.raises(CaseFailed, match="Iteration budget exhausted"):
        runner.evaluate(mesh, {"FREESTREAM_NU_FACTOR": 3}, [Observation("smoke", 0, .15, 6e6, {"cd": .01})])
    paths = list(tmp_path.glob("cases/*/run/history.csv"))
    assert len(paths) == 1
    history = read_history(paths[0])
    assert len(history["cd"]) == 20
    assert "rmsrho" in history and "rmsnu" in history
    from whisper.workbench.cfd_study_live import LiveSolverFiles
    preview = LiveSolverFiles(paths[0].parent)
    text, changed = preview.poll()
    assert text and changed
    assert len(preview.rows) == 20 and "rmsrho" in preview.rows[-1]
    command = json.loads((paths[0].parent / "command.json").read_text())["command"]
    assert command[1:3] == ["--threads", "2"]
    assert surface_y_plus(paths[0].parent / "surface_flow.vtk") >= 0


def warm_runner(tmp_path, monkeypatch, *, mesh_only=False):
    runner, mesh, point = early_runner(tmp_path, monkeypatch, mesh_only=mesh_only)
    runner.options.initialize_from_previous_mesh = True
    script = tmp_path / "early_solver.py"
    script.write_text(script.read_text().replace(
        'assert settings["SOLUTION_FILENAME"] == "restart_flow"',
        'assert settings["SOLUTION_FILENAME"] in {"restart_flow", "solution_flow"}').replace(
        'assert Path("restart_flow.dat").read_text() == "saved solution"',
        'assert Path(settings["SOLUTION_FILENAME"] + ".dat").read_text() == "saved solution"\n'
        '    if settings["SOLUTION_FILENAME"] == "solution_flow":\n'
        '        assert not Path("history.csv").exists()'))
    return runner, mesh, point


@pytest.mark.parametrize("mesh_only", [False, True])
def test_previous_mesh_initialization_and_same_mesh_continuation(tmp_path, monkeypatch, mesh_only):
    runner, coarse, point = warm_runner(tmp_path, monkeypatch, mesh_only=mesh_only)
    params = {} if mesh_only else {"FREESTREAM_NU_FACTOR": 3.0}
    source = runner.evaluate(coarse, params, [point])[0]
    source_restart = Path(source.directory) / "restart_flow.dat"
    source_stat = source_restart.stat()
    fine = replace(coarse, level=1, cells=220, nodes=130)
    from whisper.workbench.cfd_study_run import assess_history as original_assess
    checks = []
    def confirm(history, required, options):
        result = original_assess(history, required, options)
        checks.append(len(history["cd"]))
        return (False, result[1], "Additional confirmation required.") if len(checks) == 1 else result
    monkeypatch.setattr("whisper.workbench.cfd_study_run.assess_history", confirm)
    result = runner.evaluate(fine, params, [point])[0]
    directory = Path(result.directory)
    initialization = json.loads((directory / "initialization.json").read_text())
    assert initialization["mode"] == "previous_mesh"
    assert initialization["source_level"] == 0
    assert initialization["source_nodes"] == coarse.nodes
    assert initialization["source_directory"] == source.directory
    assert (directory / "solution_flow.dat").read_bytes() == source_restart.read_bytes()
    assert source_restart.stat().st_mtime_ns == source_stat.st_mtime_ns
    convergence = json.loads((directory / "convergence.json").read_text())
    assert convergence["pass"] and convergence["solver_runs"] == 2
    assert checks == [12, 24]
    # Fresh mesh history starts at zero; subsequent checks use this mesh's output.
    with (directory / "history.csv").open(newline="") as stream:
        assert [float(row["Inner_Iter"]) for row in csv.DictReader(stream)] == list(range(24))
    assert parse_config((directory / "case.cfg").read_text())["SOLUTION_FILENAME"] == "restart_flow"


@pytest.mark.parametrize("change", ["disabled", "parameters", "alpha", "mach", "reynolds",
                                    "model", "missing", "empty", "equal_nodes", "fewer_nodes"])
def test_previous_mesh_requires_compatible_available_solution(tmp_path, monkeypatch, change):
    runner, coarse, point = warm_runner(tmp_path, monkeypatch)
    params = {"FREESTREAM_NU_FACTOR": 3.0}
    source = runner.evaluate(coarse, params, [point])[0]
    fine = replace(coarse, level=1, cells=220, nodes=130)
    if change == "disabled":
        runner.options.initialize_from_previous_mesh = False
    elif change == "parameters":
        params = {"FREESTREAM_NU_FACTOR": 4.0}
    elif change in {"alpha", "mach", "reynolds"}:
        point = replace(point, **{change: getattr(point, change) + 1})
    elif change == "model":
        runner.config = config("SST")
    elif change in {"missing", "empty"}:
        restart = Path(source.directory) / "restart_flow.dat"
        if change == "missing":
            restart.unlink()
        else:
            restart.write_bytes(b"")
    elif change == "equal_nodes":
        fine = replace(fine, nodes=coarse.nodes)
    elif change == "fewer_nodes":
        fine = replace(fine, nodes=coarse.nodes - 1)
    result = runner.evaluate(fine, params, [point])[0]
    directory = Path(result.directory)
    assert json.loads((directory / "initialization.json").read_text())["mode"] == "freestream"
    assert not (directory / "solution_flow.dat").exists()
    assert parse_config((directory / "case.cfg").read_text())["RESTART_SOL"] == "NO"


def test_previous_mesh_selects_nearest_coarser_and_ignores_observation_labels(tmp_path, monkeypatch):
    runner, coarse, point = warm_runner(tmp_path, monkeypatch)
    first = runner.evaluate(coarse, {}, [point])[0]
    medium = replace(coarse, level=1, nodes=130)
    second = runner.evaluate(medium, {}, [point])[0]
    fine = replace(coarse, level=2, nodes=280)
    # Experimental targets do not change the physical flow being initialized.
    point = replace(point, name="renamed", values={"cl": .3, "cd": .02})
    third = runner.evaluate(fine, {}, [point])[0]
    initialization = json.loads((Path(third.directory) / "initialization.json").read_text())
    assert initialization["source_directory"] == second.directory
    assert initialization["source_level"] == 1
    # Evaluating a previously unseen coarser mesh must not import a finer solution.
    runner.cache.clear()
    repeat = runner.evaluate(coarse, {}, [point])[0]
    assert json.loads((Path(repeat.directory) / "initialization.json").read_text())["mode"] == "freestream"
    assert first.directory != repeat.directory


def test_failed_cases_are_not_previous_mesh_sources(tmp_path, monkeypatch):
    runner, mesh, point = warm_runner(tmp_path, monkeypatch)
    script = tmp_path / "early_solver.py"
    script.write_text(script.read_text().replace("BAD_ENERGY=False", "BAD_ENERGY=True"))
    with pytest.raises(CaseFailed):
        runner.evaluate(mesh, {}, [point])
    assert not runner.converged_solutions
    script.write_text(script.read_text().replace("BAD_ENERGY=True", "BAD_ENERGY=False"))
    result = runner.evaluate(replace(mesh, level=1, nodes=130), {}, [point])[0]
    assert json.loads((Path(result.directory) / "initialization.json").read_text())["mode"] == "freestream"


def test_previous_mesh_does_not_bypass_fine_mesh_residual_checks(tmp_path, monkeypatch):
    runner, mesh, point = warm_runner(tmp_path, monkeypatch)
    runner.evaluate(mesh, {}, [point])
    script = tmp_path / "early_solver.py"
    script.write_text(script.read_text().replace("BAD_ENERGY=False", "BAD_ENERGY=True"))
    with pytest.raises(CaseFailed, match="rmsrhoe"):
        runner.evaluate(replace(mesh, level=1, nodes=130), {}, [point])
    assert list(runner.converged_solutions[runner._solution_signature({}, point)]) == [0]


def test_previous_mesh_keeps_concurrent_operating_points_separate(tmp_path, monkeypatch):
    runner, coarse, point = warm_runner(tmp_path, monkeypatch)
    runner.options.workers = 2
    points = [point, replace(point, name="second", alpha=3)]
    sources = runner.evaluate(coarse, {}, points)
    cases = runner.evaluate(replace(coarse, level=1, nodes=130), {}, points)
    for source, case in zip(sources, cases):
        initialization = json.loads((Path(case.directory) / "initialization.json").read_text())
        assert initialization["source_directory"] == source.directory


@pytest.mark.parametrize("mesh_only", [False, True])
def test_previous_mesh_checkbox_and_setup_roundtrip(ui, tmp_path, monkeypatch, mesh_only, study_assets):
    frame = ui.mesh_study_frame if mesh_only else ui.study_frame
    key = "initialize_from_previous_mesh"
    assert frame.collect_options().initialize_from_previous_mesh is False
    assert key in frame.accuracy_help_buttons
    assert frame.previous_mesh_toggle.cget("text") == "Initialize from previous mesh solution"
    frame.previous_mesh_toggle.invoke()
    assert frame.collect_options().initialize_from_previous_mesh is True
    path = tmp_path / "setup.json"
    monkeypatch.setattr("whisper.workbench.cfd_study_ui.filedialog.asksaveasfilename", lambda **kw: str(path))
    monkeypatch.setattr("whisper.workbench.cfd_study_ui.filedialog.askopenfilename", lambda **kw: str(path))
    frame.save_setup()
    payload = json.loads(path.read_text())
    assert payload["settings"][key] is True
    frame.previous_mesh_toggle.invoke()
    frame.load_setup()
    assert frame.collect_options().initialize_from_previous_mesh is True
    # A legacy setup must not inherit a checkbox previously enabled in the UI.
    payload["settings"].pop(key)
    path.write_text(json.dumps(payload))
    frame.load_setup()
    assert frame.collect_options().initialize_from_previous_mesh is False


def test_previous_mesh_option_validates_boolean_and_mpi_process_count(tmp_path):
    with pytest.raises(ValueError, match="enabled or disabled"):
        StudyOptions(initialize_from_previous_mesh="False").validate()
    with pytest.raises(ValueError, match="even number"):
        Su2StudyBackend(tmp_path, [], MeshSettings(), DEFAULT_CONFIG,
                        StudyOptions(initialize_from_previous_mesh=True), sys.executable,
                        execution_mode="MPI", processes=3)


@pytest.mark.skipif(not SU2, reason="Set WHISPER_TEST_SU2 for real mesh-to-mesh interpolation")
@pytest.mark.parametrize("model", ["EULER", "SA", "SST"])
def test_real_su2_previous_mesh_interpolation(tmp_path, model):
    pytest.importorskip("gmsh")
    x = (1 - np.cos(np.linspace(0, np.pi, 31))) / 2
    y = .6 * (.2969 * np.sqrt(x) - .1260*x - .3516*x*x + .2843*x**3 - .1036*x**4)
    coords = list(zip(x[::-1], y[::-1])) + list(zip(x[1:-1], -y[1:-1]))
    runner = Su2StudyBackend(tmp_path, coords,
        MeshSettings(airfoil_size_fraction=.04, farfield_radius_chords=3, farfield_size_fraction=.5,
                     boundary_layer_enabled=model != "EULER", boundary_layer_layers=8,
                     boundary_layer_first_height_fraction=.0001),
        update_config(DEFAULT_CONFIG if model == "EULER" else config(model),
                      {"MACH_NUMBER": ".15", "CFL_NUMBER": "1",
                       "REF_DIMENSIONALIZATION": "FREESTREAM_VEL_EQ_MACH"}),
        StudyOptions(initialize_from_previous_mesh=True, stability_window=5, max_iterations=200,
                     convergence_check_interval=25, residual_log10=-.01, residual_reduction=.01,
                     iteration={q: Tolerance(1) for q in ("cl", "cd", "cm")}), SU2, threads=2)
    point = mesh_point_from_config(parse_config(runner.config))
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(1) as pool:
        coarse = pool.submit(runner.mesh, 0).result(timeout=60)
        fine = pool.submit(runner.mesh, 1).result(timeout=60)
    source = runner.evaluate(coarse, {}, [point])[0]
    result = runner.evaluate(fine, {}, [point])[0]
    directory = Path(result.directory)
    assert fine.nodes > coarse.nodes
    assert json.loads((directory / "initialization.json").read_text())["source_directory"] == source.directory
    assert "recursive nearest neighbor interpolation" in (directory / "solver.log").read_text()
    settings = parse_config((directory / "case.cfg").read_text())
    assert settings["RESTART_SOL"] == "YES" and settings["SOLUTION_FILENAME"] == "solution_flow"
    convergence = json.loads((directory / "convergence.json").read_text())
    assert convergence["pass"] and convergence["solver_runs"] == 1
    assert convergence["iterations"] == 25
    with (directory / "history.csv").open(newline="") as stream:
        assert [float(row["Inner_Iter"]) for row in csv.DictReader(stream)] == list(range(25))
    assert "Exit Success" in (directory / "solver.log").read_text()

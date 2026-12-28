"""Physical-time controls, averages, temporal certification and native SU2 runs."""
from dataclasses import replace
import json
import math
import os
import subprocess
import sys
import threading
import time
import tkinter as tk

import numpy as np
import pytest

from whisper.workbench.cfd_mesh import MeshSettings, generate_mesh
from whisper.workbench.cfd_models import model_updates
from whisper.workbench.cfd_run import DEFAULT_CONFIG, parse_config, update_config
from whisper.workbench.cfd_run3d import build_run3d_case
from whisper.workbench.cfd_transfer import TARGET_KEYS, build_3d_case
from whisper.workbench.cfd_study import CaseFailed, MeshResult, StudyOptions, mesh_point_from_config, read_history
from whisper.workbench.cfd_study_run import Su2StudyBackend, execute_study, validate_study
from whisper.workbench.cfd_study_setup import capture_workspace, prepare_workspace
from whisper.workbench.cfd_study_live import LiveSolverFiles
from whisper.workbench.cfd_time import TIME_DEFAULTS, physical_steps, time_updates, validate_restart_files
from whisper.workbench.cfd_transient import assess_transient, missing_residuals, temporal_metric
from whisper.workbench.cfd_ui import CfdUI


def config(**updates):
    values = dict(TIME_DEFAULTS, SOLVER="EULER", MACH_NUMBER=".1", AOA="2", TIME_DOMAIN="YES",
        TIME_STEP=".001", MAX_TIME=".02", TIME_ITER="20", WINDOW_START_ITER="0", INNER_ITER="30",
        CONV_STARTITER="0", CONV_NUM_METHOD_FLOW="ROE", CFL_NUMBER="1", TIME_DISCRE_FLOW="EULER_IMPLICIT")
    values.update(updates)
    return update_config(DEFAULT_CONFIG, {**values, **time_updates(values)})


def history(steps=20, *, bias=0, drift=0, bad_step=None):
    rows = {key: [] for key in ("timeiter", "inneriter", "cl", "cd", "tavgcl", "tavgcd", "rmsrho")}
    for step in range(steps):
        for inner, residual in enumerate((-1, -9)):
            vals = (step, inner, .4 + .2*(-1)**step + bias, .01 + .002*(-1)**step + bias,
                    .4 + bias + drift*step, .01 + bias + drift*step, -3 if step == bad_step else residual)
            for key, value in zip(rows, vals):
                rows[key].append(value)
    return rows


def test_oscillating_instantaneous_forces_with_stable_averages_pass():
    passed, values, _, stats = assess_transient(history(), ["cl", "cd"], StudyOptions(stability_window=5), parse_config(config()))
    assert passed and values == {"cl": .4, "cd": .01}
    assert stats["cl"]["standard_deviation"] == pytest.approx(.2)


@pytest.mark.parametrize("bad_step", [0, 3, 19])
def test_one_unconverged_physical_step_cannot_pass(bad_step):
    result = assess_transient(history(bad_step=bad_step), ["cl", "cd"], StudyOptions(stability_window=5), parse_config(config()))
    assert not result[0] and f"step {bad_step}" in result[2]


def test_drifting_averages_and_incomplete_duration_cannot_pass():
    options = StudyOptions(stability_window=5)
    assert not assess_transient(history(drift=.0001), ["cl", "cd"], options, parse_config(config()))[0]
    assert not assess_transient(history(19), ["cl", "cd"], options, parse_config(config()))[0]
    assert not assess_transient(history(), ["cl", "cd"], options, parse_config(config(WINDOW_START_ITER="15")))[0]


def test_significant_figures_check_averages_while_instantaneous_forces_oscillate():
    options = StudyOptions(stability_window=5, significant_figures={"cl": 2, "cd": 2}).resolved_precision()
    data = history()
    data["tavgcl"] = [.188 + .0002 * step for step in range(20) for _ in range(2)]
    assert assess_transient(data, ["cl", "cd"], options, parse_config(config()))[0]
    data["tavgcl"][-1] = .195
    assert not assess_transient(data, ["cl", "cd"], options, parse_config(config()))[0]
    data["tavgcl"] = [.19] * 40
    data["tavgcl"][19] = .18  # Earlier duration checkpoint still changes rounded digits.
    assert not assess_transient(data, ["cl", "cd"], options, parse_config(config()))[0]
    data["tavgcl"] = [.19] * 40
    data["rmsrho"][-1] = -3
    assert not assess_transient(data, ["cl", "cd"], options, parse_config(config()))[0]


def test_extra_residual_does_not_replace_a_missing_model_equation():
    data = {"rmsrho": [], "rmsrhou": [], "rmsrhov": [], "rmsother": []}
    assert missing_residuals(data, {"SOLVER": "EULER"}) == {"rmsrhoe"}


@pytest.mark.parametrize("updates", [dict(TIME_STEP="nan"), dict(MAX_TIME="inf"), dict(INNER_ITER="0"),
    dict(WINDOW_START_ITER="20"), dict(RESTART_SOL="YES", RESTART_ITER="4", WINDOW_START_ITER="3"),
    dict(TIME_ITER="3.5"), dict(WINDOW_CAUCHY_CRIT="YES", CONV_WINDOW_CAUCHY_ELEMS="30"),
    dict(TIME_MARCHING="TIME_STEPPING"), dict(WINDOW_CAUCHY_CRIT="YES", CONV_WINDOW_CAUCHY_ELEMS="2", CONV_WINDOW_STARTITER="0", CONV_WINDOW_FIELD="RMS_DENSITY")])
def test_invalid_transient_configs_rejected(updates):
    with pytest.raises(ValueError):
        config(**updates)


def test_switching_to_steady_removes_overrides_and_disabled_invalid_values():
    transient = config()
    steady = parse_config(update_config(transient, time_updates({"TIME_DOMAIN": "NO", "INNER_ITER": "bad"})))
    assert steady["TIME_DOMAIN"] == "NO"
    assert not ({"INNER_ITER", "TIME_MARCHING", "TIME_STEP", "WINDOW_START_ITER"} & steady.keys())
    assert physical_steps(parse_config(config(MAX_TIME=".0095"))) == 10


def test_live_plot_preserves_steady_iteration_and_transient_physical_step(tmp_path):
    (tmp_path / "history.csv").write_text('"Time_Iter","Inner_Iter","CL","tavg[CL]"\n0,0,.3,0\n0,1,.4,.3\n1,0,.5,.4\n')
    steady = LiveSolverFiles(tmp_path)
    transient = LiveSolverFiles(tmp_path, transient=True)
    steady.poll()
    transient.poll()
    assert [row["iteration"] for row in steady.rows] == [0, 1, 0]
    assert [row["iteration"] for row in transient.rows] == [0, 0, 1]
    assert transient.rows[-1]["tavgcl"] == .4


def test_transient_history_streams_inner_endpoints_without_hiding_invalid_rows(tmp_path):
    path = tmp_path / "history.csv"
    text = '"Time_Iter","Inner_Iter","CL","CD","rms[Rho]"\n'
    text += "".join(f"{step},{inner},.4,.01,{-1-inner}\n" for step in range(5) for inner in range(20))
    path.write_text(text)
    history = read_history(path, physical_endpoints=True)
    assert history["inneriter"] == [0, 19]*5 and history["rmsrho"] == [-1, -20]*5
    path.write_text(text.replace("0,10,.4", "0,10,nan"))
    with pytest.raises(CaseFailed, match="non-finite"):
        read_history(path, physical_endpoints=True)


def test_temporal_uncertainty_requires_contracting_or_near_flat_results():
    metric = temporal_metric([1.04, 1.01, 1.0025], 2, .004)
    assert metric["pass"] and metric["order"] == pytest.approx(2)
    assert not temporal_metric([1, 2, 1], 2, .1)["pass"]
    assert not temporal_metric([1, 2, 4], 2, .1)["pass"]
    assert temporal_metric([1, 1, 1], 2, .001)["pass"]


@pytest.mark.parametrize("transfer", [False, True])
def test_3d_cases_submit_active_physical_time_options(tmp_path, transfer):
    mesh = tmp_path / "mesh.su2"
    mesh.write_text("NDIME= 3\nNELEM= 1\n10 0 1 2 3 0\nNPOIN= 4\n0 0 0 0\n1 0 0 1\n0 1 0 2\n0 0 1 3\nNMARK= 2\nMARKER_TAG= aircraft\nMARKER_ELEMS= 1\n5 0 1 2\nMARKER_TAG= outer\nMARKER_ELEMS= 1\n5 1 2 3\n")
    times = dict(TIME_DEFAULTS, TIME_DOMAIN="YES")
    boundaries = dict(walls=["aircraft"], farfield=["outer"], symmetry=[])
    if transfer:
        profile = {"schema_version": 1, "kind": "whisper_2d_calibration", "model": {"SOLVER": "RANS", "KIND_TURB_MODEL": "SA"},
                   "numerics": {}, "turbulence": {"FREESTREAM_NU_FACTOR": 3},
                   "source": {"status": "calibrated_no_holdout", "fit_met": True}}
        target = dict(zip(TARGET_KEYS, [".1", "2", "0", "288.15", "100000", "1", "1", "1", "0", "0", "0"]))
        text, audit = build_3d_case(profile, mesh, target, **boundaries, turbulence=None, reuse_reason="Matched inflow", time_inputs=times)
    else:
        text, audit = build_run3d_case(mesh, {**times, "REF_AREA": "1", "REF_LENGTH": "1"}, **boundaries)
    values = parse_config(text)
    assert values["TIME_DOMAIN"] == "YES" and values["INNER_ITER"] == "200"
    assert "ITER" not in values and "TAVG_AERO_COEFF" in values["HISTORY_OUTPUT"]
    assert values["WRT_RESTART_OVERWRITE"] == "YES" and values["UNST_CFL_NUMBER"] == "0"


def test_time_refinement_keeps_physical_duration_and_startup_fixed(tmp_path):
    runner = Su2StudyBackend(tmp_path, [], MeshSettings(), config(WINDOW_START_ITER="2"), StudyOptions(stability_window=5), sys.executable)
    point = mesh_point_from_config(parse_config(runner.config))
    first = parse_config(runner.transient_config("mesh.su2", {}, point, 0))
    fine = parse_config(runner.transient_config("mesh.su2", {}, point, 3))
    assert float(fine["TIME_STEP"]) == pytest.approx(float(first["TIME_STEP"])/8)
    assert int(fine["TIME_ITER"]) == 8*int(first["TIME_ITER"])
    assert float(fine["MAX_TIME"]) == float(first["MAX_TIME"])
    assert int(fine["WINDOW_START_ITER"])*float(fine["TIME_STEP"]) == pytest.approx(.002)
    assert fine["WINDOW_CAUCHY_CRIT"] == "NO" and fine["RESTART_SOL"] == "NO"
    assert fine["UNST_CFL_NUMBER"] == "0" and "ITER" not in fine


def test_transient_study_rejects_unsafe_restarts_and_insufficient_history(tmp_path):
    options = StudyOptions(stability_window=5)
    for changes, opts in [(dict(RESTART_SOL="YES", RESTART_ITER="2", WINDOW_START_ITER="2"), options),
                          (dict(TIME_MARCHING="TIME_STEPPING", TIME_DISCRE_FLOW="RUNGE-KUTTA_EXPLICIT"), options),
                          (dict(WINDOW_START_ITER="15"), options), ({}, replace(options, initialize_from_previous_mesh=True))]:
        text = config(**changes)
        point = mesh_point_from_config(parse_config(text))
        with pytest.raises(ValueError):
            validate_study(text, MeshSettings(), [], [point], opts, mesh_only=True)


def test_second_order_restart_checks_two_prior_snapshots(tmp_path):
    values = parse_config(config(RESTART_SOL="YES", RESTART_ITER="4", WINDOW_START_ITER="4", SOLUTION_FILENAME="restart_flow"))
    (tmp_path / "restart_flow_00003.dat").write_text("restart")
    with pytest.raises(ValueError, match="00002"):
        validate_restart_files(tmp_path / "case.cfg", values)
    (tmp_path / "restart_flow_00002.dat").write_text("restart")
    validate_restart_files(tmp_path / "case.cfg", values)


def test_transient_backend_certifies_averages_and_saves_finest_time_step(tmp_path, monkeypatch):
    runner = Su2StudyBackend(tmp_path, [], MeshSettings(), config(), StudyOptions(stability_window=5), sys.executable)
    point = mesh_point_from_config(parse_config(runner.config))
    mesh_path = tmp_path / "mesh.su2"
    mesh_path.write_text("mesh")
    mesh = MeshResult(0, mesh_path, 10, 20, MeshSettings())
    def solve(attempt, text, mesh, obs, number, started, level):
        values = parse_config(text)
        steps = physical_steps(values)
        (attempt / "case.cfg").write_text(text)
        for stem, ext in (("restart_flow", "dat"), ("flow", "vtu"), ("surface_flow", "vtk"), ("surface_flow", "csv")):
            (attempt / f"{stem}_{steps-1:05d}.{ext}").write_text("solution")
        result = history(steps, bias=1e-7/4**level)
        result.update({key: list(result["rmsrho"]) for key in ("rmsrhou", "rmsrhov", "rmsrhoe")})
        return result
    monkeypatch.setattr(runner, "_transient_solve", solve)
    result = runner.evaluate(mesh, {}, [point])[0]
    assert result.time_step == pytest.approx(.001/8)
    report = json.loads((__import__("pathlib").Path(result.directory).parent / "time_convergence.json").read_text())
    assert report["pass"] and report["two_successive_triplets"] and len(report["records"]) == 4
    assert runner.evaluate(mesh, {}, [point])[0] is result


def test_complete_transient_mesh_study_exports_certified_time_step(tmp_path, monkeypatch):
    directory = tmp_path / "study"
    runner = Su2StudyBackend(directory, [], MeshSettings(), config(), StudyOptions(stability_window=5, max_levels=4), sys.executable)
    point = mesh_point_from_config(parse_config(runner.config))
    def mesh(level):
        path = directory / f"mesh_{level}.su2"
        path.write_text("mesh")
        return MeshResult(level, path, 10*4**level, 20*4**level, MeshSettings())
    def solve(attempt, text, mesh, obs, number, started, level):
        values = parse_config(text)
        steps = physical_steps(values)
        (attempt / "case.cfg").write_text(text)
        for stem, ext in (("restart_flow", "dat"), ("flow", "vtu"), ("surface_flow", "vtk"), ("surface_flow", "csv")):
            (attempt / f"{stem}_{steps-1:05d}.{ext}").write_text("solution")
        data = history(steps, bias=1e-7*(4**-level + 4**-mesh.level))
        data.update({key: list(data["rmsrho"]) for key in ("rmsrhou", "rmsrhov", "rmsrhoe")})
        return data
    monkeypatch.setattr(runner, "mesh", mesh)
    monkeypatch.setattr(runner, "_transient_solve", solve)
    report = execute_study(directory, runner, [point], [], runner.options, {}, mesh_only=True)
    assert report["status"] == "mesh_converged", report
    candidate = parse_config((directory / "candidate" / "point_001.cfg").read_text())
    assert float(candidate["TIME_STEP"]) == pytest.approx(.001/8)
    assert candidate["TIME_DOMAIN"] == "YES" and candidate["MESH_FILENAME"] == "mesh.su2"
    assert len(report["completed_cases"]) == 4


@pytest.fixture(scope="module")
def root():
    try:
        window = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(str(exc))
    window.withdraw()
    yield window
    window.destroy()


@pytest.fixture
def ui(root):
    app = CfdUI(tk.Frame(root))
    yield app
    app.container.destroy()


@pytest.mark.parametrize("mesh_only", [False, True])
def test_transient_setup_load_and_start_requires_no_reentry(ui, root, tmp_path, monkeypatch, mesh_only):
    for key, value in {**TIME_DEFAULTS, "TIME_DOMAIN": "YES", "SOLVER": "RANS", "KIND_TURB_MODEL": "SST"}.items():
        ui.run_values[key].set(value)
    ui.boundary_layer_enabled.set(True)
    source = tmp_path / "foil.dat"
    source.write_text("airfoil\n1 0\n.5 .1\n0 0\n.5 -.1\n")
    ui.airfoil_file.set(str(source))
    ui.run_su2_executable.set(sys.executable)
    frame = ui.mesh_study_frame if mesh_only else ui.study_frame
    frame.output.set(str(tmp_path))
    frame.settings["max_time_levels"].set("5")
    if not mesh_only:
        frame.data.delete("1.0", "end")
        frame.data.insert("1.0", "alpha_deg,cd\n2,.01\n")
        frame.model_defaults()
    saved = tmp_path / "setup.json"
    errors = []
    monkeypatch.setattr("whisper.workbench.cfd_study_ui.filedialog.asksaveasfilename", lambda **kwargs: str(saved))
    monkeypatch.setattr("whisper.workbench.cfd_study_ui.filedialog.askopenfilename", lambda **kwargs: str(saved))
    monkeypatch.setattr("whisper.workbench.cfd_study_ui.messagebox.showerror", lambda *args, **kwargs: errors.append(args))
    frame.save_setup()
    assert saved.is_file() and not errors
    source.unlink()
    fresh = CfdUI(tk.Frame(root))
    completed = threading.Event()
    def execute(directory, backend, observations, parameters, options, metadata, **kwargs):
        assert backend.transient and options.max_time_levels == 5
        assert parse_config(backend.config)["INNER_ITER"] == "200"
        completed.set()
        return {"status": "failed", "reason": "Test stopped", "directory": str(directory)}
    monkeypatch.setattr("whisper.workbench.cfd_study_ui.execute_study", execute)
    try:
        restored = fresh.mesh_study_frame if mesh_only else fresh.study_frame
        restored.load_setup()
        restored.start()
        assert not errors and completed.wait(3)
        pending = restored._study_poll
        assert pending in root.tk.call("after", "info")
    finally:
        fresh.container.destroy()
    assert pending not in root.tk.call("after", "info")


def test_old_complete_setups_migrate_time_fields_only(ui, tmp_path):
    source = tmp_path / "foil.dat"
    source.write_text("airfoil\n1 0\n.5 .1\n0 0\n.5 -.1\n")
    ui.airfoil_file.set(str(source))
    workspace = capture_workspace(ui)
    for key in ("INNER_ITER", "RESTART_ITER", "WINDOW_START_ITER", "WINDOW_FUNCTION", "WINDOW_CAUCHY_CRIT", "CONV_WINDOW_FIELD", "CONV_WINDOW_STARTITER", "CONV_WINDOW_CAUCHY_ELEMS", "CONV_WINDOW_CAUCHY_EPS"):
        workspace["run"]["values"].pop(key)
    restored = prepare_workspace(ui, workspace, tmp_path / "old.json")
    assert restored["run"]["values"]["INNER_ITER"] == "200"
    workspace["run"]["values"].pop("TIME_STEP")
    with pytest.raises(ValueError, match="incomplete run inputs"):
        prepare_workspace(ui, workspace, tmp_path / "partial.json")


def test_loaded_steady_inner_limit_remains_the_effective_iteration_limit(ui):
    ui._populate_run_form({"TIME_DOMAIN": "NO", "ITER": "1000", "INNER_ITER": "20"}, None)
    assert ui.run_values["ITER"].get() == "20"
    values = parse_config(update_config(DEFAULT_CONFIG, ui._run_form_updates()))
    assert values["ITER"] == "20" and "INNER_ITER" not in values


def test_study_mode_ignores_inactive_limits(ui):
    frame = ui.mesh_study_frame
    ui.run_values["TIME_DOMAIN"].set("YES")
    frame.settings["max_iterations"].set("inactive")
    frame.settings["convergence_check_interval"].set("inactive")
    assert frame.collect_options().max_iterations == StudyOptions().max_iterations
    ui.run_values["TIME_DOMAIN"].set("NO")
    frame.settings["max_iterations"].set("10000")
    frame.settings["convergence_check_interval"].set("100")
    frame.settings["max_time_levels"].set("inactive")
    frame.settings["time_refinement_ratio"].set("inactive")
    assert frame.collect_options().max_time_levels == 4


@pytest.fixture(scope="module")
def native_mesh(tmp_path_factory):
    if not os.environ.get("WHISPER_TEST_SU2"):
        pytest.skip("Set WHISPER_TEST_SU2 for native transient checks")
    pytest.importorskip("gmsh")
    directory = tmp_path_factory.mktemp("transient_native")
    x = (1 - np.cos(np.linspace(0, np.pi, 25))) / 2
    y = .6 * (.2969*np.sqrt(x) - .1260*x - .3516*x*x + .2843*x**3 - .1036*x**4)
    coords = list(zip(x[::-1], y[::-1])) + list(zip(x[1:-1], -y[1:-1]))
    settings = MeshSettings(airfoil_size_fraction=.06, farfield_radius_chords=3,
        farfield_size_fraction=.6, boundary_layer_enabled=True, boundary_layer_layers=5)
    generate_mesh(coords, directory / "mesh.su2", settings=settings, show_gui=False)
    return directory, settings


@pytest.mark.parametrize("solver,transition", [("EULER", "NONE"), ("RANS", "LM"), ("INC_RANS", "LM")])
def test_native_su2_transient_history_and_numbered_outputs(native_mesh, solver, transition):
    directory, settings = native_mesh
    values = dict(TIME_DEFAULTS, SOLVER=solver, KIND_TURB_MODEL="SST", KIND_TRANS_MODEL=transition,
        TIME_DOMAIN="YES", TIME_ITER="6", TIME_STEP=".0001", MAX_TIME=".0006", WINDOW_START_ITER="0",
        INNER_ITER="10", MACH_NUMBER=".1", AOA="2", INC_SPEED="30", INC_DENSITY_INIT="1.225", MU_CONSTANT="1.7894e-5",
        REF_LENGTH="1", REYNOLDS_LENGTH="1", CONV_NUM_METHOD_FLOW="FDS" if solver == "INC_RANS" else "ROE",
        TIME_DISCRE_FLOW="EULER_IMPLICIT", FREESTREAM_TURBULENCEINTENSITY=".0015", FREESTREAM_TURB2LAMVISCRATIO="10")
    text = config(**values)
    text = update_config(text, model_updates(values))
    if solver != "EULER":
        text = update_config(text, {"MARKER_EULER": "( NONE )", "MARKER_HEATFLUX": "( airfoil, 0 )", "REYNOLDS_NUMBER": "100000"})
    runner = Su2StudyBackend(directory, [], settings, text, StudyOptions(stability_window=5), os.environ["WHISPER_TEST_SU2"])
    point = mesh_point_from_config(parse_config(text))
    case = update_config(runner.transient_config("mesh.su2", {}, point, 0), {"OUTPUT_WRT_FREQ": "1, 6, 1, 6"})
    mesh = MeshResult(0, directory / "mesh.su2", 10, 20, settings)
    data = runner._transient_solve(directory, case, mesh, point, 1, time.monotonic(), 0)
    assert max(data["timeiter"]) == 5 and {"tavgcl", "tavgcd", "tavgcm", "inneriter"} <= data.keys()
    assert (directory / "restart_flow_00005.dat").stat().st_size > 0
    assert (directory / "flow_00005.vtu").stat().st_size > 0
    assert all((directory / f"surface_flow_{step:05d}.vtk").is_file() for step in range(6))
    if transition == "LM":
        assert {"rmslm1", "rmslm2"} <= data.keys()
    if solver == "INC_RANS":
        assert {"rmsp", "rmsu", "rmsv"} <= data.keys()
    # A second-order continuation needs the two consecutive earlier snapshots.
    restart = update_config(case, {"RESTART_SOL": "YES", "SOLUTION_FILENAME": "restart_flow",
                                  "RESTART_ITER": "4", "WINDOW_START_ITER": "4"})
    (directory / "case.cfg").write_text(restart)
    resumed = subprocess.run([os.environ["WHISPER_TEST_SU2"], "--threads", "1", "case.cfg"], cwd=directory,
                             capture_output=True, text=True, timeout=60)
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    continued = read_history(directory / "history_00004.csv")
    assert min(continued["timeiter"]) == 4 and max(continued["timeiter"]) == 5


def test_native_su2_average_convergence_control(native_mesh):
    directory, settings = native_mesh
    values = parse_config(config(TIME_ITER="6", MAX_TIME=".006", INNER_ITER="10", WINDOW_CAUCHY_CRIT="YES",
        CONV_WINDOW_STARTITER="0", CONV_WINDOW_CAUCHY_ELEMS="2", CONV_WINDOW_CAUCHY_EPS="1000"))
    text = update_config(config(), values)
    text = update_config(text, {"HISTORY_OUTPUT": "( ITER, CUR_TIME, RMS_RES, AERO_COEFF, TAVG_AERO_COEFF )"})
    (directory / "case.cfg").write_text(text)
    result = subprocess.run([os.environ["WHISPER_TEST_SU2"], "--threads", "1", "case.cfg"], cwd=directory,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    data = read_history(directory / "history.csv")
    assert max(data["timeiter"]) < 5
    assert "windowed time-averaged convergence criteria" in result.stdout

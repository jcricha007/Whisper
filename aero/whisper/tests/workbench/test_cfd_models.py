"""Model switching, physical conditions, restartable setup and native SU2 contracts."""
import json
import math
import os
import subprocess
import sys
import threading
import tkinter as tk

import numpy as np
import pytest

from whisper.workbench.cfd_mesh import MeshSettings, generate_mesh
from whisper.workbench.cfd_models import MODEL_DEFAULTS, velocity_state
from whisper.workbench.cfd_run import DEFAULT_CONFIG, parse_config, update_config
from whisper.workbench.cfd_study import (Observation, Parameter, StudyOptions, assess_history,
                             mesh_point_from_config, read_observations, read_history)
from whisper.workbench.cfd_study_run import Su2StudyBackend, validate_study
from whisper.workbench.cfd_study_setup import capture_workspace, prepare_workspace, restore_workspace
from whisper.workbench.cfd_ui import CfdUI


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


def select(ui, solver, transition):
    for key, value in {"SOLVER": solver, "KIND_TURB_MODEL": "SST", "KIND_TRANS_MODEL": transition,
                       "MACH_NUMBER": ".1", "AOA": "4", "INC_SPEED": "27",
                       "INC_DENSITY_INIT": "1.2", "MU_CONSTANT": "1.8e-5",
                       "REF_LENGTH": ".3", "REF_AREA": ".3", "CFL_NUMBER": "1",
                       "REYNOLDS_LENGTH": ".3",
                       "CONV_NUM_METHOD_FLOW": "FDS" if solver == "INC_RANS" else "ROE",
                       "MUSCL_FLOW": "YES", "ITER": "8", "CONV_STARTITER": "20"}.items():
        ui.run_values[key].set(value)
    return update_config(ui.run_config_text, ui._run_form_updates())


@pytest.mark.parametrize("solver,transition", [("RANS", "LM"), ("INC_RANS", "NONE"), ("INC_RANS", "LM")])
def test_model_inputs_define_correct_case_and_study(ui, tmp_path, solver, transition):
    text = select(ui, solver, transition)
    cfg = parse_config(text)
    point = mesh_point_from_config(cfg)
    mesh = MeshSettings(boundary_layer_enabled=True)
    validate_study(text, mesh, [], [point], StudyOptions(), mesh_only=True)
    runner = Su2StudyBackend(tmp_path, [], mesh, text, StudyOptions(), "SU2_CFD")
    case = parse_config(runner.case_config("mesh.su2", {}, point, 8))
    assert case["KIND_TRANS_MODEL"] == transition
    assert ui.study_frame.parameter_widgets["FREESTREAM_NU_FACTOR"][0].instate(["disabled"])
    assert ui.study_frame.parameter_widgets["FREESTREAM_TURBULENCEINTENSITY"][0].instate(["!disabled"])
    if transition == "LM":
        assert case["SST_OPTIONS"] == "V2003m" and case["LM_OPTIONS"] == "MENTER_LANGTRY"
        assert "RMS_INTERMITTENCY" in case["CONV_FIELD"] and "RMS_RE_THETA_T" in case["CONV_FIELD"]
    if solver == "INC_RANS":
        assert not ({"MACH_NUMBER", "AOA", "INIT_OPTION", "REYNOLDS_NUMBER", "FREESTREAM_PRESSURE", "INC_SPEED"} & cfg.keys())
        assert cfg["INC_ENERGY_EQUATION"] == "NO" and cfg["FLUID_MODEL"] == "CONSTANT_DENSITY"
        assert cfg["VISCOSITY_MODEL"] == "CONSTANT_VISCOSITY"
        assert point.mach is None and point.reynolds == pytest.approx(540000)
        assert "540,000" in ui.run_reynolds_preview.get()
        assert velocity_state(case) == pytest.approx((27, 4))
        assert "RMS_PRESSURE" in case["CONV_FIELD"] and "RMS_ENERGY" not in case["CONV_FIELD"]
        assert ui.run_freestream_widgets["INC_SPEED"].winfo_manager() == "grid"
        # Changing AoA/Re in a calibration row must actually change the velocity.
        row = Observation("p", -3, None, point.reynolds*2, {"cd": .01})
        validate_study(text, mesh, [Parameter("FREESTREAM_TURBULENCEINTENSITY", .0015, .0001, .1)], [row], StudyOptions())
        cfg2 = parse_config(runner.case_config("mesh.su2", {}, row, 8))
        assert velocity_state(cfg2) == pytest.approx((54, -3))
    else:
        assert "INC_VELOCITY_INIT" not in case
        assert not ui.run_model_widgets["FREESTREAM_NU_FACTOR"].instate(["!disabled"])


def test_switching_from_loaded_incompressible_case_removes_incompatible_fields(ui):
    text = select(ui, "INC_RANS", "LM")
    ui.run_config_text = text
    ui._populate_run_form(parse_config(text), None)
    ui.run_values["SOLVER"].set("RANS")
    ui.run_values["KIND_TURB_MODEL"].set("SA")
    ui.run_values["INC_SPEED"].set("invalid inactive speed")
    cfg = parse_config(update_config(ui.run_config_text, ui._run_form_updates()))
    assert cfg["KIND_TRANS_MODEL"] == "NONE" and cfg["FLUID_MODEL"] == "STANDARD_AIR"
    assert cfg["MACH_NUMBER"] == "0.8" and float(cfg["AOA"]) == pytest.approx(4)
    assert not ({"INC_VELOCITY_INIT", "MU_CONSTANT", "LM_OPTIONS", "SST_OPTIONS", "FREESTREAM_TURBULENCEINTENSITY"} & cfg.keys())
    assert cfg["CONV_NUM_METHOD_FLOW"] == "ROE" and cfg["CONV_FIELD"] == "RMS_DENSITY"


def test_jst_mat_controls_round_trip_and_reach_mesh_study(ui, tmp_path):
    assert "JST_MAT" in ui.run_convective_selector.cget("values")
    select(ui, "RANS", "LM")
    for key, value in {"CONV_NUM_METHOD_FLOW": "JST_MAT", "JST_SENSOR_COEFF": "( .3, .01 )",
                       "ENTROPY_FIX_COEFF": ".1", "CENTRAL_JACOBIAN_FIX_FACTOR": "8"}.items():
        ui.run_values[key].set(value)
    for key in ("JST_SENSOR_COEFF", "ENTROPY_FIX_COEFF", "CENTRAL_JACOBIAN_FIX_FACTOR"):
        assert ui.run_spatial_frames[key].winfo_manager() == "grid"
    for key in ("MUSCL_FLOW", "SLOPE_LIMITER_FLOW"):
        assert ui.run_spatial_frames[key].winfo_manager() == ""
    text = update_config(ui.run_config_text, ui._run_form_updates())
    cfg = parse_config(text)
    assert cfg["CONV_NUM_METHOD_FLOW"] == "JST_MAT"
    assert cfg["JST_SENSOR_COEFF"] == "( 0.3, 0.01 )"
    assert cfg["ENTROPY_FIX_COEFF"] == "0.1" and cfg["CENTRAL_JACOBIAN_FIX_FACTOR"] == "8"
    assert cfg["MUSCL_FLOW"] == "NO" and "SLOPE_LIMITER_FLOW" not in cfg
    ui.run_config_text = text
    ui._populate_run_form(cfg, None)
    assert update_config(text, ui._run_form_updates()) == text
    runner = Su2StudyBackend(tmp_path, [], MeshSettings(boundary_layer_enabled=True), text, StudyOptions(), "SU2_CFD")
    case = parse_config(runner.case_config("mesh.su2", {}, mesh_point_from_config(cfg), 8))
    for key in ("CONV_NUM_METHOD_FLOW", "JST_SENSOR_COEFF", "ENTROPY_FIX_COEFF", "CENTRAL_JACOBIAN_FIX_FACTOR"):
        assert case[key] == cfg[key]


def test_turbulence_controls_with_central_flow_round_trip_and_reach_study(ui, tmp_path):
    select(ui, "RANS", "LM")
    settings = {"CONV_NUM_METHOD_FLOW": "JST_MAT", "MUSCL_TURB": "YES",
                "SLOPE_LIMITER_TURB": "VENKATAKRISHNAN_WANG", "MUSCL_KAPPA_TURB": "-.25",
                "TIME_DISCRE_TURB": "EULER_IMPLICIT", "CFL_REDUCTION_TURB": ".5"}
    for key, value in settings.items():
        ui.run_values[key].set(value)
    assert ui.run_transport_frame.winfo_manager() == "grid"
    assert ui.run_transport_frames["SLOPE_LIMITER_TURB"].winfo_manager() == "grid"
    text = update_config(ui.run_config_text, ui._run_form_updates())
    cfg = parse_config(text)
    assert cfg["MUSCL_FLOW"] == "NO" and cfg["MUSCL_TURB"] == "YES"
    assert cfg["MUSCL_KAPPA_TURB"] == "-0.25" and cfg["CFL_REDUCTION_TURB"] == "0.5"
    ui.run_config_text = text
    ui._populate_run_form(cfg, None)
    assert update_config(text, ui._run_form_updates()) == text
    runner = Su2StudyBackend(tmp_path, [], MeshSettings(boundary_layer_enabled=True), text, StudyOptions(), "SU2_CFD")
    case = parse_config(runner.case_config("mesh.su2", {}, mesh_point_from_config(cfg), 8))
    for key in settings:
        assert case[key] == cfg[key]
    ui.run_values["MUSCL_TURB"].set("NO")
    for key in ("SLOPE_LIMITER_TURB", "MUSCL_KAPPA_TURB"):
        assert ui.run_transport_frames[key].winfo_manager() == ""
        ui.run_values[key].set("invalid inactive input")
    cfg = parse_config(update_config(text, ui._run_form_updates()))
    assert cfg["MUSCL_TURB"] == "NO" and "SLOPE_LIMITER_TURB" not in cfg
    ui.run_values["SOLVER"].set("NAVIER_STOKES")
    assert ui.run_transport_frame.winfo_manager() == ""
    from whisper.workbench.cfd_numerics import TURB_NUMERICS_DEFAULTS
    assert not (TURB_NUMERICS_DEFAULTS.keys() & parse_config(update_config(text, ui._run_form_updates())).keys())


def test_bounded_transport_only_offered_for_incompressible_runs(ui):
    select(ui, "INC_RANS", "NONE")
    selector = ui.run_transport_widgets["CONV_NUM_METHOD_TURB"]
    assert "BOUNDED_SCALAR" in selector.cget("values")
    ui.run_values["CONV_NUM_METHOD_TURB"].set("BOUNDED_SCALAR")
    assert ui._run_form_updates()["CONV_NUM_METHOD_TURB"] == "BOUNDED_SCALAR"
    ui.run_values["KIND_TRANS_MODEL"].set("LM")
    assert tuple(selector.cget("values")) == ("SCALAR_UPWIND",)
    assert ui.run_values["CONV_NUM_METHOD_TURB"].get() == "SCALAR_UPWIND"
    ui.run_values["KIND_TRANS_MODEL"].set("NONE")
    ui.run_values["CONV_NUM_METHOD_TURB"].set("BOUNDED_SCALAR")
    ui.run_values["SOLVER"].set("RANS")
    assert tuple(selector.cget("values")) == ("SCALAR_UPWIND",)
    assert ui.run_values["CONV_NUM_METHOD_TURB"].get() == "SCALAR_UPWIND"


def test_linear_controls_remain_available_for_implicit_transport(ui):
    select(ui, "RANS", "LM")
    ui.run_values["TIME_DISCRE_FLOW"].set("EULER_EXPLICIT")
    assert ui.run_linear_frame.winfo_manager() == "grid"
    ui.run_values["TIME_DISCRE_TURB"].set("EULER_EXPLICIT")
    assert ui.run_linear_frame.winfo_manager() == ""
    ui.run_values["TIME_DISCRE_TURB"].set("EULER_IMPLICIT")
    assert ui.run_linear_frame.winfo_manager() == "grid"
    ui.run_values["SOLVER"].set("NAVIER_STOKES")
    assert ui.run_linear_frame.winfo_manager() == ""


@pytest.mark.parametrize("key,value", [("MUSCL_TURB", "maybe"), ("SLOPE_LIMITER_TURB", "VAN_ALBADA_EDGE"),
    ("MUSCL_KAPPA_TURB", "1.01"), ("MUSCL_KAPPA_TURB", "nan"),
    ("CFL_REDUCTION_TURB", "0"), ("CFL_REDUCTION_TURB", "inf"), ("TIME_DISCRE_TURB", "RUNGE-KUTTA_EXPLICIT")])
def test_invalid_active_transport_controls_are_rejected(ui, key, value):
    select(ui, "RANS", "LM")
    ui.run_values["MUSCL_TURB"].set("YES")
    ui.run_values[key].set(value)
    with pytest.raises(ValueError, match=key):
        ui._run_form_updates()


def test_scheme_and_time_switches_hide_and_omit_inactive_coefficients(ui):
    ui.run_values["CONV_NUM_METHOD_FLOW"].set("JST_MAT")
    ui.run_values["TIME_DISCRE_FLOW"].set("EULER_EXPLICIT")
    ui.run_values["CENTRAL_JACOBIAN_FIX_FACTOR"].set("invalid inactive value")
    assert ui.run_spatial_frames["CENTRAL_JACOBIAN_FIX_FACTOR"].winfo_manager() == ""
    cfg = parse_config(update_config(ui.run_config_text, ui._run_form_updates()))
    assert "CENTRAL_JACOBIAN_FIX_FACTOR" not in cfg
    assert "ENTROPY_FIX_COEFF" in cfg
    ui.run_values["CONV_NUM_METHOD_FLOW"].set("HLLC")
    ui.run_values["JST_SENSOR_COEFF"].set("invalid inactive sensors")
    ui.run_values["ENTROPY_FIX_COEFF"].set("invalid inactive entropy")
    ui.run_values["MUSCL_FLOW"].set("YES")
    assert ui.run_spatial_frames["MUSCL_FLOW"].winfo_manager() == "grid"
    assert ui.run_spatial_frames["SLOPE_LIMITER_FLOW"].winfo_manager() == "grid"
    cfg = parse_config(update_config(ui.run_config_text, ui._run_form_updates()))
    assert not ({"JST_SENSOR_COEFF", "ENTROPY_FIX_COEFF", "CENTRAL_JACOBIAN_FIX_FACTOR"} & cfg.keys())
    ui.run_values["MUSCL_FLOW"].set("NO")
    assert ui.run_spatial_frames["SLOPE_LIMITER_FLOW"].winfo_manager() == ""


def test_switching_jst_mat_to_incompressible_resets_scheme_and_fields(ui):
    ui.run_values["CONV_NUM_METHOD_FLOW"].set("JST_MAT")
    ui.run_values["SOLVER"].set("INC_RANS")
    assert "JST_MAT" not in ui.run_convective_selector.cget("values")
    assert ui.run_values["CONV_NUM_METHOD_FLOW"].get() == "FDS"
    ui.run_values["CONV_NUM_METHOD_FLOW"].set("JST")
    cfg = parse_config(update_config(ui.run_config_text, ui._run_form_updates()))
    assert "JST_SENSOR_COEFF" in cfg
    for key in ("ENTROPY_FIX_COEFF", "CENTRAL_JACOBIAN_FIX_FACTOR"):
        assert ui.run_spatial_frames[key].winfo_manager() == ""
        assert key not in cfg


@pytest.mark.parametrize("key,value", [("ENTROPY_FIX_COEFF", "nan"), ("ENTROPY_FIX_COEFF", "-.1"),
    ("CENTRAL_JACOBIAN_FIX_FACTOR", "0"), ("CENTRAL_JACOBIAN_FIX_FACTOR", "inf"),
    ("JST_SENSOR_COEFF", "(.5,)"), ("JST_SENSOR_COEFF", "(.5,-.02)")])
def test_invalid_active_jst_mat_coefficients_are_rejected(ui, key, value):
    ui.run_values["CONV_NUM_METHOD_FLOW"].set("JST_MAT")
    ui.run_values[key].set(value)
    with pytest.raises(ValueError, match=key):
        ui._run_form_updates()


@pytest.mark.parametrize("solver", ["RANS", "INC_RANS"])
def test_complete_setup_restores_new_models_in_fresh_workspace(ui, root, tmp_path, solver):
    select(ui, solver, "LM")
    for key, value in {"MUSCL_TURB": "YES", "SLOPE_LIMITER_TURB": "NISHIKAWA_R3",
                       "MUSCL_KAPPA_TURB": ".25", "CFL_REDUCTION_TURB": ".75"}.items():
        ui.run_values[key].set(value)
    source = tmp_path / "foil.dat"
    source.write_text("airfoil\n1 0\n.5 .1\n0 0\n.5 -.1\n")
    ui.airfoil_file.set(str(source))
    ui.boundary_layer_enabled.set(True)
    ui.mesh_study_frame.output.set(str(tmp_path))
    expected = update_config(ui.run_config_text, ui._run_form_updates())
    workspace = capture_workspace(ui)
    fresh = CfdUI(tk.Frame(root))
    try:
        prepared = prepare_workspace(fresh, json.loads(json.dumps(workspace)), tmp_path / "setup.json")
        restore_workspace(fresh, prepared)
        assert update_config(fresh.run_config_text, fresh._run_form_updates()) == expected
        assert fresh.mesh_study_frame.observations()[0] == ui.mesh_study_frame.observations()[0]
    finally:
        fresh.container.destroy()


def test_old_complete_setup_migrates_only_new_fields(ui, tmp_path):
    source = tmp_path / "foil.dat"
    source.write_text("foil\n1 0\n.5 .1\n0 0\n.5 -.1\n")
    ui.airfoil_file.set(str(source))
    workspace = capture_workspace(ui)
    for key in MODEL_DEFAULTS:
        workspace["run"]["values"].pop(key)
    result = prepare_workspace(ui, workspace, tmp_path / "old_setup.json")
    assert result["run"]["values"]["KIND_TRANS_MODEL"] == "NONE"
    workspace["run"]["values"].pop("REF_AREA")
    with pytest.raises(ValueError, match="incomplete run inputs"):
        prepare_workspace(ui, workspace, tmp_path / "old_setup.json")


def test_old_complete_setup_recovers_new_numerics_from_recorded_config(ui, root, tmp_path):
    from whisper.workbench.cfd_numerics import NEW_NUMERICS_DEFAULTS, TURB_NUMERICS_DEFAULTS
    source = tmp_path / "foil.dat"
    source.write_text("foil\n1 0\n.5 .1\n0 0\n.5 -.1\n")
    ui.airfoil_file.set(str(source))
    ui.run_config_text = update_config(DEFAULT_CONFIG, {"CONV_NUM_METHOD_FLOW": "JST_MAT",
        "ENTROPY_FIX_COEFF": ".12", "CENTRAL_JACOBIAN_FIX_FACTOR": "9", "SOLVER": "RANS",
        "MUSCL_TURB": "YES", "SLOPE_LIMITER_TURB": "NISHIKAWA_R4"})
    ui._populate_run_form(parse_config(ui.run_config_text), None)
    workspace = capture_workspace(ui)
    for key in {*NEW_NUMERICS_DEFAULTS, *TURB_NUMERICS_DEFAULTS}:
        workspace["run"]["values"].pop(key)
        workspace["run"]["form_baseline"].pop(key)
    fresh = CfdUI(tk.Frame(root))
    try:
        restore_workspace(fresh, prepare_workspace(fresh, workspace, tmp_path / "old_setup.json"))
        cfg = parse_config(update_config(fresh.run_config_text, fresh._run_form_updates()))
        assert cfg["ENTROPY_FIX_COEFF"] == "0.12" and cfg["CENTRAL_JACOBIAN_FIX_FACTOR"] == "9"
        assert fresh.run_spatial_frames["ENTROPY_FIX_COEFF"].winfo_manager() == "grid"
        assert cfg["MUSCL_TURB"] == "YES" and cfg["SLOPE_LIMITER_TURB"] == "NISHIKAWA_R4"
        assert cfg["MUSCL_KAPPA_TURB"] == "0" and cfg["CFL_REDUCTION_TURB"] == "1"
    finally:
        fresh.container.destroy()


def test_transition_residual_must_converge_even_when_forces_are_stable():
    options = StudyOptions(stability_window=5)
    history = {"cl": [.4]*10, "cd": [.01]*10, "rmsrho": [-9]*10,
               "rmslm1": [-9]*10, "rmslm2": [-4]*10}
    passed, _, reason = assess_history(history, ["cl", "cd"], options)
    assert not passed and "rmslm2" in reason
    history["rmslm2"] = [-9]*10
    assert assess_history(history, ["cl", "cd"], options)[0]


def test_incompressible_csv_uses_reynolds_without_mach():
    rows = read_observations("alpha_deg,cd,re\n2,.01,400000\n", mach=None, reynolds=200000)
    assert rows[0].mach is None and rows[0].reynolds == 400000
    with pytest.raises(ValueError, match="omit Mach"):
        read_observations("alpha_deg,cd,mach\n2,.01,.1\n", mach=None, reynolds=200000)


@pytest.mark.parametrize("mesh_only", [False, True])
@pytest.mark.parametrize("solver", ["RANS", "INC_RANS"])
def test_save_load_and_start_new_model_needs_no_reentry(ui, root, tmp_path, monkeypatch, solver, mesh_only):
    select(ui, solver, "LM")
    source = tmp_path / "foil.dat"
    source.write_text("airfoil\n1 0\n.5 .1\n0 0\n.5 -.1\n")
    ui.airfoil_file.set(str(source))
    ui.chord_m.set(".3")
    ui.boundary_layer_enabled.set(True)
    ui.run_su2_executable.set(sys.executable)
    frame = ui.mesh_study_frame if mesh_only else ui.study_frame
    frame.output.set(str(tmp_path))
    if not mesh_only:
        frame.data.delete("1.0", "end")
        frame.data.insert("1.0", "alpha_deg,cd\n4,.01\n")
        frame.model_defaults()
    path = tmp_path / "saved.json"
    errors = []
    monkeypatch.setattr("whisper.workbench.cfd_study_ui.filedialog.asksaveasfilename", lambda **kw: str(path))
    monkeypatch.setattr("whisper.workbench.cfd_study_ui.filedialog.askopenfilename", lambda **kw: str(path))
    monkeypatch.setattr("whisper.workbench.cfd_study_ui.messagebox.showerror", lambda *a, **kw: errors.append(a))
    frame.save_setup()
    assert path.is_file() and not errors
    source.unlink()
    fresh = CfdUI(tk.Frame(root))
    finished = threading.Event()
    captured = {}
    def execute(directory, backend, observations, parameters, options, metadata, **kwargs):
        captured.update(config=parse_config(backend.config), observations=observations)
        finished.set()
        return {"status": "failed", "reason": "Test stopped", "directory": str(directory)}
    monkeypatch.setattr("whisper.workbench.cfd_study_ui.execute_study", execute)
    try:
        restored = fresh.mesh_study_frame if mesh_only else fresh.study_frame
        restored.load_setup()
        restored.start()
        assert not errors and finished.wait(3)
        assert captured["config"]["SOLVER"] == solver and captured["config"]["KIND_TRANS_MODEL"] == "LM"
        if solver == "INC_RANS":
            assert captured["observations"][0].mach is None
    finally:
        fresh.container.destroy()


@pytest.fixture(scope="module")
def native_mesh(tmp_path_factory):
    if not os.environ.get("WHISPER_TEST_SU2"):
        pytest.skip("Set WHISPER_TEST_SU2 for native solver model checks")
    pytest.importorskip("gmsh")
    folder = tmp_path_factory.mktemp("models_native")
    x = (1 - np.cos(np.linspace(0, np.pi, 31))) / 2
    y = .6 * (.2969*np.sqrt(x) - .1260*x - .3516*x*x + .2843*x**3 - .1036*x**4)
    coordinates = list(zip(x[::-1], y[::-1])) + list(zip(x[1:-1], -y[1:-1]))
    settings = MeshSettings(airfoil_size_fraction=.04, farfield_radius_chords=4,
        farfield_size_fraction=.5, boundary_layer_enabled=True, boundary_layer_layers=8,
        boundary_layer_first_height_fraction=.0001)
    generate_mesh(coordinates, folder / "mesh.su2", settings=settings, show_gui=False)
    return folder, settings


@pytest.mark.parametrize("solver,transition", [("RANS", "LM"), ("INC_RANS", "NONE"), ("INC_RANS", "LM")])
def test_generated_case_runs_and_restarts_in_installed_su2(ui, native_mesh, solver, transition):
    folder, settings = native_mesh
    text = select(ui, solver, transition)
    runner = Su2StudyBackend(folder, [], settings, text, StudyOptions(), os.environ["WHISPER_TEST_SU2"])
    point = mesh_point_from_config(parse_config(text))
    case = runner.case_config("mesh.su2", {}, point, 8)
    for restart in (False, True):
        updates = {"RESTART_SOL": "YES" if restart else "NO", "CONV_STARTITER": "20"}
        if restart:
            updates["SOLUTION_FILENAME"] = "restart_flow"
        (folder / "case.cfg").write_text(update_config(case, updates))
        result = subprocess.run([os.environ["WHISPER_TEST_SU2"], "--threads", "1", "case.cfg"],
            cwd=folder, capture_output=True, text=True, timeout=60)
        assert result.returncode == 0, result.stdout + result.stderr
        history = read_history(folder / "history.csv")
        assert len(history["cl"]) == 8 and all(math.isfinite(v) for v in history["cd"])
        if transition == "LM":
            assert "rmslm1" in history and "rmslm2" in history
        if solver == "INC_RANS":
            assert {"rmsp", "rmsu", "rmsv"} <= history.keys()
        assert (folder / "restart_flow.dat").stat().st_size > 0


@pytest.mark.parametrize("solver,transition,time_scheme", [("RANS", "LM", "EULER_IMPLICIT"), ("INC_RANS", "LM", "EULER_IMPLICIT"),
                                               ("RANS", "LM", "EULER_EXPLICIT"), ("INC_RANS", "NONE", "EULER_IMPLICIT")])
def test_generated_second_order_transport_case_runs_in_installed_su2(ui, native_mesh, solver, transition, time_scheme):
    folder, settings = native_mesh
    select(ui, solver, transition)
    flow_scheme = "JST_MAT" if solver == "RANS" else ("JST" if transition == "LM" else "FDS")
    for key, value in {"CONV_NUM_METHOD_FLOW": flow_scheme, "ENTROPY_FIX_COEFF": ".05",
                       "CENTRAL_JACOBIAN_FIX_FACTOR": "8", "MUSCL_TURB": "YES",
                       "CONV_NUM_METHOD_TURB": "BOUNDED_SCALAR" if solver == "INC_RANS" and transition == "NONE" else "SCALAR_UPWIND",
                       "SLOPE_LIMITER_TURB": "VENKATAKRISHNAN", "MUSCL_KAPPA_TURB": "0",
                       "CFL_REDUCTION_TURB": ".5", "TIME_DISCRE_TURB": time_scheme}.items():
        ui.run_values[key].set(value)
    text = update_config(ui.run_config_text, ui._run_form_updates())
    runner = Su2StudyBackend(folder, [], settings, text, StudyOptions(), os.environ["WHISPER_TEST_SU2"])
    (folder / "case.cfg").write_text(runner.case_config("mesh.su2", {}, mesh_point_from_config(parse_config(text)), 8))
    result = subprocess.run([os.environ["WHISPER_TEST_SU2"], "--threads", "1", "case.cfg"],
        cwd=folder, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    history = read_history(folder / "history.csv")
    assert len(history["cl"]) == 8 and all(math.isfinite(value) for value in history["cd"])
    if transition == "LM":
        assert {"rmslm1", "rmslm2"} <= history.keys()

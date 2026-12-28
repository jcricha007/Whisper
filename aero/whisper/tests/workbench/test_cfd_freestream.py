"""Verify that the freestream selector changes the actual SU2 case definition."""
import tkinter as tk
import math
import os
import subprocess

import pytest

from whisper.workbench.cfd_run import DEFAULT_CONFIG, parse_config, update_config
from whisper.workbench.cfd_ui import CfdUI


@pytest.fixture(scope="module")
def root():
    try:
        root = tk.Tk()
    except tk.TclError as error:
        pytest.skip(f"Tk unavailable: {error}")
    root.withdraw()
    yield root
    root.destroy()


@pytest.fixture
def ui(root):
    app = CfdUI(tk.Frame(root))
    yield app
    app.container.destroy()


def snapshot(ui):
    return parse_config(update_config(ui.run_config_text, ui._run_form_updates()))


@pytest.mark.parametrize("solver", ["NAVIER_STOKES", "RANS"])
def test_selector_changes_saved_physics_and_ignores_inactive_inputs(ui, solver):
    ui.run_values["SOLVER"].set(solver)
    ui.run_values["REYNOLDS_NUMBER"].set("2500000")
    ui.run_values["REYNOLDS_LENGTH"].set("0.4")
    controls = ui.run_freestream_controls
    controls.reynolds.invoke()
    ui.run_values["FREESTREAM_PRESSURE"].set("")
    cfg = snapshot(ui)
    assert cfg["INIT_OPTION"] == "REYNOLDS"
    assert cfg["REYNOLDS_NUMBER"] == "2500000"
    assert cfg["REYNOLDS_LENGTH"] == "0.4"
    assert ui.run_freestream_widgets["FREESTREAM_PRESSURE"].instate(["disabled"])

    controls.conditions.invoke()
    ui.run_values["FREESTREAM_PRESSURE"].set("85000")
    ui.run_values["REYNOLDS_NUMBER"].set("")
    cfg = snapshot(ui)
    assert cfg["INIT_OPTION"] == "TD_CONDITIONS"
    assert cfg["FREESTREAM_PRESSURE"] == "85000"
    assert "REYNOLDS_NUMBER" not in cfg
    assert ui.run_freestream_widgets["REYNOLDS_NUMBER"].instate(["disabled"])


def test_euler_cannot_select_reynolds_and_viscous_choice_is_retained(ui):
    ui.run_values["SOLVER"].set("RANS")
    ui.run_freestream_controls.reynolds.invoke()
    ui.run_values["SOLVER"].set("EULER")
    assert ui.run_freestream_controls.reynolds.instate(["disabled"])
    assert ui.run_freestream_controls.selection.get() == "TD_CONDITIONS"
    assert "no effect" in ui.run_freestream_controls.note.get()
    assert snapshot(ui)["INIT_OPTION"] == "TD_CONDITIONS"
    ui.run_values["SOLVER"].set("RANS")
    assert ui.run_freestream_controls.selection.get() == "REYNOLDS"


@pytest.mark.parametrize("initialization", ["REYNOLDS", "TD_CONDITIONS"])
def test_loaded_cfg_preserves_initialization_and_extra_options(ui, initialization):
    text = update_config(DEFAULT_CONFIG, {"SOLVER": "RANS", "INIT_OPTION": initialization,
        "REYNOLDS_NUMBER": "3200000", "REYNOLDS_LENGTH": ".7", "VISCOSITY_MODEL": "CONSTANT_VISCOSITY",
        "MU_CONSTANT": "1.8e-5"})
    ui.run_config_text = text
    ui._populate_run_form(parse_config(text), None)
    cfg = snapshot(ui)
    assert cfg["INIT_OPTION"] == initialization
    assert ui.run_freestream_controls.selection.get() == initialization
    assert cfg["MU_CONSTANT"] == "1.8e-5"
    assert cfg["REYNOLDS_NUMBER"] == "3200000"


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf"])
def test_active_reynolds_must_be_finite_positive(ui, value):
    ui.run_values["SOLVER"].set("RANS")
    ui.run_freestream_controls.reynolds.invoke()
    ui.run_values["REYNOLDS_NUMBER"].set(value)
    with pytest.raises(ValueError, match="REYNOLDS_NUMBER"):
        snapshot(ui)


def test_loaded_density_input_uses_density_and_keeps_pressure_active(ui):
    text = update_config(DEFAULT_CONFIG, {"SOLVER": "RANS", "INIT_OPTION": "REYNOLDS",
        "FREESTREAM_OPTION": "DENSITY_FS", "FREESTREAM_DENSITY": "1.1"})
    ui.run_config_text = text
    ui._populate_run_form(parse_config(text), None)
    ui.run_values["FREESTREAM_TEMPERATURE"].set("")
    cfg = snapshot(ui)
    assert cfg["FREESTREAM_OPTION"] == "DENSITY_FS"
    assert cfg["FREESTREAM_DENSITY"] == "1.1"
    assert ui.run_freestream_widgets["FREESTREAM_TEMPERATURE"].instate(["disabled"])
    assert ui.run_freestream_widgets["FREESTREAM_PRESSURE"].instate(["!disabled"])


def test_mesh_optimization_retains_thermodynamic_conditions(ui, tmp_path):
    ui.run_values["SOLVER"].set("RANS")
    ui.run_freestream_controls.conditions.invoke()
    ui.run_values["REYNOLDS_NUMBER"].set("")
    point = ui.mesh_study_frame.observations()[0]
    assert point.reynolds is None
    from whisper.workbench.cfd_mesh import MeshSettings
    from whisper.workbench.cfd_study import StudyOptions
    from whisper.workbench.cfd_study_run import Su2StudyBackend
    config = update_config(ui.run_config_text, ui._run_form_updates())
    backend = Su2StudyBackend(tmp_path, [], MeshSettings(), config, StudyOptions(), "SU2_CFD")
    cfg = parse_config(backend.case_config("mesh.su2", {}, point, 100))
    assert cfg["INIT_OPTION"] == "TD_CONDITIONS"
    assert cfg["FREESTREAM_PRESSURE"] == "101325.0"
    assert "REYNOLDS_NUMBER" not in cfg


def test_dimension_changes_keep_values_and_remove_old_traces(ui):
    ui.run_values["SOLVER"].set("RANS")
    ui.run_freestream_controls.conditions.invoke()
    traces = len(ui.run_values["INIT_OPTION"].trace_info())
    ui.dimension.set("3D")
    ui._refresh_tabs()
    frame = ui.run3d_frame
    frame.inputs["SOLVER"].set("RANS")
    frame.freestream_controls.conditions.invoke()
    assert frame.widgets["FREESTREAM_PRESSURE"].instate(["!disabled"])
    assert frame.widgets["REYNOLDS_NUMBER"].instate(["disabled"])
    ui.dimension.set("2D")
    ui._refresh_tabs()
    assert ui.run_freestream_controls.selection.get() == "TD_CONDITIONS"
    assert len(ui.run_values["INIT_OPTION"].trace_info()) == traces
    ui.dimension.set("3D")
    ui._refresh_tabs()
    assert ui.run3d_frame.freestream_controls.selection.get() == "TD_CONDITIONS"


@pytest.mark.skipif(not os.environ.get("WHISPER_TEST_SU2"), reason="Set WHISPER_TEST_SU2 for installed solver check")
def test_equivalent_reynolds_and_freestream_inputs_match_in_su2(ui, tmp_path):
    """The two generated cases must produce the same flow-iteration history."""
    pytest.importorskip("gmsh")
    import numpy as np
    from whisper.workbench.cfd_mesh import MeshSettings, generate_mesh
    from whisper.workbench.cfd_study import read_history

    x = (1 - np.cos(np.linspace(0, np.pi, 31))) / 2
    y = .6 * (.2969*np.sqrt(x) - .1260*x - .3516*x*x + .2843*x**3 - .1036*x**4)
    coordinates = list(zip(x[::-1], y[::-1])) + list(zip(x[1:-1], -y[1:-1]))
    generate_mesh(coordinates, tmp_path / "mesh.su2", show_gui=False,
                  settings=MeshSettings(airfoil_size_fraction=.04, farfield_radius_chords=3,
                                        farfield_size_fraction=.5))
    # An explicit ideal gas and constant viscosity avoid hidden model constants.
    ui.run_config_text = update_config(DEFAULT_CONFIG, {"FLUID_MODEL": "IDEAL_GAS",
        "VISCOSITY_MODEL": "CONSTANT_VISCOSITY", "MU_CONSTANT": "1.8e-5",
        "HISTORY_OUTPUT": "( ITER, RMS_RES, AERO_COEFF )", "HISTORY_WRT_FREQ_INNER": "1"})
    for key, value in {"SOLVER": "NAVIER_STOKES", "MACH_NUMBER": ".15", "AOA": "2",
                       "REYNOLDS_NUMBER": "1000000", "REYNOLDS_LENGTH": "1",
                       "ITER": "5", "CFL_NUMBER": "1"}.items():
        ui.run_values[key].set(value)
    velocity = .15 * math.sqrt(1.4 * 287.058 * 288.15)
    pressure = (1e6 * 1.8e-5 / velocity) * 287.058 * 288.15
    ui.run_values["FREESTREAM_PRESSURE"].set(repr(pressure))
    histories = []
    for initialization in ("REYNOLDS", "TD_CONDITIONS"):
        ui.run_values["INIT_OPTION"].set(initialization)
        cfg = update_config(ui.run_config_text, ui._run_form_updates())
        (tmp_path / "case.cfg").write_text(cfg)
        result = subprocess.run([os.environ["WHISPER_TEST_SU2"], "--threads", "1", "case.cfg"],
                                cwd=tmp_path, capture_output=True, text=True, timeout=30)
        assert result.returncode == 0, result.stdout + result.stderr
        histories.append(read_history(tmp_path / "history.csv"))
    for field in ("cl", "cd", "cm"):
        assert len(histories[0][field]) == 5
        assert histories[0][field] == pytest.approx(histories[1][field], rel=1e-9, abs=1e-12)

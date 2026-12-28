"""Restoring a study restores its actual geometry, physics and execution inputs."""
from dataclasses import asdict
import json
from pathlib import Path
import sys
import threading
import tkinter as tk

import pytest

from whisper.workbench.cfd_mesh import MeshSettings, read_airfoil_file
from whisper.workbench.cfd_run import DEFAULT_CONFIG, parse_config, update_config
from whisper.workbench.cfd_study import CaseFailed, Observation, Parameter, StudyOptions, mesh_point_from_config
from whisper.workbench.cfd_study_run import Su2StudyBackend, execute_study
from whisper.workbench.cfd_study_setup import VARIABLE_GROUPS, capture_workspace
from whisper.workbench.cfd_ui import CfdUI


@pytest.fixture(scope="module")
def root():
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tk unavailable: {exc}")
    root.withdraw()
    yield root
    root.destroy()


@pytest.fixture
def ui(root):
    host = CfdUI(tk.Frame(root))
    yield host
    host.container.destroy()


def configure(ui, tmp_path, mesh_only):
    frame = ui.mesh_study_frame if mesh_only else ui.study_frame
    airfoil = tmp_path / "source.dat"
    airfoil.write_text("Saved airfoil\n1 0\n0.5 0.1\n0 0\n0.5 -0.1\n")
    ui.airfoil_file.set(str(airfoil))
    ui.output_dir.set(str(tmp_path / "mesh_output"))
    ui.chord_m.set("0.8")
    ui.show_gmsh.set(False)
    ui.farfield_shape.set("rectangle")
    ui.extend_size_from_boundary.set(True)
    ui.size_from_points.set(True)
    ui.boundary_layer_enabled.set(not mesh_only)
    ui.boundary_layer_extent_mode.set("total thickness")
    ui.boundary_layer_quads.set(False)
    ui.values["airfoil_size_fraction"].set(".007")
    ui.values["farfield_radius_chords"].set("31")  # Inactive rectangle-mode value.
    ui.values["upstream_chords"].set("12")
    ui.values["boundary_layer_layers"].set("37")  # Inactive thickness-mode value.
    ui.values["boundary_layer_thickness_fraction"].set(".03")
    ui.values["airfoil_marker"].set("wing")
    ui.values["farfield_marker"].set("outer")
    ui.run_config_text = update_config(DEFAULT_CONFIG, {
        "SOLVER": "EULER" if mesh_only else "RANS", "KIND_TURB_MODEL": "SA",
        "INIT_OPTION": "TD_CONDITIONS" if mesh_only else "REYNOLDS",
        "REYNOLDS_NUMBER": "4300000", "REYNOLDS_LENGTH": ".8",
        "REF_LENGTH": ".8", "REF_AREA": ".8", "VISCOSITY_MODEL": "CONSTANT_VISCOSITY",
        "MU_CONSTANT": "1.85e-5", "MARKER_EULER": "( wing )" if mesh_only else "( NONE )",
        "MARKER_HEATFLUX": "( NONE )" if mesh_only else "( wing, 0 )", "MARKER_FAR": "( outer )"})
    ui._populate_run_form(parse_config(ui.run_config_text), None)
    ui.run_values["AOA"].set("3.25")
    ui.run_values["MACH_NUMBER"].set(".23")
    ui.run_values["CFL_NUMBER"].set("1.75")
    ui.run_values["CFL_ADAPT_PARAM"].set("( .1, 1.5, 1, 20 )")
    ui.run_values["LINEAR_SOLVER_ITER"].set("35")
    ui.run_values["ITER"].set("1500")
    ui.run_config_path.set(str(tmp_path / "missing_original.cfg"))
    ui.run_mesh_path.set(str(tmp_path / "manual_mesh.su2"))
    ui.run_su2_executable.set(sys.executable)
    ui.run_execution_mode.set("serial")
    ui.run_mpi_executable.set("mpiexec")
    ui.run_processes.set("4")
    ui.run_openmp_enabled.set(True)
    ui.run_threads.set("6")
    ui.run_copy_mesh.set(False)
    ui.run_wall_temperature.set("345")  # Retain even with adiabatic walls.
    ui.view_case_directory.set(str(tmp_path / "view_case"))
    ui.view_paraview_executable.set("custom_paraview.exe")
    frame.output.set(str(tmp_path))
    frame.notes.set("Repeat this operating condition")
    frame.settings["initialize_from_previous_mesh"].set(True)
    frame.settings["convergence_check_interval"].set("200")
    if not mesh_only:
        frame.data.delete("1.0", "end")
        frame.data.insert("1.0", "name,alpha_deg,cl,cd,mach,re,split\np,3.25,.4,.01,.23,4300000,train\n")
        frame.parameters["FREESTREAM_NU_FACTOR"][1].set("4")
    return frame


def dialogs(monkeypatch, path, errors):
    monkeypatch.setattr("whisper.workbench.cfd_study_ui.filedialog.asksaveasfilename", lambda **kw: str(path))
    monkeypatch.setattr("whisper.workbench.cfd_study_ui.filedialog.askopenfilename", lambda **kw: str(path))
    monkeypatch.setattr("whisper.workbench.cfd_study_ui.messagebox.showerror", lambda *a, **kw: errors.append(a))


@pytest.mark.parametrize("mesh_only", [False, True])
def test_complete_setup_restores_every_mesh_run_and_study_input(ui, tmp_path, monkeypatch, mesh_only):
    frame = configure(ui, tmp_path, mesh_only)
    expected = frame._setup_payload()
    effective_config = update_config(ui.run_config_text, ui._run_form_updates())
    path = tmp_path / "setup.json"
    errors = []
    dialogs(monkeypatch, path, errors)
    frame.save_setup()
    assert json.loads(path.read_text()) == expected
    for keys in VARIABLE_GROUPS.values():
        for key in keys:
            variable = getattr(ui, key)
            variable.set(not variable.get() if isinstance(variable, tk.BooleanVar) else "changed")
    ui.run_config_text = DEFAULT_CONFIG
    ui.run_form_baseline = dict(ui.run_default_values)
    for variable in ui.values.values():
        variable.set("changed")
    for variable in ui.run_values.values():
        variable.set("changed")
    frame.output.set("changed")
    frame.notes.set("changed")
    if not mesh_only:
        frame.data.delete("1.0", "end")
    frame.load_setup()
    assert not errors
    assert capture_workspace(ui) == expected["workspace"]
    assert frame._setup_payload() == expected
    assert update_config(ui.run_config_text, ui._run_form_updates()) == effective_config
    assert "including Mesh and Run" in frame.message.get()


@pytest.mark.parametrize("mesh_only", [False, True])
@pytest.mark.parametrize("changed", [False, True])
def test_setup_embeds_geometry_and_restores_chord_when_source_moves_or_changes(ui, tmp_path, monkeypatch, mesh_only, changed):
    frame = configure(ui, tmp_path, mesh_only)
    original = Path(ui.airfoil_file.get())
    expected = read_airfoil_file(original, chord_m=.8).points_m
    payload = frame._setup_payload()
    if changed:
        original.write_text("An edited source\n1 0\n0 0\n0.5 .2\n")
        edited = original.read_text()
    else:
        original.unlink()
    moved = tmp_path / "moved"
    moved.mkdir()
    path = moved / "setup.json"
    path.write_text(json.dumps(payload))
    errors = []
    dialogs(monkeypatch, path, errors)
    ui.chord_m.set("1")
    frame.load_setup()
    assert not errors
    restored = Path(ui.airfoil_file.get())
    assert restored.parent == moved / "setup_assets"
    assert read_airfoil_file(restored, chord_m=float(ui.chord_m.get())).points_m == expected
    if changed:
        assert original.read_text() == edited


@pytest.mark.parametrize("mesh_only", [False, True])
def test_loaded_setup_can_start_immediately_and_passes_captured_snapshot(ui, tmp_path, monkeypatch, mesh_only):
    frame = configure(ui, tmp_path, mesh_only)
    path = tmp_path / "setup.json"
    errors = []
    dialogs(monkeypatch, path, errors)
    frame.save_setup()
    ui._new_run_config()
    ui.airfoil_file.set("")
    ui.run_threads.set("1")
    ui.boundary_layer_enabled.set(False)
    frame.load_setup()
    captured = {}
    done = threading.Event()
    def execute(directory, backend, observations, parameters, options, metadata, **kwargs):
        captured.update(directory=directory, backend=backend, observations=observations,
                        parameters=parameters, options=options, **kwargs)
        done.set()
        return {"status": "failed", "reason": "Test run", "directory": str(directory)}
    monkeypatch.setattr("whisper.workbench.cfd_study_ui.execute_study", execute)
    frame.start()
    assert not errors
    assert done.wait(3)
    assert captured["backend"].threads == 6
    assert captured["options"].initialize_from_previous_mesh
    assert captured["setup"] == frame._setup_payload()
    assert captured["mesh_only"] == mesh_only
    assert parse_config(captured["backend"].config)["CFL_NUMBER"] == "1.75"
    assert captured["backend"].coordinates == list(read_airfoil_file(ui.airfoil_file.get(), chord_m=.8).points_m)
    frame.running = False


@pytest.mark.parametrize("mesh_only", [False, True])
@pytest.mark.parametrize("record", ["study.json", "report.json"])
def test_prior_study_records_restore_recorded_inputs(ui, tmp_path, monkeypatch, mesh_only, record):
    frame = ui.mesh_study_frame if mesh_only else ui.study_frame
    directory = tmp_path / "previous"
    cfg = update_config(DEFAULT_CONFIG, {"SOLVER": "EULER" if mesh_only else "RANS",
        "KIND_TURB_MODEL": "SA", "INIT_OPTION": "TD_CONDITIONS" if mesh_only else "REYNOLDS",
        "REF_LENGTH": ".8", "REF_AREA": ".8", "REYNOLDS_LENGTH": ".8",
        "MACH_NUMBER": ".22", "AOA": "3", "CFL_NUMBER": "2", "REYNOLDS_NUMBER": "4000000"})
    runner = Su2StudyBackend(directory, [(0, 0), (.4, .04), (.8, 0)],
        MeshSettings(boundary_layer_enabled=not mesh_only, airfoil_size_fraction=.009), cfg,
        StudyOptions(convergence_check_interval=150, initialize_from_previous_mesh=True), sys.executable, threads=6)
    monkeypatch.setattr(runner, "mesh", lambda level: (_ for _ in ()).throw(CaseFailed("Test stop")))
    points = [mesh_point_from_config(parse_config(cfg), moment=True)] if mesh_only else [
        Observation("test", 3, .22, 4e6, {"cl": .4, "cd": .01}, {"cd": .001})]
    parameters = [] if mesh_only else [Parameter("FREESTREAM_NU_FACTOR", 4, .5, 20)]
    execute_study(directory, runner, points, parameters, runner.options, {"experimental_notes": "Saved notes"}, mesh_only=mesh_only)
    errors = []
    dialogs(monkeypatch, directory / record, errors)
    frame.load_setup()
    assert not errors
    assert ui.chord_m.get() == "0.8"
    restored = read_airfoil_file(ui.airfoil_file.get(), chord_m=.8).points_m
    assert len(restored) == len(runner.coordinates)
    for actual, expected in zip(restored, runner.coordinates):
        assert actual == pytest.approx(expected)
    assert ui.run_values["CFL_NUMBER"].get() == "2"
    assert ui.values["airfoil_size_fraction"].get() == "0.009"
    assert ui.run_threads.get() == "6" and ui.run_openmp_enabled.get()
    assert ui.run_su2_executable.get() == sys.executable
    assert frame.collect_options().convergence_check_interval == 150
    assert frame.collect_options().initialize_from_previous_mesh
    assert frame.notes.get() == "Saved notes"
    if mesh_only:
        assert frame.monitor_moment.get()
    else:
        assert asdict(frame.observations()[0]) == asdict(points[0])
        assert [v.get() for v in frame.parameters["FREESTREAM_NU_FACTOR"]] == [True, "4", "0.5", "20", True]


def test_automatic_complete_setup_is_saved_before_solver_failure(ui, tmp_path, monkeypatch):
    frame = configure(ui, tmp_path, True)
    setup = frame._setup_payload()
    directory = tmp_path / "run"
    cfg = update_config(ui.run_config_text, ui._run_form_updates())
    runner = Su2StudyBackend(directory, list(read_airfoil_file(ui.airfoil_file.get(), chord_m=.8).points_m),
                            ui._settings(), cfg, frame.collect_options(), sys.executable)
    monkeypatch.setattr(runner, "mesh", lambda level: (_ for _ in ()).throw(CaseFailed("Test stop")))
    execute_study(directory, runner, frame.observations(), [], runner.options, {}, mesh_only=True, setup=setup)
    assert json.loads((directory / "study_setup.json").read_text()) == setup
    ui.run_threads.set("1")
    errors = []
    dialogs(monkeypatch, directory / "study.json", errors)
    frame.load_setup()
    assert not errors and ui.run_threads.get() == "6"
    assert "Ready to start" in frame.message.get()


@pytest.mark.parametrize("active", ["manual", "other_study"])
def test_loading_does_not_replace_shared_inputs_during_active_run(ui, monkeypatch, active):
    notices = []
    monkeypatch.setattr("whisper.workbench.cfd_study_ui.messagebox.showinfo", lambda *a, **kw: notices.append(a))
    monkeypatch.setattr("whisper.workbench.cfd_study_ui.filedialog.askopenfilename", lambda **kw: pytest.fail("Must block before opening a file"))
    if active == "manual":
        ui.run_process = object()
    else:
        ui.mesh_study_frame.running = True
    try:
        ui.study_frame.load_setup()
        assert notices and ui.run_values["CFL_NUMBER"].get() == "15.0"
    finally:
        ui.run_process = None
        ui.mesh_study_frame.running = False


@pytest.mark.parametrize("damage", ["unknown_setting", "missing_output", "missing_airfoil"])
def test_invalid_complete_setup_cannot_partially_change_mesh_and_run(ui, tmp_path, monkeypatch, damage):
    frame = configure(ui, tmp_path, True)
    payload = frame._setup_payload()
    payload["workspace"]["run"]["variables"]["run_threads"] = "12"
    if damage == "unknown_setting":
        payload["settings"]["unknown_field"] = "1"
    elif damage == "missing_output":
        payload["output"] = ""
    else:
        payload["workspace"]["mesh"]["airfoil_text"] = None
        payload["workspace"]["mesh"]["variables"]["airfoil_file"] = str(tmp_path / "missing.dat")
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(payload))
    errors = []
    dialogs(monkeypatch, path, errors)
    frame.load_setup()
    assert errors and ui.run_threads.get() == "6"


def test_legacy_setup_without_recorded_workspace_cannot_silently_load_partial_inputs(ui, tmp_path, monkeypatch):
    frame = configure(ui, tmp_path, True)
    before = capture_workspace(ui)
    payload = frame._setup_payload(include_workspace=False)
    payload["schema_version"] = 1
    payload["settings"]["max_iterations"] = "25000"
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps(payload))
    errors = []
    dialogs(monkeypatch, path, errors)
    frame.load_setup()
    assert errors and "saved only optimization controls" in errors[0][1]
    assert capture_workspace(ui) == before
    assert frame.collect_options().max_iterations != 25000


@pytest.mark.parametrize("missing", ["airfoil", "output"])
def test_save_refuses_incomplete_setup_without_overwriting_previous_save(ui, tmp_path, monkeypatch, missing):
    frame = configure(ui, tmp_path, True)
    path = tmp_path / "setup.json"
    errors = []
    dialogs(monkeypatch, path, errors)
    frame.save_setup()
    original = path.read_bytes()
    if missing == "airfoil":
        ui.airfoil_file.set("")
    else:
        frame.output.set("")
    frame.save_setup()
    assert errors and path.read_bytes() == original


@pytest.mark.parametrize("mesh_only", [False, True])
def test_save_close_reopen_load_and_start_needs_no_inputs(root, ui, tmp_path, monkeypatch, mesh_only):
    frame = configure(ui, tmp_path, mesh_only)
    source = Path(ui.airfoil_file.get())
    expected = frame._setup_payload()
    cfg = update_config(ui.run_config_text, ui._run_form_updates())
    path = tmp_path / "setup.json"
    errors = []
    dialogs(monkeypatch, path, errors)
    frame.save_setup()
    source.unlink()
    ui.container.destroy()
    fresh = CfdUI(tk.Frame(root))
    try:
        frame = fresh.mesh_study_frame if mesh_only else fresh.study_frame
        assert fresh.airfoil_file.get() == "" and frame.output.get() == ""
        frame.load_setup()
        captured = {}
        done = threading.Event()
        def execute(directory, backend, observations, parameters, options, metadata, **kwargs):
            captured.update(directory=directory, backend=backend, **kwargs)
            done.set()
            return {"status": "failed", "reason": "Test stop", "directory": str(directory)}
        monkeypatch.setattr("whisper.workbench.cfd_study_ui.execute_study", execute)
        frame.start()
        assert not errors and done.wait(3)
        assert captured["directory"].parent == tmp_path
        assert captured["backend"].threads == 6
        assert captured["backend"].config == cfg
        actual = frame._setup_payload()
        expected["workspace"]["mesh"]["variables"]["airfoil_file"] = fresh.airfoil_file.get()
        assert actual == expected
        frame.running = False
    finally:
        fresh.container.destroy()


def record_study(ui, frame, directory, monkeypatch, *, angle=None):
    config = update_config(ui.run_config_text, ui._run_form_updates())
    if angle is not None:
        config = update_config(config, {"AOA": str(angle)})
    runner = Su2StudyBackend(directory,
        list(read_airfoil_file(ui.airfoil_file.get(), chord_m=float(ui.chord_m.get())).points_m),
        ui._settings(), config, frame.collect_options(), sys.executable, threads=6)
    monkeypatch.setattr(runner, "mesh", lambda level: (_ for _ in ()).throw(CaseFailed("Test stop")))
    execute_study(directory, runner, frame.observations(), [], runner.options, {}, mesh_only=True)


def test_legacy_setup_recovers_missing_inputs_from_matching_nearby_study(ui, tmp_path, monkeypatch):
    frame = configure(ui, tmp_path, True)
    legacy = frame._setup_payload(include_workspace=False)
    legacy["schema_version"] = 1
    record_study(ui, frame, tmp_path / "mesh_study_saved", monkeypatch)
    Path(ui.airfoil_file.get()).unlink()
    ui.airfoil_file.set("")
    ui._new_run_config()
    frame.output.set("")
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps(legacy))
    errors = []
    dialogs(monkeypatch, path, errors)
    frame.load_setup()
    assert not errors
    assert Path(ui.airfoil_file.get()).is_file()
    assert ui.chord_m.get() == "0.8"
    assert ui.run_values["AOA"].get() == "3.25"
    assert ui.run_values["CFL_NUMBER"].get() == "1.75"
    assert frame.output.get() == str(tmp_path)
    assert "Ready to start" in frame.message.get()
    frame.save_setup()
    assert json.loads(path.read_text())["workspace"]["mesh"]["airfoil_text"]


def test_legacy_setup_does_not_guess_between_different_prior_operating_points(ui, tmp_path, monkeypatch):
    frame = configure(ui, tmp_path, True)
    before = capture_workspace(ui)
    legacy = frame._setup_payload(include_workspace=False)
    legacy["schema_version"] = 1
    record_study(ui, frame, tmp_path / "mesh_study_one", monkeypatch, angle=3)
    record_study(ui, frame, tmp_path / "mesh_study_two", monkeypatch, angle=7)
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps(legacy))
    errors = []
    dialogs(monkeypatch, path, errors)
    frame.load_setup()
    assert errors and "Several different prior studies" in errors[0][1]
    assert capture_workspace(ui) == before

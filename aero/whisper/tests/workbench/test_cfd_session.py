"""Full manual CFD sessions survive reopening, relocated and edited inputs."""
from pathlib import Path
import os
import shutil
import subprocess
import json
import sys
from unittest.mock import Mock
import zipfile

import pytest

from whisper.workbench.cfd_session import (capture_session, prepare_inputs, read_session,
                               restore_session, validate_session, write_session)
from whisper.workbench.cfd_run import parse_config, update_config
from whisper.workbench.cfd_mesh import read_airfoil_file
from test_cfd_study_setup import root, ui, configure
from test_cfd_results_ui import wait_for
from test_cfd_models import native_mesh


def test_parameter_study_draft_round_trip_and_pre_study_compatibility(ui):
    import copy
    ui.dimension.set('3D'); ui._refresh_tabs()
    controls = ui.run3d_frame.study_controls
    controls.mode.set('Parameter study')
    controls.speed.set('.8,1.01,2')
    controls.alpha.set('-2,0,2')
    controls.seconds.set('172800')
    controls.path.set('C:/saved-analysis-study')
    payload = capture_session(ui)
    validate_session(ui, payload)
    restore_session(ui, payload)
    restored = ui.run3d_frame.study_controls
    assert restored.mode.get() == 'Parameter study'
    assert restored.speed.get() == '.8,1.01,2'
    assert restored.seconds.get() == '172800'
    assert restored.path.get() == 'C:/saved-analysis-study'
    legacy = copy.deepcopy(payload)
    legacy['state']['run3d'] = {k: v for k, v in legacy['state']['run3d'].items() if not k.startswith('study_')}
    validate_session(ui, legacy)
    restore_session(ui, legacy)
    assert ui.run3d_frame.study_controls.mode.get() == 'Single case'
    assert ui.run3d_frame.study_controls.path.get() == ''


def configured(ui, tmp_path):
    configure(ui, tmp_path, False)
    ui.run_config_text += "\n% Custom solver settings\nCUSTOM_SETTING= preserve_this\n"
    mesh = Path(ui.run_mesh_path.get())
    mesh.write_text("Selected mesh bytes\n")
    ui.mesh_study_frame.notes.set("Mesh refinement preferences")
    ui.mesh_study_frame.settings["max_levels"].set("5")
    return capture_session(ui)


def load(ui, path):
    payload = validate_session(ui, read_session(path))
    restored, missing = prepare_inputs(path, payload)
    restore_session(ui, restored)
    return restored, missing


def test_round_trip_restores_mesh_solver_and_both_optimizers(ui, tmp_path):
    expected = configured(ui, tmp_path)
    effective = update_config(ui.run_config_text, ui._run_form_updates())
    path = tmp_path / "study.whisper-cfd"
    assert write_session(path, expected) == []
    ui.chord_m.set("2")
    ui.values["boundary_layer_layers"].set("99")
    ui.run_values["AOA"].set("9")
    ui.run_config_text = "% Changed custom configuration"
    ui.study_frame.notes.set("changed")
    ui.mesh_study_frame.settings["max_levels"].set("2")
    ui._mesh2d_last_path = "mesh_from_another_session.su2"
    load(ui, path)
    assert ui._mesh2d_last_path is None
    assert capture_session(ui)["state"] == expected["state"]
    assert update_config(ui.run_config_text, ui._run_form_updates()) == effective
    assert set(read_session(path)["assets"]) == {"airfoil", "mesh2d"}


def test_missing_sources_restore_from_single_file_without_overwriting_edits(ui, tmp_path):
    payload = configured(ui, tmp_path)
    source = Path(ui.airfoil_file.get())
    mesh = Path(ui.run_mesh_path.get())
    path = tmp_path / "study.whisper-cfd"
    write_session(path, payload)
    original_points = read_airfoil_file(source, chord_m=.8).points_m
    source.write_text("User's later edited geometry")
    mesh.unlink()
    moved = tmp_path / "moved"
    moved.mkdir()
    relocated = moved / path.name
    path.replace(relocated)
    _state, missing = load(ui, relocated)
    assert missing == []
    recovered = Path(ui.airfoil_file.get())
    assert moved in recovered.parents
    assert read_airfoil_file(recovered, chord_m=.8).points_m == original_points
    assert Path(ui.run_mesh_path.get()).read_text() == "Selected mesh bytes\n"
    assert source.read_text() == "User's later edited geometry"
    # An edit to the recovered file also survives another reopening.
    recovered.write_text("Edited recovery")
    load(ui, relocated)
    assert recovered.read_text() == "Edited recovery"
    assert Path(ui.airfoil_file.get()) != recovered


def test_reopened_session_can_regenerate_mesh_and_save_matching_cfg(root, ui, tmp_path, monkeypatch):
    payload = configured(ui, tmp_path)
    source = Path(ui.airfoil_file.get())
    expected = read_airfoil_file(source, chord_m=.8).points_m
    path = tmp_path / "study.whisper-cfd"
    write_session(path, payload)
    source.unlink()
    ui.chord_m.set("1")
    ui.values["airfoil_size_fraction"].set(".3")
    load(ui, path)
    from test_cfd_mesh_progress import FAKE_WORKER
    monkeypatch.setattr("whisper.workbench.cfd_mesh_progress_ui.worker_command",
                        lambda request: [sys.executable, "-u", "-c", FAKE_WORKER, str(request)])
    ui._generate()
    frame = ui.mesh_progress
    request = json.loads((frame.directory / "request.json").read_text())
    assert tuple(map(tuple, request["points"])) == expected
    assert request["settings"]["airfoil_size_fraction"] == .007
    assert request["settings"]["boundary_layer_first_height_fraction"] == float(payload["state"]["mesh_values"]["boundary_layer_first_height_fraction"])
    (frame.directory / "release").write_text("success")
    wait_for(root, lambda: frame.process is None)
    saved_mesh = tmp_path / "chosen.su2"
    monkeypatch.setattr("whisper.workbench.cfd_mesh_progress_ui.filedialog.asksaveasfilename", lambda **kw: str(saved_mesh))
    frame.save_mesh()
    frame.load_saved()
    ui.run_copy_mesh.set(True)
    cfg = ui._save_run_config()
    assert cfg is not None and parse_config(cfg.read_text())["AOA"] == "3.25"
    selected = cfg.parent / parse_config(cfg.read_text())["MESH_FILENAME"]
    assert selected.read_text() == "Regenerated SU2 mesh\n"
    temporary = frame.drafts.path.parent
    new_session = tmp_path / "saved-mesh.whisper-cfd"
    write_session(new_session, capture_session(ui))
    load(ui, new_session)
    assert not temporary.exists()
    assert saved_mesh.is_file()
    assert Path(ui.run_mesh_path.get()) == saved_mesh


def test_session_also_saves_blank_or_incomplete_draft(ui, tmp_path):
    ui.values["airfoil_size_fraction"].set("unfinished")
    ui.run_values["TIME_STEP"].set("")
    path = tmp_path / "draft.whisper-cfd"
    expected = capture_session(ui)
    assert write_session(path, expected) == []
    ui.values["airfoil_size_fraction"].set(".02")
    load(ui, path)
    assert ui.values["airfoil_size_fraction"].get() == "unfinished"
    assert ui.run_values["TIME_STEP"].get() == ""


@pytest.mark.parametrize("target", ["airfoil_file", "run_mesh_path", "run_config_path"])
def test_save_cannot_overwrite_an_input_or_cfg(ui, tmp_path, target):
    payload = configured(ui, tmp_path)
    path = Path(getattr(ui, target).get())
    path.write_text("Original input")
    with pytest.raises(ValueError, match="separately"):
        write_session(path, payload)
    assert path.read_text() == "Original input"


def test_failed_write_preserves_previous_session(ui, tmp_path, monkeypatch):
    payload = configured(ui, tmp_path)
    path = tmp_path / "study.whisper-cfd"
    write_session(path, payload)
    before = path.read_bytes()
    def failed(*args, **kwargs):
        raise OSError("Disk is full")
    monkeypatch.setattr("whisper.workbench.cfd_session.os.replace", failed)
    with pytest.raises(OSError, match="Disk is full"):
        write_session(path, payload)
    assert path.read_bytes() == before
    assert not list(tmp_path.glob(".whisper-session-*"))


@pytest.mark.parametrize("change", ["version", "mesh", "bool", "study", "dimension", "asset_path"])
def test_invalid_sessions_are_rejected_before_changing_workspace(ui, tmp_path, change):
    payload = configured(ui, tmp_path)
    path = tmp_path / "study.whisper-cfd"
    write_session(path, payload)
    payload = read_session(path)
    before = capture_session(ui)
    if change == "version":
        payload["version"] = 99
    elif change == "mesh":
        del payload["state"]["mesh_values"]["airfoil_size_fraction"]
    elif change == "bool":
        payload["state"]["mesh"]["boundary_layer_enabled"] = "false"
    elif change == "study":
        payload["state"]["studies"]["study_frame"]["parameters"]["FREESTREAM_NU_FACTOR"] = []
    elif change == "dimension":
        payload["state"]["dimension"] = "4D"
    else:
        payload["assets"]["airfoil"]["member"] = "../../escape.dat"
    with pytest.raises(ValueError):
        validate_session(ui, payload)
    assert capture_session(ui) == before


def test_corrupt_input_does_not_replace_workspace(ui, tmp_path):
    payload = configured(ui, tmp_path)
    path = tmp_path / "study.whisper-cfd"
    write_session(path, payload)
    record = read_session(path)
    damaged = tmp_path / "damaged.whisper-cfd"
    with zipfile.ZipFile(path) as source, zipfile.ZipFile(damaged, "w") as target:
        for item in source.infolist():
            target.writestr(item.filename, b"corrupt" if item.filename == "inputs/airfoil" else source.read(item))
    before = capture_session(ui)
    with pytest.raises(ValueError, match="integrity"):
        prepare_inputs(damaged, validate_session(ui, record))
    assert capture_session(ui) == before


def test_three_dimensional_mesh_and_run_settings_survive_reopening(ui, tmp_path):
    ui.dimension.set("3D")
    ui._refresh_tabs()
    cad, mesh = tmp_path / "aircraft.step", tmp_path / "aircraft.su2"
    cad.write_bytes(b"Saved CAD geometry")
    mesh.write_bytes(b"Saved 3D mesh")
    ui.mesh3d_frame.source.set(str(cad))
    ui.mesh3d_frame.settings["first_layer_height_mm"].set(".012")
    ui.run3d_frame.mesh.set(str(mesh))
    ui.run3d_frame.inputs["MACH_NUMBER"].set(".78")
    ui.run3d_frame.walls.set("aircraft")
    ui.run3d_frame.stop_values["cl_figures"].set("5")
    payload = capture_session(ui)
    path = tmp_path / "aircraft.whisper-cfd"
    write_session(path, payload)
    cad.unlink()
    mesh.unlink()
    ui.dimension.set("2D")
    ui._refresh_tabs()
    load(ui, path)
    assert ui.dimension.get() == "3D"
    assert Path(ui.mesh3d_frame.source.get()).read_bytes() == b"Saved CAD geometry"
    assert Path(ui.run3d_frame.mesh.get()).read_bytes() == b"Saved 3D mesh"
    assert ui.mesh3d_frame.settings["first_layer_height_mm"].get() == ".012"
    assert ui.run3d_frame.inputs["MACH_NUMBER"].get() == ".78"
    assert ui.run3d_frame.walls.get() == "aircraft"
    assert ui.run3d_frame.stop_values["cl_figures"].get() == "5"


def test_legacy_3d_session_preserves_unknown_scale_until_explicit_confirmation(ui, tmp_path, monkeypatch):
    from whisper.workbench.cfd_session import LEGACY_MESH3D_DEFAULTS
    ui.dimension.set("3D")
    ui._refresh_tabs()
    source = tmp_path / "old-aircraft.step"
    source.write_text("Embedded STEP measured by the worker")
    payload = capture_session(ui)
    payload["state"]["mesh3d"] = dict(LEGACY_MESH3D_DEFAULTS, source=str(source),
        body_size_fraction=".005", layer_mode="prisms", first_layer_height_m=".000012",
        layer_count="3", layer_growth="1.5", layer_total_thickness_m=".000057")
    session = tmp_path / "old-units.whisper-cfd"
    write_session(session, payload)
    saved = session.read_bytes()
    source.unlink()
    measure = Mock(return_value=2.)
    monkeypatch.setattr("subprocess.run", measure)
    monkeypatch.setattr("subprocess.Popen", measure)
    restored, missing = load(ui, session)
    assert not missing
    restored_step = Path(ui.mesh3d_frame.source.get())
    assert restored_step != source
    assert restored_step.read_text() == "Embedded STEP measured by the worker"
    measure.assert_not_called()
    pending = capture_session(ui)
    assert pending["state"]["mesh3d"]["body_size_fraction"] == ".005"
    assert ui.mesh3d_frame.settings["body_size_mm"].get() == ""
    with pytest.raises(ValueError, match="unknown reference length"):
        ui.mesh3d_frame.collect_settings()
    resaved = tmp_path / "pending.whisper-cfd"
    write_session(resaved, pending)
    load(ui, resaved)
    assert capture_session(ui)["state"]["mesh3d"] == pending["state"]["mesh3d"]
    ui.mesh3d_frame.legacy_values["legacy_reference_length_m"].set("2")
    ui.mesh3d_frame.resolve_legacy_sizes()
    ui.mesh3d_frame.resolve_legacy_sizes()  # repeat is a no-op, not rescaling
    measure.assert_not_called()
    # Keep legacy drafts inspectable; never silently substitute a different mesher.
    assert float(ui.mesh3d_frame.settings["first_layer_height_mm"].get()) == .012
    assert float(ui.mesh3d_frame.settings["layer_total_thickness_mm"].get()) == .057
    with pytest.raises(ValueError, match="not admitted"):
        ui.mesh3d_frame.collect_settings()
    ui.mesh3d_frame.settings["layer_mode"].set("tetrahedra")
    settings = ui.mesh3d_frame.collect_settings()
    assert settings.body_size_mm == 10.
    assert settings.farfield_size_mm == 1200.
    assert settings.refinement_distance_mm == 2000.
    assert "body_size_fraction" not in capture_session(ui)["state"]["mesh3d"]
    assert session.read_bytes() == saved



def test_pending_session_drafts_errors_and_modern_replacement(ui, tmp_path, monkeypatch):
    from whisper.workbench.cfd_session import LEGACY_MESH3D_DEFAULTS, migrate_mesh3d_form
    ui.dimension.set("3D")
    ui._refresh_tabs()
    modern = capture_session(ui)
    pending = capture_session(ui)
    pending["state"]["mesh3d"] = migrate_mesh3d_form(dict(LEGACY_MESH3D_DEFAULTS,
        body_size_fraction="unfinished"))
    restore_session(ui, pending)
    errors = []
    monkeypatch.setattr("whisper.workbench.cfd_mesh3d_ui.messagebox.showerror",
        lambda *a, **kw: errors.append(a))
    launch = Mock(side_effect=AssertionError("No launch or dependency discovery"))
    monkeypatch.setattr("subprocess.Popen", launch)
    monkeypatch.setattr("subprocess.run", launch)
    monkeypatch.setattr("importlib.util.find_spec", launch)
    ui.mesh3d_frame.start()
    assert "unknown reference length" in str(errors[-1])
    ui.mesh3d_frame.legacy_values["legacy_reference_length_m"].set("2")
    before = capture_session(ui)["state"]["mesh3d"]
    ui.mesh3d_frame.resolve_legacy_sizes()
    assert "body_size_fraction" in str(errors[-1])
    assert capture_session(ui)["state"]["mesh3d"] == before
    assert ui.mesh3d_frame.settings["body_size_mm"].get() == ""
    launch.assert_not_called()
    # A different modern session replaces, rather than inherits, pending authority.
    restore_session(ui, modern)
    assert "legacy_reference_length_m" not in ui._mesh3d_variables
    assert ui.mesh3d_frame.legacy_section is None
    assert capture_session(ui)["state"]["mesh3d"] == modern["state"]["mesh3d"]

def test_session_buttons_save_and_open_in_background(ui, tmp_path, monkeypatch):
    expected = configured(ui, tmp_path)
    path = tmp_path / "complete.whisper-cfd"
    errors = []
    monkeypatch.setattr("whisper.workbench.cfd_ui.filedialog.asksaveasfilename", lambda **kwargs: str(path))
    monkeypatch.setattr("whisper.workbench.cfd_ui.filedialog.askopenfilename", lambda **kwargs: str(path))
    monkeypatch.setattr("whisper.workbench.cfd_ui.messagebox.showerror", lambda *args, **kwargs: errors.append(args))
    ui._save_session()
    assert ui.session_busy
    wait_for(ui.toplevel, lambda: not ui.session_busy)
    assert not errors and ui.session_path == path
    ui.chord_m.set("3")
    ui._open_session()
    wait_for(ui.toplevel, lambda: not ui.session_busy)
    assert not errors and capture_session(ui)["state"] == expected["state"]
    assert "Mesh, Run, View" in ui.status.get()


def test_open_refuses_to_change_an_active_run(ui, tmp_path, monkeypatch):
    ui.run_process = Mock()
    dialogs = []
    monkeypatch.setattr("whisper.workbench.cfd_ui.messagebox.showinfo", lambda *args, **kwargs: dialogs.append(args))
    picker = Mock()
    monkeypatch.setattr("whisper.workbench.cfd_ui.filedialog.askopenfilename", picker)
    try:
        ui._open_session()
        assert dialogs and not picker.called and not ui.session_busy
    finally:
        ui.run_process = None


def test_open_restores_embedded_volume_wall_plot_and_chord_settings(ui, tmp_path, monkeypatch):
    from test_cfd_wall_vtu import make_volume
    volume, _csv = make_volume(tmp_path)
    ui.view_case_directory.set(str(tmp_path))
    ui._refresh_view_results()
    ui.toplevel.update()
    frame = ui.view_table_frame
    frame.load(volume, wall_only=True)
    wait_for(ui.toplevel, lambda: frame.table is not None and frame.table.path == volume)
    frame.chord_origin.set("-.25")
    frame.chord_length.set("1.5")
    frame.redraw()
    frame.tabs.select(next(tab for tab in frame.tabs.tabs() if frame.tabs.tab(tab, 'text') == 'Data table'))
    ui.notebook.select(ui.view_tab)
    path = tmp_path / "view.whisper-cfd"
    write_session(path, capture_session(ui))
    monkeypatch.setattr("whisper.workbench.cfd_ui.filedialog.askopenfilename", lambda **kwargs: str(path))
    ui._open_session()
    wait_for(ui.toplevel, lambda: not ui.session_busy)
    frame = ui.view_table_frame
    wait_for(ui.toplevel, lambda: frame.table is not None and frame.chord_length.get() == "1.5")
    assert frame.table.path == volume
    assert frame.chord_origin.get() == "-.25"
    assert frame.selected_columns() == ["Y_Plus"]
    assert frame.tabs.tab(frame.tabs.select(), "text") == "Data table"
    assert ui.notebook.select() == str(ui.view_tab)


def test_failed_open_preserves_current_session_and_reenables_buttons(ui, tmp_path, monkeypatch):
    before = configured(ui, tmp_path)
    bad = tmp_path / "broken.whisper-cfd"
    bad.write_bytes(b"not a session archive")
    errors = []
    monkeypatch.setattr("whisper.workbench.cfd_ui.filedialog.askopenfilename", lambda **kwargs: str(bad))
    monkeypatch.setattr("whisper.workbench.cfd_ui.messagebox.showerror", lambda *args, **kwargs: errors.append(args))
    ui._open_session()
    wait_for(ui.toplevel, lambda: not ui.session_busy)
    assert errors and ui.session_path is None
    assert capture_session(ui) == before
    assert all(str(button.cget("state")) == "normal" for button in ui.session_buttons)


@pytest.mark.skipif(not os.environ.get("WHISPER_TEST_SU2"), reason="Native SU2 not configured")
def test_selected_mesh_from_relocated_session_runs_in_native_su2(ui, native_mesh, tmp_path):
    from test_cfd_models import select
    from whisper.workbench.cfd_results import read_result_table
    folder, _settings = native_mesh
    mesh = tmp_path / "original.su2"
    shutil.copyfile(folder / "mesh.su2", mesh)
    ui.run_mesh_path.set(str(mesh))
    ui.run_copy_mesh.set(True)
    ui.run_config_text = select(ui, "RANS", "NONE")
    ui.run_config_path.set(str(tmp_path / "case.cfg"))
    session = tmp_path / "native.whisper-cfd"
    write_session(session, capture_session(ui))
    mesh.unlink()
    ui.run_values["AOA"].set("10")
    load(ui, session)
    path = ui._save_run_config()
    assert path is not None
    config = parse_config(path.read_text())
    assert config["AOA"] == "4" and config["MACH_NUMBER"] == ".1"
    result = subprocess.run([os.environ["WHISPER_TEST_SU2"], "--threads", "1", str(path)],
        cwd=path.parent, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    wall = read_result_table(tmp_path / "surface_flow.vtk")
    assert wall.spatial and len(wall.rows) > 10

"""Check standalone session identity during restore."""
import pytest

from test_cfd_study_setup import root, ui
from test_cfd_results_ui import wait_for
from whisper.workbench.cfd_session import (
    capture_session, prepare_inputs, read_session, restore_session, validate_session, write_session,
)


def case(ui, folder):
    cfg = folder / "case.cfg"
    cfg.write_text("MACH_NUMBER=0.4\n")
    history = folder / "history.csv"
    history.write_text("Iteration,CL,CD\n0,0.11,0.02\n1,0.12,0.02\n")
    ui.dimension.set("3D")
    ui._refresh_tabs()
    ui._run3d_config_path = cfg
    ui.view_case_directory.set(str(folder))
    frame = ui.view_table_frame
    frame.load(history)
    wait_for(ui.toplevel, lambda: frame.table is not None)
    return cfg, history


@pytest.mark.parametrize("change", ["replace", "remove", "cfg", "2d"])
def test_changed_link_never_auto_selects_a_different_history(ui, tmp_path, change):
    cfg, history = case(ui, tmp_path)
    path = tmp_path / "session.whisper-cfd"
    if change == "2d":
        ui.run_config_path.set(str(cfg))
    write_session(path, capture_session(ui))
    if change == "replace":
        history.write_text("Iteration,CL,CD\n0,9,9\n")
    elif change == "remove":
        history.unlink()
    else:
        cfg.write_text("MACH_NUMBER=0.8\n")
    (tmp_path / "other.csv").write_text("Iteration,CL,CD\n0,2,3\n")
    payload, missing = prepare_inputs(path, validate_session(ui, read_session(path)))
    assert not missing
    restore_session(ui, payload)
    ui.toplevel.update()
    assert "changed" in ui.results_workspace.notice.get()
    assert ui.view_table_frame.table is None and not ui.view_case_directory.get()
    if change in {"cfg", "2d"}:
        assert ui._run3d_config_path is None
    if change == "2d":
        assert not ui.run_config_path.get()


def test_link_schema_and_legacy_sessions(ui, tmp_path):
    case(ui, tmp_path)
    path = tmp_path / "session.whisper-cfd"
    write_session(path, capture_session(ui))
    payload = read_session(path)
    payload["linked_files"]["result"] = "../different-file"
    with pytest.raises(ValueError, match="identities"):
        validate_session(ui, payload)
    del payload["linked_files"]
    restored, _ = prepare_inputs(path, validate_session(ui, payload))
    assert restored["state"]["plot"] == payload["state"]["plot"]


@pytest.mark.parametrize("change", ["execution", "receipt", "mesh", "configuration", "ambiguous", "removed"])
def test_unchanged_table_cannot_reopen_a_different_run(ui, tmp_path, change):
    native = tmp_path / "native_case"
    native.mkdir()
    receipt = tmp_path / ("receipt.json" if change == "receipt" else "execution.json")
    receipt.write_text('{"run":"first"}')
    mesh = native / "mesh.su2"
    mesh.write_bytes(b"original")
    config, history = case(ui, native)
    original = history.read_bytes()
    session = tmp_path / "case.whisper-cfd"
    write_session(session, capture_session(ui))
    if change == "mesh":
        mesh.write_bytes(b"modified")
    elif change == "configuration":
        config.write_text("MACH_NUMBER=0.8")
    elif change == "ambiguous":
        (tmp_path / "receipt.json").write_text("{}")
    elif change == "removed":
        receipt.unlink()
    else:
        receipt.write_text('{"run":"other"}')
    payload, _ = prepare_inputs(session, validate_session(ui, read_session(session)))
    restore_session(ui, payload)
    ui.toplevel.update()
    assert history.read_bytes() == original
    assert "changed" in ui.results_workspace.notice.get()
    assert not ui.view_case_directory.get() and ui.view_table_frame.table is None


def test_run_pins_accept_only_derived_paths(ui, tmp_path):
    native = tmp_path / "native_case"
    native.mkdir()
    case(ui, native)
    session = tmp_path / "case.whisper-cfd"
    write_session(session, capture_session(ui))
    payload = read_session(session)
    assert set(payload["linked_run"]) == {"execution", "receipt", "solver configuration", "solver mesh"}
    payload["linked_run"]["../other"] = None
    with pytest.raises(ValueError, match="run identities"):
        validate_session(ui, payload)
    with pytest.raises(ValueError, match="separately"):
        write_session(native / "mesh.su2", capture_session(ui))


def test_replaced_loaded_attempt_does_not_overwrite_last_save(ui, tmp_path):
    native = tmp_path / "native_case"
    native.mkdir()
    (tmp_path / "execution.json").write_text("{}")
    case(ui, native)
    session = tmp_path / "case.whisper-cfd"
    write_session(session, capture_session(ui))
    previous = session.read_bytes()
    payload = capture_session(ui)
    payload["loaded_attempt_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="attempt changed"):
        write_session(session, payload)
    assert session.read_bytes() == previous

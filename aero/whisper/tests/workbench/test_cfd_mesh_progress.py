"""Manual meshing stays responsive, streams output, and publishes only success."""
import importlib.util
import json
from pathlib import Path
import sys
from unittest.mock import patch

import pytest

from whisper.workbench.cfd_mesh_worker import main, worker_command
from test_cfd_results_ui import wait_for
from test_cfd_study_setup import root, ui


FAKE_WORKER = '''
import json, os, sys, time
from pathlib import Path
r = Path(sys.argv[1]); d = r.parent
request = json.loads(r.read_text())
os.write(1, b"Info : Meshing 1D...\\nWHISPER_STAGE: Generating cells\\n")
while not (d / "release").exists(): time.sleep(.01)
mode = (d / "release").read_text()
if mode == "fail":
    print("Error : Edge not recovered", flush=True)
    result = {"status": "failed", "reason": "Edge not recovered"}
elif mode == "no-result":
    sys.exit(1)
else:
    (d / "generated.su2").write_text("Regenerated SU2 mesh\\n")
    result = {"status": "completed", "job_id": request["job_id"]}
    if mode == "stale": result["job_id"] = "other job"
    if mode == "backlog":
        for i in range(12000): print("Info : " + str(i) + " " + "cells " * 20)
    print("Info : Done meshing", flush=True)
(d / "result.json").write_text(json.dumps(result))
sys.exit(1 if mode == "fail" else 0)
'''


@pytest.fixture
def fake_worker(monkeypatch):
    monkeypatch.setattr("whisper.workbench.cfd_mesh_progress_ui.worker_command",
                        lambda request: [sys.executable, "-u", "-c", FAKE_WORKER, str(request)])


def start(ui, tmp_path):
    source = tmp_path / "airfoil.dat"
    source.write_text("Airfoil\n1 0\n.5 .1\n0 0\n.5 -.1\n")
    ui.airfoil_file.set(str(source))
    ui.output_dir.set(str(tmp_path))
    ui.show_gmsh.set(False)
    ui.run_mesh_path.set("previous.su2")
    output = tmp_path / "airfoil.su2"
    output.write_text("Existing mesh")
    ui._generate()
    assert ui.run_process is not None
    return ui.mesh_progress, output


def release(root, frame, mode="success"):
    (frame.directory / "release").write_text(mode)
    wait_for(root, lambda: frame.process is None)


def test_live_native_output_and_ui_events_before_completion(root, ui, tmp_path, fake_worker, monkeypatch):
    ui.values["airfoil_marker"].set("captured_wall")
    frame, output = start(ui, tmp_path)
    # Generation has returned; UI callbacks run while the worker is still busy.
    events = []
    root.after(10, lambda: events.append("responsive"))
    wait_for(root, lambda: "Generating cells" in frame.message.get() and bool(events))
    assert frame.process.poll() is None
    assert str(frame.bar['mode']) == 'determinate'
    assert 0 < float(frame.bar['value']) < 100
    assert "Info : Meshing 1D" in frame.console.get("1.0", "end")
    assert ui.mesh_pages.select() == str(frame)
    assert ui.run_mesh_path.get() == "previous.su2"
    assert output.read_text() == "Existing mesh"
    notices = []
    monkeypatch.setattr("whisper.workbench.cfd_ui.messagebox.showinfo", lambda *args, **kwargs: notices.append(args))
    worker = frame.process
    ui._generate()
    assert frame.process is worker and notices[-1][0] == "Run active"
    assert not ui._session_loading_allowed()
    ui.values["airfoil_marker"].set("later_edit")
    ui.dimension.set("3D")
    ui._refresh_tabs()
    assert ui.dimension.get() == "2D"
    release(root, frame)
    assert output.read_text() == "Existing mesh"
    assert ui.run_mesh_path.get() == "previous.su2"
    assert frame.drafts.path.read_text() == "Regenerated SU2 mesh\n"
    assert not (tmp_path / ".whisper-mesh").exists()
    assert "choose Save mesh" in frame.message.get()
    monkeypatch.setattr("whisper.workbench.cfd_mesh_progress_ui.filedialog.asksaveasfilename", lambda **kw: str(output))
    frame.save_mesh()
    assert output.read_text() == "Regenerated SU2 mesh\n"
    assert ui.run_mesh_path.get() == "previous.su2"
    frame.load_saved()
    assert ui.run_mesh_path.get() == str(output)
    assert ui._mesh2d_last_path == str(output)
    assert ui.run_airfoil_marker.get() == "captured_wall"
    assert ui.run_process is None
    assert "loaded into Run" in frame.message.get()
    assert "Done meshing" in frame.console.get("1.0", "end")
    assert float(frame.bar['value']) == 100


@pytest.mark.parametrize("mode", ["fail", "stale", "no-result"])
def test_failed_job_keeps_existing_output_and_run_selection(root, ui, tmp_path, fake_worker, mode):
    frame, output = start(ui, tmp_path)
    release(root, frame, mode)
    assert output.read_text() == "Existing mesh"
    assert ui.run_mesh_path.get() == "previous.su2"
    assert "failed" in frame.message.get()
    assert float(frame.bar['value']) < 100
    assert str(frame.cancel_button["state"]) == "disabled"
    assert str(ui.generate_mesh_button["state"]) == "normal"
    if mode == "fail":
        assert "Edge not recovered" in frame.message.get()


def test_cancel_and_shutdown_stop_worker(root, ui, tmp_path, fake_worker):
    frame, output = start(ui, tmp_path)
    worker = frame.process
    wait_for(root, lambda: "Generating cells" in frame.message.get())
    ui._cancel_su2_run()  # A mesh process must be cancelled as a mesh, not SU2.
    wait_for(root, lambda: frame.process is None)
    assert worker.poll() is not None
    assert "cancelled" in frame.message.get()
    assert output.read_text() == "Existing mesh"
    assert ui.run_mesh_path.get() == "previous.su2"
    frame, output = start(ui, tmp_path)
    worker = frame.process
    ui.container.destroy()
    root.update()
    assert worker.poll() is not None
    assert frame.timer is None


def test_changed_run_selection_is_preserved(root, ui, tmp_path, fake_worker):
    frame, output = start(ui, tmp_path)
    ui.run_mesh_path.set("new-user-selection.su2")
    release(root, frame)
    assert output.read_text() == "Existing mesh"
    assert ui.run_mesh_path.get() == "new-user-selection.su2"
    assert "Run selection unchanged" in frame.message.get()


def test_large_log_is_drained_in_chunks_and_console_is_bounded(root, ui, tmp_path, fake_worker):
    frame, output = start(ui, tmp_path)
    release(root, frame, "backlog")
    full_log = (frame.directory / "mesher.log").read_text()
    shown = frame.console.get("1.0", "end")
    assert len(full_log) > 1_000_000
    assert len(shown.splitlines()) <= 6001
    assert "Info : 11999" in shown
    assert "choose Save mesh" in shown


def test_real_gmsh_worker_generates_mesh_and_native_log(root, ui, tmp_path):
    pytest.importorskip("gmsh")
    source = Path(__file__).parent / "fixtures" / "naca2414_blunt.dat"
    ui.airfoil_file.set(str(source))
    ui.output_dir.set(str(tmp_path))
    ui.show_gmsh.set(False)
    for key, value in {"airfoil_size_fraction": ".02", "farfield_radius_chords": "3",
                       "farfield_size_fraction": ".5"}.items():
        ui.values[key].set(value)
    ui._generate()
    frame = ui.mesh_progress
    wait_for(root, lambda: frame.process is None)
    log = (frame.directory / "mesher.log").read_text()
    assert "Info" in log and "nodes" in log and "elements" in log
    assert "Writing SU2 mesh" in log
    mesh = frame.drafts.path
    assert "MARKER_TAG= airfoil" in mesh.read_text()
    assert "MARKER_TAG= farfield" in mesh.read_text()
    assert "choose Save mesh" in frame.message.get()


def test_repeated_attempts_replace_temporary_mesh_only_and_preserve_saved_file(root, ui, tmp_path, fake_worker, monkeypatch):
    frame, output = start(ui, tmp_path)
    release(root, frame)
    first = frame.drafts.path
    monkeypatch.setattr("whisper.workbench.cfd_mesh_progress_ui.filedialog.asksaveasfilename", lambda **kw: "")
    frame.save_mesh()
    assert frame.drafts.saved_path is None and ui.load_mesh_button.instate(["disabled"])
    monkeypatch.setattr("whisper.workbench.cfd_mesh_progress_ui.filedialog.asksaveasfilename", lambda **kw: str(output))
    frame.save_mesh()
    frame.load_saved()
    saved_bytes = output.read_bytes()
    ui._generate()
    assert first.exists()
    release(root, frame, "fail")
    failed_directory = frame.directory
    assert frame.drafts.path == first
    assert output.read_bytes() == saved_bytes and ui.run_mesh_path.get() == str(output)
    ui._generate()
    assert not failed_directory.exists()
    release(root, frame)
    assert not first.parent.exists()
    latest = frame.drafts.path
    assert latest.exists() and latest != first
    assert output.read_bytes() == saved_bytes and ui.run_mesh_path.get() == str(output)
    assert ui.load_mesh_button.instate(["disabled"])
    ui.dimension.set("3D")
    ui._refresh_tabs()
    ui.dimension.set("2D")
    ui._refresh_tabs()
    assert ui.mesh_progress.drafts.path == latest
    assert ui.save_mesh_button.instate(["!disabled"])
    ui.container.destroy()
    root.update()
    assert not latest.parent.exists()
    assert output.read_bytes() == saved_bytes


def test_packaged_and_source_worker_commands():
    request = Path("request.json")
    with patch("sys.frozen", False, create=True):
        assert "whisper.workbench.cfd_mesh_worker" in worker_command(request)
    with patch("sys.frozen", True, create=True):
        assert worker_command(request)[1:] == ["--mesh2d-worker", str(request)]
    path = Path(__file__).resolve().parents[1] / "packaging" / "whisper_launcher.py"
    spec = importlib.util.spec_from_file_location("mesh2d_launcher_test", path)
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    with patch("sys.argv", ["app.exe", "--mesh2d-worker", str(request)]), patch("whisper.workbench.cfd_mesh_worker.main", return_value=0) as worker:
        assert launcher.main() == 0
        worker.assert_called_once_with([str(request)])


def test_worker_passes_viewer_option_and_records_failure(tmp_path, monkeypatch):
    request = tmp_path / "request.json"
    request.write_text(json.dumps({"points": [[0, 0]], "settings": {}, "show_gui": True, "job_id": "test"}))
    def failing(points, output, **kwargs):
        assert kwargs["show_gui"] is True
        kwargs["progress"]("Preparing viewer")
        raise RuntimeError("Meshing error")
    monkeypatch.setattr("whisper.workbench.cfd_mesh_worker.generate_mesh", failing)
    assert main([str(request)]) == 1
    assert json.loads((tmp_path / "result.json").read_text())["reason"] == "Meshing error"


def test_windowed_worker_stages_survive_without_python_stdout(tmp_path, monkeypatch):
    request = tmp_path / "request.json"
    request.write_text(json.dumps({"points": [[0, 0]], "settings": {}, "show_gui": False, "job_id": "test"}))
    def generate(points, output, **kwargs):
        kwargs["progress"]("Generating cells")
        output.write_text("mesh")
    monkeypatch.setattr("whisper.workbench.cfd_mesh_worker.generate_mesh", generate)
    with patch("sys.stdout", None):
        assert main([str(request)]) == 0
    event = json.loads((tmp_path / "events.jsonl").read_text())
    assert event == {"stage": "Generating cells", "silent_console": True}


def test_partial_event_is_only_displayed_after_complete_write(root, ui, tmp_path, fake_worker):
    frame, output = start(ui, tmp_path)
    wait_for(root, lambda: "Generating cells" in frame.message.get())
    event = frame.directory / "events.jsonl"
    event.write_text('{"stage": "Boundary layers",')
    frame.after_cancel(frame.timer)
    frame.timer = None
    frame.poll()
    assert "Boundary layers" not in frame.message.get()
    with event.open("a") as stream:
        stream.write('"silent_console": true}\n')
    wait_for(root, lambda: "Boundary layers" in frame.message.get())
    assert "Boundary layers" in frame.console.get("1.0", "end")
    release(root, frame)

"""3D logs, cancellation and mesh validation keep the UI responsive."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import threading

import pytest

from whisper.workbench.cfd_mesh3d import Mesh3dSettings
from test_cfd_study_setup import root, ui
from test_cfd_results_ui import wait_for
from test_cfd_transfer import MESH


WORKER = '''
import json, os, sys, time
from pathlib import Path
from whisper.workbench.cfd_transfer import digest, inspect_3d_mesh
r = Path(sys.argv[1]); d = r.parent; request = json.loads(r.read_text())
(d / "events.jsonl").write_text('{"stage":"Generating volume", "seconds":0.1}\\n{"stage":"Optimizing')
os.write(1, b"Info : Meshing 3D...\\n")
while not (d / "release").exists(): time.sleep(.01)
mode = (d / "release").read_text()
with (d / "events.jsonl").open("a") as stream: stream.write(' volume", "seconds":0.2}\\n')
if mode == "fail": result = {"status":"failed", "reason":"Bad solid"}
else:
    mesh = d / "mesh.su2"; mesh.write_text(sys.argv[2])
    result = {"status":"completed", "job_id":request["job_id"], "settings":request["settings"],
              "mesh_path":str(mesh), "mesh_sha256":digest(mesh), "topology":inspect_3d_mesh(mesh)}
    if mode == "backlog":
        for i in range(12000): print("Info : " + str(i) + " " + "cells " * 20)
(d / "result.json").write_text(json.dumps(result))
print("Info : Done meshing 3D", flush=True)
sys.exit(1 if mode == "fail" else 0)
'''


def setup(ui, tmp_path):
    ui.dimension.set("3D")
    ui._refresh_tabs()
    source = tmp_path / "solid.step"
    source.write_text("Fake CAD for a controlled worker")
    frame = ui.mesh3d_frame
    frame.source.set(str(source))
    frame.output.set(str(tmp_path))
    frame.settings["farfield_marker"].set("outer")
    frame.open_run.set(False)
    ui.run3d_frame.mesh.set("previous.su2")
    return frame


@pytest.fixture
def worker(monkeypatch):
    monkeypatch.setattr("whisper.workbench.cfd_mesh3d_ui.worker_command",
                        lambda request: [sys.executable, "-u", "-c", WORKER, str(request), MESH])
    monkeypatch.setattr("whisper.workbench.cfd_mesh3d_ui.Mesh3dFrame._error",
                        lambda self, error: pytest.fail(str(error)))


def finish(root, frame, mode="success"):
    (frame.directory / "release").write_text(mode)
    wait_for(root, lambda: frame.process is None)


@pytest.mark.skipif(os.name == "nt", reason="Legacy arbitrary Python worker protocol is POSIX-only; Windows owned STEP controls are covered by test_owned_step_ui.")
def test_live_output_partial_events_and_handoff(root, ui, tmp_path, worker):
    frame = setup(ui, tmp_path)
    frame.start()
    events = []
    root.after(10, lambda: events.append("responsive"))
    wait_for(root, lambda: "Meshing 3D" in frame.console.get("1.0", "end") and bool(events))
    assert frame.process.poll() is None
    assert frame.last_stage == "Generating volume"  # Incomplete event retained.
    assert frame.tabs.select() == str(frame.console_tab)
    assert ui.run3d_frame.mesh.get() == "previous.su2"
    finish(root, frame)
    assert "Optimizing volume" in frame.console.get("1.0", "end")
    assert "Done meshing 3D" in frame.console.get("1.0", "end")
    assert ui.run3d_frame.mesh.get() == "previous.su2"
    assert frame.drafts.path == frame.directory / "mesh.su2"
    assert "completed" in frame.message.get()
    assert float(frame.bar["value"]) == 100


@pytest.mark.parametrize("cancel", [False, True])
@pytest.mark.skipif(os.name == "nt", reason="Legacy arbitrary Python worker protocol is POSIX-only; Windows owned STEP controls are covered by test_owned_step_ui.")
def test_failure_or_cancel_preserves_run_mesh(root, ui, tmp_path, worker, cancel):
    frame = setup(ui, tmp_path)
    frame.start()
    wait_for(root, lambda: "Meshing 3D" in frame.console.get("1.0", "end"))
    if cancel:
        frame.cancel()
        wait_for(root, lambda: frame.process is None)
        assert "cancelled" in frame.message.get()
    else:
        finish(root, frame, "fail")
        assert "Bad solid" in frame.message.get()
    assert ui.run3d_frame.mesh.get() == "previous.su2"
    assert ui.run_process is None
    assert str(frame.cancel_button["state"]) == "disabled"


@pytest.mark.skipif(os.name == "nt", reason="Legacy arbitrary Python worker protocol is POSIX-only; Windows owned STEP controls are covered by test_owned_step_ui.")
def test_large_output_is_bounded_and_final_lines_are_drained(root, ui, tmp_path, worker):
    frame = setup(ui, tmp_path)
    frame.start()
    finish(root, frame, "backlog")
    full = (frame.directory / "mesher.log").read_text()
    shown = frame.console.get("1.0", "end")
    assert len(full) > 1_000_000 and len(shown.splitlines()) <= 6001
    assert "Info : 11999" in shown and "Done meshing 3D" in shown


@pytest.mark.skipif(os.name == "nt", reason="Legacy arbitrary Python worker protocol is POSIX-only; Windows owned STEP controls are covered by test_owned_step_ui.")
def test_completed_mesh_validation_runs_without_blocking_ui(root, ui, tmp_path, worker, monkeypatch):
    from whisper.workbench.cfd_mesh3d import validate_mesh_result
    entered, release = threading.Event(), threading.Event()
    def validate(*args, **kwargs):
        entered.set()
        assert release.wait(8)
        return validate_mesh_result(*args, **kwargs)
    monkeypatch.setattr("whisper.workbench.cfd_mesh3d.validate_mesh_result", validate)
    frame = setup(ui, tmp_path)
    frame.start()
    (frame.directory / "release").write_text("success")
    try:
        wait_for(root, entered.is_set)
        callbacks = []
        root.after(10, lambda: callbacks.append("responsive"))
        wait_for(root, lambda: bool(callbacks))
        assert ui.run_process is not None
        assert ui.run3d_frame.mesh.get() == "previous.su2"
        ui.run3d_frame.mesh.set("user-selected.su2")
    finally:
        release.set()
    wait_for(root, lambda: frame.process is None)
    assert ui.run3d_frame.mesh.get() == "user-selected.su2"
    assert "Run selection unchanged" in frame.message.get()
    assert frame.drafts.path is not None


@pytest.mark.skipif(os.name == "nt", reason="Legacy arbitrary Python worker protocol is POSIX-only; Windows owned STEP controls are covered by test_owned_step_ui.")
def test_destroy_stops_worker_and_poll_timer(root, ui, tmp_path, worker):
    frame = setup(ui, tmp_path)
    frame.start()
    process = frame.process
    ui.container.destroy()
    root.update()
    assert process.poll() is not None
    assert frame.timer is None


def test_real_solid_mesh_has_live_native_output(root, ui, tmp_path):
    gmsh = pytest.importorskip("gmsh")
    frame = setup(ui, tmp_path)
    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
        gmsh.model.add("test_body")
        gmsh.model.occ.addBox(0, 0, 0, 1000, 200, 100)
        gmsh.model.occ.synchronize()
        gmsh.write(frame.source.get())
    finally:
        gmsh.finalize()
    if os.name == "nt":
        # OCC 7.8 exports FILE_NAME before FILE_DESCRIPTION. Give the real
        # Windows importer a supported Part 21 fixture, preserving all geometry.
        path = Path(frame.source.get())
        raw = path.read_bytes()
        header, data = raw.split(b"FILE_SCHEMA", 1)
        if header.index(b"FILE_NAME") < header.index(b"FILE_DESCRIPTION"):
            prefix, records = header.split(b"FILE_NAME", 1)
            name, description = records.split(b"FILE_DESCRIPTION", 1)
            path.write_bytes(prefix + b"FILE_DESCRIPTION" + description + b"FILE_NAME" + name + b"FILE_SCHEMA" + data)
    settings = Mesh3dSettings(upstream_lengths=.5, downstream_lengths=.5, lateral_lengths=.5, vertical_lengths=.5,
        body_size_mm=150.0, farfield_size_mm=600.0, curvature_points=8, distance_sampling=5,
        max_nodes=10000, max_cells=40000, max_seconds=120 if os.name == "nt" else 30)
    for key, value in asdict(settings).items():
        if key in frame.settings:
            frame.settings[key].set(str(value))
    # Release the previous dimension's Tk objects on the owner thread before
    # a real native worker starts. Windows also stages and verifies its runtime.
    import gc
    import time
    gc.collect()
    frame.start()
    deadline = time.monotonic() + settings.max_seconds + (90 if os.name == "nt" else 20)
    while frame.process is not None and time.monotonic() < deadline:
        root.update()
        time.sleep(.02)
    assert frame.process is None, frame.message.get()
    if os.name == "nt":
        assert frame.directory.parent == tmp_path
        assert (frame.directory / "mesh_receipt.json").is_file(), frame.message.get()
        assert frame.latest_result and frame.latest_result["eligible_for_run"], frame.message.get()
        assert float(frame.bar["value"]) == 100
        assert (frame.directory / "outputs" / "events.jsonl").is_file()
        log = frame.console.get("1.0", "end")
        assert "Meshing" in log and "nodes" in log and "elements" in log, log[-900:]
    else:
        log = (frame.directory / "mesher.log").read_text()
        assert "Info" in log and "Meshing" in log and "nodes" in log and "elements" in log
        assert "completed" in frame.message.get()
    assert ui.run3d_frame.mesh.get() == "previous.su2"
    assert frame.drafts.path.is_file()

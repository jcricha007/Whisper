"""Runner integration with real subprocesses and explicitly synthetic exports."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from whisper import salome_run
from whisper.salome_job import SalomeSettings, inspect_job
from whisper.salome_run import SalomeRuntime, SalomeTask, log_tail, supervisor_command


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "Engineer's test & geometry.step"
    path.write_text("ISO-10303-21;\nHEADER;\nENDSEC;\nEND-ISO-10303-21;\n")
    return path


def fake_launcher(tmp_path, monkeypatch, mode):
    """Use a real process; this is runner evidence, never native mesh evidence."""
    script = tmp_path / "synthetic launcher.py"
    script.write_text('''
from pathlib import Path
import hashlib, json, sys, time
root = Path.cwd()
mode = sys.argv[1]
(root / "launcher.log").write_text("Synthetic subprocess started\\n")
if mode == "cancel":
    while not (root / "cancel.request").exists():
        time.sleep(.02)
    (root / "supervisor-result.json").write_text(json.dumps(dict(status="cancelled", reason="Cancelled by user.")))
    sys.exit(1)
if mode in ("complete", "tamper"):
    request = json.loads((root / "request.json").read_text())
    files = {}
    for name in ("mesh.med", "mesh.unv"):
        (root / name).write_bytes(b"synthetic integration test only")
        files[name] = hashlib.sha256((root / name).read_bytes()).hexdigest()
    result = dict(status="completed", job_id=request["job_id"],
                  request_sha256=hashlib.sha256((root / "request.json").read_bytes()).hexdigest(),
                  coordinate_units="m", nodes=4, cells=1,
                  boundary_faces=dict(aircraft=2, farfield=2), files=files)
    (root / "result.json").write_text(json.dumps(result))
    if mode == "tamper":
        (root / "mesh.med").write_bytes(b"changed")
(root / "supervisor-result.json").write_text(json.dumps(dict(status="completed", reason="Launcher finished.")))
''', encoding="utf-8")
    monkeypatch.setattr(salome_run, "supervisor_command", lambda *args: [sys.executable, str(script), mode])


def task_for(source, tmp_path):
    return SalomeTask(source, tmp_path / "job with spaces & apostrophe's", SalomeSettings(),
                      SalomeRuntime("/installed/salome", mode="wsl"))


@pytest.mark.parametrize("mode,code", [("complete", 0), ("missing", 1), ("tamper", 1)])
def test_subprocess_result_requires_verified_exports(source, tmp_path, monkeypatch, mode, code):
    fake_launcher(tmp_path, monkeypatch, mode)
    task = task_for(source, tmp_path)
    task.start()
    assert task.wait(15) == code
    assert "Synthetic subprocess started" in log_tail(task.directory)
    if code == 0:
        assert task.result["status"] == "exports_verified"
        assert task.result["eligible_for_run"] is False
    else:
        assert "SALOME job stopped" in task.message


def test_cancel_waits_for_subprocess_and_preserves_capture(source, tmp_path, monkeypatch):
    fake_launcher(tmp_path, monkeypatch, "cancel")
    task = task_for(source, tmp_path)
    task.start()
    deadline = time.monotonic() + 10
    while not (task.directory / "launcher.log").exists() and time.monotonic() < deadline:
        time.sleep(.02)
    assert task.poll() is None
    task.terminate()
    assert task.wait(10) == 1
    assert "Cancelled" in task.message
    assert inspect_job(task.directory)["status"] == "prepared"


def test_cancel_before_launch(source, tmp_path, monkeypatch):
    monkeypatch.setattr(salome_run, "supervisor_command", lambda *args: pytest.fail("must not launch"))
    task = task_for(source, tmp_path)
    task.terminate()
    task.start()
    assert task.wait(10) == 1
    assert "Cancelled before" in task.message


def test_existing_job_not_reused(source, tmp_path, monkeypatch):
    fake_launcher(tmp_path, monkeypatch, "complete")
    task = task_for(source, tmp_path)
    task.start(); assert task.wait(10) == 0
    before = (task.directory / "result.json").read_bytes()
    repeat = task_for(source, tmp_path)
    repeat.start(); assert repeat.wait(10) == 1
    assert (task.directory / "result.json").read_bytes() == before


def test_wsl_argv_preserves_spaces_without_shell(tmp_path, monkeypatch):
    calls = []
    def convert(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0, "/mnt/c/Engineer's folder & test\n", "")
    monkeypatch.setattr(subprocess, "run", convert)
    runtime = SalomeRuntime("~/SALOME/salome", distribution="Ubuntu-24.04", mode="wsl")
    command = supervisor_command(tmp_path, runtime)
    assert calls[0][0][-1] == str(tmp_path)
    assert not calls[0][1].get("shell")
    assert command[-1] == "/mnt/c/Engineer's folder & test/salome_supervisor.py"
    assert command[:4] == ["wsl.exe", "--distribution", "Ubuntu-24.04", "--exec"]


def test_wsl_access_failure_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 1, "", "Access is denied"))
    with pytest.raises(RuntimeError, match="Access is denied"):
        supervisor_command(tmp_path, SalomeRuntime("/salome", mode="wsl"))


@pytest.mark.parametrize("changes", [dict(timeout_minutes=0), dict(timeout_minutes=float("nan")),
                                      dict(mode="shell"), dict(launcher=""), dict(distribution="--bad")])
def test_invalid_runtime(changes):
    with pytest.raises(ValueError):
        SalomeRuntime(**{**dict(launcher="/salome", mode="wsl"), **changes}).validate()


def test_log_tail_is_bounded(tmp_path):
    for name in ("launcher.log", "mesher.log", "supervisor.log"):
        (tmp_path / name).write_bytes(b"x" * 100000 + b"END")
    tail = log_tail(tmp_path)
    assert len(tail) < 24200
    assert tail.count("END") == 3


def test_host_cancel_routes_to_salome_handle(source, tmp_path):
    from types import SimpleNamespace
    from whisper.workbench.cfd_ui import CfdUI
    task = task_for(source, tmp_path)
    messages = []
    host = SimpleNamespace(run_process=task, status=SimpleNamespace(set=messages.append))
    CfdUI._cancel_su2_run(host)
    assert task._cancel.is_set()
    assert messages == ["Stopping SALOME meshing."]


@pytest.mark.skipif(os.name != "posix", reason="Real POSIX process-group supervision requires Linux/macOS")
@pytest.mark.parametrize("mode", ["timeout", "cancel", "heartbeat", "success"])
def test_posix_supervisor_shutdown(tmp_path, mode):
    from whisper.salome_supervisor import supervise
    (tmp_path / "heartbeat").touch()
    if mode == "cancel":
        (tmp_path / "cancel.request").touch()
    if mode == "heartbeat":
        os.utime(tmp_path / "heartbeat", (0, 0))
    script = "print('finished', flush=True)" if mode == "success" else "import time; time.sleep(60)"
    code = supervise(tmp_path, [sys.executable, "-c", script], .3 if mode == "timeout" else 5)
    assert code == (0 if mode == "success" else 1)
    receipt = json.loads((tmp_path / "supervisor-result.json").read_text())
    assert receipt["status"] == dict(timeout="timed_out", cancel="cancelled", heartbeat="failed", success="completed")[mode]


@pytest.mark.skipif(os.name != "posix", reason="Real descendant cleanup requires POSIX process groups")
def test_posix_descendant_stopped_when_launcher_exits(tmp_path):
    from whisper.salome_supervisor import supervise
    (tmp_path / "heartbeat").touch()
    child = "import time; from pathlib import Path; time.sleep(3); Path('orphan.txt').write_text('alive')"
    parent = f"import subprocess, sys; subprocess.Popen([sys.executable, '-c', {child!r}])"
    assert supervise(tmp_path, [sys.executable, "-c", parent], 5) == 0
    time.sleep(3.1)
    assert not (tmp_path / "orphan.txt").exists()

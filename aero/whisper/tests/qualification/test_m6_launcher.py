"""Windows handoff, environment isolation and an offline review without WSL."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from whisper.qualification import m6_matrix
from whisper.qualification.capture import digest, seal

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/run_m6_recovery.py"


@pytest.fixture
def launcher():
    spec = importlib.util.spec_from_file_location("m6_launch", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def options(root):
    return argparse.Namespace(distribution="Ubuntu-24.04", workspace=root, name="check",
                              setup=True, profile="auto", meshes=4, operations=11)


def test_dispatch_preserves_paths_and_native_exit_status(tmp_path, monkeypatch, launcher):
    calls = []
    mapped = ["/mnt/c/WHISPER CFD/run_m6_recovery.py", "/mnt/c/recovery (2)"]

    def record(cmd, **kw):
        calls.append(cmd)
        assert not kw.get("shell")
        if len(calls) < 3:
            return SimpleNamespace(returncode=0, stdout=(mapped[len(calls)-1] + "\n").encode())
        return SimpleNamespace(returncode=2)

    monkeypatch.setattr(subprocess, "run", record)
    assert launcher.windows(options(tmp_path / "recovery (2)")) == 2
    prefix = ["wsl.exe", "--distribution", "Ubuntu-24.04", "--exec"]
    assert calls[0] == [*prefix, "wslpath", "-a", "-u", str(SCRIPT)]
    assert calls[-1] == [*prefix, "python3", "-I", *mapped, "--name", "check",
                         "--meshes", "4", "--operations", "11", "--profile", "auto", "--setup"]


def test_denied_wsl_never_reaches_setup(tmp_path, monkeypatch, launcher):
    commands = []

    def denied(cmd, **kw):
        commands.append(cmd)
        return SimpleNamespace(returncode=1, stdout="Wsl/E_ACCESSDENIED".encode("utf-16-le"), stderr=b"")

    monkeypatch.setattr(subprocess, "run", denied)
    with pytest.raises(ValueError, match="Wsl/E_ACCESSDENIED"):
        launcher.windows(options(tmp_path))
    assert len(commands) == 1 and not list(tmp_path.iterdir())


@pytest.mark.parametrize("args", [["--meshes", "5"], ["--name", "../prior"], ["--operations", "2"],
                                  ["--profile", "auto", "--operations", "12"]])
def test_invalid_options_do_not_start_wsl(tmp_path, args, monkeypatch, launcher):
    (tmp_path / "definition").mkdir()
    (tmp_path / "definition/receipt.json").write_text("{}")
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("unexpected process"))
    with pytest.raises(SystemExit) as error:
        launcher.main([str(tmp_path), *args])
    assert error.value.code == 2


def test_no_install_without_setup_and_no_silent_upgrade(tmp_path, monkeypatch, launcher):
    package, base = tmp_path / "package", tmp_path / "work"
    (package / "src/whisper").mkdir(parents=True)
    for name in ("README.md", "pyproject.toml", "src/whisper/m.py"):
        (package / name).write_text("fixture")
    with pytest.raises(ValueError, match="--setup"):
        launcher.environment(base, package, False)
    assert not base.exists()
    python = base / "venv/bin/python"
    commands = []

    def install(cmd, **kw):
        commands.append(cmd)
        assert kw["check"] is True
        if "venv" in cmd:
            python.parent.mkdir(parents=True)
            python.touch()

    monkeypatch.setattr(subprocess, "run", install)
    assert launcher.environment(base, package, True) == python
    assert launcher.environment(base, package, True) == python and len(commands) == 2
    assert "gmsh==4.15.2" in commands[-1]
    (package / "src/whisper/m.py").write_text("changed")
    with pytest.raises(ValueError, match="source changed"):
        launcher.environment(base, package, True)
    assert len(commands) == 2


def test_pending_review_returns_distinct_reports(tmp_path, monkeypatch, launcher):
    source, base, old = tmp_path / "in", tmp_path / "linux", tmp_path / "old"
    old.mkdir()
    base.mkdir()
    (base / "source.sha256").write_text("1" * 64)
    asset = old / "geometry.stp"
    asset.write_bytes(b"test bytes")
    recovery = m6_matrix.recovery
    monkeypatch.setattr(recovery, "_assets", lambda: [("wing.stp", asset.name, digest(asset))])
    seal(old, recovery.KIND)
    recovery.prepare(old, source)
    args = options(source)
    args.meshes = args.operations = 0
    for _ in range(2):
        assert launcher.execute(args, base) == 0
    reports = list(source.glob("check-*.json"))
    assert len(reports) == 2
    for path in reports:
        assert path.read_bytes() == (base / path.name).read_bytes()
        report = json.loads(path.read_bytes())
        assert report["status"] == "pending" and len(report["pending"]) == 4
        assert report["study"] is None and report["numerical_qualification"] == "blocked"
    assert not (base / "work/meshes").exists()
    assert all("diagnostics" not in row for row in report["trials"].values())


def test_blocked_review_exports_diagnostics_without_new_work(tmp_path, monkeypatch, launcher, capsys):
    source, base = tmp_path / "windows", tmp_path / "linux"
    source.mkdir()
    base.mkdir()
    fixture = SCRIPT.parents[1] / "validation/m6_recovery/level5-screening.json"
    screened = json.loads(fixture.read_bytes())
    (base / "source.sha256").write_text(screened["source_sha256"])
    args = options(source)
    args.setup = False
    args.meshes = args.operations = 0
    args.profile = None
    seen = []

    def diagnose(path, pin):
        assert path.parent == base / "work/meshes"
        row = screened["trials"][path.name]
        assert pin == row["receipt_sha256"]
        seen.append(path.name)
        overrides = []
        if "no_mesh_overrides" in row["failed_checks"]:
            overrides = [{"member": "0/polyMesh/points", "identical_to_constant": False}]
        return dict(extended_check_messages=["***fixture check"], overrides=overrides)

    def run(work, *, meshes, profile, operations, progress):
        assert meshes == operations == 0 and profile is None
        return json.loads(fixture.read_bytes())

    monkeypatch.setattr(m6_matrix, "stage", lambda *_: None)
    monkeypatch.setattr(m6_matrix, "run", run)
    monkeypatch.setattr(launcher, "_diagnose", diagnose)
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("unexpected process"))
    assert launcher.execute(args, base) == 2
    assert seen == list(screened["trials"])
    path, = source.glob("check-*.json")
    assert path.read_bytes() == (base / path.name).read_bytes()
    report = json.loads(path.read_bytes())
    for key, row in report["trials"].items():
        assert row.pop("diagnostics")["extended_check_messages"] == ["***fixture check"]
        assert row == screened["trials"][key]
    assert report["selected"] is report["study"] is None
    output = capsys.readouterr().out
    assert "0.00% over 96%-99% semispan" in output
    assert "compact20 blocked minimum ten-layer coverage unavailable" in output
    assert "0/polyMesh/points comparison with constant: different" in output
    assert "No flow solve started." in output


@pytest.mark.parametrize("when", ["before", "during"])
def test_diagnostics_refuse_detached_receipt(tmp_path, monkeypatch, launcher, when):
    from whisper.qualification import wing_recovery

    receipt = tmp_path / "receipt.json"
    receipt.write_bytes(b"reviewed")
    pin = digest(receipt)

    def summarize(path):
        assert when == "during"
        receipt.write_bytes(b"other")
        return {"source_receipt_sha256": pin}

    monkeypatch.setattr(wing_recovery, "summarize", summarize)
    if when == "before":
        receipt.write_bytes(b"other")
    with pytest.raises(ValueError, match="receipt changed"):
        launcher._diagnose(tmp_path, pin)


def test_live_blocked_mesh_replays_final_checks_and_layer_losses(launcher):
    if not os.environ.get("WHISPER_M6_MESH"):
        pytest.skip("Set WHISPER_M6_MESH to the retained level 4 displacement mesh.")
    source = Path(os.environ["WHISPER_M6_MESH"])
    details = launcher._diagnose(source, digest(source / "receipt.json"))
    assert len(details["extended_check_messages"]) == 3
    assert details["overrides"] == [] and details["evidence_errors"] == {}
    assert details["census"]["unsupported"] == 51
    assert details["census"]["measured_layers"]["0"] == 5786
    assert details["extrusion"] == {"final_extruded": 3912, "available": 9723}
    assert details["layer_history"]["passes"][-1]["added"] == 17410
    json.dumps(details, allow_nan=False)

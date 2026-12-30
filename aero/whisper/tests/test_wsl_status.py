"""Separate WSL access errors from a bad engine or low memory."""
import io
from pathlib import Path
import subprocess
import pytest

from whisper.slipstream import runtime
from whisper.slipstream.client import Session
from whisper.slipstream.models import FoamRuntime, SlipstreamConfig
from whisper.slipstream.wsl_status import wsl_problem


WSL = FoamRuntime(mode="wsl", root="/opt/OpenFOAM/OpenFOAM-v2612")
DENIED = "Access is denied.\r\nError code: Wsl/E_ACCESSDENIED\r\n"


@pytest.mark.parametrize("encoding", ["utf-16-le", "utf-8"])
@pytest.mark.parametrize("stderr", [True, False])
def test_session_denial_is_readable_and_does_not_report_missing_foam(monkeypatch, encoding, stderr):
    raw = DENIED.encode(encoding)
    streams = (b"", raw) if stderr else (raw, b"")
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, *streams))
    for call in (lambda: runtime.probe(WSL), lambda: runtime.linux_path(WSL, Path.cwd())):
        with pytest.raises(ValueError, match="Wsl/E_ACCESSDENIED") as caught:
            call()
        assert "Ubuntu" in str(caught.value) and "\0" not in str(caught.value)


def test_missing_distro_and_unrelated_permission_failure(monkeypatch):
    assert "list --verbose" in wsl_problem("Ubuntu", b"Wsl/Service/WSL_E_DISTRO_NOT_FOUND")
    assert wsl_problem("Ubuntu", b"bash: permission denied") is None
    monkeypatch.setattr(subprocess, "run",
                        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 71, b"", b"invalid root"))
    with pytest.raises(ValueError, match="Require OpenCFD"):
        runtime.probe(WSL)


def test_failed_engine_launch_keeps_raw_log_private(tmp_path, monkeypatch):
    class Ended:
        stdin = io.BytesIO()

        def poll(self):
            return 1

    def exited(cmd, **kwargs):
        kwargs["stdout"].write((DENIED + "private-output").encode("utf-16-le"))
        return Ended()

    monkeypatch.setattr(subprocess, "Popen", exited)
    session = Session(SlipstreamConfig(runtime=WSL, workspace="/tmp/test"))
    with pytest.raises(ValueError, match="Wsl/E_ACCESSDENIED") as caught:
        session.start(tmp_path / "launch.log", open_browser=False)
    assert session.stream.closed and "private-output" not in str(caught.value)


def test_valid_path_and_runtime_preserve_tool_identities(monkeypatch):
    def success(cmd, **kwargs):
        if "wslpath" in cmd:
            return subprocess.CompletedProcess(cmd, 0, b"/mnt/c/wing\n", b"")
        body = ["VERSION=v2612", "www.openfoam.com"]
        body.extend("a" * 64 + f"  /lib/{i}" for i in range(len(runtime.TOOLS) + 5))
        return subprocess.CompletedProcess(cmd, 0, "\n".join(body).encode(), b"ok\n")

    monkeypatch.setattr(subprocess, "run", success)
    assert runtime.linux_path(WSL, Path.cwd()) == "/mnt/c/wing"
    result = runtime.probe(WSL)
    assert result["execution_enabled"] and result["probe_stderr"] == "ok\n"
    assert len(result["identities"]) == len(runtime.TOOLS) + 5


def test_v2606_configuration_is_readable_but_cannot_launch(monkeypatch):
    old = WSL.model_copy(update={"version": "2606"})
    monkeypatch.setattr(subprocess, "run", lambda *_a, **_kw: pytest.fail("legacy runtime launched"))
    with pytest.raises(ValueError, match="Historical"):
        runtime.probe(old)

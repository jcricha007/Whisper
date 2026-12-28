"""Standalone POSIX supervisor, also used inside WSL. No SALOME imports.

Only the process group started here is stopped. A heartbeat keeps the native
job bounded if the Windows application or its WSL connection disappears.
"""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

LOG_LIMIT = 128 * 1024 * 1024


def stop_group(process):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            break
        if sig == signal.SIGTERM:
            time.sleep(1)
    process.wait(timeout=10)


def supervise(root, command, timeout, heartbeat_seconds=20):
    root = Path(root)
    process = None
    status, reason, code = "failed", "Supervisor did not complete.", None
    started = time.monotonic()
    try:
        if os.name != "posix":
            raise RuntimeError("SALOME supervision requires Linux/macOS or WSL.")
        with (root / "launcher.log").open("xb", buffering=0) as log:
            process = subprocess.Popen(command, cwd=root, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            while True:
                if (root / "cancel.request").exists():
                    status, reason = "cancelled", "Cancelled by user."
                    break
                if time.monotonic() - started > timeout:
                    status, reason = "timed_out", "SALOME exceeded the configured time limit."
                    break
                if time.time() - (root / "heartbeat").stat().st_mtime > heartbeat_seconds:
                    reason = "Application heartbeat lost; owned SALOME job stopped."
                    break
                if any(p.exists() and p.stat().st_size > LOG_LIMIT
                       for p in (root / "launcher.log", root / "mesher.log")):
                    reason = "SALOME log exceeded the 128 MiB limit."
                    break
                code = process.poll()
                if code is not None:
                    status = "completed" if code == 0 else "failed"
                    reason = "Launcher finished." if code == 0 else f"SALOME launcher exited with status {code}."
                    break
                time.sleep(0.2)
    except Exception as exc:
        reason = str(exc)
    finally:
        # Clean up descendants even if the launcher returned before them.
        if process is not None:
            stop_group(process)
    receipt = dict(status=status, reason=reason, returncode=code,
                   seconds=time.monotonic() - started)
    temporary = root / "supervisor-result.tmp"
    temporary.write_text(json.dumps(receipt), encoding="utf-8")
    temporary.replace(root / "supervisor-result.json")
    return 0 if status == "completed" else 1


def main():
    root = Path(__file__).resolve().parent
    config = json.loads((root / "launcher.json").read_text(encoding="utf-8"))
    launcher = Path(config["launcher"]).expanduser()
    if not launcher.is_absolute() or not launcher.is_file():
        (root / "supervisor-result.json").write_text(json.dumps(dict(
            status="failed", reason=f"SALOME launcher not found: {launcher}", returncode=None)), encoding="utf-8")
        return 1
    return supervise(root, [str(launcher), "shell", "--", "python", "-u",
                            str(root / "mesh_job.py")], config["timeout_seconds"])


if __name__ == "__main__":
    sys.exit(main())

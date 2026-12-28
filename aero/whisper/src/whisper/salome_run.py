"""Asynchronous in-application SALOME execution and export verification."""
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

from .salome_job import inspect_job, prepare_job, read_record

DEFAULT_WSL_LAUNCHER = "~/opt/whisper-salome-9.16.0/SALOME-9.16.0-native-UB24.04-SRC/salome"


@dataclass(frozen=True)
class SalomeRuntime:
    launcher: str
    distribution: str = "Ubuntu-24.04"
    mode: str = "wsl" if os.name == "nt" else "native"
    timeout_minutes: float = 120

    def validate(self):
        if self.mode not in ("native", "wsl"):
            raise ValueError("Choose a native POSIX or WSL runtime.")
        if self.mode == "native" and os.name == "nt":
            raise ValueError("On Windows, select WSL and your SALOME Linux launcher.")
        if not self.launcher.strip() or "\n" in self.launcher or "\x00" in self.launcher:
            raise ValueError("Enter the path to the SALOME launcher.")
        if self.mode == "wsl" and (not self.distribution.strip() or self.distribution.startswith("-")):
            raise ValueError("Enter the WSL distribution containing SALOME.")
        if not math.isfinite(self.timeout_minutes) or not 0 < self.timeout_minutes <= 10080:
            raise ValueError("Time limit must be greater than zero and at most 10080 minutes.")


def hidden_options():
    return {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}


def supervisor_command(root, runtime):
    if runtime.mode == "native":
        return [sys.executable, "-u", str(root / "salome_supervisor.py")]
    prefix = ["wsl.exe", "--distribution", runtime.distribution, "--exec"]
    converted = subprocess.run(prefix + ["wslpath", "-a", "-u", str(root)],
                               capture_output=True, text=True, timeout=15, **hidden_options())
    if converted.returncode:
        raise RuntimeError("Cannot access the selected WSL distribution: " +
                           (converted.stderr or converted.stdout).strip())
    linux_root = converted.stdout.strip()
    if not linux_root.startswith("/") or "\n" in linux_root:
        raise ValueError("WSL did not return a valid job path.")
    return prefix + ["python3", "-u", linux_root + "/salome_supervisor.py"]


def log_tail(root, limit=24000):
    parts = []
    for name in ("supervisor.log", "launcher.log", "mesher.log"):
        try:
            with (Path(root) / name).open("rb") as stream:
                stream.seek(0, 2)
                stream.seek(max(0, stream.tell() - limit // 3))
                parts.append(name + "\n" + stream.read(limit // 3).decode("utf-8", errors="replace"))
        except FileNotFoundError:
            pass
    return "\n\n".join(parts)


class SalomeTask:
    """Popen-like ownership handle; no Tk objects cross into the worker thread."""
    def __init__(self, source, directory, settings, runtime):
        runtime.validate()
        self.directory = Path(directory).resolve()
        self.runtime = runtime
        self.returncode = None
        self.result = None
        self.message = "Capturing geometry and mesh settings."
        self._cancel = threading.Event()
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._run, args=(source, settings),
                                        name="whisper-salome-run", daemon=False)

    def start(self):
        self._thread.start()

    def poll(self):
        return self.returncode if self._done.is_set() else None

    def terminate(self):
        self._cancel.set()

    def wait(self, timeout=None):
        if not self._done.wait(timeout):
            raise subprocess.TimeoutExpired("SALOME", timeout)
        return self.returncode

    def _run(self, source, settings):
        process = None
        try:
            prepare_job(source, self.directory, settings)
            if self._cancel.is_set():
                raise RuntimeError("Cancelled before SALOME launch.")
            supervisor = Path(__file__).with_name("salome_supervisor.py").read_bytes()
            (self.directory / "salome_supervisor.py").write_bytes(supervisor)
            (self.directory / "launcher.json").write_text(json.dumps(dict(
                launcher=self.runtime.launcher, timeout_seconds=self.runtime.timeout_minutes * 60)), encoding="utf-8")
            command = supervisor_command(self.directory, self.runtime)
            (self.directory / "heartbeat").touch()
            if self._cancel.is_set():
                raise RuntimeError("Cancelled before SALOME launch.")
            self.message = "SALOME is meshing. Live output appears below."
            with (self.directory / "supervisor.log").open("xb") as log:
                process = subprocess.Popen(command, cwd=self.directory, stdout=log,
                                           stderr=subprocess.STDOUT, **hidden_options())
                deadline = time.monotonic() + self.runtime.timeout_minutes * 60 + 30
                stop_started = None
                while process.poll() is None:
                    (self.directory / "heartbeat").touch()
                    if self._cancel.is_set() or time.monotonic() > deadline:
                        (self.directory / "cancel.request").touch()
                        self.message = "Stopping the owned SALOME job."
                        stop_started = stop_started or time.monotonic()
                        if time.monotonic() - stop_started > 30:
                            raise RuntimeError("Supervisor did not acknowledge shutdown; heartbeat expired")
                    time.sleep(0.2)
            receipt_path = self.directory / "supervisor-result.json"
            if not receipt_path.exists():
                # A WSL client can exit while its Linux supervisor is still
                # alive. Allow the heartbeat watchdog to stop it before the
                # UI releases the shared operation slot.
                self.message = "SALOME connection ended; waiting for owned-job shutdown."
                disconnected = time.monotonic()
                while not receipt_path.exists() and time.monotonic() - disconnected < 25:
                    time.sleep(.2)
                if not receipt_path.exists():
                    raise RuntimeError("SALOME supervisor returned no receipt; inspect supervisor.log for launcher errors")
            receipt = read_record(receipt_path)
            if process.returncode != 0 or receipt.get("status") != "completed" or self._cancel.is_set():
                raise RuntimeError("Cancelled by user." if self._cancel.is_set() else receipt.get("reason", "SALOME failed."))
            self.message = "Checking captured inputs and MED / UNV export hashes."
            self.result = inspect_job(self.directory)
            if self.result["status"] != "exports_verified":
                raise RuntimeError(self.result.get("reason", "SALOME returned without completed mesh exports."))
            self.returncode = 0
            self.message = "Mesh exports verified. Review mesh quality before solver use."
        except Exception as exc:
            self.returncode = 1
            self.message = f"SALOME job stopped: {exc}. Evidence: {self.directory}"
        finally:
            try:
                if process is not None and process.poll() is None:
                    # Let the remote watchdog expire before releasing ownership.
                    try:
                        (self.directory / "cancel.request").touch()
                    except OSError:
                        pass
                    try:
                        process.wait(timeout=25)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=10)
            except Exception as exc:
                self.returncode = 1
                self.message += f" Cleanup could not be confirmed: {exc}"
            finally:
                # A disconnected WSL supervisor stops its own process group once
                # heartbeat updates cease. Never terminate unrelated sessions.
                self._done.set()

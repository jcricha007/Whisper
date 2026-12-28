"""Controlled, shell-free execution and artifact capture for external tools."""

from __future__ import annotations

import subprocess
import time
import math
import os
import signal
import threading
from dataclasses import dataclass
from pathlib import Path

from .models import ExecutionStatus


@dataclass(frozen=True, slots=True)
class ProcessOutcome:
    status: ExecutionStatus
    return_code: int | None
    elapsed_seconds: float
    timed_out: bool


def run_process(*, command: list[str], working_directory: Path, stdout_path: Path,
    stderr_path: Path, timeout_seconds: float, cancel: threading.Event | None = None) -> ProcessOutcome:
    """Run an argv vector without a shell and stream both output channels to disk."""
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")
    started = time.monotonic()
    with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
        process = subprocess.Popen(command, cwd=working_directory, stdout=stdout,
            stderr=stderr, shell=False, start_new_session=os.name != "nt",
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0)
        try:
            while True:
                if cancel is not None and cancel.is_set():
                    _stop_tree(process)
                    return_code = process.wait()
                    status, timed_out = ExecutionStatus.CANCELLED, False
                    break
                remaining = timeout_seconds - (time.monotonic() - started)
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(command, timeout_seconds)
                try:
                    return_code = process.wait(timeout=min(.1, remaining))
                    status = ExecutionStatus.COMPLETED if return_code == 0 else ExecutionStatus.FAILED
                    timed_out = False
                    break
                except subprocess.TimeoutExpired:
                    continue
        except subprocess.TimeoutExpired:
            _stop_tree(process)
            process.wait()
            return_code = process.returncode
            status = ExecutionStatus.TIMED_OUT
            timed_out = True
        except KeyboardInterrupt:
            _stop_tree(process)
            process.wait()
            raise
    return ProcessOutcome(status=status, return_code=return_code,
        elapsed_seconds=max(time.monotonic() - started, 0.000001), timed_out=timed_out)


def _stop_tree(process: subprocess.Popen) -> None:
    """Stop the process group owned by this execution, including solver children."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        if process.poll() is None:
            process.kill()
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass



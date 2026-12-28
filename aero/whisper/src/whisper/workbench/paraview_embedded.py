"""A persistent, local ParaView renderer isolated from Tk and solver processes."""
from __future__ import annotations

import json
import os
from pathlib import Path
import queue
import shutil
import subprocess
import tempfile
import threading

from .cfd_view import PARAVIEW_EXTENSIONS


def find_pvpython(configured: str = "") -> str:
    """Prefer pvpython alongside the explicitly selected ParaView installation."""
    configured = configured.strip().strip('"')
    if configured:
        path = Path(configured).expanduser()
        if path.name.lower() in {"pvpython", "pvpython.exe"} and path.is_file():
            return str(path.resolve())
        for name in ("pvpython.exe", "pvpython"):
            candidate = path.parent / name
            if candidate.is_file():
                return str(candidate.resolve())
        raise ValueError("This ParaView installation has no pvpython. Select a Python-enabled ParaView installation.")
    found = shutil.which("pvpython") or shutil.which("pvpython.exe")
    if found:
        return found
    raise ValueError("Select paraview or pvpython from a Python-enabled ParaView installation to use the embedded viewer.")


class ParaViewRenderer:
    """One owned renderer; requests are serialized by the UI, replies are queued."""

    def __init__(self, executable: str):
        self.events = queue.Queue()
        self.directory = Path(tempfile.mkdtemp(prefix="whisper-paraview-"))
        self.closed = False
        self.sequence = 0
        worker = Path(__file__).with_name("paraview_worker.py")
        try:
            self.log = (self.directory / "renderer.log").open("w", encoding="utf-8")
            self.process = subprocess.Popen(
                [executable, "--force-offscreen-rendering", str(worker), str(self.directory)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
                text=True, encoding="utf-8", errors="replace", bufsize=1,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
            )
        except BaseException:
            if hasattr(self, "log"):
                self.log.close()
            shutil.rmtree(self.directory, ignore_errors=True)
            raise
        self.reader_thread = threading.Thread(target=self._read, daemon=True)
        self.reader_thread.start()

    def _read(self):
        try:
            for line in self.process.stdout:
                if line.startswith("WHISPER_FRAME "):
                    try:
                        result = json.loads(line[len("WHISPER_FRAME "):])
                        if not isinstance(result, dict) or not ("error" in result or isinstance(result.get("id"), int)):
                            raise ValueError("Invalid renderer response")
                        self.events.put(result)
                    except ValueError:
                        self.events.put({"error": "Invalid response from ParaView renderer"})
            if not self.closed:
                self.events.put({"error": "ParaView renderer exited. Check that this installation supports offscreen rendering. "
                                 + (self.directory / "renderer.log").read_text(errors="replace")[-2000:]})
        except (OSError, ValueError) as exc:
            if not self.closed:
                self.events.put({"error": f"Unable to read ParaView response: {exc}"})
        finally:
            self.process.stdout.close()

    def submit(self, path: Path, **options) -> int:
        path = path.expanduser().resolve()
        if not path.is_file() or path.suffix.lower() not in PARAVIEW_EXTENSIONS:
            raise ValueError("Select an existing CFD field dataset")
        if self.closed or self.process.poll() is not None:
            raise ValueError("ParaView renderer is no longer running; reopen the result")
        self.sequence += 1
        request = dict(options, id=self.sequence, path=str(path))
        self.process.stdin.write(json.dumps(request, allow_nan=False) + "\n")
        self.process.stdin.flush()
        return self.sequence

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.process.poll() is None:
            self.process.terminate()
        def reap():
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            self.reader_thread.join(timeout=2)
            try:
                self.process.stdin.close()
            except OSError:
                pass  # Child may have exited before a buffered write was flushed.
            finally:
                self.log.close()
                shutil.rmtree(self.directory, ignore_errors=True)
        threading.Thread(target=reap, daemon=True).start()

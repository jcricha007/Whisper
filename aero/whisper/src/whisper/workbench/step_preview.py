"""Cancelable STEP display import outside Tk, with a bounded native lifetime."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace

from .step_preview_worker import MAX_TRIANGLES, identity


def read_preview(root, source):
    """Read only a bounded, finite display mesh matching the selected source."""
    root = Path(root)
    receipt = root/'result.json'
    if receipt.stat().st_size > 16384:
        raise ValueError('STEP preview result is too large.')
    result = json.loads(receipt.read_text(encoding='utf-8'))
    if result.get('error'):
        raise ValueError(result['error'])
    if result.get('units') != 'm' or result.get('source') != str(source) or result.get('identity') != identity(source):
        raise ValueError('STEP changed while loading. Link it again.')
    import numpy as np
    path = root/'preview.stl'
    count = result['triangle_count']
    if type(count) is not int or not 0 < count <= MAX_TRIANGLES or path.stat().st_size != 84 + 50*count:
        raise ValueError('Invalid STEP preview triangle count.')
    record = np.dtype([('normal', '<f4', (3,)), ('points', '<f4', (3, 3)), ('attribute', '<u2')])
    with path.open('rb') as stream:
        stream.seek(84)
        triangles = np.frombuffer(stream.read(50*count), dtype=record)['points'].copy()
    if not np.isfinite(triangles).all():
        raise ValueError('STEP preview contains nonfinite coordinates.')
    points = triangles.reshape(-1, 3)
    low, high = points.min(axis=0), points.max(axis=0)
    if not float((high-low).max()) > 0:
        raise ValueError('STEP preview has zero extent.')
    return dict(result, triangles=triangles,
                bounds_m=dict(minimum=low.tolist(), maximum=high.tolist()))


class StepPreviewTask:
    """No widget references cross threads; cancellation owns this child only."""
    def __init__(self, source, *, timeout=120):
        self.source = Path(source).resolve()
        self.cancelled = threading.Event()
        self.done = threading.Event()
        self.result = self.error = None
        self.timeout = timeout
        self.thread = threading.Thread(target=self._run, name='whisper-step-preview', daemon=False)
        self.thread.start()

    def cancel(self):
        self.cancelled.set()

    def _run(self):
        process = job = None
        try:
            with tempfile.TemporaryDirectory(prefix='whisper-preview-') as folder:
                root = Path(folder)
                command = [sys.executable, '-B', str(Path(__file__).with_name('step_preview_worker.py')),
                           str(self.source), str(root)]
                try:
                    if self.cancelled.is_set():
                        raise InterruptedError('STEP preview cancelled.')
                    if os.name == 'nt':
                        from oxcart_owned_process.windows_job import WindowsJob
                        from oxcart_owned_process.windows_process import SuspendedProcess, OwnedProcessStartError
                        job = WindowsJob(SimpleNamespace(cpu_seconds=120, memory_bytes=2*1024**3))
                        try:
                            process = SuspendedProcess(command, cwd=folder,
                                environment=dict(os.environ), job_handle=job.handle)
                        except OwnedProcessStartError as exc:
                            process = exc.process
                            raise
                        job.verify_launcher(process)
                        process.stdin.close()
                        process.resume()
                    else:
                        process = subprocess.Popen(command, cwd=folder, stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    started = time.monotonic()
                    while process.poll() is None or (job is not None and job.active_processes()):
                        if self.cancelled.wait(.05):
                            raise InterruptedError('STEP preview cancelled.')
                        if time.monotonic()-started > self.timeout:
                            raise TimeoutError('STEP preview timed out. Try linking a simpler STEP.')
                    if self.cancelled.is_set():
                        raise InterruptedError('STEP preview cancelled.')
                    if not (root/'result.json').is_file():
                        raise ValueError('STEP preview could not start. Check the WHISPER Gmsh runtime.')
                    self.result = read_preview(root, self.source)
                    if process.returncode:
                        self.result = None
                        raise ValueError('STEP preview process failed.')
                finally:
                    try:
                        if job is not None:
                            job.terminate()
                        elif process is not None and process.poll() is None:
                            process.kill()
                        if process is not None:
                            process.wait(timeout=5)
                    finally:
                        if job is not None:
                            job.close()
                            if process is not None:
                                process.close()
        except Exception as exc:
            self.error = str(exc)
        finally:
            self.done.set()

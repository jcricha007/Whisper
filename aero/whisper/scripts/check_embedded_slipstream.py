"""Windows desktop smoke test. Uses localhost fixtures; never starts a CFD solver.

Run from normal PowerShell with WHISPER's Python. --viewer-python can select a
separate Python containing the slipstream-view extra. A JSON report is retained
even when startup fails. No browser sandbox switches are changed.
"""
from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import http.server
import json
import os
from pathlib import Path
import queue
import sys
import threading
import time
import traceback
import tkinter as tk

SOURCE = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SOURCE))
os.environ['PYTHONPATH'] = str(SOURCE) + os.pathsep + os.environ.get('PYTHONPATH', '')

HTML = b'''<!doctype html><html><meta charset="utf-8"><style>
body{background:#141b24;color:white;font:20px sans-serif;margin:24px}
input,button{font:20px sans-serif;padding:8px}canvas{display:block;margin:20px}
</style><h1>WHISPER embedded viewer check</h1>
<p>Local test only. No CFD engine is running.</p>
<input id="text" placeholder="Keyboard input"><button id="button">Click test</button>
<canvas id="gl" width="64" height="64"></canvas><p id="size"></p>
<script>
const canvas=document.getElementById('gl');
const gl=canvas.getContext('webgl2')||canvas.getContext('webgl');
if(gl){gl.clearColor(0,0.7,0.7,1);gl.clear(gl.COLOR_BUFFER_BIT)}
function report(kind){fetch('/report',{method:'POST',body:JSON.stringify({kind,
width:innerWidth,height:innerHeight,dpr:devicePixelRatio,webgl:!!gl})});
document.getElementById('size').textContent=innerWidth+' x '+innerHeight;}
addEventListener('resize',()=>report('resize'));
document.getElementById('button').onclick=()=>report('click');
document.getElementById('text').oninput=()=>report('input');
report('loaded');</script></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--viewer-python', default=sys.executable)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    report = {'status': 'failed', 'checks': [], 'browser': [], 'messages': []}
    messages = queue.Queue()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.end_headers()
            self.wfile.write(HTML)

        def do_POST(self):
            length = min(int(self.headers.get('Content-Length', '0')), 4096)
            messages.put(json.loads(self.rfile.read(length)))
            self.send_response(204)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    root = None
    process = None
    errors = []
    try:
        from whisper.workbench.slipstream_viewer import EmbeddedSlipstream
        root = tk.Tk()
        root.title('WHISPER embedded viewer acceptance')
        root.geometry('1100x750')
        root.report_callback_exception = lambda *exc: errors.append(str(exc))
        viewer = EmbeddedSlipstream(root, notify=report['messages'].append,
                                    python=args.viewer_python)
        viewer.pack(fill='both', expand=True)
        root.update()
        viewer.open(f'http://127.0.0.1:{server.server_port}/')
        process = viewer.process

        def wait_for(predicate, timeout=20):
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                root.update()
                while not messages.empty():
                    report['browser'].append(messages.get_nowait())
                if predicate():
                    return
                if process.poll() is not None:
                    viewer.reader_thread.join(timeout=1)
                    viewer.poll()
                    raise RuntimeError(f'Renderer exited: {process.returncode}; {report["messages"]}')
                if errors:
                    raise RuntimeError(str(errors))
                time.sleep(.03)
            raise TimeoutError(f'Test timed out: {report["messages"]}')

        wait_for(lambda: viewer.loaded and any(m['kind'] == 'loaded' for m in report['browser']))
        report['checks'].append('page loaded')
        assert report['browser'][-1]['webgl'], 'WebGL context unavailable'
        report['checks'].append('WebGL context created')
        user = ctypes.WinDLL('user32', use_last_error=True)
        callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        user.EnumChildWindows.argtypes = [wintypes.HWND, callback_type, wintypes.LPARAM]
        user.GetParent.argtypes = [wintypes.HWND]
        user.GetParent.restype = wintypes.HWND
        user.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
        user.IsWindowVisible.argtypes = [wintypes.HWND]
        user.IsWindowVisible.restype = wintypes.BOOL
        children = []
        callback = callback_type(lambda hwnd, _: children.append(hwnd) or True)
        user.EnumChildWindows(viewer.winfo_id(), callback, 0)
        matching = [h for h in children if user.GetParent(h) == viewer.winfo_id()]
        if not matching:
            raise RuntimeError('No native child attached to the WHISPER viewport; '
                               f'parent={viewer.winfo_id()}, children={children}')
        child = matching[0]
        report['checks'].append('native child attached')
        for size in ('800x600', '1400x900'):
            report['browser'].clear()
            root.geometry(size)
            wait_for(lambda: bool(report['browser']))
            rect = wintypes.RECT()
            assert user.GetWindowRect(child, ctypes.byref(rect)), 'Cannot read child rectangle'
            actual = (rect.right - rect.left, rect.bottom - rect.top)
            expected = (viewer.winfo_width(), viewer.winfo_height())
            assert all(abs(a-b) <= 2 for a,b in zip(actual, expected)), f'Child {actual} does not fill viewport {expected}'
            report['checks'].append('filled viewport ' + size)
        viewer.pack_forget()
        wait_for(lambda: not user.IsWindowVisible(child))
        viewer.pack(fill='both', expand=True)
        wait_for(lambda: bool(user.IsWindowVisible(child)))
        report['checks'].append('hide/show')
        report['browser'].clear()
        viewer.reload()
        wait_for(lambda: viewer.loaded and any(m['kind'] == 'loaded' for m in report['browser']))
        report['checks'].append('reload without engine restart')
        report['status'] = 'passed'
    except Exception as exc:
        report['error'] = type(exc).__name__ + ': ' + str(exc)
        report['traceback'] = traceback.format_exc()
    finally:
        if process is not None and root is not None:
            viewer.stop()
            deadline = time.monotonic() + 12
            while process.poll() is None and time.monotonic() < deadline:
                root.update()
                time.sleep(.03)
        if root is not None:
            report['worker_events'] = viewer.diagnostics
            root.destroy()
        if process is not None:
            try:
                report['exit_code'] = process.wait(timeout=15)
                if report['exit_code'] == 0:
                    report['checks'].append('clean renderer exit')
                else:
                    report['status'] = 'failed'
            except Exception as exc:
                report['status'] = 'failed'
                report['cleanup_error'] = str(exc)
        server.shutdown()
        server.server_close()
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(json.dumps(report, indent=2), flush=True)
    return 0 if report['status'] == 'passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())

"""Tk viewport controlling an isolated embedded Chromium renderer."""
import importlib.util
import json
import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk


class EmbeddedSlipstream(tk.Frame):
    def __init__(self, parent, *, notify=lambda message: None, python=None):
        super().__init__(parent, background='#141b24', highlightthickness=0)
        self.notify, self.python = notify, python or sys.executable
        self.process = None
        self.events = queue.Queue()
        self.timer = None
        self.closed = False
        self.generation = 0
        self.diagnostics = []
        self.loaded = False
        self.bind('<Configure>', self.resize, add='+')
        self.bind('<Map>', lambda e: self.send(kind='visible', value=True), add='+')
        self.bind('<Unmap>', lambda e: self.send(kind='visible', value=False), add='+')
        self.bind('<Destroy>', self.destroyed, add='+')

    def open(self, url):
        from whisper.slipstream.webview_worker import local_origin
        local_origin(url)
        if os.name != 'nt':
            raise ValueError('Embedded Slipstream is currently supported on Windows. The CLI browser workflow remains available on Linux.')
        if self.python == sys.executable and importlib.util.find_spec('PySide6') is None:
            raise ValueError('Install the WHISPER desktop viewer extra: whisper-cfd[slipstream-view].')
        self.stop()
        self.update_idletasks()
        self.generation += 1
        generation = self.generation
        process = subprocess.Popen([self.python, '-m', 'whisper.slipstream.webview_worker'],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, encoding='utf-8', creationflags=subprocess.CREATE_NO_WINDOW)
        self.process = process
        self.deadline = time.monotonic() + 45
        self.ready = False
        self.loaded = False
        self.diagnostics.clear()
        self.send(url=url, parent=self.winfo_id(), width=self.winfo_width(), height=self.winfo_height())
        events = self.events
        def read():
            try:
                for line in process.stdout:
                    try: events.put((generation, json.loads(line)))
                    except ValueError: pass
            finally:
                process.stdout.close()
                events.put((generation, {'kind': 'exited'}))
        self.reader_thread = threading.Thread(target=read, daemon=True)
        self.reader_thread.start()
        self.timer = self.after(50, self.poll)

    def send(self, **command):
        if self.process is not None and self.process.poll() is None:
            try:
                self.process.stdin.write(json.dumps(command) + '\n')
                self.process.stdin.flush()
            except (OSError, ValueError):
                pass

    def resize(self, event):
        self.send(kind='resize', width=event.width, height=event.height)

    def reload(self):
        self.send(kind='reload')

    def poll(self):
        self.timer = None
        if self.closed or self.process is None: return
        while True:
            try: generation, event = self.events.get_nowait()
            except queue.Empty: break
            if generation != self.generation: continue
            self.diagnostics.append(event)
            del self.diagnostics[:-64]
            kind = event.get('kind')
            if kind == 'ready': self.ready = True
            elif kind == 'loaded':
                self.loaded = True
                self.notify('Slipstream is open inside Analyze.')
            elif kind in {'error', 'render_failed', 'load_failed', 'exited'}:
                if kind == 'error' and event.get('code') == 'desktop_access':
                    self.notify(event['message'])
                else:
                    self.notify('Embedded viewer stopped or could not load. Engine controls remain available; retry the viewer or stop the engine.')
                if kind in {'error', 'render_failed', 'exited'}:
                    self.stop()
                    return
        if not self.ready and time.monotonic() > self.deadline:
            self.notify('Embedded viewer startup timed out. Check the desktop viewer installation.')
            self.stop()
            return
        self.timer = self.after(100, self.poll)

    def stop(self):
        if self.timer is not None:
            self.after_cancel(self.timer)
            self.timer = None
        process, self.process = self.process, None
        self.generation += 1
        if process is None: return
        def close():
            try:
                if process.stdin:
                    try:
                        process.stdin.write('{"kind":"close"}\n'); process.stdin.flush(); process.stdin.close()
                    except (OSError, ValueError): pass
                try: process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    try: process.wait(timeout=5)
                    except subprocess.TimeoutExpired: process.kill(); process.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                pass
        threading.Thread(target=close, name='whisper-viewer-cleanup', daemon=False).start()

    def destroyed(self, event):
        if event.widget is self:
            self.closed = True
            self.stop()

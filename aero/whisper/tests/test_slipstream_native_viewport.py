"""Real HWND attachment regression, independent of the Chromium sandbox."""
import os
from pathlib import Path
import subprocess
import time
import tkinter as tk
import ctypes
from ctypes import wintypes as w
import pytest


def test_native_qt_window_is_a_clipped_child_and_exits(tmp_path):
    python = os.environ.get('WHISPER_VIEWER_TEST_PYTHON')
    if os.name != 'nt' or not python:
        pytest.skip('Set WHISPER_VIEWER_TEST_PYTHON to a Windows Qt interpreter')
    root = tk.Tk(); root.geometry('800x600')
    frame = tk.Frame(root); frame.pack(fill='both', expand=True); root.update()
    script = tmp_path/'child.py'
    script.write_text('''import sys
from PySide6.QtCore import QTimer,Qt
from PySide6.QtWidgets import QApplication,QWidget
from whisper.slipstream.windows_viewport import NativeViewport
app=QApplication([sys.executable]);view=QWidget()
view.setWindowFlags(Qt.WindowType.FramelessWindowHint);view.show()
attachment=NativeViewport(int(sys.argv[1]),int(view.winId()))
attachment.attach();attachment.resize(800,600)
def reset_surface():
    view.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.Tool)
    view.show()
    attachment.child=int(view.winId())
    if not attachment.is_attached():attachment.attach()
    attachment.resize(800,600)
    assert attachment.is_attached()
    print('surface reattached',flush=True)
QTimer.singleShot(100,reset_surface)
QTimer.singleShot(1500,app.quit);app.exec()
from shiboken6 import delete,isValid
if isValid(view):delete(view)
''',encoding='utf-8')
    env=dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]/'src'))
    process = subprocess.Popen([python,str(script),str(frame.winfo_id())],env=env,
        stdout=subprocess.PIPE,stderr=subprocess.PIPE,creationflags=subprocess.CREATE_NO_WINDOW)
    user=ctypes.WinDLL('user32',use_last_error=True)
    callback_type=ctypes.WINFUNCTYPE(w.BOOL,w.HWND,w.LPARAM)
    user.EnumChildWindows.argtypes=[w.HWND,callback_type,w.LPARAM]
    user.GetWindowLongPtrW.argtypes=[w.HWND,ctypes.c_int];user.GetWindowLongPtrW.restype=ctypes.c_ssize_t
    user.GetWindowRect.argtypes=[w.HWND,ctypes.POINTER(w.RECT)]
    children=[];callback=callback_type(lambda hwnd,_:children.append(hwnd) or True)
    deadline=time.monotonic()+10
    try:
        while not children and process.poll() is None and time.monotonic()<deadline:
            root.update();user.EnumChildWindows(frame.winfo_id(),callback,0);time.sleep(.03)
        assert children,'Qt window is owned/toplevel instead of a native child'
        style=user.GetWindowLongPtrW(children[0],-16)
        assert style & 0x40000000 and not style & 0x80000000
        rect=w.RECT();assert user.GetWindowRect(children[0],ctypes.byref(rect))
        assert (rect.right-rect.left,rect.bottom-rect.top)==(800,600)
        while process.poll() is None and time.monotonic()<deadline:root.update();time.sleep(.03)
        assert process.poll()==0, 'Qt child did not exit cleanly'
        assert b'surface reattached' in process.stdout.read()
    finally:
        if process.poll() is None:process.kill()
        process.communicate(timeout=5);root.destroy()

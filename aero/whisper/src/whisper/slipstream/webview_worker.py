"""Isolated Qt WebEngine child hosted by a native WHISPER viewport.

The authenticated URL travels over stdin, never the process command line.
Closing the controlling pipe also closes the browser process.
"""
from __future__ import annotations

import json
import queue
import sys
import threading
from urllib.parse import urlsplit


class DesktopAccessError(RuntimeError):
    """The Windows host cannot provide Chromium's isolated desktop."""


def check_desktop_access():
    """Fail readably before Chromium CHECKs a denied CreateDesktopW call.

    Create and close a temporary desktop without switching to it or changing
    existing permissions. Restricted automation hosts can deny this operation.
    Chromium's sandbox is never disabled as a fallback.
    """
    import ctypes
    import os
    import uuid
    from ctypes import wintypes
    if os.name != 'nt':
        return
    user = ctypes.WinDLL('user32', use_last_error=True)
    user.CreateDesktopW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR,
        ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p]
    user.CreateDesktopW.restype = wintypes.HANDLE
    user.CloseDesktop.argtypes = [wintypes.HANDLE]
    user.CloseDesktop.restype = wintypes.BOOL
    desktop = user.CreateDesktopW('whisper-view-check-' + uuid.uuid4().hex,
                                  None, None, 0, 0xE0003, None)
    if not desktop:
        error = ctypes.get_last_error()
        raise DesktopAccessError(
            f'Windows denied the browser sandbox desktop (error {error}). '
            'Launch SKYFALL from a normal desktop PowerShell session, outside '
            'the restricted automation environment. Engine controls remain available.')
    if not user.CloseDesktop(desktop):
        raise DesktopAccessError('Windows could not close the browser desktop check.')


def local_origin(url):
    value = urlsplit(url)
    if (value.scheme != 'http' or value.hostname != '127.0.0.1' or value.username
            or value.password or value.port is None):
        raise ValueError('The embedded viewer accepts only the configured local engine.')
    return value.scheme, value.hostname, value.port


def main():
    request = json.loads(sys.stdin.readline())
    origin = local_origin(request['url'])
    parent_id = int(request['parent'])
    if parent_id <= 0:
        raise ValueError('Missing native viewport.')
    check_desktop_access()
    from PySide6.QtCore import QTimer, QUrl, Qt
    from PySide6.QtWidgets import QApplication, QFileDialog, QWidget, QVBoxLayout
    from PySide6.QtWebEngineCore import QWebEnginePage, QWebEngineProfile, QWebEngineUrlRequestInterceptor
    from PySide6.QtWebEngineWidgets import QWebEngineView

    app = QApplication([sys.executable])
    app.setApplicationName('WHISPER OpenFOAM viewer')
    app.setQuitOnLastWindowClosed(True)
    profile = QWebEngineProfile(app)  # Off-the-record: session cookies stay in this worker.

    class Boundary(QWebEngineUrlRequestInterceptor):
        def interceptRequest(self, info):
            url = info.requestUrl().toString()
            if urlsplit(url).scheme in {'data', 'blob', 'about'}:
                return
            try:
                allowed = local_origin(url) == origin
            except ValueError:
                allowed = False
            info.block(not allowed)

    boundary = Boundary(profile)
    profile.setUrlRequestInterceptor(boundary)
    host = QWidget()
    host.setWindowFlags(Qt.WindowType.FramelessWindowHint)
    layout = QVBoxLayout(host)
    layout.setContentsMargins(0, 0, 0, 0)
    view = QWebEngineView(host)
    layout.addWidget(view)
    page = QWebEnginePage(profile, view)
    view.setPage(page)
    host.winId()
    # A QWidget remains a top-level widget even when its QWindow gets a foreign
    # parent. On Windows that can leave WS_POPUP set: GetParent reports an owner
    # but EnumChildWindows finds no child and the pane does not clip correctly.
    # Attach the final, shown HWND explicitly as WS_CHILD instead.
    from .windows_viewport import NativeViewport
    attachment = NativeViewport(parent_id, int(host.winId()))
    dimensions = [int(request['width']), int(request['height'])]

    def emit(kind, **values):
        print(json.dumps(dict(kind=kind, **values)), flush=True)

    def guarded(callback):
        def invoke(*args):
            if not attachment.user.IsWindow(parent_id):
                app.quit()
                return
            try:
                callback(*args)
            except Exception as exc:
                emit('error', error_type=type(exc).__name__, stage=callback.__name__,
                     message='Embedded viewport operation failed.')
                app.exit(1)
        return invoke

    def ensure_attachment():
        # Qt Quick/WebEngine can recreate the top-level HWND when its surface
        # initializes. Never keep using the pre-load HWND after that happens.
        attachment.child = int(host.winId())
        if not attachment.is_attached():
            attachment.attach()
            attachment.resize(*dimensions)
            emit('attached', **attachment.describe())

    def resize(width, height):
        dimensions[:] = [int(width), int(height)]
        ratio = max(1., host.devicePixelRatioF())
        host.resize(max(1, round(int(width) / ratio)), max(1, round(int(height) / ratio)))
        ensure_attachment()
        attachment.resize(*dimensions)

    def loaded(ok):
        ensure_attachment()
        emit('loaded' if ok else 'load_failed', **attachment.describe())

    def download(item):
        from pathlib import Path
        target, _ = QFileDialog.getSaveFileName(view, 'Save Slipstream export', Path(item.downloadFileName()).name)
        if not target:
            item.cancel()
            return
        path = Path(target)
        item.setDownloadDirectory(str(path.parent))
        item.setDownloadFileName(path.name)
        item.accept()

    profile.downloadRequested.connect(download)
    page.loadFinished.connect(guarded(loaded))
    page.renderProcessTerminated.connect(lambda *args: emit('render_failed'))
    host.show()
    ensure_attachment()
    resize(request['width'], request['height'])
    view.load(QUrl(request['url']))
    emit('ready', **attachment.describe())
    commands = queue.Queue()

    def reader():
        try:
            for line in sys.stdin:
                commands.put(json.loads(line))
        finally:
            commands.put({'kind': 'close'})

    threading.Thread(target=reader, daemon=True).start()

    def poll():
        ensure_attachment()
        while True:
            try:
                command = commands.get_nowait()
            except queue.Empty:
                return
            kind = command.get('kind')
            if kind == 'close':
                host.close()
                app.quit()
                return
            if kind == 'resize':
                resize(command['width'], command['height'])
            elif kind == 'visible':
                host.setVisible(bool(command['value']))
                if command['value']:
                    ensure_attachment()
            elif kind == 'reload':
                view.reload()

    timer = QTimer()
    timer.timeout.connect(guarded(poll))
    timer.start(40)
    result = app.exec()
    timer.stop()
    # The event loop has stopped: delete synchronously, child page before its
    # profile. Creating a replacement page here would start a second profile.
    from shiboken6 import delete, isValid
    if isValid(host):
        delete(host)
    if isValid(profile):
        delete(profile)
    return result


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except DesktopAccessError as exc:
        print(json.dumps({'kind': 'error', 'code': 'desktop_access', 'message': str(exc)}), flush=True)
        raise SystemExit(2)
    except Exception as exc:
        # Do not echo requests or authenticated URLs in launch errors.
        import traceback
        frames = [{'function': f.name, 'line': f.lineno} for f in traceback.extract_tb(exc.__traceback__)]
        print(json.dumps({'kind': 'error', 'error_type': type(exc).__name__, 'frames': frames,
                          'message': 'Embedded viewer could not complete startup or shutdown.'}), flush=True)
        raise SystemExit(1)

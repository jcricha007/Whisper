"""Embedded browser boundary and asynchronous engine lifecycle regressions."""
import threading
import time
from types import SimpleNamespace
import tkinter as tk
import pytest
from whisper.slipstream.webview_worker import local_origin


@pytest.mark.parametrize('allowed', [False, True])
def test_desktop_preflight_reports_denial_and_closes_temporary_handle(monkeypatch, allowed):
    import ctypes
    import os
    from whisper.slipstream.webview_worker import check_desktop_access, DesktopAccessError
    if os.name != 'nt':
        pytest.skip('Windows desktop access')
    calls = []

    class Function:
        def __init__(self, name, result):
            self.name, self.result = name, result

        def __call__(self, *args):
            calls.append((self.name, args))
            return self.result

    api = SimpleNamespace(CreateDesktopW=Function('create', 42 if allowed else 0),
                          CloseDesktop=Function('close', True))
    monkeypatch.setattr(ctypes, 'WinDLL', lambda *a, **k: api)
    monkeypatch.setattr(ctypes, 'get_last_error', lambda: 5)
    if allowed:
        check_desktop_access()
        assert calls[-1] == ('close', (42,))
    else:
        with pytest.raises(DesktopAccessError, match='normal desktop PowerShell'):
            check_desktop_access()
        assert len(calls) == 1
    assert calls[0][1][1:] == (None, None, 0, 0xE0003, None)

@pytest.mark.parametrize('url',['https://127.0.0.1:8765','http://localhost:8765','http://example.com:8765','http://127.0.0.1','http://user@127.0.0.1:8765'])
def test_viewer_rejects_non_engine_origins(url):
    with pytest.raises(ValueError):local_origin(url)

def test_viewer_accepts_only_explicit_loopback_origin():
    assert local_origin('http://127.0.0.1:8765/whisper/open?token=secret') == ('http','127.0.0.1',8765)

@pytest.mark.parametrize('cancel_start',[False,True])
def test_engine_start_is_embedded_and_cancel_keeps_ownership(monkeypatch,cancel_start):
    from whisper.workbench.slipstream_ui import SlipstreamFrame
    from whisper.slipstream import client
    try:root=tk.Tk()
    except tk.TclError as exc:pytest.skip(str(exc))
    root.withdraw()
    release=threading.Event();calls=[]
    class Session:
        url='http://127.0.0.1:8765/'
        process=None
        def __init__(self,cfg):pass
        def start(self,log,*,open_browser,cancel):
            calls.append(('start',open_browser));release.wait(2);return {'ready':True}
        def stop(self):calls.append(('stop',))
    monkeypatch.setattr(client,'Session',Session)
    host=SimpleNamespace(run_process=None,_optimization_running=lambda:False)
    frame=SlipstreamFrame(root,host);frame.pack()
    monkeypatch.setattr(frame,'settings',lambda:object())
    monkeypatch.setattr(frame.viewer,'open',lambda url:calls.append(('view',url)))
    frame.config.set('fixture.json')
    try:
        frame.launch()
        if cancel_start:frame.stop()
        release.set()
        deadline=time.monotonic()+3
        while time.monotonic()<deadline:
            root.update();time.sleep(.02)
            if not frame.running and (not cancel_start or frame.session is None):break
        assert ('start',False) in calls
        assert any(c[0]=='view' for c in calls) is not cancel_start
        if cancel_start:assert ('stop',) in calls and not frame.active
        else:
            assert frame.active
            frame.stop()
            while frame.running and time.monotonic()<deadline:root.update();time.sleep(.02)
            assert not frame.active
    finally:
        release.set();root.destroy()


def test_shell_marks_evidence_as_a_download_not_navigation():
    from html.parser import HTMLParser
    from whisper.slipstream.server import SHELL

    class EvidenceLink(HTMLParser):
        attributes = None

        def handle_starttag(self, tag, attributes):
            if tag == 'a' and dict(attributes).get('id') == 'export':
                self.attributes = dict(attributes)

    link = EvidenceLink()
    link.feed(SHELL)
    assert link.attributes is not None
    assert 'download' in link.attributes

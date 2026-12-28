"""Closing preflight must release Tk resources while its worker is active."""
import gc
import os
import threading
import tkinter as tk
import weakref

import pytest


@pytest.mark.skipif(os.environ.get('WHISPER_TEST_REVIEW_DESKTOP') != '1',
                    reason='Set WHISPER_TEST_REVIEW_DESKTOP=1 on a desktop host')
def test_closing_preflight_detaches_active_worker(tmp_path):
    from whisper.workbench.cfd_preflight_ui import PreflightWindow
    entered, release = threading.Event(), threading.Event()
    def prepare():
        entered.set()
        assert release.wait(timeout=10)
        return '', {}
    root = tk.Tk()
    enabled = gc.isenabled()
    gc.disable()
    window = None
    worker = None
    try:
        window = PreflightWindow(root, tmp_path/'mesh.su2', prepare)
        assert entered.wait(timeout=5)
        root.update()
        status = weakref.ref(window.status)
        owner = weakref.ref(window)
        worker = getattr(window, 'worker', None)
        window.destroy()
        assert status() is None, 'Tk variable survived preflight destruction'
        del window
        window = None
        assert owner() is None, 'Background worker retains the destroyed Tk window'
        assert worker is not None and worker.is_alive()
    finally:
        release.set()
        if worker is not None:
            worker.join(timeout=10)
            assert not worker.is_alive()
        root.destroy()
        window = None
        gc.collect()
        if enabled:
            gc.enable()

"""Real Tk resource lifetime regression; does not require a native renderer."""
import gc
import os
from pathlib import Path
import threading
import tkinter as tk
import weakref

import pytest

pytestmark = [
    pytest.mark.skipif(
        os.environ.get('WHISPER_TEST_COMBINED_DESKTOP') != '1',
        reason='Set WHISPER_TEST_COMBINED_DESKTOP=1 with the integrated upgrade branches',
    ),
    pytest.mark.filterwarnings('error::pytest.PytestUnraisableExceptionWarning'),
    pytest.mark.filterwarnings('error::pytest.PytestUnhandledThreadExceptionWarning'),
]


def resource_references(widget):
    """Keep weak references only, including variables inside control collections."""
    result = []
    for value in vars(widget).values():
        items = value.values() if isinstance(value, dict) else value if isinstance(value, (list, tuple)) else (value,)
        result.extend(weakref.ref(item) for item in items if isinstance(item, (tk.Variable, tk.Image)))
    return result


@pytest.mark.parametrize('kind', ['viewer', 'readiness', 'wall_loads', 'layer_review', 'layer_generate'])
def test_destroy_releases_tk_resources_before_background_collection(kind):
    root = tk.Tk()  # Missing desktop must fail when explicitly enabled.
    was_enabled = gc.isenabled()
    gc.disable()  # Make otherwise intermittent cyclic-GC ownership deterministic.
    window = None
    try:
        if kind == 'viewer':
            from whisper.workbench.paraview_embedded_ui import ParaViewFrame
            window = ParaViewFrame(root, lambda: 'unused')
            window.photo = tk.PhotoImage(master=window, width=4, height=4)
            window._display()
        elif kind == 'readiness':
            from whisper.workbench.results_readiness_ui import ResultsReadinessWindow
            window = ResultsReadinessWindow(root, None)
        elif kind == 'wall_loads':
            from whisper.workbench.wall_loads_ui import WallLoadsDialog
            window = WallLoadsDialog(root, Path('unused.csv'))
        elif kind == 'layer_review':
            from whisper.workbench.cfd_layer_review_ui import LayerReviewWindow
            window = LayerReviewWindow(root)
        else:
            from whisper.workbench.cfd_layer_generate_ui import LayerGenerateWindow
            window = LayerGenerateWindow(root)
        root.update()
        resources = resource_references(window)
        assert resources, 'The regression must exercise actual Tk-owned wrappers'
        owner = weakref.ref(window)
        window.destroy()
        assert all(ref() is None for ref in resources), 'Tk wrappers survived widget destruction'
        del window
        window = None
        assert owner() is None, 'Destroyed widget retained a Python reference cycle'
        worker = threading.Thread(target=gc.collect)
        worker.start()
        worker.join(timeout=5)
        assert not worker.is_alive(), 'Background collection stalled on Tk finalization'
    finally:
        # Even a failing regression releases remaining wrappers on Tk's thread.
        root.destroy()
        window = None
        gc.collect()
        if was_enabled:
            gc.enable()


def test_closing_layer_window_detaches_a_live_worker(monkeypatch, tmp_path):
    from whisper.workbench import cfd_layer_generate_ui as ui
    entered, release = threading.Event(), threading.Event()
    def generate(source, destination, settings, *, cancel, progress):
        entered.set()
        assert release.wait(timeout=10)
        assert cancel.is_set(), 'Closing the window must request cancellation'
        return {'cancelled': True}
    monkeypatch.setattr(ui, 'generate_layer_mesh', generate)
    root = tk.Tk()
    window = ui.LayerGenerateWindow(root)
    worker = None
    try:
        window.source.set(str(tmp_path/'body.stl'))
        window.destination.set(str(tmp_path/'case'))
        window._start()
        worker = window.worker
        assert entered.wait(timeout=5)
        root.update()
        resources = resource_references(window)
        owner = weakref.ref(window)
        window.destroy()
        assert all(ref() is None for ref in resources)
        del window
        window = None
        assert worker.is_alive(), 'The lifetime check must overlap actual background work'
        assert owner() is None, 'Worker closure retains its destroyed Tk window'
    finally:
        release.set()
        if worker is not None:
            worker.join(timeout=10)
            assert not worker.is_alive()
        root.destroy()
        window = None
        gc.collect()


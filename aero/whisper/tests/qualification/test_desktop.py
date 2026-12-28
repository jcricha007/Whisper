import json
import gc
import threading
import time
import tkinter as tk
from types import SimpleNamespace

import pytest

from whisper.workbench.qualification_ui import QualificationFrame


def pump(root, frame):
    end = time.monotonic()+3
    while frame.running and time.monotonic() < end:
        root.update()
        time.sleep(.01)
    assert not frame.running


def test_desktop_calls_shared_review_and_cancels_owned_task(tmp_path, exported, monkeypatch):
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip('Desktop display is required.')
    from whisper.qualification.capture import capture_run
    from whisper.qualification.review import review_run
    capture_run(exported(), tmp_path/'run')
    expected = review_run(tmp_path/'run')
    monkeypatch.setattr('tkinter.filedialog.askdirectory', lambda **kw:str(tmp_path/'run'))
    frame = QualificationFrame(root, SimpleNamespace())
    frame.pack()
    try:
        frame.review_run()
        pump(root, frame)
        assert 'exporter_review_required' in frame.details.get('1.0','end')
        assert expected['walls']['passed']
        frame.task(frame.cancel.wait)
        frame.destroy()
        frame.worker.join(3)
        assert frame.cancel.is_set() and not frame.worker.is_alive()
    finally:
        frame.destroy()
        if getattr(frame, 'worker', None) is not None:
            frame.worker.join(3)
        root.destroy()
        del frame, root
        gc.collect()


def test_desktop_workspace_uses_shared_service(tmp_path,exported,monkeypatch):
    try: root=tk.Tk()
    except tk.TclError: pytest.skip('Desktop display is required.')
    from whisper.qualification.capture import capture_run
    capture_run(exported(),tmp_path/'run')
    outputs=iter([str(tmp_path/'workspace')])
    monkeypatch.setattr('tkinter.filedialog.asksaveasfilename',lambda **kw:next(outputs))
    monkeypatch.setattr('tkinter.filedialog.askdirectory',lambda **kw:str(tmp_path/'run'))
    monkeypatch.setattr('tkinter.simpledialog.askstring',lambda *a,**kw:'baseline')
    frame=QualificationFrame(root,SimpleNamespace());frame.pack()
    try:
        frame.new_workspace();pump(root,frame)
        frame.import_workspace();pump(root,frame)
        result=json.loads(frame.details.get('1.0','end'))
        assert result['items'][0]['name']=='baseline' and result['items'][0]['status']=='passed'
    finally:
        frame.destroy()
        if getattr(frame, 'worker', None) is not None:
            frame.worker.join(3)
        root.destroy()
        del frame, root
        gc.collect()


def test_repeated_workspace_roots_release_tk_before_next_worker(tmp_path):
    """Real Tk coverage for delayed interpreter destruction during worker GC."""
    import weakref

    try:
        for index in range(8):
            try:
                root = tk.Tk()
            except tk.TclError:
                if index == 0:
                    pytest.skip('Desktop display is required.')
                raise
            frame = QualificationFrame(root, SimpleNamespace())
            frame.pack()
            destination = tmp_path / f'workspace-{index}'
            frame.output = lambda title, path=destination: str(path)
            try:
                frame.new_workspace()
                pump(root, frame)
                assert frame.workspace_path == destination
            finally:
                frame.destroy()
                if getattr(frame, 'worker', None) is not None:
                    frame.worker.join(3)
                    assert not frame.worker.is_alive()
                root.destroy()
            frame_ref, root_ref = weakref.ref(frame), weakref.ref(root)
            del frame, root
            # Deliberately no forced GC between roots. A later worker must not
            # inherit responsibility for finalizing these thread-affine objects.
            assert frame_ref() is None
            assert root_ref() is None
    finally:
        # Only after the lifetime assertions, clean up a failed test on its owner
        # thread so it cannot contaminate other tests with an orphaned Tk cycle.
        gc.collect()

"""Exercise wall-dialog Tk ownership on a real display; no renderer is needed."""
import gc
import os
from pathlib import Path
import threading
import tkinter as tk
import weakref

import pytest

from whisper.workbench.wall_loads_ui import WallLoadsDialog


pytestmark = pytest.mark.skipif(
    os.environ.get('WHISPER_TEST_REVIEW_DESKTOP') != '1',
    reason='Set WHISPER_TEST_REVIEW_DESKTOP=1 on a desktop host',
)


@pytest.mark.parametrize('poll_pending', [False, True])
def test_destroy_releases_wall_resources_before_worker_collection(poll_pending):
    root = tk.Tk()  # An explicitly enabled test must fail without a display.
    was_enabled = gc.isenabled()
    gc.disable()  # Make otherwise intermittent worker-thread collection deterministic.
    window = None
    try:
        window = WallLoadsDialog(root, Path('unused.csv'))
        root.update()
        resources = [weakref.ref(value) for value in vars(window).values()
                     if isinstance(value, tk.Variable)]
        assert resources, 'The regression must exercise actual Tk-owned wrappers'
        if poll_pending:
            window.timer = window.after(60_000, window.poll)
        timer = window.timer
        owner = weakref.ref(window)
        window.destroy()
        assert all(ref() is None for ref in resources), 'Tk wrappers survived destruction'
        if timer is not None:
            assert timer not in root.tk.call('after', 'info'), 'Polling survived destruction'
        del window
        window = None
        assert owner() is None, 'Destroyed dialog retained a Python reference cycle'
        worker = threading.Thread(target=gc.collect)
        worker.start()
        worker.join(timeout=5)
        assert not worker.is_alive(), 'Worker collection stalled on Tk finalization'
    finally:
        # Release wrappers on Tk's thread even when the regression fails.
        root.destroy()
        window = None
        gc.collect()
        if was_enabled:
            gc.enable()

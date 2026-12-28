import threading
import time
from types import SimpleNamespace
import tkinter as tk
import pytest
from whisper.workbench.project_ui import ProjectFrame

def test_project_client_offline_review_and_close_ownership():
    try: root = tk.Tk()
    except tk.TclError: pytest.skip('Desktop display is required.')
    host = SimpleNamespace(run_su2_executable=tk.StringVar(master=root), run_process=None,
                           _optimization_running=lambda: False)
    frame = ProjectFrame(root, host); frame.pack()
    try:
        frame.task(lambda: {'offline':'review', 'physical_validation':'not_assessed'})
        deadline = time.monotonic()+3
        while frame.running and time.monotonic()<deadline:
            root.update();time.sleep(.01)
        assert not frame.running
        assert 'not_assessed' in frame.details.get('1.0','end')
        frame.task(lambda: frame.cancel_event.wait(3))
        root.update()
        frame.destroy()
        frame.worker.join(3)
        assert frame.cancel_event.is_set() and not frame.worker.is_alive()
    finally: root.destroy()

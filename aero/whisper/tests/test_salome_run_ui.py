"""Real Tk controls with a controlled task handle (no native mesh claim)."""
from pathlib import Path
from types import SimpleNamespace
import tkinter as tk

from whisper.workbench import salome_ui


def test_generate_cancel_result_busy_and_close(tmp_path, monkeypatch):
    root = tk.Tk()
    errors = []
    root.report_callback_exception = lambda *args: errors.append(args)
    root.geometry("1050x720")
    host = SimpleNamespace(run_process=None, session_busy=False)
    frame = salome_ui.SalomeFrame(root, host, tk.StringVar(root, value="aircraft.step"))
    frame.pack(fill="both", expand=True)
    frame.runtime_values["mode"].set("wsl")
    frame.runtime_values["launcher"].set("/installed/salome")
    tasks = []

    class Task:
        def __init__(self, source, directory, settings, runtime):
            self.directory = Path(directory)
            self.returncode = None
            self.message = "Meshing"
            self.cancelled = False
            self.result = dict(nodes=4, cells=1, boundary_faces=dict(aircraft=2, farfield=2))
            tasks.append(self)
        def start(self):
            pass
        def poll(self):
            return self.returncode
        def terminate(self):
            self.cancelled = True
        def wait(self):
            self.returncode = 1

    monkeypatch.setattr(salome_ui, "SalomeTask", Task)
    monkeypatch.setattr(salome_ui.filedialog, "askdirectory", lambda **kw: str(tmp_path))
    try:
        root.update()
        for button in (frame.run_button, frame.cancel_button, frame.export_button, frame.inspect_button):
            assert button.winfo_viewable()
            assert button.winfo_rooty() + button.winfo_height() <= root.winfo_rooty() + root.winfo_height()
        assert frame.parameter_canvas.winfo_height() > 100
        host.session_busy = True
        frame.run_button.invoke()
        assert not tasks
        host.session_busy = False
        frame.run_button.invoke()
        task = tasks[-1]
        root.update()
        assert frame.pages.select() == str(frame.log_page)
        assert frame.instructions.winfo_height() > 300
        assert host.run_process is task
        assert frame.busy and frame.run_button.instate(["disabled"])
        frame.generate(); assert len(tasks) == 1
        frame.pages.select(frame.setup_page); root.update()
        assert frame.cancel_button.winfo_viewable()
        frame.cancel_button.invoke(); assert task.cancelled
        assert host.run_process is task  # ownership retained until cleanup
        task.returncode = 1
        task.message = "Cancelled by user."
        frame.after_cancel(frame.timer); frame.poll_run()
        assert host.run_process is None and not frame.busy
        assert frame.run_button.instate(["!disabled"])
        frame.run_button.invoke()
        task = tasks[-1]
        task.returncode = 0
        frame.after_cancel(frame.timer); frame.poll_run()
        assert "4 nodes and 1 tetrahedra" in frame.instructions.get("1.0", "end")
        assert "quality" in frame.message.get()
        frame.run_button.invoke()
        task = tasks[-1]
        frame.destroy()
        assert task.cancelled
        assert host.run_process is task
        task.returncode = 1
        root.after(150, root.quit)
        root.mainloop()
        assert host.run_process is None
        assert host._salome_runtime_draft["launcher"] == "/installed/salome"
        root.update()
    finally:
        root.destroy()
    assert not errors

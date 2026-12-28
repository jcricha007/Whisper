"""Real Tk missing-reference navigation and explicit HELIX JSON recovery."""
import json
from pathlib import Path
from types import SimpleNamespace
import tkinter as tk
from unittest.mock import Mock

from whisper.workbench.cfd_run3d_ui import Run3dFrame
from test_cfd_transfer import MESH


def test_missing_reference_focus_then_json_import_and_review(tmp_path, monkeypatch):
    root = tk.Tk()
    root.geometry('1100x800')
    host = SimpleNamespace(container=root, run_process=None, _optimization_running=lambda: False,
        _resolved_executable=lambda value: value,
        run_su2_executable=tk.StringVar(root, 'SU2_CFD'), run_mpi_executable=tk.StringVar(root, ''),
        run_execution_mode=tk.StringVar(root, 'serial'), run_processes=tk.StringVar(root, '2'),
        run_openmp_enabled=tk.BooleanVar(root, False), run_threads=tk.StringVar(root, '4'),
        _choose_executable=Mock())
    frame = Run3dFrame(root, host)
    frame.pack(fill='both', expand=True)
    errors = []
    monkeypatch.setattr('whisper.workbench.cfd_run3d_ui.messagebox.showerror', lambda *a, **kw: errors.append(a))
    try:
        root.update()
        assert not frame.review()
        assert 'Force reference area' in errors[-1][1]
        assert frame.tabs.tab(frame.tabs.select(), 'text') == 'Physics & references'
        root.update()
        assert frame.field_rows['REF_AREA'].winfo_viewable()
        assert frame.widgets['REF_AREA'].winfo_rooty() >= frame.tabs.winfo_rooty()
        assert frame.widgets['REF_AREA'].winfo_rooty() < root.winfo_rooty() + root.winfo_height()
        mesh = tmp_path / 'mesh.su2'; mesh.write_text(MESH)
        frame.mesh.set(str(mesh)); frame.walls.set('aircraft'); frame.farfield.set('outer')
        exported = tmp_path / 'Raven-geometry.json'
        exported.write_text(json.dumps(dict(schema_version=1, units='m', metadata=dict(reference_quantities=dict(
            area_m2=.75, chord_m=.42, moment_reference=dict(frame='geometry_aru', point_m=[.6, 0, .02]))))))
        monkeypatch.setattr('whisper.workbench.cfd_run3d_ui.filedialog.askopenfilename', lambda **kw: str(exported))
        frame.import_design_button.invoke()
        assert frame.inputs['REF_AREA'].get() == '0.75'
        assert frame.inputs['REF_LENGTH'].get() == '0.42'
        assert frame.inputs['REF_ORIGIN_MOMENT_X'].get() == '0.6'
        assert frame.review()
        assert 'REF_AREA= 0.75' in frame.prepared[0]
        assert host.run_process is None
        assert not (tmp_path / 'case.cfg').exists()
        before = {key: variable.get() for key, variable in frame.inputs.items()}
        exported.write_text('{"schema_version":1,"units":"m","metadata":{"reference_quantities":{}}}')
        frame.import_design_button.invoke()
        assert {key: variable.get() for key, variable in frame.inputs.items()} == before
    finally:
        root.destroy()

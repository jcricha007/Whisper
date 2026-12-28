"""Real STEP display tessellation and headless viewport/lifetime regressions."""
import json
from pathlib import Path
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from whisper.workbench.step_preview import StepPreviewTask, read_preview
from whisper.workbench.step_preview_worker import build_preview


@pytest.fixture
def step(tmp_path):
    import gmsh
    source = tmp_path/'Box with spaces.STEP'
    gmsh.initialize([], readConfigFiles=False)
    try:
        gmsh.option.setNumber('General.Terminal', 0)
        gmsh.option.setString('Geometry.OCCTargetUnit', 'MM')
        gmsh.model.occ.addBox(0, 0, 0, 20, 40, 60)
        gmsh.model.occ.synchronize()
        # Gmsh's writer dispatch is case-sensitive; the preview accepts either.
        generated = tmp_path/'fixture.step'
        gmsh.write(str(generated))
        generated.replace(source)
    finally:
        gmsh.finalize()
    return source


def preview(step, root):
    root.mkdir()
    result = build_preview(step, root)
    (root/'result.json').write_text(json.dumps(result), encoding='utf-8')
    return read_preview(root, step)


def test_actual_step_surfaces_and_units_without_analysis_meshing(step, tmp_path, monkeypatch):
    import gmsh
    before = step.read_bytes()
    monkeypatch.setattr(gmsh.model.mesh, 'generate', lambda *a: pytest.fail('No analysis mesh on import'))
    result = preview(step, tmp_path/'preview')
    assert result['solids'] == 1 and result['surfaces'] == 6
    assert result['triangle_count'] == 12
    assert np.allclose(result['bounds_m']['minimum'], [0, 0, 0])
    assert np.allclose(result['bounds_m']['maximum'], [.02, .04, .06])
    assert step.read_bytes() == before


def test_async_process_loads_actual_step_and_exits(step):
    task = StepPreviewTask(step)
    assert task.done.wait(15)
    task.thread.join(1)
    assert not task.thread.is_alive() and task.error is None
    assert task.result['solids'] == 1 and task.result['triangle_count'] == 12


@pytest.mark.parametrize('action', ['cancel', 'timeout'])
def test_preview_cancellation_and_timeout_drain_owned_process(step, action):
    task = StepPreviewTask(step, timeout=.001 if action == 'timeout' else 120)
    if action == 'cancel':
        task.cancel()
    assert task.done.wait(15)
    task.thread.join(1)
    assert not task.thread.is_alive() and task.result is None
    assert ('cancelled' if action == 'cancel' else 'timed out') in task.error


@pytest.mark.parametrize('change', ['source', 'stl', 'count', 'units'])
def test_changed_or_invalid_preview_is_refused(step, tmp_path, change):
    root = tmp_path/'preview'
    preview(step, root)
    if change == 'source':
        step.write_bytes(step.read_bytes() + b'changed')
    elif change == 'stl':
        (root/'preview.stl').write_bytes(b'truncated')
    else:
        receipt = json.loads((root/'result.json').read_text())
        receipt['triangle_count' if change == 'count' else 'units'] = 0 if change == 'count' else 'mm'
        (root/'result.json').write_text(json.dumps(receipt))
    with pytest.raises(ValueError):
        read_preview(root, step)


class Variable:
    def __init__(self): self.value = ''
    def set(self, value): self.value = value


def viewport():
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from whisper.workbench.workflow_ui import AirframeHome
    figure = Figure(figsize=(8, 4))
    canvas = FigureCanvasAgg(figure)
    axes = figure.add_axes((0, 0, 1, 1), projection='3d')
    frame = SimpleNamespace(figure=figure, canvas=canvas, axes=axes, preview=None,
        message=Variable(), preview_note=Variable(), _preview_task=None, _preview_after=None,
        after_cancel=lambda token: None, after=lambda delay, callback: 'pending')
    frame.fit_view = lambda: AirframeHome.fit_view(frame)
    frame._poll_preview = lambda task: AirframeHome._poll_preview(frame, task)
    frame._display_step = lambda result: AirframeHome._display_step(frame, result)
    return frame


def test_imported_geometry_renders_and_fits_actual_bounds(step, tmp_path):
    from mpl_toolkits.mplot3d import proj3d
    result = preview(step, tmp_path/'preview')
    frame = viewport()
    frame._display_step(result)
    frame.canvas.draw()
    assert len(frame.axes.collections) == 1
    assert 'Box with spaces.STEP' in frame.message.value
    assert '20.0 x 40.0 x 60.0 mm' in frame.message.value
    points = result['triangles'].reshape(-1, 3)
    x, y, _ = proj3d.proj_transform(*points.T, frame.axes.get_proj())
    projected = frame.axes.transData.transform(np.column_stack((x, y)))
    assert all(frame.figure.bbox.contains(*p) for p in projected)


def test_relink_clears_previous_model_and_ignores_stale_completion(step, tmp_path, monkeypatch):
    from whisper.workbench import step_preview, workflow_ui
    tasks = []
    class Task:
        def __init__(self, path):
            self.done = threading.Event()
            self.error = self.result = None
            self.cancelled = False
            tasks.append(self)
        def cancel(self): self.cancelled = True
    monkeypatch.setattr(step_preview, 'StepPreviewTask', Task)
    frame = viewport()
    original = preview(step, tmp_path/'preview')
    frame._display_step(original)
    workflow_ui.AirframeHome.show_step(frame, step)
    assert frame.preview is None and not frame.axes.collections
    workflow_ui.AirframeHome.show_step(frame, step.with_name('new.step'))
    assert tasks[0].cancelled
    tasks[0].done.set()
    tasks[0].result = original
    frame._poll_preview(tasks[0])
    assert frame.preview is None and not frame.axes.collections
    tasks[1].done.set()
    tasks[1].error = 'Invalid STEP'
    frame._poll_preview(tasks[1])
    assert 'Invalid STEP' in frame.message.value
    assert frame.preview is None and not frame.axes.collections

"""Opt-in real Tk/ParaView acceptance; missing display is a failure when enabled."""
import hashlib
import os
from pathlib import Path
import time
import tkinter as tk
from tkinter import ttk

import pytest

from whisper.workbench.paraview_embedded_ui import ParaViewFrame


pytestmark = pytest.mark.skipif(
    os.environ.get('WHISPER_TEST_PV_DESKTOP') != '1',
    reason='Set WHISPER_TEST_PV_DESKTOP=1 and WHISPER_TEST_PVPYTHON for desktop acceptance',
)


def couette_fixture(path):
    """Exact steady Couette field on a 3D box, not a numerical CFD solver run.

    Bottom wall stationary, top wall moving at 1 m/s; height 1 m,
    U=(y,0,0) m/s and pressure=101325 Pa. Eight hexahedral cells.
    """
    points = [(x/2, y/2, z/2) for z in range(3) for y in range(3) for x in range(3)]
    cells = []
    for z in range(2):
        for y in range(2):
            for x in range(2):
                n = x + 3*y + 9*z
                cells.extend([n, n+1, n+4, n+3, n+9, n+10, n+13, n+12])
    def array(name, values, kind='Float64', components=1):
        return f'<DataArray type="{kind}" Name="{name}" NumberOfComponents="{components}" format="ascii">' + ' '.join(map(str, values)) + '</DataArray>'
    xml = '<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian"><UnstructuredGrid><Piece NumberOfPoints="27" NumberOfCells="8">'
    xml += '<Points>' + array('Points', [v for p in points for v in p], components=3) + '</Points>'
    xml += '<Cells>' + array('connectivity', cells, 'Int32') + array('offsets', range(8,65,8), 'Int32') + array('types', [12]*8, 'UInt8') + '</Cells>'
    xml += '<PointData>' + array('Pressure', [101325]*27) + array('Velocity', [v for x,y,z in points for v in (y,0,0)], components=3) + '</PointData>'
    xml += '<CellData>' + array('Pressure', [101325]*8) + '</CellData>'
    path.write_text(xml + '</Piece></UnstructuredGrid></VTKFile>', encoding='utf-8')
    return path


def wait_for_frame(root, panel):
    expected = panel.pending
    assert expected is not None, panel.message.get()
    deadline = time.monotonic() + 130
    while panel.pending is not None and time.monotonic() < deadline:
        root.update()
        time.sleep(.02)
    assert panel.pending is None, 'Tk render wait exceeded deadline'
    assert panel.renderer is not None, panel.message.get()
    assert panel.image_path is not None, panel.message.get()
    assert panel.image_path.stem == str(expected), panel.message.get()
    data = panel.image_path.read_bytes()
    assert data.startswith(b'\x89PNG\r\n\x1a\n')
    assert len(data) > 1000, 'Unexpectedly small rendered PNG'
    assert [panel.photo.width(), panel.photo.height()] == panel.requested_size
    return hashlib.sha256(data).hexdigest()


def test_embedded_couette_volume_camera_fields_and_cleanup(tmp_path, monkeypatch):
    executable = os.environ.get('WHISPER_TEST_PVPYTHON')
    assert executable and Path(executable).is_file(), 'Set WHISPER_TEST_PVPYTHON to the installed pvpython.exe'
    root = tk.Tk()  # Deliberately fail, rather than skip, if display is unavailable.
    panel = None
    try:
        root.geometry('1100x800')
        tabs = ttk.Notebook(root)
        tabs.pack(fill='both', expand=True)
        panel = ParaViewFrame(tabs, lambda: executable)
        tabs.add(panel, text='3D fields')
        other = ttk.Frame(tabs)
        tabs.add(other, text='Other')
        root.update()
        data = couette_fixture(tmp_path / 'couette volume.vtu')
        panel.load(data)
        initial = wait_for_frame(root, panel)
        process = panel.renderer.process
        directory = panel.renderer.directory
        for field in (['POINTS', 'Pressure'], ['CELLS', 'Pressure'], ['POINTS', 'Velocity']):
            panel.field_box.current(panel.fields.index(field))
            panel.render()
            wait_for_frame(root, panel)
            assert panel.renderer.process is process, 'Renderer should be reused'
        panel.mode.set('Slice Y')
        panel.position.set('50')
        panel.render()
        section = wait_for_frame(root, panel)
        assert initial != section
        panel.rotate(30, 15)
        rotated = wait_for_frame(root, panel)
        assert rotated != section
        panel.zoom_by(1.25)
        zoomed = wait_for_frame(root, panel)
        assert zoomed != rotated
        # Resizing must rerender at the panel's aspect ratio rather than halve
        # a fixed-size screenshot. Preserve the selected field and camera.
        state = panel.view_state()
        for geometry in ('1800x740', '1000x650', '1300x900'):
            panel.render()
            sequence = panel.pending
            root.geometry(geometry)
            root.update()
            deadline = time.monotonic() + 40
            while time.monotonic() < deadline:
                root.update()
                if (panel.pending is None and panel.resize_timer is None
                        and panel.requested_size == panel._viewport_size()):
                    break
                time.sleep(.02)
            assert panel.renderer is not None, panel.message.get()
            assert panel.renderer.sequence > sequence, 'Resize while rendering was lost'
            assert panel.pending is None and panel.resize_timer is None
            assert [panel.photo.width(), panel.photo.height()] == panel._viewport_size()
            assert panel.canvas.bbox('all') == (0, 0, *panel._viewport_size())
            assert panel.view_state() == state
            assert panel.renderer.process is process
        # Stop must cancel a queued resize and must not restart the worker.
        root.geometry('1280x850'); root.update()
        assert panel.resize_timer is not None
        exported = tmp_path / 'embedded-view.png'
        monkeypatch.setattr('whisper.workbench.paraview_embedded_ui.filedialog.asksaveasfilename', lambda **_: str(exported))
        panel.save_image()
        assert exported.read_bytes() == panel.image_path.read_bytes()
        tabs.select(other)
        root.update()
        assert panel.renderer is None
        assert panel.resize_timer is None
        deadline = time.monotonic() + 10
        while (process.poll() is None or directory.exists()) and time.monotonic() < deadline:
            root.update()
            time.sleep(.02)
        assert process.poll() is not None
        assert not directory.exists()
        tabs.select(panel)
        root.update()
        panel.load(data)
        wait_for_frame(root, panel)
        second = panel.renderer.process
        panel.destroy()
        root.update()
        second.wait(timeout=10)
    finally:
        root.destroy()


@pytest.mark.skipif(not os.environ.get('WHISPER_TEST_RESULT'), reason='Set WHISPER_TEST_RESULT to an actual saved solver dataset')
def test_embedded_saved_solver_result(tmp_path):
    """Real retained dataset acceptance; no assertion of solver convergence."""
    import json
    data = Path(os.environ['WHISPER_TEST_RESULT']).resolve()
    assert data.is_file()
    root = tk.Tk()
    panel = ParaViewFrame(root, lambda: os.environ['WHISPER_TEST_PVPYTHON'])
    panel.pack(fill='both', expand=True)
    try:
        root.geometry('1800x850')
        root.update()
        panel.load(data)
        wait_for_frame(root, panel)
        (tmp_path/'volume.png').write_bytes(panel.image_path.read_bytes())
        field = ['POINTS', os.environ.get('WHISPER_TEST_RESULT_FIELD', 'Pressure')]
        assert field in panel.fields, panel.fields
        panel.field_box.current(panel.fields.index(field))
        panel.render()
        wait_for_frame(root, panel)
        (tmp_path/'field.png').write_bytes(panel.image_path.read_bytes())
        panel.mode.set('Slice Z')
        panel.position.set('50')
        panel.render()
        wait_for_frame(root, panel)
        (tmp_path/'slice.png').write_bytes(panel.image_path.read_bytes())
        record=dict(dataset=str(data), sha256=hashlib.sha256(data.read_bytes()).hexdigest(),
                    field=field, fields_available=panel.fields, rendered=['volume.png','field.png','slice.png'],
                    scope='Saved solver output rendered inside actual Tk; no convergence or accuracy claim')
        (tmp_path/'native-view-acceptance.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    finally:
        root.destroy()


def test_destroy_releases_owned_tk_objects_before_worker_gc():
    import gc
    import threading
    import weakref
    root = tk.Tk()
    enabled = gc.isenabled()
    gc.disable()
    panel = None
    try:
        panel = ParaViewFrame(root, lambda: 'unused')
        panel.photo = tk.PhotoImage(master=panel, width=4, height=4)
        panel._display()
        root.update()
        resources = []
        for value in vars(panel).values():
            items = value.values() if isinstance(value, dict) else value if isinstance(value, (list, tuple)) else (value,)
            resources.extend(weakref.ref(item) for item in items if isinstance(item, (tk.Variable, tk.Image)))
        del value, items  # The inspection itself must not retain a Tk wrapper.
        assert resources
        owner = weakref.ref(panel)
        panel.destroy()
        assert all(ref() is None for ref in resources), 'Tk resources survived destruction'
        panel = None
        assert owner() is None, 'Destroyed panel retained a Python reference cycle'
        worker = threading.Thread(target=gc.collect)
        worker.start()
        worker.join(timeout=5)
        assert not worker.is_alive(), 'Background collection stalled on Tk finalization'
    finally:
        root.destroy()
        panel = None
        gc.collect()
        if enabled:
            gc.enable()


def test_results_tab_opens_selected_dataset_without_extra_button(tmp_path, request):
    import gc
    from whisper.workbench.cfd_ui import CfdUI

    # The full host can leave cyclic widget references until the test frame
    # exits. Reclaim them here before a later verification worker starts.
    request.addfinalizer(gc.collect)
    root = tk.Tk()
    root.geometry('1280x900')
    errors = []
    root.report_callback_exception = lambda *args: errors.append(args)
    host = CfdUI(root)
    try:
        data = couette_fixture(tmp_path / 'flow.vtu')
        second = couette_fixture(tmp_path / 'other.vtu')
        history = tmp_path / 'history.csv'
        history.write_text('"Inner_Iter","rms[Rho]","CL","CD"\n0,-3,0.1,0.01\n')
        host.view_case_directory.set(str(tmp_path))
        host.view_paraview_executable.set(os.environ['WHISPER_TEST_PVPYTHON'])
        host.notebook.select(host.view_tab)
        host._refresh_view_results()
        root.update()
        viewer = host.view_embedded_frame
        assert host._selected_view_result() == history
        assert viewer.renderer is None
        # A single tab selection picks a 3D result even from default history.
        host.view_result_tabs.select(viewer)
        root.update()
        wait_for_frame(root, viewer)
        assert host._selected_view_result() == viewer.path
        process = viewer.renderer.process
        host._view_result_tab_changed()
        assert viewer.renderer.process is process and viewer.pending is None
        # Selecting another dataset while already on 3D also loads it.
        target = second if viewer.path == data else data
        item = next(key for key, path in host.view_result_paths.items() if path == target)
        host.view_tree.selection_set(item)
        root.update()
        wait_for_frame(root, viewer)
        assert viewer.path == target
        viewer.field_box.current(viewer.fields.index(['POINTS', 'Pressure']))
        viewer.rotate(20, 10)
        wait_for_frame(root, viewer)
        state = viewer.view_state()
        # Reentering resumes the view after unmapping stopped the worker.
        host.view_result_tabs.select(host.view_table_frame); root.update()
        assert viewer.renderer is None
        host.view_result_tabs.select(viewer); root.update()
        wait_for_frame(root, viewer)
        assert viewer.view_state() == state
        # Explicit Stop is respected until the user reenters or opens a result.
        viewer.stop(); root.update()
        assert viewer.renderer is None
        host.notebook.select(host.home_frame); root.update()
        host._view_result_tab_changed()
        assert viewer.renderer is None, 'Hidden Results must not start a renderer'
        host.notebook.select(host.view_tab); root.update()
        host.view_tree.selection_set(next(key for key, path in host.view_result_paths.items() if path == history))
        root.update()
        assert host.view_result_tabs.select() == str(host.view_table_frame)
        # With tables only, the 3D tab explains the missing dataset inline.
        host.view_filter.set('Tables'); host._refresh_view_results(); root.update()
        host.view_result_tabs.select(viewer); root.update()
        assert viewer.renderer is None
        assert 'No 3D dataset' in viewer.message.get()
        assert not errors, errors
    finally:
        root.destroy()


def test_compact_tools_units_and_mouse_navigation(tmp_path, monkeypatch):
    from types import SimpleNamespace
    root = tk.Tk()
    root.geometry('1300x900')
    panel = ParaViewFrame(root, lambda: os.environ['WHISPER_TEST_PVPYTHON'])
    panel.pack(fill='both', expand=True)
    errors = []
    root.report_callback_exception = lambda *args: errors.append(args)
    try:
        root.update()
        compact_height = panel.canvas.winfo_height()
        panel._toggle_tools(); root.update()
        assert panel.canvas.winfo_height() < compact_height - 60
        panel._toggle_tools(); root.update()
        assert panel.canvas.winfo_height() == compact_height
        data = couette_fixture(tmp_path / 'flow.vtu')
        (tmp_path / 'case.cfg').write_text('SOLVER= EULER\nSYSTEM_MEASUREMENTS= SI\nREF_DIMENSIONALIZATION= DIMENSIONAL\n')
        panel.load(data)
        wait_for_frame(root, panel)
        assert any('Pressure [Pa]' in v for v in panel.field_box.cget('values'))
        panel.field_box.current(panel.fields.index(['POINTS', 'Pressure']))
        panel.render()
        initial = wait_for_frame(root, panel)
        assert 'Units: Pa' in panel.message.get()
        requests = []
        submit = panel.renderer.submit
        def record(path, **options):
            requests.append(options)
            return submit(path, **options)
        monkeypatch.setattr(panel.renderer, 'submit', record)
        def settle():
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline:
                root.update()
                if panel.interaction_timer is None and panel.pending is None and not panel.render_again:
                    return hashlib.sha256(panel.image_path.read_bytes()).hexdigest()
                time.sleep(.02)
            pytest.fail('Navigation did not settle')
        panel.canvas.event_generate('<ButtonPress-1>', x=400, y=300)
        panel.canvas.event_generate('<B1-Motion>', x=530, y=340)
        panel.canvas.event_generate('<ButtonRelease-1>', x=530, y=340)
        panned = settle()
        assert panel.pan[0] > 0 and panel.pan[1] > 0 and panned != initial
        panel.canvas.event_generate('<ButtonPress-3>', x=530, y=340)
        panel.canvas.event_generate('<B3-Motion>', x=600, y=380)
        panel.canvas.event_generate('<ButtonRelease-3>', x=600, y=380)
        assert settle() != panned and panel.yaw != 45
        # Wheel input arriving during a render must be coalesced, not lost.
        panel.render()
        for _ in range(5):
            panel.canvas.event_generate('<MouseWheel>', delta=120, x=500, y=350)
        settle()
        assert panel.zoom > 2 and requests[-1]['zoom'] == panel.zoom
        assert requests[-1]['pan'] == panel.pan
        panel.fit(); settle()
        assert panel.pan == [0, 0] and panel.zoom == 1
        panel.canvas.event_generate('<MouseWheel>', delta=120)
        panel.stop(); root.update()
        assert panel.renderer is None and panel.interaction_timer is None
        assert not errors, errors
    finally:
        root.destroy()

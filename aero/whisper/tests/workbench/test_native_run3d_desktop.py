"""Opt-in native Linux Run3d lifecycle in minimal and production CFD hosts."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import shutil
import sys
import time
import tkinter as tk
from tkinter import ttk

import pytest

from whisper.workbench.cfd_results_ui import ResultTableFrame
from whisper.workbench.cfd_run import parse_config
from whisper.workbench.cfd_run3d_ui import Run3dFrame
from whisper.workbench.cfd_view import scan_case_results


pytestmark = [
    pytest.mark.skipif(
        os.environ.get('WHISPER_TEST_RUN3D_DESKTOP') != '1',
        reason='Set WHISPER_TEST_RUN3D_DESKTOP=1 with a Linux display, SU2 and sphere mesh',
    ),
    pytest.mark.filterwarnings('error::pytest.PytestUnhandledThreadExceptionWarning'),
    pytest.mark.filterwarnings('error::pytest.PytestUnraisableExceptionWarning'),
]


class _ResultsHost:
    """Only the host interface consumed by Run3d; not the full CFD workbench."""
    def __init__(self, root, executable):
        self.container = root
        self.run_execution_mode = tk.StringVar(root, 'serial')
        self.run_su2_executable = tk.StringVar(root, str(executable))
        self.run_mpi_executable = tk.StringVar(root, '')
        self.run_processes = tk.StringVar(root, '1')
        self.run_openmp_enabled = tk.BooleanVar(root, True)
        self.run_threads = tk.StringVar(root, '2')
        self.run_process = None
        self.view_case_directory = tk.StringVar(root)
        self.notebook = ttk.Notebook(root)
        self.notebook.pack(fill='both', expand=True)
        self.run_tab = ttk.Frame(self.notebook)
        self.view_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.run_tab, text='Run 3D')
        self.notebook.add(self.view_tab, text='Results')
        self.results = ResultTableFrame(self.view_tab)
        self.results.pack(fill='both', expand=True)
        self.discovered = []

    def _optimization_running(self):
        return False

    def _resolved_executable(self, value):
        return value

    def _choose_executable(self, variable):
        raise AssertionError('The supplied executable must not require a chooser')

    def _refresh_view_results(self, *, show_errors):
        assert show_errors is True
        self.discovered = scan_case_results(Path(self.view_case_directory.get()))
        history = next(item.path for item in self.discovered if item.path.name == 'history.csv')
        self.results.load(history)


def _pump(root, predicate, errors, *, seconds=180):
    deadline = time.monotonic() + seconds
    while not predicate():
        root.update()
        assert not errors, errors
        assert time.monotonic() < deadline, 'Timed out waiting for the production UI lifecycle'
        time.sleep(.02)
    root.update()
    assert not errors, errors


def _sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _buttons(widget):
    for child in widget.winfo_children():
        if isinstance(child, ttk.Button):
            yield child.cget('text')
        yield from _buttons(child)


def _exercise_integrated_viewer(root, host, results, config, tmp_path, errors):
    """Optional draft-stack acceptance through the actual CfdUI selection action."""
    assert hasattr(host, 'view_embedded_frame'), 'The embedded-viewer integration must be installed'
    assert 'Visual preflight' in set(_buttons(host.run3d_frame))
    assert {'Review external near-wall mesh…', 'Generate OpenCFD layer mesh…'} <= set(_buttons(host.mesh3d_frame))
    assert {'Results readiness…', 'Wall loads…'} <= set(_buttons(results))
    from whisper.workbench.results_readiness_ui import ResultsReadinessWindow
    results.open_readiness()
    root.update()
    windows = [child for child in root.winfo_children() if isinstance(child, ResultsReadinessWindow)]
    assert len(windows) == 1 and windows[0].winfo_viewable()
    assert len(windows[0].tree.get_children()) == 7
    assert windows[0].report['status'] == 'incomplete'
    assert windows[0].tree.item('2', 'values')[1] == 'missing'
    windows[0].destroy()
    host.view_paraview_executable.set(os.environ['WHISPER_TEST_PVPYTHON'])
    volume = config.parent/'flow.vtu'
    item = next(key for key, path in host.view_result_paths.items() if path == volume)
    host.view_tree.selection_set(item)
    root.update()
    host._open_selected_result()
    viewer = host.view_embedded_frame
    _pump(root, lambda: viewer.pending is None, errors, seconds=150)
    assert viewer.renderer is not None, viewer.message.get()
    assert hasattr(viewer, 'photo'), viewer.message.get()
    assert viewer.path == volume and viewer.winfo_viewable()
    assert host.view_result_tabs.select() == str(viewer)
    pressure = next(index for index, field in enumerate(viewer.fields) if field and field[1] == 'Pressure')
    viewer.field_box.current(pressure)
    # A volume surface only shows the farfield box; expose the solved interior.
    viewer.mode.set('Slice Z')
    viewer.position.set('50')
    viewer.render()
    _pump(root, lambda: viewer.pending is None, errors, seconds=150)
    assert viewer.renderer is not None and viewer.image_path is not None, viewer.message.get()
    assert 'Pressure' in viewer.field.get()
    assert 'Slice Z' in viewer.message.get()
    assert viewer.canvas.find_all() and viewer.canvas.winfo_viewable()
    assert viewer.photo.width() >= 600 and viewer.photo.height() >= 400
    image_path = tmp_path/'flow-pressure.png'
    shutil.copyfile(viewer.image_path, image_path)
    assert image_path.read_bytes().startswith(b'\x89PNG\r\n\x1a\n')
    fields = [field for field in viewer.fields if field]
    process = viewer.renderer.process
    assert process.poll() is None
    # Selecting history uses production host routing to stop the owned renderer.
    history = next(key for key, path in host.view_result_paths.items() if path == config.parent/'history.csv')
    host.view_tree.selection_set(history)
    _pump(root, lambda: viewer.renderer is None and results.table is not None and not results._loading,
          errors, seconds=30)
    assert process.poll() is not None
    assert viewer.path is None and not hasattr(viewer, 'photo') and not hasattr(viewer, 'display_photo')
    assert host.view_result_tabs.select() == str(results)
    assert len(results.table.rows) == 150
    return {'status': 'rendered_pressure_slice_and_stopped_on_history_selection',
            'mode': 'Slice Z', 'slice_percent': 50, 'fields': fields,
            'image_sha256': _sha(image_path), 'runtime_sha256': _sha(Path(os.environ['WHISPER_TEST_PVPYTHON']).resolve()),
            'controls': 'preflight_layer_review_layer_generation_readiness_wall_loads_present',
            'readiness': 'actual_history_loaded_missing_conservation_not_passed'}


@pytest.mark.parametrize('host_kind', ['minimal', 'full_cfd'])
def test_native_run3d_save_run_monitor_results(tmp_path, monkeypatch, host_kind):
    """Use real widgets, subprocess, output reader, timers and completion queue."""
    assert sys.platform.startswith('linux'), 'This test does not exercise Windows owned capsules'
    assert os.environ.get('WHISPER_TEST_SU2'), 'Set WHISPER_TEST_SU2 to the installed SU2_CFD'
    assert os.environ.get('WHISPER_TEST_SU2_MESH'), 'Set WHISPER_TEST_SU2_MESH to the generated sphere mesh'
    executable = Path(os.environ['WHISPER_TEST_SU2']).resolve()
    mesh = Path(os.environ['WHISPER_TEST_SU2_MESH']).resolve()
    assert executable.is_file() and mesh.is_file()
    root = tk.Tk()
    root.geometry('1280x900')
    errors = []
    root.report_callback_exception = lambda kind, value, trace: errors.append(repr(value))

    def unexpected_dialog(*args, **kwargs):
        raise AssertionError(f'Unexpected error dialog: {args}')

    monkeypatch.setattr('tkinter.messagebox.showerror', unexpected_dialog)
    process = None
    try:
        if host_kind == 'full_cfd':
            from whisper.workbench.cfd_ui import CfdUI
            host = CfdUI(root)
            root.update()
            host.dimension.set('3D')
            host._refresh_tabs()
            host.notebook.select(host.run_tab)
            host.run_su2_executable.set(str(executable))
            host.run_execution_mode.set('serial')
            host.run_processes.set('1')
            host.run_openmp_enabled.set(True)
            host.run_threads.set('2')
            frame = host.run3d_frame
            results = host.view_table_frame
        else:
            host = _ResultsHost(root, executable)
            frame = Run3dFrame(host.run_tab, host)
            host.run3d_frame = frame
            frame.pack(fill='both', expand=True)
            results = host.results
        root.update()
        assert not errors, errors
        assert frame.winfo_viewable() and frame.run_button.winfo_viewable()
        frame.mesh.set(str(mesh))
        frame.output.set(str(tmp_path))
        frame.walls.set('sphere')
        frame.farfield.set('farfield')
        inputs = {'REF_AREA': str(math.pi*.1**2), 'REF_LENGTH': '.2',
                  'MACH_NUMBER': '.3', 'AOA': '0', 'ITER': '150',
                  'CFL_NUMBER': '1', 'OUTPUT_WRT_FREQ': '150'}
        for key, value in inputs.items():
            frame.inputs[key].set(value)
        # The test has an independent 180 s bound; production timeout stays enabled.
        frame.stop_values['minutes'].set('2')
        frame.save_case()
        assert frame.config_path is not None
        config = frame.config_path
        assert host._run3d_config_path == config
        audit = json.loads((config.parent/'case.json').read_text(encoding='utf-8'))
        config_pin, mesh_pin = _sha(config), _sha(config.parent/'mesh.su2')
        assert audit['config_sha256'] == config_pin
        assert audit['mesh']['sha256'] == mesh_pin == _sha(mesh)
        assert parse_config(config.read_text())['ITER'] == '150'
        # Running saved state must ignore later form edits.
        frame.inputs['ITER'].set('999')
        frame.run_case()
        process = frame.process
        assert process is not None and host.run_process is process
        assert process.pid > 0
        assert frame.tabs.select() == str(frame.console_tab)
        assert frame.display_tabs.select() == str(frame.live_tab)
        root.update()
        assert frame.run_iterations.winfo_viewable()
        assert frame.run_iterations.reader is not None
        _pump(root, lambda: frame.process is None, errors)
        assert host.run_process is None and process.poll() == 0
        assert frame.events.empty()
        assert _sha(config) == config_pin
        assert _sha(config.parent/'mesh.su2') == mesh_pin
        command = json.loads((config.parent/'command.json').read_text())
        assert command == [str(executable), '--threads', '2', config.name]
        products = ('history.csv', 'flow.vtu', 'surface_flow.vtk', 'surface_flow.csv', 'restart_flow.dat')
        assert all((config.parent/name).stat().st_size > 0 for name in products)
        log = (config.parent/'solver.log').read_text(errors='replace')
        assert 'Exit Success (SU2_CFD)' in log
        assert 'Maximum number of iterations reached (ITER = 150) before convergence' in log
        assert 'Iteration limit reached' in frame.message.get()
        assert 'convergence criteria were not met' in frame.message.get()
        assert frame.run_iterations.cases[frame.run_iterations.selected.get()]['finished']
        live = list(frame.run_iterations.reader.rows)
        assert len(live) == 150 and live[-1]['iteration'] == 149
        assert all(math.isfinite(row[key]) for row in live for key in ('iteration', 'cl', 'cd'))
        assert 'latest iteration 149' in frame.run_iterations.status.get()
        assert '149' in frame.run_iterations.console.get('1.0', 'end')
        _pump(root, lambda: all(axis.lines and axis.lines[0].get_xdata()[-1] == 149
                               for axis in frame.run_iterations.axes[:2]), errors, seconds=5)
        assert frame.run_iterations.canvas.get_tk_widget().winfo_viewable()
        with (config.parent/'history.csv').open() as stream:
            rows = [{key.strip().strip('"'): value for key, value in row.items()}
                    for row in csv.DictReader(stream, skipinitialspace=True)]
        assert len(rows) == 150
        assert {'Inner_Iter', 'rms[Rho]', 'rms[RhoU]', 'rms[RhoV]', 'rms[RhoW]',
                'rms[RhoE]', 'CL', 'CD', 'CSF'} <= rows[0].keys()
        iterations = [float(row['Inner_Iter']) for row in rows]
        assert iterations == list(range(150))
        assert all(math.isfinite(float(value)) for row in rows for value in row.values())
        frame.view_results()
        _pump(root, lambda: results.table is not None and not results._loading, errors, seconds=30)
        assert host.notebook.select() == str(host.view_tab)
        assert results.winfo_viewable()
        assert host.view_case_directory.get() == str(config.parent)
        assert results.path == config.parent/'history.csv'
        assert len(results.table.rows) == 150
        if host_kind == 'full_cfd':
            discovered = list(host.view_result_paths.values())
            assert host.view_tree.winfo_viewable()
            assert host._selected_view_result() == config.parent/'history.csv'
            assert host.workspace_layout.workflow.get() == 'View'
            assert not host._optimization_running()
        else:
            discovered = [x.path for x in host.discovered]
        assert {'flow.vtu', 'surface_flow.vtk', 'history.csv'} <= {path.name for path in discovered}
        embedded = {'status': 'not_exercised'}
        if host_kind == 'full_cfd' and os.environ.get('WHISPER_TEST_RUN3D_UPGRADES') == '1':
            assert os.environ.get('WHISPER_TEST_PVPYTHON'), 'Set WHISPER_TEST_PVPYTHON for draft-stack acceptance'
            embedded = _exercise_integrated_viewer(root, host, results, config, tmp_path, errors)
        report = {'scope': 'linux_run3d_production_lifecycle_' + host_kind + '_host',
                  'platform': sys.platform, 'tk_version': root.tk.call('package', 'provide', 'Tk'),
                  'tcl_version': root.tk.call('info', 'patchlevel'),
                  'full_cfd_host': 'exercised' if host_kind == 'full_cfd' else 'not_exercised',
                  'skyfall_launcher': 'not_exercised', 'windows_owned_capsule': 'not_exercised',
                  'embedded_3d_viewer': embedded,
                  'convergence': 'iteration_limit_not_met', 'physical_validation': 'not_assessed',
                  'solver_returncode': process.returncode, 'solver_sha256': _sha(executable),
                  'source_mesh_sha256': mesh_pin, 'config_sha256': config_pin,
                  'iterations': len(rows), 'live_iterations': len(live), 'result_rows': len(results.table.rows),
                  'completion_message': frame.message.get(), 'command': command,
                  'output_sha256': {name: _sha(config.parent/name) for name in products}}
        (tmp_path/'native-run3d-desktop.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    finally:
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=15)
        # Real widget destruction exercises cleanup of Tk/Matplotlib timers.
        root.destroy()
    assert not errors, errors

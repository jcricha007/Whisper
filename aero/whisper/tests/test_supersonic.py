"""Study orchestration and desktop checks; fixtures do not qualify aerodynamics."""
import gc
import json
import os
from pathlib import Path
import shutil
import threading
import time
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from whisper.airframe_sample import sample_preview, find_sample_step, validate_sample_step
from whisper.cli import app
from whisper.project_setup import ProjectSetup
from whisper.supersonic import SupersonicStudy, prepare_study, inspect_study, advance_study, retry_point, export_csv
from test_canonical_service_and_sweeps import canonical


@pytest.fixture
def setup(tmp_path):
    mesh = tmp_path / 'mesh.su2'
    mesh.write_text('''NDIME= 3
NELEM= 1
10 0 1 2 3 0
NPOIN= 4
0 0 0 0
1 0 0 1
0 1 0 2
0 0 1 3
NMARK= 2
MARKER_TAG= aircraft
MARKER_ELEMS= 2
5 0 1 2
5 0 1 3
MARKER_TAG= farfield
MARKER_ELEMS= 2
5 0 2 3
5 1 2 3
''')
    return ProjectSetup(mesh=str(mesh), confirmed_mesh_frame=True, iterations=30)


@pytest.mark.parametrize('changes', [dict(mach=[1]), dict(mach=[.8]), dict(mach=[5.1]),
    dict(mach=[2,2]), dict(mach=[float('nan')]), dict(alpha_deg=[float('inf')]),
    dict(alpha_deg=[91]), dict(beta_deg=[-91]), dict(beta_deg=[0,0]),
    dict(mach=[1.5,2,2.5],alpha_deg=[0,1,2,3]), dict(timeout_seconds=901)])
def test_study_rejects_invalid_matrix(setup, changes):
    with pytest.raises(ValueError): SupersonicStudy(setup=setup, **changes)


def test_rans_requires_explicit_external_mesh_review(setup):
    setup.solver = 'RANS'
    with pytest.raises(ValueError, match='boundary-layer'): SupersonicStudy(setup=setup)
    assert SupersonicStudy(setup=setup, viscous_mesh_reviewed=True).setup.solver == 'RANS'


def test_capture_relocates_and_recomputes_mach_state(setup, tmp_path):
    request = SupersonicStudy(setup=setup, mach=[1.5,2.5], alpha_deg=[-2,2])
    root = tmp_path/'study'
    report = prepare_study(request, root)
    assert len(report['points']) == 4 and report['physical_validation'] == 'not_assessed'
    a = json.loads((root/'sources/point-000/preparation.json').read_text())
    b = json.loads((root/'sources/point-002/preparation.json').read_text())
    assert b['derived_reynolds_number'] / a['derived_reynolds_number'] == pytest.approx(2.5/1.5)
    assert b['settings']['MACH_NUMBER'] == '2.5'
    Path(setup.mesh).unlink()
    moved = tmp_path/'moved'; shutil.move(root,moved)
    assert inspect_study(moved) == report
    export_csv(moved,tmp_path/'points.csv')
    assert 'physical_validation' in (tmp_path/'points.csv').read_text()
    with pytest.raises(FileExistsError): export_csv(moved,tmp_path/'points.csv')
    result=CliRunner().invoke(app,['supersonic','inspect',str(moved)])
    assert result.exit_code == 0 and json.loads(result.output)==report


@pytest.mark.parametrize('relative', ['study.json','campaign.json','sources/point-000/native/case.cfg',
    'sources/point-000/native/mesh.su2','sources/point-000/case.json'])
def test_tampering_rejected_before_execution(setup,tmp_path,relative):
    root=tmp_path/'study';prepare_study(SupersonicStudy(setup=setup,mach=[2]),root)
    with (root/relative).open('a') as stream:stream.write('\nchanged')
    with pytest.raises(ValueError):advance_study(root,executable='must-not-run')
    assert not (root/'runs').exists()


def test_request_reseal_cannot_relabel_captured_physics(setup,tmp_path):
    from whisper.qualification.capture import digest
    root=tmp_path/'study';prepare_study(SupersonicStudy(setup=setup,mach=[2]),root)
    request=json.loads((root/'study.json').read_text());request['mach']=[3]
    (root/'study.json').write_text(json.dumps(request))
    receipt=json.loads((root/'study-receipt.json').read_text());receipt['study_sha256']=digest(root/'study.json')
    (root/'study-receipt.json').write_text(json.dumps(receipt))
    with pytest.raises(ValueError,match='declared'):inspect_study(root)


def test_cancelled_prepare_does_not_publish(setup,tmp_path):
    cancel=threading.Event();cancel.set()
    with pytest.raises(Exception,match='[Cc]ancel'):prepare_study(SupersonicStudy(setup=setup),tmp_path/'study',cancel=cancel)
    assert not (tmp_path/'study').exists()
    assert not list(tmp_path.glob('.supersonic-*'))


def test_full_lifecycle_relocates_resumes_retries_and_exports(canonical,tmp_path,monkeypatch):
    case,_,solver=canonical
    setup=ProjectSetup(mesh=str(case.parent/'mesh.su2'),confirmed_mesh_frame=True,walls=['body'],farfield=['outer'])
    root=tmp_path/'study';prepare_study(SupersonicStudy(setup=setup,mach=[1.5,2],timeout_seconds=10),root)
    monkeypatch.setenv('WHISPER_TEST_UNCONVERGED','1')
    report=advance_study(root,executable=str(solver))
    assert report['points'][0]['status']=='reviewed_failed'
    assert report['points'][0]['numerical_checks']=='failed'
    assert report['points'][0]['coefficients']['lift']==.3
    moved=tmp_path/'moved';shutil.move(root,moved);Path(setup.mesh).unlink()
    monkeypatch.delenv('WHISPER_TEST_UNCONVERGED')
    retry_point(moved,'point-000')
    report=advance_study(moved,executable=str(solver))
    assert report['points'][0]['attempts']==2
    report=advance_study(moved,executable=str(solver))
    assert report['status']=='complete' and report['physical_validation']=='not_assessed'
    assert (moved/'runs/point-000/attempt-001/run/native_case/history.csv').is_file()
    export_csv(moved,tmp_path/'results.csv')
    assert 'not_assessed' in (tmp_path/'results.csv').read_text()
    (moved/'runs/point-000/attempt-001/run/result.json').write_text('{}')
    with pytest.raises(ValueError):inspect_study(moved)


def test_sample_preview_is_bundled_and_lfs_pointer_is_not_cad(tmp_path):
    preview=sample_preview()
    assert preview['units']=='m' and len(preview['curves'])>30
    assert any(c['name'].startswith('vertical_tail') for c in preview['curves'])
    source=tmp_path/preview['step_path'];source.parent.mkdir(parents=True)
    source.write_text('version https://git-lfs.github.com/spec/v1\noid sha256:'+preview['step_sha256'])
    assert find_sample_step(source.parent)==source
    with pytest.raises(ValueError,match='lfs pull'):validate_sample_step(source)
    source.write_bytes(b'not the pinned STEP')
    with pytest.raises(ValueError,match='identity'):validate_sample_step(source)


@pytest.fixture
def desktop():
    import tkinter as tk
    from tkinter import ttk
    from whisper.workbench.supersonic_ui import SupersonicFrame
    try:root=tk.Tk()
    except tk.TclError:pytest.skip('Desktop display is required.')
    root.geometry('1240x850')
    host=SimpleNamespace(_session_loading_allowed=lambda:True,session_busy=False)
    host.notebook=ttk.Notebook(root)
    frame=SupersonicFrame(root,host);frame.pack(fill='both',expand=True)
    try:yield root,frame
    finally:
        frame.destroy();root.destroy();del frame,root;gc.collect()


def pump(root,frame):
    end=time.monotonic()+15
    while frame.running and time.monotonic()<end:
        root.update();time.sleep(.01)
    assert not frame.running


def test_desktop_prepare_reopen_and_failed_open_retains_selection(setup,tmp_path,desktop,monkeypatch):
    root,frame=desktop
    frame.variables['mesh'].set(setup.mesh);frame.frame_confirmed.set(True)
    output=tmp_path/'desktop-study'
    monkeypatch.setattr('tkinter.filedialog.asksaveasfilename',lambda **kw:str(output))
    frame.prepare();pump(root,frame)
    assert frame.study==output and len(frame.table.get_children())==3
    assert frame.report==inspect_study(output)
    monkeypatch.setattr('tkinter.filedialog.askdirectory',lambda **kw:str(tmp_path/'missing'))
    frame.open_study();pump(root,frame)
    assert frame.study==output and 'Error' in frame.message.get()
    assert frame.pending_study is None
    frame.inspect();pump(root,frame)
    assert 'not assessed' in frame.message.get()


def test_desktop_worker_cancel_and_session_ownership(desktop):
    root,frame=desktop
    frame.host.session_busy=True
    assert not frame.launch(lambda:{})
    frame.host.session_busy=False
    event=frame.cancel
    def wait():
        event.wait(5)
        raise ValueError('cancelled fixture')
    assert frame.launch(wait)
    frame.stop();pump(root,frame)
    assert event.is_set() and 'cancelled fixture' in frame.message.get()


def test_navigation_all_workflows_and_sample_geometry_are_reachable(monkeypatch, tmp_path):
    import tkinter as tk
    from whisper.workbench.cfd_ui import CfdUI
    try:root=tk.Tk()
    except tk.TclError:pytest.skip('Desktop display is required.')
    root.geometry('1440x920')
    ui=CfdUI(root)
    try:
        root.update()
        assert len(ui.navigation_buttons)==10
        assert ui.supersonic_frame is None
        from whisper.airframe_sample import sample_mesh_settings
        from whisper.workbench.workflow_ui import AirframeHome
        home = next(child for child in ui.notebook.winfo_children() if isinstance(child, AirframeHome))
        source = tmp_path / 'selected.step'
        source.write_text('ISO-10303-21;\nEND-ISO-10303-21;\n')
        other = tmp_path / 'another.step'
        other.write_bytes(source.read_bytes())
        monkeypatch.setattr(home, 'show_step', lambda path: None)  # Navigation test; no CAD worker.
        monkeypatch.setattr('whisper.workbench.workflow_ui.messagebox.showerror',
                            lambda title, message, **kwargs: pytest.fail(message))
        monkeypatch.setattr('whisper.workbench.workflow_ui.find_sample_step', lambda: source)
        monkeypatch.setattr('whisper.workbench.workflow_ui.validate_sample_step', lambda p: p)
        home.load_sample()
        assert ui.mesh3d_frame.source.get() == str(source)
        assert ui.mesh3d_frame.collect_settings() == sample_mesh_settings()
        assert 'Vulcan preset loaded' in ui.mesh3d_frame.message.get()
        ui.mesh3d_frame.settings['body_size_mm'].set('12')
        home.handoff(other)
        assert ui.mesh3d_frame.settings['body_size_mm'].get() == '12'
        for target,button in ui.navigation_buttons.items():
            button.invoke();root.update_idletasks()
            assert ui.notebook.select()==target
        from whisper.workbench.cfd_parameter_study_ui import open_analysis_tool
        open_analysis_tool(ui, 'shock')
        ui.supersonic_frame.open_wedge()
        assert ui.qualification_frame.benchmark_notebook.index('current')==1
        ui.dimension.set('3D');ui._refresh_tabs()
        ui.supersonic_frame.running=True
        ui.dimension.set('2D');ui._refresh_tabs()
        assert ui.dimension.get()=='3D'
        ui.supersonic_frame.running=False
        for study in (ui.study_frame, ui.mesh_study_frame):
            study.result={'cases': []}
            study.plot_mode.set('Mesh coefficients')
            study.plot()
            assert study.figure_canvas._idle_draw_id is not None
    finally:
        root.destroy()
        pending=root.tk.call('after', 'info')
        del ui,root;gc.collect()
        assert not pending, 'Closed workbench left callbacks queued in Tcl.'


def test_native_supersonic_two_point_smoke(tmp_path):
    executable=os.environ.get('WHISPER_SUPERSONIC_SU2')
    mesh=os.environ.get('WHISPER_SUPERSONIC_MESH')
    if not executable or not mesh:pytest.skip('Set WHISPER_SUPERSONIC_SU2 and WHISPER_SUPERSONIC_MESH for real 3D Mach-study startup checks.')
    setup=ProjectSetup(mesh=mesh,confirmed_mesh_frame=True,iterations=15,cfl=.5)
    root=tmp_path/'native-study'
    prepare_study(SupersonicStudy(setup=setup,mach=[1.5,2],timeout_seconds=60),root)
    for _ in range(2):report=advance_study(root,executable=executable)
    assert all(p['execution']=='completed' for p in report['points'])
    assert all(p['physical_validation']=='not_assessed' for p in report['points'])
    # A coarse fifteen-iteration startup check is deliberately not a convergence claim.
    assert inspect_study(root)==report


def test_resealed_timeout_cannot_disagree_with_study(setup,tmp_path):
    from whisper.qualification.capture import digest
    root=tmp_path/'study';prepare_study(SupersonicStudy(setup=setup,mach=[2]),root)
    request=json.loads((root/'study.json').read_text());request['timeout_seconds']=1
    (root/'study.json').write_text(json.dumps(request))
    receipt=json.loads((root/'study-receipt.json').read_text());receipt['study_sha256']=digest(root/'study.json')
    (root/'study-receipt.json').write_text(json.dumps(receipt))
    with pytest.raises(ValueError,match='timeout'):inspect_study(root)


def test_later_point_preparation_failure_publishes_nothing(setup,tmp_path,monkeypatch):
    import whisper.supersonic as module
    original=module.prepare_3d
    calls=[]
    def fail_second(*args):
        calls.append(args)
        if len(calls)==2:raise ValueError('fixture second-point failure')
        return original(*args)
    monkeypatch.setattr(module,'prepare_3d',fail_second)
    with pytest.raises(ValueError,match='second-point'):prepare_study(SupersonicStudy(setup=setup),tmp_path/'study')
    assert not (tmp_path/'study').exists() and Path(setup.mesh).exists()
    assert not list(tmp_path.glob('.supersonic-*'))


def test_desktop_setup_roundtrip_and_analytical_reference(setup,tmp_path,desktop,monkeypatch):
    root,frame=desktop
    request=SupersonicStudy(setup=setup,mach=[2],alpha_deg=[-2,2])
    request.setup.revision='reviewed-revision'
    source=tmp_path/'input.json';source.write_text(request.model_dump_json())
    saved=tmp_path/'saved.json'
    monkeypatch.setattr('tkinter.filedialog.askopenfilename',lambda **kw:str(source))
    monkeypatch.setattr('tkinter.filedialog.asksaveasfilename',lambda **kw:str(saved))
    frame.load_setup();frame.save_setup()
    assert SupersonicStudy.model_validate_json(saved.read_text())==request
    assert '39.3139' in frame.shock_result.get()
    frame.variables['shock_theta'].set('80');frame.calculate_shock()
    assert 'Detached' in frame.shock_result.get()


def test_native_vulcan_step_identity_opt_in():
    selected=os.environ.get('WHISPER_VULCAN_STEP')
    if not selected:pytest.skip('Set WHISPER_VULCAN_STEP to the hydrated pinned CFD STEP for sample identity acceptance.')
    assert validate_sample_step(selected)==Path(selected).absolute()


@pytest.mark.parametrize('operation', ['prepare','csv'])
def test_new_outputs_cannot_invalidate_retained_captures(setup,tmp_path,operation):
    request=SupersonicStudy(setup=setup,mach=[2])
    root=tmp_path/'study';before=prepare_study(request,root)
    nested=root/'sources/point-000/new-output'
    with pytest.raises(ValueError,match='outside retained'):
        if operation=='prepare':prepare_study(request,nested)
        else:export_csv(root,nested)
    assert not nested.exists() and inspect_study(root)==before


def test_desktop_executes_point_plots_checked_coefficients_and_exports(canonical,tmp_path,desktop,monkeypatch):
    case,_,solver=canonical
    root,frame=desktop
    frame.variables['mesh'].set(str(case.parent/'mesh.su2'))
    frame.variables['walls'].set('body');frame.variables['farfield'].set('outer')
    frame.variables['mach'].set('2');frame.frame_confirmed.set(True)
    study=tmp_path/'desktop-native';csv_path=tmp_path/'desktop.csv'
    outputs=iter([str(study),str(csv_path)])
    monkeypatch.setattr('tkinter.filedialog.asksaveasfilename',lambda **kw:next(outputs))
    frame.prepare();pump(root,frame)
    frame.variables['executable'].set(str(solver));frame.advance();pump(root,frame)
    assert frame.report['status']=='complete'
    assert frame.table.item('point-000','values')[3:5]==('completed','passed')
    frame.plot();root.update()
    windows=[w for w in frame.winfo_children() if hasattr(w,'canvas')]
    assert len(windows)==1 and windows[0].canvas.figure.axes[0].lines
    windows[0].destroy()
    frame.export();pump(root,frame)
    assert csv_path.is_file() and 'not_assessed' in csv_path.read_text()


def test_small_results_view_keeps_scrollbar_and_review_footer(desktop):
    root,frame=desktop
    root.geometry('850x620')
    frame.pages.select(frame.results_page);root.update()
    assert frame.table_scroll.winfo_ismapped() and frame.table_scroll.winfo_height()>5
    assert frame.results_footer.winfo_ismapped() and frame.results_footer.winfo_height()>40
    assert frame.table.winfo_height()>50


def test_repeated_study_roots_release_tk_before_next_worker():
    import tkinter as tk
    import weakref
    from whisper.workbench.supersonic_ui import SupersonicFrame
    try:
        for index in range(5):
            try:root=tk.Tk()
            except tk.TclError:
                if index==0:pytest.skip('Desktop display is required.')
                raise
            frame=SupersonicFrame(root,SimpleNamespace(_session_loading_allowed=lambda:True))
            frame.pack()
            frame.launch(lambda:dict(status='pending',points=[]))
            pump(root,frame)
            frame.destroy();root.destroy()
            frame_ref,root_ref=weakref.ref(frame),weakref.ref(root)
            del frame,root
            assert frame_ref() is None and root_ref() is None
    finally:gc.collect()


def test_airframe_canvas_releases_tk_on_its_owner_thread():
    import tkinter as tk
    import weakref
    from whisper.workbench.workflow_ui import AirframeHome
    try:
        try:root=tk.Tk()
        except tk.TclError:pytest.skip('Desktop display is required.')
        frame=AirframeHome(root,SimpleNamespace(ui_font='DejaVu Sans'))
        frame.pack();root.update()
        frame.destroy();root.destroy()
        frame_ref,root_ref=weakref.ref(frame),weakref.ref(root)
        del frame,root
        assert frame_ref() is None and root_ref() is None
    finally:gc.collect()


@pytest.mark.parametrize('standalone', [False, True])
@pytest.mark.parametrize('drawn', [False, True])
def test_live_iteration_canvas_cancels_redraw_before_window_closes(standalone, drawn):
    import tkinter as tk
    from whisper.workbench.cfd_study_live_ui import StudyIterationsFrame
    try:root=tk.Tk()
    except tk.TclError:pytest.skip('Desktop display is required.')
    frame=StudyIterationsFrame(root, standalone=standalone)
    try:
        frame.pack()
        if drawn:
            root.update()
            frame.canvas.draw_idle()
        redraw, poll = frame.canvas._idle_draw_id, frame.timer
        assert redraw is not None and poll is not None
        frame.destroy()
        pending=root.tk.call('after', 'info')
        assert redraw not in pending and poll not in pending
        assert frame.canvas is None and frame.timer is None
        root.update()
    finally:
        root.destroy();del frame,root;gc.collect()

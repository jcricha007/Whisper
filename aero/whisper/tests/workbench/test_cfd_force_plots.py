"""Saved force reconstruction and live plots agree with the numerical console."""
import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from whisper.workbench.cfd_results import read_result_table, LIFT_NEWTONS, DRAG_NEWTONS
from whisper.workbench.cfd_study_live import LiveSolverFiles


@pytest.mark.parametrize('settings,reference', [
    ('SOLVER= RANS\nREF_DIMENSIONALIZATION= DIMENSIONAL\n', 100),
    ('SOLVER= INC_RANS\nINC_NONDIM= INITIAL_VALUES\nINC_DENSITY_INIT= 1.2\nINC_VELOCITY_INIT= (3,4,0)\n', .165),
    ('SOLVER= INC_RANS\nINC_NONDIM= REFERENCE_VALUES\nINC_DENSITY_REF= 1.1\nINC_VELOCITY_REF= 10\n', .5),
])
def test_saved_old_csv_matches_live_console_without_rewriting(tmp_path, settings, reference):
    from whisper.workbench.cfd_run import parse_config
    path = tmp_path / 'history.csv'
    original = f'Inner_Iter,RefForce,CL,CD\n0,{reference},.2,.05\n1,{reference * 2},-.3,.1\n'
    path.write_text(original)
    (tmp_path / 'case.cfg').write_text(settings)
    live = LiveSolverFiles(tmp_path, config=parse_config(settings))
    live.poll()
    table = read_result_table(path)
    assert table.numeric[LIFT_NEWTONS] == pytest.approx([row['lift_n'] for row in live.rows])
    assert table.numeric[DRAG_NEWTONS] == pytest.approx([row['drag_n'] for row in live.rows])
    assert table.groups()['Lift and drag'] == [LIFT_NEWTONS, DRAG_NEWTONS]
    assert table.groups()['Lift and drag coefficients'] == ['CL', 'CD']
    assert LIFT_NEWTONS not in table.headers
    assert path.read_text() == original


def test_invalid_reference_produces_gaps_and_later_rows_recover(tmp_path):
    path = tmp_path / 'history.csv'
    path.write_text('Inner_Iter,RefForce,CL,CD\n0,nan,.2,.05\n1,-1,.2,.05\n2,100,.2,.05\n')
    table = read_result_table(path, config={'SOLVER': 'RANS'})
    assert all(math.isnan(value) for value in table.numeric[LIFT_NEWTONS][:2])
    assert table.numeric[LIFT_NEWTONS][-1] == 20


@pytest.mark.parametrize('config', [{}, {'SOLVER': 'RANS', 'SYSTEM_MEASUREMENTS': 'US'},
                                     {'SOLVER': 'RANS', 'REF_DIMENSIONALIZATION': 'FREESTREAM_PRESS_EQ_ONE'}])
def test_unknown_scales_are_never_labeled_newtons(tmp_path, config):
    path = tmp_path / 'history.csv'
    path.write_text('Inner_Iter,RefForce,CL,CD\n0,100,.2,.05\n')
    assert LIFT_NEWTONS not in read_result_table(path, config=config).numeric


def test_custom_history_uses_matching_configuration_only(tmp_path):
    path = tmp_path / 'forces.csv'
    path.write_text('Inner_Iter,RefForce,CL,CD\n0,100,.2,.05\n')
    (tmp_path / 'case.cfg').write_text('SOLVER= RANS\nCONV_FILENAME= other\n')
    (tmp_path / 'custom.cfg').write_text('SOLVER= RANS\nCONV_FILENAME= forces\n')
    assert read_result_table(path).numeric[DRAG_NEWTONS] == (5,)
    (tmp_path / 'duplicate.cfg').write_text('SOLVER= RANS\nCONV_FILENAME= forces\n')
    table = read_result_table(path)
    assert DRAG_NEWTONS not in table.numeric
    assert 'multiple matching' in ' '.join(table.warnings)


def test_missing_reference_does_not_guess_force_scale(tmp_path):
    path = tmp_path / 'history.csv'
    path.write_text('Inner_Iter,CL,CD\n0,.2,.05\n')
    table = read_result_table(path, config={'SOLVER': 'RANS'})
    assert DRAG_NEWTONS not in table.numeric
    assert 'requires RefForce' in ' '.join(table.warnings)


def test_live_plot_includes_forces_that_become_available_after_first_row():
    from matplotlib.figure import Figure
    from whisper.workbench.cfd_study_live_ui import StudyIterationsFrame
    frame = SimpleNamespace(axes=Figure().subplots(1, 3),
        reader=SimpleNamespace(rows=[{'iteration': 0, 'cl': .1},
                                    {'iteration': 1, 'cl': .2, 'lift_n': 20, 'drag_n': 5}]),
        cases={}, selected=SimpleNamespace(get=lambda: ''), canvas=Mock())
    StudyIterationsFrame._draw(frame)
    lines = frame.axes[2].lines
    assert [line.get_label() for line in lines] == ['Lift (N)', 'Drag (N)']
    assert math.isnan(lines[0].get_ydata()[0])
    assert lines[0].get_ydata()[1] == 20
    assert lines[1].get_ydata()[1] == 5
    assert frame.axes[2].get_ylabel() == 'Force (N)'


def test_results_panel_defaults_to_newtons_and_exports_derived_forces(tmp_path):
    import tkinter as tk
    from whisper.workbench.cfd_results_ui import ResultTableFrame
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(str(exc))
    root.withdraw()
    try:
        path = tmp_path / 'history.csv'
        path.write_text('Inner_Iter,RefForce,CL,CD\n0,100,.2,.05\n1,200,.3,.1\n')
        frame = ResultTableFrame(root)
        frame._accept_table(read_result_table(path, config={'SOLVER': 'RANS'}))
        assert frame.selected_columns() == [LIFT_NEWTONS, DRAG_NEWTONS]
        assert frame.chart.chart.y_label == 'Force (N)'
        assert 'Lift (N): 60' in frame.metric_text.get()
        output = tmp_path / 'export.csv'
        frame._export_path = lambda *args: output
        frame.export_data()
        assert 'Lift (N)' in output.read_text()
        assert '60.0' in output.read_text()
    finally:
        for widget in root.winfo_children():
            widget.destroy()
        root.destroy()

@pytest.mark.parametrize('text',[
    'SOLVER=RANS\nSOLVER=EULER\n', 'SOLVER=RANS\nsolver=EULER\n',
    'SOLVER=RANS\nmalformed\n', 'SOLVER=RANS\nINC_DENSITY_INIT=1=2\n'])
def test_ambiguous_adjacent_config_never_derives(tmp_path,text):
    path=tmp_path/'history.csv';path.write_text('Inner_Iter,RefForce,CL,CD\n0,100,.2,.05\n')
    (tmp_path/'case.cfg').write_text(text)
    table=read_result_table(path)
    assert LIFT_NEWTONS not in table.numeric
    assert 'configuration' in ' '.join(table.warnings)


def test_case_cfg_does_not_override_another_matching_config(tmp_path):
    path=tmp_path/'history.csv';path.write_text('Inner_Iter,RefForce,CL,CD\n0,100,.2,.05\n')
    for name in ['case.cfg','other.cfg']:(tmp_path/name).write_text('SOLVER=RANS\n')
    assert LIFT_NEWTONS not in read_result_table(path).numeric
    assert read_result_table(path,config={'SOLVER':'RANS'}).numeric[LIFT_NEWTONS]==(20.,)


def test_matching_rows_repeated_header_and_partial_tail(tmp_path):
    path=tmp_path/'history.csv'
    raw='Inner_Iter,RefForce,CL,CD\n0,100,.2,.05\nInner_Iter,RefForce,CL,CD\n0,200,.2,.05\n1,invalid,.3,.1\n2,400,.4,.2\n3,500'
    path.write_text(raw)
    table=read_result_table(path,config={'SOLVER':'RANS'})
    live=LiveSolverFiles(tmp_path,config={'SOLVER':'RANS'});live.poll()
    assert table.numeric[LIFT_NEWTONS][:2]==(20.,40.)
    assert math.isnan(table.numeric[LIFT_NEWTONS][2]) and table.numeric[LIFT_NEWTONS][3]==160.
    assert [row.get('lift_n') for row in live.rows]==[20.,40.,None,160.]
    assert path.read_text()==raw

@pytest.mark.parametrize('config',[
    {'SOLVER':'INC_RANS','INC_NONDIM':'REFERENCE_VALUES','INC_VELOCITY_REF':'-10'},
    {'SOLVER':'INC_RANS','INC_NONDIM':'REFERENCE_VALUES','FLUID_MODEL':'INC_IDEAL_GAS'},
    {'SOLVER':'RANS','SYSTEM_MEASUREMENTS':'unknown'},
    {'SOLVER':'RANS','REF_DIMENSIONALIZATION':'unknown'},
    {'SOLVER':'INC_RANS','INC_DENSITY_INIT':'nan'},
    {'SOLVER':'INC_RANS','INC_VELOCITY_INIT':'(0,0,0)'},
    {'SOLVER':'RANS','SYSTEM_MEASUREMENTS':None},
])
def test_unsupported_or_invalid_scaling_has_no_force_columns(tmp_path,config):
    path=tmp_path/'history.csv';path.write_text('Inner_Iter,RefForce,CL,CD\n0,100,.2,.05\n')
    assert LIFT_NEWTONS not in read_result_table(path,config=config).numeric
    live=LiveSolverFiles(tmp_path,config=config);live.poll()
    assert all('lift_n' not in row for row in live.rows)


def test_ambiguous_normalized_force_headers_refuse_derivation(tmp_path):
    path=tmp_path/'history.csv';path.write_text('Inner_Iter,RefForce,CL,C_L,CD\n0,100,.2,.9,.05\n')
    assert LIFT_NEWTONS not in read_result_table(path,config={'SOLVER':'RANS'}).numeric
    live=LiveSolverFiles(tmp_path,config={'SOLVER':'RANS'});live.poll()
    assert all('lift_n' not in row for row in live.rows)


def test_live_selection_prefers_exact_monitor_config_and_standalone_fallback(tmp_path,monkeypatch):
    from whisper.workbench import cfd_study_live_ui as view
    base=dict(directory=str(tmp_path),wall_config={'SOLVER':'RANS'})
    for extra,expected in [({},1.),({'force_config':{}},None),({'force_config':{'SOLVER':'RANS','SYSTEM_MEASUREMENTS':'US'}},None)]:
        frame=SimpleNamespace(cases={'case':dict(base,**extra)},selected=SimpleNamespace(get=lambda:'case'),
            forces=SimpleNamespace(set=lambda value:None),wall_frame=None,_console=lambda *a,**k:None,
            _draw=lambda:None,refresh=lambda:None)
        view.StudyIterationsFrame._select(frame)
        assert frame.reader.force_multiplier==expected


def test_exact_emitted_transient_config_in_monitor_no_process(tmp_path,monkeypatch):
    import threading,time
    from whisper.workbench import cfd_study_run as runner
    from whisper.workbench.cfd_study_live import force_config_for_monitor
    events=[]
    self=SimpleNamespace(executable='unused',execution_mode='serial',mpi=None,processes=1,threads=1,
        emit=events.append,cancel=threading.Event(),check=lambda:None,options=SimpleNamespace(case_timeout_s=10))
    monkeypatch.setattr(runner,'build_su2_command',lambda *a,**k:['never-run'])
    monkeypatch.setattr(runner.subprocess,'Popen',lambda *a,**k:SimpleNamespace(poll=lambda:0,returncode=0))
    monkeypatch.setattr(runner,'stop_process_tree',lambda process:None)
    monkeypatch.setattr(runner,'read_history',lambda *a,**k:[])
    config='SOLVER=INC_RANS\nTIME_STEP=.1\nTIME_ITER=10\nMAX_TIME=1\nINC_DENSITY_INIT=1.2\nINC_VELOCITY_INIT=(3,4,0)\n'
    runner.Su2StudyBackend._transient_solve(self,tmp_path,config,SimpleNamespace(level=0,nodes=4,cells=1),SimpleNamespace(name='case'),1,time.monotonic(),0)
    assert (tmp_path/'case.cfg').read_text()==config
    assert events[0]['solver_started']['force_config']==force_config_for_monitor(config)
    assert force_config_for_monitor(config+'SOLVER=EULER\n')=={}


def test_steady_monitor_uses_exact_emitted_config_ast():
    import ast,inspect
    from whisper.workbench import cfd_study_run as runner
    tree=ast.parse(inspect.getsource(runner))
    method=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='_solve_attempt')
    calls=[n for n in ast.walk(method) if isinstance(n,ast.Call)]
    assert any(isinstance(n.func,ast.Name) and n.func.id=='force_config_for_monitor' and ast.unparse(n.args[0])=='emitted_config' for n in calls)
    assert any(isinstance(n.func,ast.Attribute) and n.func.attr=='write_text' and ast.unparse(n.args[0])=='emitted_config' for n in calls)


def test_strict_parser_and_vector_refusal():
    from whisper.workbench.cfd_study_live import parse_force_config,force_reference_multiplier
    assert parse_force_config('% comment\nSOLVER = RANS % note\n')=={'SOLVER':'RANS'}
    assert force_reference_multiplier({'SOLVER':'RANS','solver':'EULER'}) is None
    assert force_reference_multiplier({'SOLVER':'INC_RANS','INC_VELOCITY_INIT':'3,4,0'}) is None


def test_discovery_budgets_and_explicit_config_bypass(tmp_path):
    path=tmp_path/'history.csv';path.write_text('Inner_Iter,RefForce,CL,CD\n0,100,.2,.05\n')
    for i in range(65):(tmp_path/f'{i}.cfg').write_text('SOLVER=RANS\n')
    table=read_result_table(path)
    assert LIFT_NEWTONS not in table.numeric and '64 files' in ' '.join(table.warnings)
    assert read_result_table(path,config={'SOLVER':'RANS'}).numeric[LIFT_NEWTONS]==(20.,)


def test_adjacent_symlink_configuration_is_not_followed(tmp_path):
    path=tmp_path/'history.csv';path.write_text('Inner_Iter,RefForce,CL,CD\n0,100,.2,.05\n')
    target=tmp_path/'outside.txt';target.write_text('SOLVER=RANS\n')
    try:(tmp_path/'case.cfg').symlink_to(target)
    except OSError:pytest.skip('Symlink privilege unavailable')
    table=read_result_table(path)
    assert LIFT_NEWTONS not in table.numeric and 'unreadable' in ' '.join(table.warnings)

@pytest.mark.parametrize('header,row',[
    ('Inner_Iter,CL,RefForce,CD','1,.4,200,.1'),
    ('Inner_Iter,RefForce,CL,CL','1,200,.4,.1'),
    ('Inner_Iter,RefForce,C_L,CL','1,200,.4,.1'),
])
def test_changed_history_header_stops_saved_and_live_mapping(tmp_path,header,row):
    path=tmp_path/'history.csv';original='Inner_Iter,RefForce,CL,CD\n0,100,.2,.05\n'
    path.write_text(original)
    live=LiveSolverFiles(tmp_path,config={'SOLVER':'RANS'});live.poll()
    assert live.rows[-1]['lift_n']==20
    with path.open('a') as stream:stream.write(header+'\n'+row+'\n')
    live.poll()
    assert live.header_error and not live.rows and live.force_multiplier is None
    with path.open('a') as stream:stream.write('2,300,.5,.2\n')
    live.poll();assert not live.rows
    with pytest.raises(ValueError,match='header'):read_result_table(path,config={'SOLVER':'RANS'})
    assert path.read_text().startswith(original)

@pytest.mark.parametrize('config',[
    {'SOLVER':'RANS','system_measurements':'US'},
    {'SOLVER':'RANS','ref_dimensionalization':'FREESTREAM_PRESS_EQ_ONE'},
    {'SOLVER':'INC_RANS','inc_nondim':'UNKNOWN'},
    {'SOLVER':'INC_RANS','inc_density_init':'999'},
])
def test_noncanonical_explicit_config_keys_never_use_defaults(tmp_path,config):
    path=tmp_path/'history.csv';path.write_text('Inner_Iter,RefForce,CL,CD\n0,100,.2,.05\n')
    assert LIFT_NEWTONS not in read_result_table(path,config=config).numeric
    live=LiveSolverFiles(tmp_path,config=config);live.poll()
    assert live.force_multiplier is None and 'lift_n' not in live.rows[-1]


def test_configuration_cache_stamp_tracks_change_add_and_delete(tmp_path):
    from whisper.workbench.cfd_results import force_config_stamp
    path=tmp_path/'history.csv';path.write_text('unchanged')
    cfg=tmp_path/'case.cfg'
    absent=force_config_stamp(path)
    cfg.write_text('SOLVER=RANS\nSYSTEM_MEASUREMENTS=SI\n');si=force_config_stamp(path)
    cfg.write_text('SOLVER=RANS\nSYSTEM_MEASUREMENTS=US\n');us=force_config_stamp(path)
    assert absent!=si and si!=us
    cfg.unlink();assert force_config_stamp(path)==absent


def test_configuration_cache_stamp_detects_content_with_identical_metadata(tmp_path, monkeypatch):
    from pathlib import Path
    from whisper.workbench.cfd_results import force_config_stamp
    path = tmp_path / 'history.csv'
    cfg = tmp_path / 'case.cfg'
    cfg.write_text('SOLVER=RANS\nSYSTEM_MEASUREMENTS=SI\n')
    original_lstat = Path.lstat
    frozen = cfg.lstat()
    monkeypatch.setattr(Path, 'lstat', lambda self, *a, **kw:
                        frozen if self == cfg else original_lstat(self, *a, **kw))
    si = force_config_stamp(path)
    assert force_config_stamp(path) == si
    cfg.write_text('SOLVER=RANS\nSYSTEM_MEASUREMENTS=US\n')
    assert cfg.lstat() == frozen
    assert force_config_stamp(path) != si


@pytest.mark.parametrize('kind', ['oversized', 'directory', 'symlink'])
def test_configuration_cache_stamp_never_reads_inadmissible_inputs(tmp_path, monkeypatch, kind):
    from whisper import captured_project_setup
    from whisper.workbench.cfd_results import force_config_stamp
    cfg = tmp_path / 'case.cfg'
    if kind == 'oversized':
        cfg.write_bytes(b'x' * (1024 * 1024 + 1))
    elif kind == 'directory':
        cfg.mkdir()
    else:
        target = tmp_path / 'target'
        target.write_text('secret')
        try:
            cfg.symlink_to(target)
        except OSError as exc:
            pytest.skip(str(exc))
    def forbidden(*args):
        raise AssertionError('inadmissible configuration was read')
    monkeypatch.setattr(captured_project_setup, '_read', forbidden)
    assert force_config_stamp(tmp_path / 'history.csv')


def test_results_panel_reloads_configuration_only_changes(tmp_path):
    import tkinter as tk,time
    from whisper.workbench.cfd_results_ui import ResultTableFrame
    try:root=tk.Tk()
    except tk.TclError as exc:pytest.skip(str(exc))
    root.withdraw()
    try:
        path=tmp_path/'history.csv';path.write_text('Inner_Iter,RefForce,CL,CD\n0,100,.2,.05\n')
        cfg=tmp_path/'case.cfg';cfg.write_text('SOLVER=RANS\nSYSTEM_MEASUREMENTS=SI\n')
        frame=ResultTableFrame(root)
        def load():
            frame.load(path)
            deadline=time.monotonic()+5
            while frame._loading and time.monotonic()<deadline:root.update();time.sleep(.01)
            assert not frame._loading and frame.table is not None
        load();assert frame.table.numeric[LIFT_NEWTONS]==(20.,)
        cfg.write_text('SOLVER=RANS\nSYSTEM_MEASUREMENTS=US\n')
        load();assert LIFT_NEWTONS not in frame.table.numeric
        cfg.unlink();load();assert LIFT_NEWTONS not in frame.table.numeric
        cfg.write_text('SOLVER=RANS\n');load();assert frame.table.numeric[LIFT_NEWTONS]==(20.,)
        (tmp_path/'other.cfg').write_text('SOLVER=RANS\n');load();assert LIFT_NEWTONS not in frame.table.numeric
    finally:
        for child in root.winfo_children():child.destroy()
        root.destroy()


def test_results_load_cache_requeues_cfg_only_change_without_tk(tmp_path,monkeypatch):
    import queue
    from whisper.workbench import cfd_results_ui as view
    path=tmp_path/'history.csv';path.write_text('Inner_Iter,RefForce,CL,CD\n0,100,.2,.05\n')
    cfg=tmp_path/'case.cfg';cfg.write_text('SOLVER=RANS\nSYSTEM_MEASUREMENTS=SI\n')
    class InlineThread:
        def __init__(self,*,target,daemon):self.target=target
        def start(self):self.target()
    monkeypatch.setattr(view.threading,'Thread',InlineThread)
    frame=SimpleNamespace(table=read_result_table(path),path=path,_wall_only=False,_signature=None,
        _generation=0,_loading=False,_events=queue.Queue(),_poll_id=1,message=Mock(),on_loaded=None)
    view.ResultTableFrame.load(frame,path)
    _,table,signature,_=frame._events.get_nowait();assert LIFT_NEWTONS in table.numeric
    frame.table=table;frame._signature=signature
    view.ResultTableFrame.load(frame,path);assert frame._events.empty()
    cfg.write_text('SOLVER=RANS\nSYSTEM_MEASUREMENTS=US\n')
    view.ResultTableFrame.load(frame,path)
    _,table,new_signature,_=frame._events.get_nowait()
    assert new_signature!=signature and LIFT_NEWTONS not in table.numeric


def test_wall_source_paths_cache_remains_stable_after_poll(tmp_path,monkeypatch):
    import queue
    from whisper.workbench import cfd_results_ui as view
    path=tmp_path/'wall.vtu';path.write_text('fixture')
    source=tmp_path/'wall-piece.vtu';source.write_text('piece')
    table=SimpleNamespace(path=path,source_paths=(source,))
    frame=SimpleNamespace(table=table,path=path,_wall_only=False,_keep_last=False,_signature=None,
        _generation=0,_loading=False,_events=queue.Queue(),_poll_id=1,message=Mock(),on_loaded=None)
    frame._accept_table=lambda result,**kw:setattr(frame,'table',result)
    frame.after=lambda *a:1
    frame._poll=lambda:view.ResultTableFrame._poll(frame)
    class InlineThread:
        def __init__(self,*,target,daemon):self.target=target
        def start(self):self.target()
    monkeypatch.setattr(view.threading,'Thread',InlineThread)
    calls=[]
    monkeypatch.setattr(view,'read_result_table',lambda p:(calls.append(p) or table))
    view.ResultTableFrame.load(frame,path)
    view.ResultTableFrame._poll(frame)
    assert len(calls)==1 and len(frame._signature)==3 and frame._signature[1]==()
    view.ResultTableFrame.load(frame,path)
    assert len(calls)==1 and frame._events.empty()
    source.write_text('piece changed')
    view.ResultTableFrame.load(frame,path)
    assert len(calls)==2

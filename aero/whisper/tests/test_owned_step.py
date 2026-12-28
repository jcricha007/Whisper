"""Fake trusted worker only; never imports Gmsh/NumPy or runs a mesher."""
from dataclasses import asdict
import hashlib,json,queue,threading
from pathlib import Path
from types import SimpleNamespace
import pytest
from test_mesh_capsule import STEP,facts
from test_preparation_3d import MESH
from whisper import owned_step as api,mesh_capsule as pure
from whisper.captured_project_setup import _encoded
from whisper.workbench.cfd_mesh3d import Mesh3dSettings


def sha(raw):return hashlib.sha256(raw).hexdigest()


def test_incompatible_owner_points_to_current_windows_mesh_extra(monkeypatch):
    import oxcart_owned_process
    monkeypatch.setattr(oxcart_owned_process, 'MESH_API_VERSION', 99)
    with pytest.raises(RuntimeError, match=r'oxcart-owned-process 0\.3\.1.*windows-mesh'):
        api.owner_api()


_real_mesh_limits = api.mesh_limits


@pytest.mark.parametrize('seconds,expected', [(3600.0,3600),(123,123),(123.25,124),(.25,1)])
def test_mesh_launch_uses_real_integer_cpu_limit(owned,tmp_path,monkeypatch,seconds,expected):
    pytest.importorskip('oxcart_owned_process.mesh_process')
    monkeypatch.setattr(api,'mesh_limits',_real_mesh_limits)
    settings=asdict(Mesh3dSettings(max_seconds=seconds))
    outcome=api.execute_step(owned[0],tmp_path/'evidence',settings=settings)
    timeout,limits=owned[1][0]
    assert timeout==seconds
    assert type(limits.cpu_seconds) is int and limits.cpu_seconds==expected
    assert outcome['report']['result']['settings']==settings
    assert owned[2][0].closed


@pytest.mark.parametrize('seconds',[True,False,0,-1,float('nan'),float('inf'),604800.01,'120',None])
def test_mesh_cpu_limit_rejects_invalid_time(seconds):
    pytest.importorskip('oxcart_owned_process.mesh_process')
    with pytest.raises(ValueError):
        _real_mesh_limits(seconds)


@pytest.fixture
def owned(tmp_path,monkeypatch):
    source=tmp_path/'source.step';source.write_bytes(STEP);calls=[];owners=[]
    def runtime(root,checkpoint):
        checkpoint();request=(root/'request.json').read_bytes()
        descriptor=dict(protocol=1,kind='whisper-owned-mesh-runtime',python_version='3.12.10',executable=r'C:\Python\python.exe',executable_sha256='1'*64,
            versions=dict(gmsh='4.15.2',numpy='2.3.5',whisper='test'),files=[dict(path=r'C:\Python\python312.dll',sha256='2'*64)],source_files=[dict(path=r'C:\Python\Lib\gmsh.py',sha256='3'*64)],
            import_roots={k:'C:/Python/'+k for k in ('stdlib','stdlib_dlls','site','whisper','gmsh_dll')},worker_files=list(pure.WORKER_FILES))
        raw=_encoded(descriptor);(root/'runtime.json').write_bytes(raw)
        gate=dict(protocol=1,runtime_sha256=sha(raw),inputs={name:sha((root/name).read_bytes()) for name in pure.FIXED_INPUTS})
        (root/'gate.json').write_bytes(_encoded(gate));(root/'bootstrap.py').write_bytes(b'# synthetic bootstrap, never executed')
        return SimpleNamespace(root=str(root))
    class Owner:
        def __init__(self,plan,*,timeout_seconds,limits,pre_resume,pre_import):
            calls.append((timeout_seconds,limits));owners.append(self);self.closed=False
            pre_resume();pre_import();root=Path(plan.root);req=json.loads((root/'request.json').read_bytes())
            payload=dict(reference_length_m=2.,definition='max_bbox_extent',units='m')
            if req['operation']=='mesh3d':
                raw=MESH.replace('body',req['settings']['wall_marker']).replace('outer',req['settings']['farfield_marker']).encode()
                from whisper.mesh_inspection import inspect_mesh_bytes
                r=inspect_mesh_bytes(raw);topology=dict(dimension=3,nodes=r['nodes'],cells=r['cells'],markers={m['name']:m['element_count'] for m in r['markers']})
                metadata=dict(status='completed',job_id=req['job_id'],mesh_sha256=sha(raw),settings=req['settings'],source={'sha256':req['source_sha256']},topology=topology,minimum_signed_quality=.2,warnings=[])
                meta=_encoded(metadata);(root/'outputs/mesh.su2').write_bytes(raw);(root/'outputs/mesh_metadata.json').write_bytes(meta)
                payload=dict(mesh_path='outputs/mesh.su2',mesh_sha256=sha(raw),metadata_sha256=sha(meta))
            result=dict(protocol=1,operation=req['operation'],job_id=req['job_id'],request_sha256=sha((root/'request.json').read_bytes()),source_sha256=req['source_sha256'],settings=req['settings'],status='completed',payload=payload,error='')
            (root/'outputs/result.json').write_bytes(_encoded(result));(root/'stdout.log').write_bytes(b'synthetic worker');(root/'stderr.log').write_bytes(b'')
            self.finished=True;self.termination=facts()
        def close(self):self.closed=True
        def cancel(self):pass
    monkeypatch.setattr(api,'prepare_runtime',runtime);monkeypatch.setattr(api,'owner_api',lambda:Owner)
    monkeypatch.setattr(api,'mesh_limits',lambda seconds,threads=1:SimpleNamespace(cpu_seconds=seconds))
    monkeypatch.setattr('whisper.mesh_runtime.verify_mesh_runtime',lambda *a,**k:True)
    monkeypatch.setattr('subprocess.Popen',lambda *a,**k:pytest.fail('No process allowed'))
    return source,calls,owners


@pytest.mark.parametrize('operation',['measure_step','mesh3d'])
def test_captured_operation_result_and_settings(owned,tmp_path,operation):
    source,calls,owners=owned;settings=asdict(Mesh3dSettings(threads=3,max_seconds=123)) if operation=='mesh3d' else None
    outcome=api.execute_step(source,tmp_path/'evidence',operation=operation,settings=settings)
    assert outcome['report']['integrity']=='passed' and source.read_bytes()==STEP
    assert outcome['report']['result']['settings']==settings
    assert calls[0][0]==(123 if settings else 120) and calls[0][1].cpu_seconds==calls[0][0]
    assert owners[0].closed


def test_export_exact_mesh_distinct_root_no_clobber(owned,tmp_path):
    result=api.execute_step(owned[0],tmp_path/'evidence',settings=asdict(Mesh3dSettings()))
    path=api.export_step_mesh(result,tmp_path/'export')
    assert path.read_bytes()==(tmp_path/'evidence/outputs/mesh.su2').read_bytes()
    with pytest.raises(FileExistsError):api.export_step_mesh(result,tmp_path/'export')
    with pytest.raises(ValueError):api.export_step_mesh(result,tmp_path/'evidence/nested')
    assert len(owned[1])==1


def test_unresolved_legacy_and_precancel_never_launch(owned,tmp_path):
    settings=asdict(Mesh3dSettings());settings['body_size_fraction']=.03
    with pytest.raises(ValueError):api.execute_step(owned[0],tmp_path/'bad',settings=settings)
    cancel=threading.Event();cancel.set()
    with pytest.raises(InterruptedError):api.execute_step(owned[0],tmp_path/'cancelled',operation='measure_step',cancel=cancel)
    assert not owned[1] and not (tmp_path/'bad').exists()


def test_cleanup_precedes_terminal_io_failure(owned,tmp_path,monkeypatch):
    original=api._once
    def fail(path,raw):
        if path.name=='terminal.json':raise OSError('disk full')
        return original(path,raw)
    monkeypatch.setattr(api,'_once',fail)
    with pytest.raises(OSError):api.execute_step(owned[0],tmp_path/'evidence',operation='measure_step')
    assert owned[2][0].closed


def test_draft_lease_defers_deletion_until_owned_cleanup():
    from whisper.workbench.cfd_mesh_drafts import MeshDraftStore
    store=MeshDraftStore('test');root=store.begin();(root/'sentinel').write_bytes(b'keep')
    release=store.lease();store.close()
    assert root.exists()
    with pytest.raises(ValueError):store.begin()
    release();release();assert not root.exists()


def test_task_close_keeps_lease_until_finished():
    from whisper.workbench.cfd_mesh_drafts import MeshDraftStore
    store=MeshDraftStore('test');root=store.begin();release=threading.Event()
    task=api.StepTask(lambda cancel:release.wait(2),release=store.lease());task.start()
    task.cancel();store.close();assert root.exists() and task.poll() is None
    release.set();task.thread.join(3)
    assert task.poll()==0 and not root.exists()


def test_changed_confirmed_source_refuses_before_stage(owned,tmp_path):
    source=owned[0];identity=api.source_identity(source);source.write_bytes(STEP+b'\n')
    with pytest.raises(ValueError,match='changed since confirmation'):
        api.execute_step(source,tmp_path/'evidence',operation='measure_step',expected_source_identity=identity)
    assert not (tmp_path/'evidence').exists() and not owned[1]


def test_cli_owned_mesh_and_measure(owned,tmp_path,monkeypatch):
    from typer.testing import CliRunner
    from whisper import cli
    monkeypatch.setattr(cli,'_owned_step_platform',lambda:True)
    result=CliRunner().invoke(cli.app,['mesh3d',str(owned[0]),'--output',str(tmp_path/'export'),'--evidence-dir',str(tmp_path/'evidence')])
    assert result.exit_code==0,result.output
    assert (tmp_path/'export/mesh.su2').is_file() and 'not assessed' in result.output
    result=CliRunner().invoke(cli.app,['measure-step',str(owned[0]),'--evidence-dir',str(tmp_path/'measure')])
    assert result.exit_code==0,result.output
    assert '2.0 m' in result.output and 'no settings changed' in result.output


def test_cli_missing_evidence_and_overlap_never_launch(owned,tmp_path,monkeypatch):
    from typer.testing import CliRunner
    from whisper import cli
    monkeypatch.setattr(cli,'_owned_step_platform',lambda:True)
    for args in [[],['--evidence-dir',str(tmp_path/'export')]]:
        result=CliRunner().invoke(cli.app,['mesh3d',str(owned[0]),'--output',str(tmp_path/'export'),*args])
        assert result.exit_code==2,result.output
    assert not owned[1] and not (tmp_path/'export').exists()


def test_pending_write_failure_waits_for_cleanup(owned,tmp_path,monkeypatch):
    seen=[]
    class Pending:
        def __init__(self,*args,**kwargs):
            self.status=SimpleNamespace(state='unresolved');self.count=0;self.cancelled=False
            self.termination=facts(status='cancelled',return_code=None,root_exited=False)
        @property
        def finished(self):self.count+=1;return self.count>=3
        def cancel(self):self.cancelled=True;seen.append('cancel')
        def close(self):assert self.count>=3 and self.cancelled;seen.append('closed')
    monkeypatch.setattr(api,'owner_api',lambda:Pending)
    original=api._once
    def write(path,raw):
        if path.name=='ownership-pending.json':raise OSError('disk error')
        original(path,raw)
    monkeypatch.setattr(api,'_once',write)
    with pytest.raises(RuntimeError,match='cleanup completed'):
        api.execute_step(owned[0],tmp_path/'pending',operation='measure_step')
    assert seen[-1]=='closed' and (tmp_path/'pending/terminal.json').is_file()


def test_source_inside_draft_survives_close_until_worker_done(tmp_path):
    from whisper.workbench.cfd_mesh_drafts import MeshDraftStore
    store=MeshDraftStore();directory=store.begin();source=directory/'selected.step';source.write_bytes(STEP)
    release=store.lease();entered=threading.Event();finish=threading.Event()
    def work(cancel):
        entered.set();finish.wait(4);assert source.read_bytes()==STEP
    task=api.StepTask(work,release=release);task.start();assert entered.wait(1)
    store.close();assert source.is_file()
    finish.set();task.thread.join(2)
    assert task.done.is_set() and task.error is None and not source.exists()


def test_diagnostics_queue_is_single_coalesced_snapshot():
    channel=queue.Queue(maxsize=1)
    for count in range(100):api.coalesce_progress(channel,dict(stdout='tail',stderr='',stdout_bytes=count,stderr_bytes=0))
    assert channel.qsize()==1 and channel.get_nowait()['stdout_bytes']==99


@pytest.mark.parametrize('execution,integrity',[('failed','passed'),('cancelled','passed'),('timed_out','passed'),('completed','failed')])
def test_cli_completed_payload_is_not_success_without_execution_and_integrity(tmp_path,monkeypatch,execution,integrity):
    from whisper import cli
    from typer.testing import CliRunner
    monkeypatch.setattr(cli,'_owned_step_platform',lambda:True)
    monkeypatch.setattr(api,'execute_step',lambda *a,**k:dict(report=dict(execution=execution,integrity=integrity,result=dict(status='completed',payload=dict(reference_length_m=2.)))))
    result=CliRunner().invoke(cli.app,['measure-step',str(tmp_path/'input.step'),'--evidence-dir',str(tmp_path/'evidence')])
    assert result.exit_code==2 and 'MEASUREMENT BLOCKED' in result.output
    assert 'STEP maximum bounding-box extent:' not in result.output


@pytest.mark.parametrize("exception",[RuntimeError,ValueError,OSError,AttributeError])
def test_delivery_exception_retains_live_authority_without_tk(exception):
    from whisper.workbench.cfd_mesh3d_ui import Mesh3dFrame
    task=SimpleNamespace(cancel=lambda:seen.append('cancel'))
    seen=[]
    def fail():raise exception('destroyed delivery')
    panel=SimpleNamespace(process=task,host=SimpleNamespace(run_process=task),_deliver_owned_step=fail,timer='old',cancelled=False)
    Mesh3dFrame._poll_owned_step(panel)
    assert seen==['cancel'] and panel.process is task and panel.host.run_process is task
    assert panel.cancelled and panel.timer is None

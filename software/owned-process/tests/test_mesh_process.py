"""Fixed mesher command/handshake unit tests. No native meshing or subprocesses."""
import io
import json
import time
from hashlib import sha256
from pathlib import Path
import pytest
from oxcart_owned_process import mesh_process as m


def digest(path):return sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def setup(tmp_path,monkeypatch):
    root=tmp_path/'run';root.mkdir()
    exe=tmp_path/'python.exe';exe.write_bytes(b'admitted fixture')
    for name in ('bootstrap.py','gate.json'):(root/name).write_bytes(b'fixed fixture')
    plan=m.MeshLaunchPlan(str(root),str(exe),digest(exe),digest(root/'gate.json'),digest(root/'bootstrap.py'),())
    trace=[];state={'hello':dict(protocol=1,pid=123,gate_sha256=plan.gate_sha256)}
    class Pin:
        def __init__(self,path):trace.append(('pin',path.name))
        def close(self):trace.append(('unpin',))
    class Job:
        def __init__(self,limits,active_process_limit):
            assert active_process_limit==2;self.handle=1
        def verify_launcher(self,p):trace.append(('launcher',))
        def verify_worker_pid(self,pid):
            assert pid==123;trace.append(('worker',pid))
        def active_processes(self):return 0
        def terminate(self):trace.append(('terminate',))
        def close(self):self.handle=None
    class Input(io.BytesIO):
        def write(self,b):trace.append(('stdin',b));return super().write(b)
    class Process:
        def __init__(self,args,**kwargs):
            trace.append(('argv',args,kwargs['cwd']))
            line=state.get('raw',json.dumps(state['hello']).encode()+b'\n')
            self.stdout=io.BytesIO(line+b'done\n');self.stderr=io.BytesIO();self.stdin=Input()
        def resume(self):trace.append(('resume',))
        def poll(self):return 0
        def wait(self,timeout):return 0
        def close(self):pass
    monkeypatch.setattr(m,'_windows_available',lambda:True)
    monkeypatch.setattr(m,'_RuntimePin',Pin);monkeypatch.setattr(m,'_WindowsJob',Job)
    monkeypatch.setattr(m,'SuspendedProcess',Process)
    return plan,trace,state


def finish(owner):
    deadline=time.monotonic()+4
    while not owner.finished and time.monotonic()<deadline:time.sleep(.005)
    assert owner.finished,owner.status
    owner.close();return owner.termination


def test_fixed_launch_gate_and_runtime_lifetime(setup):
    plan,trace,_=setup
    owner=m.OwnedMeshProcess(plan,pre_resume=lambda:trace.append(('pre_resume',)),pre_import=lambda:trace.append(('pre_import',)))
    terminal=finish(owner)
    assert terminal['status']=='completed' and terminal['cleanup_verified'] and terminal['runtime_unchanged']
    assert next(x[1] for x in trace if x[0]=='argv')==[plan.executable,'-I','-S','-B','bootstrap.py']
    keys=[x[0] for x in trace]
    assert keys.index('pre_resume')<keys.index('resume')<keys.index('worker')<keys.index('pre_import')<keys.index('stdin')<keys.index('unpin')
    assert ('stdin',b'GO\n') in trace


@pytest.mark.parametrize('hello',[{},dict(protocol=True,pid=123,gate_sha256='0'*64),dict(protocol=1,pid=123,gate_sha256='0'*64),dict(protocol=1,pid=True,gate_sha256='0'*64)])
def test_bad_handshake_never_gets_go(setup,hello):
    plan,trace,state=setup;state['hello']=hello
    terminal=finish(m.OwnedMeshProcess(plan))
    assert terminal['status']!='completed' and terminal['cleanup_verified']
    assert not any(x[0]=='stdin' for x in trace)


@pytest.mark.parametrize('raw',[b'not json\n',b'x'*4097,b''])
def test_bounded_handshake(setup,raw):
    plan,trace,state=setup;state['raw']=raw
    terminal=finish(m.OwnedMeshProcess(plan))
    assert terminal['status']!='completed'
    assert not any(x[0]=='stdin' for x in trace)


def test_changed_gate_before_resume_never_runs(setup):
    plan,trace,_=setup
    owner=m.OwnedMeshProcess(plan,pre_resume=lambda:(Path(plan.root)/'gate.json').write_bytes(b'changed'))
    terminal=finish(owner)
    assert not any(x[0] in ('resume','stdin') for x in trace)
    assert not terminal['runtime_unchanged']


def test_preimport_refusal_no_go(setup):
    plan,trace,_=setup
    def refuse():raise ValueError('source changed')
    terminal=finish(m.OwnedMeshProcess(plan,pre_import=refuse))
    assert terminal['status']=='failed' and terminal['cleanup_verified']
    assert not any(x[0]=='stdin' for x in trace)


def test_plan_refusals(setup):
    plan,_,_=setup
    with pytest.raises(ValueError):m.MeshLaunchPlan(plan.root,plan.executable,plan.executable_sha256,plan.gate_sha256,plan.bootstrap_sha256,[])
    with pytest.raises(ValueError):m.MeshLaunchPlan(plan.root,plan.executable,plan.executable_sha256,plan.gate_sha256,plan.bootstrap_sha256,(m.MeshRuntimeFile(plan.executable,plan.executable_sha256),))
    with pytest.raises(ValueError):m.OwnedMeshProcess(plan,timeout_seconds=True)
    with pytest.raises(ValueError):m.MeshProcessLimits(entries=8193)


def test_additive_capability(monkeypatch):
    import oxcart_owned_process as package
    package.require_compatible();package.require_mesh_compatible()
    monkeypatch.setattr(package,'__version__','0.1.0');package.require_compatible()
    with pytest.raises(RuntimeError):package.require_mesh_compatible()
    monkeypatch.setattr(package,'__version__','0.2.0');monkeypatch.setattr(package,'MESH_API_VERSION',True)
    with pytest.raises(RuntimeError):package.require_mesh_compatible()


def test_duplicate_ready_keys_refused(setup):
    plan,trace,state=setup
    state['raw']=('{"protocol":0,"protocol":1,"pid":123,"gate_sha256":"'+plan.gate_sha256+'"}\n').encode()
    terminal=finish(m.OwnedMeshProcess(plan))
    assert terminal['status']!='completed'
    assert not any(x[0]=='stdin' for x in trace)


def test_worker_outside_job_refused(setup,monkeypatch):
    plan,trace,_=setup
    def refuse(self,pid):raise OSError('not contained')
    monkeypatch.setattr(m._WindowsJob,'verify_worker_pid',refuse)
    terminal=finish(m.OwnedMeshProcess(plan))
    assert terminal['status']=='failed'
    assert not any(x[0]=='stdin' for x in trace)


def test_cancel_before_import_gate(setup):
    plan,trace,_=setup
    import threading
    at_gate=threading.Event();release=threading.Event()
    def guard():at_gate.set();assert release.wait(3)
    owner=m.OwnedMeshProcess(plan,pre_import=guard)
    assert at_gate.wait(3)
    owner.cancel();release.set()
    terminal=finish(owner)
    assert terminal['status']=='cancelled' and terminal['runtime_unchanged']
    assert not any(x[0]=='stdin' for x in trace)


def test_exact_threads_not_silently_clamped(setup,monkeypatch):
    plan,trace,_=setup
    from dataclasses import replace
    monkeypatch.setenv('OMP_NUM_THREADS','28')
    owner=m.OwnedMeshProcess(replace(plan,threads=8))
    assert finish(owner)['status']=='completed'
    assert __import__('os').environ['OMP_NUM_THREADS']=='28'
    parent=Path(plan.root)/'other';parent.mkdir()
    env=m._environment(parent,8)
    assert env['OMP_NUM_THREADS']==env['OMP_THREAD_LIMIT']==env['OPENBLAS_NUM_THREADS']=='8'


def test_live_tail_bounded_and_not_completion_authority(setup):
    plan,_,_=setup
    owner=m.OwnedMeshProcess(plan);finish(owner)
    with owner._lock:owner._captures=[bytearray(b'x'*12000),bytearray(b'y'*9000)]
    tail=owner.diagnostic_tail
    assert tail['stdout_bytes']==12000 and tail['stderr_bytes']==9000
    assert tail['stdout']=='x'*8192 and tail['stderr']=='y'*8192
    assert 'cleanup_verified' not in tail

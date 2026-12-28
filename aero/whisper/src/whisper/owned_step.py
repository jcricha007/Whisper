"""Explicit owned STEP operations; no native imports during open or inspection."""
from dataclasses import asdict
import hashlib
import json
import math
import queue
from pathlib import Path
import signal
import threading
import time
import uuid
from .capacity import MAX_SECONDS, MAX_THREADS, MAX_MESH_BYTES

from .captured_project_setup import _encoded, _read, _no_link_path
from .legacy_capsule import local_capsule_path
from .mesh_capsule import MAX_STEP_BYTES, MAX_RECORD_BYTES, MAX_RUNTIME_BYTES, admit_mesh, stage_mesh


def _hash(raw):return hashlib.sha256(raw).hexdigest()


def owner_api():
    try:
        from oxcart_owned_process import require_mesh_compatible, require_high_capacity
        require_mesh_compatible(); require_high_capacity()
        from oxcart_owned_process.mesh_process import OwnedMeshProcess
    except (ImportError,RuntimeError,AttributeError) as exc:
        raise RuntimeError('Install oxcart-owned-process 0.3.1 from the same checkout with whisper-cfd[windows-mesh]. No mesher was started.') from exc
    return OwnedMeshProcess


def prepare_runtime(root,checkpoint):
    from .mesh_runtime import prepare_mesh_runtime
    return prepare_mesh_runtime(root,checkpoint=checkpoint)


def mesh_limits(seconds, threads=1):
    from oxcart_owned_process.mesh_process import MeshProcessLimits
    if type(seconds) not in (int,float) or not 0 < seconds <= MAX_SECONDS:
        raise ValueError('Owned mesh timeout must be a finite number greater than zero and at most 604800 seconds.')
    # Job CPU limits use whole seconds; retain the exact wall timeout separately.
    if type(threads) is not int or not 1 <= threads <= MAX_THREADS:
        raise ValueError('Mesh threads must be an integer from 1 through 256.')
    return MeshProcessLimits(cpu_seconds=math.ceil(seconds * threads))


def _once(path,raw):
    if path.exists() or path.is_symlink():
        if _read(path,max(len(raw),MAX_RECORD_BYTES))!=raw:raise ValueError('Retained STEP evidence conflicts; no overwrite was performed.')
        return
    with path.open('xb') as stream:stream.write(raw)


def _check(cancel):
    if cancel is not None and cancel.is_set():raise InterruptedError('Owned STEP operation cancelled.')


def source_identity(source):
    """Cheap dialog drift guard, not a content digest or authenticity claim."""
    import stat
    source=local_capsule_path(Path(source).absolute());_no_link_path(source)
    info=source.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_size>MAX_STEP_BYTES:
        raise ValueError('Choose a regular local STEP file within the 256 MiB bound.')
    return (info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_ctime_ns)


def execute_step(source,destination,*,operation='mesh3d',settings=None,job_id=None,cancel=None,expected_source_identity=None,on_progress=lambda value:None,expected_source_sha256=None,pre_launch_guard=lambda:None):
    """Explicit action using immutable captured settings/STEP and a fixed runtime."""
    local=threading.Event()
    class Cancellation:
        def is_set(self):return local.is_set() or (cancel is not None and cancel.is_set())
    main=threading.current_thread() is threading.main_thread();previous=None
    if main:
        previous=signal.getsignal(signal.SIGINT);signal.signal(signal.SIGINT,lambda *_:local.set())
    try:return _execute(source,destination,operation=operation,settings=settings,job_id=job_id,cancel=Cancellation(),expected_source_identity=expected_source_identity,on_progress=on_progress,expected_source_sha256=expected_source_sha256,pre_launch_guard=pre_launch_guard)
    finally:
        if main:signal.signal(signal.SIGINT,previous)


def _execute(source,destination,*,operation,settings,job_id,cancel,expected_source_identity,on_progress,expected_source_sha256,pre_launch_guard):
    source=local_capsule_path(source);root=local_capsule_path(destination)
    _check(cancel);pre_launch_guard()
    if source.suffix.lower() not in {'.step','.stp'}:raise ValueError('Choose a local solid STEP file.')
    if source==root or source.is_relative_to(root):raise ValueError('Choose a fresh output outside the original STEP source.')
    _no_link_path(root.parent)
    if root.exists() or root.is_symlink():raise FileExistsError('Choose a fresh owned STEP evidence directory.')
    import stat
    _no_link_path(source)
    if not stat.S_ISREG(source.lstat().st_mode):raise ValueError('Choose a regular local STEP file.')
    if expected_source_identity is not None and source_identity(source)!=expected_source_identity:
        raise ValueError('Selected STEP changed since confirmation; review it again.')
    raw=_read(source,MAX_STEP_BYTES);source_sha=_hash(raw)
    if expected_source_sha256 is not None and source_sha!=expected_source_sha256:
        raise ValueError("Accepted STEP digest changed; no operation admitted.")
    if expected_source_identity is not None and source_identity(source)!=expected_source_identity:
        raise ValueError('Selected STEP changed during capture; review it again.')
    if settings is not None and hasattr(settings,'__dataclass_fields__'):settings=asdict(settings)
    request=dict(protocol=1,operation=operation,job_id=job_id or uuid.uuid4().hex,source_sha256=source_sha,settings=settings)
    admission=admit_mesh(raw,request,checkpoint=lambda:_check(cancel))
    settings=json.loads(admission.request_json)['settings']
    owner_type=owner_api()  # Capability before publishing a new stage.
    _check(cancel);pre_launch_guard();staged=stage_mesh(admission,root,checkpoint=lambda:_check(cancel))
    plan=prepare_runtime(root,lambda:_check(cancel))
    runtime_sha=_hash(_read(root/'runtime.json',MAX_RUNTIME_BYTES))
    def guard():
        _check(cancel);pre_launch_guard()
        from .mesh_runtime import verify_mesh_runtime
        verify_mesh_runtime(root,checkpoint=lambda:_check(cancel))
        if _hash(_read(source,MAX_STEP_BYTES))!=source_sha:raise ValueError('Original STEP changed before owned import; refusing operation.')
        for name,pin in staged['files'].items():
            if _hash(_read(root/name,MAX_STEP_BYTES if name.endswith('.step') else MAX_RECORD_BYTES))!=pin:
                raise ValueError('Captured STEP request changed before owned import.')
    guard()
    timeout=settings['max_seconds'] if operation=='mesh3d' else 120
    owner=owner_type(plan,timeout_seconds=timeout,limits=mesh_limits(timeout, settings['threads'] if settings else 1),pre_resume=guard,pre_import=guard)
    pending=False;persistence_error=None;last_progress=None
    while True:
        try:
            snapshot=getattr(owner,'diagnostic_tail',None)
            if snapshot is not None and snapshot!=last_progress:
                try:on_progress(snapshot)
                except Exception:pass  # A UI sink must never abandon process ownership.
                last_progress=snapshot
            if owner.finished:
                facts=dict(owner.termination)
                if facts.get('cleanup_verified') is True:break
                owner.cancel()
            if cancel.is_set():owner.cancel()
            if getattr(getattr(owner,'status',None),'state',None)=='unresolved' and not pending:
                try:_once(root/'ownership-pending.json',_encoded(dict(protocol=1,status='unresolved',cleanup_verified=False)))
                except (ValueError,OSError) as exc:persistence_error=exc;owner.cancel()
                pending=True
            time.sleep(.02)
        except KeyboardInterrupt:owner.cancel()
    owner.close()  # Cleanup/join is independent of terminal file persistence.
    _once(root/'terminal.json',_encoded(facts))
    _once(root/'finalization-request.json',_encoded(dict(protocol=1,admission_sha256=staged['admission_sha256'],
        runtime_sha256=runtime_sha,terminal_sha256=_hash(_encoded(facts)))))
    if persistence_error is not None:raise RuntimeError('Owned STEP cleanup completed; pending-state persistence failed. Retained terminal facts require review.') from persistence_error
    return finalize_step(root,expected_admission_sha256=staged['admission_sha256'],expected_runtime_sha256=runtime_sha,
                         expected_terminal_sha256=_hash(_encoded(facts)))


def finalize_step(directory,*,expected_admission_sha256,expected_runtime_sha256,expected_terminal_sha256,checkpoint=lambda:None):
    """No process/native import: complete missing deterministic terminal evidence."""
    from .mesh_capsule import build_mesh_receipt, inspect_mesh
    root=local_capsule_path(directory);raw=_read(root/'terminal.json',16384)
    if _hash(raw)!=expected_terminal_sha256:raise ValueError('Owned STEP terminal facts changed.')
    facts=json.loads(raw)
    receipt=build_mesh_receipt(root,facts,expected_admission_sha256=expected_admission_sha256,
                               expected_runtime_sha256=expected_runtime_sha256,checkpoint=checkpoint)
    encoded=_encoded(receipt);_once(root/'mesh_receipt.json',encoded)
    report=inspect_mesh(root,expected_receipt_sha256=_hash(encoded),expected_admission_sha256=expected_admission_sha256)
    return dict(root=str(root),receipt_sha256=_hash(encoded),report=report)


def coalesce_progress(channel,value):
    """A single bounded diagnostic snapshot, never an unbounded event backlog."""
    try:channel.get_nowait()
    except queue.Empty:pass
    try:channel.put_nowait(value)
    except queue.Full:pass


class StepTask:
    """Non-daemon operation lifetime, carrying values/paths only, never Tk state."""
    def __init__(self,work,*,release=lambda:None,retain_outcome=None):
        self.cancel_event=threading.Event();self.done=threading.Event();self.result=None;self.error=None
        self.release=release
        def run():
            try:
                self.result=work(self.cancel_event)
                if retain_outcome is not None:
                    try:retain_outcome(self.result)
                    except Exception as exc:
                        self.error='Native evidence retained; host outcome retention failed: '+str(exc)
            except Exception as exc:self.error=str(exc)
            finally:
                try:release()
                finally:self.done.set()
        self.thread=threading.Thread(target=run,name='whisper-owned-step',daemon=False)
    def start(self):
        try:self.thread.start()
        except BaseException:
            if self.thread.ident is None:self.release()
            raise
    def cancel(self):self.cancel_event.set()
    terminate=cancel
    def poll(self):return (0 if self.error is None else 1) if self.done.is_set() else None


def admit_export_paths(evidence,destination):
    root=local_capsule_path(evidence);output=local_capsule_path(destination)
    if root==output or root.is_relative_to(output) or output.is_relative_to(root):
        raise ValueError('Mesh export and evidence directories must be separate non-overlapping roots.')
    _no_link_path(root.parent);_no_link_path(output.parent)
    if output.exists() or output.is_symlink():raise FileExistsError('Choose a fresh mesh export directory.')
    return root,output


def export_step_mesh(outcome,destination):
    """Explicit exact-byte mesh export; no execution, no evidence replacement."""
    import shutil,tempfile
    from .mesh_capsule import inspect_mesh
    from .captured_project_setup import _publish_no_replace
    root,output=admit_export_paths(outcome['root'],destination)
    report=inspect_mesh(root,expected_receipt_sha256=outcome['receipt_sha256'])
    result=report.get('result')
    if not result or result.get('operation')!='mesh3d' or result.get('status') not in {'completed','incomplete'} or not report.get('mesh_metadata'):
        raise ValueError('No admitted mesh is available for export. Retained evidence: '+str(root))
    from .bounded_run_evidence import stream_capture, _identity
    source=root/'outputs'/'mesh.su2'
    identity=_identity(source.lstat())
    if identity[3]>MAX_MESH_BYTES:raise ValueError('Mesh export byte limit exceeded.')
    stage=Path(tempfile.mkdtemp(prefix='.whisper-mesh-export-',dir=output.parent))
    try:
        digest=stream_capture(source.parent,source.name,identity,lambda:None,stage/'mesh.su2')
        if digest!=result['payload']['mesh_sha256']:raise ValueError('Owned mesh changed before export; evidence preserved.')
        (stage/'owned_mesh_evidence.json').write_bytes(_encoded(dict(protocol=1,evidence_directory=str(root),
            receipt_sha256=outcome['receipt_sha256'],mesh_sha256=digest,status=result['status'],
            structural_status=report.get('structural_status'),eligible_for_run=report.get('eligible_for_run'),
            numerical='not_assessed',physical='not_assessed')))
        _publish_no_replace(stage,output)
    finally:shutil.rmtree(stage,ignore_errors=True)
    return output/'mesh.su2'

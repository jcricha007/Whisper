"""Explicit Windows saved-3D execution; shared ownership, no legacy fallback.

Retained capsule facts are software execution evidence, never a canonical CFD
assessment. Opening/retrying evidence never starts a solver or probes a runtime.
"""
from __future__ import annotations
import hashlib
from .capacity import MAX_MESH_BYTES, MAX_SECONDS
import json
import math
from pathlib import Path
import signal
import tempfile
import threading
import time

from .captured_project_setup import _read, _no_link_path, _encoded
from .owned_su2 import admit_runtime, validate_termination
from .legacy_capsule import local_capsule_path
from .standalone_windows import owner_api, selected_image, _cancel_check


def _hash(raw):return hashlib.sha256(raw).hexdigest()
def _json(data):return _encoded(data)


def _once(path,raw):
    if path.exists() or path.is_symlink():
        if _read(path,max(len(raw),1024*1024))!=raw:raise ValueError('Conflicting retained capsule record; no repair was applied.')
        return
    with path.open('xb') as stream:stream.write(raw)


def read_saved_case(config_path,manifest_name):
    """Bounded saved input bytes and audit, without parser/probe/source mutation."""
    if manifest_name not in {'case.json','transfer.json'}:raise ValueError('Use a saved 3D or Transfer case.')
    path=local_capsule_path(config_path);_no_link_path(path)
    if path.name!='case.cfg':raise ValueError('Choose a saved portable 3D case.cfg.')
    raw=_read(path,1024*1024);mesh=_read(path.parent/'mesh.su2',MAX_MESH_BYTES)
    audit_raw=_read(path.parent/manifest_name,1024*1024);audit=json.loads(audit_raw)
    if audit.get('config_sha256')!=_hash(raw) or audit.get('mesh',{}).get('sha256')!=_hash(mesh):
        raise ValueError('Saved case changed; review and save a new snapshot before running.')
    boundaries=audit.get('boundaries');roles={}
    if type(boundaries) is not dict or set(boundaries)!={'wall','farfield','symmetry'}:
        raise ValueError('Saved explicit marker assignments are missing.')
    for role,names in boundaries.items():
        if type(names) is not list:raise ValueError('Invalid saved marker assignments.')
        for name in names:
            if type(name) is not str or name in roles:raise ValueError('Duplicate or invalid saved marker assignment.')
            roles[name]=role
    return raw,mesh,roles,{path:_hash(raw),path.parent/'mesh.su2':_hash(mesh),path.parent/manifest_name:_hash(audit_raw)}


def _wait(owner,cancel,directory=None,*,progress=None):
    pending=False; persistence_error=None
    previous = None
    while True:
        try:
            if owner.finished:
                facts=validate_termination(owner.termination)
                if facts['cleanup_verified']:break
                # Defensive future-owner incompatibility: never abandon actual handles.
                owner.cancel()
            if cancel is not None and cancel.is_set():owner.cancel()
            status=getattr(owner,'status',None)
            state = getattr(status, 'state', None)
            if progress is not None and state != previous and state in ('running', 'canceling', 'unresolved'):
                progress.put(state)
                previous = state
            if directory is not None and getattr(status,'state',None)=='unresolved' and not pending:
                try:_once(directory/'ownership-pending.json',_json(dict(protocol=1,status='unresolved',cleanup_verified=False)))
                except (OSError,ValueError) as exc:
                    persistence_error=exc;owner.cancel()
                pending=True
            time.sleep(.02)
        except KeyboardInterrupt:owner.cancel()
    # Cleanup precedes terminal I/O so failed persistence cannot leak handles.
    owner.close()
    if directory is not None:_once(directory/'terminal.json',_json(facts))
    if persistence_error is not None:raise RuntimeError('Ownership cleanup completed but pending-state persistence failed; inspect retained terminal facts.') from persistence_error
    return facts


def finalize_capsule(directory,termination,*,expected_admission_sha256,expected_runtime_sha256,checkpoint=lambda:None):
    """Persist terminal facts then bounded pure receipt; no execution or rerun."""
    from .legacy_capsule import build_capsule_receipt, verify_capsule
    directory=local_capsule_path(directory)
    verify_capsule(directory,expected_admission_sha256=expected_admission_sha256,checkpoint=checkpoint)
    if _hash(_read(directory/'runtime.json',1024*1024))!=expected_runtime_sha256:
        raise ValueError('Runtime receipt changed; refusing finalization.')
    facts=validate_termination(termination)
    # Existing conflicts are rejected before terminal publication.
    if (directory/'terminal.json').exists() and _read(directory/'terminal.json',16384)!=_json(facts):
        raise ValueError('Conflicting termination facts; refusing finalization.')
    _once(directory/'terminal.json',_json(facts))
    _once(directory/'finalization-request.json',_json(dict(protocol=1,admission_sha256=expected_admission_sha256,
        runtime_sha256=expected_runtime_sha256,terminal_sha256=_hash(_json(facts)))))
    receipt=build_capsule_receipt(directory,facts,expected_admission_sha256=expected_admission_sha256,
                                  expected_runtime_sha256=expected_runtime_sha256,checkpoint=checkpoint)
    raw=_json(receipt);_once(directory/'receipt.json',raw)
    return dict(directory=str(directory),receipt_sha256=_hash(raw),admission_sha256=expected_admission_sha256,
                runtime_sha256=expected_runtime_sha256,execution=facts['status'],
                numerical='not_assessed',physical='not_assessed')


def retry_capsule_finalization(directory,*,expected_admission_sha256,expected_runtime_sha256,expected_terminal_sha256,checkpoint=lambda:None):
    """Explicit retry of retained metadata only. No PID recovery or solver replay."""
    path=local_capsule_path(directory);raw=_read(path/'terminal.json',16384)
    if _hash(raw)!=expected_terminal_sha256:raise ValueError('Saved termination receipt changed.')
    return finalize_capsule(path,json.loads(raw),expected_admission_sha256=expected_admission_sha256,
                            expected_runtime_sha256=expected_runtime_sha256,checkpoint=checkpoint)


def retry_saved_capsule(directory, *, checkpoint=lambda:None):
    """Retry from locally saved consistency pins; these are not external signatures."""
    path=local_capsule_path(directory);request=json.loads(_read(path/'finalization-request.json',16384))
    if type(request) is not dict or set(request)!={'protocol','admission_sha256','runtime_sha256','terminal_sha256'} or type(request['protocol']) is not int or request['protocol']!=1:
        raise ValueError('Saved finalization request is missing or unsupported; no execution was attempted.')
    return retry_capsule_finalization(path,expected_admission_sha256=request['admission_sha256'],
        expected_runtime_sha256=request['runtime_sha256'],expected_terminal_sha256=request['terminal_sha256'],checkpoint=checkpoint)


def execute_saved_case(config_path,output,*,executable,manifest_name='case.json',confirmed_mesh_frame=False,
                       execution_mode='serial',processes=1,threads=1,campaign=False,timeout_seconds=300,cancel=None,expected_source_pins=None,
                       progress=None):
    """An optional SimpleQueue receives phase changes and the newly staged case, never a UI callback."""
    local=threading.Event()
    class Cancellation:
        def is_set(self):return local.is_set() or (cancel is not None and cancel.is_set())
    main=threading.current_thread() is threading.main_thread();previous=None
    if main:
        previous=signal.getsignal(signal.SIGINT);signal.signal(signal.SIGINT,lambda *_:local.set())
    try:return _execute(config_path,output,executable=executable,manifest_name=manifest_name,
        confirmed_mesh_frame=confirmed_mesh_frame,execution_mode=execution_mode,processes=processes,threads=threads,
        campaign=campaign,timeout_seconds=timeout_seconds,cancel=Cancellation(),expected_source_pins=expected_source_pins,
        progress=progress)
    finally:
        if main:signal.signal(signal.SIGINT,previous)


def _execute(config_path,output,*,executable,manifest_name,confirmed_mesh_frame,execution_mode,processes,threads,campaign,timeout_seconds,cancel,expected_source_pins,progress=None):
    from .legacy_capsule import admit_capsule, stage_capsule, verify_capsule
    _cancel_check(cancel)
    if type(timeout_seconds) not in (int,float) or not math.isfinite(timeout_seconds) or not 0<timeout_seconds<=MAX_SECONDS:
        raise ValueError('Owned run budget must be within (0, 604800] seconds.')
    raw,mesh,roles,source_pins=read_saved_case(config_path,manifest_name)
    if expected_source_pins is not None and expected_source_pins!={str(path):pin for path,pin in source_pins.items()}:
        raise ValueError('Saved snapshot changed since confirmation; review and confirm it again.')
    try:
        admission=admit_capsule(raw,mesh,roles=roles,confirmed_mesh_frame=confirmed_mesh_frame,mesh_reference='mesh.su2',
            execution_mode=execution_mode,processes=processes,threads=threads,campaign=campaign,checkpoint=lambda:_cancel_check(cancel))
    except ValueError as exc:
        raise ValueError('Saved settings are outside the supported owned single-process profile: '+str(exc)+
            ' Keep editing/exporting this original, or review and save a supported explicit case. Canonical Projects & jobs requires a separately reviewed new recipe, never automatic conversion.') from exc
    if threads > 1:
        try:
            from oxcart_owned_process import require_openmp_compatible
            require_openmp_compatible()
        except (ImportError, RuntimeError, AttributeError) as exc:
            raise RuntimeError('Windows OpenMP requires the matching oxcart-owned-process 0.3.1 package. No solver was started.') from exc
    owner_type=owner_api();selected,image,image_hash=selected_image(executable)
    output=local_capsule_path(output);source=local_capsule_path(config_path).parent
    if output==source or output.is_relative_to(source) or source.is_relative_to(output):raise ValueError('Choose a fresh capsule outside the saved source.')
    _no_link_path(output.parent)
    if output.exists() or output.is_symlink():raise FileExistsError('Choose a fresh capsule directory.')
    def source_guard():
        _cancel_check(cancel)
        for path,pin in source_pins.items():
            if _hash(_read(path,MAX_MESH_BYTES))!=pin:raise ValueError('Saved source changed before launch.')
    source_guard()
    if progress is not None:
        progress.put('probing')
    with tempfile.TemporaryDirectory(prefix='whisper-capsule-probe-') as temporary:
        probe=Path(temporary)
        probe_owner=owner_type(image,image_hash,probe,probe/'stdout.log',probe/'stderr.log',probe=True,timeout_seconds=5,pre_resume=source_guard,**({"threads":threads} if threads > 1 else {}))
        probe_facts=_wait(probe_owner,cancel)
        runtime=admit_runtime(str(selected),image_hash,probe_owner.stdout,probe_owner.stderr,probe_facts,threads=threads)
        source_guard();stage_capsule(admission,output)
        # Only a successful, fresh publication may attach a monitor. Never tail
        # the selected destination on a collision, or the probe's temp folder.
        if progress is not None:
            progress.put((output, admission.config))
        runtime_raw=_json(runtime);_once(output/'runtime.json',runtime_raw)
        _once(output/'probe-owner.json',_json(probe_facts))
        for channel in ('stdout','stderr'):
            data=getattr(probe_owner,channel)
            if _hash(data)!=runtime['probe_'+channel+'_sha256']:raise ValueError('Probe bytes changed after runtime admission.')
            _once(output/('probe-'+channel+'.log'),data)
    admission_pin=_hash(_read(output/'admission.json',1024*1024));runtime_pin=_hash(runtime_raw)
    launch_names=('original.cfg','admission.json','inputs/case.cfg','inputs/mesh.su2','native_case/case.cfg','native_case/mesh.su2',
                  'runtime.json','probe-owner.json','probe-stdout.log','probe-stderr.log')
    launch_pins={name:_hash(_read(output/name,MAX_MESH_BYTES)) for name in launch_names}
    def guard():
        source_guard()
        verify_capsule(output,expected_admission_sha256=admission_pin)
        for name,pin in launch_pins.items():
            if _hash(_read(output/name,MAX_MESH_BYTES))!=pin:raise ValueError('Captured launch input changed.')
    _cancel_check(cancel)
    owner=owner_type(image,image_hash,output/'native_case',output/'stdout.log',output/'stderr.log',timeout_seconds=timeout_seconds,pre_resume=guard,budget_root=output,**({"threads":threads} if threads > 1 else {}))
    facts=_wait(owner,cancel,output,progress=progress)
    if progress is not None:
        progress.put('finalizing')
    return finalize_capsule(output,facts,expected_admission_sha256=admission_pin,expected_runtime_sha256=runtime_pin)


class CapsuleTask:
    """UI busy/cancellation handle, not a PID or a subprocess compatibility shim."""
    def __init__(self,work,events):
        self.cancel_event=threading.Event();self.done=threading.Event();self.result=None;self.error=None
        self.events=events
        def run():
            try:self.result=work(self.cancel_event)
            except Exception as exc:self.error=str(exc)
            finally:
                self.done.set();events.put(('capsule_done',self))
        self.thread=threading.Thread(target=run,name='whisper-capsule-owner',daemon=False)
    def start(self):self.thread.start()
    def cancel(self):self.cancel_event.set()
    terminate=cancel
    def poll(self):return (0 if self.error is None else 1) if self.done.is_set() else None


"""Explicit canonical Windows SU2 execution using the shared process owner.

No discovery, fallback supervisor or app imports. Inspection never calls this
module's execution entry point. Numerical assessment remains in the service.
"""
from datetime import UTC, datetime
import hashlib
from .capacity import MAX_MESH_BYTES, MAX_SECONDS
import json
import math
from pathlib import Path, PureWindowsPath
import tempfile
import signal
import threading
import time

from .captured_project_setup import _read, _no_link_path, _publish_no_replace
from .owned_su2 import admit_runtime, validate_termination, _capability, MAX_FILE_BYTES, MAX_RECORD_BYTES
from .manifest import build_manifest
from .models import ArtifactRecord, ExecutionRecord, ExecutionStatus
from .preparation import verify_prepared
from .validation import load_case
from .service import write_json


def owner_api():
    try:
        from oxcart_owned_process import require_compatible, require_high_capacity
        require_compatible(); require_high_capacity()
        from oxcart_owned_process.serial_su2 import OwnedSu2Process
    except (ImportError, RuntimeError, AttributeError) as exc:
        raise RuntimeError(
            'Windows CFD execution requires capacity API 1 and no solver was started. '
            'Install the matching local wheel for oxcart-owned-process 0.3.1 with whisper-cfd[windows-owned].'
        ) from exc
    return OwnedSu2Process


def _cancel_check(cancel):
    if cancel is not None and cancel.is_set():
        raise InterruptedError('Canceled before owned solver launch.')


def _hash(data): return hashlib.sha256(data).hexdigest()


def _fixed_names(directory, expected):
    import os
    seen=set()
    with os.scandir(directory) as entries:
        for entry in entries:
            if entry.name not in expected or entry.name in seen:
                raise ValueError('Unexpected prepared package member.')
            seen.add(entry.name)
    if seen != expected: raise ValueError('Missing prepared package member.')


def _capture_prepared(source, destination):
    """Fixed canonical preparation inventory, before legacy recursive replay."""
    expected={'case.json','recipe.json','receipt.json','preparation.json','native'}
    _no_link_path(source)
    _fixed_names(source,expected)
    _no_link_path(source/'native')
    _fixed_names(source/'native',{'case.cfg','mesh.su2'})
    destination.mkdir(); (destination/'native').mkdir()
    hashes={}
    for name in ('case.json','recipe.json','receipt.json','preparation.json','native/case.cfg','native/mesh.su2'):
        raw=_read(source/name,MAX_MESH_BYTES if name.endswith('mesh.su2') else MAX_RECORD_BYTES)
        hashes[name]=_hash(raw);(destination/name).write_bytes(raw)
    verify_prepared(destination)
    for name,digest in hashes.items():
        if _hash(_read(source/name,MAX_FILE_BYTES))!=digest:
            raise ValueError('Prepared source changed during capture.')
    return hashes


def _wait(owner, cancel):
    # Never abandon a live owner or convert unresolved cleanup into completion.
    # Keyboard interruption requests cancellation but still waits for owned exit.
    while True:
        try:
            if owner.finished: break
            if cancel is not None and cancel.is_set(): owner.cancel()
            time.sleep(.02)
        except KeyboardInterrupt:
            owner.cancel()
    facts=validate_termination(owner.termination)
    owner.close()
    if not facts['cleanup_verified'] or facts['status']=='unresolved':
        raise RuntimeError('Owned cleanup remains unresolved; do not rerun this job.')
    return facts


def selected_image(executable):
    if not isinstance(executable,str):
        raise ValueError('Select an absolute local SU2_CFD.exe path with --executable or the project file picker.')
    selected=PureWindowsPath(executable)
    if not selected.is_absolute() or selected.drive.startswith('\\\\') or '..' in selected.parts or selected.name.lower()!='su2_cfd.exe':
        raise ValueError('Select an absolute local SU2_CFD.exe path; PATH, MPI and wrappers are unsupported.')
    image=Path(executable)
    image_hash=_hash(_read(image,256*1024**2))
    return selected,image,image_hash


def execute_prepared(package, output, *, executable, timeout_seconds=3600, cancel=None):
    """Defer CLI SIGINT into cancellation across owner construction and cleanup."""
    local_cancel=threading.Event()
    class Cancellation:
        def is_set(self):
            return local_cancel.is_set() or (cancel is not None and cancel.is_set())
    previous=None; main_thread=threading.current_thread() is threading.main_thread()
    if main_thread:
        previous=signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT,lambda *_:local_cancel.set())
    try:
        return _execute_prepared(package,output,executable=executable,
                                 timeout_seconds=timeout_seconds,cancel=Cancellation())
    finally:
        if main_thread: signal.signal(signal.SIGINT,previous)


def _execute_prepared(package, output, *, executable, timeout_seconds=3600, cancel=None):
    owner_type=owner_api()  # Check optional dependency before staging or probing.
    _cancel_check(cancel)
    if type(timeout_seconds) not in (int,float) or not math.isfinite(timeout_seconds) or not 0<timeout_seconds<=MAX_SECONDS:
        raise ValueError('Windows owned timeout must be within (0, 604800] seconds.')
    selected,image,image_hash = selected_image(executable)
    source,output=Path(package).absolute(),Path(output).absolute()
    if output==source or output.is_relative_to(source): raise ValueError('Output must be outside prepared source.')
    _no_link_path(output.parent)
    if output.exists() or output.is_symlink(): raise FileExistsError('Run output already exists.')
    with tempfile.TemporaryDirectory(prefix='whisper-windows-prepare-') as temporary:
        captured=Path(temporary)/'prepared'; source_hashes=_capture_prepared(source,captured)
        case=load_case(captured/'case.json')
        if case.geometry.uri!='native/mesh.su2':raise ValueError('Canonical portable 3D preparation required.')
        probe=Path(temporary)/'probe';probe.mkdir()
        _cancel_check(cancel)
        probe_owner=owner_type(image,image_hash,probe,probe/'stdout.log',probe/'stderr.log',
            probe=True,timeout_seconds=5,pre_resume=lambda:_cancel_check(cancel))
        probe_facts=_wait(probe_owner,cancel)
        runtime=admit_runtime(str(selected),image_hash,probe_owner.stdout,probe_owner.stderr,probe_facts)
        _cancel_check(cancel)
        manifest=build_manifest(captured/'case.json',selected_capability=_capability(runtime))
        if not manifest.ready:raise ValueError('Canonical case is not admitted for selected runtime.')
        stage=Path(tempfile.mkdtemp(prefix='.whisper-windows-run-',dir=output.parent))
        try:
            (stage/'inputs').mkdir();(stage/'native_case').mkdir()
            for name in ('case.cfg','mesh.su2'):
                raw=_read(captured/'native'/name,MAX_FILE_BYTES)
                for parent in ('inputs','native_case'):(stage/parent/name).write_bytes(raw)
            write_json(stage/'manifest.json',manifest.model_dump(mode='json'))
            (stage/'preparation-receipt.json').write_bytes(_read(captured/'receipt.json',MAX_RECORD_BYTES))
            write_json(stage/'runtime.json',runtime)
            write_json(stage/'probe-owner.json',probe_facts)
            for channel in ('stdout','stderr'):
                raw=getattr(probe_owner,channel)
                if _hash(raw)!=runtime['probe_'+channel+'_sha256']:
                    raise ValueError('Completed probe bytes differ from admitted runtime.')
                (stage/('probe-'+channel+'.log')).write_bytes(raw)
            _cancel_check(cancel);_publish_no_replace(stage,output)
        finally:
            import shutil
            shutil.rmtree(stage,ignore_errors=True)
        launch_hashes={name:_hash(_read(output/name,MAX_FILE_BYTES)) for name in
            ('inputs/case.cfg','inputs/mesh.su2','native_case/case.cfg','native_case/mesh.su2','manifest.json','runtime.json','preparation-receipt.json','probe-owner.json','probe-stdout.log','probe-stderr.log')}
        def before_resume():
            _cancel_check(cancel)
            for name,digest in source_hashes.items():
                if _hash(_read(source/name,MAX_FILE_BYTES))!=digest:raise ValueError('Prepared source changed before resume.')
            for name,digest in launch_hashes.items():
                if _hash(_read(output/name,MAX_FILE_BYTES))!=digest:raise ValueError('Captured launch input changed before resume.')
        _cancel_check(cancel)
        started=datetime.now(UTC)
        owner=owner_type(image,image_hash,output/'native_case',output/'stdout.log',output/'stderr.log',
            timeout_seconds=timeout_seconds,pre_resume=before_resume)
        facts=_wait(owner,cancel)
        write_json(output/'owner.json',facts)
        if (facts['status']=='blocked' or not facts['root_exited']
                or facts['output_budget_exceeded'] or not facts['executable_unchanged']):
            raise RuntimeError('Owned execution never reached a confirmed root exit, was blocked, or exceeded its evidence bounds; terminal facts retained without output assessment.')
        from .bounded_run_evidence import capture_job_snapshot, validate_history_budget
        for bounded_name in ('stdout.log','stderr.log','native_case/history.csv'):
            bounded_path=output/bounded_name
            if bounded_path.exists() or bounded_path.is_symlink():
                _no_link_path(bounded_path)
                if bounded_path.stat().st_size>8*1024**2:
                    raise ValueError('Retained history/log exceeds 8 MiB budget.')
        with tempfile.TemporaryDirectory(prefix='whisper-windows-results-') as captured_outputs:
            snapshot=Path(captured_outputs); hashes=capture_job_snapshot(output,snapshot)
            if (snapshot/'native_case/history.csv').is_file():
                if (snapshot/'native_case/history.csv').stat().st_size>8*1024**2:
                    raise ValueError('Retained history exceeds 8 MiB budget.')
                validate_history_budget(snapshot/'native_case/history.csv')
            for name,digest in launch_hashes.items():
                if hashes.get(name)!=digest:raise ValueError('Retained launch inputs changed during execution.')
            if not {'stdout.log','stderr.log'}<=hashes.keys():raise ValueError('Owner diagnostic logs missing.')
            finished=datetime.now(UTC)
            record=ExecutionRecord(run_id='wr_'+_hash((manifest.manifest_id+started.isoformat()).encode())[:16],
                manifest_id=manifest.manifest_id,case_sha256=manifest.case_sha256,geometry_sha256=case.geometry.sha256,
                config_path='case.cfg',input_snapshot_directory='inputs',executable_sha256=image_hash,backend='su2',
                backend_version=runtime['version'],adapter_version=__import__('whisper').__version__,
                command=[str(selected),'case.cfg'],environment={'OMP_NUM_THREADS':'1'},working_directory='native_case',
                started_at_utc=started.isoformat(),finished_at_utc=finished.isoformat(),
                elapsed_seconds=max(facts['elapsed_seconds'],.000001),status=ExecutionStatus(facts['status']),
                return_code=facts['return_code'],timed_out=facts['timed_out'],stdout_path='stdout.log',stderr_path='stderr.log',
                input_artifacts=[ArtifactRecord(path=name,size_bytes=(snapshot/'inputs'/name).stat().st_size,
                    sha256=hashes['inputs/'+name]) for name in ('case.cfg','mesh.su2')],
                output_artifacts=[ArtifactRecord(path=name,size_bytes=(snapshot/name).stat().st_size,sha256=digest)
                    for name,digest in sorted(hashes.items())],
                warning='Windows shared owner API 1; direct one-process SU2 with OMP_NUM_THREADS=1. '
                    'Controller timestamps bracket execution, not exact process creation. Software completion is not numerical or physical qualification.')
        write_json(output/'execution.json',record.model_dump(mode='json'))
        return record

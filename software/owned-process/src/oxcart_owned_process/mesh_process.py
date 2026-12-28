"""Fixed isolated Python mesh bootstrap under creation-time Windows Job ownership.

No discovery, shell, native imports or implicit probe. Disk limits are monitored,
not hard quotas. Unknown cleanup retains ownership and never sets finished.
"""
from dataclasses import dataclass, replace, field
from .capacity import MAX_SECONDS, MAX_THREADS, MAX_FILE_BYTES, MAX_TOTAL_BYTES, MAX_MEMORY_BYTES, memory_budget
from datetime import datetime, timezone
from hashlib import sha256
import ctypes
import math
import json
import os
from pathlib import Path
import re
import stat
import threading
import time

from .local_paths import _admit_local
from .log_capture import read_owned_log
from .windows_job import WindowsJob as _WindowsJob
from .windows_process import SuspendedProcess, OwnedProcessStartError


def _unique_object(pairs):
    result={}
    for key,value in pairs:
        if key in result:raise ValueError('Duplicate bootstrap attestation key')
        result[key]=value
    return result


@dataclass(frozen=True)
class MeshRuntimeFile:
    path: str
    sha256: str

    def __post_init__(self):
        if not isinstance(self.path,str) or not Path(self.path).is_absolute():raise ValueError('Absolute runtime path required')
        if not isinstance(self.sha256,str) or not re.fullmatch('[0-9a-f]{64}',self.sha256):raise ValueError('Runtime SHA-256 required')


@dataclass(frozen=True)
class MeshLaunchPlan:
    root: str
    executable: str
    executable_sha256: str
    gate_sha256: str
    bootstrap_sha256: str
    runtime_files: tuple
    threads: int = 1

    def __post_init__(self):
        if type(self.threads) is not int or not 1<=self.threads<=MAX_THREADS:raise ValueError('Explicit worker threads must be one through 256')
        if not isinstance(self.root,str) or not Path(self.root).is_absolute():raise ValueError('Absolute mesh root required')
        if type(self.runtime_files) is not tuple or len(self.runtime_files)>4093 or any(type(p) is not MeshRuntimeFile for p in self.runtime_files):
            raise ValueError('Bounded immutable runtime inventory required')
        pins=self.pins
        if len({p.path.casefold() for p in pins})!=len(pins):raise ValueError('Duplicate runtime pin')

    @property
    def pins(self):
        return (MeshRuntimeFile(self.executable,self.executable_sha256),
                MeshRuntimeFile(str(Path(self.root)/'bootstrap.py'),self.bootstrap_sha256),
                MeshRuntimeFile(str(Path(self.root)/'gate.json'),self.gate_sha256))+self.runtime_files


@dataclass(frozen=True)
class MeshProcessLimits:
    cpu_seconds: int = MAX_SECONDS * MAX_THREADS
    memory_bytes: int = field(default_factory=memory_budget)
    file_bytes: int = MAX_FILE_BYTES
    total_bytes: int = MAX_TOTAL_BYTES
    entries: int = 8192
    depth: int = 16
    log_bytes: int = 8*1024**2

    def __post_init__(self):
        ceilings=dict(cpu_seconds=MAX_SECONDS * MAX_THREADS,memory_bytes=MAX_MEMORY_BYTES,file_bytes=MAX_FILE_BYTES,
                      total_bytes=MAX_TOTAL_BYTES,entries=8192,depth=16,log_bytes=8*1024**2)
        for key,ceiling in ceilings.items():
            if type(getattr(self,key)) is not int or not 0<getattr(self,key)<=ceiling:
                raise ValueError('Invalid mesh process limit: '+key)


@dataclass(frozen=True)
class MeshProcessStatus:
    state: str
    detail: str


def _now(): return datetime.now(timezone.utc).isoformat()

def _windows_available(): return os.name == 'nt'


def _executable_digest(path,checkpoint=None):
    _,info=_admit_local(path,require_file=True)
    if info.st_nlink!=1 or info.st_size>256*1024**2:
        raise ValueError('Executable exceeds admission bound or has ambiguous hardlinks')
    digest=sha256();count=0
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024**2),b''):
            if checkpoint is not None:checkpoint()
            count+=len(block)
            if count>256*1024**2:raise ValueError('Executable exceeds byte limit')
            digest.update(block)
    return digest.hexdigest()


class _RuntimePin:
    """Keep selected image non-writable/non-deletable while owned launch exists."""
    def __init__(self,path):
        from ctypes import wintypes as w
        self.kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        self.kernel.CreateFileW.argtypes=[w.LPCWSTR,w.DWORD,w.DWORD,ctypes.c_void_p,w.DWORD,w.DWORD,w.HANDLE]
        self.kernel.CreateFileW.restype=w.HANDLE
        self.kernel.CloseHandle.argtypes=[w.HANDLE];self.kernel.CloseHandle.restype=w.BOOL
        self.handle=self.kernel.CreateFileW(str(path),0x80000000,1,None,3,0x80,None)
        if self.handle==ctypes.c_void_p(-1).value:raise ctypes.WinError(ctypes.get_last_error())
    def close(self):
        if self.handle:
            if not self.kernel.CloseHandle(self.handle):raise ctypes.WinError(ctypes.get_last_error())
            self.handle=None


def _scan(root,limits):
    count=total=0
    def visit(directory,depth):
        nonlocal count,total
        _,info=_admit_local(directory)
        if not stat.S_ISDIR(info.st_mode) or depth>limits.depth:raise ValueError('Output directory bound exceeded')
        with os.scandir(directory) as entries:
            for entry in entries:
                count+=1
                if count>limits.entries:raise ValueError('Output entry bound exceeded')
                path=directory/entry.name;_,info=_admit_local(path)
                if stat.S_ISDIR(info.st_mode):visit(path,depth+1)
                elif stat.S_ISREG(info.st_mode):
                    total+=info.st_size
                    if info.st_nlink!=1 or info.st_size>limits.file_bytes or total>limits.total_bytes:
                        raise ValueError('Output byte bound exceeded')
                else:raise ValueError('Output special file refused')
    visit(root,0)


def _environment(root,threads):
    private=root/'_runtime';private.mkdir()
    home,temp=private/'home',private/'temp';home.mkdir();temp.mkdir()
    environment={key:os.environ[key] for key in ('SystemRoot','WINDIR') if key in os.environ}
    environment.update(HOME=str(home),USERPROFILE=str(home),LOCALAPPDATA=str(home),TEMP=str(temp),TMP=str(temp),
                       OMP_NUM_THREADS=str(threads),OMP_THREAD_LIMIT=str(threads),OMP_DYNAMIC='FALSE',OPENBLAS_NUM_THREADS=str(threads),MKL_NUM_THREADS=str(threads))
    return environment


class OwnedMeshProcess:
    """Async single-use owner. Caller must poll until finished before navigation.

    Trusted host guards execute before resume and before GO/native imports.
    This is process containment, not a filesystem or hostile-code sandbox.
    """
    def __init__(self,plan,*,timeout_seconds=1200,limits=None,pre_resume=None,pre_import=None):
        if not _windows_available():raise OSError('Owned mesh execution requires Windows Job ownership')
        if type(plan) is not MeshLaunchPlan:raise ValueError('Fixed mesh launch plan required')
        if type(timeout_seconds) not in (int,float) or not math.isfinite(timeout_seconds) or not 0<timeout_seconds<=MAX_SECONDS:
            raise ValueError('Timeout exceeds mesh operation policy')
        self.plan=plan
        self.executable=Path(plan.executable);self.expected_sha256=plan.executable_sha256
        self.cwd=self.root=self.budget_root=Path(plan.root)
        self.stdout_path=self.root/'stdout.log';self.stderr_path=self.root/'stderr.log'
        self.limits=limits or MeshProcessLimits()
        if type(self.limits) is not MeshProcessLimits:raise ValueError('Invalid mesh limits')
        self.probe=False
        self.timeout_seconds,self.pre_resume,self.pre_import=timeout_seconds,pre_resume,pre_import
        self._runtime_pins=[];self._runtime_verified=False
        self._hello=threading.Event();self._hello_payload=None
        self._lock=threading.RLock();self._stop=threading.Event();self._done=threading.Event()
        self._state='starting';self._detail='Establishing owned containment';self._reason=None
        self._started_at=None;self._returncode=None;self._termination=None
        self._process=self._job=self._pin=None;self._readers=[];self._reader_errors=[]
        self._root_identity=self._budget_identity=None;self._admitted_root=False
        self._logs_created=[False,False]
        self._captures=[bytearray(),bytearray()];self._truncated=False;self._budget_exceeded=False;self._start=time.monotonic()
        self._thread=threading.Thread(target=self._run,name='oxcart-owned-mesh',daemon=True)
        self._thread.start()

    def _runtime_checkpoint(self):
        if time.monotonic()-self._start>self.timeout_seconds:
            self._stop_as('timed_out','Owned wall-time limit exceeded')
        if self._stop.is_set():raise InterruptedError('Runtime verification canceled')

    def _verify_runtime(self,*,cooperative=True):
        total=0
        for item in self.plan.pins:
            if cooperative:self._runtime_checkpoint()
            path=Path(item.path)
            _,info=_admit_local(path,require_file=True)
            total+=info.st_size
            if total>2*1024**3 or _executable_digest(path,self._runtime_checkpoint if cooperative else None)!=item.sha256:
                raise ValueError('Mesh runtime payload changed or exceeded budget')

    @property
    def status(self):
        with self._lock:return MeshProcessStatus(self._state,self._detail)
    @property
    def finished(self):return self._done.is_set()
    @property
    def termination(self):
        if not self.finished:raise RuntimeError('Owned cleanup is not confirmed')
        return dict(self._termination)
    @property
    def stdout(self):
        with self._lock:return bytes(self._captures[0])
    @property
    def stderr(self):
        with self._lock:return bytes(self._captures[1])

    @property
    def diagnostic_tail(self):
        """Bounded live diagnostics, not output evidence or completion proof."""
        with self._lock:
            return dict(stdout=bytes(self._captures[0][-8192:]).decode('utf-8',errors='replace'),
                        stderr=bytes(self._captures[1][-8192:]).decode('utf-8',errors='replace'),
                        stdout_bytes=len(self._captures[0]),stderr_bytes=len(self._captures[1]))

    def _stop_as(self,reason,detail):
        with self._lock:
            if self.finished:return
            if reason=='limit_exceeded':self._budget_exceeded=True
            if self._reason is None:self._reason=reason
            self._state='canceling';self._detail=detail;self._stop.set()

    def cancel(self):self._stop_as('canceled','Cancellation requested; awaiting owned exit')

    def _check(self):
        if time.monotonic()-self._start>self.timeout_seconds:
            self._stop_as('timed_out','Owned wall-time limit exceeded')
        if self._stop.is_set():raise InterruptedError('Owned operation stopped')
        self._check_roots()
        try:_scan(self.budget_root,self.limits)
        except (ValueError,OSError):
            self._stop_as('limit_exceeded','Owned output budget or identity refused');raise

    def _check_roots(self):
        if not self._admitted_root:raise ValueError('Output root was not admitted')
        for path,identity in ((self.root,self._root_identity),(self.budget_root,self._budget_identity)):
            _,info=_admit_local(path)
            if not stat.S_ISDIR(info.st_mode) or (info.st_dev,info.st_ino)!=identity:
                raise ValueError('Owned output root changed')

    def _read(self,stream,index,target,ready):
        try:
            self._check_roots()
            _admit_local(target,allow_missing=True)
            with target.open('xb',buffering=0) as log:
                self._logs_created[index]=True
                ready.set()
                first=True
                while True:
                    if index==0 and first:
                        first=False
                        block=stream.readline(4097)
                        if not block.endswith(b'\n') or len(block)>4096:
                            raise ValueError('Mesh bootstrap handshake bound exceeded')
                        self._hello_payload=json.loads(block,object_pairs_hook=_unique_object)
                        self._hello.set()
                    else:block=stream.read(65536)
                    if not block:break
                    with self._lock:
                        remaining=(65536-sum(map(len,self._captures))) if self.probe else self.limits.log_bytes-len(self._captures[index])
                        admitted=block[:max(0,remaining)]
                        if log.write(admitted)!=len(admitted):raise OSError('Partial diagnostic write')
                        self._captures[index].extend(admitted)
                        if len(admitted)!=len(block):
                            self._truncated=True;self._stop_as('limit_exceeded','Diagnostic stream bound exceeded')
        except Exception:
            with self._lock:self._reader_errors.append('Diagnostic reader failed')
            self._stop_as('failed','Diagnostic reader failed')
        finally:
            ready.set()
            if index==0:self._hello.set()
            try:stream.close()
            except OSError:self._stop_as('failed','Diagnostic stream close failed')

    def _run(self):
        terminal='start_failed';cleanup_proved=False;observed=None
        try:
            _,info=_admit_local(self.root)
            if not stat.S_ISDIR(info.st_mode):raise ValueError('Output root must be an existing directory')
            self._root_identity=(info.st_dev,info.st_ino)
            _,budget_info=_admit_local(self.budget_root)
            if not stat.S_ISDIR(budget_info.st_mode):raise ValueError('Budget root must be an existing directory')
            self._budget_identity=(budget_info.st_dev,budget_info.st_ino)
            self._admitted_root=True
            _admit_local(self.cwd);_admit_local(self.executable,require_file=True)
            for item in self.plan.pins:
                self._runtime_checkpoint()
                _admit_local(Path(item.path),require_file=True)
                self._runtime_pins.append(_RuntimePin(Path(item.path)))
            self._verify_runtime()
            self._runtime_verified=True
            self._check()
            environment=_environment(self.root,self.plan.threads)
            self._job=_WindowsJob(self.limits,active_process_limit=2)
            self._check()
            arguments=[str(self.executable),'-I','-S','-B','bootstrap.py']
            self._process=SuspendedProcess(arguments,cwd=self.cwd,environment=environment,job_handle=self._job.handle)
            self._job.verify_launcher(self._process)
            for stream,index,path in ((self._process.stdout,0,self.stdout_path),(self._process.stderr,1,self.stderr_path)):
                ready=threading.Event()
                reader=threading.Thread(target=self._read,args=(stream,index,path,ready),daemon=True)
                self._readers.append(reader);reader.start()
                while not ready.wait(.01):self._check()
            self._check()
            if self.pre_resume is not None:self.pre_resume()
            self._check()
            self._verify_runtime()
            with self._lock:
                if self._stop.is_set():raise InterruptedError('Canceled before resume')
                self._started_at=_now();self._process.resume()
                self._state='running';self._detail='Owned mesh bootstrap running; awaiting import gate'
            while not self._hello.wait(.01):self._check()
            hello=self._hello_payload
            if (not isinstance(hello,dict) or set(hello)!={'protocol','pid','gate_sha256'} or
                    type(hello['protocol']) is not int or hello['protocol']!=1 or
                    type(hello['pid']) is not int or hello['gate_sha256']!=self.plan.gate_sha256):
                raise ValueError('Mesh bootstrap attestation refused')
            self._job.verify_worker_pid(hello['pid'])
            self._verify_runtime()
            if self.pre_import is not None:self.pre_import()
            self._check()
            with self._lock:
                if self._stop.is_set():raise InterruptedError('Canceled before native import')
                if self._process.stdin.write(b'GO\n')!=3:raise OSError('Incomplete import gate delivery')
                self._process.stdin.flush()
            self._process.stdin.close()
            while self._process.poll() is None or self._job.active_processes()!=0:
                self._check();time.sleep(.05)
            self._returncode=self._process.wait(timeout=1)
            self._check()
            terminal='completed' if self._returncode==0 else 'failed'
        except BaseException as exc:
            if isinstance(exc,OwnedProcessStartError):self._process=exc.process
            if self._started_at is not None:terminal='failed'
            with self._lock:
                if self._reason is None:self._reason=terminal
                self._detail='Owned operation could not complete; preserving diagnostics'
        finally:
            # Do not close Job/process handles until live-handle cleanup proof exists.
            while not cleanup_proved:
                try:
                    if self._job is not None and not self._job.handle:
                        raise OSError('Job handle lost before cleanup proof')
                    active=self._job.active_processes() if self._job is not None else 0
                    root_active=self._process is not None and self._process.poll() is None
                    if active or root_active:
                        if self._job is not None:self._job.terminate()
                        elif self._process is not None:self._process.kill()
                        with self._lock:self._state='canceling';self._detail='Waiting for confirmed owned process exit'
                        time.sleep(.05);continue
                    if self._process is not None:self._returncode=self._process.poll()
                    for reader in self._readers:reader.join(timeout=.1)
                    if any(reader.is_alive() for reader in self._readers):
                        with self._lock:self._state='unresolved';self._detail='Waiting for owned diagnostic readers'
                        continue
                    cleanup_proved=True
                except Exception:
                    with self._lock:self._state='unresolved';self._detail='Owned cleanup unconfirmed; authority retained'
                    time.sleep(.1)
            # Cleanup never creates missing diagnostics. A rejected root receives no
            # fallback writes/reads; only reader-created files are ours to validate.
            if self._admitted_root:
                try:
                    self._check_roots()
                    for index,path in enumerate((self.stdout_path,self.stderr_path)):
                        if not self._logs_created[index]:
                            if self._started_at is not None:raise ValueError('Started process lacks owned log')
                            continue
                        raw=read_owned_log(path,self.limits.log_bytes)
                        if sha256(raw).digest()!=sha256(self._captures[index]).digest():raise ValueError('Log changed')
                    try:_scan(self.budget_root,self.limits)
                    except (ValueError,OSError):
                        self._budget_exceeded=True
                        raise
                    if self._reader_errors:terminal='failed'
                except Exception:
                    terminal='failed'
            # Output failures do not imply an observed executable change. Recheck
            # image identity independently while its original read-only pin lives.
            if self._runtime_verified:
                try:
                    self._verify_runtime(cooperative=False)
                    observed=_executable_digest(self.executable)
                    if observed!=self.expected_sha256:terminal='failed'
                except Exception:
                    observed=None;self._runtime_verified=False;terminal='failed'
            # A close failure retains exact handles and unfinished state for retry.
            while True:
                try:
                    if self._process is not None:self._process.close()
                    if self._job is not None:self._job.close()
                    for pin in self._runtime_pins:pin.close()
                    break
                except Exception:
                    with self._lock:self._state='unresolved';self._detail='Owned handles require cleanup retry'
                    time.sleep(.1)
            with self._lock:
                state=self._reason or terminal
                if state=='completed' and (self._started_at is None or self._returncode!=0):state='failed'
                state={'canceled':'cancelled','limit_exceeded':'failed','start_failed':'blocked'}.get(state,state)
                self._termination=dict(status=state,return_code=self._returncode,
                    elapsed_seconds=max(0.,time.monotonic()-self._start),timed_out=self._reason=='timed_out',
                    root_exited=self._process is not None and self._returncode is not None,
                    cleanup_verified=True,output_budget_exceeded=self._budget_exceeded,
                    executable_unchanged=observed==self.expected_sha256, runtime_unchanged=self._runtime_verified)
                self._state=state;self._detail='Owned process stopped; terminal evidence available'
                self._done.set()

    def close(self):
        if not self.finished:raise RuntimeError('Owned cleanup remains pending')
        self._thread.join()

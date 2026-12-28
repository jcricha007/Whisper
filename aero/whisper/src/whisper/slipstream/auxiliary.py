"""Own native mesh-import and on-demand field processes outside solver jobs."""
from __future__ import annotations
import os
from pathlib import Path
import shlex
import subprocess
import threading
import time
from whisper.service import write_json
from . import backend
from .foamshim import parse_command


class AuxiliaryProcesses:
    def __init__(self, registry=None):
        self.registry=Path(registry) if registry else None
        self.lock=threading.RLock()
        self.processes=set()
        self.closing=False

    def run(self,case,cmd,log_name,timeout=600):
        case=Path(case)
        fragment='cd '+shlex.quote(str(case))+' && '+cmd+' > '+shlex.quote(str(case/log_name))+' 2>&1'
        parse_command(fragment)
        with self.lock:
            if self.closing: raise RuntimeError('WHISPER engine is stopping.')
            proc=subprocess.Popen([backend('foamenv').find_openfoam(),'-c',fragment],start_new_session=True)
            self.processes.add(proc)
            receipt=self.registry/f'stage-{proc.pid}.json' if self.registry else None
        try:
            if receipt:
                try:start=Path(f'/proc/{proc.pid}/stat').read_text().split()[21]
                except FileNotFoundError:start=None  # Fast exit or isolated host /proc.
                write_json(receipt,{'pid':proc.pid,'start':start})
            deadline=time.monotonic()+timeout
            while proc.poll() is None:
                if self.closing: raise RuntimeError('WHISPER engine stopped this auxiliary operation.')
                if time.monotonic()>=deadline: raise RuntimeError('WHISPER auxiliary operation exceeded its timeout.')
                time.sleep(.05)
            return proc.returncode
        finally:
            self.kill(proc)
            with self.lock:self.processes.discard(proc)
            if receipt:receipt.unlink(missing_ok=True)

    @staticmethod
    def kill(proc):
        import signal
        # Kill descendants even if their direct parent has already exited.
        try:os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError:pass
        proc.wait(timeout=10)

    def postprocess(self,case,func):
        code=self.run(case,'postProcess -func '+func+' -latestTime','log.postProcess.'+func)
        if code:raise RuntimeError('Native field sampling failed; inspect log.postProcess.'+func)

    def shutdown(self):
        with self.lock:
            self.closing=True
            for proc in tuple(self.processes):self.kill(proc)

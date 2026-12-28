"""Owned local engine session; host can be Windows, numerical process stays Linux."""
from __future__ import annotations
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import time
import urllib.request
import webbrowser
import uuid
from .models import SlipstreamConfig
from .runtime import _prefix
from .wsl_status import wsl_problem

class Session:
    def __init__(self,config: SlipstreamConfig):
        self.config=config;self.token=secrets.token_urlsafe(32);self.process=None;self.stream=None
        self.base=f'http://127.0.0.1:{config.port}'
        self.url=self.base+'/whisper/open?token='+self.token
        self.identity=None;self.session_id=uuid.uuid4().hex

    def request(self,path,method='GET'):
        request=urllib.request.Request(self.base+path,method=method,headers={'Authorization':'Bearer '+self.token})
        # Never proxy or forward local authentication to a different service.
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),_NoRedirect())
        with opener.open(request,timeout=5) as response: return json.load(response)

    def start(self,log: Path, *, open_browser=True, cancel=None):
        if self.process is not None: raise ValueError('Session already started.')
        log=Path(log);log.parent.mkdir(parents=True,exist_ok=True);self.stream=log.open('wb')
        config=self.config
        command=([config.python,'-m','whisper.slipstream.server'] if config.runtime.mode=='native' else
            _prefix(config.runtime)+['setsid','--wait',config.python,'-m','whisper.slipstream.server'])
        try:
            self.process=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=self.stream,stderr=subprocess.STDOUT,
                start_new_session=os.name!='nt',creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name=='nt' else 0)
            payload={'config':config.model_dump(mode='json'),'token':self.token,'session_id':self.session_id}
            self.process.stdin.write(json.dumps(payload).encode());self.process.stdin.close()
            deadline=time.monotonic()+60
            while time.monotonic()<deadline:
                if cancel is not None and cancel.is_set(): raise ValueError('Launch cancelled.')
                if self.process.poll() is not None: break
                try:
                    identity=self.request('/whisper/health')
                    if identity.get('component')=='whisper-slipstream':
                        from whisper import __version__
                        if identity.get('whisper_version')!=__version__:
                            raise ValueError('Host and Linux engine versions differ; rerun the Slipstream setup for this checkout.')
                        self.identity=identity
                        if open_browser: webbrowser.open(self.url)
                        return identity
                except OSError: pass
                time.sleep(.2)
            raise ValueError('Slipstream did not start. Inspect '+str(log))
        except BaseException as exc:
            self.stop()
            if (config.runtime.mode=='wsl' and self.process is not None
                    and isinstance(exc, (ValueError, BrokenPipeError))
                    and not (cancel is not None and cancel.is_set())):
                try:
                    with log.open('rb') as stream:
                        problem=wsl_problem(config.runtime.distribution,stream.read(8192))
                except OSError:
                    problem=None
                if problem:
                    raise ValueError(problem) from exc
            raise

    def stop(self):
        if self.process is None: return
        try:
            if self.process.poll() is None:
                try: self.request('/whisper/shutdown',method='POST')
                except OSError: pass
                try: self.process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    if self.config.runtime.mode=='wsl':
                        result=subprocess.run(_prefix(self.config.runtime)+[self.config.python,'-c',_STOP_OWNED,self.config.workspace,self.session_id],capture_output=True,timeout=15)
                        if result.returncode: raise ValueError('WSL owned process-group cleanup failed; inspect this session. '+result.stderr.decode(errors='replace'))
                        self.process.wait(timeout=10)
                        return
                    subprocess.run([self.config.python,'-c',_STOP_OWNED,self.config.workspace,self.session_id],capture_output=True,timeout=15)
                    try: os.killpg(self.process.pid,signal.SIGKILL)
                    except ProcessLookupError: pass
                    self.process.wait(timeout=10)
        finally:
            if self.stream: self.stream.close()

class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs): raise ValueError('Unexpected redirect from local engine.')

_STOP_OWNED = r"""import json,os,signal,sys
from pathlib import Path
root=Path(sys.argv[1])/'.whisper-sessions'/sys.argv[2]
for path in sorted(root.glob('stage-*.json'))+list(root.glob('engine.json')):
 row=json.loads(path.read_text());pid=int(row['pid']);start=str(row['start'])
 try:
  if Path(f'/proc/{pid}/stat').read_text().split()[21]==start: os.killpg(pid,signal.SIGKILL)
 except (FileNotFoundError,ProcessLookupError): pass
"""

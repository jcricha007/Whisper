"""Loopback-only host for the stock Slipstream UI and API, plus Whisper review."""
from __future__ import annotations
import asyncio
from contextlib import asynccontextmanager
import hmac
import json
import os
from pathlib import Path
import secrets
import sys
import time

from .models import SlipstreamConfig
from . import VENDOR, UPSTREAM_COMMIT, backend, verify_vendor
from .runtime import probe
from .evidence import review

SHELL='''<!doctype html><html><head><meta charset="utf-8"><title>WHISPER · Slipstream</title>
<style>html,body{margin:0;height:100%;font:14px system-ui;background:#101a23;color:#dbeaf0}header{height:70px;padding:10px 18px;box-sizing:border-box;display:flex;align-items:center;gap:16px}b{color:#6de0e4}small{color:#c9d1d8}iframe{width:100%;height:calc(100% - 70px);border:0}button,select,a{background:#203342;color:#e2f4f7;padding:8px;border:1px solid #416074;border-radius:4px}a{text-decoration:none}#report{display:none;position:fixed;inset:75px 20px 20px;background:#14232f;border:1px solid #507385;padding:16px;overflow:auto}pre{white-space:pre-wrap}</style></head><body>
<header><div><b>WHISPER / Slipstream</b><br><small>Native Slipstream workflow · experimental CFD · physical validation unassessed</small></div>
<select id="runs" aria-label="Run to review"></select><button id="review">Review evidence</button><a id="export" download>Export evidence</a><button id="close">Close review</button></header>
<iframe src="/" title="Original Slipstream workbench"></iframe><section id="report"><pre id="text"></pre></section>
<script>const runs=document.querySelector('#runs');async function refresh(){const data=await(await fetch('/api/runs')).json();const previous=runs.value;runs.replaceChildren(...data.map(r=>{let o=document.createElement('option');o.value=r.id;o.textContent=r.name+' · '+r.status;return o}));if([...runs.options].some(o=>o.value===previous))runs.value=previous;document.querySelector('#export').href='/whisper/export/'+encodeURIComponent(runs.value)}
runs.onchange=()=>document.querySelector('#export').href='/whisper/export/'+encodeURIComponent(runs.value);document.querySelector('#review').onclick=async()=>{document.querySelector('#report').style.display='block';document.querySelector('#text').textContent=JSON.stringify(await(await fetch('/whisper/review/'+encodeURIComponent(runs.value))).json(),null,2)};document.querySelector('#close').onclick=()=>document.querySelector('#report').style.display='none';refresh();setInterval(refresh,5000)</script></body></html>'''

def create_app(config: SlipstreamConfig, token: str, registry=None):
    if os.name=='nt': raise ValueError('Run the engine on Linux or inside WSL.')
    verify_vendor()
    workspace=Path(config.workspace);workspace.mkdir(parents=True,exist_ok=True)
    if workspace.is_symlink(): raise ValueError('Workspace cannot be a symbolic link.')
    native=config.runtime.model_copy(update={'mode':'native'})
    identity=probe(native)
    shim=workspace/'bin/openfoam';shim.parent.mkdir(exist_ok=True)
    shim.write_text('#!'+sys.executable+'\nfrom whisper.slipstream.foamshim import main\nmain()\n')
    shim.chmod(0o700)
    os.environ.update(SLIPSTREAM_OPENFOAM=str(shim),SLIPSTREAM_DATA_DIR=str(workspace/'data'),
        SLIPSTREAM_STATIC=str(VENDOR/'ui'),WHISPER_FOAM_ROOT=config.runtime.root,
        WHISPER_SLIPSTREAM_WORKSPACE=str(workspace))
    # Configure the private stock modules before importing its app-level singleton.
    foamenv=backend('foamenv');foamenv._CANDIDATES.insert(0,str(shim));foamenv.OPENFOAM=str(shim)
    backend('foamcase').NPROCS=config.cores
    runner_module=backend('runner')
    from .runner import runner_class
    runner_module.Runner=runner_class(identity,config.run_timeout_seconds,registry)
    upstream=backend('main')
    from .auxiliary import AuxiliaryProcesses
    auxiliary=AuxiliaryProcesses(registry)
    backend('meshimport').run_foam=auxiliary.run
    backend('ondemand')._run_postprocess=auxiliary.postprocess
    from fastapi import FastAPI, Request, HTTPException
    from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, FileResponse
    from starlette.background import BackgroundTask
    @asynccontextmanager
    async def lifespan(app):
        try: yield
        finally:
            await asyncio.to_thread(auxiliary.shutdown)
            await asyncio.to_thread(upstream.runner.shutdown)
    app=FastAPI(title='WHISPER / Slipstream',lifespan=lifespan)
    app.state.upstream=upstream;app.state.runtime=identity
    authority=f'127.0.0.1:{config.port}'
    @app.middleware('http')
    async def boundary(request,call_next):
        if request.headers.get('host')!=authority: return JSONResponse({'detail':'Loopback authority required.'},status_code=403)
        origin=request.headers.get('origin')
        if origin and origin!='http://'+authority: return JSONResponse({'detail':'Same-origin client required.'},status_code=403)
        if request.url.path=='/whisper/open':
            supplied=request.query_params.get('token','')
            if not hmac.compare_digest(supplied,token): return JSONResponse({'detail':'Session token required.'},status_code=403)
            response=RedirectResponse('/whisper',status_code=303)
            response.set_cookie('whisper_session',token,httponly=True,samesite='strict')
            response.headers['Referrer-Policy']='no-referrer';return response
        supplied=request.cookies.get('whisper_session','')
        auth=request.headers.get('authorization','')
        if auth.startswith('Bearer '): supplied=auth[7:]
        if not hmac.compare_digest(supplied,token): return JSONResponse({'detail':'Open this workbench from WHISPER.'},status_code=403)
        return await call_next(request)
    @app.get('/whisper')
    def shell(): return HTMLResponse(SHELL,headers={'Referrer-Policy':'no-referrer'})
    @app.get('/whisper/health')
    def health():
        from whisper import __version__
        return {'ok':True,'component':'whisper-slipstream','upstream_commit':UPSTREAM_COMMIT,
            'whisper_version':__version__,
            'pid':os.getpid(),'runtime':identity,'workspace':str(workspace),
            'physical_validation':'not_assessed'}
    def run_directory(run_id):
        if run_id not in upstream.runner.states: raise HTTPException(404,'Unknown Slipstream run.')
        path=upstream.DATA_DIR/run_id
        if (upstream.runner.is_active(run_id) or run_id in upstream.runner.whisper_active
                or upstream.runner.get(run_id)['status'] not in ('done','error','cancelled')):
            raise HTTPException(409,'Wait for a terminal run before review/export.')
        return path
    @app.get('/whisper/review/{run_id}')
    def report(run_id: str):
        try: return review(run_directory(run_id))
        except (ValueError,OSError) as exc: raise HTTPException(422,str(exc)) from exc
    @app.get('/whisper/export/{run_id}')
    def export(run_id: str):
        from .bundles import export_evidence
        import tempfile
        p=run_directory(run_id)
        directory=Path(tempfile.mkdtemp(prefix='whisper-slipstream-export-'))
        try: out=export_evidence(p,directory/(run_id+'.whisper-slipstream'))
        except BaseException:
            import shutil
            shutil.rmtree(directory);raise
        import shutil
        return FileResponse(out,filename=out.name,background=BackgroundTask(shutil.rmtree,directory))
    @app.post('/whisper/shutdown')
    async def shutdown():
        await asyncio.to_thread(auxiliary.shutdown)
        await asyncio.to_thread(upstream.runner.shutdown)
        server=getattr(app.state,'server',None)
        if server: server.should_exit=True
        return {'stopping':True}
    app.mount('/',upstream.app)
    return app

def main():
    import uvicorn
    payload=json.load(sys.stdin)
    config=SlipstreamConfig.model_validate(payload['config']);token=payload['token']
    if not isinstance(token,str) or len(token)<32: raise ValueError('A fresh session token is required.')
    import fcntl
    workspace=Path(config.workspace);workspace.mkdir(parents=True,exist_ok=True)
    lock=(workspace/'.whisper-engine.lock').open('a+')
    fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    session_id=payload['session_id']
    if not isinstance(session_id,str) or len(session_id)!=32 or any(c not in '0123456789abcdef' for c in session_id):
        raise ValueError('Invalid owned session ID.')
    registry=workspace/'.whisper-sessions'/session_id;registry.mkdir(parents=True,exist_ok=False)
    from whisper.service import write_json
    pgid=os.getpgid(0)
    write_json(registry/'engine.json',{'pid':pgid,'start':Path('/proc/self/stat').read_text().split()[21]})
    app=create_app(config,token,registry)
    server=uvicorn.Server(uvicorn.Config(app,host='127.0.0.1',port=config.port,log_level='warning',access_log=False))
    app.state.server=server
    try: server.run()
    finally:
        import shutil
        shutil.rmtree(registry,ignore_errors=True)
        lock.close()

if __name__=='__main__': main()

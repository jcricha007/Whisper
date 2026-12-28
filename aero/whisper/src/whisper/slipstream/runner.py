"""Small ownership/evidence adapter around the unmodified upstream Runner."""
from __future__ import annotations
import json
import os
import re
import shutil
import signal
import subprocess
import time
from pathlib import Path
from whisper.service import write_json
from . import backend
from .evidence import seal, files, review
from .layer_evidence import (capture_layer_evidence, ensure_layer_fields,
                             measured_layers_pass, read_layer_coverage)

StockRunner=backend('runner').Runner
Cancelled=backend('runner')._Cancelled


def _ensure_ascii_write_format(case):
    """Adapt an owned generated case without changing the pinned vendor tree."""
    control=Path(case)/'system/controlDict'
    if not control.is_file():
        return
    text=control.read_text()
    entries=re.findall(r'(?m)^\s*writeFormat\s+(ascii|binary)\s*;',text)
    if entries==['ascii']:
        return
    if entries!=['binary']:
        raise ValueError('Owned controlDict must declare one admitted writeFormat.')
    converted,count=re.subn(r'(?m)^(\s*writeFormat\s+)binary(\s*;)',r'\1ascii\2',text)
    if count!=1:
        raise ValueError('Could not make owned OpenFOAM evidence reviewable.')
    control.write_text(converted)

def runner_class(runtime_identity, timeout_seconds, registry=None):
    class WhisperRunner(StockRunner):
        def __init__(self,data_dir):
            self.whisper_stages={};self.whisper_started={};self.whisper_active=set();self.whisper_closing=False
            super().__init__(data_dir)

        def _load_existing(self):
            # Opening history is read-only with respect to analysis; never requeue on startup.
            for d in sorted(self.data_dir.iterdir()):
                if not d.is_dir() or not (d/'state.json').exists(): continue
                state=json.loads((d/'state.json').read_text())
                if state.get('status') not in backend('runner').TERMINAL:
                    state.update(status='error',error='Interrupted session; explicit Re-run required.',message='Interrupted session; explicit Re-run required.')
                    write_json(d/'state.json',state)
                self.states[state['id']]=state

        def _execute(self,run_id):
            if self.whisper_closing: raise Cancelled()
            self.whisper_active.add(run_id);self.whisper_stages[run_id]=[];self.whisper_started[run_id]=time.monotonic()
            rd=self.run_dir(run_id);inputs=rd/'whisper-inputs';inputs.mkdir(exist_ok=False)
            state=self.get(run_id)
            write_json(inputs/'request.json',{'config':state['config'],'upstream_state':state,
                'runtime':runtime_identity,'timeout_seconds':timeout_seconds})
            for name in ('config.json','model.stl'):
                if (rd/name).exists(): shutil.copyfile(rd/name,inputs/name)
            # Reused mesh quality/layer evidence is captured before its source may be removed.
            source_id=state['config'].get('mesh_from')
            if source_id:
                source=self.run_dir(source_id)
                previous=review(source)
                if previous['integrity']!='passed': raise ValueError('Reusable mesh evidence changed.')
                write_json(inputs/'reused-mesh-evidence.json',previous)
                write_json(inputs/'reused-mesh-files.json',files(source/'case/constant/polyMesh'))
            return super()._execute(run_id)

        def _reuse_mesh(self,case,source_id,run_id):
            super()._reuse_mesh(case,source_id,run_id)
            original=json.loads((self.run_dir(run_id)/'whisper-inputs/reused-mesh-files.json').read_text())
            expected={k:v for k,v in original.items() if k.split('/')[0]!='sets' and not k.startswith('cellZones')}
            if files(case/'constant/polyMesh')!=expected:
                raise ValueError('Reused mesh changed while being captured.')

        def _foam(self,case,cmd,log_name,run_id,progress_cb=None,check=True):
            if self.whisper_closing or run_id in self._cancel: raise Cancelled()
            # The pinned upstream case defaults to release-specific binary
            # fields.  Adapt only this owned generated case so immutable
            # qualification export can parse documented ASCII grammar.
            _ensure_ascii_write_format(case)
            # Preserve the requested mesh/physics. Stock Slipstream can retry a
            # failed snappy stage with layers disabled; WHISPER stops instead.
            if 'snappyHexMesh' in cmd.split():
                check=True
                ensure_layer_fields(case)
            if any(tool in cmd.split() for tool in ('simpleFoam','rhoSimpleFoam','rhoCentralFoam')) and '-parallel' in cmd.split():
                self._admit_solver_mesh(case,run_id)
            inputs=self.run_dir(run_id)/'whisper-inputs'
            from whisper.validation import sha256_file
            rd=self.run_dir(run_id)
            for name in ('config.json','model.stl'):
                if (inputs/name).exists() and sha256_file(inputs/name)!=sha256_file(rd/name):
                    raise ValueError('Original captured input changed before native execution: '+name)
            if not (inputs/'generated').exists() and (case/'system').exists():
                for name in ('system','0','constant'):
                    if (case/name).exists():
                        shutil.copytree(case/name,inputs/'generated'/name,
                            ignore=shutil.ignore_patterns('polyMesh'),symlinks=True)
                write_json(inputs/'transform.json',{'config':self.get(run_id)['config'],'model':self.get(run_id).get('model'),
                    'convention':'Scale; subtract _c1; Rx(roll); Ry(pitch); Rz(-yaw); subtract _c2; flow +X, up +Z. Native Slipstream frame.'})
            stages=self.whisper_stages.setdefault(run_id,[])
            index=len(stages);log=case/log_name
            # Keep every attempt; stock retries reuse the same log filename.
            stage_dir=self.run_dir(run_id)/'whisper-stages';stage_dir.mkdir(exist_ok=True)
            from .foamshim import parse_command
            import shlex
            fragment='cd '+shlex.quote(str(case))+' && '+cmd+' > '+shlex.quote(str(log))+' 2>&1'
            parse_command(fragment)
            shim=backend('foamenv').find_openfoam()
            self.update(run_id,log=log_name)
            started=time.monotonic();status='running';code=None
            entry={'index':index,'command':cmd,'case':str(case),'log':log_name,'status':status,'return_code':None}
            stages.append(entry)
            proc=subprocess.Popen([shim,'-c',fragment],start_new_session=True)
            self._proc=proc
            ownership=Path(registry)/f'stage-{proc.pid}.json' if registry else None
            if ownership:
                try: start=Path(f'/proc/{proc.pid}/stat').read_text().split()[21]
                except FileNotFoundError: start=None  # Some isolated test hosts hide child /proc identities.
                write_json(ownership,{'pid':proc.pid,'start':start})
            completed_code=None
            try:
                while proc.poll() is None:
                    if self.whisper_closing or run_id in self._cancel:
                        status='cancelled';raise Cancelled()
                    if time.monotonic()-self.whisper_started[run_id]>timeout_seconds:
                        status='timed_out';raise RuntimeError('WHISPER owned run exceeded its captured timeout.')
                    if progress_cb: progress_cb()
                    time.sleep(.2)
                code=proc.returncode;status='completed' if code==0 else 'failed'
                if check and code:
                    raise RuntimeError(f'{cmd} failed (exit {code}).\n'+self._log_tail(log,30))
                completed_code=code
            finally:
                self._kill_proc(proc)
                code=proc.wait();self._proc=None
                if ownership: ownership.unlink(missing_ok=True)
                if status=='running': status='cancelled' if run_id in self._cancel else 'failed'
                entry.update(status=status,return_code=code,elapsed_seconds=time.monotonic()-started)
                if log.exists(): shutil.copyfile(log,stage_dir/f'{index:03d}.log')
                write_json(stage_dir/'stages.json',{'stages':stages})
            if (completed_code == 0 and 'snappyHexMesh' in cmd.split()
                    and backend('foamcase').layer_settings(self.get(run_id)['config'])['count'] > 0):
                capture_layer_evidence(case)
            # yPlus is already an upstream-owned non-fatal observation. Capture
            # OpenFOAM's own cell-centre field beside it so qualification can
            # measure wall-normal first-cell distance without reconstructing or
            # approximating polyhedral cell centroids in Whisper.
            if (completed_code==0 and '-func yPlus ' in cmd
                    and not self.whisper_closing and run_id not in self._cancel):
                self.update(run_id,message='Writing native cell centres for wall evidence')
                self._foam(case,cmd.replace('-func yPlus ','-func writeCellCentres '),
                           'log.writeCellCentres',run_id,check=False)
            return completed_code

        def _admit_solver_mesh(self,case,run_id):
            from .evidence import mesh_checks
            mesh=mesh_checks((case/'log.checkMesh').read_text(errors='replace'))
            if not mesh['mesh_ok'] or mesh['regions']!=1 or not mesh['min_volume_m3'] or mesh['min_volume_m3']<=0:
                raise ValueError('OpenFOAM mesh checks failed; solving is blocked. Inspect log.checkMesh.')
            config=self.get(run_id)['config']
            if config.get('mesh_import'): return  # External near-wall coverage remains unassessed.
            requested=backend('foamcase').layer_settings(config)['count']
            if not requested: return  # Explicit upstream inviscid/no-layer exploration.
            if config.get('mesh_from'):
                source=self.run_dir(run_id)/'whisper-inputs/reused-mesh-evidence.json'
                coverage=json.loads(source.read_text()).get('layer_coverage')
            else:
                try:
                    coverage=read_layer_coverage(case/'whisper-layer-evidence')
                except (OSError, ValueError):
                    coverage=None
            if not measured_layers_pass(coverage):
                raise ValueError('Native nSurfaceLayers does not establish layers on >=70% of model faces; solving is blocked. Thickness percentage is not face coverage.')

        def _clean_if_failed(self,run_id):
            # Unlike upstream, keep failed meshes/fields for inspection and capture terminal evidence once.
            if run_id not in self.whisper_active: return
            state=self.get(run_id)
            try:
                from .runtime import probe
                from .models import FoamRuntime
                runtime=dict(runtime_identity)
                try: runtime['unchanged_at_terminal']=probe(FoamRuntime.model_validate(runtime_identity['runtime']))['identities']==runtime_identity['identities']
                except (OSError,ValueError) as exc:
                    runtime['unchanged_at_terminal']=False;runtime['terminal_probe_error']=str(exc)
                from whisper.validation import sha256_file
                shim=backend('foamenv').find_openfoam()
                runtime['wrapper_sha256']=sha256_file(Path(shim))
                import importlib.metadata
                runtime['python_dependencies']={name:importlib.metadata.version(name) for name in ('whisper-cfd','trimesh','numpy','scipy','meshio','fastapi')}
                seal(self.run_dir(run_id),state,self.whisper_stages.get(run_id,[]),runtime)
            except (OSError,ValueError) as exc:
                self.update(run_id,whisper_evidence_error=str(exc))
            finally: self.whisper_active.discard(run_id)

        @staticmethod
        def _kill_proc(proc):
            try: os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError: pass
            proc.wait(timeout=10)

        def shutdown(self):
            self.whisper_closing=True
            for state in self.list():
                if state['status'] not in backend('runner').TERMINAL: self.cancel(state['id'])
            if self._proc is not None: self._kill_proc(self._proc)
            deadline=time.monotonic()+15
            while (self.current is not None or self.whisper_active) and time.monotonic()<deadline: time.sleep(.05)
    return WhisperRunner


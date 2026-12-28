"""Explicit manufactured retained evidence for platform-neutral assessment tests.

No executable, config text, or subprocess is evaluated. Not solver acceptance.
"""
import hashlib
import shutil
from pathlib import Path
from datetime import UTC, datetime

from whisper.adapters.su2 import _inventory
from whisper.manifest import build_manifest
from whisper.owned_su2 import _capability
from whisper.models import ExecutionRecord, ExecutionStatus
from whisper.service import write_json


def write_history(path, *, spatial=False, unconverged=False):
    if spatial:
        columns='Inner_Iter,rms[Rho],rms[RhoU],rms[RhoV],rms[RhoW],rms[RhoE],CL,CD,CSF,CMx,CMy,CMz'
        rows=[str(i)+','+','.join([str(-2 if unconverged else -2-i*.25)]*5)+',.3,.02,.001,.002,.003,.004' for i in range(1,31)]
    else:
        columns='Inner_Iter,rms[Rho],CL,CD,CMz'
        rows=[f'{i},{-2-i*.25:.8f},{.3+(30-i)*.000001:.8f},{.02+(30-i)*.0000001:.9f},-.01' for i in range(1,31)]
    path.write_text(columns+'\n'+'\n'.join(rows)+'\n')


def synthetic_run(case, native, config, output):
    output=Path(output);output.mkdir()
    native=Path(native)
    shutil.copytree(native,output/'inputs');shutil.copytree(native,output/'native_case')
    spatial='NDIME= 3' in (native/'mesh.su2').read_text()
    write_history(output/'native_case/history.csv',spatial=spatial)
    (output/'stdout.log').write_text('MANUFACTURED TEST EVIDENCE; no process executed\n')
    (output/'stderr.log').write_text('')
    manifest=build_manifest(case,selected_capability=_capability({'version':'8.5.0'}))
    write_json(output/'manifest.json',manifest.model_dump(mode='json'))
    now=datetime.now(UTC).isoformat()
    record=ExecutionRecord(run_id='wr_'+hashlib.sha256(str(output).encode()).hexdigest()[:16],
        manifest_id=manifest.manifest_id,case_sha256=manifest.case_sha256,geometry_sha256=manifest.case.geometry.sha256,
        config_path=str(config),input_snapshot_directory='inputs',executable_sha256='0'*64,
        backend='su2',backend_version='8.5.0',adapter_version='synthetic-test-only',command=['not-executed',str(config)],
        environment={},working_directory='native_case',started_at_utc=now,finished_at_utc=now,elapsed_seconds=1.,
        status=ExecutionStatus.COMPLETED,return_code=0,timed_out=False,stdout_path='stdout.log',stderr_path='stderr.log',
        input_artifacts=_inventory(output/'inputs'),output_artifacts=_inventory(output),
        warning='Manufactured retained fixture; never process, solver, or physical acceptance.')
    write_json(output/'execution.json',record.model_dump(mode='json'))
    return record


def fake_owner_type():
    """Cross-platform canonical orchestration fake, never a production fallback."""
    import os
    class FakeOwner:
        def __init__(self,image,digest,cwd,stdout_path,stderr_path,*,probe=False,timeout_seconds=300,pre_resume=None):
            if pre_resume:pre_resume()
            self.stdout=b'SU2 v8.5.0 "Harrier", The Open-Source CFD Code\n' if probe else b'SYNTHETIC owned process fixture\n'
            self.stderr=b'';self.finished=True
            failed=not probe and bool(os.environ.get('WHISPER_TEST_FAILURE'))
            self.termination=dict(status='failed' if failed else 'completed',return_code=7 if failed else 0,
                elapsed_seconds=1.,timed_out=False,root_exited=True,cleanup_verified=True,
                output_budget_exceeded=False,executable_unchanged=True)
            stdout_path.write_bytes(self.stdout);stderr_path.write_bytes(self.stderr)
            if not probe and not failed:write_history(cwd/'history.csv',spatial=True,
                unconverged=bool(os.environ.get('WHISPER_TEST_UNCONVERGED')))
        def cancel(self):pass
        def close(self):pass
    return FakeOwner

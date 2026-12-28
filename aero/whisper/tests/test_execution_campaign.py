"""Execution campaign fixtures use a fake canonical service, never a solver."""
import json
import threading
import sys
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from whisper.cli import app
from whisper import execution_campaign as campaign_module
from whisper.execution_campaign import (advance_execution_campaign,
    cancel_execution_campaign, create_execution_campaign, execution_campaign_status,
    retry_execution_campaign_case)
from whisper.models import ConvergenceCriteria, ExecutionStatus
from whisper.service import RunSummary, write_json
from whisper.validation import sha256_file


def plan(tmp_path, count=2):
    tmp_path.mkdir(parents=True,exist_ok=True)
    cases=[]
    for index in range(count):
        package=tmp_path/f'package-{index+1}';package.mkdir()
        (package/'receipt.json').write_text(json.dumps({'fixture':index+1}))
        cases.append({'name':f'grid-{index+1}','prepared_package':package.name})
    request=tmp_path/'execution-campaign.json'
    request.write_text(json.dumps({'timeout_seconds':30,'cases':cases}))
    return request,cases


@pytest.fixture
def fake_service(monkeypatch):
    from whisper import execution_campaign as service
    monkeypatch.setattr(service,'verify_prepared',lambda package: {'verified':str(package)})
    monkeypatch.setattr(service,'verify_execution',lambda run: {'passed':True,'errors':[]})
    def solve(package,output,**kwargs):
        output.mkdir(parents=True)
        write_json(output/'execution.json',{'fixture':'execution'})
        write_json(output/'result.json',{'fixture':'result'})
        summary=RunSummary(run_id=output.parent.parent.name,case_sha256='a'*64,
            execution=ExecutionStatus.COMPLETED,integrity='passed',numerical_checks='passed',
            criteria=ConvergenceCriteria(),execution_sha256=sha256_file(output/'execution.json'),
            result_sha256=sha256_file(output/'result.json'),
            prepared_receipt_sha256=sha256_file(package/'receipt.json'))
        write_json(output/'job.json',summary.model_dump(mode='json'))
        return SimpleNamespace(summary=summary,execution=SimpleNamespace(status=ExecutionStatus.COMPLETED))
    monkeypatch.setattr(service,'solve_prepared',solve)
    return service


def test_create_advance_resume_and_reverify(tmp_path,fake_service):
    request,_=plan(tmp_path);state=create_execution_campaign(request,tmp_path/'active')
    assert state['status']=='pending'
    state=advance_execution_campaign(tmp_path/'active',executable='admitted-su2')
    assert [case['status'] for case in state['cases']]==['passed','pending']
    state=advance_execution_campaign(tmp_path/'active')
    assert state['status']=='complete' and state['passed'] is True
    assert execution_campaign_status(tmp_path/'active')==state
    assert (tmp_path/'active/runs/grid-1/attempt-001/receipt.json').is_file()


def test_tampered_run_is_rejected(tmp_path,fake_service):
    request,_=plan(tmp_path,1);create_execution_campaign(request,tmp_path/'active')
    advance_execution_campaign(tmp_path/'active')
    (tmp_path/'active/runs/grid-1/attempt-001/run/result.json').write_text('{}')
    with pytest.raises(ValueError,match='evidence changed'):
        execution_campaign_status(tmp_path/'active')


def test_prepared_identity_is_bound_and_output_cannot_overlap(tmp_path,fake_service):
    request,_=plan(tmp_path,1)
    with pytest.raises(ValueError,match='must not overlap'):
        create_execution_campaign(request,tmp_path/'package-1/campaign')
    create_execution_campaign(request,tmp_path/'active')
    (tmp_path/'package-1/receipt.json').write_text(json.dumps({'fixture':'replacement'}))
    state=advance_execution_campaign(tmp_path/'active')
    assert state['cases'][0]['status']=='failed'
    assert 'changed after campaign creation' in state['cases'][0]['error']


def test_all_sealed_attempts_and_native_artifacts_are_reverified(tmp_path,fake_service,monkeypatch):
    request,_=plan(tmp_path,1);create_execution_campaign(request,tmp_path/'active')
    original=fake_service.solve_prepared
    def reviewed(package,output,**kwargs):
        result=original(package,output,**kwargs)
        data=result.summary.model_dump(mode='json');data['numerical_checks']='failed'
        summary=RunSummary.model_validate(data);write_json(output/'job.json',summary.model_dump(mode='json'))
        return SimpleNamespace(summary=summary)
    monkeypatch.setattr(fake_service,'solve_prepared',reviewed)
    advance_execution_campaign(tmp_path/'active')
    retry_execution_campaign_case(tmp_path/'active','grid-1')
    monkeypatch.setattr(fake_service,'solve_prepared',original)
    advance_execution_campaign(tmp_path/'active')
    first=tmp_path/'active/runs/grid-1/attempt-001'
    (first/'receipt.json').write_text('{}')
    with pytest.raises(ValueError,match='attempt receipt'):
        execution_campaign_status(tmp_path/'active')

    # A solver artifact failure from the canonical verifier is also fatal.
    # Restore the receipt hash-bound bytes by creating a fresh campaign.
    other=tmp_path/'other';request2,_=plan(other,1);create_execution_campaign(request2,other/'active')
    advance_execution_campaign(other/'active')
    monkeypatch.setattr(fake_service,'verify_execution',lambda run: {'passed':False,'errors':['artifact']})
    with pytest.raises(ValueError,match='artifact verification failed'):
        execution_campaign_status(other/'active')


def test_state_schema_rejects_wrong_cancel_type_and_extra_keys(tmp_path,fake_service):
    request,_=plan(tmp_path,1);create_execution_campaign(request,tmp_path/'active')
    path=tmp_path/'active/state.json';state=json.loads(path.read_text())
    state['cancelled']='false';path.write_text(json.dumps(state))
    with pytest.raises(ValueError,match='Invalid execution campaign state'):
        execution_campaign_status(tmp_path/'active')
    state['cancelled']=False;state['surprise']=1;path.write_text(json.dumps(state))
    with pytest.raises(ValueError,match='Invalid execution campaign state'):
        execution_campaign_status(tmp_path/'active')


def test_cancel_cannot_overwrite_an_active_advance(tmp_path,fake_service,monkeypatch):
    request,_=plan(tmp_path,1);create_execution_campaign(request,tmp_path/'active')
    original=fake_service.solve_prepared; entered=threading.Event(); release=threading.Event()
    def blocked(package,output,**kwargs):
        entered.set(); assert release.wait(5); return original(package,output,**kwargs)
    monkeypatch.setattr(fake_service,'solve_prepared',blocked)
    outcomes=[]
    worker=threading.Thread(target=lambda: outcomes.append(advance_execution_campaign(tmp_path/'active')))
    worker.start(); assert entered.wait(5)
    errors=[]
    canceller=threading.Thread(target=lambda: _cancel(errors,tmp_path/'active'))
    canceller.start(); canceller.join(.1)
    assert canceller.is_alive(), 'cancel writer must wait for the active lifecycle owner'
    release.set();worker.join(5);canceller.join(5)
    assert outcomes[0]['status']=='complete'
    assert errors and isinstance(errors[0],ValueError)
    assert execution_campaign_status(tmp_path/'active')['cancelled'] is False


def test_windows_lock_retries_beyond_legacy_ten_second_budget(tmp_path,monkeypatch):
    calls={'blocked':0}
    def locking(descriptor,mode,count):
        if mode==msvcrt.LK_NBLCK and calls['blocked']<205:
            calls['blocked']+=1;raise OSError(13,'locked')
    # Exercise the Windows retry contract on every host without importing a
    # platform-only module during collection or replacing production locking.
    msvcrt = SimpleNamespace(LK_NBLCK=1, LK_UNLCK=0, locking=locking)
    monkeypatch.setitem(sys.modules, 'msvcrt', msvcrt)
    monkeypatch.setattr(campaign_module.time,'sleep',lambda seconds:None)
    with campaign_module._campaign_lock(tmp_path): pass
    assert calls['blocked']==205


def _cancel(errors,root):
    try: cancel_execution_campaign(root)
    except Exception as exc: errors.append(exc)


def test_interruption_checkpoint_retains_partial_and_retries_new_attempt(tmp_path,fake_service,monkeypatch):
    request,_=plan(tmp_path,1);create_execution_campaign(request,tmp_path/'active')
    def interrupt(package,output,**kwargs):
        output.parent.mkdir(parents=True,exist_ok=True);(output.parent/'partial.log').write_text('retained')
        raise KeyboardInterrupt
    monkeypatch.setattr(fake_service,'solve_prepared',interrupt)
    with pytest.raises(KeyboardInterrupt): advance_execution_campaign(tmp_path/'active')
    assert json.loads((tmp_path/'active/state.json').read_text())['cases'][0]['status']=='running'
    recovered=advance_execution_campaign(tmp_path/'active')
    assert recovered['cases'][0]['status']=='failed'
    retry_execution_campaign_case(tmp_path/'active','grid-1')
    monkeypatch.setattr(fake_service,'solve_prepared',fake_service.__dict__.get('_unused',lambda *a,**k:None))
    # Restore a valid fake service without undoing fixture monkeypatches.
    def solve(package,output,**kwargs):
        output.mkdir(parents=True);write_json(output/'execution.json',{'fixture':'execution'})
        write_json(output/'result.json',{'fixture':'result'})
        summary=RunSummary(run_id='retry',case_sha256='a'*64,execution=ExecutionStatus.COMPLETED,
            integrity='passed',numerical_checks='passed',criteria=ConvergenceCriteria(),
            execution_sha256=sha256_file(output/'execution.json'),result_sha256=sha256_file(output/'result.json'),
            prepared_receipt_sha256=sha256_file(package/'receipt.json'))
        write_json(output/'job.json',summary.model_dump(mode='json'));return SimpleNamespace(summary=summary)
    monkeypatch.setattr(fake_service,'solve_prepared',solve)
    completed=advance_execution_campaign(tmp_path/'active')
    assert completed['status']=='complete' and completed['cases'][0]['attempts']==2
    assert (tmp_path/'active/runs/grid-1/attempt-001/partial.log').read_text()=='retained'


def test_timeout_bound_cancel_and_cli(tmp_path,fake_service):
    request,_=plan(tmp_path,1);data=json.loads(request.read_text());data['timeout_seconds']=901
    request.write_text(json.dumps(data))
    with pytest.raises(ValueError):create_execution_campaign(request,tmp_path/'bad')
    valid=tmp_path/'valid';request,_=plan(valid,1)
    create_execution_campaign(request,valid/'active')
    state=cancel_execution_campaign(valid/'active')
    assert state['status']=='cancelled'
    with pytest.raises(ValueError,match='cancelled'):advance_execution_campaign(valid/'active')
    other=tmp_path/'other';other.mkdir();request2,cases=plan(other,1)
    result=CliRunner().invoke(app,['qualification','create-execution-campaign',str(request2),
                                    '--output',str(other/'active')])
    assert result.exit_code==0,result.output


def test_reviewed_failure_is_retained_and_retryable(tmp_path,fake_service,monkeypatch):
    request,_=plan(tmp_path,1);create_execution_campaign(request,tmp_path/'active')
    original=fake_service.solve_prepared
    def inconclusive(package,output,**kwargs):
        result=original(package,output,**kwargs)
        data=result.summary.model_dump(mode='json');data['numerical_checks']='failed'
        summary=RunSummary.model_validate(data);write_json(output/'job.json',summary.model_dump(mode='json'))
        return SimpleNamespace(summary=summary)
    monkeypatch.setattr(fake_service,'solve_prepared',inconclusive)
    state=advance_execution_campaign(tmp_path/'active')
    assert state['cases'][0]['status']=='reviewed_failed'
    retry_execution_campaign_case(tmp_path/'active','grid-1')
    assert execution_campaign_status(tmp_path/'active')['cases'][0]['status']=='pending'


def test_attempt_receipt_cannot_claim_another_prepared_package(tmp_path,fake_service):
    request,_=plan(tmp_path,1)
    root=tmp_path/'active';create_execution_campaign(request,root)
    advance_execution_campaign(root)
    receipt_path=root/'runs/grid-1/attempt-001/receipt.json'
    receipt=json.loads(receipt_path.read_text());receipt['package_receipt_sha256']='b'*64
    write_json(receipt_path,receipt)
    state=json.loads((root/'state.json').read_text())
    state['cases'][0]['attempt_history'][0]['receipt_sha256']=sha256_file(receipt_path)
    write_json(root/'state.json',state)
    with pytest.raises(ValueError,match='identity mismatch'):execution_campaign_status(root)


def test_captured_campaign_can_reuse_one_package_after_relocation(tmp_path,fake_service):
    import shutil
    request,cases=plan(tmp_path/'source',1)
    cases.append(dict(name='repeat',prepared_package=cases[0]['prepared_package']))
    request.write_text(json.dumps(dict(cases=cases,timeout_seconds=30)))
    root=tmp_path/'captured';create_execution_campaign(request,root,capture_sources=True)
    moved=tmp_path/'moved';shutil.move(root,moved);shutil.rmtree(request.parent)
    advance_execution_campaign(moved)
    assert advance_execution_campaign(moved)['status']=='complete'

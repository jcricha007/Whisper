"""Campaign lifecycle fixtures import manufactured evidence; no solver runs."""
import json
import shutil

import pytest
from typer.testing import CliRunner

from whisper.qualification.campaign import (advance_campaign,campaign_status,cancel_campaign,
                                              create_campaign,retry_campaign_case)
from whisper.qualification.capture import capture_benchmark,capture_run
from whisper.qualification.cli import app
from whisper.qualification.review import review_run
from whisper.service import write_json


def request(tmp_path,sources,exported,count=2):
    capture_benchmark('tmr-flatplate-sa',tmp_path/'benchmark',sources=sources)
    cases=[]
    for i in range(count):
        path=exported(cells=1000*(i+1),qoi=1.0+.01*i)
        cases.append({'name':f'grid-{i+1}','run_request':path.relative_to(tmp_path).as_posix()})
    path=tmp_path/'campaign-request.json'
    path.write_text(json.dumps({'benchmark':'tmr-flatplate-sa','benchmark_capture':'benchmark','cases':cases}))
    return path,cases


def test_campaign_plans_advances_resumes_and_reverifies(tmp_path,sources,exported):
    source,_=request(tmp_path,sources,exported)
    state=create_campaign(source,tmp_path/'campaign')
    assert state['status']=='pending' and [c['status'] for c in state['cases']]==['pending','pending']
    state=advance_campaign(tmp_path/'campaign')
    assert [c['status'] for c in state['cases']]==['passed','pending']
    state=advance_campaign(tmp_path/'campaign')
    assert state['status']=='complete' and state['passed'] is True
    assert advance_campaign(tmp_path/'campaign')==state
    assert campaign_status(tmp_path/'campaign')==state
    assert (tmp_path/'campaign/runs/grid-1/attempt-001/review.json').is_file()


def test_failed_review_is_retained_and_retry_uses_new_attempt(tmp_path,sources,exported):
    source,cases=request(tmp_path,sources,exported,count=1)
    run_request=tmp_path/cases[0]['run_request'];data=json.loads(run_request.read_text())
    execution=run_request.parent/data['files']['execution'];record=json.loads(execution.read_text());record['exit_code']=9
    execution.write_text(json.dumps(record))
    create_campaign(source,tmp_path/'campaign');state=advance_campaign(tmp_path/'campaign')
    assert state['status']=='failed' and state['cases'][0]['status']=='reviewed_failed'
    assert (tmp_path/'campaign/runs/grid-1/attempt-001/capture/receipt.json').is_file()
    record['exit_code']=0;execution.write_text(json.dumps(record))
    retry_campaign_case(tmp_path/'campaign','grid-1');state=advance_campaign(tmp_path/'campaign')
    assert state['status']=='complete' and state['cases'][0]['attempts']==2
    assert (tmp_path/'campaign/runs/grid-1/attempt-002/review.json').is_file()


def test_cancel_retains_plan_and_blocks_advance(tmp_path,sources,exported):
    source,_=request(tmp_path,sources,exported,count=1);create_campaign(source,tmp_path/'campaign')
    state=cancel_campaign(tmp_path/'campaign')
    assert state['status']=='cancelled' and state['cases'][0]['status']=='pending'
    with pytest.raises(ValueError,match='cancelled'): advance_campaign(tmp_path/'campaign')


def test_campaign_detects_request_and_review_drift(tmp_path,sources,exported):
    source,_=request(tmp_path,sources,exported,count=1);create_campaign(source,tmp_path/'campaign')
    original=(tmp_path/'campaign/source-request.json').read_bytes()
    (tmp_path/'campaign/source-request.json').write_text('{}')
    with pytest.raises(ValueError,match='changed'): campaign_status(tmp_path/'campaign')
    (tmp_path/'campaign/source-request.json').write_bytes(original)
    advance_campaign(tmp_path/'campaign')
    review=tmp_path/'campaign/runs/grid-1/attempt-001/review.json';review.write_text('{}')
    with pytest.raises(ValueError,match='drift'):campaign_status(tmp_path/'campaign')


def test_cli_create_advance_status(tmp_path,sources,exported):
    source,_=request(tmp_path,sources,exported,count=1);runner=CliRunner()
    result=runner.invoke(app,['create-campaign',str(source),'--output',str(tmp_path/'campaign')])
    assert result.exit_code==0,result.output
    result=runner.invoke(app,['advance-campaign',str(tmp_path/'campaign')])
    assert result.exit_code==0,result.output
    result=runner.invoke(app,['campaign-status',str(tmp_path/'campaign')])
    assert result.exit_code==0 and json.loads(result.output)['status']=='complete'


@pytest.mark.parametrize('mutation', ['remove','reorder','negative_attempts'])
def test_mutable_state_cannot_change_immutable_case_identity(tmp_path,sources,exported,mutation):
    source,_=request(tmp_path,sources,exported);create_campaign(source,tmp_path/'campaign')
    path=tmp_path/'campaign/state.json';state=json.loads(path.read_text())
    if mutation=='remove': state['cases'].pop()
    elif mutation=='reorder': state['cases'].reverse()
    else: state['cases'][0]['attempts']=-1
    path.write_text(json.dumps(state))
    with pytest.raises(ValueError,match='case identity|Malformed'):campaign_status(tmp_path/'campaign')


def test_failed_review_cannot_be_relabelled_passed(tmp_path,sources,exported):
    source,cases=request(tmp_path,sources,exported,count=1)
    run_request=tmp_path/cases[0]['run_request'];data=json.loads(run_request.read_text())
    execution=run_request.parent/data['files']['execution'];record=json.loads(execution.read_text());record['exit_code']=9
    execution.write_text(json.dumps(record));create_campaign(source,tmp_path/'campaign');advance_campaign(tmp_path/'campaign')
    path=tmp_path/'campaign/state.json';state=json.loads(path.read_text());state['cases'][0]['status']='passed';path.write_text(json.dumps(state))
    with pytest.raises(ValueError,match='status differs'):campaign_status(tmp_path/'campaign')


def test_cross_benchmark_import_cannot_complete_campaign(tmp_path,sources,exported):
    capture_benchmark('tmr-flatplate-sa',tmp_path/'benchmark',sources=sources)
    run=exported(benchmark='tmr-onera-m6-2308')
    source=tmp_path/'campaign-request.json';source.write_text(json.dumps({'benchmark':'tmr-flatplate-sa',
        'benchmark_capture':'benchmark','cases':[{'name':'wrong-case','run_request':run.relative_to(tmp_path).as_posix()}]}))
    create_campaign(source,tmp_path/'campaign');state=advance_campaign(tmp_path/'campaign')
    assert state['status']=='failed' and 'benchmark differs' in state['cases'][0]['error']


@pytest.mark.parametrize('replacement', ['alias',None])
def test_case_cannot_alias_or_omit_another_cases_attempt(tmp_path,sources,exported,replacement):
    source,_=request(tmp_path,sources,exported);create_campaign(source,tmp_path/'campaign')
    advance_campaign(tmp_path/'campaign');advance_campaign(tmp_path/'campaign')
    path=tmp_path/'campaign/state.json';state=json.loads(path.read_text())
    state['cases'][1]['latest_attempt']=(state['cases'][0]['latest_attempt'] if replacement=='alias' else None)
    path.write_text(json.dumps(state))
    with pytest.raises(ValueError,match='attempt identity'):
        campaign_status(tmp_path/'campaign')


def test_interrupted_attempt_checkpoint_is_recovered_without_deleting_artifacts(tmp_path,sources,exported,monkeypatch):
    source,_=request(tmp_path,sources,exported,count=1);create_campaign(source,tmp_path/'campaign')
    from whisper.qualification import campaign as service
    original_capture_run=service.capture_run
    def interrupt(source_path,output,**kwargs):
        output.parent.mkdir(parents=True,exist_ok=True)
        (output.parent/'partial.log').write_text('retained interruption evidence')
        raise KeyboardInterrupt('simulated interruption')
    monkeypatch.setattr(service,'capture_run',interrupt)
    with pytest.raises(KeyboardInterrupt): advance_campaign(tmp_path/'campaign')
    raw=json.loads((tmp_path/'campaign/state.json').read_text())
    assert raw['cases'][0]['status']=='running' and raw['cases'][0]['attempts']==1
    assert (tmp_path/'campaign/runs/grid-1/attempt-001/partial.log').read_text()=='retained interruption evidence'
    recovered=advance_campaign(tmp_path/'campaign')
    assert recovered['cases'][0]['status']=='failed' and 'explicit retry' in recovered['cases'][0]['error']
    retry_campaign_case(tmp_path/'campaign','grid-1')
    monkeypatch.setattr(service,'capture_run',original_capture_run)
    completed=advance_campaign(tmp_path/'campaign')
    assert completed['status']=='complete' and completed['cases'][0]['attempts']==2
    assert (tmp_path/'campaign/runs/grid-1/attempt-001/partial.log').is_file()


def test_status_rejects_swapped_valid_capture_from_another_benchmark(tmp_path,sources,exported):
    source,_=request(tmp_path,sources,exported,count=1);create_campaign(source,tmp_path/'campaign')
    advance_campaign(tmp_path/'campaign')
    other_request=exported(benchmark='tmr-onera-m6-2308')
    capture_run(other_request,tmp_path/'other-capture')
    other_review=review_run(tmp_path/'other-capture')
    attempt=tmp_path/'campaign/runs/grid-1/attempt-001'
    shutil.rmtree(attempt/'capture');shutil.copytree(tmp_path/'other-capture',attempt/'capture')
    write_json(attempt/'review.json',other_review)
    with pytest.raises(ValueError,match='immutable campaign benchmark'):
        campaign_status(tmp_path/'campaign')


def test_source_path_failure_after_checkpoint_can_retry_without_reusing_attempt(tmp_path,sources,exported):
    source,cases=request(tmp_path,sources,exported,count=1);create_campaign(source,tmp_path/'campaign')
    run_request=tmp_path/cases[0]['run_request'];saved=run_request.read_bytes()
    target=tmp_path/'request-target.json';target.write_bytes(saved);run_request.unlink()
    try: run_request.symlink_to(target)
    except OSError: pytest.skip('symlink creation is unavailable')
    failed=advance_campaign(tmp_path/'campaign')
    assert failed['cases'][0]['status']=='failed' and failed['cases'][0]['attempts']==1
    run_request.unlink();run_request.write_bytes(saved)
    retry_campaign_case(tmp_path/'campaign','grid-1')
    completed=advance_campaign(tmp_path/'campaign')
    assert completed['status']=='complete' and completed['cases'][0]['attempts']==2

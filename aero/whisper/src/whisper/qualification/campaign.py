"""Resumable lifecycle for imported, sealed benchmark-run evidence."""
from __future__ import annotations

import re
import shutil
from pathlib import Path

from pydantic import Field, model_validator

from whisper.models import StrictModel
from whisper.service import write_json
from .capture import (check_cancel, capture_run, copy_file, digest, fresh, local,
                      read_json, read_run, verify, verify_benchmark)
from .catalog import catalog
from .review import review_run

NAME=re.compile(r'[a-z][a-z0-9-]{0,47}\Z')


class CampaignCase(StrictModel):
    name: str = Field(min_length=1,max_length=48)
    run_request: str = Field(min_length=1)


class CampaignRequest(StrictModel):
    format: str = Field(default='whisper-import-campaign',pattern=r'^whisper-import-campaign$')
    schema_version: str = Field(default='1.0',pattern=r'^1\.0$')
    benchmark: str
    benchmark_capture: str
    cases: list[CampaignCase] = Field(min_length=1,max_length=10)

    @model_validator(mode='after')
    def valid_cases(self):
        names=[case.name for case in self.cases]
        if len(set(names))!=len(names) or any(not NAME.fullmatch(name) for name in names):
            raise ValueError('Campaign case names must be unique lowercase slugs.')
        if self.benchmark not in catalog():
            raise ValueError('Unknown benchmark campaign.')
        return self


def _state(root):
    value=read_json(local(root,'state.json'))
    if not isinstance(value,dict) or value.get('format')!='whisper-import-campaign-state' or value.get('schema_version')!='1.0':
        raise ValueError('Invalid campaign state.')
    return value


def _summarize(state):
    statuses=[case['status'] for case in state['cases']]
    state['status']=('cancelled' if state.get('cancelled') else
                     'failed' if any(value in {'failed','reviewed_failed'} for value in statuses) else
                     'complete' if all(value=='passed' for value in statuses) else 'pending')
    state.pop('passed',None)
    if state['status']=='complete': state['passed']=True
    elif state['status']=='failed': state['passed']=False
    return state


def create_campaign(request_path,output):
    request_path=Path(request_path).absolute()
    request=CampaignRequest.model_validate(read_json(request_path))
    benchmark=local(request_path.parent,request.benchmark_capture)
    verify_benchmark(benchmark,request.benchmark)
    for case in request.cases:
        path=local(request_path.parent,case.run_request)
        if not path.is_file(): raise ValueError('Missing campaign run request: '+case.name)
    root=fresh(output)
    shutil.copyfile(request_path,root/'source-request.json')
    shutil.copytree(benchmark,root/'benchmark',symlinks=True,
                    copy_function=lambda src,dst:copy_file(Path(src),Path(dst)))
    verify_benchmark(root/'benchmark',request.benchmark)
    config={'format':'whisper-import-campaign-config','schema_version':'1.0',
            'source_root':str(request_path.parent),'benchmark':request.benchmark,
            'cases':[case.model_dump(mode='json') for case in request.cases]}
    write_json(root/'campaign.json',config)
    state={'format':'whisper-import-campaign-state','schema_version':'1.0','benchmark':request.benchmark,
           'request_sha256':digest(root/'source-request.json'),'campaign_sha256':digest(root/'campaign.json'),
           'cancelled':False,'cases':[{'name':case.name,'run_request':case.run_request,'status':'pending',
                                      'attempts':0,'latest_attempt':None,'error':None}
                                     for case in request.cases]}
    write_json(root/'state.json',_summarize(state))
    return campaign_status(root)


def campaign_status(root):
    root=Path(root).absolute();state=_state(root)
    if (digest(root/'source-request.json')!=state.get('request_sha256')
            or digest(root/'campaign.json')!=state.get('campaign_sha256')):
        raise ValueError('Campaign source request changed after creation.')
    request=CampaignRequest.model_validate(read_json(root/'source-request.json'))
    config=read_json(root/'campaign.json')
    expected={'format':'whisper-import-campaign-config','schema_version':'1.0',
              'source_root':config.get('source_root'),'benchmark':request.benchmark,
              'cases':[case.model_dump(mode='json') for case in request.cases]}
    if config!=expected:
        raise ValueError('Campaign configuration differs from its source request.')
    if request.benchmark!=state.get('benchmark'):
        raise ValueError('Campaign state benchmark differs from its source request.')
    expected_cases=[(case.name,case.run_request) for case in request.cases]
    actual_cases=[]
    allowed={'pending','running','passed','failed','reviewed_failed'}
    for case in state.get('cases',[]):
        if (not isinstance(case,dict) or set(case)!={'name','run_request','status','attempts','latest_attempt','error'}
                or case.get('status') not in allowed or type(case.get('attempts')) is not int or case['attempts']<0
                or (case.get('latest_attempt') is not None and not isinstance(case['latest_attempt'],str))
                or (case.get('error') is not None and not isinstance(case['error'],str))):
            raise ValueError('Malformed campaign case state.')
        expected_attempt=(f"runs/{case['name']}/attempt-{case['attempts']:03d}" if case['attempts'] else None)
        if (case['latest_attempt']!=expected_attempt
                or (case['status'] in {'running','passed','reviewed_failed','failed'} and case['attempts']<1)):
            raise ValueError('Campaign case attempt identity differs from its lifecycle state: '+case['name'])
        actual_cases.append((case['name'],case['run_request']))
    if actual_cases!=expected_cases:
        raise ValueError('Campaign state case identity differs from its immutable request.')
    verify_benchmark(root/'benchmark',request.benchmark)
    for case in state['cases']:
        if case['status'] in {'passed','reviewed_failed'}:
            attempt=local(root,case['latest_attempt'])
            verify(attempt/'capture','run')
            captured,_=read_run(attempt/'capture')
            if captured.benchmark!=request.benchmark:
                raise ValueError('Campaign run benchmark differs from its immutable campaign benchmark: '+case['name'])
            actual=review_run(attempt/'capture')
            recorded=read_json(attempt/'review.json')
            if actual!=recorded:
                raise ValueError('Campaign review drift: '+case['name'])
            expected_status='passed' if actual['exported_evidence_checks']=='passed' else 'reviewed_failed'
            if case['status']!=expected_status:
                raise ValueError('Campaign lifecycle status differs from recomputed evidence: '+case['name'])
    return _summarize(state)


def advance_campaign(root,*,cancel=None):
    root=Path(root).absolute();state=campaign_status(root)
    config=read_json(root/'campaign.json')
    if state['cancelled']: raise ValueError('Campaign is cancelled; imported evidence was retained.')
    interrupted=next((case for case in state['cases'] if case['status']=='running'),None)
    if interrupted is not None:
        interrupted['status']='failed'
        interrupted['error']='Interrupted attempt checkpoint recovered; retained artifacts require an explicit retry.'
        write_json(root/'state.json',_summarize(state))
        return _summarize(state)
    pending=next((case for case in state['cases'] if case['status']=='pending'),None)
    if pending is None: return state
    check_cancel(cancel)
    pending['attempts']+=1
    relative=f"runs/{pending['name']}/attempt-{pending['attempts']:03d}"
    pending['latest_attempt']=relative
    pending['status']='running';pending['error']=None
    write_json(root/'state.json',_summarize(state))
    attempt=local(root,relative)
    try:
        source=local(Path(config['source_root']),pending['run_request'])
        attempt.mkdir(parents=True)
        capture_run(source,attempt/'capture',cancel=cancel)
        captured,_=read_run(attempt/'capture')
        if captured.benchmark!=state['benchmark']:
            raise ValueError('Imported run benchmark differs from the campaign benchmark.')
        report=review_run(attempt/'capture',cancel=cancel)
        write_json(attempt/'review.json',report)
        pending['status']='passed' if report['exported_evidence_checks']=='passed' else 'reviewed_failed'
        pending['error']=None if pending['status']=='passed' else 'Imported evidence did not pass its numerical gates.'
    except Exception as exc:
        pending['status']='failed';pending['error']=type(exc).__name__+': '+str(exc)
    write_json(root/'state.json',_summarize(state))
    return campaign_status(root) if pending['status'] in {'passed','reviewed_failed'} else _summarize(state)


def retry_campaign_case(root,name):
    root=Path(root).absolute();state=campaign_status(root)
    case=next((row for row in state['cases'] if row['name']==name),None)
    if case is None: raise ValueError('Unknown campaign case: '+name)
    if case['status'] not in {'failed','reviewed_failed'}: raise ValueError('Only a failed campaign case can be retried.')
    case['status']='pending';case['error']=None
    write_json(root/'state.json',_summarize(state));return _summarize(state)


def cancel_campaign(root):
    root=Path(root).absolute();state=campaign_status(root)
    if state['status']=='complete': raise ValueError('Completed campaign cannot be cancelled.')
    state['cancelled']=True;write_json(root/'state.json',_summarize(state));return _summarize(state)

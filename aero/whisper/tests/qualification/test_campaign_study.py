"""Campaign-study fixtures use manufactured run exports, never CFD."""
import json
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from whisper.cli import app
from whisper.qualification.campaign import advance_campaign, create_campaign
from whisper.qualification.campaign_study import review_campaign_study, run_campaign_study
from whisper.qualification.capture import capture_benchmark
from whisper.qualification.capture import digest, seal
from whisper.qualification import campaign_study as bridge


def completed_campaign(tmp_path,sources,exported):
    capture_benchmark('tmr-flatplate-sa',tmp_path/'benchmark',sources=sources)
    cases=[]
    for name,cells,qoi in [('coarse',1000,1.16),('medium',4000,1.04),('fine',16000,1.01)]:
        path=exported(cells=cells,qoi=qoi)
        cases.append({'name':name,'run_request':path.relative_to(tmp_path).as_posix()})
    source=tmp_path/'campaign-request.json'
    source.write_text(json.dumps({'benchmark':'tmr-flatplate-sa','benchmark_capture':'benchmark','cases':cases}))
    create_campaign(source,tmp_path/'campaign')
    for _ in cases: advance_campaign(tmp_path/'campaign')
    bridge=tmp_path/'study-campaign.json'
    bridge.write_text(json.dumps({'campaign':'campaign','coarse':'coarse','medium':'medium','fine':'fine'}))
    return bridge


def test_campaign_builds_self_contained_replayable_study(tmp_path,sources,exported):
    pytest.importorskip('pyGCS')
    request=completed_campaign(tmp_path,sources,exported)
    report=run_campaign_study(request,tmp_path/'study')
    assert report['exported_study_checks']=='passed'
    assert report['physical_validation']=='not_assessed'
    assert (tmp_path/'study/campaign-link.json').is_file()
    shutil.move(tmp_path/'campaign',tmp_path/'campaign-moved')
    assert review_campaign_study(tmp_path/'study')==report


def test_campaign_selection_and_link_tamper_are_rejected(tmp_path,sources,exported):
    pytest.importorskip('pyGCS')
    request=completed_campaign(tmp_path,sources,exported)
    data=json.loads(request.read_text());data['fine']='missing';request.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='unknown case'):
        run_campaign_study(request,tmp_path/'bad')
    data['fine']='fine';request.write_text(json.dumps(data));run_campaign_study(request,tmp_path/'study')
    link=tmp_path/'study/campaign-link.json';link.write_text('{}')
    with pytest.raises(ValueError,match='mismatch'):
        review_campaign_study(tmp_path/'study')


def test_campaign_study_cli(tmp_path,sources,exported):
    pytest.importorskip('pyGCS')
    request=completed_campaign(tmp_path,sources,exported)
    result=CliRunner().invoke(app,['qualification','study-campaign',str(request),'--output',str(tmp_path/'study')])
    assert result.exit_code==0,result.output
    result=CliRunner().invoke(app,['qualification','review-campaign-study',str(tmp_path/'study')])
    assert result.exit_code==0,result.output


@pytest.mark.parametrize(('field','value'), [
    ('minimum_refinement_ratio',3), ('maximum_fine_gci_fraction',1e-10),
    ('maximum_asymptotic_deviation',1e-10), ('maximum_observed_order',1.5),
    ('timeout_seconds',1),
])
def test_replay_binds_all_bridge_policies(tmp_path,sources,exported,field,value):
    pytest.importorskip('pyGCS')
    request=completed_campaign(tmp_path,sources,exported)
    root=tmp_path/'study';run_campaign_study(request,root)
    path=root/'campaign-source.json';data=json.loads(path.read_text());data[field]=value
    path.write_text(json.dumps(data))
    (root/'receipt.json').unlink();seal(root,'three-grid-study')
    with pytest.raises(ValueError,match='policy differs'):
        review_campaign_study(root)


@pytest.mark.parametrize('role',['coarse','benchmark'])
def test_copied_receipts_must_match_selected_source_pins(tmp_path,sources,exported,monkeypatch,role):
    request=completed_campaign(tmp_path,sources,exported)
    original=(tmp_path/'campaign/benchmark' if role=='benchmark' else
              tmp_path/'campaign/runs/coarse/attempt-001/capture')
    pinned=digest(original/'receipt.json')
    substitute=tmp_path/'substitute';shutil.copytree(original,substitute)
    if role=='coarse':
        for name in ['run.json','source-request.json']:
            path=substitute/name;data=json.loads(path.read_text());data['producer']='unselected producer'
            path.write_text(json.dumps(data))
    else:
        (substitute/'extra.txt').write_text('unselected benchmark artifact')
    (substitute/'receipt.json').unlink();seal(substitute,'benchmark' if role=='benchmark' else 'run')
    copy=bridge._copytree
    def copying(source,destination):
        if source==original:
            backup=original.with_name('saved-capture');original.rename(backup);substitute.rename(original)
            try: return copy(source,destination)
            finally: original.rename(substitute);backup.rename(original)
        return copy(source,destination)
    monkeypatch.setattr(bridge,'_copytree',copying)
    with pytest.raises(ValueError,match='differs from the selected campaign receipt'):
        run_campaign_study(request,tmp_path/'study')
    assert digest(original/'receipt.json')==pinned
    assert not (tmp_path/'study').exists()


def test_copied_request_must_match_admitted_request(tmp_path,sources,exported,monkeypatch):
    pytest.importorskip('pyGCS')
    request=completed_campaign(tmp_path,sources,exported)
    copy=bridge.shutil.copyfile
    def copying(source,destination,*args,**kwargs):
        if Path(destination).name=='campaign-source.json':
            original=request.read_bytes();data=json.loads(original);data['maximum_fine_gci_fraction']=1e-10
            request.write_text(json.dumps(data))
            try: return copy(source,destination,*args,**kwargs)
            finally: request.write_bytes(original)
        return copy(source,destination,*args,**kwargs)
    monkeypatch.setattr(bridge.shutil,'copyfile',copying)
    with pytest.raises(ValueError,match='Copied campaign-study request differs'):
        run_campaign_study(request,tmp_path/'study')

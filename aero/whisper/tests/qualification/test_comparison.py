"""Manufactured comparison fixtures; pairwise deltas are not uncertainty."""
import json

import pytest

from typer.testing import CliRunner

from whisper.qualification.campaign import advance_campaign,create_campaign
from whisper.qualification.capture import capture_benchmark,verify
from whisper.qualification.cli import app
from whisper.qualification.comparison import compare_campaign


def campaign(tmp_path,sources,paths):
    capture_benchmark('tmr-flatplate-sa',tmp_path/'benchmark',sources=sources)
    request=tmp_path/'campaign.json'
    request.write_text(json.dumps({'benchmark':'tmr-flatplate-sa','benchmark_capture':'benchmark',
        'cases':[{'name':name,'run_request':path.relative_to(tmp_path).as_posix()} for name,path in paths]}))
    create_campaign(request,tmp_path/'active')
    for _ in paths: advance_campaign(tmp_path/'active')
    return tmp_path/'active'


def compare_request(tmp_path,baseline='coarse',limit=.005,absolute_limit=None):
    path=tmp_path/'compare.json'
    value={'campaign':'active','baseline':baseline,'maximum_relative_domain_qoi_change':limit}
    if absolute_limit is not None: value['maximum_absolute_domain_qoi_change_near_zero']=absolute_limit
    path.write_text(json.dumps(value))
    return path


def test_three_same_domain_grids_route_to_existing_gci_study(tmp_path,sources,exported):
    paths=[(name,exported(cells=cells,qoi=qoi)) for name,cells,qoi in
           [('coarse',1000,1.1),('medium',4000,1.03),('fine',16000,1.01)]]
    campaign(tmp_path,sources,paths)
    report=compare_campaign(compare_request(tmp_path),tmp_path/'comparison')
    assert report['comparison_checks']=='passed'
    assert {row['kind'] for row in report['observations']}=={'grid_resolution'}
    assert report['grid_uncertainty']['status']=='requires_three_grid_study'
    assert report['grid_uncertainty']['pairwise_difference_is_uncertainty'] is False
    assert report['replay']['status']=='requires_source_campaign'
    assert report['replay']['dependencies_embedded'] is False
    verify(tmp_path/'comparison','campaign-comparison')


def test_domain_sensitivity_has_explicit_threshold(tmp_path,sources,exported):
    def larger(req,root):
        req['domain_bounds_m']=[0,2,0,1,0,1]
        path=root/req['files']['mesh_metrics'];data=json.loads(path.read_text());data['measure']=2;path.write_text(json.dumps(data))
        mesh=root/req['files']['mesh'];mesh.write_text(mesh.read_text()+' domain=wide')
    paths=[('base',exported(cells=1000,qoi=1.0)),('wide',exported(cells=1000,qoi=1.002,mutate=larger))]
    campaign(tmp_path,sources,paths)
    report=compare_campaign(compare_request(tmp_path,'base',.005),tmp_path/'comparison')
    row=report['observations'][0]
    assert row['kind']=='domain_sensitivity' and row['domain_sensitivity_gate'] is True
    assert row['relative_qoi_change']==.0020000000000000018
    assert report['grid_uncertainty']['status']=='not_estimable_from_available_grid_cases'


def test_domain_threshold_failure_is_reported_not_hidden(tmp_path,sources,exported):
    def larger(req,root):
        req['domain_bounds_m']=[0,2,0,1,0,1]
        path=root/req['files']['mesh_metrics'];data=json.loads(path.read_text());data['measure']=2;path.write_text(json.dumps(data))
        mesh=root/req['files']['mesh'];mesh.write_text(mesh.read_text()+' domain=wide')
    campaign(tmp_path,sources,[('base',exported(cells=1000,qoi=1)),('wide',exported(cells=1000,qoi=1.1,mutate=larger))])
    report=compare_campaign(compare_request(tmp_path,'base',.005),tmp_path/'comparison')
    assert report['comparison_checks']=='failed'
    assert report['observations'][0]['domain_sensitivity_gate'] is False
    assert report['physical_validation']=='not_assessed'
    result=CliRunner().invoke(app,['compare-campaign',str(compare_request(tmp_path,'base',.005)),
                                   '--output',str(tmp_path/'comparison-cli')])
    assert result.exit_code==3


def test_incompatible_third_grid_is_not_routed_to_gci(tmp_path,sources,exported):
    def incompatible(req,root): req['solver']['spatial_scheme']='different scheme'
    campaign(tmp_path,sources,[('a',exported(cells=1000,qoi=1.1)),('b',exported(cells=4000,qoi=1.03)),
                               ('c',exported(cells=16000,qoi=1.01,mutate=incompatible))])
    report=compare_campaign(compare_request(tmp_path,'a'),tmp_path/'comparison')
    assert report['comparison_checks']=='failed'
    assert report['grid_uncertainty']['status']=='not_estimable_from_available_grid_cases'


def test_grid_with_different_refinement_declaration_is_not_routed_to_gci(tmp_path,sources,exported):
    def different_family(req,root):
        req['refinement_family']='unrelated refinement family'
    campaign(tmp_path,sources,[('a',exported(cells=1000,qoi=1.1)),('b',exported(cells=4000,qoi=1.03)),
                               ('c',exported(cells=16000,qoi=1.01,mutate=different_family))])
    report=compare_campaign(compare_request(tmp_path,'a'),tmp_path/'comparison')
    assert report['comparison_checks']=='failed'
    assert report['observations'][1]['compatible_declared_problem'] is False
    assert report['grid_uncertainty']['status']=='not_estimable_from_available_grid_cases'


def test_near_zero_domain_qoi_requires_explicit_absolute_tolerance(tmp_path,sources,exported):
    def larger(req,root):
        req['domain_bounds_m']=[0,2,0,1,0,1]
        metrics=root/req['files']['mesh_metrics'];data=json.loads(metrics.read_text());data['measure']=2
        metrics.write_text(json.dumps(data));mesh=root/req['files']['mesh'];mesh.write_text(mesh.read_text()+' wide')
    campaign(tmp_path,sources,[('base',exported(cells=1000,qoi=0)),
                               ('wide',exported(cells=1000,qoi=1e-15,mutate=larger))])
    report=compare_campaign(compare_request(tmp_path,'base'),tmp_path/'unqualified')
    row=report['observations'][0]
    assert report['comparison_checks']=='failed'
    assert row['relative_qoi_change'] is None and row['domain_sensitivity_gate'] is None
    assert row['qoi_change_basis']=='absolute_qoi_change_unqualified'
    qualified=compare_campaign(compare_request(tmp_path,'base',absolute_limit=2e-15),tmp_path/'qualified')
    assert qualified['comparison_checks']=='passed'
    assert qualified['observations'][0]['qoi_change_basis']=='absolute_qoi_change_near_zero'


def test_incomplete_campaign_is_rejected_instead_of_silently_omitting_cases(tmp_path,sources,exported):
    def failed(req,root):
        execution=root/req['files']['execution'];data=json.loads(execution.read_text());data['exit_code']=9
        execution.write_text(json.dumps(data))
    campaign(tmp_path,sources,[('base',exported(cells=1000,qoi=1)),
                               ('failed',exported(cells=2000,qoi=.9,mutate=failed))])
    with pytest.raises(ValueError,match='every declared case passed.*failed=reviewed_failed'):
        compare_campaign(compare_request(tmp_path,'base'),tmp_path/'comparison')


def test_duplicate_nonbaseline_meshes_are_not_routed_to_gci(tmp_path,sources,exported):
    paths=[('coarse',exported(cells=1000,qoi=1.1)),('medium',exported(cells=4000,qoi=1.03)),
           ('fine',exported(cells=16000,qoi=1.01))]
    # Give fine a different admitted cell count while preserving medium's raw
    # mesh bytes.  Pairwise baseline checks alone cannot detect this alias.
    medium_mesh=paths[1][1].parent/'mesh.data'
    fine_mesh=paths[2][1].parent/'mesh.data'
    fine_mesh.write_bytes(medium_mesh.read_bytes())
    campaign(tmp_path,sources,paths)
    report=compare_campaign(compare_request(tmp_path,'coarse'),tmp_path/'comparison')
    assert report['comparison_checks']=='passed'
    assert report['grid_uncertainty']['all_same_domain_meshes_distinct'] is False
    assert report['grid_uncertainty']['status']=='not_estimable_from_available_grid_cases'


def test_cli_comparison_and_seal_drift(tmp_path,sources,exported):
    campaign(tmp_path,sources,[('a',exported(cells=1000,qoi=1)),('b',exported(cells=2000,qoi=.99))])
    result=CliRunner().invoke(app,['compare-campaign',str(compare_request(tmp_path,'a')),
                                   '--output',str(tmp_path/'comparison')])
    assert result.exit_code==0,result.output
    (tmp_path/'comparison/report.json').write_text('{}')
    try: verify(tmp_path/'comparison','campaign-comparison')
    except ValueError as exc: assert 'hash mismatch' in str(exc)
    else: raise AssertionError('tampered comparison was accepted')

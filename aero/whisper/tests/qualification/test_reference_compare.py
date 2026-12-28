"""Reference comparison fixtures exercise formats, not CFD accuracy."""
import csv
import hashlib
import json

import pytest
from typer.testing import CliRunner

from whisper.cli import app
from whisper.qualification import catalog as catalog_module
from whisper.qualification.capture import capture_benchmark,capture_run,verify
from whisper.qualification.reference_compare import compare_reference


def set_asset(sources,benchmark,index,text,monkeypatch):
    asset=catalog_module._CASES[benchmark]['assets'][index]
    path=sources/asset['path'];path.write_text(text)
    monkeypatch.setitem(asset,'sha256',hashlib.sha256(path.read_bytes()).hexdigest())
    return asset['path']


def native(path,rows):
    with path.open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['coordinate','value']);writer.writerows(rows)


def capture_with_table(exported,output,name,rows,*,benchmark='tmr-flatplate-sa',quantity='cf',
                       coordinate='x_grid_m',station_eta=None,station_x_over_l=None,surface_side=None,
                       station_x_grid_m=None,station_reference_length_m=None):
    def add(request,root):
        filename=name+'.csv';native(root/filename,rows);request['comparison_tables']={name:{
            'path':filename,'quantity':quantity,'coordinate':coordinate,'station_eta':station_eta,
            'station_x_over_l':station_x_over_l,'surface_side':surface_side,
            'station_x_grid_m':station_x_grid_m,'station_reference_length_m':station_reference_length_m,
            'extraction_identity':'manufactured test extraction'}}
    capture_run(exported(benchmark=benchmark,mutate=add),output)


def request(path,benchmark,run,observations):
    path.write_text(json.dumps({'benchmark_capture':benchmark.relative_to(path.parent).as_posix(),
        'run_capture':run.relative_to(path.parent).as_posix(),'observations':observations}))
    return path


def test_flatplate_cf_comparison_is_sealed_and_interpolated(tmp_path,sources,exported,monkeypatch):
    asset=set_asset(sources,'tmr-flatplate-sa',0,
        'variables="x","cf"\nzone, t="CFL3D"\n0 0.01\n1 0.005\n2 0.004\n',monkeypatch)
    capture_benchmark('tmr-flatplate-sa',tmp_path/'benchmark',sources=sources)
    capture_with_table(exported,tmp_path/'run','surface-cf',[(0,.01),(1,.005),(2,.004)])
    observation={'name':'surface-cf','quantity':'cf','native_table':'surface-cf','reference_asset':asset,
        'reference_zone':'CFL3D','normalization_scale':.01,
        'maximum_normalized_rmse':1e-10,'maximum_absolute_error':1e-10}
    report=compare_reference(request(tmp_path/'request.json',tmp_path/'benchmark',tmp_path/'run',[observation]),tmp_path/'out')
    assert report['comparison_checks']=='passed' and report['observations'][0]['samples']==3
    assert report['physical_validation']=='not_assessed'
    assert report['replay']['dependencies_embedded'] is False
    assert report['run_receipt_sha256']!=report['run_review_sha256']
    verify(tmp_path/'out','reference-comparison')


def test_uplus_log_coordinate_transform_and_failed_threshold(tmp_path,sources,exported,monkeypatch):
    asset=set_asset(sources,'tmr-flatplate-sa',2,
        'variables="log(y+)","u+"\nzone,t="x= 0.97008"\n-1 .1\n0 1\n1 3\n',monkeypatch)
    capture_benchmark('tmr-flatplate-sa',tmp_path/'benchmark',sources=sources)
    capture_with_table(exported,tmp_path/'run','velocity-profile',[(.1,.1),(1,1),(10,3.5)],
                       quantity='u_plus',coordinate='y_plus',station_x_grid_m=.97008)
    observation={'name':'velocity-profile','quantity':'u_plus','native_table':'velocity-profile','reference_asset':asset,
        'reference_zone':'0.97008','normalization_scale':3,
        'maximum_normalized_rmse':.01,'maximum_absolute_error':.1}
    report=compare_reference(request(tmp_path/'request.json',tmp_path/'benchmark',tmp_path/'run',[observation]),tmp_path/'out')
    assert report['comparison_checks']=='failed' and report['observations'][0]['maximum_absolute_error']==.5
    result=CliRunner().invoke(app,['qualification','compare-reference',str(tmp_path/'request.json'),
                                   '--output',str(tmp_path/'cli-out')])
    assert result.exit_code==3


def test_onera_cp_station_is_bound_to_reference_section(tmp_path,sources,exported,monkeypatch):
    asset=set_asset(sources,'tmr-onera-m6-2308',0,
        'VARIABLES="Section","Tap","X/L","Z/L","CP"\n'
        'ZONE T="Section 1", I=3, F=POINT\n1 1 0 0 -.2\n1 2 .5 0 -.5\n1 3 1 0 .1\n',monkeypatch)
    capture_benchmark('tmr-onera-m6-2308',tmp_path/'benchmark',sources=sources)
    capture_with_table(exported,tmp_path/'run','eta-020-cp',[(0,-.2),(.5,-.5),(1,.1)],
                       benchmark='tmr-onera-m6-2308',quantity='cp',coordinate='x_over_l',station_eta=.2,
                       surface_side='upper')
    observation={'name':'eta-020-cp','quantity':'cp','native_table':'eta-020-cp','reference_asset':asset,
        'reference_zone':'Section 1',
        'normalization_scale':1,'maximum_normalized_rmse':1e-8,'maximum_absolute_error':1e-8}
    report=compare_reference(request(tmp_path/'request.json',tmp_path/'benchmark',tmp_path/'run',[observation]),tmp_path/'out')
    assert report['comparison_checks']=='passed'
    assert report['reference_kind']=='experiment_with_geometry_difference'
    bad={**observation,'reference_zone':'Section 2'}
    with pytest.raises(ValueError,match='zone'):
        compare_reference(request(tmp_path/'bad.json',tmp_path/'benchmark',tmp_path/'run',[bad]),tmp_path/'bad-out')


def test_reference_columns_are_not_caller_controlled(tmp_path,sources,exported,monkeypatch):
    asset=set_asset(sources,'tmr-onera-m6-2308',0,
        'VARIABLES="Section","Tap","X/L","Z/L","CP"\n'
        'ZONE T="Section 1", I=3, F=POINT\n1 1 0 0 -.2\n1 2 .5 0 -.5\n1 3 1 0 .1\n',monkeypatch)
    capture_benchmark('tmr-onera-m6-2308',tmp_path/'benchmark',sources=sources)
    capture_with_table(exported,tmp_path/'run','eta-020-cp',[(0,-.2),(.5,-.5),(1,.1)],
                       benchmark='tmr-onera-m6-2308',quantity='cp',coordinate='x_over_l',station_eta=.2,
                       surface_side='upper')
    observation={'name':'eta-020-cp','quantity':'cp','native_table':'eta-020-cp','reference_asset':asset,
        'reference_zone':'Section 1','reference_coordinate_column':2,'reference_value_column':2,
        'normalization_scale':1,'maximum_normalized_rmse':1,'maximum_absolute_error':1}
    with pytest.raises(ValueError):
        compare_reference(request(tmp_path/'request.json',tmp_path/'benchmark',tmp_path/'run',[observation]),tmp_path/'out')
    assert not (tmp_path/'out').exists()


def test_onera_upper_branch_is_not_mixed_with_lower_surface(tmp_path,sources,exported,monkeypatch):
    asset=set_asset(sources,'tmr-onera-m6-2308',0,
        'VARIABLES="Section","Tap","X/L","Z/L","CP"\nZONE T="Section 1", I=6, F=POINT\n'
        '1 1 0 .01 -.2\n1 2 .5 .1 -.5\n1 3 1 .01 .1\n'
        '1 4 0 -.01 .3\n1 5 .5 -.1 .6\n1 6 1 -.01 .2\n',monkeypatch)
    capture_benchmark('tmr-onera-m6-2308',tmp_path/'benchmark',sources=sources)
    capture_with_table(exported,tmp_path/'run','eta-020-upper',[(0,-.2),(.5,-.5),(1,.1)],
        benchmark='tmr-onera-m6-2308',quantity='cp',coordinate='x_over_l',station_eta=.2,
        surface_side='upper')
    observation={'name':'eta-020-upper','quantity':'cp','native_table':'eta-020-upper','reference_asset':asset,
        'reference_zone':'Section 1','normalization_scale':1,'maximum_normalized_rmse':1e-8,
        'maximum_absolute_error':1e-8}
    report=compare_reference(request(tmp_path/'request.json',tmp_path/'benchmark',tmp_path/'run',[observation]),tmp_path/'out')
    assert report['comparison_checks']=='passed'
    assert report['observations'][0]['surface_side']=='upper'


def test_narrow_local_match_cannot_qualify_whole_curve(tmp_path,sources,exported,monkeypatch):
    asset=set_asset(sources,'tmr-flatplate-sa',0,
        'variables="x","cf"\nzone,t="CFL3D"\n0 0\n.5 .5\n1 1\n2 2\n',monkeypatch)
    capture_benchmark('tmr-flatplate-sa',tmp_path/'benchmark',sources=sources)
    capture_with_table(exported,tmp_path/'run','surface-cf',[(.5,.5),(.501,.501),(.502,.502)])
    observation={'name':'surface-cf','quantity':'cf','native_table':'surface-cf','reference_asset':asset,
        'reference_zone':'CFL3D','normalization_scale':1,'maximum_normalized_rmse':1,
        'maximum_absolute_error':1,'minimum_reference_coordinate_coverage':.9}
    with pytest.raises(ValueError,match='coverage'):
        compare_reference(request(tmp_path/'request.json',tmp_path/'benchmark',tmp_path/'run',[observation]),tmp_path/'out')
    assert not (tmp_path/'out').exists()


def test_sparse_endpoints_cannot_hide_reference_peak(tmp_path,sources,exported,monkeypatch):
    asset=set_asset(sources,'tmr-flatplate-sa',0,
        'variables="x","cf"\nzone,t="CFL3D"\n0 0\n.5 100\n1 0\n',monkeypatch)
    capture_benchmark('tmr-flatplate-sa',tmp_path/'benchmark',sources=sources)
    capture_with_table(exported,tmp_path/'run','surface-cf',[(0,0),(.001,.2),(1,0)])
    observation={'name':'surface-cf','quantity':'cf','native_table':'surface-cf','reference_asset':asset,
        'reference_zone':'CFL3D','normalization_scale':100,'maximum_normalized_rmse':.01,
        'maximum_absolute_error':1,'minimum_reference_coordinate_coverage':.9}
    report=compare_reference(request(tmp_path/'request.json',tmp_path/'benchmark',tmp_path/'run',[observation]),tmp_path/'out')
    assert report['comparison_checks']=='failed'
    assert report['observations'][0]['maximum_absolute_error']>99
    assert report['observations'][0]['evaluation_grid']=='pinned_reference_coordinates'


@pytest.mark.parametrize('change',['outside','duplicate','wrong_asset'])
def test_rejects_coordinate_and_asset_ambiguity(tmp_path,sources,exported,monkeypatch,change):
    asset=set_asset(sources,'tmr-flatplate-sa',0,
        'variables="x","cf"\nzone,t="CFL3D"\n0 .01\n1 .005\n2 .004\n',monkeypatch)
    capture_benchmark('tmr-flatplate-sa',tmp_path/'benchmark',sources=sources)
    rows=[(0,.01),(1,.005),(3,.004)] if change=='outside' else [(0,.01),(0,.01),(1,.005)]
    capture_with_table(exported,tmp_path/'run','surface-cf',rows)
    selected=(catalog_module._CASES['tmr-flatplate-sa']['assets'][2]['path'] if change=='wrong_asset' else asset)
    observation={'name':'surface-cf','quantity':'cf','native_table':'surface-cf','reference_asset':selected,
        'reference_zone':'CFL3D','normalization_scale':1,
        'maximum_normalized_rmse':1,'maximum_absolute_error':1}
    with pytest.raises(ValueError):
        compare_reference(request(tmp_path/'request.json',tmp_path/'benchmark',tmp_path/'run',[observation]),tmp_path/'out')
    assert not (tmp_path/'out').exists()


@pytest.mark.parametrize('station', [
    {'station_x_grid_m': .97008},
    {'station_x_over_l': .48504, 'station_reference_length_m': 2.0},
    {'station_x_over_l': .97008, 'station_reference_length_m': 1.0},
])
def test_uplus_station_binds_physical_grid_metres(tmp_path,sources,exported,monkeypatch,station):
    asset=set_asset(sources,'tmr-flatplate-sa',2,
        'variables="log(y+)","u+"\nzone,t="x= 0.97008"\n-1 .1\n0 1\n1 3\n',monkeypatch)
    capture_benchmark('tmr-flatplate-sa',tmp_path/'benchmark',sources=sources)
    capture_with_table(exported,tmp_path/'run','profile',[(.1,.1),(1,1),(10,3)],
                       quantity='u_plus',coordinate='y_plus',**station)
    observation={'name':'profile','quantity':'u_plus','native_table':'profile','reference_asset':asset,
        'reference_zone':'0.97008','normalization_scale':3,
        'maximum_normalized_rmse':1e-10,'maximum_absolute_error':1e-10}
    report=compare_reference(request(tmp_path/'request.json',tmp_path/'benchmark',tmp_path/'run',[observation]),tmp_path/'out')
    assert report['comparison_checks']=='passed'
    assert report['observations'][0]['station_x_grid_m']==.97008
    assert report['observations'][0]['station_reference_length_m']==station.get('station_reference_length_m')


@pytest.mark.parametrize('station', [
    {'station_x_over_l': .97008},  # Prior ambiguous declaration is not silently reinterpreted.
    {'station_x_grid_m': .97008, 'station_x_over_l': .48504, 'station_reference_length_m': 2.0},
    {'station_x_grid_m': .97008, 'station_reference_length_m': 2.0},
])
def test_uplus_ambiguous_station_rejected(station):
    from whisper.qualification.models import ComparisonTable
    with pytest.raises(ValueError,match='station'):
        ComparisonTable(path='profile.csv',quantity='u_plus',coordinate='y_plus',
                        extraction_identity='fixture',**station)


def test_uplus_normalized_value_cannot_masquerade_as_grid_metres(tmp_path,sources,exported,monkeypatch):
    asset=set_asset(sources,'tmr-flatplate-sa',2,
        'variables="log(y+)","u+"\nzone,t="x= 0.97008"\n-1 .1\n0 1\n1 3\n',monkeypatch)
    capture_benchmark('tmr-flatplate-sa',tmp_path/'benchmark',sources=sources)
    capture_with_table(exported,tmp_path/'run','profile',[(.1,.1),(1,1),(10,3)],
                       quantity='u_plus',coordinate='y_plus',station_x_over_l=.97008,
                       station_reference_length_m=2.0)
    observation={'name':'profile','quantity':'u_plus','native_table':'profile','reference_asset':asset,
        'reference_zone':'0.97008','normalization_scale':3,
        'maximum_normalized_rmse':1,'maximum_absolute_error':1}
    with pytest.raises(ValueError,match='pinned reference station'):
        compare_reference(request(tmp_path/'request.json',tmp_path/'benchmark',tmp_path/'run',[observation]),tmp_path/'out')
    assert not (tmp_path/'out').exists()

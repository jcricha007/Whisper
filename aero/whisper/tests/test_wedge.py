"""Manufactured conservative-field fixtures are not native solver validation."""
import csv
import json
import math
import os
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from whisper import wedge
from whisper.cli import app
from whisper.qualification.capture import seal


def field(path, *, angle=39.31393184481887, mach=1.640522229001082, pressure_ratio=1.706578604000033,
          density_ratio=1.4584256129129012, uniform=False):
    rows=[]
    for i in range(75):
        x=i*.02 if i<25 else .5+(i-25)/49
        wall=max(0,x-.5)*math.tan(math.radians(10))
        for j in range(50):
            y=wall+(1-wall)*j/49
            post=not uniform and x>.5 and y<(x-.5)*math.tan(math.radians(angle))
            rho=1.161209336566268*(density_ratio if post else 1)
            p=100000*(pressure_ratio if post else 1)
            m=mach if post else 2
            speed=m*math.sqrt(1.4*p/rho)
            direction=math.radians(10) if post else 0
            u,v=speed*math.cos(direction),speed*math.sin(direction)
            rows.append([i*50+j,x,y,rho,rho*u,rho*v,p/.4+.5*rho*speed**2])
    with path.open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['PointID','x','y','Density','Momentum_x','Momentum_y','Energy']);writer.writerows(rows)
    return rows


def history(path, final=-10, repeated=False):
    with path.open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['Time_Iter','Outer_Iter','Inner_Iter','rms[Rho]','rms[RhoU]','rms[RhoV]','rms[RhoE]'])
        writer.writerows([(0,0,i if not repeated else 0,final,final,final,final) for i in range(25)])


def test_reference_known_mach2_wedge():
    result=wedge.oblique_shock(2,10)
    assert result['shock_angle_deg']==pytest.approx(39.3139318448,abs=1e-9)
    assert result['pressure_ratio']==pytest.approx(1.706578604,abs=1e-9)
    assert result['density_ratio']==pytest.approx(1.4584256129,abs=1e-9)
    assert result['downstream_mach']==pytest.approx(1.640522229,abs=1e-9)


@pytest.mark.parametrize('args',[(1,10),(2,35),(2,0),(float('nan'),10),(2,10,1)])
def test_reference_rejects_outside_envelope(args):
    with pytest.raises(ValueError):wedge.oblique_shock(*args)


def test_manufactured_conservative_fields_measured_without_reference(tmp_path,monkeypatch):
    path=tmp_path/'restart_flow.csv';field(path)
    monkeypatch.setattr(wedge,'oblique_shock',lambda *a: (_ for _ in ()).throw(AssertionError('measurement must not consult analytical reference')))
    result=wedge.measure_native_field(path)
    assert abs(result['shock_angle_deg']-39.3139)<1
    assert result['pressure_ratio']==pytest.approx(1.706578604)
    assert result['downstream_mach']==pytest.approx(1.640522229)


def test_manufactured_comparison_and_bad_convergence(tmp_path):
    field(tmp_path/'restart_flow.csv');history(tmp_path/'history.csv')
    assert wedge.assess_native(tmp_path)['status']=='passed'
    history(tmp_path/'history.csv',final=-2)
    assert wedge.assess_native(tmp_path)['status']=='failed'
    history(tmp_path/'history.csv',repeated=True)
    with pytest.raises(ValueError,match='consecutive'):wedge.assess_native(tmp_path)


def test_wrong_native_pressure_is_not_replaced_by_reference(tmp_path):
    field(tmp_path/'restart_flow.csv',pressure_ratio=2.3);history(tmp_path/'history.csv')
    result=wedge.assess_native(tmp_path)
    assert result['status']=='failed' and not result['checks']['pressure_ratio']


def test_uniform_field_cannot_be_measured_as_shock(tmp_path):
    path=tmp_path/'restart_flow.csv';field(path,uniform=True)
    with pytest.raises(ValueError):wedge.measure_native_field(path)


@pytest.mark.parametrize('bad',["nan","inf","-1"])
def test_invalid_density_rejected(tmp_path,bad):
    path=tmp_path/'restart_flow.csv';field(path)
    rows=list(csv.reader(path.open()));rows[1][3]=bad
    with path.open('w',newline='') as s:csv.writer(s).writerows(rows)
    with pytest.raises(ValueError):wedge.measure_native_field(path)


def test_duplicate_point_and_missing_column(tmp_path):
    path=tmp_path/'restart_flow.csv';field(path)
    rows=list(csv.reader(path.open()));rows[2][0]=rows[1][0]
    with path.open('w',newline='') as s:csv.writer(s).writerows(rows)
    with pytest.raises(ValueError,match='inventory'):wedge.measure_native_field(path)
    path.write_text('x,y\n0,0\n')
    with pytest.raises(ValueError,match='columns'):wedge.measure_native_field(path)


def test_oversized_table_rejected(tmp_path):
    path=tmp_path/'huge.csv'
    with path.open('wb') as s:s.truncate(wedge.MAX_TABLE_BYTES+1)
    with pytest.raises(ValueError,match='oversized'):wedge.measure_native_field(path)


def test_prepare_rejects_wrong_mesh_before_output(tmp_path):
    path=tmp_path/'wrong.cgns';path.write_bytes(b'not a mesh')
    with pytest.raises(ValueError,match='pinned'):wedge.prepare_wedge(path,tmp_path/'output')
    assert not (tmp_path/'output').exists()


@pytest.mark.parametrize('kwargs',[{'threads':3},{'threads':True},{'timeout_seconds':901},{'timeout_seconds':float('nan')}])
def test_run_budget_checked_before_execution(tmp_path,kwargs):
    with pytest.raises(ValueError,match='budget'):wedge.run_wedge(tmp_path,tmp_path,tmp_path/'output',**kwargs)
    assert not (tmp_path/'output').exists()


def test_cli_invalid_mesh_returns_two(tmp_path):
    mesh=tmp_path/'wrong';mesh.write_text('bad')
    result=CliRunner().invoke(app,['wedge','prepare',str(mesh),'--output',str(tmp_path/'output')])
    assert result.exit_code==2


def test_native_wedge_opt_in(tmp_path):
    executable=os.environ.get('WHISPER_WEDGE_SU2_EXECUTABLE')
    mesh=os.environ.get('WHISPER_WEDGE_MESH')
    if not executable or not mesh:pytest.skip('Explicit installed SU2 8.5.0 and pinned wedge mesh required')
    package=tmp_path/'package';run=tmp_path/'run'
    wedge.prepare_wedge(mesh,package)
    result=wedge.run_wedge(package,executable,run)
    assert result['status']=='passed'
    assert wedge.replay_wedge(run)==result
    moved=tmp_path/'moved';run.rename(moved)
    assert wedge.replay_wedge(moved)==result
    tampered=tmp_path/'tampered';shutil.copytree(moved,tampered)
    report=json.loads((tampered/'report.json').read_text());report['measured']['shock_angle_deg']=20
    (tampered/'report.json').write_text(json.dumps(report));(tampered/'receipt.json').unlink();seal(tampered,'supersonic-wedge-run')
    with pytest.raises(ValueError,match='reproduce'):wedge.replay_wedge(tampered)


@pytest.mark.parametrize('mutation',['reverse','scale','coordinates'])
def test_case_condition_substitution_rejected(tmp_path,mutation):
    path=tmp_path/'restart_flow.csv';field(path);history(tmp_path/'history.csv')
    rows=list(csv.reader(path.open()))
    for row in rows[1:]:
        if mutation=='reverse':row[4]=str(-float(row[4]));row[5]=str(-float(row[5]))
        elif mutation=='scale':
            for i in (3,4,5,6):row[i]=str(2*float(row[i]))
        else:row[2]=str(float(row[2])+.1)
    with path.open('w',newline='') as s:csv.writer(s).writerows(rows)
    if mutation=='coordinates':
        with pytest.raises(ValueError,match='geometry'):wedge.assess_native(tmp_path)
    else:assert wedge.assess_native(tmp_path)['status']=='failed'


def test_fractional_iteration_history_is_not_convergence(tmp_path):
    field(tmp_path/'restart_flow.csv');path=tmp_path/'history.csv';history(path)
    rows=list(csv.reader(path.open()))
    for i,row in enumerate(rows[1:]):row[2]=str(i*.01)
    with path.open('w',newline='') as s:csv.writer(s).writerows(rows)
    with pytest.raises(ValueError,match='integer'):wedge.assess_native(tmp_path)


def test_package_special_entry_rejected_without_reading(tmp_path):
    if not hasattr(os,'mkfifo'):pytest.skip('POSIX FIFO unavailable')
    package=tmp_path/'package';package.mkdir()
    for name in ('case.json','wedge.cfg','mesh_wedge_inv.cgns','receipt.json'):(package/name).write_text('fixture')
    os.mkfifo(package/'unexpected')
    with pytest.raises(ValueError,match='regular files'):wedge._verify_package(package)


@pytest.mark.parametrize('change',[{'timed_out':True},{'threads':99},{'return_code':False},
                                 {'timeout_seconds':901},{'executable_sha256':'missing'}])
def test_execution_record_rejects_inconsistent_metadata(tmp_path,change):
    version=tmp_path/'version.stdout';version.write_text('SU2 v8.5.0')
    record={'schema_version':'1.0','status':'completed','return_code':0,'timed_out':False,
            'threads':2,'elapsed_seconds':1.,'timeout_seconds':900.,'executable_sha256':'a'*64,
            'package_receipt_sha256':'b'*64,'version_stdout_sha256':wedge.digest(version)}
    record.update(change)
    with pytest.raises(ValueError):wedge._verify_completed_record(tmp_path,record)


def test_package_output_overlap_rejected_before_creation(tmp_path,monkeypatch):
    package=tmp_path/'package';package.mkdir()
    monkeypatch.setattr(wedge,'_verify_package',lambda p:None)
    with pytest.raises(ValueError,match='overlap'):
        wedge.run_wedge(package,tmp_path/'SU2_CFD',package/'output')
    assert not (package/'output').exists()

"""Manufactured fixtures exercise software contracts, not native validation."""
import csv
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
from whisper import wedge, wedge_grid as grid
from whisper.models import ExecutionStatus
from whisper.qualification.capture import seal
from test_wedge import history


def synthetic_mesh(path, factor):
    nx, ny = 74*factor+1,49*factor+1
    lines=['NDIME= 2',f'NELEM= {(nx-1)*(ny-1)}']
    for i in range(nx-1):
        for j in range(ny-1):
            a=i*ny+j
            lines.append(f'9 {a} {a+ny} {a+ny+1} {a+1}')
    lines.append(f'NPOIN= {nx*ny}')
    for i in range(nx):
        x=i/(50*factor) if i<25*factor else .5+(i-25*factor)/(49*factor)
        wall=max(0,x-.5)*math.tan(math.radians(10))
        for j in range(ny):
            lines.append(f'{x:.17g} {wall+(1-wall)*j/(ny-1):.17g} {i*ny+j}')
    lines.append('NMARK= 4')
    for name,edges in [('inlet',[(j,j+1) for j in range(ny-1)]),
                       ('lower',[(i*ny,(i+1)*ny) for i in range(nx-1)]),
                       ('outlet',[((nx-1)*ny+j,(nx-1)*ny+j+1) for j in range(ny-1)]),
                       ('upper',[(i*ny+ny-1,(i+1)*ny+ny-1) for i in range(nx-1)])]:
        lines += [f'MARKER_TAG= {name}',f'MARKER_ELEMS= {len(edges)}']
        lines += [f'3 {a} {b}' for a,b in edges]
    path.write_text('\n'.join(lines)+'\n')


def synthetic_field(path,factor):
    nx,ny=74*factor+1,49*factor+1
    with path.open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['PointID','x','y','Density','Momentum_x','Momentum_y','Energy'])
        for i in range(nx):
            x=i/(50*factor) if i<25*factor else .5+(i-25*factor)/(49*factor)
            wall=max(0,x-.5)*math.tan(math.radians(10))
            for j in range(ny):
                y=wall+(1-wall)*j/(ny-1)
                post=x>.5 and y<(x-.5)*math.tan(math.radians(39.31393184481887))
                rho=1.161209336566268*(1.4584256129129012 if post else 1)
                p=100000*(1.706578604000033 if post else 1)
                mach=1.640522229001082 if post else 2
                speed=mach*math.sqrt(1.4*p/rho)
                theta=math.radians(10) if post else 0
                writer.writerow([i*ny+j,x,y,rho,rho*speed*math.cos(theta),rho*speed*math.sin(theta),p/.4+.5*rho*speed**2])


@pytest.mark.parametrize('factor',[1,2,4])
def test_mesh_and_field_inventory(tmp_path,factor):
    path=tmp_path/'mesh.su2'; synthetic_mesh(path,factor)
    assert grid.check_mesh(path,factor)['quadrilaterals']==3626*factor**2
    synthetic_field(tmp_path/'restart_flow.csv',factor)
    measured=wedge.measure_native_field(tmp_path/'restart_flow.csv',refinement=factor)
    assert measured['columns']==20
    assert measured['pressure_ratio']==pytest.approx(1.706578604)
    assert abs(measured['shock_angle_deg']-39.3139318)<1


@pytest.mark.parametrize('factor',[0,3,8,True,1.0])
def test_factor_rejected(factor,tmp_path):
    with pytest.raises(ValueError): grid.geometry_text(factor)
    with pytest.raises(ValueError): wedge.measure_native_field(tmp_path/'absent',refinement=factor)


@pytest.mark.parametrize('edit',[
    lambda s:s.replace('MARKER_TAG= upper','MARKER_TAG= lower'),
    lambda s:s.replace('9 0 50 51 1','9 0 51 50 1'),
    lambda s:s.replace('9 0 50 51 1','9 1 51 52 2'),
    lambda s:s.replace('3 0 1','3 0 50'),
    lambda s:s.replace('NPOIN= 3750','NPOIN= 3751'),
    lambda s:s.replace('0 0 0','nan 0 0'),
    lambda s:s+'extra\n',
])
def test_mesh_mutations_rejected(tmp_path,edit):
    path=tmp_path/'mesh.su2';synthetic_mesh(path,1)
    path.write_text(edit(path.read_text()))
    with pytest.raises(ValueError):grid.check_mesh(path,1)


@pytest.fixture
def capture(tmp_path,monkeypatch):
    def generate(root,factor):
        (root/'wedge.geo').write_text(grid.geometry_text(factor))
        synthetic_mesh(root/'mesh_wedge_inv.su2',factor)
        (root/'gmsh.log').write_text('MANUFACTURED TEST FIXTURE, not external mesh evidence')
        return grid.check_mesh(root/'mesh_wedge_inv.su2',factor)
    def run(**kw):
        root=kw['working_directory']
        kw['stdout_path'].write_text('MANUFACTURED TEST FIXTURE SU2 v8.5.0')
        kw['stderr_path'].write_text('')
        if kw['command'][1]!='--help':
            synthetic_field(root/'restart_flow.csv',int(root.name));history(root/'history.csv')
        return SimpleNamespace(status=ExecutionStatus.COMPLETED,return_code=0,timed_out=False,elapsed_seconds=.1)
    monkeypatch.setattr(grid,'generate_mesh',generate)
    monkeypatch.setattr(grid,'run_process',run)
    exe=tmp_path/'fake.exe';exe.write_bytes(b'manufactured fixture')
    root=tmp_path/'capture'
    report=grid.run_grid_study(exe,root)
    assert report['status']=='passed'
    return root


def test_replay_without_external_tools(capture,monkeypatch):
    monkeypatch.setattr(grid,'run_process',lambda **kw:pytest.fail('Replay must not execute'))
    report=grid.replay_grid_study(capture)
    assert report['grid_independence']=='not_assessed'
    assert report['physical_validation']=='not_assessed'
    assert len(report['successive_signed_changes'])==2


@pytest.mark.parametrize('target',['config','mesh','summary','member','runtime','definition'])
def test_resealed_mutation_rejected(capture,target):
    if target=='config':
        path=capture/'2'/'wedge.cfg';path.write_text(path.read_text().replace('MACH_NUMBER= 2.0','MACH_NUMBER= 3.0'))
    elif target=='mesh':
        path=capture/'4'/'mesh_wedge_inv.su2';path.write_text(path.read_text().replace('MARKER_TAG= upper','MARKER_TAG= lower'))
    else:
        path={'summary':capture/'report.json','member':capture/'1'/'report.json',
              'runtime':capture/'2'/'execution.json','definition':capture/'study.json'}[target]
        value=json.loads(path.read_text())
        if target=='runtime':value['executable_sha256']='a'*64
        elif target=='definition':value['gmsh_version']='other'
        else:value['status']='failed'
        path.write_text(json.dumps(value))
    (capture/'receipt.json').unlink();seal(capture,grid.KIND)
    with pytest.raises(ValueError):grid.replay_grid_study(capture)


def test_failure_summary_does_not_claim_independence():
    report=grid._summary([{'status':'blocked'}]*3)
    assert report['status']=='failed'
    assert report['grid_independence']=='not_assessed'
    assert report['successive_signed_changes']==[None,None]


@pytest.mark.parametrize('kwargs',[{'threads':True},{'threads':3},{'timeout_seconds':901},{'timeout_seconds':float('nan')}])
def test_invalid_budget_rejected(tmp_path,kwargs):
    with pytest.raises(ValueError):grid.run_grid_study(tmp_path/'none',tmp_path/'out',**kwargs)
    assert not (tmp_path/'out').exists()


@pytest.mark.parametrize('name',['gmsh.log','solver.stdout','solver.stderr'])
def test_resealed_missing_log_rejected(capture,name):
    (capture/'2'/name).unlink()
    (capture/'receipt.json').unlink();seal(capture,grid.KIND)
    with pytest.raises(ValueError,match='artifacts'):grid.replay_grid_study(capture)


@pytest.mark.parametrize('status,code,timed_out',[(ExecutionStatus.FAILED,1,False),(ExecutionStatus.TIMED_OUT,-1,True)])
def test_failed_member_replays_as_failure(capture,status,code,timed_out):
    member=capture/'2'
    record=json.loads((member/'execution.json').read_text())
    record.update(status=status.value,return_code=code,timed_out=timed_out)
    (member/'execution.json').write_text(json.dumps(record))
    report={'status':'blocked','reason':'Native solver did not complete successfully.','physical_validation':'not_assessed'}
    (member/'report.json').write_text(json.dumps(report))
    reports=[json.loads((capture/str(f)/'report.json').read_text()) for f in grid.FACTORS]
    (capture/'report.json').write_text(json.dumps(grid._summary(reports)))
    (capture/'receipt.json').unlink();seal(capture,grid.KIND)
    result=grid.replay_grid_study(capture)
    assert result['status']=='failed'
    assert result['grid_independence']=='not_assessed'


def test_missing_gmsh_is_actionable(tmp_path,monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules,'gmsh',None)
    with pytest.raises(ValueError,match='installed optional Gmsh'):grid.generate_mesh(tmp_path,1)

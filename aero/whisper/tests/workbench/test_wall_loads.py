import math
import importlib.util
from pathlib import Path
import pytest

# Normal package import in the repository; isolated module load keeps this test
# usable in a minimal source checkout without optional solver dependencies.
try:
    from whisper.workbench import wall_loads as wall
except ModuleNotFoundError:
    path=Path(__file__).parents[2]/'src/whisper/workbench/wall_loads.py'
    spec=importlib.util.spec_from_file_location('wall_loads',path)
    wall=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wall)


def facet(area=1, pressure=10, center=(0,0,0), normal=(1,0,0), **kwargs):
    return dict(zip(wall.REQUIRED,(area,*center,*normal,pressure)),**kwargs)


def test_uneven_mesh_uses_area_not_point_count():
    report=wall.integrate([facet(1,10),facet(9,20)],normals='body_outward')
    stats=report['statistics']['pressure_pa']
    assert stats['area_mean']==19
    assert stats['area_stddev']==3
    assert stats['area_p95']==20
    assert report['force_n']==(-190,0,0)
    assert report['shear_force_n'] is None
    assert report['load_scope']=='pressure_only'


def test_closed_uniform_pressure_cancels_independent_of_reference():
    facets=[facet(1,101325,center=n,normal=n) for n in [(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)]]
    for pref in (0,101325,50):
        result=wall.integrate(facets,normals='body_outward',pressure_reference_pa=pref)
        assert result['force_n']==(0,0,0)
        assert result['moment_nm']==(0,0,0)


def test_pressure_shear_moment_and_solver_comparison():
    result=wall.integrate([facet(2,10,center=(0,3,0),tx_pa=0,ty_pa=4,tz_pa=0)],normals='body_outward',
                          solver_force_n=(-20,8,0),solver_moment_nm=(0,0,60))
    assert result['force_n']==(-20,8,0)
    assert result['moment_nm']==(0,0,60)
    assert result['force_comparison']['relative_difference_norm']==0
    assert result['moment_comparison']['difference_norm']==0
    shifted=wall.integrate([facet(2,10,center=(0,3,0))],normals='body_outward',moment_origin_m=(0,3,0))
    assert shifted['moment_nm']==(0,0,0)


def test_fluid_normal_gives_same_body_load():
    a=wall.integrate([facet(normal=(1,0,0))],normals='body_outward')
    b=wall.integrate([facet(normal=(-1,0,0))],normals='fluid_outward')
    assert a['force_n']==b['force_n']


def test_zero_solver_reference_has_no_relative_percent():
    result=wall.integrate([facet()],normals='body_outward',solver_force_n=(0,0,0))
    assert result['force_comparison']['relative_difference_norm'] is None
    assert result['force_comparison']['difference_norm']==10


@pytest.mark.parametrize('invalid',[facet(-1),facet(pressure=math.nan),facet(normal=(2,0,0))])
def test_invalid_facet_is_not_silently_dropped(invalid):
    with pytest.raises(ValueError):
        wall.integrate([invalid],normals='body_outward')


def test_partial_shear_and_scalar_coverage_rejected():
    with pytest.raises(ValueError,match='coverage'):
        wall.integrate([facet(tx_pa=0,ty_pa=2,tz_pa=0),facet()],normals='body_outward')
    with pytest.raises(ValueError,match='Scalar'):
        wall.integrate([facet(scalars={'y+':1}),facet()],normals='body_outward')


def test_csv_roundtrip_and_source_digest(tmp_path):
    path=tmp_path/'wall.csv'
    path.write_text(','.join(wall.REQUIRED)+',scalar:y+\n1,0,0,0,1,0,0,10,2\n9,0,0,0,1,0,0,20,4\n')
    facets,source=wall.read_facets(path)
    assert len(source['sha256'])==64
    report=wall.integrate(facets,normals='body_outward')
    assert report['statistics']['scalar:y+']['area_mean']==pytest.approx(3.8)


@pytest.mark.parametrize('text',[
    'area_m2,pressure_pa\n1,10\n',
    ','.join(wall.REQUIRED)+',tx_pa\n1,0,0,0,1,0,0,10,2\n',
    ','.join(wall.REQUIRED)+'\n1,0,0,0,1,0,0\n',
    ','.join(wall.REQUIRED)+'\n',
])
def test_bad_csv_rejected(tmp_path,text):
    path=tmp_path/'wall.csv';path.write_text(text)
    with pytest.raises(ValueError):
        wall.read_facets(path)


def test_incomplete_single_facet_shear_rejected():
    with pytest.raises(ValueError,match='all three'):
        wall.integrate([facet(tx_pa=1)],normals='body_outward')

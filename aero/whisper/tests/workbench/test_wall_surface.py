"""Native ParaView surface extraction test, no display or rendering required."""
import csv
import importlib.util
import json
import os
from pathlib import Path
import subprocess

import pytest


PVPYTHON = os.environ.get('WHISPER_TEST_PVPYTHON')
pytestmark = pytest.mark.skipif(not PVPYTHON,reason='Set WHISPER_TEST_PVPYTHON for native surface extraction')
ROOT=Path(__file__).parents[2]/'src/whisper/workbench'


def write_surface(path, volume=False):
    cell='4 0 1 2 3' if volume else '4 0 1 2 3'
    path.write_text('# vtk DataFile Version 3.0\nwall\nASCII\nDATASET UNSTRUCTURED_GRID\n'
        'POINTS 4 double\n0 0 0\n2 0 0\n2 1 0\n0 1 0\nCELLS 1 5\n'+cell+
        '\nCELL_TYPES 1\n'+('10' if volume else '9')+
        '\nPOINT_DATA 4\nSCALARS Pressure double 1\nLOOKUP_TABLE default\n10 10 10 10\n'
        'VECTORS Shear double\n3 0 0\n3 0 0\n3 0 0\n3 0 0\n'
        'CELL_DATA 1\nSCALARS Pressure double 1\nLOOKUP_TABLE default\n20\n')


def run(source,output,association='POINTS',extra=()):
    return subprocess.run([PVPYTHON,str(ROOT/'wall_surface.py'),str(source),str(output),
                           '--pressure-field','Pressure','--association',association,*extra],
                          capture_output=True,text=True,timeout=40)


@pytest.mark.parametrize('association,expected',[('POINTS',10),('CELLS',20)])
def test_native_quad_area_and_association(tmp_path,association,expected):
    source=tmp_path/'wall.vtk';target=tmp_path/'facets.csv';write_surface(source)
    result=run(source,target,association)
    assert result.returncode==0,result.stderr
    with target.open(encoding="utf-8", newline="") as stream:
        rows=list(csv.DictReader(stream))
    assert len(rows)==2
    assert sum(float(r['area_m2']) for r in rows)==pytest.approx(2)
    assert all(float(r['nz'])==1 and float(r['pressure_pa'])==expected for r in rows)
    spec=importlib.util.spec_from_file_location('wall_loads',ROOT/'wall_loads.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    facets,receipt=module.read_facets(target)
    loads=module.integrate(facets,normals='body_outward')
    assert loads['force_n']==pytest.approx((0,0,-2*expected))
    assert loads['moment_nm']==pytest.approx((-expected,2*expected,0))


def test_native_shear_and_mm_scale(tmp_path):
    source=tmp_path/'wall.vtk';target=tmp_path/'facets.csv';write_surface(source)
    result=run(source,target,extra=['--shear-field','Shear','--coordinate-scale-m','0.001'])
    assert result.returncode==0,result.stderr
    with target.open(encoding="utf-8", newline="") as stream:
        rows=list(csv.DictReader(stream))
    assert sum(float(r['area_m2']) for r in rows)==pytest.approx(2e-6)
    assert all(float(r['tx_pa'])==3 for r in rows)
    report=json.loads(next(line.removeprefix('WHISPER_SURFACE ') for line in result.stdout.splitlines() if line.startswith('WHISPER_SURFACE ')))
    assert report['association']=='POINTS'
    assert len(report['source_sha256'])==64


def test_native_volume_input_is_rejected(tmp_path):
    source=tmp_path/'volume.vtk';target=tmp_path/'facets.csv';write_surface(source,True)
    result=run(source,target)
    assert result.returncode!=0
    assert 'wall faces only' in result.stderr
    assert not target.exists()

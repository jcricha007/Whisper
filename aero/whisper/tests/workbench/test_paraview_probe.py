"""Native ParaView helpers need no render window or desktop."""
import json
import os
from pathlib import Path
import subprocess

import pytest

from whisper.workbench import paraview_probe


def test_probe_rejects_nonfinite_coordinates_without_using_paraview():
    with pytest.raises(ValueError, match='finite'):
        paraview_probe.sample_point(None, None, [0, float('nan'), 0])
    with pytest.raises(ValueError, match='three'):
        paraview_probe.sample_point(None, None, [0, 0])


def test_tracer_rejects_invalid_limits_without_using_paraview():
    for radius, length in ((0, 1), (1, -1), (1, float('inf'))):
        with pytest.raises(ValueError, match='positive finite'):
            paraview_probe.create_streamlines(None, None, 'Velocity', [0, 0, 0], radius, length)


@pytest.mark.skipif(not os.environ.get('WHISPER_TEST_PVPYTHON'), reason='Set WHISPER_TEST_PVPYTHON to test native probe/tracer')
def test_native_probe_associations_mask_and_streamlines(tmp_path):
    helper = Path(paraview_probe.__file__)
    script = tmp_path / 'probe_check.py'
    script.write_text(f'''import runpy, json
from paraview import simple as pv
helpers = runpy.run_path({str(helper)!r})
probe = helpers['sample_point']
trace = helpers['create_streamlines']
wave = pv.Wavelet(WholeExtent=[-2,2,-2,2,-2,2])
pressure = pv.Calculator(Input=wave, ResultArrayName='Pressure', Function='coordsX+2*coordsY+3*coordsZ')
cells = pv.PointDatatoCellData(Input=pressure, PassPointData=1)
cell_pressure = pv.Calculator(Input=cells, AttributeType='Cell Data', ResultArrayName='Pressure', Function='42')
velocity = pv.Calculator(Input=cell_pressure, ResultArrayName='Velocity', Function='iHat')
velocity.UpdatePipeline()
before = len(pv.GetSources())
a = probe(pv, velocity, [.25,.25,.25], association='POINTS', field='Pressure')
b = probe(pv, velocity, [.25,.25,.25], association='CELLS', field='Pressure')
c = probe(pv, velocity, [20,20,20], association='POINTS', field='Pressure')
d = probe(pv, velocity, [.25,.25,.25], association='POINTS', field='Velocity')
assert a['valid'] and abs(a['values']['Pressure'][0]-1.5)<1e-6, a
assert b['valid'] and b['values']['Pressure']==[42.0], b
assert not c['valid'] and c['values']=={{}}, c
assert d['values']['Velocity']==[1.0,0.0,0.0], d
assert len(pv.GetSources()) == before, 'Probe leaked filter proxies'
stream = trace(pv, velocity, 'Velocity', [0,0,0], .1, 1.0)
assert stream.GetDataInformation().GetNumberOfPoints()>0
pv.Delete(stream)
for field in ('Pressure','missing'):
    try:
        trace(pv, velocity, field, [0,0,0], .1, 1)
    except ValueError:
        pass
    else:
        raise AssertionError('Invalid vector field accepted')
assert len(pv.GetSources()) == before, 'Tracer leaked filter proxies'
print('WHISPER_PROBE_CHECK '+json.dumps(dict(point=a,cell=b,outside=c,velocity=d)))
''')
    result = subprocess.run([os.environ['WHISPER_TEST_PVPYTHON'], str(script)], capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr[-4000:]
    reports = [json.loads(s.removeprefix('WHISPER_PROBE_CHECK ')) for s in result.stdout.splitlines() if s.startswith('WHISPER_PROBE_CHECK ')]
    assert len(reports) == 1

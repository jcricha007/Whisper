"""Native sample acceptance is separate from STEP identity acceptance."""
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from whisper.workbench.cfd_mesh3d import require_meshed_surfaces


def test_missing_surface_is_reported_even_when_gmsh_returns_normally():
    mesh = SimpleNamespace(getElements=lambda dim, tag: ([2], [[]] if tag == 3 else [[17]], [[]]))
    gmsh = SimpleNamespace(model=SimpleNamespace(mesh=mesh))
    with pytest.raises(RuntimeError, match=r'CAD face\(s\) \[3\].*Volume meshing was not attempted'):
        require_meshed_surfaces(gmsh, [1, 3, 80])
    require_meshed_surfaces(gmsh, [1, 80])


@pytest.mark.parametrize('preset', [False, True], ids=['default-diagnostic', 'vulcan-preset'])
def test_native_vulcan_surface_and_volume_acceptance(tmp_path, preset):
    from dataclasses import asdict
    from whisper.airframe_sample import validate_sample_step, sample_mesh_settings
    from whisper.workbench.cfd_mesh3d import Mesh3dSettings, validate_mesh_result
    from whisper.workbench.cfd_transfer import digest
    selected = os.environ.get('WHISPER_VULCAN_STEP')
    if not selected:
        pytest.skip('Set WHISPER_VULCAN_STEP to the hydrated pinned CFD STEP for real Gmsh acceptance.')
    # Explicit requests must fail if Gmsh is missing; do not silently skip acceptance.
    source = validate_sample_step(selected)
    before = digest(source)
    settings = sample_mesh_settings() if preset else Mesh3dSettings()
    request = tmp_path / 'request.json'
    request.write_text(json.dumps(dict(source=str(source), settings=asdict(settings), job_id='vulcan')))
    with (tmp_path / 'gmsh.log').open('w', encoding='utf-8') as log:
        process = subprocess.run([sys.executable, '-m', 'whisper.workbench.cfd_mesh3d', str(request)],
                                 stdout=log, stderr=subprocess.STDOUT, timeout=settings.max_seconds + 30)
    result = json.loads((tmp_path / 'result.json').read_text())
    assert digest(source) == before
    if not preset:
        # A future Gmsh release may mesh the default inputs successfully.
        if process.returncode == 0:
            validate_mesh_result(result, expected_job_id='vulcan')
            return
        assert process.returncode == 1
        assert 'CAD face(s)' in result['reason']
        assert 'Volume meshing was not attempted' in result['reason']
        assert not (tmp_path / 'mesh.su2').exists()
    else:
        assert process.returncode == 0, result
        _, _, topology = validate_mesh_result(result, expected_job_id='vulcan')
        assert topology['dimension'] == 3
        assert set(topology['markers']) == {'aircraft', 'farfield'}
        assert 0 < topology['cells'] <= settings.max_cells
        assert result['minimum_signed_quality'] > 0
        assert all(count > 0 for count in result['region_cells'].values())
        assert result['feature_refinement']['narrow_band_faces']
        assert result['feature_refinement']['seam_node_counts']
        assert result['source']['sha256'] == before

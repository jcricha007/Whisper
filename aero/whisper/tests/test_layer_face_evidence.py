from pathlib import Path
import hashlib
import gzip
import json
import shutil
import pytest

from whisper.slipstream.layer_evidence import (BASIS, capture_layer_evidence,
    ensure_layer_fields, measured_layers_pass, read_layer_coverage)


def native(root, values, count=None):
    root = Path(root)
    (root / '0').mkdir(parents=True)
    (root / 'constant/polyMesh').mkdir(parents=True)
    count = len(values) if count is None else count
    (root / 'constant/polyMesh/boundary').write_text(
        f'FoamFile {{ format ascii; }}\n1\n(\nmodel {{ type wall; nFaces {count}; startFace 0; }}\n)')
    value = f'nonuniform List<scalar> {len(values)} (' + ' '.join(map(str, values)) + ')'
    (root / '0/nSurfaceLayers').write_text(
        'FoamFile { format ascii; }\ninternalField uniform 0;\nboundaryField { model { type fixedValue; value ' + value + '; } }')


def test_thickness_percentage_cannot_admit_layer_coverage(tmp_path):
    native(tmp_path, [3, 0, 0, 0])
    (tmp_path / 'log.snappyHexMesh').write_text('model 4 3 0.75 0.01 100\n')
    measured = read_layer_coverage(tmp_path)
    assert measured['model']['coverage_pct'] == 25
    assert not measured_layers_pass(measured)
    assert not measured_layers_pass({'model': {'layers': 3, 'coverage_pct': 100}})


def test_full_native_counts_admit_basic_face_gate(tmp_path):
    native(tmp_path, [3, 3, 3, 0])
    report = read_layer_coverage(tmp_path)
    assert measured_layers_pass(report)
    assert report['model']['histogram'] == {'3': 3, '0': 1}
    assert report['model']['coverage_basis'] == BASIS


def test_uniform_field_uses_native_face_count(tmp_path):
    native(tmp_path, [3, 3, 3])
    path = tmp_path / '0/nSurfaceLayers'
    path.write_text(path.read_text().replace('nonuniform List<scalar> 3 (3 3 3)', 'uniform 3'))
    assert read_layer_coverage(tmp_path)['model']['covered_faces'] == 3


def test_parallel_coverage_is_face_weighted_and_capture_survives_redecompose(tmp_path):
    native(tmp_path / 'processor0', [3])
    native(tmp_path / 'processor1', [0, 0, 0])
    result = capture_layer_evidence(tmp_path)
    assert result['model']['coverage_pct'] == 25
    (tmp_path / 'processor0/0/nSurfaceLayers').unlink()
    assert read_layer_coverage(tmp_path / 'whisper-layer-evidence') == result
    with pytest.raises(ValueError, match='already exists'):
        capture_layer_evidence(tmp_path)


@pytest.mark.parametrize('values,count', [([3], 2), ([float('nan')], 1), ([-1], 1), ([1.5], 1)])
def test_invalid_native_counts_fail_closed(tmp_path, values, count):
    native(tmp_path, values, count)
    with pytest.raises(ValueError):
        read_layer_coverage(tmp_path)


def test_missing_field_never_passes(tmp_path):
    native(tmp_path, [3])
    (tmp_path / '0/nSurfaceLayers').unlink()
    with pytest.raises((ValueError, OSError)):
        read_layer_coverage(tmp_path)
    assert not measured_layers_pass(None)


def test_large_uniform_count_uses_constant_memory(tmp_path):
    native(tmp_path, [3], count=10**10)
    path = tmp_path / '0/nSurfaceLayers'
    path.write_text(path.read_text().replace('nonuniform List<scalar> 1 (3)', 'uniform 3'))
    assert read_layer_coverage(tmp_path)['model']['covered_faces'] == 10**10


def test_owned_dictionary_adds_native_fields_once(tmp_path):
    (tmp_path / 'system').mkdir()
    dictionary = tmp_path / 'system/snappyHexMeshDict'
    dictionary.write_text('addLayers true;\nwriteFlags (layerSets);\n')
    ensure_layer_fields(tmp_path)
    ensure_layer_fields(tmp_path)
    assert dictionary.read_text().count('layerFields') == 1
    assert 'layerSets' in dictionary.read_text()


@pytest.mark.parametrize('name', ['sphere', 'box', 'step', 'sphere_uniform'])
def test_saved_native_layer_evidence_matches_report_and_hashes(name, tmp_path):
    root = Path(__file__).parents[1] / 'docs/evidence/native_layers_2026-12-06' / name
    report = json.loads((root / 'layer-generation.json').read_text())
    (tmp_path / '0').mkdir()
    (tmp_path / 'constant/polyMesh').mkdir(parents=True)
    (tmp_path / '0/nSurfaceLayers').write_bytes(gzip.decompress((root / 'case/0/nSurfaceLayers.gz').read_bytes()))
    shutil.copyfile(root / 'case/constant/polyMesh/boundary', tmp_path / 'constant/polyMesh/boundary')
    assert read_layer_coverage(tmp_path) == report['layers']
    assert report['status'] == ('mesh_checks_passed' if name == 'sphere_uniform' else 'generated_checks_failed')
    assert report['physical_validation'] == 'not_assessed'
    assert ('Mesh OK.' if name == 'sphere_uniform' else 'Failed 1 mesh checks.') in (root / 'case/log.checkMesh').read_text()
    for path in (root / 'case').rglob('*'):
        if path.is_file():
            data = gzip.decompress(path.read_bytes()) if path.suffix == '.gz' else path.read_bytes()
            name = path.with_suffix('') if path.suffix == '.gz' else path
            digest = hashlib.sha256(data).hexdigest()
            assert digest == report['files'][name.relative_to(root).as_posix()]

"""Admission and confidence tests, plus opt-in actual external model acceptance."""
import hashlib
import json
import os
from pathlib import Path

import pytest
from typer.testing import CliRunner

from whisper.adapters.neuralfoil import SectionRequest, _rows, assess_section, screen_section
from whisper.cli import app


@pytest.mark.parametrize('updates', [{'alpha_deg':[0,0]}, {'alpha_deg':[float('nan')]},
    {'alpha_deg':[float('inf')]}, {'alpha_deg':[91]}, {'reynolds_number':0},
    {'minimum_confidence':1.01}, {'model_size':'guess'}, {'mach':.5}])
def test_screening_contract_rejects_ambiguous_or_invalid_requests(updates):
    with pytest.raises(ValueError):
        SectionRequest.model_validate(dict(airfoil_sha256='0'*64, alpha_deg=[0],
            reynolds_number=1e6) | updates)


@pytest.mark.parametrize('change', ['missing', 'length', 'nan', 'confidence', 'negative_drag'])
def test_malformed_native_values_never_pass_screening(change):
    request = SectionRequest(airfoil_sha256='0'*64, alpha_deg=[0], reynolds_number=1e6)
    native = dict(CL=[0], CD=[.01], CM=[0], analysis_confidence=[.99], Top_Xtr=[1], Bot_Xtr=[1])
    if change == 'missing': native.pop('CM')
    if change == 'length': native['CL'] = []
    if change == 'nan': native['CL'] = [float('nan')]
    if change == 'confidence': native['analysis_confidence'] = [1.1]
    if change == 'negative_drag': native['CD'] = [-.01]
    with pytest.raises(ValueError): _rows(native, request)


def test_confidence_gate_retains_low_confidence_predictions():
    request = SectionRequest(airfoil_sha256='0'*64, alpha_deg=[0,4], reynolds_number=1e6)
    rows = _rows(dict(CL=[0,.4], CD=[.01,.02], CM=[0,0], analysis_confidence=[.99,.1],
                      Top_Xtr=[1,1], Bot_Xtr=[1,1]), request)
    assert [r['confidence_passed'] for r in rows] == [True, False]
    assert rows[1]['cl'] == .4


def test_screening_hash_mismatch_never_starts_a_worker(tmp_path):
    airfoil = tmp_path / 'airfoil.dat'
    airfoil.write_text('wrong bytes')
    request = SectionRequest(airfoil_sha256='0'*64, alpha_deg=[0], reynolds_number=1e6)
    with pytest.raises(ValueError, match='SHA-256'):
        screen_section(airfoil, request, tmp_path / 'run')
    assert not (tmp_path / 'run').exists()


@pytest.fixture
def native_request():
    if os.environ.get('WHISPER_NATIVE_NEURALFOIL') != '1':
        pytest.skip('Opt in with WHISPER_NATIVE_NEURALFOIL=1 and install .[tier1-neuralfoil].')
    pytest.importorskip('neuralfoil')
    root = Path(__file__).resolve().parents[1] / 'examples/section_screening'
    return root / 'naca0012.dat', SectionRequest.model_validate_json((root / 'request.json').read_text())


def test_actual_native_screening_has_symmetry_receipts_and_no_validation_claim(native_request, tmp_path):
    airfoil, request = native_request
    output = tmp_path / 'screen'
    report = screen_section(airfoil, request, output)
    assert report['status'] == 'screening', (output / 'stderr.log').read_text()
    assert report['physical_validation'] == 'not_assessed'
    assert report['versions']['neuralfoil'] == '0.3.3'
    assert report['points'][0]['cl'] == pytest.approx(-report['points'][2]['cl'], abs=1e-9)
    assert report['points'][0]['cd'] == pytest.approx(report['points'][2]['cd'], abs=1e-9)
    assert abs(report['points'][1]['cl']) < 1e-10
    assert len(report['neuralfoil_resources']) == 3
    (output / 'screening.json').write_text('{"status":"validated"}')
    assert assess_section(output)['status'] == 'screening'
    (output / 'native.json').write_text('{}')
    with pytest.raises(ValueError, match='mismatch'): assess_section(output)


def test_actual_native_low_confidence_is_incomplete(native_request, tmp_path):
    airfoil, request = native_request
    report = screen_section(airfoil, request.model_copy(update={'minimum_confidence':1}), tmp_path / 'screen')
    assert report['execution'] == 'completed'
    assert report['status'] == 'incomplete'
    assert report['points'] and not report['points'][0]['confidence_passed']


def test_actual_native_refuses_implicit_chord_normalization(native_request, tmp_path):
    _, request = native_request
    airfoil = Path(__file__).parent / 'workbench/fixtures/naca2414_blunt.dat'
    request = request.model_copy(update={'airfoil_sha256':hashlib.sha256(airfoil.read_bytes()).hexdigest()})
    report = screen_section(airfoil, request, tmp_path / 'screen')
    assert report['status'] == 'failed'
    assert 'normalized Selig' in (tmp_path / 'screen/stderr.log').read_text()


def test_actual_native_timeout_preserves_logs(native_request, tmp_path):
    airfoil, request = native_request
    report = screen_section(airfoil, request, tmp_path / 'screen', timeout_seconds=.001)
    assert report['execution'] == 'timed_out'
    assert report['status'] == 'failed'
    assert (tmp_path / 'screen/stderr.log').exists()


def test_actual_native_cli_screening_and_reassessment(native_request, tmp_path):
    airfoil, _ = native_request
    output = tmp_path / 'screen'
    runner = CliRunner()
    result = runner.invoke(app, ['screen-section', str(airfoil), '--request', str(airfoil.parent / 'request.json'), '--output', str(output)])
    assert result.exit_code == 0, result.output
    assert runner.invoke(app, ['assess-section', str(output)]).exit_code == 0

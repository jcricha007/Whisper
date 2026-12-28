"""CLI diagnostics exercise manufactured fields, not native CFD validation."""
import json
from typer.testing import CliRunner
from whisper.cli import app
from whisper.supersonic_fields import analyze_fields, SupersonicFieldRequest
from test_wedge import field


def request_file(tmp_path):
    request = tmp_path / 'request.json'
    request.write_text(json.dumps({'gamma': 1.4, 'gas_constant_j_kg_k': 287.058,
        'reference_pressure_pa': 100000.0, 'reference_density_kg_m3': 1.161209336566268}))
    return request


def test_cli_inspect_export_replay(tmp_path):
    source = tmp_path / 'native.csv'; field(source)
    request = request_file(tmp_path)
    runner = CliRunner()
    inspected = runner.invoke(app, ['supersonic', 'inspect-fields', str(source), str(request)])
    assert inspected.exit_code == 0, inspected.output
    report = json.loads(inspected.output)
    assert report['physical_validation'] == 'not_assessed'
    assert report['summary']['sample_count'] == 3750
    capture = tmp_path / 'capture'
    exported = runner.invoke(app, ['supersonic', 'export-fields', str(source), str(request), '--output', str(capture)])
    assert exported.exit_code == 0, exported.output
    source.unlink(); request.unlink()
    replay = runner.invoke(app, ['supersonic', 'replay-fields', str(capture)])
    assert replay.exit_code == 0, replay.output
    assert json.loads(replay.output)['report'] == report


def test_cli_bad_request_rejected_without_output(tmp_path):
    source = tmp_path / 'native.csv'; field(source)
    request = request_file(tmp_path)
    request.write_text('{"gamma": 1.4,"gamma":1.6}')
    result = CliRunner().invoke(app, ['supersonic', 'export-fields', str(source), str(request), '--output', str(tmp_path/'output')])
    assert result.exit_code == 2
    assert 'Duplicate' in result.output
    assert not (tmp_path/'output').exists()

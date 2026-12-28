"""Manufactured histories test admission, not solver convergence or physical truth."""
import json

import pytest

from whisper import legacy_capsule
from whisper.pressure_exchange import export_pressure, inspect_pressure
from test_legacy_capsule import retained, facts, digest


def source(tmp_path, *, residual=-10, rows=30, failed=False, initial=False):
    admission, root, runtime = retained(tmp_path, terminal=facts(status='failed', return_code=1) if failed else None)
    columns = 'Inner_Iter,rms[Rho],rms[RhoU],rms[RhoV],rms[RhoW],rms[RhoE],CL,CD,CSF,CMx,CMy,CMz'
    history = [str(i)+','+','.join([str(residual if initial else -2+(residual+2)*i/max(rows-1, 1))]*5)+',0,0,0,0,0,0' for i in range(rows)]
    (root/'native_case/history.csv').write_text(columns+'\n'+'\n'.join(history)+'\n')
    (root/'native_case/surface_flow.csv').write_text('Global_Index,x,y,z,Pressure\n0,0,0,0,101325\n1,1,0,0,101325\n2,0,1,0,101325\n')
    receipt = legacy_capsule.build_capsule_receipt(root, json.loads((root/'terminal.json').read_text()),
        expected_admission_sha256=digest(admission.admission_json), expected_runtime_sha256=runtime)
    (root/'receipt.json').write_text(json.dumps(receipt))
    return root


def export(root, output, **kw):
    return export_pressure(root, output, marker='aircraft', reference_pressure_pa=100325, **kw)


def test_capsule_pressure_replays_without_canonical_conversion(tmp_path):
    root = source(tmp_path); original = (root/'receipt.json').read_bytes()
    packet = export(root, tmp_path/'pressure')
    assert packet['source_kind'] == 'windows_capsule'
    assert packet['source_capsule_receipt_sha256'] == digest(original)
    assert 'source_execution_sha256' not in packet
    assert inspect_pressure(tmp_path/'pressure') == packet
    assert not (tmp_path/'pressure/source/execution.json').exists()
    assert (root/'receipt.json').read_bytes() == original
    assert json.loads(original)['numerical'] == 'not_assessed'


@pytest.mark.parametrize('kw,reason', [({'rows': 2}, 'minimum_history_rows'),
    ({'residual': -3}, 'residual'), ({'failed': True}, 'completed'),
    ({'initial': True}, 'density_residual_drop')])
def test_unqualified_capsules_never_publish_pressure(tmp_path, kw, reason):
    with pytest.raises(ValueError, match=reason):
        export(source(tmp_path, **kw), tmp_path/'pressure')
    assert not (tmp_path/'pressure').exists()
    assert not list(tmp_path.glob('.pressure-*'))


def test_explicit_initial_convergence_policy_is_retained(tmp_path):
    packet = export(source(tmp_path, initial=True), tmp_path/'pressure', allow_initially_converged=True)
    assert packet['allow_initially_converged']
    assert inspect_pressure(tmp_path/'pressure') == packet


@pytest.mark.parametrize('member', ['native_case/surface_flow.csv', 'native_case/history.csv', 'inputs/mesh.su2'])
def test_captured_evidence_mutation_is_refused(tmp_path, member):
    root = source(tmp_path)
    (root/member).write_bytes((root/member).read_bytes()+b'\nchanged\n')
    with pytest.raises(ValueError): export(root, tmp_path/'pressure')
    assert not (tmp_path/'pressure').exists()


def test_packet_tampering_and_cancellation(tmp_path):
    root = source(tmp_path)
    packet = export(root, tmp_path/'pressure')
    packet['absolute_pressure_pa'][0] += 1
    (tmp_path/'pressure/pressure.json').write_text(json.dumps(packet))
    with pytest.raises(ValueError, match='does not replay'): inspect_pressure(tmp_path/'pressure')
    calls = 0
    def cancel():
        nonlocal calls
        calls += 1
        if calls == 4: raise InterruptedError('cancelled')
    with pytest.raises(InterruptedError): export(root, tmp_path/'cancelled', checkpoint=cancel)
    assert not (tmp_path/'cancelled').exists()
    assert not list(tmp_path.glob('.pressure-*'))


def test_ambiguous_source_format_refused(tmp_path):
    root = source(tmp_path); (root/'execution.json').write_text('{}')
    with pytest.raises(ValueError, match='Ambiguous'):
        export(root, tmp_path/'pressure')


def test_unfinalized_source_refuses_before_output_capture(tmp_path, monkeypatch):
    root = source(tmp_path); (root/'receipt.json').unlink()
    monkeypatch.setattr('whisper.bounded_run_evidence.capture_job_snapshot',
                        lambda *a, **k: pytest.fail('Unfinalized source was walked'))
    with pytest.raises(ValueError, match='not a finalized pressure source'):
        export(root, tmp_path/'pressure')
    assert not (tmp_path/'pressure').exists()

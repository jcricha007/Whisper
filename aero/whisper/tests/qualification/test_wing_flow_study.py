"""Manufactured native-format campaign tests; these do not establish CFD accuracy."""
import json
import shutil
import threading

import pytest
from typer.testing import CliRunner

from test_wing_flow import native_fixture, reseal  # noqa: F401
from whisper.qualification import wing_flow as flow
from whisper.qualification import wing_flow_study as study
from whisper.qualification.capture import read_json
from whisper.qualification.cli import app
from whisper.models import ExecutionStatus
from whisper.service import write_json


def prepare(native_fixture, tmp_path, **kwargs):
    root = tmp_path / 'study'
    study.prepare_wing_flow_study(native_fixture.root, study.WingFlowStudyPlan(iterations=[40, 80, 120], **kwargs), root)
    return root


@pytest.mark.parametrize('budgets', [[80,40], [40,40], [39,80], [40,10001], [True,80], [40], list(range(40,49))])
def test_bounded_sorted_budgets(budgets):
    with pytest.raises(ValueError):
        study.WingFlowStudyPlan(iterations=budgets)


def test_frozen_source_serial_resume_and_adjacent_comparisons(native_fixture, tmp_path):
    root = prepare(native_fixture, tmp_path)
    assert not native_fixture.calls
    report = study.advance_wing_flow_study(root)
    assert report['captured_cases'] == 1
    assert report['comparisons'] == []
    assert [r['status'] for r in report['cases']] == ['captured', 'pending', 'pending']
    report = study.advance_wing_flow_study(root, max_cases=2)
    assert report['status'] == 'complete'
    assert len(report['comparisons']) == 2
    assert report['iteration_sensitivity'] == 'blocked'  # 40-sample run includes the initial residual
    assert report['numerical_qualification'] == 'blocked'
    assert report['physical_validation'] == 'not_assessed'
    assert len(native_fixture.calls) == 3
    assert study.advance_wing_flow_study(root) == report
    assert len(native_fixture.calls) == 3


def test_retry_suppresses_stale_result_and_retains_history(native_fixture, tmp_path):
    root = prepare(native_fixture, tmp_path)
    study.advance_wing_flow_study(root, max_cases=3)
    report = study.retry_wing_flow_study_case(root, 'iterations-80')
    assert report['comparisons'] == []
    assert report['cases'][1]['capture'] is None
    assert report['cases'][1]['flow'] is None
    assert report['cases'][1]['history'][0]['status'] == 'captured'
    report = study.advance_wing_flow_study(root)
    assert report['status'] == 'complete'
    assert report['cases'][1]['attempts'] == 2
    old = root / 'attempts/iterations-80/attempt-001/capture/report.json'
    old.write_text('{}')
    with pytest.raises(ValueError, match='hash mismatch'):
        study.inspect_wing_flow_study(root)


def test_failed_native_capture_retained_and_stops_batch(native_fixture, tmp_path):
    root = prepare(native_fixture, tmp_path)
    native_fixture.status = ExecutionStatus.FAILED
    report = study.advance_wing_flow_study(root, max_cases=3)
    assert len(native_fixture.calls) == 1
    assert report['cases'][0]['status'] == 'captured'
    assert report['cases'][0]['execution'] == 'incomplete'
    assert report['iteration_sensitivity'] == 'blocked'


def test_exception_retained_retry_and_recovery(native_fixture, tmp_path, monkeypatch):
    root = prepare(native_fixture, tmp_path)
    def crash(*args, **kwargs):
        raise RuntimeError('fixture acquisition failure')
    monkeypatch.setattr(study, 'run_wing_flow', crash)
    report = study.advance_wing_flow_study(root, max_cases=3)
    assert report['cases'][0]['status'] == 'failed'
    assert 'fixture acquisition failure' in report['cases'][0]['error']
    study.retry_wing_flow_study_case(root, 'iterations-40')
    state = study.StudyState.model_validate(read_json(root / 'state.json'))
    study._reserve(root, state, state.cases[0], 'native')
    with pytest.raises(ValueError, match='Recover'):
        study.advance_wing_flow_study(root)
    report = study.recover_wing_flow_study(root)
    assert report['cases'][0]['status'] == 'interrupted'
    assert report['cases'][0]['attempts'] == 2
    assert report['cases'][1]['status'] == 'pending'


def test_cancel_pending_and_explicit_retry(native_fixture, tmp_path):
    root = prepare(native_fixture, tmp_path)
    study.advance_wing_flow_study(root)
    report = study.cancel_wing_flow_study_pending(root)
    assert [r['status'] for r in report['cases']] == ['captured', 'cancelled', 'cancelled']
    assert len(native_fixture.calls) == 1
    study.retry_wing_flow_study_case(root, 'iterations-80')
    report = study.advance_wing_flow_study(root)
    assert report['cases'][1]['status'] == 'captured'
    assert report['cases'][1]['attempts'] == 2
    assert report['cases'][2]['status'] == 'cancelled'


def test_pre_cancel_has_no_native_side_effect(native_fixture, tmp_path):
    root = prepare(native_fixture, tmp_path)
    event = threading.Event()
    event.set()
    try:
        report = study.advance_wing_flow_study(root, cancel=event)
        assert report['status'] == 'pending'
    except ValueError as exc:
        assert 'cancel' in str(exc).lower()
    assert not native_fixture.calls
    assert study.inspect_wing_flow_study(root)['status'] == 'pending'


def test_matching_import_and_wrong_request_rejected(native_fixture, tmp_path):
    root = prepare(native_fixture, tmp_path)
    capture = tmp_path / 'flow'
    flow.run_wing_flow(native_fixture.root, capture, flow.WingFlowPlan(iterations=40))
    with pytest.raises(ValueError, match='request differs'):
        study.import_wing_flow_study_case(root, 'iterations-80', capture)
    assert study.inspect_wing_flow_study(root)['cases'][1]['attempts'] == 0
    report = study.import_wing_flow_study_case(root, 'iterations-40', capture)
    assert report['cases'][0]['history'][0]['origin'] == 'import'
    assert len(native_fixture.calls) == 1
    with pytest.raises(ValueError, match='pending case'):
        study.import_wing_flow_study_case(root, 'iterations-40', capture)


def test_source_identity_and_timeout_must_match(native_fixture, tmp_path):
    root = prepare(native_fixture, tmp_path)
    wrong = tmp_path / 'wrong'
    flow.run_wing_flow(native_fixture.root, wrong, flow.WingFlowPlan(iterations=40, stage_timeout_seconds=2))
    with pytest.raises(ValueError, match='request differs'):
        study.import_wing_flow_study_case(root, 'iterations-40', wrong)
    changed = tmp_path / 'changed-mesh'
    shutil.copytree(native_fixture.root, changed)
    (changed / 'extra.txt').write_text('different capture identity')
    reseal(changed, 'native-onera-m6-v1')
    capture = tmp_path / 'other-flow'
    flow.run_wing_flow(changed, capture, flow.WingFlowPlan(iterations=40))
    with pytest.raises(ValueError, match='source differs'):
        study.import_wing_flow_study_case(root, 'iterations-40', capture)


def test_snapshot_relocation_and_readonly(native_fixture, tmp_path):
    root = prepare(native_fixture, tmp_path)
    report = study.advance_wing_flow_study(root, max_cases=3)
    snapshot = tmp_path / 'snapshot'
    assert study.export_wing_flow_study(root, snapshot) == report
    moved = tmp_path / 'moved'
    shutil.copytree(snapshot, moved)
    assert study.inspect_wing_flow_study(moved) == report
    assert (moved / 'cases.csv').read_bytes().count(b'\n') == 4
    assert (moved / 'comparisons.csv').read_bytes().count(b'\n') == 7
    for function, args in [(study.advance_wing_flow_study, ()), (study.recover_wing_flow_study, ()), (study.cancel_wing_flow_study_pending, ()), (study.retry_wing_flow_study_case, ('iterations-40',))]:
        with pytest.raises(ValueError, match='read-only'):
            function(moved, *args)


@pytest.mark.parametrize('filename', ['report.json', 'cases.csv', 'comparisons.csv', 'history.csv'])
def test_resealed_derived_tampering_rejected(native_fixture, tmp_path, filename):
    root = prepare(native_fixture, tmp_path)
    snapshot = tmp_path / 'snapshot'
    study.export_wing_flow_study(root, snapshot)
    if filename.endswith('.json'):
        report = read_json(snapshot / filename)
        report['physical_validation'] = 'passed'
        write_json(snapshot / filename, report)
    else:
        (snapshot / filename).write_text('invented data')
    reseal(snapshot, study.SNAPSHOT)
    with pytest.raises(ValueError, match='does not reproduce'):
        study.inspect_wing_flow_study(snapshot)


@pytest.mark.parametrize('mutation', ['path', 'order', 'queued', 'extra_attempt', 'missing_attempt'])
def test_invalid_state_and_attempt_inventory(native_fixture, tmp_path, mutation):
    root = prepare(native_fixture, tmp_path)
    study.advance_wing_flow_study(root)
    state = read_json(root / 'state.json')
    if mutation == 'path':
        state['cases'][0]['name'] = '../../escape'
    elif mutation == 'order':
        state['cases'].reverse()
    elif mutation == 'queued':
        state['cases'][1]['queued'] = False
    elif mutation == 'extra_attempt':
        (root / 'attempts/iterations-40/attempt-999').mkdir()
    else:
        state['cases'][0]['attempts'].append(state['cases'][0]['attempts'][0])
    write_json(root / 'state.json', state)
    with pytest.raises(ValueError):
        study.inspect_wing_flow_study(root)


def test_definition_tampering_and_overlap(native_fixture, tmp_path):
    root = prepare(native_fixture, tmp_path)
    with pytest.raises(ValueError, match='overlap'):
        study.export_wing_flow_study(root, root / 'snapshot')
    with pytest.raises(ValueError, match='overlap'):
        study.import_wing_flow_study_case(root, 'iterations-40', root / 'definition/source')
    write_json(root / 'definition/plan.json', {'iterations': [40, 90]})
    reseal(root / 'definition', study.DEFINITION)
    with pytest.raises(ValueError, match='definition changed'):
        study.inspect_wing_flow_study(root)


def test_cli_lifecycle_and_failure_status(native_fixture, tmp_path):
    runner = CliRunner()
    request = tmp_path / 'request.json'
    write_json(request, {'iterations': [40, 80]})
    root = tmp_path / 'study'
    result = runner.invoke(app, ['prepare-wing-flow-study', str(native_fixture.root), str(request), '--output', str(root)])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)['status'] == 'pending'
    result = runner.invoke(app, ['advance-wing-flow-study', str(root), '--max-cases', '2'])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)['status'] == 'complete'
    snapshot = tmp_path / 'snapshot'
    assert runner.invoke(app, ['export-wing-flow-study', str(root), '--output', str(snapshot)]).exit_code == 0
    assert runner.invoke(app, ['inspect-wing-flow-study', str(snapshot)]).exit_code == 0
    assert runner.invoke(app, ['retry-wing-flow-study-case', str(root), 'iterations-40']).exit_code == 0
    native_fixture.status = ExecutionStatus.FAILED
    result = runner.invoke(app, ['advance-wing-flow-study', str(root)])
    assert result.exit_code == 3, result.output
    assert runner.invoke(app, ['recover-wing-flow-study', str(root)]).exit_code == 0
    assert runner.invoke(app, ['cancel-wing-flow-study-pending', str(root)]).exit_code == 0


def test_converged_series_and_diagnostic_limit(native_fixture, tmp_path):
    for diagnostic in (False, True):
        root = tmp_path / ("diagnostic" if diagnostic else "screened")
        study.prepare_wing_flow_study(native_fixture.root,
            study.WingFlowStudyPlan(iterations=[80, 160], diagnostic=diagnostic), root)
        report = study.advance_wing_flow_study(root, max_cases=2)
        assert report["iteration_sensitivity"] == ("blocked" if diagnostic else "passed")
        assert report["numerical_qualification"] == "blocked"


def test_live_writer_lock_excludes_read_mutation_and_recovery(native_fixture, tmp_path):
    root = prepare(native_fixture, tmp_path)
    with study._campaign_lock(root, timeout_seconds=0):
        for function in (study.inspect_wing_flow_study, study.advance_wing_flow_study,
                         study.recover_wing_flow_study, study.cancel_wing_flow_study_pending):
            with pytest.raises((ValueError, TimeoutError, RuntimeError, OSError)):
                function(root)
    assert study.inspect_wing_flow_study(root)["status"] == "pending"


def test_source_mutation_after_prepare_does_not_change_owned_mesh(native_fixture, tmp_path):
    root = prepare(native_fixture, tmp_path)
    (native_fixture.root / "report.json").write_text("changed outside study")
    assert study.inspect_wing_flow_study(root)["status"] == "pending"
    assert study.advance_wing_flow_study(root)["captured_cases"] == 1


def test_interruption_before_attempt_directory_is_recoverable(native_fixture, tmp_path):
    root = prepare(native_fixture, tmp_path)
    state = study.StudyState.model_validate(read_json(root / "state.json"))
    state.cases[0].queued = False
    state.cases[0].attempts.append(study.Attempt(status="running", origin="native"))
    study._save(root, state)
    report = study.recover_wing_flow_study(root)
    assert report["cases"][0]["status"] == "interrupted"
    study.retry_wing_flow_study_case(root, "iterations-40")
    report = study.advance_wing_flow_study(root)
    assert report["cases"][0]["attempts"] == 2
    assert report["cases"][0]["status"] == "captured"


def test_pending_cancel_publishes_only_terminal_checkpoint(native_fixture, tmp_path, monkeypatch):
    root = prepare(native_fixture, tmp_path)
    original = study._save
    saved = []
    def record(root, state):
        saved.append(state.model_dump(mode="json"))
        original(root, state)
    monkeypatch.setattr(study, "_save", record)
    study.cancel_wing_flow_study_pending(root)
    assert len(saved) == 1
    assert all(c["attempts"][-1]["status"] == "cancelled" for c in saved[0]["cases"])
    assert study.recover_wing_flow_study(root)["captured_cases"] == 0

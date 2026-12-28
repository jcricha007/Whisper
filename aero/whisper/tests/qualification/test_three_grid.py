import math
import shutil
import threading

import pytest

from whisper.qualification import pygcs
from whisper.qualification.capture import read_json
from whisper.qualification.study import run_study, review_study
from conftest import write_json


@pytest.mark.parametrize('values,mutate,failed', [
    ((1,1,1), None, 'monotonic_nonzero_differences'),
    ((1,1.1,1.05), None, 'monotonic_nonzero_differences'),
    ((1.16,1.04,1.01), lambda i,r,p:r['references'].update(length_m=2) if i == 1 else None, 'same_declared_problem'),
    ((1.16,1.04,1.01), lambda i,r,p:r.update(frame='changed') if i == 2 else None, 'same_declared_problem'),
    ((1.16,1.04,1.01), lambda i,r,p:r['walls'].update(treatment='wall_function') if i == 2 else None, 'all_run_checks'),
])
def test_unqualified_study_never_starts_external_worker(tmp_path, study_input, monkeypatch, values, mutate, failed):
    path = study_input(values=values, mutate=mutate)
    monkeypatch.setattr(pygcs, 'execute', lambda *a,**kw:pytest.fail('Blocked study executed pyGCS'))
    report = run_study(path, tmp_path/'study')
    assert not report['admission_gates'][failed]
    assert report['exported_study_checks'] == 'failed'
    assert not (tmp_path/'study'/'pygcs').exists()
    assert review_study(tmp_path/'study') == report


def test_grid_order_is_not_silently_sorted(tmp_path, study_input, monkeypatch):
    path = study_input()
    data = read_json(path)
    data['coarse'],data['fine'] = data['fine'],data['coarse']
    write_json(path, data)
    monkeypatch.setattr(pygcs, 'execute', lambda *a,**kw:pytest.fail('Reversed grids executed pyGCS'))
    report = run_study(path, tmp_path/'study')
    assert not report['admission_gates']['ordered_refinement']


def test_duplicate_meshes_do_not_make_a_grid_study(tmp_path, study_input, monkeypatch):
    def mutate(i,r,p):
        (p/r['files']['mesh']).write_text('same mesh bytes')
    path = study_input(mutate=mutate)
    monkeypatch.setattr(pygcs, 'execute', lambda *a,**kw:pytest.fail('Identical meshes executed pyGCS'))
    assert not run_study(path, tmp_path/'study')['admission_gates']['distinct_meshes']


@pytest.mark.parametrize('benchmark', ['tmr-flatplate-sa','tmr-onera-m6-2308'])
def test_real_external_three_grid_and_offline_replay(tmp_path, study_input, monkeypatch, benchmark):
    pytest.importorskip('pyGCS')
    report = run_study(study_input(benchmark=benchmark), tmp_path/'study')
    assert report['exported_study_checks'] == 'passed', report['analysis']
    assert report['purpose'] == 'software_fixture'
    assert report['physical_validation'] == 'not_assessed'
    assert math.isclose(report['analysis']['native']['values']['extrapolated_value'],1, abs_tol=1e-10)
    shutil.move(tmp_path/'study', tmp_path/'moved')
    monkeypatch.setattr(pygcs, 'execute', lambda *a,**kw:pytest.fail('Offline review executed analysis'))
    assert review_study(tmp_path/'moved') == report
    (tmp_path/'moved'/'coarse'/'files'/'wall_samples').write_text('tampered')
    with pytest.raises(ValueError, match='mismatch'):
        review_study(tmp_path/'moved')


def test_real_pygcs_component_evaluation(tmp_path):
    pytest.importorskip('pyGCS')
    report = pygcs.evaluate(tmp_path/'evaluation')
    assert report['passed']
    assert report['purpose'] == 'external_component_evaluation'
    assert report['unequal_ratio_counterexample']['guard_passed']
    assert not report['unequal_ratio_counterexample']['result']['accepted']
    assert math.isclose(report['results']['published']['native']['values']['gci'][0]*100, 2.174986947, rel_tol=1e-7)


@pytest.mark.parametrize('cancelled', [False, True])
def test_external_worker_timeout_or_cancel_retains_logs(tmp_path, cancelled):
    event = threading.Event()
    if cancelled:
        event.set()
    inputs = {'dimension':3, 'volume':1, 'cells':[64000,8000,1000], 'solution':[1.01,1.04,1.16], 'simulation_order':2}
    record = pygcs.execute(inputs, tmp_path, timeout_seconds=.001, cancel=event)
    assert record['status'] == ('cancelled' if cancelled else 'timed_out')
    assert not pygcs.inspect_result(tmp_path, inputs)['accepted']
    assert (tmp_path/'stdout.log').is_file() and (tmp_path/'stderr.log').is_file()


def test_guard_rejects_external_apparent_order_that_does_not_satisfy_equation(tmp_path):
    inputs = {'dimension':2, 'volume':76, 'cells':[18000,8000,4500], 'solution':[6.063,5.972,5.863], 'simulation_order':2}
    write_json(tmp_path/'execution.json', {'status':'completed','return_code':0})
    write_json(tmp_path/'native.json', {'inputs':inputs, 'source_hashes':pygcs.SOURCE_HASHES, 'versions':{'pyGCS':'1.1.1'},
               'values':{'apparent_order':2, 'gci':[.02,.04], 'asymptotic_gci':1, 'extrapolated_value':6.1,
                         'refinement_ratio':[1.5,4/3]}})
    (tmp_path/'stdout.log').write_text('')
    (tmp_path/'stderr.log').write_text('')
    report = pygcs.inspect_result(tmp_path, inputs)
    assert not report['accepted']
    assert report['order_equation_defect'] > .01

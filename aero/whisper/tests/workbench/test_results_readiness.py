import math
from pathlib import Path

import pytest

from whisper.workbench.cfd_results import ResultTable
from whisper.workbench.results_readiness import TrendCriteria, review_table


def table(**columns):
    n = len(next(iter(columns.values())))
    columns.setdefault('Inner_Iter', tuple(range(n)))
    return ResultTable(Path('history.csv'), tuple(columns), tuple(tuple(str(v[i]) for v in columns.values()) for i in range(n)), columns)


def checks(report):
    return {r['key']: r for r in report['checks']}


def test_missing_is_never_passed():
    report = review_table(None)
    assert report['status'] == 'incomplete'
    assert all(c['status'] == 'missing' for c in report['checks'])


def test_stable_history_still_requires_independent_evidence():
    report = review_table(table(**{'rms[Rho]': [-7]*200, 'CL': [.3]*200, 'CD': [.02]*200}))
    rows = checks(report)
    assert rows['residuals']['status'] == rows['forces']['status'] == 'criterion met'
    assert all(rows[k]['status'] == 'missing' for k in ('conservation', 'mesh_quality', 'grid_sensitivity', 'domain_sensitivity'))
    assert report['status'] == 'incomplete'


def test_mean_change_and_tail_oscillation_both_detected():
    report = review_table(table(CL=[.1]*100 + [.2]*100, CD=[.1]*100 + [.1,.2]*50))
    assert checks(report)['forces']['status'] == 'needs review'
    assert report['metrics']['forces']['CL']['relative_mean_change'] == pytest.approx(.5)
    assert report['metrics']['forces']['CD']['relative_tail_range'] > .1


def test_last_nonfinite_row_is_not_discarded():
    report = review_table(table(**{'rms[Rho]': [-7]*199 + [math.nan], 'CL': [.3]*199 + [math.inf]}))
    assert checks(report)['residuals']['status'] == 'blocked'
    assert checks(report)['forces']['status'] == 'blocked'


def test_raw_drift_and_range_do_not_set_the_relative_limit():
    report = review_table(table(CD=[.02]*100 + [.02005, .02015]*50,
                                CMy=[-.03]*100 + [-.0302]*100))
    row = checks(report)['forces']
    assert row['status'] == 'criterion met'
    assert 'mean shift CMy' in row['detail'] and 'largest range CD' in row['detail']
    cd = report['metrics']['forces']['CD']
    assert cd['mean_change_counts'] == pytest.approx(1)
    assert cd['tail_range_counts'] == pytest.approx(1)
    assert report['metrics']['forces']['CMy']['mean_change'] == pytest.approx(-.0002)


def test_criteria_require_full_windows():
    rows = checks(review_table(table(CL=[.2]*199, **{'rms[Rho]': [-7]*199})))
    assert rows['forces']['status'] == 'insufficient'
    assert rows['residuals']['status'] == 'criterion met'


def test_transient_is_not_judged_as_steady():
    report = review_table(table(CL=[.2]*200, Time_Iter=list(range(200)), **{'rms[Rho]': [-7]*200}))
    assert checks(report)['residuals']['status'] == checks(report)['forces']['status'] == 'not assessed'


def test_restart_counter_blocks_cross_run_comparison():
    report = review_table(table(CL=[.2]*200, Inner_Iter=list(range(100))*2))
    assert checks(report)['forces']['status'] == 'not assessed'


def test_point_yplus_does_not_pass_wall_coverage():
    report = review_table(table(**{'Y_Plus': [.2,.4,math.nan]}))
    assert checks(report)['wall_resolution']['status'] == 'needs review'
    assert report['metrics']['y_plus']['valid'] == 2


def test_source_warnings_cannot_be_hidden_by_good_tail():
    from dataclasses import replace
    source = replace(table(CL=[.2]*200), warnings=('Skipped 1 incomplete row.',))
    assert checks(review_table(source))['forces']['status'] == 'needs review'


@pytest.mark.parametrize('criteria', [TrendCriteria(samples=1), TrendCriteria(samples=True), TrendCriteria(maximum_log10_residual=0),
    TrendCriteria(maximum_relative_force_change=math.nan), TrendCriteria(coefficient_floor=0)])
def test_invalid_policy_rejected(criteria):
    with pytest.raises(ValueError):
        review_table(None, criteria)


def test_same_normalized_force_names_are_ambiguous():
    report = review_table(table(**{'CL':[.2]*200, 'C_L':[.2]*200}))
    assert checks(report)['forces']['status'] == 'blocked'


def test_large_finite_coefficients_do_not_overflow_report():
    import json
    report = review_table(table(CL=[1e308]*200))
    assert checks(report)['forces']['status'] == 'criterion met'
    json.dumps(report, allow_nan=False)


def test_extreme_change_is_blocked_and_still_serializable():
    import json
    report = review_table(table(CL=[1e308]*100 + [0.0]*100))
    assert checks(report)['forces']['status'] == 'blocked'
    json.dumps(report, allow_nan=False)

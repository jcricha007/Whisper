"""Reference arithmetic and strict comparison behavior; not native solver tests."""
import importlib.util
import math
from pathlib import Path

import pytest

MODULE = Path(__file__).parents[2] / 'src/whisper/qualification/basic_benchmarks.py'
spec = importlib.util.spec_from_file_location('basic_benchmarks', MODULE)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


@pytest.mark.parametrize('case,station,expected', [
    ('channel', 0, 0), ('channel', .5, 1), ('channel', .25, .75),
    ('flat_plate', .25, 1.328), ('flat_plate', 1, .664),
    ('cylinder', 0, 1), ('cylinder', 90, -3), ('cylinder', 180, 1),
])
def test_independent_reference_landmarks(case, station, expected):
    assert bench.reference(case, station) == pytest.approx(expected)


@pytest.mark.parametrize('case', bench.CASES)
def test_matching_fixture_is_not_numerical_validation(case):
    samples = [(x, bench.reference(case, x)) for x in bench.CASES[case]['stations']]
    report = bench.compare(case, samples, source_kind='analytical_fixture')
    assert report['comparison_passed']
    assert report['numerical_validation'] == 'not_established'
    assert report['physical_validation'] == 'not_established'


def test_detects_wrong_units_or_normalization():
    samples = [(x, 1000*bench.reference('channel', x)) for x in bench.CASES['channel']['stations']]
    assert not bench.compare('channel', samples, source_kind='solver_samples')['comparison_passed']


def test_missing_or_duplicate_station_rejected():
    samples = [(x, 0) for x in bench.CASES['channel']['stations']]
    with pytest.raises(ValueError, match='exactly'):
        bench.compare('channel', samples[:-1], source_kind='solver_samples')
    samples[1] = samples[0]
    with pytest.raises(ValueError, match='duplicated'):
        bench.compare('channel', samples, source_kind='solver_samples')


@pytest.mark.parametrize('bad', [math.nan, math.inf, -math.inf])
def test_nonfinite_samples_rejected(bad):
    samples = [(x, 0) for x in bench.CASES['channel']['stations']]
    samples[1] = (.25, bad)
    with pytest.raises(ValueError, match='finite'):
        bench.compare('channel', samples, source_kind='solver_samples')


def test_csv_hash_and_field_names(tmp_path):
    path = tmp_path/'channel.csv'
    path.write_text('y_over_h,u_over_umax\n0,0\n.25,.75\n.5,1\n.75,.75\n1,0\n')
    report = bench.compare_csv('channel', path, source_kind='solver_samples')
    assert report['comparison_passed']
    assert len(report['source_sha256']) == 64
    path.write_text('y,velocity\n0,0\n')
    with pytest.raises(ValueError, match='Expected CSV'):
        bench.compare_csv('channel', path, source_kind='solver_samples')

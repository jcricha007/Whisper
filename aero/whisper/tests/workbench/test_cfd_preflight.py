import hashlib
import math
from pathlib import Path

import pytest

from whisper.workbench.cfd_preflight import build_preflight, flow_direction


@pytest.fixture
def prepared(tmp_path):
    path = tmp_path / 'box.su2'
    path.write_text('''NDIME= 3
NELEM= 1
10 0 1 2 3
NPOIN= 4
0 0 0 0
2 0 0 1
0 3 0 2
0 0 4 3
NMARK= 2
MARKER_TAG= body
MARKER_ELEMS= 1
5 0 1 2
MARKER_TAG= outer
MARKER_ELEMS= 3
5 0 1 3
5 0 2 3
5 1 2 3
''')
    config = 'SOLVER= EULER\nAOA= 30\nSIDESLIP_ANGLE= 0\nREF_AREA= 2\nREF_LENGTH= 1\n'
    audit = {'config_sha256': hashlib.sha256(config.encode()).hexdigest(),
             'mesh': {'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'nodes': 4, 'cells': 1},
             'boundaries': {'wall': ['body'], 'farfield': ['outer'], 'symmetry': []},
             'warnings': ['No convergence evidence']}
    return path, config, audit


def test_bounds_roles_config_and_flow(prepared):
    report = build_preflight(*prepared)
    assert report['dimensions'] == [2, 3, 4]
    assert report['bounds'] == [[0, 2], [0, 3], [0, 4]]
    assert report['flow_direction'] == pytest.approx([math.sqrt(3)/2, 0, .5])
    assert [(m['name'], m['role'], m['faces']) for m in report['markers']] == [('body', 'wall', 1), ('outer', 'farfield', 3)]
    assert report['config'] == prepared[1]
    assert 'not inferred' in report['units']


def test_preserves_source(prepared):
    path = prepared[0]
    original = path.read_bytes()
    build_preflight(*prepared)
    assert path.read_bytes() == original
    assert list(path.parent.iterdir()) == [path]


@pytest.mark.parametrize("height,invalid", [(1e-8, 0), (-2., 1), (0., 1)])
def test_actual_coordinates_drive_quality_warning(prepared, height, invalid):
    pytest.importorskip("numpy")
    path, config, audit = prepared
    path.write_text(path.read_text().replace("0 0 4 3", f"0 0 {height} 3"))
    audit["mesh"]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    report = build_preflight(*prepared)
    quality = report["tetrahedral_quality"]
    assert quality["cells"] == quality["below_warning"] == quality["worst_cell_row"] == 1
    assert quality["nonpositive"] == invalid
    assert ("Repair" in report["warnings"][0]) == bool(invalid)
    assert report["warnings"][0] == report["quality_warning"]
    assert report["warnings"][1:] == audit["warnings"] == ["No convergence evidence"]


def test_preflight_respects_warning_setting_and_cell_type(prepared):
    pytest.importorskip("numpy")
    path, _, audit = prepared
    assert not build_preflight(*prepared)["quality_warning"]
    audit["tetrahedron_warning_level"] = "0.99"
    assert "below 0.99" in build_preflight(*prepared)["quality_warning"]
    path.write_text(path.read_text().replace("10 0 1 2 3", "13 0 1 2 3 2 1"))
    audit["mesh"]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    assert build_preflight(*prepared)["tetrahedral_quality"] is None
    audit["tetrahedron_warning_level"] = "nan"
    with pytest.raises(ValueError, match="warning level"):
        build_preflight(*prepared)


def test_preflight_screen_is_bounded_and_never_claims_unscreened_quality(prepared, monkeypatch):
    from whisper.workbench import cfd_tet_quality as quality
    monkeypatch.setattr(quality, "MAX_POINTS", 3)
    report = build_preflight(*prepared)
    assert report["tetrahedral_quality"] is None
    assert "unavailable" in report["quality_warning"]


def test_quality_is_independent_of_units_and_section_order(prepared):
    pytest.importorskip("numpy")
    path, _, audit = prepared
    original = build_preflight(*prepared)["tetrahedral_quality"]
    contents = path.read_text().replace("NELEM= 1\n10 0 1 2 3\n", "")
    contents = contents.replace("NMARK=", "NELEM= 1\n10 0 1 2 3\nNMARK=")
    path.write_text(contents.replace("2 0 0 1", "2000 0 0 1").replace("0 3 0 2", "0 3000 0 2")
                    .replace("0 0 4 3", "0 0 4000 3"))
    audit["mesh"]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    assert build_preflight(*prepared)["tetrahedral_quality"]["minimum"] == pytest.approx(original["minimum"])


def test_rejects_changed_mesh(prepared):
    path, config, audit = prepared
    path.write_text(path.read_text().replace('2 0 0 1', '20 0 0 1'))
    with pytest.raises(ValueError, match='Mesh changed'):
        build_preflight(path, config, audit)


def test_rejects_changed_configuration(prepared):
    with pytest.raises(ValueError, match='Configuration changed'):
        build_preflight(prepared[0], prepared[1]+'ITER= 1\n', prepared[2])


def test_bounds_remain_exact_when_boundary_sample_is_small(prepared):
    report = build_preflight(*prepared, sample_limit=1)
    assert report['dimensions'] == [2, 3, 4]
    assert all(len(m['sample']) == 1 for m in report['markers'])


def test_cancellation_stops_scan(prepared):
    def stop():
        raise ValueError('cancelled')
    with pytest.raises(ValueError, match='cancelled'):
        build_preflight(*prepared, checkpoint=stop)


def test_incompressible_uses_generated_velocity():
    settings = {'SOLVER': 'INC_RANS', 'INC_VELOCITY_INIT': '( 0, 3, 4 )', 'AOA': '90'}
    assert flow_direction(settings) == [0, .6, .8]
    settings['INC_VELOCITY_INIT'] = '( 0, 0, 0 )'
    with pytest.raises(ValueError):
        flow_direction(settings)

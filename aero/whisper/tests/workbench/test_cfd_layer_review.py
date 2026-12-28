import copy
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from whisper.workbench import cfd_layer_review as review


def mesh(path, cell='13 0 1 2 3 4 5', *, comments=False):
    point_rows = '\n'.join(f'{x} {y} {z}' for x,y,z in [(0,0,0),(1,0,0),(0,1,0),(0,0,1),(1,0,1),(0,1,1)])
    path.write_text('NDIME= 3\nNELEM= 1\n' + ('% volume comment\n\n' if comments else '') + cell + '\nNPOIN= 6\n' + point_rows + '\nNMARK= 2\nMARKER_TAG= wall\nMARKER_ELEMS= 1\n5 0 1 2\nMARKER_TAG= farfield\nMARKER_ELEMS= 1\n5 3 4 5\n')
    return path


def test_prism_presence_never_earns_layer_coverage(tmp_path):
    path = mesh(tmp_path / 'layers.su2', comments=True)
    report = review.review_su2_mesh(path)
    assert report['topology']['cells'] == 1
    assert report['cell_types'] == {'tetrahedra':0, 'hexahedra':0, 'prisms':1, 'pyramids':0}
    assert report['topology']['markers'] == {'wall':1, 'farfield':1}
    checks = {r['gate']: r['status'] for r in report['checks']}
    assert checks == {'topology':'passed','wall_layers':'not_assessed','quality':'not_assessed','y_plus':'not_assessed'}
    assert report['numerical_qualification'] == 'not_assessed'


def test_tetra_inventory(tmp_path):
    report = review.review_su2_mesh(mesh(tmp_path / 'tetra.su2', '10 0 1 2 3'))
    assert report['cell_types']['tetrahedra'] == 1
    assert report['cell_types']['prisms'] == 0


def test_invalid_connectivity_is_rejected(tmp_path):
    path = mesh(tmp_path / 'bad.su2', '13 0 1 2 3 4 99')
    with pytest.raises(ValueError, match='nonexistent'):
        review.review_su2_mesh(path)


def test_mutating_mesh_is_not_reported(tmp_path, monkeypatch):
    path = mesh(tmp_path / 'changed.su2')
    inspect = review.inspect_3d_mesh
    def change(*args, **kwargs):
        result = inspect(*args, **kwargs)
        path.write_text(path.read_text() + '% changed\n')
        return result
    monkeypatch.setattr(review, 'inspect_3d_mesh', change)
    with pytest.raises(ValueError, match='changed during review'):
        review.review_su2_mesh(path)


def test_native_review_preserves_failed_and_unmeasured_checks(tmp_path, monkeypatch):
    native = dict(checks=[dict(gate='layers',status='blocked',title='Layers',action='Repair'),
                         dict(gate='y_plus',status='not_assessed',title='y+',action='Solve')],
                  span_regions=[dict(span_bounds=[0,1],layer_area_fraction=.7,status='blocked')],
                  mesh_screening='blocked', evidence_errors={'wall':'unsupported faces'},
                  source_receipt_sha256='a'*64,numerical_qualification='blocked',physical_validation='not_assessed')
    module = ModuleType('whisper.qualification.wing_readiness')
    module.review_wing_readiness = lambda path: copy.deepcopy(native)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    result = review.review_native_capture(tmp_path)
    for key in native:
        assert result[key] == native[key]


def test_corrupt_native_capture_is_not_suppressed(tmp_path, monkeypatch):
    module = ModuleType('whisper.qualification.wing_readiness')
    def invalid(path):
        raise ValueError('receipt mismatch')
    module.review_wing_readiness = invalid
    monkeypatch.setitem(sys.modules, module.__name__, module)
    with pytest.raises(ValueError, match='receipt mismatch'):
        review.review_native_capture(tmp_path)


def test_export_preserves_mesh_and_refuses_overwrite(tmp_path):
    source = mesh(tmp_path / 'source.su2')
    before = source.read_bytes()
    report = review.review_su2_mesh(source)
    with pytest.raises(ValueError, match='outside'):
        review.export_review(report, source)
    target = tmp_path / 'report.json'
    review.export_review(report, target)
    assert json.loads(target.read_text()) == report
    with pytest.raises(FileExistsError):
        review.export_review(report, target)
    assert source.read_bytes() == before


def test_export_outside_native_capture(tmp_path):
    capture = tmp_path / 'capture'
    capture.mkdir()
    with pytest.raises(ValueError, match='outside'):
        review.export_review({'source':str(capture)}, capture / 'review.json')


def test_cancel_review_before_topology(tmp_path):
    def cancel():
        raise RuntimeError('cancelled')
    with pytest.raises(RuntimeError, match='cancelled'):
        review.review_su2_mesh(mesh(tmp_path / 'mesh.su2'), checkpoint=cancel)


def test_ui_destroy_cancels_poll_without_waiting():
    from whisper.workbench.cfd_layer_review_ui import LayerReviewWindow
    window = SimpleNamespace(cancel=Mock(), poll='timer', after_cancel=Mock(), _closed=False,
        message=Mock(), buttons=[Mock()], checks=Mock(), detail=Mock())
    LayerReviewWindow.destroyed(window, SimpleNamespace(widget=window))
    window.cancel.set.assert_called_once()
    window.after_cancel.assert_called_once_with('timer')
    assert window.poll is None
    assert window._closed
    assert window.message is window.checks is window.detail is None
    assert window.buttons == []

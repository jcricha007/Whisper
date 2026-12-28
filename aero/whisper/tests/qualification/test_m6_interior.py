"""Conforming refinement, fixed-skin force checks and AGARD diagnostics."""
import os
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
from whisper.qualification import m6_drag as drag, m6_shock as mesh, m6_ports as ports


def test_prism_bisection_preserves_bounds_and_splits_trace():
    triangle = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    x = np.vstack([triangle + [0., 0., z] for z in (0., .1, .4)])
    cells = {13: np.array([[0, 1, 2, 3, 4, 5], [3, 4, 5, 6, 7, 8]])}
    markers = {"WING": {5: np.array([[0, 1, 2]])},
               "SYMMETRY": {9: np.array([[0, 1, 4, 3], [3, 4, 7, 6]])}}
    fine = mesh.split_layers(x, cells, markers, 1)
    np.testing.assert_array_equal(fine[:9], x)
    np.testing.assert_array_equal(cells[13][0], np.arange(6))
    np.testing.assert_array_equal(cells[13][-1, 3:], [6, 7, 8])
    np.testing.assert_array_equal(markers["SYMMETRY"][9][1:], [[3, 4, 10, 9], [9, 10, 7, 6]])
    assert fine[9:, 2] == pytest.approx([.25]*3)
    with pytest.raises(ValueError, match="stack"):
        mesh.split_layers(fine, cells, markers, 0)


def test_ordered_bisection_conforms_across_rotated_common_face():
    pts = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [0., 0., -1.]])
    cells = np.array([[0, 1, 2, 3], [1, 0, 2, 4]])
    edges = np.array([[1, 2], [0, 1], [0, 2]])
    out = mesh.longest_first(cells, edges, len(pts))
    x = np.vstack((pts, pts[edges].mean(axis=1)))
    det = np.linalg.det(x[out[:, 1:]]-x[out[:, :1]])
    assert det.min() > 0 and det.sum() == pytest.approx(2.)
    faces = [tuple(sorted(i for i in tet if x[i, 2] == 0)) for tet in out]
    assert len(set(faces)) == 4 and all(faces.count(f) == 2 for f in faces)
    with pytest.raises(ValueError, match="duplicate"):
        mesh.longest_first(cells, np.vstack((edges, edges[1])), len(pts))


def test_projected_disk_on_linear_surface_and_partial_support():
    points = np.array([[-1., -1., 0.], [1., -1., 0.], [1., 1., 0.], [-1., 1., 0.]])
    field = .3 + 2*points[:, 0] - 4*points[:, 1]
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    data = ports.disk_pressure(points[faces], field[faces], np.zeros(3), radius=.2)
    assert data["mean"] == pytest.approx(.3)
    assert data["minimum"] < .3 < data["maximum"]
    with pytest.raises(ValueError, match="support"):
        ports.disk_pressure(points[faces[:1]], field[faces[:1]], np.zeros(3), radius=.2)


def test_dual_clipping_preserves_orientation_and_area():
    tri = np.array([[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]])
    cp = np.array([-1.])
    x = np.array([1., 0., 0., -.25])
    y = np.array([0., 1., 0., -.25])
    cut = drag.clipped_load(tri, cp, [x, y], 1.)
    assert cut == pytest.approx([0., .125*drag.SIN])
    assert drag.clipped_load(tri[:, ::-1], cp, [x, y], 1.) == pytest.approx(-cut)
    full = drag.clipped_load(tri, cp, [], 1.)
    assert full == pytest.approx(drag.clipped_load(tri, cp, [x], 1.) +
                                 drag.clipped_load(tri, cp, [-x], 1.))


def test_replay_interior():
    path = os.environ.get("WHISPER_M6_INTERIOR_REPLAY")
    if not path:
        pytest.skip("Set WHISPER_M6_INTERIOR_REPLAY to the sealed study directory")
    from whisper.qualification import m6_registration, m6_flux, su2_m6
    root = Path(path)
    data = m6_registration.experiments(root/"inputs"/su2_m6.TAPS, root/"registration-inputs")
    published = list(ports.original_records(root/"agard-scans", data))
    assert published[1]["printed"] == -.182 and published[2]["printed"] == -.181
    sha = m6_flux.digest(root/"observer"/"SU2_CFD.exe")
    for variant, (normal, _) in mesh.TRIALS.items():
        capture = root/("phase-"+variant.removeprefix("cad-")+"-run")
        report = su2_m6.review(capture)
        assert report["variant"] == variant and report["matched"] and not report["qualified"]
        assert report["drag_converged"] and report["preliminary_history_passed"]
        assert not any("distorted" in s.lower() for s in report["warnings"])
        assert len(report["sections"]) == 14 and sum(s["samples"] for s in report["sections"]) == 272
        assert {(s["eta"], s["side"]) for s in report["sections"] if not s["passed"]} == {
            (.90, "upper"), (.99, "upper")}
        assert max(s["rmse"] for s in report["sections"]) < .15
        assert {s["layers"] for s in report["wall"]["prism_stacks"]} == {27 if normal else 21}
        summary, history = m6_flux.audit(capture, root/"flux-replays"/capture.name, sha)
        assert len(history) == 20 and summary["mass_passed"]

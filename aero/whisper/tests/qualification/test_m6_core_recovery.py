"""Isolated inboard or outboard tetrahedral refinement with all wall layers fixed."""
import csv
import json
import os
from pathlib import Path

import numpy as np
import pytest

from whisper.qualification import m6_interior as trial, su2_m6
from whisper.qualification.capture import digest
from whisper.qualification.m6_mixed import read_grid


def local_patch():
    p = np.array([[.585, .235, .030], [.595, .235, .030], [.585, .245, .030],
                  [.585, .235, .025], [.595, .235, .025], [.585, .245, .025],
                  [.588, .238, .040]])
    cells = {10: np.array([[0, 1, 2, 6]]), 13: np.array([[3, 4, 5, 0, 1, 2]])}
    markers = {"WING": {5: np.array([[3, 4, 5]])}, "SYMMETRY": {}, "FARFIELD": {}}
    return p, cells, markers


def test_volume_split_preserves_prism_interface_and_volume():
    parent = local_patch()
    child = trial.refine(*parent)
    points, cells, _ = child
    info = trial.check_interior(parent, child)
    assert info["added_nodes"] == 3
    assert sum(set(row).issuperset({0, 1, 2}) for row in cells[10]) == 1
    coords = points[cells[10]]
    det = np.linalg.det(coords[:, 1:]-coords[:, :1])
    assert (det > 0).all()
    assert det.sum() == pytest.approx(.01**3)


def test_change_inside_protected_wall_rejected():
    parent = local_patch()
    p, cells, markers = trial.refine(*parent)
    with pytest.raises(ValueError, match="Wing boundary"):
        trial.check_interior(parent, (p, cells, {**markers, "WING": {5: markers["WING"][5][:, ::-1]}}))
    with pytest.raises(ValueError, match="Prism connectivity"):
        trial.check_interior(parent, (p, {**cells, 13: cells[13][:, ::-1]}, markers))
    p[-1, 0] += .10
    with pytest.raises(ValueError, match="beyond transition"):
        trial.check_interior(parent, (p, cells, markers))


def test_only_reviewed_parent_allowed(tmp_path):
    wrong = tmp_path/"other.su2"
    wrong.write_bytes(b"wrong parent")
    with pytest.raises(ValueError, match="pinned"):
        trial.interior_grid(wrong, tmp_path/"new.su2")


def test_retained_load_split_and_tap_support():
    root = Path(__file__).resolve().parents[2]/"validation/su2_m6/core-recovery"

    def rows(name):
        with (root/name).open(newline="") as stream:
            return list(csv.DictReader(stream))

    mesh = json.loads((root/"mesh.json").read_bytes())
    assert mesh["parent"] == su2_m6.VARIANTS[trial.CONTROL][0]
    assert mesh["sha256"] == su2_m6.VARIANTS[trial.VARIANT][0]
    before, after = rows("summary.csv")[:2]
    assert before["mesh_sha256"] == mesh["parent"]
    assert after["mesh_sha256"] == mesh["sha256"]
    assert after["rows"] == before["rows"] == "1201"
    assert after["receipt_sha256"] == rows("memory.csv")[0]["receipt_sha256"]
    changes = rows("load-change.csv")
    assert sum(int(row["nodes"]) for row in changes) == mesh["wing_nodes"]
    cd = sum(float(row["pressure_counts"]) for row in changes)/1e4
    assert cd == pytest.approx(float(after["pressure_CD"])-float(before["pressure_CD"]), abs=1e-10)
    cmy = sum(float(row["pressure_cmy"]) for row in changes)
    control, refined = rows("pitch.csv")[:2]
    assert cmy == pytest.approx(float(refined["pressure_cmy"])-float(control["pressure_cmy"]), abs=1e-10)
    shifts = rows("tap-shifts.csv")
    assert sum(int(s["samples"]) for s in shifts) == 272
    assert max(float(s["interior_max"]) for s in shifts) == float(rows("sensitivity.csv")[0]["tap_max_change"])


@pytest.mark.parametrize("tip", [False, True])
def test_pressure_partition_closes_and_rejects_changed_skin(tip):
    from whisper.qualification.m6_drag import COS, SIN
    from whisper.qualification.m6_surface import dual_normals

    points = np.array([[.59, .24, .03], [.35, .24, .03], [.59, .45, .03], [.59, .24, -.01]])
    if tip:
        y = .98 * trial.SEMISPAN
        x = .57735*y + .18*(.810492-.29642*y)
        points = np.array([[x, y, .02], [x+.1, y, .02], [x, .45, .02], [x, y, -.01]])
    faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])
    normals = dual_normals(points, faces)
    cp = np.array([.1, .8, -.6, -.2])
    loads = -normals*cp[:, None]
    drag = loads.sum(axis=0) @ [COS, 0, SIN]
    pitch = np.cross(points-[.25, 0, 0], loads).sum(axis=0)[1]/.64607
    before = (points, faces, np.zeros(4), 1., 0.)
    after = (points, faces, cp, 1., drag)
    rows = list(trial.pressure_change(before, after, pitch, tip=tip))
    if tip:
        assert [r["region"] for r in rows] == ["target", "other_tip", "inboard"]
    assert [r["nodes"] for r in rows] == [1, 2, 1]
    assert rows[0]["peak_abs_cp"] == .1
    assert sum(r["pressure_counts"] for r in rows) == pytest.approx(drag*1e4)
    assert sum(r["pressure_cmy"] for r in rows) == pytest.approx(pitch)
    with pytest.raises(ValueError, match="do not close"):
        list(trial.pressure_change(before, after, pitch+.01))
    with pytest.raises(ValueError, match="identical surfaces"):
        list(trial.pressure_change(before, (points+.001, *after[1:]), pitch))
    with pytest.raises(ValueError, match="identical surfaces"):
        list(trial.pressure_change(before, (points, faces[::-1], *after[2:]), pitch))


@pytest.mark.skipif(not os.getenv("WHISPER_M6_INTERIOR_RUNS"), reason="Two full M6 meshes")
def test_full_serialized_mesh_pair():
    root = Path(os.environ["WHISPER_M6_INTERIOR_RUNS"])
    grids = []
    for name in (trial.CONTROL, trial.VARIANT):
        mesh = root/(name.removeprefix("cad-")+"-run")/su2_m6.MESH
        assert digest(mesh) == su2_m6.VARIANTS[name][0]
        grids.append(read_grid(mesh))
    record = json.loads((Path(__file__).resolve().parents[2]/
                         "validation/su2_m6/core-recovery/mesh.json").read_bytes())
    for key, value in trial.check_interior(*grids).items():
        assert record[key] == value


@pytest.mark.skipif(not os.getenv("WHISPER_M6_SECOND_RUNS"), reason="Full nested meshes")
def test_second_volume_pass_keeps_original_surface_and_every_prism():
    root = Path(os.environ["WHISPER_M6_SECOND_RUNS"])
    record = json.loads((Path(__file__).resolve().parents[2]/
                         "validation/su2_m6/volume-spacing/mesh.json").read_bytes())
    assert record["pass_number"] == 2 and record["threshold_mm"] == 1.5
    def pinned(name):
        mesh = root/(name.removeprefix("cad-")+"-run")/su2_m6.MESH
        assert digest(mesh) == su2_m6.VARIANTS[name][0]
        return read_grid(mesh)
    fine = pinned(trial.FINER)
    for key, value in trial.check_interior(pinned(trial.VARIANT), fine).items():
        assert record[key] == value
    assert trial.check_interior(pinned(trial.CONTROL), fine)["unchanged_prisms"] == 1_845_750


def test_tip_only_bisects_free_edges_and_rejects_changed_wall():
    p, cells, markers = local_patch()
    p += [.175, .98*trial.SEMISPAN-.235, -.011]
    parent = p, cells, markers
    child = trial.refine(*parent, threshold=.00125, tip=True)
    check = trial.check_interior(parent, child, tip=True)
    assert check["added_nodes"] == 3 and check["unchanged_prisms"] == 1
    pts, refined, _ = child
    assert np.all(trial.distance(pts[len(p):], tip=True) <= 0)
    with pytest.raises(ValueError, match="Prism connectivity"):
        trial.check_interior(parent, (pts, {**refined, 13: cells[13][:, ::-1]}, markers), tip=True)
    with pytest.raises(ValueError, match="Wing boundary"):
        trial.check_interior(parent, (pts, refined, {**markers, "WING": {5: np.array([[4, 3, 5]])}}), tip=True)
    pts[0, 2] += 1e-10
    with pytest.raises(ValueError, match="coordinates"):
        trial.check_interior(parent, child, tip=True)


@pytest.mark.skipif(not os.getenv("WHISPER_M6_TIP_CORE_RUNS"), reason="Full outboard mesh pair")
def test_tip_volume_keeps_every_boundary_and_layer():
    root = Path(os.environ["WHISPER_M6_TIP_CORE_RUNS"])
    grids = []
    for name in (trial.TIP, trial.TIP_CORE):
        mesh = root/(name.removeprefix("cad-")+"-run")/su2_m6.MESH
        assert digest(mesh) == su2_m6.VARIANTS[name][0]
        grids.append(read_grid(mesh))
    record = json.loads((Path(__file__).resolve().parents[2]/
                         "validation/su2_m6/tip-core/mesh.json").read_bytes())
    for key, value in trial.check_interior(*grids, tip=True).items():
        assert record[key] == value

"""The local control must not move F vertices, surface patches or outer cells."""
import csv
from itertools import permutations
import json
import os
from pathlib import Path

import numpy as np
import pytest

from whisper.qualification import m6_fixed as fixed, su2_m6
from whisper.qualification.capture import digest
from whisper.qualification.m6_mixed import read_grid


@pytest.mark.parametrize("edge_count", [1, 2, 3])
def test_marked_interface_matches_both_sides_and_preserves_volume(edge_count):
    # Vary the face order on the tet side independently of the prism.
    vertices = np.vstack([np.zeros(3), np.eye(3)])
    edges = np.array([[1, 2], [0, 2], [0, 1]])[:edge_count]
    points = np.vstack([vertices, vertices[edges].mean(axis=1)])
    faces = fixed.split(np.array([[0, 1, 2]]), edges, 4)
    assert len(faces) == 1+edge_count
    for row in permutations(range(4)):
        children = fixed.split(np.array([row]), edges[:, ::-1], 4)
        assert sorted(tuple(sorted(set(cell)-{3})) for cell in children) == sorted(
            tuple(sorted(f)) for f in faces)
        p = points[children]
        volumes = np.linalg.det(p[:, 1:]-p[:, :1])
        reference = np.linalg.det(vertices[list(row[1:])]-vertices[row[0]])
        assert (volumes*reference > 0).all()
        assert volumes.sum() == pytest.approx(reference)


def test_no_outer_connectivity_change_including_crossing_elements():
    p = np.array([[0., .2, .1], [1., .2, .1], [0., .4, .1], [0., .4, .2],
                  [1., .3, .3], [1., .5, .3]])
    cells = {10: np.array([[0, 1, 2, 3]]), 13: np.array([[0, 1, 2, 3, 4, 5]])}
    markers = {"WING": {5: np.array([[0, 1, 2]])}, "FARFIELD": {5: np.array([[3, 4, 5]])},
               "SYMMETRY": {5: np.array([[1, 2, 3]])}}
    parent = p, cells, markers
    child = np.vstack([p, [.5, .2, .1]]), cells, markers
    assert fixed.check_fixed(parent, child)["outer_unchanged"]["tetrahedra"] == 1
    for kind in cells:
        with pytest.raises(ValueError, match="Outer"):
            fixed.check_fixed(parent, (child[0], {**cells, kind: cells[kind][:, ::-1]}, markers))
    for name in markers:
        with pytest.raises(ValueError, match="Outer"):
            fixed.check_fixed(parent, (child[0], cells, {**markers, name: {5: markers[name][5][:, ::-1]}}))
    child[0][0, 0] += 1e-12
    with pytest.raises(ValueError, match="coordinates"):
        fixed.check_fixed(parent, child)


def test_pin_required_before_refining(tmp_path):
    source = tmp_path/"mesh.su2"
    source.write_bytes(b"wrong grid")
    with pytest.raises(ValueError, match="pinned"):
        fixed.fixed_grid(source, tmp_path/"out.su2")
    assert not (tmp_path/"out.su2").exists()


def test_retained_desktop_review_matches_control():
    folder = Path(__file__).resolve().parents[2]/"validation/su2_m6/fixed"
    desktop = json.loads((folder/"desktop.json").read_bytes())
    wing, sphere = desktop["wing"], desktop["sphere"]
    with (folder/"summary.csv").open(newline="") as stream:
        case, = [row for row in csv.DictReader(stream) if row["variant"] == fixed.VARIANT+"-matched"]
    with (folder/"workbench.csv").open(newline="") as stream:
        replay, = [row for row in csv.DictReader(stream) if row["variant"] == fixed.VARIANT]
    assert wing["mesh_sha256"] == case["mesh_sha256"] == su2_m6.VARIANTS[fixed.VARIANT][0]
    assert case["receipt_sha256"] == replay["receipt_sha256"]
    assert int(case["rows"]) == wing["rows"] == 1201
    assert wing["results"]["CD"]["tail_range_counts"] == float(replay["cd_range_counts"])
    assert wing["results"]["CMy"]["mean_change"] == float(replay["cmy_change"])
    for key in ("commit_bytes", "working_set_bytes"):
        assert wing["memory_plan"][key] == int(replay[key])
    assert not wing["native_launch"] and sphere["native_launch"]
    assert sphere["attempt"]["history_sha256"] == sphere["history_sha256"]
    assert sphere["attempt"]["execution"] == "completed" and sphere["status"] == "incomplete"
    assert sphere["layer_warning"] and not wing["layer_warning"]
    assert all(d["equal_mean_pitch_oscillation_detected"] for d in (wing, sphere))


@pytest.mark.skipif(not os.getenv("WHISPER_M6_FIXED_RUNS"), reason="Two full sealed meshes")
def test_retained_outer_connectivity():
    root = Path(os.environ["WHISPER_M6_FIXED_RUNS"])
    grids = []
    for variant, label in ((fixed.CONTROL, "f"), (fixed.VARIANT, "fixed")):
        mesh = root/f"series-{label}-run"/su2_m6.MESH
        assert digest(mesh) == su2_m6.VARIANTS[variant][0]
        grids.append(read_grid(mesh))
    check = fixed.check_fixed(*grids)
    assert check["added_nodes"] == 28728
    assert check["outer_unchanged"] == dict(wing_faces=62481, prisms=1452014, tetrahedra=652555)


@pytest.mark.skipif(not os.getenv("WHISPER_M6_TIP_RUNS"), reason="Two sealed tip control meshes")
def test_tip_pair_keeps_every_element_touching_inner_96_percent():
    root = Path(os.environ["WHISPER_M6_TIP_RUNS"])
    grids = []
    for name in ("interior2", "tip"):
        mesh = root/f"series-{name}-run"/su2_m6.MESH
        assert digest(mesh) == su2_m6.VARIANTS["cad-series-"+name][0]
        grids.append(read_grid(mesh))
    check = fixed.check_fixed(*grids, tip=True)
    assert check["added_nodes"] == 85776
    assert check["inboard_unchanged"] == dict(wing_faces=60915, prisms=1403483, tetrahedra=909338)
    assert .96 < min(check["added_eta"]) < max(check["added_eta"]) <= 1
    assert .12 <= min(check["added_xc"]) < max(check["added_xc"]) <= .245
    with pytest.raises(ValueError, match="Outer"):
        fixed.check_fixed(*grids)

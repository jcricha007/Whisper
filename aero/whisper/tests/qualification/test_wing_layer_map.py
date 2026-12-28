"""Parser and localization checks on manufactured OpenFOAM files."""
import json

import pytest

from test_plate_wing_phase import manufactured_wing  # noqa: F401
from whisper.qualification.capture import seal
from whisper.qualification.wing_fields import mesh_data
from whisper.qualification.wing_layer_map import KIND, _locations, layer_map


def test_global_and_bin_census_stay_distinct(manufactured_wing):
    case, write = manufactured_wing
    layers = [0] + [10] * 98 + [9]
    write("0/nSurfaceLayers", "type fixedValue; value nonuniform List<scalar> 100("
          + " ".join(map(str, layers)) + ");")
    seal(case.parent, KIND)
    report = layer_map(case.parent)
    assert report["native_faces"] == 100 and report["measured_below_target"] == 2
    assert report["regions"][0]["layer_area_fraction"] == pytest.approx(.98)
    assert report["regions"][-1]["layer_area_fraction"] == 0
    assert [(r["face_id"], r["span_zone"]) for r in report["locations"]] == [(0, "root"), (99, "tip")]
    assert report["numerical_qualification"] == "not_assessed"
    json.dumps(report, allow_nan=False)
    (case / "0/nSurfaceLayers").write_text("replacement")
    with pytest.raises(ValueError):
        layer_map(case.parent)


def test_unsupported_face_gets_a_location_and_no_measured_credit(manufactured_wing):
    case, _ = manufactured_wing
    path = case / "constant/polyMesh/faces"
    path.write_text(path.read_text().replace("4(0 1 2 3)", "4(0 2 1 3)"))
    seal(case.parent, KIND)
    report = layer_map(case.parent)
    assert report["unsupported_faces"] == 1 and report["measured_below_target"] == 0
    row, = report["locations"]
    assert row["face_id"] == 0 and row["span_zone"] == "root"
    assert row["measured_area_m2"] is row["layer_count"] is None


@pytest.mark.parametrize("name", ["0/polyMesh/points", "1e-5/polyMesh/faces.gz",
                                  ".5/polyMesh/owner", "-1/polyMesh/neighbour", "40/polyMesh/boundary"])
def test_time_override_never_credits_constant_mesh(manufactured_wing, name):
    case, _ = manufactured_wing
    path = case / name
    path.parent.mkdir(parents=True)
    path.write_text("alternate mesh")
    seal(case.parent, KIND)
    report = layer_map(case.parent)
    assert report["overrides"] == [name]
    assert report["locations"] is report["regions"] is None
    with pytest.raises(ValueError, match="overrides"):
        mesh_data(case)


def test_aft_edge_is_a_search_hint_within_the_same_span_band():
    points = [(x, y, 0) for x in (0, .98, 1) for y in (0, .01)]
    mesh = points, [(0, 2, 3, 1), (2, 4, 5, 3)], [], 2, {"wing": ("wall", 0, 2)}
    wall = {"rows": [{"face_id": i, "layer_count": 1, "area_m2": .1} for i in (0, 1)],
            "geometry_issues": [], "minimum_layers": 10}
    assert [r["aft_edge_candidate"] for r in _locations(mesh, wall)] == [False, True]
    wall["rows"].pop()
    with pytest.raises(ValueError, match="every face"):
        _locations(mesh, wall)

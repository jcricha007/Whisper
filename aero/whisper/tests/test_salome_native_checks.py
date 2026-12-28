"""Synthetic rejection tests for the native acceptance checker, not mesh evidence."""
from copy import deepcopy
import pytest

from salome_native_checks import audit, check_aircraft_boundaries, check_sphere_boundaries


@pytest.fixture
def tetra():
    return dict(nodes={1: [0., 0., 0.], 2: [1., 0., 0.], 3: [0., 1., 0.], 4: [0., 0., 1.]},
                cells={10: [1, 2, 3, 4]},
                faces={20: [1, 2, 3], 21: [1, 2, 4], 22: [1, 3, 4], 23: [2, 3, 4]},
                groups={"aircraft": [20], "farfield": [21, 22, 23]})


def test_round_trip_allows_numbering_and_orientation_changes(tetra):
    other = deepcopy(tetra)
    other["nodes"] = {n+100: p for n, p in other["nodes"].items()}
    for kind in ("cells", "faces"):
        other[kind] = {e+200: [n+100 for n in reversed(ns)] for e, ns in other[kind].items()}
    other["groups"] = {name: [e+200 for e in ids] for name, ids in other["groups"].items()}
    first, second = (audit(data, ("aircraft", "farfield")) for data in (tetra, other))
    assert first == second
    assert first["total_unsigned_cell_volume_m3"] == pytest.approx(1/6)


@pytest.mark.parametrize("case, message", [
    ("nan", "coordinates"), ("missing", "missing node"),
    ("degenerate", "Degenerate"), ("duplicate_cell", "Duplicate tetrahedron"),
    ("quadratic", "four distinct"), ("unused", "unused"),
    ("missing_face", "volume boundary"), ("duplicate_face", "Duplicate boundary"),
    ("overlap", "Overlapping"), ("uncovered", "cover all"),
    ("unknown_face", "Invalid face"), ("empty_group", "Invalid face"),
    ("wrong_name", "group names"),
])
def test_invalid_export_is_rejected(tetra, case, message):
    if case == "nan": tetra["nodes"][1][0] = float("nan")
    elif case == "missing": tetra["cells"][10][0] = 99
    elif case == "degenerate": tetra["nodes"][4] = [0.5, 0.5, 0.]
    elif case == "duplicate_cell": tetra["cells"][11] = [4, 3, 2, 1]
    elif case == "quadratic": tetra["cells"][10].append(1)
    elif case == "unused": tetra["nodes"][5] = [2., 2., 2.]
    elif case == "missing_face": del tetra["faces"][20]
    elif case == "duplicate_face": tetra["faces"][24] = [3, 2, 1]
    elif case == "overlap": tetra["groups"]["farfield"].append(20)
    elif case == "uncovered": tetra["groups"]["farfield"].pop()
    elif case == "unknown_face": tetra["groups"]["farfield"].append(99)
    elif case == "empty_group": tetra["groups"]["aircraft"] = []
    elif case == "wrong_name": tetra["groups"]["wrong"] = tetra["groups"].pop("aircraft")
    with pytest.raises(ValueError, match=message):
        audit(tetra, ("aircraft", "farfield"))


def test_geometry_checks_detect_swapped_markers():
    data = dict(nodes={1: [.1, 0., 0.], 2: [0., .1, 0.], 3: [0., 0., .1],
                       4: [.5, -.5, -.5], 5: [.5, .5, -.5], 6: [.5, .5, .5]},
                faces={1: [1, 2, 3], 2: [4, 5, 6]},
                groups={"aircraft": [1], "farfield": [2]})
    check_sphere_boundaries(data, "aircraft", "farfield")
    data["groups"] = {"aircraft": [2], "farfield": [1]}
    with pytest.raises(ValueError, match="Wall group"):
        check_sphere_boundaries(data, "aircraft", "farfield")


def test_small_valid_cells_in_large_domain_are_not_degenerate(tetra):
    small = deepcopy(tetra)
    tetra["nodes"].update({n+10: [3+x*1e-6 for x in p] for n, p in small["nodes"].items()})
    for kind in ("cells", "faces"):
        tetra[kind].update({e+100: [n+10 for n in ns] for e, ns in small[kind].items()})
    for name, ids in small["groups"].items():
        tetra["groups"][name].extend(e+100 for e in ids)
    report = audit(tetra, ("aircraft", "farfield"))
    assert report["cells"] == 2
    assert report["minimum_unsigned_cell_volume_m3"] == pytest.approx(1e-18/6, rel=1e-6, abs=0)


@pytest.fixture
def aircraft_boundaries():
    data = dict(nodes={1: [.1, 0., 0.], 2: [0., .1, 0.], 3: [0., 0., .1]},
                faces={1: [1, 2, 3]}, groups={"aircraft": [1], "farfield": []})
    for axis in range(3):
        other_axes = [a for a in range(3) if a != axis]
        for plane in (-1., 1.):
            ids = []
            for u, v in ((-.5, -.5), (.5, -.5), (.5, .5)):
                point = [0., 0., 0.]
                point[axis], point[other_axes[0]], point[other_axes[1]] = plane, u, v
                node = len(data["nodes"]) + 1
                data["nodes"][node] = point
                ids.append(node)
            face = len(data["faces"]) + 1
            data["faces"][face] = ids
            data["groups"]["farfield"].append(face)
    return data


@pytest.mark.parametrize("change", [None, "swapped", "missing_plane", "off_plane"])
def test_aircraft_wall_bounds_and_outer_planes(aircraft_boundaries, change):
    data = aircraft_boundaries
    if change == "swapped":
        data["groups"]["aircraft"], data["groups"]["farfield"] = data["groups"]["farfield"], data["groups"]["aircraft"]
    elif change == "missing_plane":
        data["groups"]["farfield"].pop()
    elif change == "off_plane":
        data["nodes"][4][0] = -.8
    if change is None:
        check_aircraft_boundaries(data, "aircraft", "farfield", [-.1, .1]*3, [-1., 1.]*3)
    else:
        with pytest.raises(ValueError):
            check_aircraft_boundaries(data, "aircraft", "farfield", [-.1, .1]*3, [-1., 1.]*3)

"""Trailing-edge geometry and real Gmsh boundary-layer regressions."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from whisper.workbench.cfd_mesh import (MeshSettings, _trailing_edge_contour,
                             generate_mesh, read_airfoil_file)
from whisper.workbench.cfd_study import mesh_at_level
from whisper.workbench.cfd_study_run import mesh_counts


BLUNT = Path(__file__).parent / "fixtures" / "naca2414_blunt.dat"


def sharp_airfoil():
    x = (1 - np.cos(np.linspace(0, np.pi, 31))) / 2
    y = .6 * (.2969 * np.sqrt(x) - .1260*x - .3516*x*x + .2843*x**3 - .1036*x**4)
    return list(zip(x[::-1], y[::-1])) + list(zip(x[1:-1], -y[1:-1]))


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("offset", [0, 19, 30, 60])
def test_blunt_edge_is_preserved_for_rotated_and_reversed_contours(reverse, offset):
    points = list(read_airfoil_file(BLUNT).points_m)
    if reverse:
        points.reverse()
    points = points[offset:] + points[:offset]
    coords, blunt = _trailing_edge_contour(points + [points[0]])
    assert blunt
    assert set(coords) == set(points)
    assert len(coords) == len(points)
    assert coords[0][0] == coords[-1][0] == .3
    assert abs(coords[0][1] - coords[-1][1]) == pytest.approx(.000882)


def test_sharp_edge_and_cambered_blunt_edge_detection():
    points = sharp_airfoil()
    coords, blunt = _trailing_edge_contour(points)
    assert not blunt
    assert coords[0][0] == max(x for x, _ in points)
    points = list(read_airfoil_file(BLUNT).points_m)
    # A cambered airfoil's finite edge need not be exactly perpendicular.
    points[0] = (.30003, points[0][1])
    points[-1] = (.29997, points[-1][1])
    coords, blunt = _trailing_edge_contour(points)
    assert blunt and coords[0] == points[0] and coords[-1] == points[-1]


def checked_generation(monkeypatch, coords, output, settings):
    gmsh = pytest.importorskip("gmsh")
    write = gmsh.write
    checks = {}

    def inspect_mesh(path):
        types, tags, _ = gmsh.model.mesh.getElements(2)
        qualities = gmsh.model.mesh.getElementQualities(np.concatenate(tags), "minSJ")
        assert np.all(np.isfinite(qualities)) and np.min(qualities) > 0
        if settings.boundary_layer_enabled and settings.boundary_layer_quads:
            assert 3 in types  # Linear quadrilaterals in the boundary layer.
        wall = next(tag for dim, tag in gmsh.model.getPhysicalGroups(1)
                    if gmsh.model.getPhysicalName(dim, tag) == settings.airfoil_marker)
        curves = gmsh.model.getEntitiesForPhysicalGroup(1, wall)
        assert len(curves) == 2
        # Every wall endpoint must meet exactly one other wall curve.
        endpoint_counts = {}
        for curve in curves:
            for dim, point in gmsh.model.getBoundary([(1, int(curve))], oriented=False):
                assert dim == 0
                endpoint_counts[point] = endpoint_counts.get(point, 0) + 1
        assert set(endpoint_counts.values()) == {2}
        checks["min_quality"] = float(np.min(qualities))
        write(path)

    monkeypatch.setattr(gmsh, "write", inspect_mesh)
    # Studies generate meshes off the main thread.
    with ThreadPoolExecutor(1) as pool:
        pool.submit(generate_mesh, coords, output, settings=settings, show_gui=False).result(timeout=120)
    assert checks and not gmsh.isInitialized()
    text = output.read_text()
    assert "MARKER_TAG= airfoil" in text and "MARKER_TAG= farfield" in text
    return mesh_counts(output)


def test_naca2414_level_three_boundary_layer_edge_recovery(tmp_path, monkeypatch):
    # Exact 0.3 m contour and settings from the failed October 6 mesh study.
    # Previously raises 'Edge not recovered: ... 444444' within generate(2).
    settings = mesh_at_level(MeshSettings(boundary_layer_enabled=True), 3, 1.5)
    cells, nodes = checked_generation(monkeypatch, read_airfoil_file(BLUNT).points_m,
                                      tmp_path / "level_03.su2", settings)
    assert 500_000 < cells < 2_000_000 and nodes > 100_000


@pytest.mark.parametrize("layers,shape", [(True, "circle"), (True, "rectangle"), (False, "circle")])
def test_sharp_trailing_edge_generates_valid_mesh_with_and_without_layers(tmp_path, monkeypatch, layers, shape):
    settings = replace(MeshSettings(), airfoil_size_fraction=.01,
                       farfield_radius_chords=3, farfield_size_fraction=.5,
                       farfield_shape=shape, upstream_chords=3, downstream_chords=4,
                       top_chords=3, bottom_chords=3,
                       boundary_layer_enabled=layers, boundary_layer_layers=8)
    cells, nodes = checked_generation(monkeypatch, sharp_airfoil(), tmp_path / "mesh.su2", settings)
    assert cells > 100 and nodes > 100

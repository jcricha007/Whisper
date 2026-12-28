"""Finite annulus construction uses real arithmetic; native SMESH remains opt-in."""
from copy import deepcopy
import math
import random
from types import SimpleNamespace

import pytest

from whisper.salome_worker import (closed_ring_nodes, compute_thin_ring_surfaces, mesh_planar_annulus,
                                  triangulate_concentric_annulus, vector_cross,
                                  vector_dot, vector_sub)


def annulus(count=386, phase=math.pi/4, outer_count=None):
    nodes, rings = {}, []
    for radius, size, start in ((.061296, count, 0), (.061306, outer_count or count, phase)):
        base, segments = len(nodes)+1, []
        for i in range(size):
            angle = start + math.tau*i/size
            nodes[base+i] = [1.5, radius*math.cos(angle), radius*math.sin(angle)]
            segments.append([base+i, base+(i+1)%size])
        rings.append(segments)
    return nodes, rings, [1, 0, 0]


@pytest.mark.parametrize("count, other, phase, reverse", [
    (386, 386, math.pi/4, False), (391, 391, math.pi/4, True),
    (392, 392, math.pi/4, False), (386, 401, .000013, False),
    (401, 386, 2.9, True), (386, 386, 0, False),
])
def test_offset_seams_and_distinct_counts_preserve_all_nodes(count, other, phase, reverse):
    nodes, rings, normal = annulus(count, phase, other)
    before = deepcopy(nodes)
    if reverse: normal = [-v for v in normal]
    random.Random(42).shuffle(rings[0])
    rings[1] = [list(reversed(pair)) for pair in reversed(rings[1])]
    triangles, report = triangulate_concentric_annulus(nodes, rings, normal)
    assert nodes == before
    assert len(triangles) == count + other
    assert {n for tri in triangles for n in tri} == set(nodes)
    assert report["radial_width_m"] == pytest.approx(1e-5, abs=1e-12)
    assert report["chord_clearance_m"] > report["classification_tolerance_m"]
    for a, b, c in triangles:
        assert vector_dot(vector_cross(vector_sub(nodes[b], nodes[a]),
                          vector_sub(nodes[c], nodes[a])), normal) > 0


@pytest.mark.parametrize("damage, message", [
    ("zero_width", "width is zero"), ("coarse", "chords overlap"),
    ("nonconcentric", "not concentric"), ("noncircular", "not circular"),
    ("nonplanar", "not coplanar"), ("shared", "share nodes"),
    ("nan", "invalid coordinates"), ("normal", "Invalid CAD face normal"),
])
def test_unsupported_annulus_stops_before_any_element_is_created(damage, message):
    nodes, rings, normal = annulus(32 if damage == "coarse" else 386)
    outer_nodes = sorted({key for pair in rings[1] for key in pair})
    if damage == "zero_width":
        for key in outer_nodes:
            nodes[key][1:] = [v*.061296/.061306 for v in nodes[key][1:]]
    elif damage == "nonconcentric":
        for key in outer_nodes: nodes[key][1] += 1e-6
    elif damage == "noncircular": nodes[outer_nodes[20]][1] += 1e-6
    elif damage == "nonplanar": nodes[outer_nodes[20]][0] += 1e-6
    elif damage == "shared": rings[1] = deepcopy(rings[0])
    elif damage == "nan": nodes[outer_nodes[20]][0] = math.nan
    elif damage == "normal": normal = [0, 0, 0]
    with pytest.raises(ValueError, match=message):
        triangulate_concentric_annulus(nodes, rings, normal)


@pytest.mark.parametrize("segments", [
    [[1, 2], [2, 3]], [[1, 2], [2, 3], [3, 1], [2, 1]],
    [[1, 1]], [[1, 2], [2, 3], [3, 1], [4, 5], [5, 6], [6, 4]],
])
def test_open_duplicate_collapsed_or_disconnected_boundary_is_rejected(segments):
    with pytest.raises(ValueError, match="Annulus boundary"):
        closed_ring_nodes(segments)


@pytest.mark.parametrize("bind_ok", [True, False])
def test_native_binding_uses_existing_nodes_and_original_face(bind_ok):
    nodes, rings, normal = annulus()
    edges = dict(enumerate(rings[0]+rings[1], start=1))
    subs = {1: SimpleNamespace(GetElementsId=lambda: list(range(1, 387))),
            2: SimpleNamespace(GetElementsId=lambda: list(range(387, 773)))}
    created, bound = [], []
    face = object()
    class Mesh:
        def GetElemNodes(self, key): return edges[key]
        def GetNodeXYZ(self, key): return nodes[key]
        def AddFace(self, triangle):
            assert set(triangle) <= set(nodes)
            created.append(triangle)
            return 1000+len(created)
        def SetMeshElementOnShape(self, key, shape):
            assert shape is face
            bound.append(key)
            return bind_ok
    geom = SimpleNamespace(GetNormal=lambda shape: normal, VectorCoordinates=lambda value: value)
    row = dict(ring_edge_ids=[1, 2])
    if not bind_ok:
        with pytest.raises(RuntimeError, match="bind annulus triangle"):
            mesh_planar_annulus(geom, face, Mesh(), row, subs)
    else:
        report = mesh_planar_annulus(geom, face, Mesh(), row, subs)
        assert report["triangles"] == len(created) == len(bound) == 772


def test_surface_stage_activates_manual_face_before_adding_triangles(tmp_path):
    nodes, rings, normal = annulus()
    before = deepcopy(nodes)
    elements = dict(enumerate(rings[0]+rings[1], start=1))
    bound, activated = [], []
    subs = {1: SimpleNamespace(GetElementsId=lambda: list(range(1, 387))),
            2: SimpleNamespace(GetElementsId=lambda: list(range(387, 773)))}
    face = dict(id=81)
    class Mesh:
        def GetSubMesh(self, shape, name):
            return SimpleNamespace(GetElementsId=lambda: bound[:])
        def GetElemNodes(self, key): return elements[key]
        def GetNodeXYZ(self, key): return nodes[key]
        def Compute(self, shape):
            assert not bound
            activated.append(shape)
            return True
        def AddFace(self, triangle):
            assert activated == [face]
            key = 1000+len(bound)
            elements[key] = triangle
            return key
        def SetMeshElementOnShape(self, key, shape):
            assert shape is face
            bound.append(key)
            return True
        def SplitQuadObject(self, *args, **kwargs):
            raise AssertionError("The explicit annulus already contains triangles")
    geom = SimpleNamespace(GetSubShapeID=lambda fluid, shape: shape["id"],
                           GetNormal=lambda shape: normal, VectorCoordinates=lambda value: value)
    plan = dict(faces=[dict(face_id=81, ring_edge_ids=[1, 2], seam_edge_ids=[],
                           surface_algorithm="ConcentricAnnulus_ExistingNodes")])
    receipt, _ = compute_thin_ring_surfaces(geom, object(), [face], Mesh(), plan, subs, tmp_path)
    assert receipt["boundary_mesh_unchanged"] and nodes == before
    assert receipt["faces"][81]["triangles"] == receipt["annuli"][81]["triangles"] == 772

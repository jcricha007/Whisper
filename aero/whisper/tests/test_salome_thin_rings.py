"""Boundary-discretization contracts; numerical acceptance requires SALOME."""
from copy import deepcopy
import json
import math
from types import SimpleNamespace

import pytest

from whisper.salome_worker import (audit_ring_surface, compute_thin_ring_surfaces,
                                  configure_thin_rings, thin_ring_plan)

ALGORITHMS = SimpleNamespace(QUADRANGLE="quad", QUAD_MA_PROJ="medial")


def edge(key, length=0.38, closed=True):
    return dict(id=key, length_m=length, closed=closed)


def band(key, first, second, seam=None):
    edges = [edge(first), edge(second)]
    if seam is not None:
        edges.append(edge(seam, 1e-5, False))
    return dict(id=key, area_m2=3.8e-6, edges=edges)


def test_shared_rings_merge_transitively_and_seam_stays_one_segment():
    # The bridging face arrives last; all three bands must share one count.
    faces = [band(70, 1, 2), band(72, 3, 4, 8), band(71, 2, 3, 9)]
    faces[1]["edges"][1]["length_m"] = .391
    before = deepcopy(faces)
    plan = thin_ring_plan(faces, .001, 5000)
    assert faces == before
    assert plan["ring_groups"] == [[1, 2, 3, 4]]
    assert plan["edge_segments"] == {1: 391, 2: 391, 3: 391, 4: 391, 8: 1, 9: 1}
    assert plan["seam_ids"] == [8, 9]


@pytest.mark.parametrize("change", ["wide", "open_edge", "long_connector", "extra_edge", "zero_area"])
def test_unsupported_or_non_thin_faces_are_not_constrained(change):
    face = band(1, 2, 3, 4)
    if change == "wide": face["area_m2"] = .01
    elif change == "open_edge": face["edges"][0]["closed"] = False
    elif change == "long_connector": face["edges"][-1]["length_m"] = .01
    elif change == "extra_edge": face["edges"].append(edge(5, .00001, False))
    elif change == "zero_area": face["area_m2"] = 0
    assert thin_ring_plan([face], .001, 5000)["edge_segments"] == {}


def test_edge_budget_stops_before_native_compute():
    with pytest.raises(ValueError, match="node budget"):
        thin_ring_plan([band(1, 2, 3)], .001, 100)


@pytest.mark.parametrize("wrong_count", [False, True])
@pytest.mark.parametrize("with_seam", [False, True])
def test_native_boundary_contract_publishes_and_checks_actual_submesh_counts(wrong_count, with_seam):
    face = band(70, 1, 2, 3 if with_seam else None)
    published, defined, computed, mapped, layers = set(), {}, [], [], []
    class Geometry:
        ShapeType = {"EDGE": "edge", "VERTEX": "vertex"}
        def ExtractShapes(self, shape, kind, sort):
            return shape["edges"] if kind == "edge" else [0] if shape["closed"] else [0, 1]
        def GetSubShapeID(self, fluid, shape): return shape["id"]
        def KindOfShape(self, face): return ["PLANAR"]
        def BasicProperties(self, shape): return (shape.get("length_m", 0), shape.get("area_m2", 0), 0)
        def addToStudyInFather(self, fluid, shape, name): published.add(shape["id"])
    class Mesh:
        def UseExistingFaces(self, geom):
            assert not computed
            mapped.append((geom["id"], "existing"))
        def Quadrangle(self, algo, geom):
            assert not computed
            mapped.append((geom["id"], algo))
            return SimpleNamespace(NumberOfLayers=lambda n: layers.append(n))
        def Segment(self, geom):
            key = geom["id"]
            assert key in published
            return SimpleNamespace(NumberOfSegments=lambda n: defined.update({key: n}))
        def GetSubMesh(self, geom, name):
            return SimpleNamespace(GetElementsId=lambda: list(range(defined[geom["id"]] + int(wrong_count))))
        def Compute(self, geom):
            assert len(defined) == len(face["edges"]), "Define every constraint before computing"
            assert mapped == [(70, "quad" if with_seam else "existing")]
            assert layers == []
            computed.append(geom["id"])
            return True
    def local_size(shape, size):
        assert size == pytest.approx(.001) and shape["id"] in published
    params = SimpleNamespace(SetLocalSizeOnShape=local_size)
    if wrong_count:
        with pytest.raises(RuntimeError, match="requested 380, got 381"):
            configure_thin_rings(Geometry(), object(), [face], Mesh(), params, .001, 1000, ALGORITHMS)
    else:
        plan, submeshes = configure_thin_rings(Geometry(), object(), [face], Mesh(), params, .001, 1000, ALGORITHMS)
        expected = {1: 380, 2: 380, 3: 1} if with_seam else {1: 380, 2: 380}
        assert computed == list(expected)
        assert plan["computed_edge_segments"] == expected
        assert set(submeshes) == set(expected)


def triangular_band(cylinder=False):
    count = 8
    nodes, triangles, boundary = {}, {}, []
    for ring in range(2):
        for i in range(count):
            angle = 2 * math.pi * i / count
            radius = 1 if cylinder else 1 + ring * 1e-5
            nodes[1 + i + ring*count] = [radius*math.cos(angle), radius*math.sin(angle),
                                       ring*1e-5 if cylinder else 0]
            boundary.append([1+i+ring*count, 1+(i+1)%count+ring*count])
    for i in range(count):
        a, b = 1+i, 1+(i+1)%count
        triangles[100+2*i] = [a, b, b+count]
        triangles[101+2*i] = [a, b+count, a+count]
    return dict(nodes=nodes, elements=triangles), boundary, [[1, 9]] if cylinder else []


@pytest.mark.parametrize("cylinder", [False, True])
def test_finite_annulus_and_periodic_band_are_valid(cylinder):
    data, boundary, seam = triangular_band(cylinder)
    before = deepcopy(data)
    report = audit_ring_surface(data, boundary, seam)
    assert report["triangles"] == 16 and report["minimum_triangle_area_m2"] > 0
    assert report["boundary_segments"] == 16 and data == before


@pytest.mark.parametrize("damage, message", [
    ("duplicate", "duplicate"), ("missing", "open edge"),
    ("collapsed", "zero-area"), ("quad", "non-triangle"),
    ("nonmanifold", "multiply used"), ("seam", "periodic seam"),
    ("nan", "invalid coordinates"),
])
def test_band_audit_rejects_invalid_surface(damage, message):
    data, boundary, seam = triangular_band(True)
    if damage == "duplicate": data["elements"][999] = [10, 2, 1]
    elif damage == "missing": del data["elements"][100]
    elif damage == "collapsed": data["nodes"][10] = data["nodes"][2][:]
    elif damage == "quad": data["elements"][100].append(9)
    elif damage == "nonmanifold":
        data["nodes"][17] = [0, 0, 1]
        data["elements"][999] = [1, 10, 17]
    elif damage == "seam": seam = [[1, 2]]
    elif damage == "nan": data["nodes"][1][0] = float("nan")
    with pytest.raises(ValueError, match=message):
        audit_ring_surface(data, boundary, seam)


@pytest.mark.parametrize("failure", [None, "compute", "split", "moved_boundary"])
def test_surface_stage_preserves_boundary_and_retains_failure_receipt(tmp_path, failure):
    data, boundary, seam = triangular_band(True)
    edges = {i+1: pair for i, pair in enumerate(boundary + seam)}
    edge_ids = {1: list(range(1, 9)), 2: list(range(9, 17)), 3: [17]}
    subs = {key: SimpleNamespace(GetElementsId=lambda ids=ids: ids) for key, ids in edge_ids.items()}
    events = []
    face = dict(id=70)
    plan = dict(faces=[dict(face_id=70, ring_edge_ids=[1, 2], seam_edge_ids=[3],
                           surface_algorithm="Quadrangle_2D")])
    class Mesh:
        def GetSubMesh(self, geom, name):
            assert geom is face
            return SimpleNamespace(GetElementsId=lambda: list(data["elements"]))
        def GetElemNodes(self, key): return edges[key] if key in edges else data["elements"][key]
        def GetNodeXYZ(self, key): return data["nodes"][key]
        def Compute(self, shape):
            events.append("compute")
            if failure == "moved_boundary": data["nodes"][1][0] += 1e-9
            return failure != "compute"
        def GetComputeErrors(self): return ["native mesher failure"]
        def SplitQuadObject(self, submesh, Diag13):
            assert events == ["compute"] and Diag13 is True
            events.append("split")
            return failure != "split"
    geom = SimpleNamespace(GetSubShapeID=lambda fluid, shape: shape["id"])
    if failure:
        with pytest.raises((ValueError, RuntimeError)):
            compute_thin_ring_surfaces(geom, object(), [face], Mesh(), plan, subs, tmp_path)
    else:
        receipt, surfaces = compute_thin_ring_surfaces(geom, object(), [face], Mesh(), plan, subs, tmp_path)
        assert receipt["boundary_mesh_unchanged"] and receipt["faces"][70]["triangles"] == 16
        assert set(surfaces) == {70}
    saved = json.loads((tmp_path / "surface-discretization.json").read_text())
    assert saved["status"] == ("failed" if failure else "surface_checked")
    assert saved["active_face_id"] == 70
    if failure: assert saved["error"]

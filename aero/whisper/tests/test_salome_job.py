"""Adapter/receipt checks. No synthetic result is presented as native evidence."""
from dataclasses import replace
import json
from pathlib import Path
import shutil

import pytest

from whisper.salome_job import SalomeSettings, file_hash, inspect_job, prepare_job, validate_settings
from whisper import salome_worker


@pytest.fixture
def job(tmp_path):
    source = tmp_path / "Engineer's aircraft.step"
    source.write_text("ISO-10303-21;\nHEADER;\nENDSEC;\nEND-ISO-10303-21;\n")
    return prepare_job(source, tmp_path / "portable job")


def test_capture_is_portable_and_does_not_import_salome(job, tmp_path):
    assert inspect_job(job)["status"] == "prepared"
    moved = tmp_path / "moved job"
    shutil.move(str(job), moved)
    assert inspect_job(moved)["status"] == "prepared"
    compile((moved / "mesh_job.py").read_text(encoding="utf-8"), "mesh_job.py", "exec")
    assert "salome shell -- python mesh_job.py" in (moved / "README.txt").read_text()


@pytest.mark.parametrize("changes", [dict(body_size_mm=float("nan")), dict(minimum_size_mm=-1),
    dict(growth_rate=2), dict(body_size_mm=1000), dict(wall_marker="bad name"),
    dict(wall_marker="farfield"), dict(max_nodes=True), dict(max_cells=0),
    dict(chordal_error_mm=-1), dict(chordal_error_mm=float("nan")),
    dict(chordal_error_mm=float("inf")), dict(chordal_error_mm=True),
    dict(chordal_error_mm="0.002"), dict(thin_ring_size_mm=-1),
    dict(thin_ring_size_mm=True), dict(thin_ring_size_mm=float("nan")),
    dict(thin_ring_size_mm=0.001), dict(thin_ring_size_mm=31)])
def test_invalid_settings_rejected(changes):
    with pytest.raises(ValueError):
        validate_settings(replace(SalomeSettings(), **changes))


def test_existing_folder_and_pointer_are_rejected(job, tmp_path):
    with pytest.raises(FileExistsError):
        prepare_job(job / "geometry.step", job)
    pointer = tmp_path / "pointer.step"
    pointer.write_text("version https://git-lfs.github.com/spec/v1\n")
    with pytest.raises(ValueError, match="pointer"):
        prepare_job(pointer, tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()


@pytest.mark.parametrize("name", ["geometry.step", "mesh_job.py", "request.json"])
def test_changed_capture_rejected(job, name):
    with (job / name).open("a", encoding="utf-8") as stream:
        stream.write(" ")
    with pytest.raises(ValueError, match="changed"):
        inspect_job(job)


def synthetic_exports(root, request):
    for name in ("mesh.med", "mesh.unv"):
        (root / name).write_bytes(b"synthetic adapter test, not a native mesh")
    return dict(status="completed", nodes=4, cells=1, coordinate_units="m",
                boundary_faces={"aircraft": 2, "farfield": 2},
                files={name: file_hash(root / name) for name in ("mesh.med", "mesh.unv")})


def test_replay_receipt_and_changed_mesh_are_detected(job, monkeypatch):
    monkeypatch.setattr(salome_worker, "build_mesh", synthetic_exports)
    assert salome_worker.main(job) == 0
    result = inspect_job(job)
    assert result["status"] == "exports_verified"
    assert result["eligible_for_run"] is False and result["qualification"] == "not_assessed"
    before = (job / "result.json").read_bytes()
    with pytest.raises(FileExistsError):
        salome_worker.main(job)
    assert (job / "result.json").read_bytes() == before
    (job / "mesh.med").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        inspect_job(job)


def test_worker_failure_retains_log_and_inspection_never_launches(job, monkeypatch):
    def fail(*args):
        raise RuntimeError("NETGEN unavailable")
    monkeypatch.setattr(salome_worker, "build_mesh", fail)
    assert salome_worker.main(job) == 1
    assert "NETGEN unavailable" in (job / "mesher.log").read_text()
    assert inspect_job(job) == dict(status="failed", reason="NETGEN unavailable", eligible_for_run=False)


@pytest.mark.parametrize("change", [dict(job_id="stale"), dict(coordinate_units="mm"),
    dict(nodes=0), dict(cells=99_000_000), dict(boundary_faces={"aircraft": 0, "farfield": 1}),
    dict(files={"../mesh.unv": "bad"})])
def test_invalid_result_is_rejected(job, monkeypatch, change):
    monkeypatch.setattr(salome_worker, "build_mesh", synthetic_exports)
    salome_worker.main(job)
    result = json.loads((job / "result.json").read_text())
    result.update(change)
    (job / "result.json").write_text(json.dumps(result))
    with pytest.raises(ValueError):
        inspect_job(job)


def test_captured_source_change_fails_before_native_import(job, monkeypatch):
    called = []
    monkeypatch.setattr(salome_worker, "build_mesh", lambda *args: called.append(True))
    (job / "geometry.step").write_text("changed")
    assert salome_worker.main(job) == 1
    assert not called


@pytest.mark.parametrize("wall_face_count", [1, 3])
@pytest.mark.parametrize("sizing", ["default", "chordal", "legacy"])
def test_native_api_contract_keeps_main_solids_and_converts_mm(job, monkeypatch, wall_face_count, sizing):
    """An API double checks adapter arguments, not numerical meshing quality."""
    import sys
    from types import SimpleNamespace
    if sizing == "chordal":
        job = prepare_job(job / "geometry.step", job.with_name("curvature job"),
                          SalomeSettings(minimum_size_mm=0.001, chordal_error_mm=0.002))
    elif sizing == "legacy":
        request = json.loads((job / "request.json").read_text())
        del request["settings"]["chordal_error_mm"]
        del request["settings"]["thin_ring_size_mm"]
        (job / "request.json").write_text(json.dumps(request), encoding="utf-8")
        manifest = json.loads((job / "manifest.json").read_text())
        manifest["files"]["request.json"] = file_hash(job / "request.json")
        (job / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    class Shape:
        def __init__(self, kind, bounds):
            self.kind, self.bounds = kind, bounds
        def GetShapeType(self):
            return self.kind
    body = Shape("solid", (0, 1, -0.5, 0.5, 0, 0.2))
    fluid = Shape("solid", (-3, 7, -3.5, 3.5, -3, 3.2))
    wall_faces = [Shape("face", body.bounds) for _ in range(wall_face_count)]
    published = {}
    calls = {}
    class Geometry:
        ShapeType = {"SOLID": "solid", "FACE": "face"}
        def ImportSTEP(self, path, ignore_units):
            assert ignore_units is False
            return [body]
        def BoundingBox(self, shape): return shape.bounds
        def MakeBox(self, *args):
            calls["box"] = args
            return "outer"
        def MakeCutList(self, outer, solids, check):
            assert outer == "outer" and solids == [body] and check is True
            return fluid
        def ExtractShapes(self, shape, kind, sorted):
            if kind == "solid": return []  # SALOME excludes the main shape.
            faces = []
            for axis in range(3):
                for plane in fluid.bounds[2*axis:2*axis+2]:
                    bounds = list(fluid.bounds)
                    bounds[2*axis:2*axis+2] = [plane, plane]
                    faces.append(Shape("face", bounds))
            return faces + wall_faces
        def addToStudy(self, shape, name):
            published[id(shape)] = name
        def addToStudyInFather(self, father, shape, name):
            assert id(father) in published, "Parent must be published first"
            published[id(shape)] = name
        def CreateGroup(self, *args): return []
        def UnionIDs(self, group, ids): group.extend(ids)
        def GetSubShapeID(self, *args): return 1
    class Parameters:
        def SetMaxSize(self, value): calls["max"] = value
        def SetMinSize(self, value): calls["min"] = value
        def SetSecondOrder(self, value): assert value == 0
        def SetOptimize(self, value): assert value == 1
        def SetFineness(self, value): assert value == 5
        def SetGrowthRate(self, value): calls["growth"] = value
        def SetUseSurfaceCurvature(self, value): calls["curvature"] = value
        def SetChordalError(self, value): calls["chordal"] = value
        def SetChordalErrorEnabled(self, value): calls["chordal_enabled"] = value
        def SetLocalSizeOnShape(self, shape, value):
            assert id(shape) in published, "Local-size shape must be published in study"
            calls.setdefault("wall_sizes", []).append((shape, value))
    class Mesh:
        def Tetrahedron(self, algorithm):
            assert algorithm == "NETGEN_1D2D3D"
            return SimpleNamespace(Parameters=lambda: Parameters())
        def GroupOnGeom(self, group, name, kind):
            assert kind == "FACE"
            assert id(group) in published
            return SimpleNamespace(Size=lambda: len(group))
        def Compute(self): return True
        def NbNodes(self): return 20
        def NbVolumes(self): return 30
        def NbTetras(self): return 30
        def ExportMED(self, path, auto_groups, overwrite):
            assert auto_groups == 0 and overwrite == 0
            Path(path).write_bytes(b"MED API double")
        def ExportUNV(self, path): Path(path).write_bytes(b"UNV API double")
    monkeypatch.setitem(sys.modules, "salome", SimpleNamespace(salome_init_without_session=lambda: None))
    monkeypatch.setitem(sys.modules, "GEOM", SimpleNamespace(SOLID="solid"))
    monkeypatch.setitem(sys.modules, "SMESH", SimpleNamespace(FACE="FACE"))
    monkeypatch.setitem(sys.modules, "salome.geom", SimpleNamespace(geomBuilder=SimpleNamespace(New=Geometry)))
    monkeypatch.setitem(sys.modules, "salome.smesh", SimpleNamespace(smeshBuilder=SimpleNamespace(
        New=lambda: SimpleNamespace(Mesh=lambda *args: Mesh()), NETGEN_1D2D3D="NETGEN_1D2D3D")))
    assert salome_worker.main(job) == 0, (job / "mesher.log").read_text()
    assert calls["box"] == pytest.approx((-3, -3.5, -3, 7, 3.5, 3.2))
    assert (calls["max"], calls["min"]) == pytest.approx((0.6, 0.000001 if sizing == "chordal" else 0.0001))
    if sizing == "chordal":
        assert calls["curvature"] is True and calls["chordal_enabled"] is True
        assert calls["chordal"] == pytest.approx(0.000002)
        assert "NETGEN chordal error: 0.002 mm" in (job / "mesher.log").read_text()
    else:
        assert "chordal" not in calls and "curvature" not in calls and "chordal_enabled" not in calls
    assert [shape for shape, _ in calls["wall_sizes"]] == wall_faces
    assert [size for _, size in calls["wall_sizes"]] == pytest.approx([0.03] * wall_face_count)
    assert len({published[id(face)] for face in wall_faces}) == wall_face_count
    assert inspect_job(job)["boundary_faces"] == {"aircraft": wall_face_count, "farfield": 6}


@pytest.mark.skipif(__import__('importlib').util.find_spec('salome') is None,
                    reason="Requires SALOME GEOM, SMESH and NETGEN runtime")
def test_native_salome_external_sphere(tmp_path):
    """Real opt-in acceptance: run this test with SALOME's configured Python."""
    import salome
    salome.salome_init_without_session()
    from salome.geom import geomBuilder
    from salome.smesh import smeshBuilder
    import SMESH
    from salome_native_checks import audit, check_sphere_boundaries, snapshot
    geom = geomBuilder.New()
    source = tmp_path / "sphere.step"
    geom.ExportSTEP(geom.MakeSphereR(0.1), str(source))
    settings = SalomeSettings(body_size_mm=40, farfield_size_mm=300, minimum_size_mm=5,
                              upstream_lengths=2, downstream_lengths=2, lateral_lengths=2, vertical_lengths=2)
    job = prepare_job(source, tmp_path / "native", settings)
    assert salome_worker.main(job) == 0, (job / "mesher.log").read_text()
    result = inspect_job(job)
    assert result["status"] == "exports_verified" and result["cells"] > 0
    assert result["reference_length_m"] == pytest.approx(0.2, abs=1e-5)
    assert result["eligible_for_run"] is False
    builder = smeshBuilder.New()
    imported, status = builder.CreateMeshesFromMED(str(job / "mesh.med"))
    assert status == SMESH.DRS_OK, f"MED import status: {status}"
    assert len(imported) == 1
    meshes = {"MED": imported[0], "UNV": builder.CreateMeshesFromUNV(str(job / "mesh.unv"))}
    reports = {}
    for name, mesh in meshes.items():
        data = snapshot(mesh, SMESH)
        report = audit(data, (settings.wall_marker, settings.farfield_marker))
        check_sphere_boundaries(data, settings.wall_marker, settings.farfield_marker)
        assert report["nodes"] == result["nodes"]
        assert report["cells"] == result["cells"]
        assert report["boundary_faces"] == result["boundary_faces"]
        assert report["bounds_m"] == pytest.approx([-.5, .5, -.5, .5, -.5, .5], abs=1e-6)
        reports[name] = report
    assert reports["MED"]["coordinate_connectivity_sha256"] == reports["UNV"]["coordinate_connectivity_sha256"]
    (job / "roundtrip.json").write_text(json.dumps(dict(
        status="native_sphere_roundtrip_pass", reader="SALOME SMESH",
        qualification="not_assessed", eligible_for_run=False, reports=reports,
    ), indent=2), encoding="utf-8")
    print(f"NATIVE SPHERE PASS: {result['nodes']} nodes, {result['cells']} tetrahedra; "
          f"MED/UNV boundaries and connectivity verified. Results: {job}")

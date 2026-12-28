"""Opt-in native acceptance of the pinned Vulcan CFD STEP, not solver qualification."""
import importlib.util
import json
from pathlib import Path

import pytest

from whisper.airframe_sample import sample_preview, validate_sample_step
from whisper.salome_job import SalomeSettings, inspect_job, prepare_job
from whisper import salome_worker
from salome_native_checks import audit, check_aircraft_boundaries, snapshot


@pytest.mark.skipif(importlib.util.find_spec("salome") is None,
                    reason="Requires SALOME GEOM, SMESH and NETGEN runtime")
def test_native_salome_vulcan(tmp_path):
    preview = sample_preview()
    source = validate_sample_step(Path(__file__).resolve().parents[3] / preview["step_path"])
    reference = json.loads(Path(str(source) + ".validation.json").read_text(encoding="utf-8"))
    assert reference["status"] == "passed" and reference["units"] == "mm"
    assert reference["sha256"] == preview["step_sha256"]
    assert reference["solid_count"] == 1

    import salome
    salome.salome_init_without_session()
    import GEOM
    import SMESH
    from salome.geom import geomBuilder
    from salome.smesh import smeshBuilder
    geom = geomBuilder.New()
    imported = geom.ImportSTEP(str(source), False)
    body = imported[0] if isinstance(imported, (list, tuple)) else imported
    solids = ([body] if body.GetShapeType() == GEOM.SOLID else
              geom.ExtractShapes(body, geom.ShapeType["SOLID"], True))
    assert len(solids) == 1, "Expected the connected Vulcan CFD solid"
    volume_m3 = geom.BasicProperties(body)[2]
    assert volume_m3 == pytest.approx(reference["readback_volume_mm3"] * 1e-9, rel=1e-5, abs=1e-10)
    bounds = geom.BoundingBox(body)
    # Use mapped periodic bands and explicit, checked planar annulus triangles
    # on existing nodes before NETGEN computes the volume.
    # Preserve the finite outlet rim and all captured CAD bytes.
    settings = SalomeSettings(body_size_mm=10, farfield_size_mm=300, minimum_size_mm=0.1,
                              thin_ring_size_mm=1.0,
                              upstream_lengths=2, downstream_lengths=3, lateral_lengths=2,
                              vertical_lengths=2)
    print(f"Vulcan STEP verified; imported solid volume: {volume_m3:.12g} m^3", flush=True)
    print("Trial profile: mapped ring surfaces, matched 1 mm edges and explicit short seams; "
          "10 mm wall, 300 mm farfield, 0.1 mm minimum; CAD unchanged", flush=True)
    print(f"Post-compute limits: {settings.max_nodes:,} nodes; {settings.max_cells:,} cells "
          "(standard SALOME job limits; no sizing change)", flush=True)
    job = prepare_job(source, tmp_path / "native", settings)
    exit_code = salome_worker.main(job)
    surface_path = job / "surface-discretization.json"
    surface_log = "\nSurface-stage receipt:\n" + surface_path.read_text() if surface_path.exists() else ""
    assert exit_code == 0, (job / "mesher.log").read_text() + surface_log
    result = inspect_job(job)
    measured = json.loads((job / "mesh-counts.json").read_text())
    assert measured["status"] == "count_limits_passed"
    assert (measured["nodes"], measured["cells"]) == (result["nodes"], result["cells"])
    assert result["status"] == "exports_verified" and result["cells"] > 0
    assert result["body_bounds_m"] == pytest.approx(bounds, abs=1e-6)
    assert result["eligible_for_run"] is False
    refinement = result["thin_ring_refinement"]
    assert refinement["faces"] and refinement["seam_ids"], "Expected Vulcan ring/seam constraints"
    assert refinement["computed_edge_segments"] == refinement["edge_segments"]
    surfaces = result["thin_ring_surfaces"]
    assert surfaces["status"] == "surface_checked"
    assert surfaces["boundary_mesh_unchanged"] and surfaces["preserved_after_volume_compute"]
    assert len(surfaces["faces"]) == len(refinement["faces"])
    assert all(face["minimum_triangle_area_m2"] > 0 for face in surfaces["faces"].values())
    assert len(surfaces["annuli"]) == 1, "Expected the original finite planar outlet ring"
    annulus = next(iter(surfaces["annuli"].values()))
    assert annulus["radial_width_m"] == pytest.approx(1e-5, abs=1e-9)
    assert annulus["chord_clearance_m"] > annulus["classification_tolerance_m"]
    print("Reading MED/UNV back to check topology and named boundaries", flush=True)
    builder = smeshBuilder.New()
    imported, status = builder.CreateMeshesFromMED(str(job / "mesh.med"))
    assert status == SMESH.DRS_OK, f"MED import status: {status}"
    assert len(imported) == 1
    reports = {}
    # Read one format at a time to avoid retaining two Python mesh snapshots.
    for name in ("MED", "UNV"):
        mesh = imported[0] if name == "MED" else builder.CreateMeshesFromUNV(str(job / "mesh.unv"))
        data = snapshot(mesh, SMESH)
        report = audit(data, (settings.wall_marker, settings.farfield_marker))
        check_aircraft_boundaries(data, settings.wall_marker, settings.farfield_marker,
                                  result["body_bounds_m"], result["domain_bounds_m"])
        assert report["nodes"] == result["nodes"] and report["cells"] == result["cells"]
        assert report["boundary_faces"] == result["boundary_faces"]
        assert report["bounds_m"] == pytest.approx(result["domain_bounds_m"], abs=1e-6)
        reports[name] = report
        del data
    assert reports["MED"]["coordinate_connectivity_sha256"] == reports["UNV"]["coordinate_connectivity_sha256"]
    (job / "roundtrip.json").write_text(json.dumps(dict(
        status="native_vulcan_roundtrip_pass", reader="SALOME SMESH",
        source_sha256=preview["step_sha256"], imported_body_volume_m3=volume_m3,
        boundary_check="wall bounds and six farfield planes",
        qualification="not_assessed", eligible_for_run=False, reports=reports,
    ), indent=2), encoding="utf-8")
    print(f"NATIVE VULCAN PASS: {result['nodes']} nodes, {result['cells']} tetrahedra; "
          f"MED/UNV boundaries and connectivity verified. Results: {job}")

"""Inspect the CAD faces of a captured failed SALOME job without remeshing or repair."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import traceback


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_capture(directory):
    root = Path(directory)
    request = json.loads((root / "request.json").read_text(encoding="utf-8"))
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    result = json.loads((root / "result.json").read_text(encoding="utf-8"))
    if manifest.get("job_id") != request.get("job_id") or set(manifest.get("files", {})) != {
        "geometry.step", "mesh_job.py", "request.json"
    }:
        raise ValueError("Captured job identity is invalid")
    for name, checksum in manifest["files"].items():
        if digest(root / name) != checksum:
            raise ValueError(f"Captured file changed: {name}")
    if (result.get("job_id") != request["job_id"] or
            result.get("request_sha256") != digest(root / "request.json")):
        raise ValueError("Result does not belong to the captured request")
    if result.get("status") != "failed":
        raise ValueError("This diagnostic expects a failed meshing job")
    return request, result


def geometry_report(root, request, result, save):
    import salome
    salome.salome_init_without_session()
    import GEOM
    from salome.geom import geomBuilder
    geom = geomBuilder.New()
    settings = request["settings"]
    failed_ids = sorted({int(value) for value in re.findall(r"subShapeID=(\d+)", result["reason"])})
    if not failed_ids:
        raise ValueError("Saved failure has no subshape IDs to inspect")
    report = dict(status="in_progress", job_id=request["job_id"],
                  source_sha256=digest(root / "geometry.step"),
                  request_sha256=digest(root / "request.json"), settings=settings,
                  failed_subshape_ids=failed_ids, saved_failure=result["reason"],
                  coordinate_units="m", qualification="not_assessed")
    save(report)
    print("Rebuilding the captured geometry; no meshing or CAD repair", flush=True)
    imported = geom.ImportSTEP(str(root / "geometry.step"), False)
    body = imported[0] if isinstance(imported, (list, tuple)) else imported
    solids = ([body] if body.GetShapeType() == GEOM.SOLID else
              geom.ExtractShapes(body, geom.ShapeType["SOLID"], True))
    box = geom.BoundingBox(body)
    length = max(box[1]-box[0], box[3]-box[2], box[5]-box[4])
    bounds = (box[0]-settings["upstream_lengths"]*length,
              box[1]+settings["downstream_lengths"]*length,
              box[2]-settings["lateral_lengths"]*length,
              box[3]+settings["lateral_lengths"]*length,
              box[4]-settings["vertical_lengths"]*length,
              box[5]+settings["vertical_lengths"]*length)
    outer = geom.MakeBox(bounds[0], bounds[2], bounds[4], bounds[1], bounds[3], bounds[5])
    fluid = geom.MakeCutList(outer, solids, True)
    report.update(body_bounds_m=list(box), domain_bounds_m=list(bounds),
                  body_volume_m3=geom.BasicProperties(body)[2])
    save(report)
    for name, shape in (("body", body), ("fluid", fluid)):
        print(f"Checking {name} topology, geometry and self-intersections", flush=True)
        valid, description = geom.CheckShape(shape, True, 1)
        report[name + "_validity"] = dict(valid=bool(valid), description=str(description))
        save(report)
        report[name + "_self_intersection_free"] = bool(geom.CheckSelfIntersections(shape))
        save(report)

    faces = geom.ExtractShapes(fluid, geom.ShapeType["FACE"], True)
    tolerance = max(1e-7, length*1e-7)
    inventory, failed, wall_index = [], [], 0
    for face in faces:
        fb = geom.BoundingBox(face)
        is_outer = any(abs(fb[2*a]-plane) <= tolerance and abs(fb[2*a+1]-plane) <= tolerance
                       for a in range(3) for plane in bounds[2*a:2*a+2])
        if not is_outer:
            wall_index += 1
        subshape_id = geom.GetSubShapeID(fluid, face)
        perimeter, area, _ = geom.BasicProperties(face)
        entry = dict(subshape_id=subshape_id, marker="farfield" if is_outer else "aircraft",
                     wall_index=None if is_outer else wall_index, bounds_m=list(fb),
                     area_m2=area, perimeter_m=perimeter,
                     area_perimeter_width_estimate_m=2*area/perimeter if perimeter > 0 else None)
        inventory.append(entry)
        if subshape_id in failed_ids:
            valid, description = geom.CheckShape(face, True, 1)
            details = dict(entry, valid=bool(valid), validity_description=str(description),
                           kind=str(geom.KindOfShape(face)[0]), edges=[])
            for edge in geom.ExtractShapes(face, geom.ShapeType["EDGE"], True):
                details["edges"].append(dict(subshape_id=geom.GetSubShapeID(fluid, edge),
                                              length_m=geom.BasicProperties(edge)[0],
                                              bounds_m=list(geom.BoundingBox(edge))))
            failed.append(details)
    report.update(status="diagnostic_complete", faces=inventory, failed_faces=failed,
                  unmatched_failure_ids=sorted(set(failed_ids)-{f["subshape_id"] for f in failed}))
    save(report)
    print(json.dumps({key: report[key] for key in (
        "body_validity", "fluid_validity", "body_self_intersection_free",
        "fluid_self_intersection_free", "failed_faces", "unmatched_failure_ids")}, indent=2), flush=True)
    print("DIAGNOSTIC COMPLETE: geometry inspected; mesh acceptance remains failed.", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("output", type=Path, help="New output directory; existing folders are refused")
    args = parser.parse_args()
    request, result = load_capture(args.job)
    args.output.mkdir(exist_ok=False)
    def save(report):
        (args.output / "geometry-diagnostics.json").write_text(
            json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    try:
        geometry_report(args.job, request, result, save)
    except Exception:
        (args.output / "diagnostic-error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    print("Diagnostic report:", args.output / "geometry-diagnostics.json", flush=True)


if __name__ == "__main__":
    main()

"""Read-only OCP check of the pinned Vulcan annulus; not SALOME acceptance.

Requires CadQuery/OCP in the invoking Python. Does not export or alter CAD.
Usage: python check_salome_annulus_cad.py aircraft_cfd.step report.json
"""
import argparse
import hashlib
import json
from pathlib import Path
import runpy


def check(source):
    import cadquery as cq
    import OCP
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.GCPnts import GCPnts_UniformAbscissa
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    expected = "1219d169b0fa1e384f1a231692b60c99073a0d55bf17ae4d5cba7ee5c0c347cf"
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    if before != expected:
        raise ValueError("This check requires the pinned Vulcan Rev 001 STEP")
    worker = runpy.run_path(str(Path(__file__).resolve().parents[1] / "src/whisper/salome_worker.py"))
    body = cq.importers.importStep(str(source)).val()
    if not body.isValid() or len(body.Solids()) != 1:
        raise ValueError("Expected one valid imported solid")
    properties = GProp_GProps()
    relative_error = BRepGProp.VolumeProperties_s(body.wrapped, properties, 1e-9, True, False)
    volume = properties.Mass()
    if abs(volume-31038034.469545394) > 31038034.469545394*1e-5:
        raise ValueError("Imported solid volume differs from the pinned CAD receipt")
    candidates = [face for face in body.Faces() if face.geomType() == "PLANE"
                  and len(face.Edges()) == 2 and abs(face.Center().x-1500) < 1e-5]
    if len(candidates) != 1:
        raise ValueError("Expected exactly one planar two-ring outlet face")
    face = candidates[0]
    reports = []
    for count in (386, 391, 392):
        nodes, rings = {}, []
        for edge in face.Edges():
            curve = BRepAdaptor_Curve(edge.wrapped)
            sampler = GCPnts_UniformAbscissa(curve, count+1, 1e-10)
            if not sampler.IsDone() or sampler.NbPoints() != count+1:
                raise ValueError("OCP equal-arclength sampling failed")
            base = len(nodes)+1
            for i in range(count):
                point = curve.Value(sampler.Parameter(i+1))
                nodes[base+i] = [v/1000 for v in (point.X(), point.Y(), point.Z())]
            rings.append([[base+i, base+(i+1)%count] for i in range(count)])
        triangles, report = worker["triangulate_concentric_annulus"](
            nodes, rings, face.normalAt().toTuple())
        # Independent 2D separating-axis check: triangles may touch, never
        # overlap in their interiors. The selected face is perpendicular to X.
        polygons = [[nodes[key][1:] for key in triangle] for triangle in triangles]
        boxes = [(min(p[0] for p in poly), max(p[0] for p in poly),
                  min(p[1] for p in poly), max(p[1] for p in poly)) for poly in polygons]
        candidates_checked = 0
        for i, a in enumerate(polygons):
            for j in range(i+1, len(polygons)):
                b = polygons[j]
                x, y = boxes[i], boxes[j]
                if x[1] <= y[0] or y[1] <= x[0] or x[3] <= y[2] or y[3] <= x[2]:
                    continue
                candidates_checked += 1
                separated = False
                for poly in (a, b):
                    for p, q in zip(poly, poly[1:]+poly[:1]):
                        axis = (q[1]-p[1], p[0]-q[0])
                        pa = [v[0]*axis[0]+v[1]*axis[1] for v in a]
                        pb = [v[0]*axis[0]+v[1]*axis[1] for v in b]
                        if min(max(pa), max(pb))-max(min(pa), min(pb)) <= 1e-18:
                            separated = True
                            break
                    if separated:
                        break
                if not separated:
                    raise ValueError(f"Triangles {i}/{j} overlap")
        reports.append(dict(segments_per_ring=count, overlap_candidates_checked=candidates_checked,
                            overlapping_triangle_pairs=0, **report))
    after = hashlib.sha256(source.read_bytes()).hexdigest()
    if before != after:
        raise ValueError("Source STEP changed during read-only check")
    return dict(status="ocp_annulus_check_pass", qualification="not_assessed",
                native_salome_acceptance=False, source_sha256=before, source_unchanged=True,
                cadquery_version=cq.__version__, ocp_version=OCP.__version__,
                solid_count=len(body.Solids()), face_count=len(body.Faces()),
                body_volume_mm3=volume, volume_integration_relative_error=relative_error,
                trials=reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    result = check(args.source)
    with args.report.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps(result, indent=2))

"""Locate missing M6 layers without changing the native screening calculation."""
import argparse
import json
from pathlib import Path

from .capture import digest, local, verify
from .native_wing import KIND
from .wing_case import FULL_SEMISPAN
from .wing_fields import _wall_evidence, mesh_data, mesh_overrides


def _locations(mesh, wall):
    points, faces, _, _, patches = mesh
    _, start, count = patches["wing"]
    measured = {row["face_id"]: row for row in wall["rows"]}
    unknown = {row["face_id"]: row["reason"] for row in wall["geometry_issues"]}
    ids = set(range(start, start + count))
    if (measured.keys() & unknown.keys() or measured.keys() | unknown.keys() != ids
            or len(wall["rows"]) + len(wall["geometry_issues"]) != count):
        raise ValueError("The wall census must account for every face exactly once.")

    # This is a locator only. The vertex mean is defined even for a warped
    # polygon. It is never used for measured area or for the coverage gates.
    bands = {}
    losses = []
    for index in range(start, start + count):
        vertices = [points[i] for i in faces[index]]
        center = [sum(axis) / len(vertices) for axis in zip(*vertices)]
        eta = center[1] / FULL_SEMISPAN
        band = min(99, int(eta * 100))
        lo, hi = bands.get(band, (center[0], center[0]))
        xs = [v[0] for v in vertices]
        bands[band] = min(lo, min(xs)), max(hi, max(xs))
        row = measured.get(index)
        if row and row["layer_count"] >= wall["minimum_layers"]:
            continue
        losses.append(dict(face_id=index, vertex_mean_m=center, approximate_eta=eta,
                           layer_count=row["layer_count"] if row else None,
                           measured_area_m2=row["area_m2"] if row else None,
                           reason=unknown.get(index, "below_layer_target"), band=band))
    for face in losses:
        lo, hi = bands[face.pop("band")]
        eta = face["approximate_eta"]
        face["span_zone"] = "root" if eta < .05 else "tip" if eta >= .95 else "interior"
        face["aft_edge_candidate"] = (face["vertex_mean_m"][0] >= hi - .05 * (hi - lo)
                                      if hi > lo else None)
    return losses


def layer_map(source):
    source = Path(source).absolute()
    receipt = verify(source, KIND)
    case = local(source, "case")
    overrides = mesh_overrides(case)
    result = dict(kind="m6-wall-loss-locations-v1", source_receipt_sha256=digest(source / "receipt.json"),
                  overrides=overrides, numerical_qualification="not_assessed",
                  scope="Approximate locations only. No layer credit for unsupported faces or alternate meshes.")
    if overrides:
        result.update(status="blocked_by_mesh_override", locations=None, regions=None)
    else:
        mesh = mesh_data(case)
        wall = _wall_evidence(case, mesh)
        rows = _locations(mesh, wall)
        result.update(status="diagnostic", locations=rows, native_faces=wall["native_wall_faces"],
                      unsupported_faces=len(wall["geometry_issues"]),
                      measured_below_target=sum(row["layer_count"] is not None for row in rows),
                      minimum_layers=wall["minimum_layers"], minimum_area_fraction=wall["minimum_area_fraction"],
                      regions=[{k: r[k] for k in ("span_bounds", "area_m2", "faces", "layer_area_fraction")}
                               for r in wall["regions"]])
    if verify(source, KIND) != receipt:
        raise ValueError("Native capture changed while locating layer losses.")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    args = parser.parse_args()
    print(json.dumps(layer_map(args.capture), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()

"""Steady Euler boundary diagnostics from native SU2 VTU point momentum."""
from hashlib import sha256
import re
import struct
import xml.etree.ElementTree as ET

import numpy as np

from ..adapters.su2 import read_su2_config
from ..captured_project_setup import _read
from ..pressure_exchange import read_surface


def _volume(raw, nodes, cells):
    start = raw.find(b"<AppendedData", 0, 65536)
    match = re.match(rb'<AppendedData\s+encoding="raw"\s*>\s*_', raw[start:start+256])
    if start < 0 or not match or b"<!" in raw[:start]:
        raise ValueError("Select a native SU2 raw-appended VTU.")
    origin = start + match.end()
    try:
        xml = ET.fromstring(raw[:start] + b"</VTKFile>")
    except ET.ParseError as exc:
        raise ValueError("Malformed VTU header.") from exc
    pieces = xml.findall("./UnstructuredGrid/Piece")
    if (xml.get("type") != "UnstructuredGrid" or len(pieces) != 1 or "compressor" in xml.attrib
            or xml.get("byte_order") != "LittleEndian" or xml.get("header_type") != "UInt64"
            or int(pieces[0].get("NumberOfPoints", "0")) != nodes
            or int(pieces[0].get("NumberOfCells", "0")) != cells):
        raise ValueError("Expected one matching uncompressed SU2 volume.")
    ranges = []

    def array(path, vtk_type, dtype, count, components=1):
        found = pieces[0].findall(path)
        if len(found) != 1:
            raise ValueError("Missing or ambiguous VTU array " + path)
        field = found[0]
        offset = origin + int(field.get("offset", "-1"))
        size = count * components * np.dtype(dtype).itemsize
        end = offset + 8 + size
        if (field.get("type") != vtk_type or field.get("format") != "appended"
                or int(field.get("NumberOfComponents", "1")) != components
                or offset < origin or end > len(raw) or struct.unpack_from("<Q", raw, offset)[0] != size
                or any(offset < b and a < end for a, b in ranges)):
            raise ValueError("Invalid, overlapping or unsupported array " + path)
        ranges.append((offset, end))
        return np.frombuffer(raw, dtype=dtype, offset=offset + 8, count=count * components)

    xyz = array("./Points/DataArray", "Float32", "<f4", nodes, 3).reshape(-1, 3)
    momentum = array("./PointData/DataArray[@Name='Momentum']", "Float32", "<f4", nodes, 3).reshape(-1, 3)
    kinds = array("./Cells/DataArray[@Name='types']", "UInt8", "u1", cells)
    offsets = array("./Cells/DataArray[@Name='offsets']", "Int32", "<i4", cells)
    if not np.all(kinds == 10) or not np.array_equal(offsets, 4 * np.arange(1, cells + 1)):
        raise ValueError("This diagnostic requires tetrahedra.")
    conn = array("./Cells/DataArray[@Name='connectivity']", "Int32", "<i4", 4 * cells).reshape(-1, 4)
    if (not np.isfinite(momentum).all() or not np.isfinite(xyz).all()
            or conn.min() < 0 or conn.max() >= nodes or np.any(np.diff(np.sort(conn, axis=1)) == 0)):
        raise ValueError("Invalid VTU data or tetrahedron connectivity.")
    return xyz, momentum, conn


def _exterior(conn):
    faces = np.vstack([conn[:, tri] for tri in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))])
    faces, counts = np.unique(np.sort(faces, axis=1), axis=0, return_counts=True)
    if np.any(counts > 2):
        raise ValueError("Nonmanifold volume.")
    return faces[counts == 1]


def _integrate(points, triangles, momentum):
    # read_surface orients normals into the fluid. Reverse for outward transport.
    a, b, c = points[triangles].transpose(1, 0, 2)
    area = -np.cross(b - a, c - a) / 2
    per_face = momentum[triangles].mean(axis=1, dtype=np.float64)
    rates = np.einsum("ij,ij->i", area, per_face)
    if not np.isfinite(rates).all():
        raise ValueError("Nonfinite reconstructed mass flux.")
    return dict(faces=len(rates), incoming_kg_s=float(-rates[rates < 0].sum()),
                outgoing_kg_s=float(rates[rates > 0].sum()), net_out_kg_s=float(rates.sum()))


def _marker(cfg, key):
    name = cfg.get(key, "").strip().removeprefix("(").removesuffix(")").strip()
    if not name or name == "NONE" or re.search(r"[\s,()]", name):
        raise ValueError("One wall and one farfield are required.")
    return name


def _count(mesh, name):
    values = re.findall(rb"(?m)^[ \t]*" + name + rb"[ \t]*=[ \t]*(\d+)[ \t]*(?:%[^\n]*)?\r?$", mesh)
    if len(values) != 1:
        raise ValueError("Missing or ambiguous SU2 mesh size.")
    return int(values[0])


def reconstruct(cfg, mesh, raw):
    required = dict(SOLVER="EULER", TIME_DOMAIN="NO", SYSTEM_MEASUREMENTS="SI",
                    REF_DIMENSIONALIZATION="DIMENSIONAL", VOLUME_FILENAME="flow")
    if (any(cfg.get(k) != v for k, v in required.items())
            or cfg.get("GRID_MOVEMENT", "NONE") != "NONE" or cfg.get("ROTATING_FRAME", "NO") != "NO"):
        raise ValueError("Requires a stationary steady dimensional SI Euler case.")
    wall, far = _marker(cfg, "MARKER_EULER"), _marker(cfg, "MARKER_FAR")
    nodes, cells = _count(mesh, b"NPOIN"), _count(mesh, b"NELEM")
    if (not 4 <= nodes <= 100000 or not 1 <= cells <= 200000
            or _count(mesh, b"NMARK") != 2 or wall == far):
        raise ValueError("Requires two distinct markers, at most 100,000 nodes and 200,000 cells.")
    xyz, momentum, connectivity = _volume(raw, nodes, cells)
    markers, faces = {}, []
    for marker in (wall, far):
        ids, points, tris = read_surface(mesh, marker)
        if not np.array_equal(xyz[ids], points.astype(np.float32)):
            raise ValueError("VTU and mesh boundary coordinates or point ordering differ.")
        triangles = np.asarray(tris)
        faces.append(np.asarray(ids)[triangles])
        markers[marker] = _integrate(points, triangles, momentum[ids])
    boundary = np.sort(np.vstack(faces), axis=1)
    unique = np.unique(boundary, axis=0)
    if len(unique) != len(boundary) or not np.array_equal(unique, _exterior(connectivity)):
        raise ValueError("Declared markers must cover the entire VTU exterior exactly once.")
    inlet = markers[far]["incoming_kg_s"]
    if inlet <= 0:
        raise ValueError("No farfield inflow for normalization.")
    net = sum(m["net_out_kg_s"] for m in markers.values())
    return dict(wall=wall, farfield=far, markers=markers, net_out_kg_s=net,
                imbalance_fraction=abs(net) / inlet,
                absolute_wall_transport_kg_s=markers[wall]["incoming_kg_s"] + markers[wall]["outgoing_kg_s"],
                scope="Reconstructed from boundary point momentum. Native face fluxes and history are unavailable. "
                      "No solver conservation verdict.")


def attach_flux(report, root, files, attempt):
    row = next(r for r in report["checks"] if r["key"] == "conservation")

    def unavailable(reason):
        detail = "Boundary estimate unavailable. " + str(reason)
        report["warnings"].append(detail)
        row.update(status="missing", detail=detail)

    name = "native_case/flow.vtu"
    if attempt["execution"] != "completed" or name not in files:
        unavailable("No recorded volume from a completed execution.")
        return
    path = root / name
    try:
        raw = _read(path, 64 * 1024**2)
        mesh = _read(path.with_name("mesh.su2"), 32 * 1024**2)
    except ValueError as exc:
        unavailable(exc)
        return
    if sha256(raw).hexdigest() != files[name] or sha256(mesh).hexdigest() != attempt["mesh_sha256"]:
        raise ValueError("Volume or solver mesh changed during review.")
    try:
        data = reconstruct(read_su2_config(path.with_name("case.cfg")), mesh, raw)
    except (ValueError, StopIteration, IndexError, OverflowError) as exc:
        unavailable(exc)
        return
    report["boundary_mass_estimate"] = dict(volume_sha256=files[name], **data)
    row.update(status="partial", detail=f"Reconstructed net {data['net_out_kg_s']:.5g} kg/s outward "
               f"({data['imbalance_fraction']:.3%} of farfield inflow). Native face fluxes unavailable.")

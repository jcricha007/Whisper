"""Recover saved wall y+ from a native SU2 surface or a masked volume."""

from __future__ import annotations

import math
import mmap
from pathlib import Path
import re
import struct
import xml.etree.ElementTree as ET

from .cfd_results import ResultTable, is_y_plus, read_result_table
from .cfd_run import parse_config


def _names(path):
    names = {("flow", "surface_flow")}
    for config in path.parent.glob("*.cfg"):
        values = parse_config(config.read_text(encoding="utf-8-sig"))
        volume = values.get("VOLUME_FILENAME", "flow").strip().strip('"')
        surface = values.get("SURFACE_FILENAME", "surface_flow").strip().strip('"')
        names.add((Path(volume).stem, Path(surface).stem))
    return names


def wall_csv_for_volume(path: Path) -> Path:
    """Pair the same snapshot using case output names, including older defaults."""
    candidates = set()
    for volume, surface in _names(path):
        suffix = path.stem[len(volume):] if path.stem.startswith(volume) else None
        if suffix is not None and (suffix == "" or re.fullmatch(r"_\d+", suffix)):
            source = path.with_name(f"{surface}{suffix}.csv")
            if source.is_file():
                candidates.add(source)
    if len(candidates) != 1:
        raise ValueError("Volume y+ needs one matching surface CSV snapshot to identify wall points. "
                         "Keep the surface CSV and case CFG beside the VTU, or use SURFACE_PARAVIEW_ASCII output.")
    return candidates.pop()


def read_vtu_wall_y_plus(path: Path) -> ResultTable:
    """Use a direct surface only for a recognized, unambiguous SU2 surface filename."""
    def matches(name):
        return re.fullmatch(re.escape(name) + r"(?:_\d+)?", path.stem)

    names = _names(path)
    if any(matches(v) for v, _ in names) or not any(matches(s) for _, s in names):
        return read_volume_wall_y_plus(path)
    before = path.stat()
    points, values, _ = _arrays(path)
    after = path.stat()
    if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
        raise ValueError("Surface changed while reading. Wait for the output to finish.")
    if not all(math.isfinite(x) for point in points for x in point):
        raise ValueError("Invalid wall coordinates.")
    numeric = dict(zip(("x", "y", "z"), zip(*points), strict=True))
    numeric["Y_Plus"] = tuple(v if math.isfinite(v) and v >= 0 else math.nan for v in values)
    rows = tuple(tuple(map(str, row)) for row in zip(*numeric.values(), strict=True))
    warnings = ("All exported surface points. Verify the selected wall markers.",)
    return ResultTable(path, tuple(numeric), rows, numeric, warnings)


def read_volume_wall_y_plus(path: Path) -> ResultTable:
    """Read only mapped wall values, never treating interior zeros as wall y+."""
    surface_path = wall_csv_for_volume(path)
    surface = read_result_table(surface_path)
    id_name = surface.column("PointID")
    x_name, y_name, z_name = (surface.column(axis, f"Coordinate{axis}", f"Coord{axis}") for axis in ("x", "y", "z"))
    if id_name is None or x_name is None or y_name is None:
        raise ValueError("The matching surface CSV needs PointID, x and y to identify wall points safely.")
    ids = surface.numeric[id_name]
    if any(not math.isfinite(i) or i < 0 or not i.is_integer() for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("Surface PointID values must be unique nonnegative integers.")
    points, values, precision = _arrays(path, ids)
    # Point IDs alone cannot establish that two files describe the same mesh.
    span = max(surface.numeric[x_name]) - min(surface.numeric[x_name])
    for row, point in enumerate(points):
        expected = (surface.numeric[x_name][row], surface.numeric[y_name][row],
                    surface.numeric[z_name][row] if z_name else 0.)
        if any(not math.isfinite(a) or not math.isfinite(b) or not math.isclose(
                a, b, rel_tol=2 * precision, abs_tol=2 * precision * max(span, 1e-12)) for a, b in zip(point, expected)):
            raise ValueError("Surface CSV point coordinates do not match this volume VTU. Use files from the same mesh and snapshot.")
    # The CSV supplies the wall mask and geometry only. Its solution values
    # could have a different write frequency from the volume snapshot.
    headers = ("PointID", "x", "y", "z", "Y_Plus")
    numeric = {"PointID": ids, "x": surface.numeric[x_name], "y": surface.numeric[y_name],
               "z": surface.numeric[z_name] if z_name else (0.,) * len(ids),
               "Y_Plus": tuple(v if math.isfinite(v) and v >= 0 else math.nan for v in values)}
    rows = tuple(tuple(str(numeric[name][i]) for name in headers) for i in range(len(ids)))
    invalid = sum(not math.isfinite(v) for v in numeric["Y_Plus"])
    warnings = (*surface.warnings, f"Wall points mapped from {surface_path.name}; interior points excluded.",
                *((f"{invalid} invalid y+ point(s); excluded from summaries.",) if invalid else ()))
    return ResultTable(path, tuple(headers), rows, numeric, warnings, (surface_path,))


def _check_surface(piece, count, payload, order):
    """Never interpret the interior of a volume as a zero-y+ wall."""
    cells = int(piece.attrib["NumberOfCells"])
    if cells <= 0 or count > cells*4:
        raise ValueError("Need a complete triangular or quadrilateral surface.")

    def integers(name, expected):
        arrays = piece.findall(f'./Cells/DataArray[@Name="{name}"]')
        if len(arrays) != 1 or int(arrays[0].get("NumberOfComponents", "1")) != 1:
            raise ValueError(f"Missing or ambiguous surface {name}.")
        array = arrays[0]
        kind = {"UInt8": "B", "Int32": "i", "Int64": "q"}.get(array.get("type"))
        if kind is None:
            raise ValueError("Unsupported SU2 surface index type.")
        if array.get("format", "ascii") == "ascii":
            values = list(map(int, (array.text or "").split()))
            if len(values) != expected:
                raise ValueError("Incomplete surface connectivity.")
            return values
        block = payload(array, expected * struct.calcsize(order+kind))
        return [i for i, in struct.iter_unpack(order+kind, block)]

    types = integers("types", cells)
    if set(types) - {5, 9}:
        raise ValueError("Only triangular and quadrilateral SU2 wall surfaces can be loaded directly.")
    offsets = integers("offsets", cells)
    start = 0
    for kind, stop in zip(types, offsets, strict=True):
        if stop-start != (3 if kind == 5 else 4):
            raise ValueError("Inconsistent surface cell offsets.")
        start = stop
    nodes = integers("connectivity", start)
    if min(nodes) < 0 or max(nodes) >= count or len(set(nodes)) != count:
        raise ValueError("Surface faces must cover every point and stay within the declared index range.")
    start = 0
    for stop in offsets:
        if len(set(nodes[start:stop])) != stop-start:
            raise ValueError("Collapsed surface face.")
        start = stop


def _arrays(path, ids=None):
    if path.stat().st_size == 0:
        raise ValueError("VTU output is empty. Reload after writing finishes.")

    with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
        appended = data.find(b"<AppendedData")
        origin = None
        if appended >= 0:
            marker = re.match(rb'<AppendedData\b[^>]*>\s*_', data[appended:appended + 1024])
            if marker is None:
                raise ValueError("VTU appended data is incomplete. Reload after output writing finishes.")
            origin = appended + marker.end()
            xml = data[:appended] + b"</VTKFile>"
            if b'encoding="raw"' not in marker[0] and b"encoding='raw'" not in marker[0]:
                raise ValueError("Use native SU2 raw-appended VTU or ASCII surface VTK; encoded VTU can open in ParaView.")
        else:
            xml = data[:]
        try:
            root = ET.fromstring(xml)
            pieces = root.findall("./UnstructuredGrid/Piece")
            if root.get("type") != "UnstructuredGrid" or len(pieces) != 1:
                raise ValueError("Use a single SU2 unstructured-grid VTU; partitioned datasets can open in ParaView.")
            if root.get("compressor"):
                raise ValueError("Compressed VTU can open in ParaView. Use native SU2 VTU or ASCII surface VTK for embedded wall y+.")
            piece = pieces[0]
            count = int(piece.attrib["NumberOfPoints"])
            if count <= 0 or (ids is not None and any(i >= count for i in ids)):
                raise ValueError("Surface PointID values are outside this volume mesh.")
            coordinates = piece.find("./Points/DataArray")
            scalars = [a for a in piece.findall("./PointData/DataArray") if is_y_plus(a.get("Name", ""))]
            if not scalars:
                raise ValueError("This VTU contains no point y+ field. A viscous case must write Y_PLUS or PRIMITIVE.")
            if len(scalars) > 1:
                raise ValueError("Ambiguous VTU point y+ fields.")
            scalar, = scalars
            if coordinates is None or int(coordinates.get("NumberOfComponents", "1")) != 3 or int(scalar.get("NumberOfComponents", "1")) != 1:
                raise ValueError("VTU needs three coordinates and one y+ scalar per point.")
            order = {"LittleEndian": "<", "BigEndian": ">"}.get(root.get("byte_order", "LittleEndian"))
            header = {"UInt32": "I", "UInt64": "Q"}.get(root.get("header_type", "UInt32"))
            if order is None or header is None:
                raise ValueError("Unsupported VTU byte order or array header type.")

            def location(array, size):
                if array.get("format") != "appended" or origin is None:
                    raise ValueError("Use raw-appended or ASCII SU2 VTU. Other formats can open in ParaView.")
                offset = int(array.attrib["offset"])
                begin = origin + offset
                header_size = struct.calcsize(order + header)
                if offset < 0 or begin + header_size > len(data):
                    raise ValueError("VTU array offset is invalid or output is incomplete.")
                byte_count = struct.unpack_from(order + header, data, begin)[0]
                begin += header_size
                if byte_count != size or begin + byte_count > len(data):
                    raise ValueError("VTU point/array counts differ or output is incomplete.")
                return begin

            def payload(array, size):
                begin = location(array, size)
                return data[begin:begin+size]

            if ids is None:
                if origin is not None and not data[-256:].rstrip().endswith(b"</VTKFile>"):
                    raise ValueError("Incomplete surface VTU. Wait for output to finish.")
                _check_surface(piece, count, payload, order)
                ids = range(count)

            def wall_array(array, components):
                kind = {"Float32": "f", "Float64": "d"}.get(array.get("type"))
                if kind is None:
                    raise ValueError("VTU wall arrays must use Float32 or Float64.")
                fmt = order + kind * components
                size = struct.calcsize(fmt)
                if array.get("format", "ascii") == "ascii":
                    values = [float(v) for v in (array.text or "").split()]
                    if len(values) != count * components:
                        raise ValueError("VTU point/array counts differ or output is incomplete.")
                    return [tuple(values[int(i) * components:int(i) * components + components]) for i in ids]
                begin = location(array, count * size)
                return [struct.unpack_from(fmt, data, begin + int(i) * size) for i in ids]

            points = wall_array(coordinates, 3)
            values = [item[0] for item in wall_array(scalar, 1)]
        except (ET.ParseError, KeyError, struct.error, OverflowError) as exc:
            raise ValueError("VTU output is incomplete or unsupported. Reload after writing finishes.") from exc

    precision = 2 ** (-23 if coordinates.get("type") == "Float32" else -52)
    return points, values, precision

"""Describe associations in a selected local serial VTU before manual review."""

import argparse
import json
import os
from pathlib import Path
import re
import stat
import sys
from xml.parsers import expat


MAX_HEADER_BYTES = 2 * 1024**2
MAX_FIELDS = 512
MAX_PIECES = 128


class _EndOfMetadata(Exception):
    pass


def _integer(value, label, low=0, high=2**63 - 1):
    if (not isinstance(value, str) or re.fullmatch("[0-9]{1,19}", value) is None
            or not low <= int(value) <= high):
        raise ValueError(f"Invalid VTU {label}")
    return int(value)


def _attribute(value, label):
    if (not isinstance(value, str) or not value.strip() or len(value) > 256
            or any(ord(char) < 32 for char in value)):
        raise ValueError(f"Invalid VTU {label}")
    return value


def _same_capture(left, right):
    return (os.path.samestat(left, right)
            and (left.st_size, left.st_mtime_ns) == (right.st_size, right.st_mtime_ns))


def describe(path, *, mesh_unit=None, frame=None):
    """Read declarations only; never load field samples or start an app."""
    path = Path(path)
    if path.suffix.lower() != ".vtu":
        raise ValueError("Choose one serial .vtu file")
    if mesh_unit is not None:
        _attribute(mesh_unit, "declared mesh unit")
    if frame is not None:
        _attribute(frame, "declared coordinate frame")
    selected = path.stat()
    if not stat.S_ISREG(selected.st_mode):
        raise ValueError("Choose a regular local VTU file")
    stack = []
    pieces = []
    compressor = None
    appended = None
    seen_grid = False
    fields = 0
    need_appended = False
    association = {"PointData": "point", "CellData": "cell", "FieldData": "field"}
    piece_parent = ("VTKFile", "UnstructuredGrid", "Piece")
    parser = expat.ParserCreate()

    def forbidden(*_):
        raise ValueError("VTU document type and entity declarations are not supported")

    parser.StartDoctypeDeclHandler = forbidden
    parser.ExternalEntityRefHandler = forbidden

    def start(tag, attrs):
        nonlocal compressor, appended, seen_grid, fields, need_appended
        parent = tuple(stack)
        if not stack:
            if tag != "VTKFile" or attrs.get("type") != "UnstructuredGrid":
                raise ValueError("Expected a serial VTK UnstructuredGrid")
            if "compressor" in attrs:
                compressor = _attribute(attrs["compressor"], "compressor")
        elif parent == ("VTKFile",) and tag == "UnstructuredGrid":
            if seen_grid:
                raise ValueError("Duplicate VTU grid")
            seen_grid = True
        elif parent == ("VTKFile",) and tag == "AppendedData":
            appended = attrs.get("encoding", "base64")
            if appended not in ("raw", "base64") or not pieces:
                raise ValueError("Invalid VTU appended metadata")
            # The raw payload need not be valid XML. Do not parse it.
            raise _EndOfMetadata
        elif parent == piece_parent[:-1] and tag == "Piece":
            if len(pieces) >= MAX_PIECES or "Source" in attrs:
                raise ValueError("Too many or externally referenced VTU pieces")
            pieces.append({
                "points": _integer(attrs.get("NumberOfPoints"), "point count"),
                "cells": _integer(attrs.get("NumberOfCells"), "cell count"),
                "arrays": [],
            })
        elif tag == "DataArray" and parent in (
                *(piece_parent + (kind,) for kind in association),
                piece_parent[:-1] + ("FieldData",),
        ):
            if fields >= MAX_FIELDS:
                raise ValueError("Too many VTU array declarations")
            storage = attrs.get("format", "ascii")
            if storage not in ("ascii", "binary", "appended"):
                raise ValueError("Unsupported VTU array storage")
            owner = association[parent[-1]]
            row = {
                "association": owner,
                "name": _attribute(attrs.get("Name"), "array name"),
                "components": _integer(attrs.get("NumberOfComponents", "1"),
                                       "component count", low=1, high=1024),
                "type": _attribute(attrs.get("type"), "array scalar type"),
                "storage": storage,
            }
            need_appended = need_appended or storage == "appended"
            if parent[:-1] == piece_parent:
                if any(a["name"] == row["name"] and a["association"] == owner
                       for a in pieces[-1]["arrays"]):
                    raise ValueError("Ambiguous duplicate VTU array in one association")
                pieces[-1]["arrays"].append(row)
            else:
                if any(a["name"] == row["name"] for a in grid_fields):
                    raise ValueError("Ambiguous duplicate VTU grid field")
                grid_fields.append(row)
            fields += 1
        if len(stack) >= 24:
            raise ValueError("VTU metadata nesting exceeds the review limit")
        stack.append(tag)

    grid_fields = []
    parser.StartElementHandler = start
    parser.EndElementHandler = lambda _tag: stack.pop()
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("Choose a regular local VTU file")
        if not _same_capture(selected, before):
            raise ValueError("VTU changed before review; reopen the selected file")
        try:
            remaining = MAX_HEADER_BYTES
            while remaining:
                data = stream.read(min(16384, remaining))
                parser.Parse(data, not data)
                if not data:
                    break
                remaining -= len(data)
            else:
                raise ValueError("VTU metadata exceeds the 2 MiB review limit")
        except _EndOfMetadata:
            pass
        except expat.ExpatError as exc:
            raise ValueError("Malformed or incomplete VTU metadata") from exc
        after = os.fstat(stream.fileno())
        try:
            still_selected = path.stat()
        except FileNotFoundError as exc:
            raise ValueError("VTU was removed during review; reopen the selected file") from exc
        if not _same_capture(before, after) or not _same_capture(after, still_selected):
            raise ValueError("VTU changed during review; wait for writing to finish")
    if not seen_grid or not pieces or (need_appended and appended is None):
        raise ValueError("VTU grid lacks pieces or declared appended metadata")
    return {
        "schema_version": 1, "file": path.name,
        "scope": "metadata_only; values, payload completeness and physics not checked",
        "mesh_unit_user_declared": mesh_unit, "coordinate_frame_user_declared": frame,
        "appended_encoding": appended, "compressor": compressor,
        "pieces": pieces, "grid_fields": grid_fields,
    }


def piece_coverage(report):
    """Group declared arrays by association/name and show their one-based piece coverage."""
    fields = {}
    count = len(report["pieces"])
    for piece_number, piece in enumerate(report["pieces"], 1):
        for row in piece["arrays"]:
            key = (row["association"], row["name"])
            signature = (row["type"], row["components"])
            fields.setdefault(key, {}).setdefault(signature, []).append(piece_number)
    result = []
    for (association, name), signatures in sorted(fields.items()):
        present = {piece for pieces in signatures.values() for piece in pieces}
        result.append({
            "association": association, "name": name,
            "declared_in_pieces": sorted(present), "piece_count": count,
            "variants": [
                {"type": kind, "components": components, "pieces": pieces}
                for (kind, components), pieces in sorted(signatures.items())
            ],
        })
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vtu", type=Path)
    parser.add_argument("--mesh-unit", help="Optional analyst declaration; never inferred")
    parser.add_argument("--frame", help="Optional analyst declaration; never inferred")
    parser.add_argument("--piece-coverage", action="store_true",
                        help="Include declaration coverage and shape variants across pieces")
    args = parser.parse_args(argv)
    try:
        result = describe(args.vtu, mesh_unit=args.mesh_unit, frame=args.frame)
    except (OSError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2
    if args.piece_coverage:
        result["piece_coverage"] = piece_coverage(result)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

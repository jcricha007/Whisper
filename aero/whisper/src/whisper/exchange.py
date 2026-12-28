"""Read saved WHISPER documents without resolving any of their external paths."""
from __future__ import annotations

from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import stat
import tempfile
from uuid import UUID
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from .workbench.cfd_session import EXTENSION, FORMAT, INPUTS, MAX_SETTINGS_BYTES

SESSION_LIMIT = 512 * 1024**2
SUITE_LIMIT = 128 * 1024**3
CHUNK = 1024**2


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON field in saved document")
        result[key] = value
    return result


def _invalid(_):
    raise ValueError("Non-finite number in document")


def parse(data):
    return json.loads(data, object_pairs_hook=_unique, parse_constant=_invalid)


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _members(archive, count, *, stored=False):
    files = archive.infolist()
    _check(0 < len(files) <= count, "Invalid number of archive entries")
    names = set()
    for row in files:
        name = row.filename
        _check(row.orig_filename == name and name not in names and not row.is_dir()
               and not row.flag_bits & 1 and stat.S_IFMT(row.external_attr >> 16) in (0, stat.S_IFREG)
               and (row.compress_type == ZIP_STORED and row.compress_size == row.file_size
                    or not stored and row.compress_type == ZIP_DEFLATED),
               "Unexpected, duplicate or unsupported archive member")
        names.add(name)
    return names


def _stream(source, *, out=None, limit=SESSION_LIMIT):
    digest = sha256()
    total = 0
    while block := source.read(CHUNK):
        total += len(block)
        _check(total <= limit, "Document exceeds transfer limit")
        digest.update(block)
        if out is not None:
            out.write(block)
    return digest.hexdigest(), total


def _source(value, extension, limit):
    path = Path(value)
    _check(path.suffix.lower() == extension and not path.is_symlink() and path.is_file()
           and 0 < path.stat().st_size <= limit, f"Choose a regular {extension} file within the transfer limit")
    return path


def inspect_session(path):
    """Verify container, input identities and transfer metadata. No linked files are opened."""
    path = _source(path, EXTENSION, SESSION_LIMIT)
    with path.open("rb") as stream:
        digest, size = _stream(stream)
        stream.seek(0)
        with ZipFile(stream) as archive:
            names = _members(archive, 1 + len(INPUTS))
            _check("session.json" in names and archive.getinfo("session.json").file_size <= MAX_SETTINGS_BYTES,
                   "Missing or oversized WHISPER settings")
            data = parse(archive.read("session.json"))
            _check(isinstance(data, dict) and data.get("format") == FORMAT
                   and type(data.get("version")) is int and data["version"] == 1,
                   "Unsupported WHISPER document")
            state, assets = data.get("state"), data.get("assets")
            _check(isinstance(state, dict) and state.get("dimension") in ("2D", "3D")
                   and all(isinstance(state.get(group), dict) for group in
                           ("mesh", "run", "mesh3d", "run3d", "plot", "studies", "mesh_values", "run_values"))
                   and isinstance(state.get("active_tab"), str)
                   and isinstance(assets, dict) and assets.keys() <= INPUTS.keys(),
                   "Incomplete WHISPER document")
            if state["dimension"] == "3D":
                _check(state["mesh3d"] and state["run3d"], "Missing 3D settings")
            _check(names == {"session.json", *("inputs/" + role for role in assets)},
                   "Missing or unreferenced WHISPER input")
            total = 0
            sizes = {}
            for role, row in assets.items():
                name = "inputs/" + role
                _check(isinstance(row, dict) and set(row) == {"member", "sha256", "filename"}
                       and row["member"] == name and isinstance(row["filename"], str)
                       and re.fullmatch(r"[\w.-]+", row["filename"]) and row["filename"] not in (".", ".."),
                       "Invalid WHISPER input record")
                length = archive.getinfo(name).file_size
                total += length
                _check(total <= SUITE_LIMIT, "Expanded WHISPER inputs exceed the supported budget")
                with archive.open(name) as member:
                    _check(_stream(member, limit=length) == (row["sha256"], length),
                           "WHISPER input integrity check failed")
                sizes[role] = length
        stream.seek(0)
        _check(_stream(stream) == (digest, size), "Saved session changed during inspection")
    references = {"configuration_2d": state["run"].get("run_config_path"),
                  "configuration_3d": state.get("run3d_case"), "result": state["plot"].get("path")}
    # Only project selected, numeric form values. Never echo free-form paths or configuration text.
    fields = state["run3d"] if state["dimension"] == "3D" else state["run_values"]
    conditions = {}
    for key, label in (("MACH_NUMBER", "mach"), ("AOA", "alpha_deg"), ("FREESTREAM_TEMPERATURE", "temperature_k")):
        try:
            value = float(fields.get(key))
        except (ValueError, TypeError, OverflowError):
            continue
        if math.isfinite(value):
            conditions[label] = value
    if fields.get("SOLVER") in ("EULER", "INC_EULER", "NAVIER_STOKES", "INC_NAVIER_STOKES", "RANS", "INC_RANS"):
        conditions["solver"] = fields["SOLVER"]
    return {"format": FORMAT, "version": 1, "sha256": digest, "bytes": size, "conditions": conditions,
            "dimension": state["dimension"], "inputs": sizes,
            "linked": [key for key, value in references.items() if value]}


def publish_new(staged, destination, expected):
    """Copy already verified content without replacing an existing destination."""
    path = Path(destination)
    with Path(staged).open("rb") as stream, path.open("xb") as sink:
        try:
            digest, _ = _stream(stream, out=sink, limit=SUITE_LIMIT)
            _check(digest == expected, "Source changed while copying")
            sink.flush()
            os.fsync(sink.fileno())
        except BaseException:
            sink.close()
            path.unlink(missing_ok=True)
            raise
    return digest


def _packet(source, key, output):
    """Check every referenced payload, streaming just the chosen item to a private file."""
    with ZipFile(source) as archive:
        names = _members(archive, 129, stored=True)
        _check("manifest.json" in names and archive.getinfo("manifest.json").file_size <= 65536,
               "Missing or oversized project manifest")
        manifest = parse(archive.read("manifest.json"))
        _check(isinstance(manifest, dict) and set(manifest) == {"format", "version", "entries"}
               and manifest["format"] == "skyfall-project" and type(manifest["version"]) is int
               and manifest["version"] == 1, "Unsupported SKYFALL package")
        entries = manifest["entries"]
        _check(isinstance(entries, dict) and len(entries) <= 128 and key in entries,
               "No saved WHISPER workspace in this file")
        selected = None
        sizes = {}
        total = 0
        for entry, item in entries.items():
            _check(re.fullmatch("[a-z0-9][a-z0-9._-]{0,95}", entry)
                   and isinstance(item, dict) and set(item) == {"size", "sha256"}
                   and isinstance(item["sha256"], str) and re.fullmatch("[a-f0-9]{64}", item["sha256"])
                   and type(item["size"]) is int and 0 <= item["size"] <= SESSION_LIMIT,
                   "Invalid project entry")
            name = "payload/" + item["sha256"]
            total += item["size"]
            _check(total <= SUITE_LIMIT and name in names and archive.getinfo(name).file_size == item["size"],
                   "Project size or member mismatch")
            sizes[name] = item["size"]
            if entry == key:
                selected = name
        _check(names == {"manifest.json", *sizes}, "Unreferenced project payload")
        for name, length in sizes.items():
            with archive.open(name) as member:
                if name == selected:
                    with output.open("xb") as sink:
                        identity = _stream(member, out=sink)
                else:
                    identity = _stream(member)
                _check(identity == (name[8:], length), "Project payload integrity check failed")
        if "suite.index" in entries:
            index = entries["suite.index"]
            _check(index["size"] <= 65536, "Oversized suite index")
            header = parse(archive.read("payload/" + index["sha256"]))
            _check(isinstance(header, dict) and set(header) == {"version", "name", "id"}
                   and type(header["version"]) is int and header["version"] == 1
                   and isinstance(header["id"], str) and isinstance(header["name"], str)
                   and header["name"].strip() and len(header["name"]) <= 512, "Invalid suite index")
            UUID(header["id"])
        return entries


def import_skyfall(source, destination):
    """Copy just the native session from a saved suite or a WHISPER workspace packet."""
    source = _source(source, ".skyfall", SUITE_LIMIT + CHUNK)
    target = Path(destination)
    _check(target.suffix.lower() == EXTENSION, f"Use a new {EXTENSION} filename")
    with tempfile.TemporaryDirectory(prefix="whisper-import-") as folder:
        folder = Path(folder)
        session = folder / ("copy" + EXTENSION)
        with ZipFile(source) as archive:
            names = _members(archive, 129, stored=True)
            _check("manifest.json" in names and archive.getinfo("manifest.json").file_size <= 65536,
                   "Missing or oversized project manifest")
            manifest = parse(archive.read("manifest.json"))
            _check(isinstance(manifest, dict) and isinstance(manifest.get("entries"), dict),
                   "Invalid SKYFALL manifest")
            suite = "suite.native.whisper" in manifest["entries"] or "suite.index" in manifest["entries"]
        if suite:
            packet = folder / "packet.skyfall"
            outer = _packet(source, "suite.native.whisper", packet)
            _check("suite.index" in outer, "Missing shared project index")
        else:
            packet = source
        inner = _packet(packet, "native", session)
        result = inspect_session(session)
        publish_new(session, target, result["sha256"])
        return {**result, "separate_mesh_draft": "draft.mesh3d" in inner,
                "source": "suite" if suite else "workspace"}

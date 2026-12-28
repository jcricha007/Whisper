"""Bounded, checksummed local project interchange; import never runs a solver."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from typing import Literal

from pydantic import Field, ValidationError

from .models import ArtifactRecord, StrictModel
from .projects import _no_links, list_jobs, open_project
from .validation import sha256_file


class BundleLimits(StrictModel):
    max_files: int = Field(default=20000, ge=1)
    max_bytes: int = Field(default=128 * 1024**3, ge=1)
    max_receipt_bytes: int = Field(default=4 * 1024**2, ge=1)


class BundleReceipt(StrictModel):
    format: Literal['whisper-project-bundle'] = 'whisper-project-bundle'
    schema_version: Literal['1.0'] = '1.0'
    files: list[ArtifactRecord]


def _name(name: str) -> str:
    path = PurePosixPath(name)
    reserved = {'CON', 'PRN', 'AUX', 'NUL'} | {f'{p}{n}' for p in ['COM', 'LPT'] for n in range(1, 10)}
    if (not name or path.is_absolute() or path.as_posix() != name or '\\' in name
            or ':' in name or '\x00' in name or any(p in {'.', '..'} or p.rstrip(' .') != p
            or any(ord(char) < 32 or char in '<>"|?*' for char in p)
            or p.split('.')[0].upper() in reserved for p in path.parts)):
        raise ValueError('Non-portable or escaping bundle path: ' + repr(name))
    return name


def export_project(root: Path, output: Path, limits: BundleLimits | None = None) -> Path:
    root, output = Path(root).resolve(), Path(output).resolve()
    limits = limits or BundleLimits()
    if output.exists() or output.is_relative_to(root):
        raise ValueError('Choose a fresh bundle file outside the project.')
    open_project(root)
    if any(j['phase'] in {'running', 'invalid'} for j in list_jobs(root)):
        raise ValueError('Resolve running or invalid job records before exporting the project.')
    _no_links(root)
    files = sorted(p for p in root.rglob('*') if p.is_file())
    if len(files) > limits.max_files or sum(p.stat().st_size for p in files) > limits.max_bytes:
        raise ValueError('Project exceeds bundle file-count or byte limits.')
    records = [ArtifactRecord(path=_name(p.relative_to(root).as_posix()),
               size_bytes=p.stat().st_size, sha256=sha256_file(p)) for p in files]
    if any(r.path == 'bundle.json' for r in records):
        raise ValueError('bundle.json is reserved for the archive receipt.')
    receipt = BundleReceipt(files=records).model_dump_json(indent=2).encode('utf-8')
    if len(receipt) > limits.max_receipt_bytes:
        raise ValueError('Bundle receipt exceeds its byte limit.')
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix='.whisper-bundle-', dir=output.parent)
    os.close(descriptor)
    try:
        with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            for record in records:
                digest = hashlib.sha256()
                size = 0
                with (root / record.path).open('rb') as source, archive.open(record.path, 'w') as target:
                    while chunk := source.read(1024 * 1024):
                        size += len(chunk)
                        if size > record.size_bytes:
                            raise ValueError('Project file changed during export: ' + record.path)
                        digest.update(chunk)
                        target.write(chunk)
                if size != record.size_bytes or digest.hexdigest() != record.sha256:
                    raise ValueError('Project file changed during export: ' + record.path)
            archive.writestr('bundle.json', receipt)
        # Refuse replacement even if another client created output meanwhile.
        created = False
        try:
            with Path(temporary).open('rb') as source, output.open('xb') as target:
                created = True
                shutil.copyfileobj(source, target)
        except BaseException:
            if created:
                output.unlink(missing_ok=True)
            raise
    finally:
        Path(temporary).unlink(missing_ok=True)
    return output


def import_project(bundle: Path, output: Path, limits: BundleLimits | None = None) -> Path:
    bundle, output = Path(bundle).resolve(), Path(output).resolve()
    limits = limits or BundleLimits()
    if output.exists():
        raise ValueError('Choose a fresh imported-project folder.')
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.whisper-import-', dir=output.parent))
    try:
        with zipfile.ZipFile(bundle) as archive:
            infos = archive.infolist()
            names = [i.filename for i in infos]
            if (len(infos) > limits.max_files + 1 or len(set(names)) != len(names)
                    or len({n.casefold() for n in names}) != len(names)
                    or names.count('bundle.json') != 1):
                raise ValueError('Duplicate, missing or excessive bundle entries.')
            for info in infos:
                _name(info.filename)
                mode = stat.S_IFMT(info.external_attr >> 16)
                if info.is_dir() or mode not in {0, stat.S_IFREG} or info.flag_bits & 1:
                    raise ValueError('Bundle contains a directory, link, special or encrypted entry.')
            receipt_info = archive.getinfo('bundle.json')
            if receipt_info.file_size > limits.max_receipt_bytes:
                raise ValueError('Bundle receipt exceeds its byte limit.')
            with archive.open(receipt_info) as source:
                raw = source.read(limits.max_receipt_bytes + 1)
            if len(raw) > limits.max_receipt_bytes:
                raise ValueError('Bundle receipt exceeds its byte limit.')
            try:
                receipt = BundleReceipt.model_validate_json(raw)
            except ValidationError:
                raise ValueError('Invalid project bundle receipt (bundle.json). Re-export the project and try again.') from None
            expected = {r.path: r for r in receipt.files}
            if len(expected) != len(receipt.files) or set(names) != set(expected) | {'bundle.json'}:
                raise ValueError('Bundle inventory mismatch.')
            if sum(r.size_bytes for r in receipt.files) > limits.max_bytes:
                raise ValueError('Bundle exceeds its uncompressed byte limit.')
            for name, record in expected.items():
                _name(name)
                info = archive.getinfo(name)
                if info.file_size != record.size_bytes:
                    raise ValueError('Bundle size mismatch: ' + name)
                path = stage / name
                path.parent.mkdir(parents=True, exist_ok=True)
                digest, size = hashlib.sha256(), 0
                with archive.open(info) as source, path.open('xb') as target:
                    while chunk := source.read(1024 * 1024):
                        size += len(chunk)
                        if size > record.size_bytes:
                            raise ValueError('Expanded bundle file exceeds its byte limit.')
                        digest.update(chunk)
                        target.write(chunk)
                if size != record.size_bytes or digest.hexdigest() != record.sha256:
                    raise ValueError('Bundle checksum mismatch: ' + name)
        open_project(stage)
        if any(j['phase'] in {'running', 'invalid'} for j in list_jobs(stage)):
            raise ValueError('Imported bundle contains running or invalid job records.')
        if output.exists():
            raise ValueError('Import output appeared during extraction.')
        stage.rename(output)
    except (zipfile.BadZipFile, RuntimeError) as exc:
        shutil.rmtree(stage, ignore_errors=True)
        raise ValueError("Invalid project archive: " + str(exc)) from exc
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return output

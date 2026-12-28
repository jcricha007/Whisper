"""Portable integrity checks. Hashes detect drift; they are not signatures."""
from __future__ import annotations

from pathlib import Path

from .adapters.su2 import read_su2_config
from .manifest import _canonical_hash
from .models import ExecutionRecord, RunManifest
from .validation import sha256_file


def verify_execution(root: Path) -> dict:
    root = Path(root).resolve()
    execution = ExecutionRecord.model_validate_json((root / 'execution.json').read_text(encoding='utf-8'))
    manifest = RunManifest.model_validate_json((root / 'manifest.json').read_text(encoding='utf-8'))
    errors = []

    def check(ok, message):
        if not ok:
            errors.append(message)

    def artifact_path(base, name):
        relative = Path(name)
        path = base / relative
        if not name or relative.as_posix() != name or relative.is_absolute() or '..' in relative.parts or '\\' in name or not path.resolve().is_relative_to(base) or any(p.is_symlink() for p in [path, *path.parents] if p.is_relative_to(root)):
            raise ValueError('Artifact path escapes the bundle or contains a symbolic link.')
        return path

    def inventory(base, records):
        check(len({r.path for r in records}) == len(records), 'Duplicate recorded artifact paths')
        for record in records:
            path = artifact_path(base, record.path)
            check(path.is_file() and path.stat().st_size == record.size_bytes and sha256_file(path) == record.sha256,
                'Artifact mismatch: ' + str(path.relative_to(root)))

    check(manifest.case_sha256 == _canonical_hash(manifest.case.model_dump(mode='json')), 'Canonical case hash mismatch')
    check(execution.case_sha256 in (None, manifest.case_sha256), 'Execution/case identity mismatch')
    check(execution.manifest_id == manifest.manifest_id, 'Execution/manifest identity mismatch')
    check(execution.geometry_sha256 in (None, manifest.case.geometry.sha256), 'Execution/mesh identity mismatch')
    check(execution.backend == manifest.case.backend == manifest.backend.name, 'Backend identity mismatch')
    inventory(root, execution.output_artifacts)
    input_root = root / (execution.input_snapshot_directory or execution.working_directory)
    if not input_root.resolve().is_relative_to(root):
        raise ValueError('Input snapshot escapes the bundle.')
    inventory(input_root, execution.input_artifacts)
    if execution.schema_version == '1.2':
        check(execution.input_snapshot_directory == 'inputs', 'Missing immutable input snapshot')
        check(all([execution.case_sha256, execution.geometry_sha256, execution.config_path, execution.executable_sha256]), 'Missing version 1.2 execution identities')
        check({p.relative_to(input_root).as_posix() for p in input_root.rglob('*') if p.is_file()} == {r.path for r in execution.input_artifacts}, 'Input snapshot inventory mismatch')
        output_names = {r.path for r in execution.output_artifacts}
        check({'manifest.json', execution.stdout_path, execution.stderr_path} <= output_names, 'Missing required output receipts')
        check({'inputs/' + r.path for r in execution.input_artifacts} <= output_names, 'Missing input snapshot output receipts')
    dimension = 2  # Legacy bundles had only the planar assessment contract.
    if execution.config_path:
        config = artifact_path(input_root, execution.config_path)
        if config.is_file():
            values = read_su2_config(config)
            if not values.get('MESH_FILENAME'):
                check(False, 'Captured configuration has no mesh filename')
                return {'passed': False, 'errors': errors, 'dimension': dimension,
                    'scope': 'recorded file identity and case linkage; no numerical qualification or authenticity signature'}
            mesh = artifact_path(input_root, values['MESH_FILENAME'])
            check(mesh.is_file() and sha256_file(mesh) == manifest.case.geometry.sha256, 'Configured input mesh identity mismatch')
            check(execution.config_path in {r.path for r in execution.input_artifacts} and values.get('MESH_FILENAME') in {r.path for r in execution.input_artifacts}, 'Config or mesh absent from input inventory')
            if mesh.is_file():
                with mesh.open(encoding='utf-8-sig') as stream:
                    for line in stream:
                        if line.split('%', 1)[0].strip().startswith('NDIME'):
                            dimension = int(line.split('=', 1)[1].split('%', 1)[0])
                            break
                check(dimension in (2, 3), 'Unsupported mesh dimension')
    return {'passed': not errors, 'errors': errors, 'dimension': dimension,
        'scope': 'recorded file identity and case linkage; no numerical qualification or authenticity signature'}

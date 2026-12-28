"""Reassessed, compatible-run comparisons; no inferred CFD validation."""
from __future__ import annotations

from pathlib import Path

from .models import RunManifest, ResultStatus
from .su2_results import assess_su2_run


def compare_runs(directories: list[Path]) -> dict:
    if len(directories) < 2:
        raise ValueError('Choose at least two run directories.')
    rows = []
    basis = None
    ids = set()
    for directory in directories:
        result = assess_su2_run(directory)
        if result.status == ResultStatus.FAILED or not all(g.passed for g in result.quality_gates):
            raise ValueError('Every comparison run must pass recorded integrity and preliminary convergence gates.')
        manifest = RunManifest.model_validate_json((directory / 'manifest.json').read_text(encoding='utf-8'))
        case = manifest.case
        # A different mesh/geometry is allowed; normalization and physics must agree.
        current = {'reference': case.reference.model_dump(mode='json'),
            'coordinates': case.geometry.coordinates.model_dump(mode='json'),
            'atmosphere': case.atmosphere.model_dump(mode='json'),
            'flow': case.flow.model_dump(mode='json'), 'recipe': case.physics_recipe,
            'backend_version': result.backend_version,
            'dimension': result.provenance['dimension']}
        if basis is None:
            basis = current
        elif current != basis:
            raise ValueError('Runs have different flow, reference quantities, axes, dimension, backend version or physics recipe.')
        if result.run_id in ids:
            raise ValueError('Comparison contains the same run more than once.')
        ids.add(result.run_id)
        coefficients = result.coefficients.model_dump()
        first = rows[0]['coefficients'] if rows else coefficients
        rows.append({'run_id': result.run_id, 'case_id': case.case_id,
            'mesh_sha256': case.geometry.sha256, 'coefficients': coefficients,
            'delta_from_first': {k: value - first[k] if value is not None and first[k] is not None else None
                for k, value in coefficients.items()}, 'status': result.status.value})
    return {'format': 'whisper-run-comparison', 'schema_version': '1.0', 'basis': basis,
        'runs': rows, 'validation_status': 'unassessed',
        'limitations': ['Each bundle is rechecked and reassessed; hash receipts do not authenticate the producer.',
            'Physics recipe labels are supplied identifiers. Matching labels do not prove identical native numerics.',
            'Differences are not error bars, mesh independence, domain independence or experimental validation.']}

"""Read geometry-bound HELIX force and moment references without importing HELIX."""
import hashlib
import json
import math
from pathlib import Path


def read_step_references(path):
    path = Path(path)
    sidecar = path.with_suffix(path.suffix + '.validation.json')
    if not sidecar.is_file():
        return {}
    if sidecar.stat().st_size > 1024 * 1024:
        raise ValueError('HELIX reference metadata is too large.')
    report = json.loads(sidecar.read_text(encoding='utf-8'))
    if not isinstance(report, dict):
        raise ValueError('Invalid HELIX reference metadata.')
    if 'reference_quantities' not in report:
        return {}
    if (report.get('schema_version') != 1 or report.get('status') != 'passed'
            or report.get('export_type') != 'cfd_single_solid'):
        raise ValueError('HELIX reference metadata is not a completed CFD export.')
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if report.get('sha256') != digest:
        raise ValueError('HELIX reference metadata belongs to a different STEP revision.')
    return reference_values(report['reference_quantities'])


def reference_values(reference):
    """Validate all HELIX references atomically and convert to CFD coordinates."""
    if not isinstance(reference, dict):
        raise ValueError('Invalid HELIX reference quantities.')
    result = {}
    for source, target in (('area_m2', 'REF_AREA'), ('chord_m', 'REF_LENGTH')):
        value = reference.get(source)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError('HELIX reference area and chord must be positive finite values.')
        result[target] = str(value)
    origin = reference.get('moment_reference')
    if not isinstance(origin, dict) or origin.get('frame') not in ('geometry_aru', 'body_frd'):
        raise ValueError('HELIX moment origin needs a supported coordinate frame.')
    point = origin.get('point_m')
    if (not isinstance(point, list) or len(point) != 3
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in point)):
        raise ValueError('HELIX moment origin needs three finite coordinates in metres.')
    # CFD STEP and its mesh use nose-origin X aft, Y right, Z up.
    signs = (-1, 1, -1) if origin['frame'] == 'body_frd' else (1, 1, 1)
    result.update({f'REF_ORIGIN_MOMENT_{axis}': str(value * sign)
                   for axis, value, sign in zip('XYZ', point, signs)})
    return result


def read_geometry_references(path):
    """Explicit import from HELIX's JSON + CSV export; mesh match is user-reviewed."""
    with Path(path).open('rb') as stream:
        data = stream.read(32 * 1024 * 1024 + 1)
    if len(data) > 32 * 1024 * 1024:
        raise ValueError('HELIX geometry JSON exceeds the 32 MiB reference-import limit.')
    report = json.loads(data.decode('utf-8-sig'))
    if (not isinstance(report, dict) or report.get('schema_version') != 1
            or report.get('units') != 'm' or not isinstance(report.get('metadata'), dict)):
        raise ValueError('Choose the geometry JSON created by HELIX JSON + CSV export.')
    return reference_values(report['metadata'].get('reference_quantities'))


def apply_step_references(host, path):
    """Update all five fields only after metadata and STEP identity validate."""
    references = read_step_references(path)
    if references:
        for key, value in references.items():
            host._run3d_variables[key].set(value)
        host.run3d_frame.prepared = None
        host.run3d_frame.message.set('Reference area, mean aerodynamic chord and moment origin filled from the linked HELIX export. Review or edit before running.')
    return bool(references)

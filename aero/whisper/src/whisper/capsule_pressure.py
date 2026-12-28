"""Pressure-source admission for preserved Windows runs, without canonical conversion.

The original capsule stays execution evidence. Pressure release is a separate,
replayable assessment of that evidence and never rewrites its receipt.
"""
import json

from .captured_project_setup import _read
from .legacy_capsule import inspect_capsule, strict_assignments
from .su2_results import parse_su2_history, spatial_history_gates


def source_context(root, criteria, *, checkpoint=lambda: None):
    report = inspect_capsule(root, checkpoint=checkpoint)
    if report['execution'] != 'completed' or report['integrity'] != 'passed':
        raise ValueError('Pressure release requires a completed, integrity-verified Windows capsule.')
    record = json.loads(_read(root/'admission.json', 1024*1024))
    config = strict_assignments(_read(root/'inputs/case.cfg', 256*1024))
    if (config.get('SOLVER') != 'EULER' or config.get('TIME_DOMAIN') != 'NO'
            or config.get('SYSTEM_MEASUREMENTS') != 'SI'
            or config.get('REF_DIMENSIONALIZATION') != 'DIMENSIONAL'
            or record['context'].get('confirmed_mesh_frame') is not True):
        raise ValueError('Pressure transfer supports confirmed SI steady Euler capsules only.')
    receipt = json.loads(_read(root/'receipt.json', 1024*1024))
    names = receipt['evidence_sha256']
    required = {'native_case/history.csv', 'native_case/surface_flow.csv'}
    if not isinstance(names, dict) or not required <= names.keys():
        raise ValueError('Captured native history and surface_flow.csv are required for pressure transfer.')
    history_path = root/'native_case/history.csv'
    history = parse_su2_history(history_path, dimension=3)
    if any(b <= a for a, b in zip(history.iterations, history.iterations[1:])):
        raise ValueError('Pressure history must have strictly increasing iterations.')
    tail = min(criteria.tail_window, len(history.iterations))
    checks = {
        'minimum_history_rows': len(history.iterations) >= criteria.min_rows,
        'final_density_residual': history.density_residuals[-1] <= criteria.max_final_density_residual,
        'density_residual_drop': history.density_residuals[0]-history.density_residuals[-1] >= criteria.min_density_residual_drop,
        'lift_tail_stability': max(history.lifts[-tail:])-min(history.lifts[-tail:]) <= criteria.max_lift_tail_span,
        'drag_tail_stability': max(history.drags[-tail:])-min(history.drags[-tail:]) <= criteria.max_drag_tail_span,
    }
    checks.update({gate.name: gate.passed for gate in spatial_history_gates(config, history_path, history, criteria)})
    checkpoint()
    return dict(config=config, failed=[name for name, passed in checks.items() if not passed],
                roles=record['context']['roles'], receipt_sha256=report['receipt_sha256'],
                names=set(names) | {'receipt.json'})

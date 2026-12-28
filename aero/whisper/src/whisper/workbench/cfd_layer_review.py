"""Read-only near-wall mesh review; inventory never substitutes for layer evidence."""
import json
from pathlib import Path

from .cfd_transfer import digest, inspect_3d_mesh


def review_su2_mesh(path, *, checkpoint=lambda: None, walls=(), requested=None,
                    unit="m", plan=None, table=None):
    """Inspect existing topology and inventory cells in one parser pass.

    Prism/hexahedral presence cannot establish wall adjacency, stack direction,
    achieved first-cell height, coverage, quality or solved y+.
    """
    path = Path(path).expanduser().resolve()
    if not path.is_file() or path.suffix.lower() != '.su2':
        raise ValueError('Choose an existing ASCII SU2 mesh.')
    before = digest(path)
    checkpoint()
    geometry = None
    if walls:
        try:
            from .cfd_layer_coverage import WallGeometry
        except ImportError as exc:
            raise ValueError("Install the CFD extra with NumPy to measure prism coverage.") from exc
        geometry = WallGeometry(walls, requested, unit, plan)
    elif table is not None or plan is not None or requested is not None:
        raise ValueError("Select the exact wall markers to assess layer coverage.")
    topology = inspect_3d_mesh(path, with_cell_types=True, geometry=geometry, checkpoint=checkpoint)
    volumes = topology.pop('cell_types')
    report = {
        'kind': 'whisper-external-layer-review-v1', 'source_kind': 'su2_mesh',
        'source': str(path), 'source_sha256': before, 'topology': topology,
        'cell_types': volumes,
        'checks': [
            {'gate': 'topology', 'status': 'passed', 'title': 'SU2 topology inventory',
             'action': 'Topology parsed. Signed cell quality and physical adequacy remain unmeasured.'},
            {'gate': 'wall_layers', 'status': 'not_assessed', 'title': 'Wall layer coverage and growth',
             'action': 'Acquire native wall-adjacent stack coverage, achieved spacing/growth and quality evidence. Prism or hexahedron counts alone do not prove layers.'},
            {'gate': 'quality', 'status': 'not_assessed', 'title': 'Cell quality',
             'action': 'Review native positive-volume, skewness and non-orthogonality reports from the external mesher.'},
            {'gate': 'y_plus', 'status': 'not_assessed', 'title': 'Solved wall y+',
             'action': 'Load wall output after a converged viscous solve and compare measured y+ with the selected wall treatment.'},
        ],
        'numerical_qualification': 'not_assessed', 'physical_validation': 'not_assessed',
        'scope': 'Read-only external mesh inventory. Does not set Run inputs, change admission, generate layers, or convert OpenFOAM to SU2.',
    }
    if geometry is not None:
        report['coverage'], checks = geometry.measure(topology, table, checkpoint)
        report['checks'] = [checks.get(row['gate'], row) for row in report['checks']]
        report['scope'] = ('Selected SU2 walls only. Projected prism and hex columns with optional wall samples. '
                           'Quality, convergence and solver admission require separate checks.')
    checkpoint()
    if digest(path) != before:
        raise ValueError('Mesh changed during review; wait for the writer and review again.')
    return report


def review_native_capture(path):
    """Replay existing sealed M6 mesh/flow evidence, preserving all source gates."""
    from whisper.qualification.wing_readiness import review_wing_readiness
    path = Path(path).expanduser().resolve()
    report = review_wing_readiness(path)
    return {'kind': 'whisper-external-layer-review-v1', 'source_kind': 'native_m6_capture',
            'source': str(path), 'checks': report['checks'], 'span_regions': report['span_regions'],
            'mesh_screening': report['mesh_screening'], 'evidence_errors': report['evidence_errors'],
            'source_receipt_sha256': report['source_receipt_sha256'],
            'numerical_qualification': report['numerical_qualification'],
            'physical_validation': report['physical_validation'], 'native_review': report,
            'scope': 'Replayed native M6 capture evidence. These case-specific layer/quality/y+ gates do not qualify arbitrary imported meshes or establish an OpenFOAM-to-SU2 conversion.'}


def export_review(report, target):
    """Create a review snapshot without modifying source mesh/capture evidence."""
    target = Path(target).expanduser().resolve()
    source = Path(report['source']).resolve()
    if target == source or (source.is_dir() and target.is_relative_to(source)):
        raise ValueError('Save the review outside the source evidence.')
    # A snapshot records the reviewed identity; it is not a portable source capture.
    with target.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return target

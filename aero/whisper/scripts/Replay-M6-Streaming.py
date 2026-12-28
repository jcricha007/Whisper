"""Replay existing sealed M6 captures without rerunning or modifying the meshes."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import time

from whisper.qualification.capture import verify
from whisper.qualification.wing_fields import wall_evidence
from whisper.qualification import mesh_stream, openfoam_walls, wing_fields


def digest(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(args.snapshot.resolve()):
        parser.error('Output must be outside the read-only source snapshot.')
    # Require the original complete snapshot inventory, not copied mesh files.
    snapshot_identity = digest(args.snapshot/'receipt.json')
    verify(args.snapshot)
    args.output.mkdir(parents=True, exist_ok=False)
    records = []
    for name in ('level-6-medial-axis', 'level-6-displacement-laplacian'):
        capture = args.snapshot/'attempts'/name/'attempt-001/capture'
        capture_identity = digest(capture/'receipt.json')
        receipt = verify(capture)
        started = time.perf_counter()
        report = wall_evidence(capture/'case')
        elapsed = time.perf_counter() - started
        verify(capture)
        if digest(capture/'receipt.json') != capture_identity:
            raise ValueError('Source capture receipt changed during replay.')
        rows = report.pop('rows')
        report['rows_omitted'] = len(rows)
        report['rows_sha256'] = hashlib.sha256(
            json.dumps(rows, sort_keys=True, separators=(',', ':')).encode()
        ).hexdigest()
        report['source_receipt_sha256'] = capture_identity
        report['mesh_source_sha256'] = {
            name: value for name, value in receipt['artifacts'].items()
            if name.startswith('case/constant/polyMesh/')
            and name.rsplit('/', 1)[-1] in {'points', 'faces', 'owner', 'neighbour', 'boundary'}
        }
        (args.output/(name+'.json')).write_text(json.dumps(report, indent=2)+'\n')
        records.append({'case': name, 'elapsed_seconds': elapsed,
                        'native_faces': report['native_wall_faces'],
                        'measured_faces': report['measured_wall_faces'],
                        'geometry_issues': len(report['geometry_issues']),
                        'coverage_complete': report['coverage_complete'],
                        'layer_area_fraction': report['regions'][0]['layer_area_fraction'],
                        'passed': report['passed']})
        print(json.dumps(records[-1]), flush=True)
    verify(args.snapshot)
    if digest(args.snapshot/'receipt.json') != snapshot_identity:
        raise ValueError('Source snapshot receipt changed during replay.')
    acceptance = {
        'scope': 'Read-only replay of existing sealed native M6 level6 meshes. No new CFD run.',
        'snapshot_receipt_sha256': snapshot_identity,
        'replay_script_sha256': digest(Path(__file__)),
        'python': platform.python_version(), 'platform': platform.platform(),
        'source_sha256': {Path(m.__file__).name: digest(Path(m.__file__))
                          for m in (mesh_stream, openfoam_walls, wing_fields)},
        'cases': records, 'scientific_thresholds_changed': False,
        'numerical_qualification': 'blocked', 'physical_validation': 'not_assessed',
        'limitations': [
            'The legacy wall staging command and field/log readers retain their 32 MiB file limit.',
            'This mesh-only replay does not measure solved yPlus or first-cell height.',
            'Unsupported wall geometry remains excluded and blocks complete coverage.',
            'Layer, shock, wake, grid and domain qualification remain open.',
        ],
    }
    (args.output/'acceptance.json').write_text(json.dumps(acceptance, indent=2)+'\n')


if __name__ == '__main__':
    main()

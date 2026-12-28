"""Reproduce real mesh-only layer trials; exit zero does not imply mesh acceptance."""
import argparse
import json
from pathlib import Path

import trimesh

from whisper.workbench.cfd_layer_generate import LayerMeshSettings, generate_layer_mesh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--step', type=Path, help='Optional single-solid STEP in millimetres')
    parser.add_argument('--refinement', choices=('adaptive', 'uniform'), default='adaptive')
    parser.add_argument('--shape', choices=('both', 'sphere', 'box'), default='both')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    shapes = [('box', trimesh.creation.box(extents=(1, .5, .5))),
              ('sphere', trimesh.creation.icosphere(subdivisions=3, radius=.5))]
    rows = []
    for name, mesh in shapes:
        if args.shape not in ('both', name):
            continue
        source = args.output / (name + '.stl')
        mesh.export(source)
        result = generate_layer_mesh(source, args.output / name, LayerMeshSettings(refinement=args.refinement), progress=print)
        rows.append({'fixture': name, **{key: result[key] for key in
            ('source_sha256', 'settings', 'status', 'layers', 'mesh_quality', 'physical_validation')}})
    if args.step:
        result = generate_layer_mesh(args.step, args.output / 'step', LayerMeshSettings(unit='mm', first_layer_m=.001, refinement=args.refinement), progress=print)
        rows.append({'fixture': 'step', **{key: result[key] for key in
            ('source_sha256', 'settings', 'status', 'layers', 'mesh_quality', 'physical_validation')}})
    (args.output / 'smoke-summary.json').write_text(json.dumps(rows, indent=2) + '\n')
    print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()

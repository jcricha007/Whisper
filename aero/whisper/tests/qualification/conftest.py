"""Manufactured exports test the evidence pipeline, never CFD accuracy."""
import csv
import hashlib
import json
from pathlib import Path

import pytest

from whisper.qualification import catalog as catalog_module
from whisper.qualification.capture import capture_benchmark, capture_run
from whisper.qualification.catalog import catalog


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2)+'\n')


def write_csv(path, columns, rows):
    with path.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


@pytest.fixture
def sources(tmp_path, monkeypatch):
    """Use deliberately synthetic pinned assets in offline unit tests only."""
    root = tmp_path/'mirror'
    for key, definition in catalog_module._CASES.items():
        assets = []
        for i, source in enumerate(definition['assets']):
            data = f'SOFTWARE FIXTURE {key} {i}\n'.encode()
            asset = {**source, 'sha256': hashlib.sha256(data).hexdigest()}
            path = root/asset['path']
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            assets.append(asset)
        monkeypatch.setitem(definition, 'assets', assets)
    return root


@pytest.fixture
def exported(tmp_path):
    counter = 0
    def create(*, benchmark='tmr-flatplate-sa', cells=1000, qoi=1.16, mutate=None):
        nonlocal counter
        counter += 1
        root = tmp_path/f'export-{counter}'
        root.mkdir()
        definition = catalog(benchmark)
        dim = definition['dimension']
        files = {name: name+'.data' for name in ['geometry', 'mesh', 'native_config', 'mesh_metrics',
                 'execution', 'history', 'wall_inventory', 'wall_samples']}
        (root/files['geometry']).write_text('SOFTWARE FIXTURE geometry '+benchmark)
        (root/files['mesh']).write_text('SOFTWARE FIXTURE mesh '+str(cells))
        (root/files['native_config']).write_text('SOFTWARE FIXTURE config cells='+str(cells))
        write_json(root/files['mesh_metrics'], {'dimension': dim, 'cells': cells, 'measure': 1,
                   'minimum_cell_measure': .1/cells, 'maximum_nonorthogonality_deg': 25, 'maximum_skewness': .5})
        write_json(root/files['execution'], {'exit_code': 0, 'solver_name': 'manufactured',
                   'solver_version': 'test', 'command': ['no-solver-was-run']})
        write_csv(root/files['history'], ['iteration', 'residual_norm', 'qoi', 'mass_imbalance_fraction'],
                  [(i, max(1e-7, 10**(-i/4)), qoi+(0.1 if i < 30 else 0), .00001) for i in range(80)])
        centers = [(a+b)/2 for a,b in zip(definition['wall_bins'], definition['wall_bins'][1:])]
        write_csv(root/files['wall_inventory'], ['patch', 'face_id', 'area_m2', 'x_over_l', 'eta'],
                  [('surface', i, 1, center if dim == 2 else .5, center if dim == 3 else 0) for i,center in enumerate(centers)])
        write_csv(root/files['wall_samples'], ['patch', 'face_id', 'y_plus', 'first_cell_height_m', 'layer_count'],
                  [('surface', i, .5, .00001, 12) for i in range(len(centers))])
        request = {'benchmark': benchmark, 'purpose': 'software_fixture', 'producer': 'unit-test fixture',
                   'export_method': 'manufactured tables; no CFD or mesher execution',
                   'solver': {'name': 'manufactured', 'version': 'test', 'turbulence_model': 'SA',
                              'spatial_scheme': 'manufactured', 'formal_order': 2},
                   'conditions': definition['conditions'], 'references': {'area_m2': 1, 'length_m': 1},
                   'frame': 'test SI, x streamwise, y spanwise, z normal',
                   'geometry_variant': definition['geometry_variant'], 'domain_bounds_m': [0,1,0,1,0,1],
                   'refinement_family': 'manufactured uniform', 'refinement_description': str(cells),
                   'refined_axes': ['x','y'] if dim == 2 else ['x','y','z'], 'qoi': 'manufactured dimensionless scalar',
                   'walls': {'required_patches': ['surface']}, 'files': files}
        if mutate:
            mutate(request, root)
        path = root/'request.json'
        write_json(path, request)
        return path
    return create


@pytest.fixture
def study_input(tmp_path, sources, exported):
    def create(*, values=(1.16,1.04,1.01), mutate=None, benchmark='tmr-flatplate-sa'):
        root = tmp_path/('inputs-'+str(len(list(tmp_path.glob('inputs-*')))))
        root.mkdir()
        capture_benchmark(benchmark, root/'benchmark', sources=sources)
        for i, (name, cells, qoi) in enumerate(zip(['coarse','medium','fine'], [1000,4000,16000] if benchmark == 'tmr-flatplate-sa' else [1000,8000,64000], values)):
            path = exported(benchmark=benchmark, cells=cells, qoi=qoi,
                            mutate=(lambda req, p: mutate(i, req, p)) if mutate else None)
            capture_run(path, root/name)
        path = root/'study.json'
        write_json(path, {'coarse': 'coarse', 'medium': 'medium', 'fine': 'fine', 'benchmark_capture': 'benchmark'})
        return path
    return create

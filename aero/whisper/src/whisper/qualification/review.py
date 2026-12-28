"""Recompute gates from full exported wall and iteration tables, not cached flags."""
import csv
import math
from pathlib import Path
from statistics import fmean

from .capture import check_cancel, local, read_json, read_run
from .catalog import catalog
from .models import ExportedExecution, MeshMetrics


def table(path, columns, cancel=None):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = csv.DictReader(stream)
        if rows.fieldnames != columns:
            raise ValueError(f'{path.name}: expected CSV columns {columns}')
        count = 0
        for row in rows:
            if None in row or any(v is None or not v.strip() for v in row.values()):
                raise ValueError('Incomplete CSV row: '+path.name)
            if count % 1024 == 0:
                check_cancel(cancel)
            count += 1
            if count > 2_000_000:
                raise ValueError('Export exceeds the row bound.')
            yield row
        if count == 0:
            raise ValueError('Empty CSV evidence: '+path.name)


def number(value, *, minimum=None, maximum=None):
    v = float(value)
    if not math.isfinite(v) or (minimum is not None and v < minimum) or (maximum is not None and v > maximum):
        raise ValueError('Nonfinite or out-of-range exported value: '+str(value))
    return v


def whole(value, minimum=0):
    v = int(value)
    if v < minimum or str(v) != value.strip():
        raise ValueError('Expected an exported integer: '+value)
    return v


def wall_checks(root, request, *, mesh_sha256, mesh_cells, cancel=None):
    case = catalog(request.benchmark)
    if case['dimension'] == 2 and request.walls.tip_patches:
        raise ValueError('Flat-plate walls cannot declare tip-only patches.')
    inventory = {}
    for row in table(local(root, request.files.wall_inventory),
                     ['patch', 'face_id', 'area_m2', 'x_over_l', 'eta'], cancel):
        key = row['patch'], row['face_id']
        if key in inventory:
            raise ValueError('Duplicate wall inventory face: '+str(key))
        area = number(row['area_m2'], minimum=0)
        if area == 0:
            raise ValueError('Wall inventory areas must be positive.')
        inventory[key] = {'area': area, 'x_over_l': number(row['x_over_l'], minimum=0, maximum=1),
                          'eta': number(row['eta'], minimum=0, maximum=1)}
    structured = request.walls.mesh_family == 'single_block_structured'
    columns = (['patch', 'face_id', 'y_plus', 'first_cell_height_m',
                'wall_normal_cells_to_opposite_boundary'] if structured else
               ['patch', 'face_id', 'y_plus', 'first_cell_height_m', 'layer_count'])
    known = None
    expected_structured = None
    if structured:
        from .structured_wall import KNOWN, _parse_grid
        known = KNOWN.get(mesh_sha256)
        if (known is None or case['dimension'] != 2 or len(request.walls.required_patches) != 1
                or mesh_cells != (known['i_nodes']-1)*(known['j_nodes']-1)):
            raise ValueError('Structured wall admission requires an exact pinned 2-D grid identity and cell count.')
        ni,nj,points=_parse_grid(local(root,request.files.mesh).read_bytes())
        if (ni,nj)!=(known['i_nodes'],known['j_nodes']):
            raise ValueError('Structured wall grid dimensions differ from the pinned mapping.')
        j=known['wall_row'];start=known['wall_start_node'];stop=known['wall_stop_node']
        x0=points[j][start][0];x1=points[j][stop-1][0]
        if x1<=x0: raise ValueError('Pinned structured wall coordinates are not streamwise increasing.')
        expected_structured={
            (known['wall_name'],f'structured:{i}:{i+1}'):{
                'area':math.dist(points[j][i],points[j][i+1]),
                'x_over_l':(((points[j][i][0]+points[j][i+1][0])/2)-x0)/(x1-x0),
                'eta':0.0}
            for i in range(start,stop-1)}
    samples = {}
    for row in table(local(root, request.files.wall_samples), columns, cancel):
        key = row['patch'], row['face_id']
        if key in samples:
            raise ValueError('Duplicate wall sample face: '+str(key))
        height = number(row['first_cell_height_m'], minimum=0)
        if height == 0:
            raise ValueError('First-cell heights must be positive metres.')
        samples[key] = {'y_plus': number(row['y_plus'], minimum=0), 'height': height,
                        'construction_cells': whole(row['wall_normal_cells_to_opposite_boundary']) if structured
                                              else whole(row['layer_count'])}
    if set(samples) != set(inventory):
        raise ValueError('Wall samples must exactly cover the mesh-exported face inventory; probes cannot qualify a wall.')
    if {k[0] for k in inventory} != set(request.walls.required_patches):
        raise ValueError('Wall inventory must include exactly the declared physical wall patches.')
    if structured and (set(inventory)!=set(expected_structured)
            or any(not math.isclose(inventory[key][field],expected_structured[key][field],rel_tol=1e-10,abs_tol=1e-12)
                   for key in inventory for field in ('area','x_over_l','eta'))
            or any(sample['construction_cells'] != known['j_nodes']-1 for sample in samples.values())):
        raise ValueError('Structured wall faces or wall-normal rows differ from the pinned grid mapping.')
    low, high = (0, 1) if request.walls.treatment == 'wall_resolved' else (30, 300)
    bins, axis = case['wall_bins'], case['wall_axis']

    def summarize(keys, label):
        area = sum(inventory[k]['area'] for k in keys)
        required = (request.walls.minimum_wall_normal_cells if structured else request.walls.minimum_layers)
        valid = [k for k in keys if low <= samples[k]['y_plus'] <= high
                 and samples[k]['construction_cells'] >= required]
        fraction = sum(inventory[k]['area'] for k in valid)/area if area else 0
        ys = sorted((samples[k]['y_plus'], inventory[k]['area']) for k in keys)
        def percentile(f):
            total = 0
            for y, a in ys:
                total += a
                if total >= f*area:
                    return y
            return None
        return {'region': label, 'faces': len(keys), 'area_m2': area,
                'compliant_area_fraction': fraction,
                'passed': bool(keys) and fraction >= request.walls.minimum_area_fraction,
                'y_plus_min': ys[0][0] if ys else None, 'y_plus_max': ys[-1][0] if ys else None,
                'y_plus_area_p50': percentile(.5), 'y_plus_area_p95': percentile(.95),
                'minimum_prismatic_layers': (None if structured else
                    min((samples[k]['construction_cells'] for k in keys), default=None)),
                'minimum_layers': (None if structured else
                    min((samples[k]['construction_cells'] for k in keys), default=None)),
                'minimum_wall_normal_cells_to_opposite_boundary': (min(
                    (samples[k]['construction_cells'] for k in keys), default=None) if structured else None),
                'first_cell_height_m_min': min((samples[k]['height'] for k in keys), default=None),
                'first_cell_height_m_max': max((samples[k]['height'] for k in keys), default=None)}

    regions = [summarize(list(inventory), 'all_walls')]
    for patch in request.walls.required_patches:
        keys = [k for k in inventory if k[0] == patch]
        regions.append(summarize(keys, patch))
        for start, stop in zip(bins, bins[1:]):
            if patch in request.walls.tip_patches and stop != 1:
                continue
            region = [k for k in keys if start <= inventory[k][axis] < stop
                      or (stop == 1 and inventory[k][axis] == 1)]
            regions.append(summarize(region, f'{patch}:{axis}=[{start},{stop}{"]" if stop == 1 else ")"}'))
    return {'passed': all(r['passed'] for r in regions), 'treatment': request.walls.treatment,
            'mesh_family': request.walls.mesh_family,
            'y_plus_band': [low, high], 'minimum_area_fraction': request.walls.minimum_area_fraction,
            'minimum_layers_required': None if structured else request.walls.minimum_layers,
            'minimum_wall_normal_cells_required': request.walls.minimum_wall_normal_cells if structured else None,
            'structured_grid_provenance': ('catalog_bound' if structured else 'not_applicable'),
            'row_count_is_prismatic_layer_count': False if structured else None, 'regions': regions,
            'inventory_authenticity': 'exporter_review_required'}


def iteration_checks(root, request, *, cancel=None):
    rows = []
    previous = -1
    for row in table(local(root, request.files.history),
                     ['iteration', 'residual_norm', 'qoi', 'mass_imbalance_fraction'], cancel):
        iteration = whole(row['iteration'])
        if iteration <= previous:
            raise ValueError('History iterations must be strictly increasing.')
        previous = iteration
        rows.append((number(row['residual_norm'], minimum=0), number(row['qoi']),
                     abs(number(row['mass_imbalance_fraction']))))
    policy = request.iterations
    if len(rows) < 2*policy.tail_samples:
        raise ValueError('Need at least twice the requested tail samples to assess convergence.')
    tail = rows[-policy.tail_samples:]
    mean = fmean(r[1] for r in tail)
    qoi_range = (max(r[1] for r in tail)-min(r[1] for r in tail))/max(abs(mean), 1e-12)
    if not math.isfinite(qoi_range):
        raise ValueError('Exported QoI range overflows finite assessment.')
    residual = max(r[0] for r in tail)
    decades = math.log10(max(rows[0][0], 1e-300))-math.log10(max(residual, 1e-300))
    imbalance = max(r[2] for r in tail)
    gates = {'residual_absolute': residual <= policy.maximum_residual_norm,
             'residual_reduction': decades >= policy.minimum_residual_decades,
             'qoi_stability': qoi_range <= policy.maximum_relative_qoi_range,
             'mass_conservation': imbalance <= policy.maximum_mass_imbalance_fraction}
    return {'passed': all(gates.values()), 'gates': gates, 'samples': len(rows),
            'tail_samples': len(tail), 'qoi_mean': mean, 'relative_qoi_range': qoi_range,
            'maximum_tail_residual': residual, 'residual_decades': decades,
            'maximum_tail_mass_imbalance_fraction': imbalance}


def review_run(root, *, cancel=None):
    root = Path(root).absolute()
    check_cancel(cancel)
    request, receipt = read_run(root)
    case = catalog(request.benchmark)
    if request.geometry_variant != case['geometry_variant'] or any(
            request.conditions.get(k) != v for k, v in case['conditions'].items()):
        raise ValueError('Run geometry/conditions do not match the selected benchmark definition.')
    if case['required_turbulence_model'] and request.solver.turbulence_model != case['required_turbulence_model']:
        raise ValueError('Selected flat-plate references require the declared SA model.')
    mesh = MeshMetrics.model_validate(read_json(local(root, request.files.mesh_metrics)))
    b = request.domain_bounds_m
    measure = math.prod(b[i+1]-b[i] for i in (0, 2, 4)[:mesh.dimension])
    if (mesh.dimension != case['dimension'] or len(request.refined_axes) != mesh.dimension
            or (mesh.dimension == 2 and set(request.refined_axes) != {'x', 'y'})
            or not math.isclose(measure, mesh.measure, rel_tol=1e-8)):
        raise ValueError('Exported mesh dimension/domain measure or refined axes disagree with the case.')
    if mesh.minimum_cell_measure > mesh.measure/mesh.cells*(1+1e-8):
        raise ValueError('Minimum cell measure exceeds the exported average cell measure.')
    execution = ExportedExecution.model_validate(read_json(local(root, request.files.execution)))
    if (execution.solver_name, execution.solver_version) != (request.solver.name, request.solver.version):
        raise ValueError('Exported execution solver identity differs from the request.')
    iterations = iteration_checks(root, request, cancel=cancel)
    walls = wall_checks(root, request, mesh_sha256=receipt['artifacts']['files/mesh'],
                        mesh_cells=mesh.cells, cancel=cancel)
    gates = {'execution_exit_zero': execution.exit_code == 0,
             'mesh_quality': mesh.maximum_nonorthogonality_deg <= 70 and mesh.maximum_skewness <= 4,
             'iterations': iterations['passed'], 'walls': walls['passed']}
    return {'format': 'whisper-benchmark-review', 'benchmark': request.benchmark,
            'purpose': request.purpose, 'integrity': 'passed', 'gates': gates,
            'exported_evidence_checks': 'passed' if all(gates.values()) else 'failed',
            'source_authenticity': 'exporter_review_required', 'mesh': mesh.model_dump(),
            'iterations': iterations, 'walls': walls,
            'mesh_sha256': receipt['artifacts']['files/mesh'],
            'geometry_sha256': receipt['artifacts']['files/geometry'],
            'reference_comparison': 'not_assessed', 'physical_validation': 'not_assessed'}

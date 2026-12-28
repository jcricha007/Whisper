"""Exactly three captured grids with separate numerical and external GCI gates."""
import math
from pathlib import Path
import shutil

from whisper.service import write_json
from .capture import check_cancel, copy_file, fresh, local, read_json, read_run, seal, verify, verify_benchmark
from .models import StudyRequest
from .review import review_run
from . import pygcs


def _admit(root, request, *, cancel=None):
    roots = [local(root, getattr(request, n)) for n in ('coarse', 'medium', 'fine')]
    runs = [read_run(p)[0] for p in roots]
    reports = [review_run(p, cancel=cancel) for p in roots]
    verify_benchmark(local(root, request.benchmark_capture), runs[0].benchmark)
    # Exporter declarations are captured, not inferred from a mesh or a cached
    # "passed" field. Authenticity/model/refinement audits remain explicit work.
    def invariants(run):
        return run.model_dump(exclude={'files', 'producer', 'export_method', 'refinement_description'})
    compatibility = all(invariants(run) == invariants(runs[0]) for run in runs[1:])
    same_geometry = len({r['geometry_sha256'] for r in reports}) == 1
    distinct_meshes = len({r['mesh_sha256'] for r in reports}) == 3
    cells = [r['mesh']['cells'] for r in reports]
    dimension = reports[0]['mesh']['dimension']
    ratios = [(cells[i+1]/cells[i])**(1/dimension) for i in (0, 1)]
    ordered = cells[0] < cells[1] < cells[2] and min(ratios) >= request.minimum_refinement_ratio
    qoi = [r['iterations']['qoi_mean'] for r in reports]
    differences = [qoi[i+1]-qoi[i] for i in (0, 1)]
    scale = max(1, *map(abs, qoi))
    monotonic = differences[0]*differences[1] > 0 and min(map(abs, differences)) > 1e-12*scale
    nonzero = min(map(abs, qoi)) > 1e-12*scale
    gates = {'same_declared_problem': compatibility, 'same_geometry': same_geometry,
             'distinct_meshes': distinct_meshes, 'ordered_refinement': ordered,
             'all_run_checks': all(r['exported_evidence_checks'] == 'passed' for r in reports),
             'monotonic_nonzero_differences': monotonic, 'nonzero_qoi': nonzero}
    inputs = {'dimension': dimension, 'simulation_order': runs[0].solver.formal_order,
              'volume': reports[0]['mesh']['measure'], 'cells': list(reversed(cells)),
              'solution': list(reversed(qoi))}
    return gates, reports, inputs, ratios


def _assess(root, request, *, cancel=None):
    gates, reports, inputs, ratios = _admit(root, request, cancel=cancel)
    analysis = {'accepted': False, 'reason': 'Run/refinement admission failed; external analysis was not run.'}
    gci_gates = {'external_result_accepted': False, 'fine_gci': False, 'asymptotic_range': False}
    if all(gates.values()):
        analysis = pygcs.inspect_result(root/'pygcs', inputs, maximum_order=request.maximum_observed_order)
        gci_gates['external_result_accepted'] = analysis['accepted']
        if analysis['accepted']:
            values = analysis['native']['values']
            gci_gates['fine_gci'] = values['gci'][0] <= request.maximum_fine_gci_fraction
            gci_gates['asymptotic_range'] = abs(values['asymptotic_gci']-1) <= request.maximum_asymptotic_deviation
    return {'format': 'whisper-three-grid-review', 'purpose': reports[0]['purpose'],
            'integrity': 'passed', 'admission_gates': gates, 'gci_gates': gci_gates,
            'exported_study_checks': 'passed' if all(gates.values()) and all(gci_gates.values()) else 'failed',
            'refinement_ratios_coarse_to_fine': ratios, 'inputs_fine_to_coarse': inputs,
            'runs_coarse_to_fine': reports, 'analysis': analysis,
            'source_authenticity': 'exporter_review_required', 'refinement_topology_review': 'required',
            'reference_comparison': 'not_assessed', 'domain_sensitivity': 'not_assessed',
            'physical_validation': 'not_assessed'}


def run_study(request_path, output, *, cancel=None):
    request_path = Path(request_path).absolute()
    request = StudyRequest.model_validate(read_json(request_path))
    source_roots = [local(request_path.parent, getattr(request, n)) for n in ('coarse', 'medium', 'fine', 'benchmark_capture')]
    if len({p.resolve() for p in source_roots[:3]}) != 3:
        raise ValueError('Supply three different captured run folders.')
    for source in source_roots:
        verify(source)
    root = Path(output).absolute()
    if any(root.is_relative_to(source) for source in source_roots):
        raise ValueError('Study output cannot be inside an input capture.')
    root = fresh(root)
    shutil.copyfile(request_path, root/'source-request.json')
    for name, source in zip(('coarse', 'medium', 'fine', 'benchmark_capture'), source_roots):
        check_cancel(cancel)
        destination = root/name
        shutil.copytree(source, destination, symlinks=True,
                        copy_function=lambda src,dst:copy_file(Path(src), Path(dst), cancel))
        verify(destination)
        if read_json(destination/'receipt.json') != read_json(source/'receipt.json'):
            raise ValueError('Source capture changed during study capture.')
        setattr(request, name, name)
    write_json(root/'study.json', request.model_dump(mode='json'))
    gates, _, inputs, _ = _admit(root, request, cancel=cancel)
    if all(gates.values()):
        folder = root/'pygcs'
        folder.mkdir()
        pygcs.execute(inputs, folder, timeout_seconds=request.timeout_seconds, cancel=cancel)
    report = _assess(root, request, cancel=cancel)
    write_json(root/'report.json', report)
    seal(root, 'three-grid-study')
    return report


def review_study(root, *, cancel=None):
    """Offline replay of raw evidence and recorded external output; no execution."""
    root = Path(root).absolute()
    verify(root, 'three-grid-study')
    request = StudyRequest.model_validate(read_json(root/'study.json'))
    original = StudyRequest.model_validate(read_json(root/'source-request.json'))
    paths = {'coarse', 'medium', 'fine', 'benchmark_capture'}
    if (request.model_dump(exclude=paths) != original.model_dump(exclude=paths)
            or any(getattr(request, n) != n for n in paths)):
        raise ValueError('Unexpected captured study request.')
    return _assess(root, request, cancel=cancel)

"""Admission and owned execution for external pyGCS 1.1.1; no internal GCI solver."""
import hashlib
import importlib.metadata
import importlib.util
import json
import math
from pathlib import Path
import sys

from whisper.execution import run_process
from whisper.service import write_json
from .capture import fresh, read_json, seal

VERSION = '1.1.1'
# PyPI 1.1.1 Python sources, normalizing CRLF only. Never patch the algorithm.
SOURCE_HASHES = {
    '__init__.py': '1cbd6599626cc66c30b5dd193c7ea12cde41575e7918d8cf052b4f1b3b8ea214',
    'GCI.py': 'e54c9e2ea464befdacfcd74c65a08ee4e09cf858fc0fd4163eb06dd84bb94180',
    'GCS.py': 'f038441b31bef31056b63fb667ece1306e21d8e20b63b16cbf05a16b39cc8cfa',
}
KEYS = ['apparent_order', 'gci', 'asymptotic_gci', 'extrapolated_value', 'refinement_ratio']


def _worker(root):
    if importlib.metadata.version('pyGCS') != VERSION:
        raise ValueError('Install the admitted external component: pip install -e ".[qualification]"')
    package = Path(importlib.metadata.distribution('pyGCS').locate_file('pyGCS')).resolve()
    spec = importlib.util.find_spec('pyGCS')
    if spec is None or Path(spec.origin).resolve() != package/'__init__.py':
        raise ValueError('The importable pyGCS package differs from the admitted distribution.')
    hashes = {name: hashlib.sha256((package/name).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
              for name in SOURCE_HASHES}
    if hashes != SOURCE_HASHES:
        raise ValueError('pyGCS sources differ from the evaluated 1.1.1 distribution.')
    import pyGCS
    inputs = read_json(root/'input.json')
    native = pyGCS.GCI(**inputs)
    values = {key: native.get(key) for key in KEYS}
    write_json(root/'native.json', {'inputs': inputs, 'values': values, 'source_hashes': hashes,
                                  'versions': {'pyGCS': VERSION, 'numpy': importlib.metadata.version('numpy'),
                                               'python': sys.version.split()[0]}})


def execute(inputs, root, *, timeout_seconds=30, cancel=None):
    """Root must already exist; logs and native output survive any worker failure."""
    write_json(root/'input.json', inputs)
    outcome = run_process(command=[sys.executable, '-m', 'whisper.qualification.pygcs', '--worker', str(root)],
                          working_directory=root, stdout_path=root/'stdout.log', stderr_path=root/'stderr.log',
                          timeout_seconds=timeout_seconds, cancel=cancel)
    record = {'status': outcome.status.value, 'return_code': outcome.return_code,
              'elapsed_seconds': outcome.elapsed_seconds, 'timed_out': outcome.timed_out}
    write_json(root/'execution.json', record)
    return record


def inspect_result(root, inputs, *, maximum_order=5):
    record = read_json(root/'execution.json')
    if record['status'] != 'completed' or record['return_code'] != 0:
        return {'accepted': False, 'execution': record, 'reason': 'External worker did not complete; inspect stderr.log.'}
    native = read_json(root/'native.json')
    if (native['inputs'] != inputs or native['source_hashes'] != SOURCE_HASHES
            or native['versions']['pyGCS'] != VERSION or set(native['values']) != set(KEYS)):
        raise ValueError('Unexpected external component identity or input/output contract.')
    v = native['values']
    scalars = [v['apparent_order'], v['asymptotic_gci'], v['extrapolated_value'], *v['gci'], *v['refinement_ratio']]
    if (len(v['gci']) != 2 or len(v['refinement_ratio']) != 2
            or any(isinstance(x, bool) or not isinstance(x, (float, int)) or not math.isfinite(x) for x in scalars)):
        raise ValueError('pyGCS returned invalid/nonfinite output.')
    p = v['apparent_order']
    if not 0 < p <= maximum_order or any(x < 0 for x in v['gci']):
        return {'accepted': False, 'execution': record, 'native': native, 'reason': 'Observed order or GCI outside admission bounds.'}
    # This checks the reported fixed point, without solving for p or replacing
    # any pyGCS calculation. Its signed stopping residual can terminate early.
    phi = inputs['solution']  # explicitly fine, medium, coarse
    r21, r32 = [(inputs['cells'][i]/inputs['cells'][i+1])**(1/inputs['dimension']) for i in (0, 1)]
    if any(not math.isclose(a, b, rel_tol=1e-12) for a, b in zip(v['refinement_ratio'], (r21, r32))):
        raise ValueError('pyGCS refinement ratios disagree with captured mesh sizes.')
    e21, e32 = phi[1]-phi[0], phi[2]-phi[1]
    rhs = abs(math.log(abs(e32/e21)) + math.log(math.expm1(p*math.log(r21))/math.expm1(p*math.log(r32))))/math.log(r21)
    defect = abs(rhs-p)
    warning = bool((root/'stdout.log').read_text().strip() or (root/'stderr.log').read_text().strip())
    return {'accepted': defect <= 1e-5*max(1, p) and not warning, 'execution': record,
            'order_equation_defect': defect, 'worker_emitted_diagnostics': warning,
            'native': native, 'gci_units': 'fraction; multiply by 100 for percent'}


def evaluate(output, *, cancel=None):
    """Real external published and manufactured checks, explicitly not CFD runs."""
    root = fresh(output)
    examples = {
        'published': {'dimension': 2, 'simulation_order': 2, 'volume': 76,
                      'cells': [18000, 8000, 4500], 'solution': [6.063, 5.972, 5.863]},
        'manufactured': {'dimension': 3, 'simulation_order': 2, 'volume': 1,
                         'cells': [64000, 8000, 1000], 'solution': [1.01, 1.04, 1.16]},
    }
    results = {}
    for name, inputs in examples.items():
        folder = root/name
        folder.mkdir()
        execute(inputs, folder, cancel=cancel)
        results[name] = inspect_result(folder, inputs)
    # Known unequal-ratio counterexample for upstream's signed stopping rule.
    # This is generated from an exact p=1.7 sequence, not another GCI method.
    guard_input = {'dimension': 3, 'simulation_order': 2, 'volume': 1,
                   'cells': [27000, 8000, 1000],
                   'solution': [1+10*(1/n)**(1.7/3) for n in [27000, 8000, 1000]]}
    guard_root = root/'unequal-ratio-guard'
    guard_root.mkdir()
    execute(guard_input, guard_root, cancel=cancel)
    guard = inspect_result(guard_root, guard_input)
    guard_passed = ('native' in guard and not guard['accepted']
                    and abs(guard['native']['values']['apparent_order']-1.7) > .01)
    if all(r['accepted'] for r in results.values()):
        p = results['published']['native']['values']
        m = results['manufactured']['native']['values']
        passed = (math.isclose(p['gci'][0], .02174986947064777, rel_tol=1e-7)
                  and math.isclose(p['apparent_order'], 1.5339690796314442, rel_tol=1e-7)
                  and math.isclose(p['extrapolated_value'], 6.16849556688043, rel_tol=1e-7)
                  and math.isclose(m['apparent_order'], 2, abs_tol=1e-10)
                  and math.isclose(m['extrapolated_value'], 1, abs_tol=1e-10)
                  and math.isclose(m['gci'][0], 1.25*(.03/1.01)/3, rel_tol=1e-10))
    else:
        passed = False
    report = {'component': 'pyGCS', 'version': VERSION, 'passed': passed and guard_passed,
              'purpose': 'external_component_evaluation', 'results': results,
              'unequal_ratio_counterexample': {'known_order': 1.7, 'guard_passed': guard_passed, 'result': guard},
              'admission': 'conditional_on_output_guards', 'physical_validation': 'not_assessed'}
    write_json(root/'evaluation.json', report)
    seal(root, 'component-evaluation')
    return report


if __name__ == '__main__':
    if len(sys.argv) != 3 or sys.argv[1] != '--worker':
        raise SystemExit('Use whisper qualification; this entry point is an owned worker.')
    _worker(Path(sys.argv[2]))

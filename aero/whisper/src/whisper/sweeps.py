"""Independent, replayable steady 3D angle studies over one frozen mesh."""
from __future__ import annotations

import json
import math
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from .manifest import _canonical_hash
from .models import AnalysisCase, ConvergenceCriteria, ExecutionStatus, RunManifest, StrictModel
from .preparation import ExternalFlowRecipe, prepare_3d, verify_prepared
from .service import solve_prepared, write_json
from .su2_results import assess_su2_run
from .validation import load_case, sha256_file


class AngleSweep(StrictModel):
    schema_version: Literal['1.0'] = '1.0'
    alpha_deg: list[float] = Field(min_length=1, max_length=128)
    beta_deg: list[float] = Field(default_factory=lambda: [0.0], min_length=1, max_length=128)

    @model_validator(mode='after')
    def bounded_unique_points(self):
        for values in (self.alpha_deg, self.beta_deg):
            if len(set(values)) != len(values) or any(abs(v) > 90 for v in values):
                raise ValueError('Angles must be unique and within [-90, 90] degrees.')
        if len(self.alpha_deg) * len(self.beta_deg) > 256:
            raise ValueError('A local sweep is limited to 256 points.')
        return self

    def points(self):
        return [(alpha, beta) for beta in self.beta_deg for alpha in self.alpha_deg]


def _inventory(root: Path) -> dict[str, str]:
    paths = list(root.rglob('*'))
    if any(p.is_symlink() for p in paths):
        raise ValueError('Sweep packages cannot contain symbolic links.')
    return {p.relative_to(root).as_posix(): sha256_file(p)
            for p in sorted(paths) if p.is_file() and p != root / 'receipt.json'}


def _point_case(base: AnalysisCase, index: int, alpha: float, beta: float) -> AnalysisCase:
    data = base.model_dump(mode='json')
    data['case_id'] = f'{base.case_id[:110]}-p{index:04d}'
    data['flow'].update(angle_of_attack_deg=alpha, sideslip_deg=beta)
    return AnalysisCase.model_validate(data)


def prepare_sweep(case_path: Path, recipe: ExternalFlowRecipe,
                  sweep: AngleSweep, output: Path) -> Path:
    """Prepare every point before publishing; never start a solver here."""
    case_path, output = Path(case_path).resolve(), Path(output).resolve()
    base = load_case(case_path)
    mesh = (case_path.parent / base.geometry.uri).resolve()
    if not mesh.is_file() or sha256_file(mesh) != base.geometry.sha256:
        raise ValueError('Base mesh does not match the canonical case.')
    if output.exists():
        raise ValueError('Output already exists; choose a fresh sweep folder.')
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.whisper-sweep-', dir=output.parent))
    try:
        baseline = stage / 'baseline'
        baseline.mkdir()
        shutil.copyfile(mesh, baseline / 'mesh.su2')
        data = base.model_dump(mode='json')
        data['geometry']['uri'] = 'mesh.su2'
        base = AnalysisCase.model_validate(data)
        write_json(baseline / 'case.json', base.model_dump(mode='json'))
        write_json(stage / 'recipe.json', recipe.model_dump(mode='json'))
        write_json(stage / 'sweep.json', sweep.model_dump(mode='json'))
        for index, (alpha, beta) in enumerate(sweep.points()):
            point = _point_case(base, index, alpha, beta)
            write_json(baseline / 'point.json', point.model_dump(mode='json'))
            prepare_3d(baseline / 'point.json', recipe, stage / f'point-{index:04d}')
        (baseline / 'point.json').unlink()
        write_json(stage / 'receipt.json', {'format': 'whisper-angle-sweep',
            'schema_version': '1.0', 'files': _inventory(stage)})
        verify_sweep(stage)
        if output.exists():
            raise ValueError('Output appeared during preparation.')
        stage.rename(output)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return output


def verify_sweep(root: Path) -> dict:
    """Check exact inventory, replay each recipe and prove the fixed study basis."""
    root = Path(root).resolve()
    receipt = json.loads((root / 'receipt.json').read_text(encoding='utf-8'))
    if (receipt.get('format') != 'whisper-angle-sweep' or receipt.get('schema_version') != '1.0'
            or receipt.get('files') != _inventory(root)):
        raise ValueError('Sweep inventory or checksum mismatch.')
    sweep = AngleSweep.model_validate_json((root / 'sweep.json').read_text())
    recipe = ExternalFlowRecipe.model_validate_json((root / 'recipe.json').read_text())
    base = load_case(root / 'baseline/case.json')
    if base.geometry.uri != 'mesh.su2' or sha256_file(root / 'baseline/mesh.su2') != base.geometry.sha256:
        raise ValueError('Sweep base mesh identity mismatch.')
    expected = {'baseline/case.json', 'baseline/mesh.su2', 'recipe.json', 'sweep.json'}
    points = []
    for index, (alpha, beta) in enumerate(sweep.points()):
        name = f'point-{index:04d}'
        verify_prepared(root / name)
        actual = load_case(root / name / 'case.json')
        wanted = _point_case(base, index, alpha, beta)
        wanted.geometry.uri = 'native/mesh.su2'
        wanted.physics_recipe = 'steady-3d-' + recipe.solver.lower() + (
            '-' + recipe.turbulence.lower() if recipe.solver == 'RANS' else '')
        if actual != wanted or json.loads((root / name / 'recipe.json').read_text()) != recipe.model_dump(mode='json'):
            raise ValueError('A sweep point changes more than the declared angles and case identifier.')
        expected.update(name + '/' + p.relative_to(root / name).as_posix()
                        for p in (root / name).rglob('*') if p.is_file())
        points.append({'directory': name, 'alpha_deg': alpha, 'beta_deg': beta,
                       'case_sha256': _canonical_hash(actual.model_dump(mode='json'))})
    if set(receipt['files']) != expected:
        raise ValueError('Unexpected sweep files.')
    return {'points': points, 'mesh_sha256': base.geometry.sha256,
            'receipt_sha256': sha256_file(root / 'receipt.json'),
            'fixed': {'reference': base.reference.model_dump(mode='json'),
                'atmosphere': base.atmosphere.model_dump(mode='json'),
                'mach': base.flow.mach, 'reynolds_number': base.flow.reynolds_number,
                'coordinates': base.geometry.coordinates.model_dump(mode='json'),
                'recipe': recipe.model_dump(mode='json'), 'source': base.source,
                'metadata': base.metadata}}


def assess_sweep(package: Path, runs: Path,
                 criteria: ConvergenceCriteria | None = None) -> dict:
    """Reassess raw runs; never trust cached result or sweep status documents."""
    study = verify_sweep(package)
    criteria = criteria or ConvergenceCriteria()
    rows = []
    solver_identity = None
    for point in study['points']:
        run = Path(runs) / point['directory']
        row = dict(point, execution='not_started', integrity='not_assessed',
                   numerical_checks='inconclusive', coefficients=None)
        if (run / 'execution.json').exists():
            try:
                result = assess_su2_run(run, criteria)
                manifest = RunManifest.model_validate_json((run / 'manifest.json').read_text())
                if manifest.case_sha256 != point['case_sha256']:
                    raise ValueError('Run belongs to a different sweep point.')
                from .models import ExecutionRecord
                execution = ExecutionRecord.model_validate_json((run / 'execution.json').read_text())
                expected_inputs = _inventory(Path(package) / point['directory'] / 'native')
                if {a.path: a.sha256 for a in execution.input_artifacts} != expected_inputs:
                    raise ValueError('Run native inputs differ from the prepared sweep point.')
                current_solver = (execution.backend_version, execution.executable_sha256)
                if solver_identity is None:
                    solver_identity = current_solver
                elif current_solver != solver_identity:
                    raise ValueError('Sweep points used different solver versions or executable bytes.')
                integrity = result.provenance['bundle_integrity']['passed']
                evaluable = integrity and execution.status == ExecutionStatus.COMPLETED
                row.update(run_id=result.run_id, execution=execution.status.value,
                    integrity='passed' if integrity else 'failed',
                    numerical_checks=('passed' if all(g.passed for g in result.quality_gates) else 'failed')
                        if evaluable else 'inconclusive',
                    coefficients=result.coefficients.model_dump(),
                    failed_gates=[g.name for g in result.quality_gates if not g.passed])
            except (OSError, ValueError, KeyError) as exc:
                row.update(execution='invalid', integrity='failed', error=str(exc))
        elif run.exists():
            row.update(execution='incomplete', error='No execution record; inspect retained files.')
        rows.append(row)
    return {'format': 'whisper-angle-sweep-results', 'schema_version': '1.0',
        'study': study, 'criteria': criteria.model_dump(mode='json'), 'points': rows,
        'all_executions_completed': all(r['execution'] == 'completed' for r in rows),
        'all_numerical_checks_passed': all(r['numerical_checks'] == 'passed' for r in rows),
        'physical_validation': 'not_assessed', 'solver_identity': solver_identity,
        'limitations': ['No interpolation, mesh/domain independence or physical validation is inferred.',
            'All points reuse one frozen mesh and recipe; reference quantities and flow state are fixed.',
            'Solver mesh-axis moment conventions are retained; no PRISM body-frame mapping is applied.']}


def run_sweep(package: Path, output: Path, *, timeout_seconds: float = 3600,
              executable: str | None = None, criteria: ConvergenceCriteria | None = None,
              cancel: threading.Event | None = None) -> dict:
    """Sequential local execution with a checkpoint after every point.

    Numerical-check failures remain visible and do not suppress other points.
    Process failures stop the study. Restarting into an existing folder is
    intentionally refused; use assess_sweep to review an interrupted study.
    """
    package, output = Path(package).resolve(), Path(output).resolve()
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError('Timeout must be finite and positive.')
    if output.exists() or output.is_relative_to(package):
        raise ValueError('Choose a fresh output folder outside the sweep package.')
    # Capture the entire admitted study before executing any point.
    verify_sweep(package)
    with tempfile.TemporaryDirectory(prefix='whisper-study-') as temporary:
        captured = Path(temporary) / 'study'
        shutil.copytree(package, captured, symlinks=True)
        study = verify_sweep(captured)
        output.mkdir(parents=True)
        report = assess_sweep(captured, output, criteria)
        write_json(output / 'sweep-report.json', report)
        try:
            for point in study['points']:
                if cancel is not None and cancel.is_set():
                    report['stopped_reason'] = 'cancelled_before_next_point'
                    write_json(output / 'sweep-report.json', report)
                    break
                outcome = solve_prepared(captured / point['directory'],
                    output / point['directory'], executable=executable,
                    timeout_seconds=timeout_seconds, criteria=criteria, cancel=cancel)
                report = assess_sweep(captured, output, criteria)
                write_json(output / 'sweep-report.json', report)
                if outcome.execution.status != ExecutionStatus.COMPLETED:
                    break
        except (OSError, ValueError, KeyboardInterrupt) as exc:
            report = assess_sweep(captured, output, criteria)
            report['stopped_reason'] = str(exc) or type(exc).__name__
            write_json(output / 'sweep-report.json', report)
            raise
        return report

"""Optional external NeuralFoil section screening, isolated from the CFD core.

Whisper supplies admission, process control, receipts and reporting only.
NeuralFoil and AeroSandbox own geometry fitting and aerodynamic evaluation.
"""
from __future__ import annotations

import json
import math
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Literal

from pydantic import Field, TypeAdapter, model_validator

from whisper.execution import ProcessOutcome, run_process
from whisper.manifest import _canonical_hash
from whisper.models import ExecutionStatus, ResultStatus, Sha256, StrictModel
from whisper.service import write_json
from whisper.validation import sha256_file


class SectionRequest(StrictModel):
    schema_version: Literal['1.0'] = '1.0'
    airfoil_sha256: Sha256
    alpha_deg: list[float] = Field(min_length=1, max_length=256)
    reynolds_number: float = Field(gt=0)
    n_crit: float = Field(default=9, gt=0)
    xtr_upper: float = Field(default=1, ge=0, le=1)
    xtr_lower: float = Field(default=1, ge=0, le=1)
    model_size: Literal['xxsmall', 'xsmall', 'small', 'medium', 'large',
                        'xlarge', 'xxlarge', 'xxxlarge'] = 'large'
    minimum_confidence: float = Field(default=.95, ge=0, le=1)
    geometry_convention: Literal['normalized-selig'] = 'normalized-selig'
    metadata: dict[str, str | int | float | bool] = Field(default_factory=dict)

    @model_validator(mode='after')
    def bounded_unique_angles(self):
        if len(set(self.alpha_deg)) != len(self.alpha_deg) or any(abs(v) > 90 for v in self.alpha_deg):
            raise ValueError('Screening angles must be unique and within [-90, 90] degrees.')
        return self


class SectionExecution(StrictModel):
    format: Literal['whisper-neuralfoil-execution'] = 'whisper-neuralfoil-execution'
    schema_version: Literal['1.0'] = '1.0'
    execution: ExecutionStatus
    return_code: int | None
    elapsed_seconds: float = Field(ge=0)
    artifacts: dict[str, Sha256]


def _worker(root: Path) -> None:
    import importlib.metadata
    if importlib.metadata.version('neuralfoil') != '0.3.3':
        raise ValueError('This adapter admits NeuralFoil 0.3.3 only; install .[tier1-neuralfoil].')
    import aerosandbox as asb
    import neuralfoil as nf
    import numpy as np

    request = SectionRequest.model_validate_json((root / 'request.json').read_text())
    airfoil = root / 'airfoil.dat'
    if sha256_file(airfoil) != request.airfoil_sha256:
        raise ValueError('Captured airfoil hash mismatch.')
    # Use the external geometry parser. Restrict this adapter to explicit unit
    # chord Selig sections so NF's normalization cannot change the requested Re.
    coordinates = asb.Airfoil(coordinates=str(airfoil)).coordinates
    if coordinates is None or coordinates.ndim != 2 or coordinates.shape[1] != 2 or len(coordinates) < 5 or not np.isfinite(coordinates).all():
        raise ValueError('Supply finite Selig airfoil coordinates with at least five points.')
    leading = coordinates[np.argmin(coordinates[:, 0])]
    trailing = (coordinates[0] + coordinates[-1]) / 2
    if not (np.allclose(leading, [0, 0], atol=1e-4, rtol=0)
            and np.allclose(trailing, [1, 0], atol=1e-4, rtol=0)
            and np.allclose(coordinates[[0, -1], 0], 1, atol=1e-4, rtol=0)
            and coordinates[:, 0].min() >= -1e-4 and coordinates[:, 0].max() <= 1.0001
            and coordinates[0, 1] >= coordinates[-1, 1]):
        raise ValueError('Expected normalized Selig order: upper TE (1,y), LE (0,0), lower TE (1,y), TE midpoint (1,0). Normalize explicitly before submission.')
    native = nf.get_aero_from_coordinates(coordinates=coordinates,
        alpha=np.asarray(request.alpha_deg), Re=request.reynolds_number,
        n_crit=request.n_crit, xtr_upper=request.xtr_upper,
        xtr_lower=request.xtr_lower, model_size=request.model_size)
    package = Path(nf.__file__).parent
    resources = [package / 'main.py',
                 package / 'nn_weights_and_biases' / f'nn-{request.model_size}.npz',
                 package / 'nn_weights_and_biases/scaled_input_distribution.npz']
    payload = {'native': {k: np.asarray(v).reshape(-1).tolist() for k, v in native.items()},
        'versions': {p: importlib.metadata.version(p) for p in
                     ['neuralfoil', 'aerosandbox', 'numpy', 'scipy']},
        'neuralfoil_resources': {p.relative_to(package).as_posix(): sha256_file(p) for p in resources}}
    write_json(root / 'native.json', payload)


def _rows(native: dict, request: SectionRequest) -> list[dict]:
    if not isinstance(native, dict):
        raise ValueError('Expected a native NeuralFoil result object.')
    columns = ['CL', 'CD', 'CM', 'analysis_confidence', 'Top_Xtr', 'Bot_Xtr']
    for key in columns:
        values = native.get(key)
        if (not isinstance(values, list) or len(values) != len(request.alpha_deg)
                or any(not isinstance(v, (float, int)) or isinstance(v, bool) or not math.isfinite(v) for v in values)):
            raise ValueError(f'Invalid finite NeuralFoil column: {key}')
    if any(v < 0 for v in native['CD']):
        raise ValueError('NeuralFoil returned negative drag.')
    for key in ['analysis_confidence', 'Top_Xtr', 'Bot_Xtr']:
        if any(v < 0 or v > 1 for v in native[key]):
            raise ValueError(f'NeuralFoil {key} must lie in [0, 1].')
    return [dict(alpha_deg=alpha, cl=native['CL'][i], cd=native['CD'][i], cm=native['CM'][i],
        analysis_confidence=native['analysis_confidence'][i],
        confidence_passed=native['analysis_confidence'][i] >= request.minimum_confidence,
        upper_transition_x_c=native['Top_Xtr'][i], lower_transition_x_c=native['Bot_Xtr'][i])
        for i, alpha in enumerate(request.alpha_deg)]


def assess_section(root: Path) -> dict:
    """Rebuild a section report from recorded native artifacts, with drift checks."""
    root = Path(root).resolve()
    execution = SectionExecution.model_validate_json(
        (root / 'screening-execution.json').read_text()).model_dump(mode='json')
    required = {'request.json', 'airfoil.dat', 'stdout.log', 'stderr.log'}
    expected = required | ({'native.json'} if execution['execution'] == 'completed' else set())
    if set(execution['artifacts']) != expected:
        raise ValueError('Invalid screening artifact inventory.')
    for name, digest in execution['artifacts'].items():
        path = root / name
        if path.is_symlink() or sha256_file(path) != digest:
            raise ValueError('Screening artifact mismatch: ' + name)
    request = SectionRequest.model_validate_json((root / 'request.json').read_text())
    if sha256_file(root / 'airfoil.dat') != request.airfoil_sha256:
        raise ValueError('Screening airfoil identity mismatch.')
    rows, versions, resources, errors = [], {}, {}, []
    if execution['execution'] == 'completed':
        try:
            raw = json.loads((root / 'native.json').read_text())
            rows = _rows(raw['native'], request)
            versions, resources = raw['versions'], raw['neuralfoil_resources']
            if not isinstance(versions, dict) or versions.get('neuralfoil') != '0.3.3' or any(
                    not isinstance(versions.get(key), str) or not versions[key]
                    for key in ['neuralfoil', 'aerosandbox', 'numpy', 'scipy']):
                raise ValueError('Missing or incompatible external version evidence.')
            resources = TypeAdapter(dict[str, Sha256]).validate_python(resources)
            if set(resources) != {'main.py', 'nn_weights_and_biases/scaled_input_distribution.npz',
                                  f'nn_weights_and_biases/nn-{request.model_size}.npz'}:
                raise ValueError('Missing native model-resource identities.')
        except (ValueError, KeyError, TypeError) as exc:
            errors.append(str(exc))
    else:
        errors.append('External worker ' + execution['execution'] + '; inspect stderr.log.')
    status = ResultStatus.FAILED if errors else (
        ResultStatus.SCREENING if all(r['confidence_passed'] for r in rows) else ResultStatus.INCOMPLETE)
    return {'format': 'whisper-section-screening', 'schema_version': '1.0',
        'status': status.value, 'backend': 'neuralfoil', 'versions': versions,
        'request_sha256': _canonical_hash(request.model_dump(mode='json')),
        'request': request.model_dump(mode='json'), 'points': rows, 'errors': errors,
        'execution': execution['execution'], 'artifacts': execution['artifacts'],
        'neuralfoil_resources': resources, 'physical_validation': 'not_assessed',
        'coefficient_convention': '2D unit-chord section CL/CD; CM about quarter chord; native NeuralFoil signs',
        'limitations': ['Incompressible learned 2D section screening; no 3D, finite-wing or transonic corrections.',
            'Analysis confidence is an external model diagnostic, not a calibrated engineering uncertainty.',
            'Confidence gates do not establish experimental validity or a CFD validation envelope.',
            'Hash receipts detect drift; they do not authenticate an artifact producer.']}


def screen_section(airfoil: Path, request: SectionRequest, output: Path, *,
                   timeout_seconds: float = 120,
                   cancel: threading.Event | None = None) -> dict:
    """Run the installed external backend out of process, without fallback."""
    airfoil, output = Path(airfoil).resolve(), Path(output).resolve()
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError('Timeout must be finite and positive.')
    if output.exists():
        raise ValueError('Output already exists; choose a fresh screening folder.')
    if sha256_file(airfoil) != request.airfoil_sha256:
        raise ValueError('Airfoil does not match the requested SHA-256.')
    output.mkdir(parents=True)
    shutil.copyfile(airfoil, output / 'airfoil.dat')
    if sha256_file(output / 'airfoil.dat') != request.airfoil_sha256:
        raise ValueError('Airfoil changed during capture; worker was not started.')
    write_json(output / 'request.json', request.model_dump(mode='json'))
    started = time.monotonic()
    interrupted = False
    try:
        outcome = run_process(command=[sys.executable, '-m', 'whisper.adapters.neuralfoil',
            '--worker', str(output)], working_directory=output,
            stdout_path=output / 'stdout.log', stderr_path=output / 'stderr.log',
            timeout_seconds=timeout_seconds, cancel=cancel)
    except KeyboardInterrupt:
        interrupted = True
        outcome = ProcessOutcome(ExecutionStatus.CANCELLED, None,
                                 max(time.monotonic() - started, .000001), False)
    names = ['request.json', 'airfoil.dat', 'stdout.log', 'stderr.log']
    if outcome.status.value == 'completed':
        names.append('native.json')
    record = SectionExecution(execution=outcome.status, return_code=outcome.return_code,
        elapsed_seconds=outcome.elapsed_seconds,
        artifacts={name: sha256_file(output / name) for name in names})
    write_json(output / 'screening-execution.json', record.model_dump(mode='json'))
    report = assess_section(output)
    write_json(output / 'screening.json', report)
    if interrupted:
        raise KeyboardInterrupt
    return report


if __name__ == '__main__':
    if len(sys.argv) != 3 or sys.argv[1] != '--worker':
        raise SystemExit('Use whisper screen-section; this entry point is an owned worker.')
    _worker(Path(sys.argv[2]))

"""Headless canonical run service shared by standalone clients.

Process completion, preliminary numerical checks and physical validation are
independent facts. This service never promotes a result to a validated envelope.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .adapters.su2 import execute_su2
from .evidence import verify_execution
from .models import (ConvergenceCriteria, ExecutionRecord, ExecutionStatus,
                     ResultPackage, Sha256, StrictModel)
from .preparation import verify_prepared
from .su2_results import assess_su2_run
from .validation import sha256_file


def write_json(path: Path, data: dict) -> None:
    """Publish one complete JSON document; leave the previous checkpoint intact."""
    path = Path(path)
    descriptor, name = tempfile.mkstemp(prefix='.whisper-json-', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'w', encoding='utf-8', newline='\n') as stream:
            stream.write(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + '\n')
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


class RunSummary(StrictModel):
    schema_version: Literal['1.0'] = '1.0'
    format: Literal['whisper-canonical-job'] = 'whisper-canonical-job'
    run_id: str
    case_sha256: Sha256
    execution: ExecutionStatus
    integrity: Literal['passed', 'failed']
    numerical_checks: Literal['passed', 'failed', 'inconclusive']
    physical_validation: Literal['not_assessed'] = 'not_assessed'
    criteria: ConvergenceCriteria
    execution_sha256: Sha256
    result_sha256: Sha256
    prepared_receipt_sha256: Sha256 | None = None


@dataclass(frozen=True)
class AnalysisOutcome:
    execution: ExecutionRecord
    result: ResultPackage
    summary: RunSummary


def run_native_case(*, case_path: str | Path, native_case: str | Path,
                    config: str | Path, output_directory: str | Path,
                    timeout_seconds: float = 3600, executable: str | None = None,
                    criteria: ConvergenceCriteria | None = None,
                    cancel: threading.Event | None = None,
                    prepared_receipt_sha256: str | None = None) -> AnalysisOutcome:
    """Execute, verify and assess once; retain the raw native evidence on failure."""
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError('Timeout must be finite and positive.')
    criteria = criteria or ConvergenceCriteria()
    root = Path(output_directory)
    interrupted = False
    try:
        execution = execute_su2(case_path=case_path, native_case=native_case,
            config=config, output_directory=root, timeout_seconds=timeout_seconds,
            executable=executable, cancel=cancel)
    except KeyboardInterrupt:
        if not (root / 'execution.json').is_file():
            raise
        execution = ExecutionRecord.model_validate_json((root / 'execution.json').read_text())
        interrupted = True
    outcome = _assess_execution(root, execution, criteria, prepared_receipt_sha256)
    if interrupted:
        raise KeyboardInterrupt
    return outcome


def _assess_execution(root, execution, criteria, prepared_receipt_sha256):
    integrity = verify_execution(root)
    result = assess_su2_run(root, criteria)
    write_json(root / 'result.json', result.model_dump(mode='json'))
    evaluable = integrity['passed'] and execution.status == ExecutionStatus.COMPLETED
    summary = RunSummary(run_id=execution.run_id,
        case_sha256=result.input_sha256, execution=execution.status,
        integrity='passed' if integrity['passed'] else 'failed',
        numerical_checks=('passed' if all(g.passed for g in result.quality_gates) else 'failed')
            if evaluable else 'inconclusive',
        criteria=criteria, execution_sha256=sha256_file(root / 'execution.json'),
        result_sha256=sha256_file(root / 'result.json'),
        prepared_receipt_sha256=prepared_receipt_sha256)
    write_json(root / 'job.json', summary.model_dump(mode='json'))
    return AnalysisOutcome(execution, result, summary)


def solve_prepared(package: str | Path, output_directory: str | Path, *,
                   timeout_seconds: float = 3600, executable: str | None = None,
                   criteria: ConvergenceCriteria | None = None,
                   cancel: threading.Event | None = None) -> AnalysisOutcome:
    """Run a frozen, replay-verified preparation through the canonical service.

    Verify the captured copy, rather than executing a mutable directory after
    verifying it. The run's immutable inputs remain portable after cleanup.
    """
    if os.name == 'nt':
        source, output = Path(package).absolute(), Path(output_directory).absolute()
        from .standalone_windows import execute_prepared
        execution = execute_prepared(source, output, executable=executable,
            timeout_seconds=timeout_seconds, cancel=cancel)
        return _assess_execution(output, execution, criteria or ConvergenceCriteria(),
                                 sha256_file(output / 'preparation-receipt.json'))
    source, output = Path(package).resolve(), Path(output_directory).resolve()
    if output.is_relative_to(source):
        raise ValueError('Run output must be outside the prepared package.')
    verify_prepared(source)
    with tempfile.TemporaryDirectory(prefix='whisper-solve-') as temporary:
        captured = Path(temporary) / 'prepared'
        shutil.copytree(source, captured, symlinks=True)
        verify_prepared(captured)
        return run_native_case(case_path=captured / 'case.json',
            native_case=captured / 'native', config='case.cfg',
            output_directory=output, timeout_seconds=timeout_seconds,
            executable=executable, criteria=criteria, cancel=cancel,
            prepared_receipt_sha256=sha256_file(captured / 'receipt.json'))

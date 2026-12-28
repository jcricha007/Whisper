import os
from synthetic_su2_evidence import synthetic_run
import json
from pathlib import Path

import pytest

from whisper.adapters.su2 import execute_su2
from whisper.models import ResultStatus
from whisper.su2_results import assess_su2_run, parse_su2_history


def _execute(su2_case, tmp_path: Path) -> Path:
    case, native, config = su2_case
    output = tmp_path / "run"
    if os.name == 'nt': synthetic_run(case,native,config,output)
    else: execute_su2(case_path=case, native_case=native, config=config,
        output_directory=output, timeout_seconds=10)
    return output


def test_parses_quoted_native_su2_columns(su2_case, tmp_path: Path):
    output = _execute(su2_case, tmp_path)
    history = parse_su2_history(output / "native_case" / "history.csv")
    assert len(history.iterations) == 30
    assert history.density_residuals[-1] == -9.5
    assert history.lifts[-1] == 0.3
    assert history.pitching_moments[-1] == -0.01


def test_converged_run_remains_incomplete_pending_validation(su2_case, tmp_path: Path):
    result = assess_su2_run(_execute(su2_case, tmp_path))
    assert result.status == ResultStatus.INCOMPLETE
    assert all(gate.passed for gate in result.quality_gates)
    assert result.provenance["assessment"] == "solver_integration_verification"


def test_unstable_coefficients_fail_gate_without_claiming_validation(su2_case, tmp_path: Path):
    output = _execute(su2_case, tmp_path)
    history = output / "native_case" / "history.csv"
    lines = history.read_text().splitlines()
    fields = lines[-1].split(",")
    fields[2] = "0.5"
    lines[-1] = ",".join(fields)
    history.write_text("\n".join(lines) + "\n")
    execution_path = output / "execution.json"
    payload = json.loads(execution_path.read_text())
    import hashlib
    digest = hashlib.sha256(history.read_bytes()).hexdigest()
    for artifact in payload["output_artifacts"]:
        if artifact["path"] == "native_case/history.csv":
            artifact["sha256"] = digest
            artifact["size_bytes"] = history.stat().st_size
    execution_path.write_text(json.dumps(payload))
    result = assess_su2_run(output)
    gate = next(item for item in result.quality_gates
        if item.name == "lift_tail_stability")
    assert not gate.passed
    assert result.status == ResultStatus.INCOMPLETE


def test_tampered_history_fails_assessment(su2_case, tmp_path: Path):
    output = _execute(su2_case, tmp_path)
    with (output / "native_case" / "history.csv").open("a") as stream:
        stream.write("31,-10,99,99,99\n")
    result = assess_su2_run(output)
    assert result.status == ResultStatus.FAILED
    gate = next(item for item in result.quality_gates if item.name == "history_integrity")
    assert not gate.passed


def test_missing_required_history_column_is_rejected(tmp_path: Path):
    path = tmp_path / "history.csv"
    path.write_text("Iter,CL,CD\n1,0.2,0.1\n")
    with pytest.raises(ValueError, match="density_residual"):
        parse_su2_history(path)

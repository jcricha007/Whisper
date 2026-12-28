import os
from synthetic_su2_evidence import synthetic_run
import json
from pathlib import Path

from typer.testing import CliRunner

from whisper.cli import app


runner = CliRunner()
EXAMPLE = Path(__file__).parents[1] / "examples" / "minimal_case.json"


def test_validate_example() -> None:
    result = runner.invoke(app, ["validate", str(EXAMPLE)])
    assert result.exit_code == 0
    assert "VALID: whisper-001-geometry-check" in result.stdout


def test_emit_case_schema() -> None:
    result = runner.invoke(app, ["schema", "case"])
    assert result.exit_code == 0
    assert '"AnalysisCase"' in result.stdout



def test_emit_execution_schema() -> None:
    result = runner.invoke(app, ["schema", "execution"])
    assert result.exit_code == 0
    assert '"ExecutionRecord"' in result.stdout


def test_run_command(su2_case, tmp_path: Path) -> None:
    case, native, config = su2_case
    output = tmp_path / "run"
    result = runner.invoke(app, [
        "run", str(case),
        "--native-case", str(native),
        "--config", config,
        "--output", str(output),
        "--timeout", "10",
    ])
    if os.name == "nt":
        assert result.exit_code == 2 and "Raw Windows" in result.output
        assert not output.exists()
        return
    assert result.exit_code == 0, result.stdout
    assert "completed" in result.stdout
    payload = json.loads((output / "execution.json").read_text(encoding="utf-8"))
    assert payload["backend"] == "su2"


def test_assess_command(su2_case, tmp_path: Path):
    case, native, config = su2_case
    run = tmp_path / "run"
    execute = runner.invoke(app, ["run", str(case), "--native-case", str(native),
        "--config", config, "--output", str(run), "--timeout", "10"])
    if os.name == "nt":
        assert execute.exit_code == 2 and "Raw Windows" in execute.output
        synthetic_run(case,native,config,run)
    else: assert execute.exit_code == 0, execute.stdout
    result = runner.invoke(app, ["assess", str(run)])
    assert result.exit_code == 0, result.stdout
    payload = json.loads((run / "result.json").read_text())
    assert payload["status"] == "incomplete"
    assert payload["coefficients"]["lift"] == 0.3

import json
from pathlib import Path

from typer.testing import CliRunner

from whisper.cli import app
from whisper.manifest import build_manifest


runner = CliRunner()
EXAMPLE = Path(__file__).parents[1] / "examples" / "minimal_case.json"


def test_manifest_identity_is_deterministic() -> None:
    first = build_manifest(EXAMPLE)
    second = build_manifest(EXAMPLE)
    assert first.manifest_id == second.manifest_id
    assert first.case_sha256 == second.case_sha256
    assert first.ready
    assert first.backend.name == "geometry"
    assert not first.backend.numerical_authority


def test_manifest_command_writes_canonical_record(tmp_path: Path) -> None:
    output = tmp_path / "run.manifest.json"
    result = runner.invoke(app, ["manifest", str(EXAMPLE), "--output", str(output)])
    assert result.exit_code == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["ready"] is True
    assert payload["manifest_id"].startswith("wm_")


def test_qualify_command_reports_pass() -> None:
    result = runner.invoke(app, ["qualify", str(EXAMPLE)])
    assert result.exit_code == 0
    assert "GEOMETRY PASS" in result.stdout


def test_missing_external_solver_never_falls_back(
    tmp_path: Path, monkeypatch,
) -> None:
    payload = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    payload["geometry"]["uri"] = str(
        (EXAMPLE.parent / payload["geometry"]["uri"]).resolve()
    )
    payload["fidelity"] = 2
    payload["backend"] = "su2"
    payload["physics_recipe"] = "su2-placeholder-not-approved"
    case_path = tmp_path / "su2-case.json"
    case_path.write_text(json.dumps(payload), encoding="utf-8")

    monkeypatch.setenv("WHISPER_SU2_COMMAND", "whisper-definitely-missing-su2")
    manifest = build_manifest(case_path)
    assert not manifest.ready
    assert manifest.backend.name == "su2"
    assert manifest.backend.numerical_authority
    assert any("not available" in blocker for blocker in manifest.blockers)
    assert all("geometry" not in blocker.lower() for blocker in manifest.blockers)


def test_su2_manifest_requires_explicit_admission_even_when_detected(su2_case) -> None:
    case, _, _ = su2_case
    manifest = build_manifest(case)
    assert not manifest.ready
    assert not manifest.backend.execution_enabled
    assert manifest.backend.numerical_authority

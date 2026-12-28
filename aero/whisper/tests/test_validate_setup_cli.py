import json
from unittest.mock import patch

from typer.testing import CliRunner

from whisper.cli import app


def test_validate_setup_does_not_access_relative_mesh(tmp_path):
    setup = tmp_path / "settings.json"
    setup.write_text(json.dumps({
        "mesh": "inputs/not-copied.su2",
        "revision": "coupon café",
        "confirmed_mesh_frame": True,
    }, ensure_ascii=False), encoding="utf-8")
    with patch("whisper.project_setup.ProjectSetup.contracts", side_effect=AssertionError):
        result = CliRunner().invoke(app, ["project", "validate-setup", str(setup)])
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["geometry_revision"] == "coupon café"
    assert report["settings"]["mesh"] == "inputs/not-copied.su2"
    assert report["mesh_checked"] is False
    assert report["native_solver_executed"] is False
    assert set(tmp_path.iterdir()) == {setup}


def test_validate_setup_rejects_unconfirmed_units_and_frame(tmp_path):
    setup = tmp_path / "settings.json"
    setup.write_text('{"mesh":"unconfirmed.su2"}', encoding="utf-8")
    result = CliRunner().invoke(app, ["project", "validate-setup", str(setup)])
    assert result.exit_code == 2
    assert not result.stdout
    assert "Confirm metre mesh coordinates" in result.stderr

import json

from typer.testing import CliRunner

from whisper.cli import app


def test_normalized_setup_identity_ignores_formatting_and_explicit_defaults(tmp_path):
    source = tmp_path / "setup.json"
    base = {"mesh": "unused.su2", "confirmed_mesh_frame": True}
    runner = CliRunner()

    def digest(settings, **options):
        source.write_text(json.dumps(settings, **options), encoding="utf-8")
        result = runner.invoke(app, ["project", "validate-setup", str(source)])
        assert result.exit_code == 0, result.output
        report = json.loads(result.stdout)
        assert len(report["settings_sha256"]) == 64
        assert not report["mesh_checked"]
        return report["settings_sha256"]

    value = digest(base)
    assert value == digest(base | {"cfl": 3}, indent=2, sort_keys=True)
    assert value != digest(base | {"mesh": "changed.su2"})

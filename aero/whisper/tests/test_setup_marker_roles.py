import json
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from whisper.cli import app
from whisper.project_setup import ProjectSetup


@pytest.mark.parametrize(("settings", "message"), [
    ({"walls": ["body", "body"]}, "appears more than once"),
    ({"walls": ["shared"], "farfield": ["shared"]}, "wall and farfield"),
    ({"farfield": ["shared"], "symmetry": ["shared"]}, "farfield and symmetry"),
    ({"symmetry": ["with whitespace"]}, "safe SU2 marker token"),
    ({"farfield": ["NONE"]}, "safe SU2 marker token"),
])
def test_cli_refuses_invalid_roles_before_mesh_access(tmp_path, settings, message):
    config = {"mesh": "not-present.su2", "confirmed_mesh_frame": True, **settings}
    source = tmp_path / "setup.json"
    source.write_text(json.dumps(config), encoding="utf-8")
    destination = tmp_path / "project"
    with patch("whisper.project_setup.sha256_file", side_effect=AssertionError):
        result = CliRunner().invoke(app, ["project", "create-setup", str(source),
                                          "--output", str(destination)])
    assert result.exit_code == 2, result.output
    assert message in result.stderr
    assert not destination.exists()


def test_valid_roles_preserve_order_and_token_spelling():
    setup = ProjectSetup(
        mesh="unused.su2", confirmed_mesh_frame=True,
        walls=["body.B", "body-A"], farfield=["outer_1"], symmetry=["Plane"],
    )
    assert setup.walls == ["body.B", "body-A"]
    assert setup.farfield == ["outer_1"]
    assert setup.symmetry == ["Plane"]

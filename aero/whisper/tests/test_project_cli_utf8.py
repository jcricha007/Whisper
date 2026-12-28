import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from whisper import project_cli, project_setup


class ProjectCliUtf8Tests(unittest.TestCase):
    def test_recipe_and_setup_read_portable_utf8(self):
        payload = '{"name": "café 日本語"}'
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "portable.json"
            source.write_bytes(payload.encode("utf-8"))
            original = Path.read_text

            def read_with_windows_like_default(path, encoding=None, **kwargs):
                return original(path, encoding=encoding or "cp1252", **kwargs)

            with (
                patch.object(Path, "read_text", read_with_windows_like_default),
                patch.object(project_cli.ExternalFlowRecipe, "model_validate_json") as recipe,
                patch.object(project_cli, "create_project", return_value={}),
                patch.object(project_setup.ProjectSetup, "model_validate_json") as setup,
                patch.object(project_setup, "create_from_setup", return_value={}),
            ):
                project_cli.create(root / "case.json", source, root / "output-1")
                project_cli.create_setup(source, root / "output-2")
            recipe.assert_called_once_with(payload)
            setup.assert_called_once_with(payload)

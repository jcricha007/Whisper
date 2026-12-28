import tempfile
import unittest
import zipfile
from pathlib import Path

from whisper.project_bundles import import_project


class ProjectBundleReceiptTests(unittest.TestCase):
    def test_invalid_receipt_is_actionable_and_leaves_no_import(self):
        for raw in (b"{broken", b'{"files": "wrong"}'):
            with self.subTest(raw=raw), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                bundle = root / "source.zip"
                with zipfile.ZipFile(bundle, "w") as archive:
                    archive.writestr("bundle.json", raw)

                destination = root / "restored"
                with self.assertRaisesRegex(
                    ValueError, r"Invalid project bundle receipt \(bundle.json\).*Re-export"
                ):
                    import_project(bundle, destination)

                self.assertFalse(destination.exists())
                self.assertEqual(list(root.iterdir()), [bundle])

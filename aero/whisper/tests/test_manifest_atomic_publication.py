import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from whisper import manifest


def test_manifest_write_preserves_previous_output_after_failed_replace(tmp_path, monkeypatch):
    output = tmp_path / "manifest.json"
    output.write_text('{"previous": true}', encoding="utf-8")
    record = SimpleNamespace(model_dump=lambda **kwargs: {"label": "échantillon"})
    monkeypatch.setattr(manifest, "build_manifest", lambda _: record)
    def refuse(self, target):
        assert target == output
        assert json.loads(self.read_text(encoding="utf-8")) == {"label": "échantillon"}
        raise OSError("simulated file lock")
    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", refuse)
        with pytest.raises(OSError, match="simulated file lock"):
            manifest.write_manifest("unused.json", output)
    assert json.loads(output.read_text(encoding="utf-8")) == {"previous": True}
    assert list(tmp_path.iterdir()) == [output]
    assert manifest.write_manifest("unused.json", output) is record
    assert json.loads(output.read_text(encoding="utf-8")) == {"label": "échantillon"}

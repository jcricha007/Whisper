"""Configuration selection checks without starting WSL or a CFD engine."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from whisper.slipstream.models import SlipstreamConfig
from whisper.workbench.slipstream_ui import SlipstreamFrame, _SETTINGS_GUIDANCE


@pytest.mark.parametrize('selection', ['', '   ', '.', 'missing.json'])
def test_non_file_config_points_to_browse(tmp_path, monkeypatch, selection):
    monkeypatch.chdir(tmp_path)
    frame = SimpleNamespace(config=SimpleNamespace(get=lambda: selection))
    with pytest.raises(ValueError, match='Settings & evidence > Browse'):
        SlipstreamFrame.settings(frame)


def test_settings_reads_an_existing_config_with_bom(tmp_path):
    path = tmp_path / 'engine config.json'
    expected = SlipstreamConfig(
        runtime={'mode': 'wsl', 'root': '/opt/OpenFOAM/OpenFOAM-v2612'},
        workspace='/home/test/slipstream',
        python='/home/test/slipstream/.venv/bin/python',
    )
    path.write_text(expected.model_dump_json(), encoding='utf-8-sig')
    frame = SimpleNamespace(config=SimpleNamespace(get=lambda: str(path)))
    assert SlipstreamFrame.settings(frame) == expected

def test_settings_points_to_embedded_setup_and_matching_runtime():
    checkout = Path(__file__).resolve().parents[1]
    guide_path = "docs/WHISPER_EMBEDDED_SLIPSTREAM.md"
    guide = (checkout / guide_path).read_text(encoding="utf-8")
    assert guide_path in _SETTINGS_GUIDANCE
    assert "WHISPER_010_SLIPSTREAM.md" not in _SETTINGS_GUIDANCE
    assert "Start-Whisper.ps1 -SetupSlipstream" in _SETTINGS_GUIDANCE
    assert "Analyze → OpenFOAM → Settings & evidence" in guide
    assert "Host and Linux engine versions differ" in guide
    assert "-SetupSlipstream -Distribution Ubuntu" in guide

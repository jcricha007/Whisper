import json
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from whisper.workbench.interactive_chart import ChartData
from whisper.workbench.interactive_chart_ui import ChartPanel


def test_export_subtitle_is_local_to_the_file(tmp_path):
    chart = ChartData(title="Sample", subtitle="Visible caption")
    panel = SimpleNamespace(_chart=chart)
    result = ChartPanel.write_html(panel, tmp_path / "chart.html", subtitle="Shared caption")
    page = result.read_text(encoding="utf-8")
    match = re.search(r'<script id="chart-data" type="application/json">(.*?)</script>', page)
    assert json.loads(match.group(1))["subtitle"] == "Shared caption"
    assert chart.subtitle == "Visible caption"


def test_failed_export_does_not_replace_the_live_caption():
    chart = ChartData(subtitle="Visible caption")
    panel = SimpleNamespace(_chart=chart)
    with patch("whisper.workbench.interactive_chart_ui.write_interactive_html", side_effect=OSError("read only")):
        import pytest

        with pytest.raises(OSError):
            ChartPanel.write_html(panel, Path("sample.html"), subtitle="Shared caption")
    assert chart.subtitle == "Visible caption"

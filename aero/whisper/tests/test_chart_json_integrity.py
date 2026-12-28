import json
import re

import pytest

from whisper.workbench.interactive_chart import ChartData, ChartSeries, write_interactive_html


def test_invalid_chart_style_does_not_replace_existing_export(tmp_path):
    output = tmp_path / "chart.html"
    output.write_text("previous export", encoding="utf-8")
    chart = ChartData(series=[ChartSeries(label="Example", kind="line", width=float("inf"))])
    with pytest.raises(ValueError, match="non-finite"):
        write_interactive_html(chart, output)
    assert output.read_text(encoding="utf-8") == "previous export"


def test_missing_sample_values_still_follow_existing_chart_contract(tmp_path):
    chart = ChartData(series=[ChartSeries(label="Example", kind="line", x=(1.0,), y=(float("nan"),))])
    page = write_interactive_html(chart, tmp_path / "chart.html").read_text(encoding="utf-8")
    match = re.search(r'<script id="chart-data" type="application/json">(.*?)</script>', page)
    assert json.loads(match.group(1))["series"][0]["y"] == [0.0]

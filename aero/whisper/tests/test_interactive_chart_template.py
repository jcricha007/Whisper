import json
import re
import tempfile
import unittest
from pathlib import Path

from whisper.workbench.interactive_chart import ChartData, write_interactive_html


class ChartTemplateTests(unittest.TestCase):
    def test_template_words_in_chart_title_and_data_remain_literal(self):
        chart = ChartData(title="Budget __DATA__", subtitle="Label __TITLE__")
        with tempfile.TemporaryDirectory() as root:
            output = write_interactive_html(chart, Path(root) / "chart.html")
            page = output.read_text(encoding="utf-8")
        self.assertIn("<title>Budget __DATA__</title>", page)
        data = re.search(r'<script id="chart-data" type="application/json">(.*?)</script>', page)
        self.assertIsNotNone(data)
        self.assertEqual(json.loads(data.group(1))["subtitle"], "Label __TITLE__")

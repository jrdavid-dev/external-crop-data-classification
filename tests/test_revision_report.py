"""Formatting helpers for the final-demo revision section."""

import unittest

from crop_pipeline.revision import report
from crop_pipeline.revision.statistics import format_interval


class RevisionReportTests(unittest.TestCase):
    def test_table_and_formats(self):
        self.assertEqual(report.table(["a", "b"], [[1, "x"]]), "| a | b |\n| --- | --- |\n| 1 | x |")
        self.assertEqual(report.percent(0.2244), "22.4%")
        self.assertEqual(report.percent(None), "—")
        interval = {"estimate": 0.224, "ci_low": 0.171, "ci_high": 0.282}
        self.assertEqual(report.percent_interval(interval), "22.4% [17.1, 28.2]")
        self.assertEqual(format_interval(interval), "0.224 [0.171, 0.282]")
        self.assertEqual(format_interval({"estimate": 0.5, "ci_low": None}), "0.500")


if __name__ == "__main__":
    unittest.main()

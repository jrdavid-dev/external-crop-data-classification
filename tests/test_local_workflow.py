from pathlib import Path
import unittest
from unittest.mock import patch

from crop_pipeline import local_workflow
from crop_pipeline.preprocessing_workflow import test_population_coverage
from crop_pipeline.sources.test_cohort import KENYA_CABBAGE


class LocalWorkflowTests(unittest.TestCase):
    def test_runner_waits_for_netherlands_before_starting(self):
        root = Path.cwd()
        with (
            patch.object(local_workflow.preprocessing, "paths", return_value=(root, root / "inventory", root)),
            patch.object(local_workflow.external, "snapshot", return_value=(
                [{"source_name": "mainland_france_rpg_2025"}], set()
            )),
            patch.object(local_workflow.preprocessing, "audit") as audit,
        ):
            with self.assertRaisesRegex(FileNotFoundError, "netherlands_brp"):
                local_workflow.run(root)
            audit.assert_not_called()

    def test_primary_coverage_combines_kenya_and_jecam(self):
        rows = [
            {"partition": "test", "crop": "cabbage", "partition_group": cohort, "test_cohort": cohort}
            for cohort in ("jecam", KENYA_CABBAGE, "denmark")
        ]
        result = test_population_coverage({"rows": {
            "fixed_full": rows, "aligned_full": [], "fixed_matched": [], "aligned_matched": [],
        }})
        counts = {
            row["test_population"]: row["usable_parcel_groups"]
            for row in result if row["cohort"] == "fixed_full" and row["crop"] == "cabbage"
        }
        self.assertEqual(counts["primary"], 2)
        self.assertEqual(counts["combined"], 3)
        self.assertEqual(counts[KENYA_CABBAGE], 1)

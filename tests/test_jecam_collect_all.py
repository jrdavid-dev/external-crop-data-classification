import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from crop_pipeline.common import save_json
from crop_pipeline.sources import adaptive, test_cohort


class JecamCollectAllTests(unittest.TestCase):
    def test_collect_all_recollects_prior_recipe_but_excludes_current_and_unknown(self):
        with tempfile.TemporaryDirectory() as temp:
            report = Path(temp) / "inventory"
            current = adaptive.root(report, test_cohort.TEST_POLICY)
            save_json(current / "rounds/0001/test/selection.json",
                      {"source": "cropharvest", "groups": ["resume"],
                       "physical_keys": ["cropharvest|jecam|1"]})
            save_json(report.parent / adaptive.COLLECTION_NAME / "older/rounds/0001/test/selection.json",
                      {"source": "cropharvest", "groups": ["old"],
                       "physical_keys": ["cropharvest|jecam|2"]})
            features = [{"properties": {"source_dataset": "jecam", "country": "jecam",
                        "parcel_id": str(i), "partition_group": group, "crop": "carrot", "year": year}}
                        for i, group, year in [(1,"resume",2019),(2,"old",2019),
                                               (3,"new",2019),(4,"unknown",None)]]
            with patch.object(adaptive, "prepare_round_batches", return_value=[]) as prepare:
                test_cohort.prepare(report, Path(temp), features, {}, 50, collect_all=True)
            self.assertEqual([f["properties"]["partition_group"] for f in prepare.call_args.args[1]],
                             ["resume", "old", "new"])
            self.assertTrue(prepare.call_args.kwargs["ignore_target_feedback"])
            self.assertEqual(
                prepare.call_args.kwargs["inward_buffer_metres"],
                test_cohort.JECAM_INWARD_BUFFER_METRES,
            )

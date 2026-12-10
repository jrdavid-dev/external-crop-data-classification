import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from crop_pipeline.common import save_json
from crop_pipeline.sources import adaptive, delegated


class DelegatedTests(unittest.TestCase):
    def test_targets_cap_each_crop_and_resume_same_slot(self):
        features = [{"properties": {"crop": crop, "partition_group": f"{crop}{i}",
                                   "parcel_id": str(i), "country": "NL"}}
                    for crop in ("carrot", "cabbage", "potato") for i in range(5)]
        with tempfile.TemporaryDirectory() as temp:
            report = Path(temp) / "inventory"
            with patch.object(adaptive, "partition_for", return_value="train"), patch.object(
                adaptive, "prepare_round_batches", return_value=[]) as planner:
                delegated.prepare("netherlands_brp", features, Path(temp), report, {},
                                  {"carrot": 1, "cabbage": 2, "potato": 3}, 500)
                pool = planner.call_args.args[1]
                self.assertEqual([sum(f["properties"]["crop"] == c for f in pool)
                                  for c in ("carrot", "cabbage", "potato")], [1, 2, 3])
                folder = adaptive.root(report) / "rounds/0001/netherlands_brp_matched_0002"
                save_json(folder / "selection.json", {"source": "netherlands_brp",
                                                     "groups": ["carrot0"]})
                save_json(folder / "state.json", {"status": "pending_retry"})
                delegated.prepare("netherlands_brp", features, Path(temp), report, {},
                                  dict.fromkeys(("carrot", "cabbage", "potato"), 2))
                self.assertEqual(planner.call_args.kwargs["top_up_number"], 2)

    def test_pending_only_source_reports_zero_completed(self):
        with tempfile.TemporaryDirectory() as temp:
            report = Path(temp) / "inventory"
            folder = adaptive.root(report) / "rounds/0001/netherlands_brp_batch"
            save_json(folder / "selection.json", {"source": "netherlands_brp", "groups": [], "assignments": {}})
            save_json(folder / "state.json", {"status": "pending_retry"})
            run, rows, states = delegated.quality_report(report, "netherlands_brp", Path(temp)/"reports")
            self.assertEqual(states[0]["status"], "pending_retry")
            self.assertTrue(all(row["matched"] == 0 for row in rows))
            self.assertTrue((run/"progress.csv").is_file())

    def test_completed_tiff_uses_existing_window_gates_with_pending_batch(self):
        from test_jecam_transfer import completed_batch
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            report = root / "inventory"
            completed_batch(report, "netherlands_brp", {"field": (4, 51, 4.001, 51.001)})
            pending = adaptive.root(report) / "rounds/0001/netherlands_brp_pending"
            save_json(pending / "selection.json", {"source": "netherlands_brp", "groups": [], "assignments": {}})
            save_json(pending / "state.json", {"status": "pending_retry"})
            _, rows, states = delegated.quality_report(report, "netherlands_brp", root / "quality")
            carrot = next(row for row in rows if row["crop"] == "carrot")
            self.assertEqual(carrot["downloaded"], 1)
            self.assertEqual(carrot["fixed"], 1)
            self.assertEqual(carrot["aligned"], 0)
            self.assertTrue(any(row["status"] == "pending_retry" for row in states))

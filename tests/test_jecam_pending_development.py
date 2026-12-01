import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from crop_pipeline import cabbage_test_check as checker
from crop_pipeline.common import save_json
from crop_pipeline.sources import adaptive


class PendingDevelopmentTests(unittest.TestCase):
    def test_pending_planned_footprints_are_screened_without_resolving_collection(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            report = root / "inventory"
            batch = adaptive.root(report) / "rounds/0001/francecrops"
            fields = root / "fields"
            feature = {"properties": {"partition_group": "pending"}}
            save_json(fields / "source_footprints.geojson", {"features": [feature]})
            plan = root / "plan.json"
            save_json(plan, {"years": {"2022": {"field_folder": str(fields)}}})
            save_json(batch / "context.json", {"candidate_parcels": 1, "plan_path": str(plan)})
            save_json(batch / "state.json", {"status": "pending_retry"})
            with patch.object(adaptive, "resolve_collection", side_effect=AssertionError("Must allow pending")):
                footprints, pending = checker.development_footprints(report)
            self.assertEqual(footprints, [feature])
            self.assertEqual(pending[0]["status"], "pending_retry")

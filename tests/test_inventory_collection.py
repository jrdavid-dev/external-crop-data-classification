import json
import tempfile
import unittest
from pathlib import Path

from crop_pipeline.sources.crop_inventory import inventory, remaining_counts
from crop_pipeline.sources.inventory_collection import local_collection_evidence


class CollectionEvidenceTests(unittest.TestCase):
    def test_union_of_submitted_and_tiff_records_keeps_plan_only_records(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            work = root / "data/pipeline_workspace"
            run = work / "imagery_collection_records/run"
            fields = run / "fields/2023"
            batch = run / "batch/pixel_tables"
            tiffs = work / "annual_sentinel2_imagery/california_dwr/2023"
            source = root / "data/source_datasets/california_dwr"
            for directory in (fields, batch, tiffs, source):
                directory.mkdir(parents=True)
            (fields / "sampled_download_regions.geojson").write_text(json.dumps({
                "features": [{"properties": {
                    "fragment_id": f"annual_{i}", "partition_group": f"california_dwr|US|2023|{i}",
                }} for i in range(1, 5)],
            }))
            (batch / "2023.json").write_text(json.dumps([{
                "task_id": "submitted", "submitted_at": "2026-11-26",
                "request_fingerprints": {"annual_1": "a", "annual_2": "b"},
            }]))
            for i in (2, 3):
                (tiffs / f"annual_{i}_2023.tif").touch()
            (source / "carrot_2023.geojson").write_text(json.dumps({
                "features": [{"properties": {
                    "COUNTY": "Tulare", "MAIN_CROP": "T6", "UniqueID": str(i),
                }} for i in range(1, 5)],
            }))
            keys, audit = local_collection_evidence(root)
            _, totals, _ = inventory(root)
            result = remaining_counts(root, totals, keys)
            carrot = result[(result["dataset"] == "California DWR") & (result["crop"] == "Carrot")].iloc[0]
            self.assertEqual(audit["both"], 1)
            self.assertEqual(audit["unique_exclusions"], 3)
            self.assertEqual(carrot["already_handled"], 3)
            self.assertEqual(carrot["remaining"], 1)

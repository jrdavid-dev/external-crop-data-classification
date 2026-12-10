"""Spatial cross-validation folds and proximity audit for E9."""

import unittest

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from crop_pipeline.revision import spatial


class RevisionSpatialTests(unittest.TestCase):
    def test_block_ids_follow_degree_grid(self):
        self.assertEqual(spatial.block_id(-19.87, 47.03, 0.05), "-398,940")
        self.assertEqual(spatial.block_id(-19.87, 47.03, 0.1), "-199,470")

    def test_blocked_folds_never_split_a_block_and_keep_all_crops(self):
        crops = ["carrot", "cabbage", "potato"] * 20
        blocks = [f"b{i // 3}" for i in range(60)]
        used, splits = spatial.make_folds(list(range(60)), crops, blocks)
        self.assertEqual(used, 5)
        for train, test in splits:
            self.assertFalse({blocks[i] for i in train} & {blocks[i] for i in test})
            self.assertEqual({crops[i] for i in test}, {"carrot", "cabbage", "potato"})

    def test_fold_count_drops_when_cabbage_is_concentrated(self):
        crops = ["carrot"] * 20 + ["potato"] * 20 + ["cabbage"] * 6
        blocks = [f"m{i % 10}" for i in range(40)] + ["c1"] * 3 + ["c2"] * 3
        used, splits = spatial.make_folds(list(range(46)), crops, blocks)
        self.assertEqual(used, 2)
        self.assertEqual(len(splits), 2)

    def test_proximity_audit_reports_nearest_and_shared_blocks(self):
        parcels = {
            "a1": {"partition": "adaptation", "lat": 0.0, "lon": 0.0, "dtw_block": 1, "crop": "carrot", "country": "X"},
            "h1": {"partition": "held_out", "lat": 0.01, "lon": 0.0, "dtw_block": 2, "crop": "carrot", "country": "X"},
            "h2": {"partition": "held_out", "lat": 0.3, "lon": 0.3, "dtw_block": 1, "crop": "potato", "country": "X"},
        }
        rows = {row["partition_group"]: row for row in spatial.proximity_audit(parcels)}
        self.assertAlmostEqual(rows["h1"]["nearest_adaptation_km"], 1.11, places=2)
        self.assertTrue(rows["h1"]["shares_0.05_block"])
        self.assertFalse(rows["h2"]["shares_0.1_block"])
        self.assertTrue(rows["h2"]["shares_dtw_block"])

    def test_cross_validation_pools_one_prediction_per_parcel(self):
        rng = np.random.default_rng(0)
        crops = ["carrot", "cabbage", "potato"] * 10
        rows = []
        for index, crop in enumerate(crops):
            for _ in range(2):
                rows.append({"partition_group": f"p{index}", "crop": crop, "label_status": "reported",
                             "site_cell": "0,0", "f": float(crops.index(crop) + rng.normal(0, .1))})
        parcels = [f"p{i}" for i in range(30)]
        _, splits = spatial.make_folds(parcels, crops)
        template = RandomForestClassifier(n_estimators=10, random_state=0)
        pooled, folds = spatial.cross_validate(template, ["f"], rows, parcels, splits, dict.fromkeys(parcels, "c"))
        self.assertEqual(set(pooled), set(parcels))
        self.assertEqual(len(folds), 5)


if __name__ == "__main__":
    unittest.main()

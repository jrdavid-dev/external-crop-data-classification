from collections import Counter
import unittest

import numpy as np

from crop_pipeline.training import target_aware_selection as selection


class TargetAwareSelectionTests(unittest.TestCase):
    def test_blocked_folds_keep_three_fitting_references_per_crop(self):
        parcels = {}
        distributions = (("carrot",) * 8 + ("cabbage", "potato") * 3,
                         ("carrot", "potato"), ("carrot", "cabbage"), ("cabbage", "potato"),
                         ("carrot", "cabbage", "potato"))
        for block, crops in enumerate(distributions):
            for index, crop in enumerate(crops):
                parcels[f"{block}-{index}"] = {"block": block, "crop": crop, "partition": "adaptation"}
        # Remove one carrot from the smaller blocks, so the large block must be anchored.
        del parcels["4-0"]
        anchors, folds = selection.adaptation_folds(parcels)
        self.assertEqual({parcels[group]["block"] for group in anchors}, {0})
        scored = Counter(group for _, held in folds for group in held)
        self.assertEqual(scored, dict.fromkeys(set(parcels) - anchors, 1))
        for fit, held in folds:
            self.assertTrue(anchors <= fit)
            self.assertFalse({parcels[group]["block"] for group in fit} &
                             {parcels[group]["block"] for group in held})

    def test_rank_uses_three_same_crop_neighbors(self):
        source_crops, target_crops, source, target = {}, {}, {}, {}
        for crop in ("carrot", "cabbage", "potato"):
            for name, value in (("near", 1.0), ("far", 5.0)):
                key = f"{crop}-{name}"
                source[key] = np.full((8, 9), value)
                source_crops[key] = crop
            for i, value in enumerate((0.0, 1.0, 2.0, 100.0)):
                key = f"{crop}-{i}"
                target[key] = np.full((8, 9), value)
                target_crops[key] = crop
        ranking = selection.rank_parcels((source_crops, source), (target_crops, target), control_seed=42)
        for method in ("euclidean", "dtw"):
            for crop, ranked in ranking[method].items():
                self.assertEqual(list(ranked), [f"{crop}-near", f"{crop}-far"])

    def test_dtw_can_align_a_shifted_signal(self):
        source = np.array([[[0.0], [1.0], [1.0], [2.0]]])
        target = np.array([[[0.0], [0.0], [1.0], [2.0]]])
        self.assertEqual(selection.dtw_distances(source, target)[0, 0], 0)

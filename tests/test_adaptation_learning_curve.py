"""Regression checks for the locked adaptation budget comparisons."""

from collections import Counter
import unittest

from crop_pipeline.training import adaptation_learning_curve as curve
from crop_pipeline.training import balanced_experiment as balanced


class AdaptationLearningCurveTests(unittest.TestCase):
    def test_nested_site_balanced_draws_keep_cabbage_fixed_in_extension(self):
        selected = {
            f"{partition}-{crop}-{index}": {
                "partition": partition, "crop": crop, "site_cell": str(index % 3),
            }
            for partition in ("adaptation", "held_out")
            for crop, quota in balanced.QUOTAS[partition].items()
            for index in range(quota)
        }
        draws = list(curve.parcel_draws(selected))
        self.assertEqual(draws, list(curve.parcel_draws(dict(reversed(list(selected.items()))))))
        self.assertEqual(Counter(draw["budget"] for draw in draws),
                         {3: 5, 9: 5, 15: 5, 30: 5, 39: 5, 43: 5, 53: 5, 63: 5, 73: 1})
        self.assertEqual(draws[-1]["draw"], "all")
        self.assertGreater(len({tuple(draw["parcel_ids"]["carrot"]) for draw in draws if draw["budget"] == 3}), 1)

        for seed in curve.SEEDS:
            previous = {crop: set() for crop in curve.CROPS}
            for draw in (row for row in draws if row["draw"] in (str(seed), "all")):
                size = len(draw["parcel_ids"]["carrot"])
                self.assertEqual(len(draw["parcel_ids"]["potato"]), size)
                self.assertEqual(len(draw["parcel_ids"]["cabbage"]), min(size, 13))
                for crop, ids in draw["parcel_ids"].items():
                    self.assertEqual(len(set(ids)), len(ids))
                    self.assertTrue(previous[crop] <= set(ids))
                    self.assertTrue(all(selected[group]["partition"] == "adaptation" for group in ids))
                    previous[crop] = set(ids)
                    if len(ids) >= 3:
                        self.assertEqual(len({selected[group]["site_cell"] for group in ids[:3]}), 3)

    def test_paired_changes_use_parcel_identity_and_check_holdout(self):
        def result(predictions):
            return {
                "predictions": [
                    {"partition_group": group, "crop": "cabbage", "prediction": prediction}
                    for group, prediction in predictions.items()
                ],
                "metrics": {"macro_f1": .5, "per_crop": {"cabbage": {"support": 3}}},
            }

        baseline = result({"a": "potato", "b": "cabbage", "c": "cabbage"})
        observed = result({"b": "carrot", "c": "cabbage", "a": "cabbage"})
        _, crops, predictions = curve.score_records(observed, baseline, {"budget": 39})
        self.assertEqual(crops[0]["wrong_to_right"], 1)
        self.assertEqual(crops[0]["right_to_wrong"], 1)
        self.assertEqual(crops[0]["correct_parcels"], 2)
        self.assertEqual(predictions[0]["baseline_prediction"], "cabbage")
        with self.assertRaisesRegex(ValueError, "identical parcel IDs"):
            curve.score_records(result({"a": "potato"}), baseline, {"budget": 39})

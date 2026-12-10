"""Bootstrap and chance-baseline checks for the revision analyses."""

import unittest

import numpy as np

from crop_pipeline.revision import statistics


def member(predictions, crops=None, campaign="jecam"):
    crops = crops or ["carrot", "cabbage", "potato"] * (len(predictions) // 3)
    return {f"p{index:03d}": (campaign, crop, predicted)
            for index, (crop, predicted) in enumerate(zip(crops, predictions, strict=True))}


class RevisionStatisticsTests(unittest.TestCase):
    def test_uniform_expectation_matches_plan_numbers(self):
        expected = statistics.uniform_random_expectation({"carrot": 70, "cabbage": 30, "potato": 70})
        self.assertAlmostEqual(expected["macro_f1"], 0.323, places=3)
        self.assertAlmostEqual(expected["overall_accuracy"], 1 / 3)

    def test_uniform_simulation_centres_on_chance(self):
        crops = ["carrot"] * 70 + ["cabbage"] * 30 + ["potato"] * 70
        result = statistics.uniform_random_simulation(member(crops, crops), repetitions=2000)
        self.assertAlmostEqual(result["overall_accuracy"]["mean"], 1 / 3, delta=0.01)
        self.assertLess(result["macro_f1"]["p2_5"], 0.323)
        self.assertGreater(result["macro_f1"]["p97_5"], 0.323)

    def test_paired_difference_of_identical_members_is_exactly_zero(self):
        first = member(["carrot", "potato", "potato"] * 10)
        result = statistics.paired_difference(first, dict(first), repetitions=500)
        self.assertEqual(result["difference"]["estimate"], 0)
        self.assertEqual((result["difference"]["ci_low"], result["difference"]["ci_high"]), (0, 0))
        self.assertEqual(statistics.verdict(result["difference"]), "not distinguishable")

    def test_paired_difference_detects_a_clear_improvement(self):
        truth = ["carrot", "cabbage", "potato"] * 20
        weak = member(["carrot"] * 60, truth)
        strong = member(truth, truth)
        result = statistics.paired_difference(weak, strong, repetitions=500)
        self.assertGreater(result["difference"]["ci_low"], 0)
        self.assertEqual(statistics.verdict(result["difference"]), "supported")

    def test_paired_requires_matching_parcels(self):
        with self.assertRaises(ValueError):
            statistics.paired_difference(member(["carrot"] * 3), member(["carrot"] * 6), repetitions=10)

    def test_unpaired_difference_accepts_different_subsets(self):
        truth = ["carrot", "cabbage", "potato"] * 5
        right = {f"a{k}": v for k, v in member(truth, truth).items()}
        wrong = {f"b{k}": v for k, v in member(["potato", "carrot", "cabbage"] * 5, truth).items()}
        result = statistics.unpaired_difference(wrong, right, repetitions=300)
        self.assertEqual(result["difference"]["estimate"], 1.0)

    def test_describe_omits_macro_f1_without_every_crop(self):
        values = statistics.describe(member(["carrot", "potato"], ["carrot", "potato"]))
        self.assertIsNone(values["macro_f1"])
        self.assertEqual(values["accuracy"], 1.0)
        self.assertIsNone(values["per_crop"]["cabbage"]["recall"])

    def test_below_chance_requires_whole_interval_below(self):
        self.assertTrue(statistics.below_chance({"ci_high": 0.30}, 0.323))
        self.assertFalse(statistics.below_chance({"ci_high": 0.33}, 0.323))

    def test_campaign_strata_keep_each_campaign_crop_size(self):
        rows = [("a", "carrot", "carrot")] * 4 + [("b", "carrot", "carrot")] * 2
        draws = statistics.external_report.parcel_draws(rows, 50, np.random.default_rng(1))
        self.assertTrue(np.all(draws[:, :4] < 4))
        self.assertTrue(np.all(draws[:, 4:] >= 4))


if __name__ == "__main__":
    unittest.main()

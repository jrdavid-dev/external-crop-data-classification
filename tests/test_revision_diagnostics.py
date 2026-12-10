"""Transfer-gap diagnostics E1, E3, E4 and E5 on synthetic inputs."""

import unittest

import numpy as np

from crop_pipeline.revision import diagnostics


def pixel(group, crop, value, offset=0.0):
    return {"partition_group": group, "crop": crop, "bin_01_NDVI": value + offset, "bin_02_B8": 2 * value + offset}


class RevisionDiagnosticsTests(unittest.TestCase):
    def test_feature_parts(self):
        self.assertEqual(diagnostics.feature_parts("bin_03_NDVI"), (3, "NDVI"))
        self.assertEqual(diagnostics.feature_parts("bin_08_B11"), (8, "B11"))

    def test_smd_is_in_european_standard_deviation_units(self):
        source = np.array([[0.0], [2.0]] * 3)
        target = np.array([[3.0], [5.0]] * 3)
        crops = np.array(["carrot"] * 6)
        mean, scale = diagnostics.standardizer(source)
        rows = diagnostics.shift_table(source, target, crops, crops, ["bin_01_NDVI"], mean, scale)
        self.assertAlmostEqual(rows[0]["smd"], 3.0)
        self.assertAlmostEqual(rows[0]["wasserstein"], 3.0)

    def test_domain_classifier_separates_shifted_domains_with_parcel_groups(self):
        rng = np.random.default_rng(0)
        source = [pixel(f"e{i}", "carrot", rng.normal()) for i in range(40) for _ in range(2)]
        target = [pixel(f"t{i}", "carrot", rng.normal(), offset=5) for i in range(20) for _ in range(2)]
        sampled_source, sampled_target = diagnostics.domain_sample(source, target, rng, cap=1)
        self.assertEqual(len({r["partition_group"] for r in sampled_source}), 20)
        self.assertEqual(len(sampled_target), 20)
        result = diagnostics.domain_classifier(sampled_source, sampled_target, ["bin_01_NDVI", "bin_02_B8"])
        self.assertGreater(result["auc"], 0.95)
        self.assertEqual(len(result["importances"]), 2)

    def test_nearest_centroid(self):
        train = np.array([[0.0], [0.2], [5.0], [5.2], [10.0]])
        labels = np.array(["carrot", "carrot", "cabbage", "cabbage", "potato"])
        np.testing.assert_array_equal(diagnostics.nearest_centroid(train, labels, np.array([[4.0], [9.0]])),
                                      ["cabbage", "potato"])

    def test_pixel_and_area_bins(self):
        self.assertEqual([diagnostics.pixel_bin(n) for n in (1, 3, 4, 6, 7, 20)],
                         ["1-3", "1-3", "4-6", "4-6", "7-20", "7-20"])
        with self.assertRaises(ValueError):
            diagnostics.pixel_bin(0)
        edges = diagnostics.area_bins([0.1, 0.2, 0.3, None])
        self.assertEqual(diagnostics.area_bin(0.05, edges), "small")
        self.assertEqual(diagnostics.area_bin(None, edges), "unknown")

    def test_coverage_split_uses_only_holdout(self):
        table = [{"partition_group": "a", "partition": "held_out", "covered:aligned_matched": True},
                 {"partition_group": "b", "partition": "held_out", "covered:aligned_matched": False},
                 {"partition_group": "c", "partition": "adaptation", "covered:aligned_matched": True}]
        self.assertEqual(diagnostics.coverage_split(table), ({"a"}, {"b"}))


if __name__ == "__main__":
    unittest.main()

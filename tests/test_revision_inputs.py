"""Per-parcel revision inputs: coverage, locations, probabilities and countries."""

import unittest

import numpy as np

from crop_pipeline.revision import foundation, inputs


class FakeModel:
    classes_ = np.array(["cabbage", "carrot", "potato"])

    def predict_proba(self, matrix):
        return np.tile([0.2, 0.5, 0.3], (len(matrix), 1))


class RevisionInputTests(unittest.TestCase):
    def test_window_coverage_includes_start_and_excludes_end(self):
        rows = [{"partition_group": "a", "window_start": "2019-05-01", "window_end": "2019-09-01"},
                {"partition_group": "b", "window_start": "2019-05-01", "window_end": "2019-09-01"},
                {"partition_group": "c", "window_start": "2019-05-01", "window_end": "2019-09-01"},
                {"partition_group": "d", "window_start": "2019-01-01", "window_end": "2019-03-01"},
                {"partition_group": "d", "window_start": "2019-05-01", "window_end": "2019-09-01"}]
        dates = {"a": "2019-05-01", "b": "2019-09-01", "d": "2019-02-10"}
        self.assertEqual(inputs.window_coverage(rows, dates), {"a": True, "b": False, "c": False, "d": True})

    def test_country_rules(self):
        self.assertEqual(inputs.country({"partition": "held_out", "site_cell": "-20,47"}), "Madagascar")
        self.assertEqual(inputs.country({"partition": "held_out", "site_cell": "15,-16"}), "Senegal")
        self.assertEqual(inputs.country({"partition": "adaptation", "site_cell": "1,34",
                                         "test_cohort": inputs.KENYA_COHORT}), "Kenya")
        self.assertEqual(inputs.country({"partition": "train", "site_cell": "52,5"}), "Europe")
        with self.assertRaises(ValueError):
            inputs.country({"partition": "held_out", "site_cell": "40,10"})

    def test_parcel_location_is_mean_pixel_position_in_wgs84(self):
        rows = [{"partition_group": "a", "source_crs": "EPSG:32631", "x": 500000.0, "y": 0.0},
                {"partition_group": "a", "source_crs": "EPSG:32631", "x": 500000.0, "y": 0.0}]
        lat, lon = inputs.parcel_lonlat(rows)["a"]
        self.assertAlmostEqual(lat, 0.0, places=6)
        self.assertAlmostEqual(lon, 3.0, places=6)

    def test_probabilities_follow_crop_order_and_parcel_mean(self):
        rows = [{"partition_group": "a", "f": 1}, {"partition_group": "a", "f": 2}, {"partition_group": "b", "f": 3}]
        probabilities = inputs.class_probabilities(FakeModel(), rows, ["f"])
        np.testing.assert_allclose(probabilities[0], [0.5, 0.2, 0.3])
        parcels = inputs.parcel_probabilities(rows, probabilities)
        self.assertEqual(list(parcels), ["a", "b"])
        self.assertEqual(inputs.decision(parcels["a"]), "carrot")

    def test_confidence_top_and_lead(self):
        top, lead = foundation.confidence([[0.6, 0.3, 0.1], [0.34, 0.33, 0.33]])
        np.testing.assert_allclose(top, [0.6, 0.34])
        np.testing.assert_allclose(lead, [0.3, 0.01])


if __name__ == "__main__":
    unittest.main()

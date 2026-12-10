"""E2 NDVI curve helpers."""

import unittest

from crop_pipeline.revision import profiles


def quality(name, start, fraction):
    return {"name": name, "start": start, "valid_fraction": fraction}


def pixel(name, x, b4, b8, valid=1):
    return {"name": name, "x": x, "y": 0.0, "valid": valid, "B4": b4, "B5": b4, "B8": b8, "B11": b4}


class RevisionProfileTests(unittest.TestCase):
    def test_bins_use_usable_valid_pixels_and_respect_the_80_percent_rule(self):
        q = [quality("a", "2019-01-01", 1.0), quality("b", "2019-01-16", 0.5)]
        p = [pixel("a", 1.0, 0.1, 0.3), pixel("a", 2.0, 0.1, 0.9), pixel("a", 3.0, 0.5, 0.5),
             pixel("a", 9.0, 0.0, 1.0), pixel("b", 1.0, 0.1, 0.3)]
        usable = {(1.0, 0.0), (2.0, 0.0), (3.0, 0.0)}
        rows = profiles.parcel_bins(q, p, usable)
        self.assertAlmostEqual(rows[0]["NDVI"], 0.5)  # median of 0.5, 0.8, 0.0
        self.assertEqual(rows[0]["usable_valid_pixels"], 3)
        self.assertIsNone(rows[1]["NDVI"])
        self.assertFalse(rows[1]["passes_80pct"])

    def test_invalid_pixels_are_ignored(self):
        rows = profiles.parcel_bins([quality("a", "2019-01-01", 0.9)],
                                    [pixel("a", 1.0, 0.1, 0.3, valid=0)], {(1.0, 0.0)})
        self.assertIsNone(rows[0]["NDVI"])

    def test_regions_combine_and_curves_count_parcels(self):
        base = {"crop": "carrot", "domain": "Europe", "year": 2020, "interval": "x", "start": "2020-01-01",
                "usable_valid_pixels": 2, "NDRE": None, "NDMI": None}
        table = [{**base, "partition_group": "p", "bin": 1, "NDVI": 0.2},
                 {**base, "partition_group": "p", "bin": 1, "NDVI": 0.4},
                 {**base, "partition_group": "q", "bin": 1, "NDVI": None}]
        parcels = profiles.combine_regions(table)
        self.assertEqual(len(parcels), 2)
        self.assertAlmostEqual(parcels[0]["NDVI"], 0.3)
        summary = profiles.curve_summary(parcels)
        self.assertEqual(summary[0]["parcels"], 1)

    def test_half_month_position(self):
        self.assertEqual(profiles.half_month_position("2019-01-01"), 0)
        self.assertEqual(profiles.half_month_position("2019-05-16"), 9)
        self.assertAlmostEqual(profiles.half_month_position("2019-03-08"), 4 + 7 / 15)


if __name__ == "__main__":
    unittest.main()

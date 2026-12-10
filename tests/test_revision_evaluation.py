"""E7 comparison list and exclusion funnel."""

import unittest

from crop_pipeline.revision import evaluation, exclusions


def record(**overrides):
    base = {"uid": "jecam:1", "crop": "carrot", "country": "Madagascar", "source": "cropharvest_jecam",
            "in_screened_table": True, "reliable": True, "kenya_primary_registration": None,
            "entered_imagery": True, "greenup_window": True, "fixed_80pct_pixels": 4,
            "matched_pixels": 4, "selected_partition": "held_out"}
    return {**base, **overrides}


class RevisionEvaluationTests(unittest.TestCase):
    def test_comparisons_cover_the_plan(self):
        labels = [label for _, label, _, _ in evaluation.comparisons()]
        self.assertIn("aligned − fixed, direct transfer", labels)
        self.assertEqual(sum("negative-transfer" in label for label in labels), 2)
        self.assertEqual(sum("baseline RF" in label for label in labels), 8)
        for _, _, first, second in evaluation.comparisons():
            self.assertNotEqual(first, second)

    def test_funnel_is_sequential_and_counts_each_step(self):
        records = [record(), record(uid="jecam:2", greenup_window=False, selected_partition=""),
                   record(uid="jecam:3", fixed_80pct_pixels=0, selected_partition=""),
                   record(uid="k", source="jrc_kenya_field_campaign", country="Kenya", crop="cabbage",
                          in_screened_table=None, reliable=None, kenya_primary_registration=False,
                          selected_partition="")]
        totals = [row["parcels"] for row in exclusions.funnel(records) if row["country"] == "all"]
        self.assertEqual(totals, [4, 3, 3, 2, 1, 1, 1])

    def test_country_and_identity_helpers(self):
        self.assertEqual(exclusions.jecam_country(-19.9), "Madagascar")
        self.assertEqual(exclusions.jecam_country(14.7), "Senegal")
        self.assertEqual(exclusions.uid("cropharvest|jecam|2019|jecam:7380"), "jecam:7380")
        self.assertTrue(exclusions.regional("Short_Rain2022:kenya_shortrain2022_survey_polygons:76"))
        self.assertFalse(exclusions.regional("eurocrops|NL|2020|1544214"))


if __name__ == "__main__":
    unittest.main()

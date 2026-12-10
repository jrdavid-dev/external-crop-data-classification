"""E6 confidence rule and the chunked E12 applicability reference."""

import unittest

import numpy as np
import pandas as pd

from crop_pipeline.paoay import applicability as paoay_applicability
from crop_pipeline.revision import applicability


class RevisionApplicabilityTests(unittest.TestCase):
    def test_confidence_rule_boundaries(self):
        passed = applicability.confident([[0.60, 0.30, 0.10], [0.59, 0.21, 0.20],
                                          [0.60, 0.51, 0.0], [0.70, 0.20, 0.10]])
        np.testing.assert_array_equal(passed, [True, False, False, True])

    def test_rule_table_reports_share_and_accuracy(self):
        frame = pd.DataFrame({"window": "w", "partition": "held_out", "crop": ["carrot", "carrot", "potato"],
                              "p_carrot": [0.9, 0.4, 0.8], "p_cabbage": [0.05, 0.35, 0.1], "p_potato": [0.05, 0.25, 0.1]})
        rows = {r["crop"]: r for r in applicability.rule_table(frame, "pixel")}
        self.assertAlmostEqual(rows["all"]["share_passing"], 2 / 3)
        self.assertAlmostEqual(rows["all"]["accuracy_passing"], 0.5)
        self.assertEqual(rows["all"]["accuracy_failing"], 1.0)

    def test_chunked_reference_matches_paoay_implementation(self):
        rng = np.random.default_rng(3)
        train = rng.normal(size=(130, 4))
        groups = np.repeat(np.arange(26), 5)
        weights = np.array([0.4, 0.3, 0.2, 0.1])
        expected = paoay_applicability.training_reference(train, groups, weights)
        observed = applicability.training_reference(train, groups, weights, chunk=17)
        self.assertAlmostEqual(observed["mean_distance"], expected["mean_distance"], places=10)
        np.testing.assert_allclose(observed["training_di"], expected["training_di"])
        self.assertAlmostEqual(observed["threshold"], expected["threshold"])

    def test_parcel_majority(self):
        rows = [{"partition_group": "a"}, {"partition_group": "a"}, {"partition_group": "b"}]
        shares = applicability.parcel_applicability(rows, np.array([0.1, 0.9, 0.2]), 0.5)
        self.assertEqual(shares, {"a": 0.5, "b": 1.0})


if __name__ == "__main__":
    unittest.main()

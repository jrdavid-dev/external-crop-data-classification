import unittest

import numpy as np
from shapely.geometry import box

from crop_pipeline.sources.inventory_overlap import overlap_mask


class InventoryOverlapTests(unittest.TestCase):
    def test_repeat_field_excluded_but_touching_and_partial_fields_remain(self):
        references = np.array([box(0, 0, 10, 10), box(0, 0, 10, 10)])
        candidates = np.array([
            box(0, 0, 10, 10), box(2, 0, 12, 10), box(3, 0, 13, 10),
            box(10, 0, 20, 10), box(0, 0, 20, 20),
        ])
        np.testing.assert_array_equal(overlap_mask(candidates, references),
                                      [True, True, False, False, False])

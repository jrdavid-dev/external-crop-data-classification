import json
import unittest

from shapely.geometry import box, mapping

from crop_pipeline.sources.test_cohort import KENYA_CABBAGE
from crop_pipeline.training.matched_experiments import adaptation_split, spatial_blocks


class AdaptationSplitTests(unittest.TestCase):
    def test_intersecting_blocks_can_be_written_to_json(self):
        parcels = {group: ("cabbage", "jecam") for group in ("a", "b")}
        footprints = [
            {"geometry": mapping(box(0, 0, 1, 1)),
             "properties": {"partition_group": group, "crop": "cabbage"}}
            for group in parcels
        ]
        _, blocks = spatial_blocks(parcels, footprints)
        self.assertEqual(blocks[0], blocks[1])
        self.assertEqual(json.loads(json.dumps(blocks)), blocks)

    def test_keeps_nearby_fields_together_and_holds_out_both_sources(self):
        parcels, footprints = {}, []
        for source, crops, latitude in (
            ("jecam", ("carrot", "cabbage", "potato"), -18),
            (KENYA_CABBAGE, ("cabbage",), 0),
        ):
            for crop in crops:
                for index in range(5):
                    group = f"{source}-{crop}-{index}"
                    parcels[group] = (crop, source)
                    lon = 36 + index * .07
                    lat = latitude + ("carrot", "cabbage", "potato").index(crop) * .09
                    if source == "jecam" and crop == "carrot" and index == 1:
                        lon = 36.001
                    footprints.append({
                        "type": "Feature", "geometry": mapping(box(lon, lat, lon + .0003, lat + .0003)),
                        "properties": {"crop": crop, "partition_group": group, "parcel_id": group},
                    })
        groups, blocks = spatial_blocks(parcels, footprints)
        lookup = dict(zip(groups, blocks, strict=True))
        self.assertEqual(lookup["jecam-carrot-0"], lookup["jecam-carrot-1"])
        split = adaptation_split(parcels, footprints)
        self.assertEqual(split, adaptation_split(parcels, reversed(footprints)))
        for partition in ("adaptation", "held_out"):
            selected = [row for row in split.values() if row["partition"] == partition]
            self.assertEqual({row["crop"] for row in selected}, {"carrot", "cabbage", "potato"})
            self.assertEqual({row["test_cohort"] for row in selected}, {"jecam", KENYA_CABBAGE})
        self.assertEqual(split["jecam-carrot-0"]["partition"], split["jecam-carrot-1"]["partition"])

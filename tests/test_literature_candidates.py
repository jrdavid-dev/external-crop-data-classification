import tempfile
import unittest
from unittest.mock import Mock
from pathlib import Path

from shapely.geometry import box, mapping

from crop_pipeline import literature_candidates as candidates
from crop_pipeline.sources import annual


def review(candidate_id="kazaure-gada-a", year=2021):
    return {
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "geometry": mapping(box(8.4604, 12.5834, 8.4611, 12.5841)),
            "properties": {"candidate_id": candidate_id, "year": year,
                           "parcel_id": "gada-example", "evidence": "Synthetic test fixture"},
        }],
    }


class LiteratureCandidateTests(unittest.TestCase):
    def test_only_reviewed_audit_fields_enter_annual_plan(self):
        for candidate_id, year in (("outside-audit", 2021), ("kazaure-gada-a", 2022),
                                   ("santa-akum-cabbage", 2019)):
            with self.subTest(candidate_id=candidate_id, year=year), self.assertRaises(ValueError):
                candidates.reviewed_features(review(candidate_id, year))
        features = candidates.reviewed_features(review())
        with tempfile.TemporaryDirectory() as folder:
            plan = annual.prepare_source(candidates.SOURCE, features, Path(folder), {})
            self.assertEqual(set(plan["years"]), {"2021"})
            self.assertEqual(plan["estimate"]["parcels"], 1)
            regions = annual.read_regions(plan["years"]["2021"])
            self.assertTrue(all(r["properties"]["partition"] == "test" for r in regions))
            self.assertEqual(annual.collect_source(plan, folder, "", enabled=False)["status"],
                             "disabled")

    def test_catalog_queries_only_dated_anchors(self):
        ee = Mock()
        collection = ee.ImageCollection.return_value
        filtered = collection.filterBounds.return_value
        ee.List.side_effect = lambda sizes: Mock(getInfo=Mock(return_value=[1] * len(sizes)))
        rows = {r["candidate_id"]: r for r in candidates.scene_inventory(ee)}
        self.assertEqual(len({r["site"] for r in rows.values()}), 8)
        self.assertEqual(collection.filterBounds.call_count, 14)
        self.assertEqual(rows["kazaure-gada-a"]["fixed_bins_occupied"], {"2020": 8, "2021": 8})
        self.assertEqual(rows["niayes-potato"]["status"], "missing_date_or_location")
        filtered.filterDate.assert_any_call("2020-12-01", "2021-04-01")

    def test_repeated_outline_across_years_cannot_enter_twice(self):
        document = review()
        repeated = review(year=2020)["features"][0]
        repeated["properties"]["parcel_id"] = "another-id"
        document["features"].append(repeated)
        with self.assertRaisesRegex(ValueError, "overlapping field"):
            candidates.reviewed_features(document)

    def test_matched_counts_intersect_locations_and_cap_each_parcel(self):
        rows = [{"partition_group": "gada", "region_id": "tile", "source_crs": "EPSG:32632",
                 "x": i * 10, "y": 100} for i in range(25)]
        aligned = [{**row} for row in rows[1:]] + [{**rows[0], "region_id": "different"}]
        self.assertEqual(candidates.matched_counts({"fixed": rows, "aligned": aligned}), {"gada": 20})
        self.assertEqual(candidates.matched_counts({"fixed": rows[:1], "aligned": aligned}), {})

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from shapely.geometry import box, mapping

from crop_pipeline.common import interval_bins
from crop_pipeline.imagery.quality import STUDY_BANDS
from crop_pipeline.windows import annual_archive, external, matched_window_export, seasons


class MatchedWindowExportTests(unittest.TestCase):
    def test_earliest_complete_window_overlap_and_cap_survive_streaming(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            regions, quality, paths = [], [], {}
            for group, locations in (("matched", range(22)), ("fixed-only", [0])):
                properties = {
                    "fragment_id": group, "partition_group": group, "crop": "cabbage",
                    "source_year": 2022, "source_dataset": "francecrops",
                    "partition": external.DEVELOPMENT, "selected_pixels": len(locations),
                }
                regions.append({"geometry": mapping(box(0, 0, 1, 1)), "properties": properties})
                pixels = []
                for interval in interval_bins(2022)[8:20]:
                    quality.append({**interval, "region_id": group, "status": "quality_pass", "valid_fraction": 1})
                    pixels.extend({
                        **interval, "region_id": group, "x": x * 10, "y": 5,
                        "source_crs": "EPSG:32630", "valid": True, "clear_count": 1,
                        **{band: 1000 + i * 100 for i, band in enumerate(STUDY_BANDS)},
                    } for x in locations)
                path = root / f"{group}.parquet"
                annual_archive.write_pixel_partition(path, pixels)
                paths[group] = path
            windows = [{
                **regions[0]["properties"], "region_id": "matched",
                "season_key": f"candidate-{month}", "window_start": f"2022-{month}-01",
                "window_end": f"2022-{end}-01", "label_status": "reported",
            } for month, end in (("04", "08"), ("06", "10"), ("07", "11"))]
            analysis = SimpleNamespace(
                regions=regions, estimated_windows=windows, accepted_seasons=[],
                quality_rows=quality, pixel_rows=annual_archive.PixelPartitions(paths),
            )
            result = matched_window_export.save_windows(analysis, root, {
                "matched_only": True, "maximum_onset_gap_days": 25, "quality": str(root / "quality.json"),
                "development_split_policy": external.SPLIT_POLICY,
            })
            data = json.loads(result.read_text())
            expected = set(external.capped_keys(
                ("matched", "matched", "EPSG:32630", float(x * 10), 5.) for x in range(1, 22)
            ))
            for recipe in ("fixed", "aligned"):
                self.assertEqual({external.pixel_key(row) for row in data[recipe]}, expected)
            self.assertEqual({row["window_start"] for row in data["aligned"]}, {"2022-06-01"})
            self.assertFalse(list(root.glob("matched_spool_*")))
            self.assertFalse((root / "seasons/cycle_candidates").exists())
            external.export_features(result)
            exclusions = json.loads((root / "development_overlap_exclusions.json").read_text())
            self.assertEqual(exclusions["fixed"]["shared_locations"], 1)
            development = json.loads((root / "features_development.json").read_text())
            self.assertEqual(set(development["rows"]), {"fixed_matched", "aligned_matched"})

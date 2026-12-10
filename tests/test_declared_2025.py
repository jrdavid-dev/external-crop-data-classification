import gzip
import json
import tempfile
import unittest
from pathlib import Path

from shapely.geometry import box, mapping

from crop_pipeline.sources.declared_2025 import load_references


class DeclarationSnapshotTests(unittest.TestCase):
    def test_reference_uses_source_year_and_native_identity(self):
        source = "netherlands_brp"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "references.geojson.gz"
            record = {
                "properties": {"record_id": "parcel-1", "class": "Carrot",
                               "year": 2025, "native_label": "2717"},
                "geometry": mapping(box(4, 51, 4.001, 51.001)),
            }
            data = {"provenance": {"source": source, "year": 2025, "dataset": "BRP",
                                   "input_sha256": "revision"}, "features": [record]}
            with gzip.open(path, "wt") as stream:
                json.dump(data, stream)
            features, _ = load_references(path, source)
            with self.assertRaisesRegex(ValueError, "Snapshot must contain"):
                load_references(path, "mainland_france_rpg")

        props = features[0]["properties"]
        self.assertEqual(props["partition_group"], "netherlands_brp|NL|2025|parcel-1")
        self.assertEqual(props["source_class_code"], "2717")
        self.assertEqual(props["source_crs"], "EPSG:32631")

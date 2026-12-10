import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from crop_pipeline.sources.crop_inventory import TARGETS, classify, dutch_2020, inventory, paoay_notes


class CropInventoryTests(unittest.TestCase):
    def test_native_labels_keep_crop_boundaries(self):
        cases = [
            ("Chinese kool, productie", True, "Chinese cabbage", "Target"),
            ("Brocolli, zaden en opkweekmateriaal", True, "Broccoli", "Target"),
            ("Kroten/rode bieten, productie", True, "Beetroot", "Target"),
            ("pomme de terre féculière", False, "Potato", "Target"),
            ("betterave non fourragère / bette", False, None, "Ambiguous"),
            ("cauliflower and brocoli", False, None, "Ambiguous"),
            ("sweet potato", False, None, "Other source label"),
        ]
        for label, dutch, crop, status in cases:
            with self.subTest(label=label):
                self.assertEqual(classify(label, dutch), (crop, status))

    def test_shapefile_reader_uses_named_columns(self):
        fields = pd.DataFrame({"gewas": ["Waspeen, productie"], "gewascode": ["2783"], "objectid": [1]})
        with patch("crop_pipeline.sources.crop_inventory.pyogrio.read_dataframe", return_value=fields):
            self.assertEqual(dutch_2020(Path("test.zip")), {
                ("Netherlands", 2020, "2783", "Waspeen, productie"): 1,
            })

    def test_notes_count_each_crop_once_per_reference_area(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "notes.csv"
            with path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["reference_id", "original_notes"])
                writer.writerow(["area1", "Carrot, carrots, wombok (Chinese cabbage)"])
            counts = paoay_notes(path)
        self.assertEqual(sum(counts.values()), 2)
        self.assertEqual({classify(label)[0] for _, _, _, label in counts},
                         {"Carrot", "Chinese cabbage"})

    def test_extract_scope_and_missing_source_are_distinct(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "data/source_datasets/california_dwr/carrot_2023.geojson"
            path.parent.mkdir(parents=True)
            path.write_text('{"features":[{"properties":{"COUNTY":"Tulare","MAIN_CROP":"T6"}}]}')
            _, summary, _ = inventory(root)
        california = summary[summary["dataset"].eq("California DWR")].set_index("crop")
        self.assertEqual(set(california.index), set(TARGETS))
        self.assertEqual(california.loc["Carrot", "count"], 1)
        self.assertEqual(california.loc["Onion", "status"], "Outside extract scope")
        self.assertTrue(pd.isna(california.loc["Onion", "count"]))
        self.assertTrue(summary[summary["dataset"].eq("EuroCrops")]["status"].eq("Missing source").all())

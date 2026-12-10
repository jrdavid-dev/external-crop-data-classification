"""Run the balanced notebook on a small local fixture without real-data fitting."""

from contextlib import chdir, redirect_stdout
from itertools import count
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from sklearn.ensemble import RandomForestClassifier

from crop_pipeline.common import save_json
from crop_pipeline.sources.test_cohort import KENYA_CABBAGE
from crop_pipeline.training import balanced_experiment as experiment
from crop_pipeline.training import dtw_workflow, notebook_workflow as workflow


class BalancedExperimentTests(unittest.TestCase):
    def test_adaptation_multipliers_preserve_equal_crop_budgets(self):
        crops = ("carrot", "cabbage", "potato")
        origin_and_crops = [
            ("temperate", crops),
            ("adaptation", ("carrot", "carrot", "cabbage", "potato", "potato")),
        ]
        rows = [
            {"crop": crop, "partition_group": f"{origin}-{index}", "label_status": "reported"}
            for origin, labels in origin_and_crops for index, crop in enumerate(labels)
        ]
        standard = experiment.exploratory.normalized_training_weights(rows, experiment.model_comparisons.WEIGHTS)
        for multiplier in experiment.ADAPTATION_MULTIPLIERS:
            weighted = experiment.adaptation_weights(rows, 3, multiplier)
            for crop in crops:
                temperate = [i for i, row in enumerate(rows[:3]) if row["crop"] == crop]
                adaptation = [i for i, row in enumerate(rows) if i >= 3 and row["crop"] == crop]
                crop_factor = experiment.CABBAGE_ADAPTATION_FACTOR if crop == "cabbage" else 1
                self.assertAlmostEqual(sum(weighted[temperate + adaptation]), len(rows) / 3)
                self.assertAlmostEqual(
                    sum(weighted[adaptation]) / sum(weighted[temperate]),
                    multiplier * crop_factor * sum(standard[adaptation]) / sum(standard[temperate]),
                )

    def test_regional_round_robin_covers_small_sites_before_repeating(self):
        candidates = {
            "a1": {"site_cell": "0,0"}, "a2": {"site_cell": "0,0"},
            "a3": {"site_cell": "0,0"}, "b": {"site_cell": "1,0"},
        }
        selected = experiment.select_by_region(candidates, 2)
        self.assertEqual({candidates[group]["site_cell"] for group in selected}, {"0,0", "1,0"})
        self.assertEqual(selected, experiment.select_by_region(dict(reversed(candidates.items())), 2))

    def test_small_notebook_run_preserves_split_and_scores_identical_holdout(self):
        crops = ("carrot", "cabbage", "potato")
        quotas = {name: dict.fromkeys(crops, 1) for name in experiment.QUOTAS}
        quotas["adaptation"]["cabbage"] = 3
        quotas["held_out"]["cabbage"] = 7
        development, test, split = [], [], {}
        locations = count(1)

        def add(crop, partition, *, block=None, kenya=False):
            x = next(locations)
            tropical = block is not None
            cohort = KENYA_CABBAGE if kenya else "jecam"
            row = {
                "crop": crop, "partition_group": str(x), "region_id": str(x),
                "partition": "test" if tropical else partition,
                "source_dataset": (KENYA_CABBAGE if kenya else "cropharvest") if tropical else "francecrops",
                "site_cell": f"0,{x % 3}", "source_crs": "EPSG:32631",
                "x": x * 10, "y": 5, "signal": crops.index(crop), "label_status": "reported",
            }
            if tropical:
                row["test_cohort"] = cohort
                split[str(x)] = {"block": block, "partition": partition, "test_cohort": cohort, "crop": crop}
            (test if tropical else development).append(row)

        for crop in crops:
            for partition in ("train", "validation"):
                add(crop, partition)
            if crop != "cabbage":
                add(crop, "adaptation", block=next(locations))
                add(crop, "held_out", block=next(locations))
        add("cabbage", "held_out", block=31)
        for block in range(100, 109):
            add("cabbage", "adaptation" if block < 102 else "held_out", block=block, kenya=True)
        data = [
            {"timing_policy": {"maximum_onset_gap_days": 25},
             "rows": {window: rows for window in ("fixed_matched", "aligned_matched")}}
            for rows in (development, test)
        ]
        index = {window: {"path": "fixture"} for window in ("fixed_matched", "aligned_matched")}
        notebook = Path(__file__).resolve().parents[1] / "notebooks/testing/03_adaptation.ipynb"
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "pyproject.toml").touch()
            saved = root / "pipeline_outputs/matched_experiments/run_a3a70e3c1c4f"
            save_json(saved / "parcel_split.json", split)
            receipt = workflow._seal(saved, "adaptation", baseline_scores="fixture")
            before = receipt.with_name("parcel_split.json").read_bytes()
            (saved / "cabbage_site_similarity.csv").write_text("site_cell,distance\n0,0,1\n")
            with patch.object(experiment, "QUOTAS", quotas):
                selection = experiment.select_parcels(*data, split)
                inputs = experiment.experiment_inputs(*data, selection)
            dtw_metadata = {"adaptation_receipt": str(receipt), "baseline_scores": str(root / "score.json")}
            with (
                chdir(root), redirect_stdout(StringIO()),
                patch.object(experiment, "QUOTAS", quotas),
                patch.object(dtw_workflow, "verified_features",
                             return_value=(receipt, dtw_metadata, selection, *data, inputs, index)),
                patch.object(experiment, "load_classifier", return_value=(
                    RandomForestClassifier(n_estimators=3, random_state=42), {"feature_columns": ["signal"]},
                )),
                patch("IPython.display.display"),
            ):
                namespace = {}
                for cell in json.loads(notebook.read_text())["cells"]:
                    if cell["cell_type"] == "code":
                        exec(compile("".join(cell["source"]), str(notebook), "exec"), namespace)
            output, metadata = workflow._verify(namespace["receipt"], "balanced_experiment")
            self.assertEqual(metadata["adaptation_multipliers"], [1, 10, 12.5, 20, 37.5])
            selected = workflow._read(output.parent / "parcel_selection.json")
            moved = next(group for group, row in split.items() if row["block"] == 31)
            self.assertEqual(selected[moved]["partition"], "adaptation")
            self.assertEqual(receipt.with_name("parcel_split.json").read_bytes(), before)
            for scores in workflow._read(output.parent / "balanced_scores.json").values():
                expected = {group for group, row in selected.items() if row["partition"] == "held_out"}
                for model in ("temperate_only", "adaptation_only"):
                    predictions = scores[model]["held_out"]["predictions"]
                    self.assertEqual({row["partition_group"] for row in predictions}, expected)

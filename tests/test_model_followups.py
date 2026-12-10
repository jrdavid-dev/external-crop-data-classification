import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from crop_pipeline.training import matched_experiments, model_followups as followups, notebook_workflow


class MatchedModelFollowupTests(unittest.TestCase):
    def test_tuning_uses_frozen_columns_and_prefers_original_on_tie(self):
        model = RandomForestClassifier(n_estimators=3, random_state=42, max_samples=0.5)
        folds = [([], [])]
        columns = ["feature"]
        prepared = object()
        messages = []

        def score_fold(*args, progress, **kwargs):
            progress(1, 5)
            return {"macro_f1": 0.5}

        with patch.object(followups.comparison, "spatial_fold_rows", return_value=folds), patch.object(
            followups.comparison, "prepare_spatial_folds", return_value=prepared,
        ) as prepare, patch.object(
            followups.comparison, "spatial_scores", side_effect=score_fold
        ) as score:
            label, results = followups.select_settings(model, [], columns, folds, progress=messages.append)
        prepare.assert_called_once_with(columns, folds)
        self.assertEqual(label, "original")
        self.assertEqual(set(results), set(followups.TUNING_CANDIDATES))
        self.assertEqual(messages, [f"Random Forest tuning · {name} · fold 1/5" for name in results])
        for call, changes in zip(score.call_args_list, followups.TUNING_CANDIDATES.values(), strict=True):
            candidate, features, fit_folds = call.args
            self.assertEqual(candidate.get_params(), {**model.get_params(), **changes})
            self.assertIs(features, columns)
            self.assertIs(fit_folds, folds)
            self.assertIs(call.kwargs["prepared"], prepared)

    def test_prepared_fold_scores_match_previous_fit_and_report_progress(self):
        comparison = followups.comparison
        rows = [
            {"partition_group": f"{i}-{j}", "crop": crop, "label_status": "reported", "f": i + j / 5}
            for i, crop in enumerate(comparison.CROPS) for j in range(5)
        ]
        fold_rows = [(rows[:4] + rows[5:9] + rows[10:14], rows[4::5])]
        model = RandomForestClassifier(n_estimators=5, random_state=42, max_samples=0.5)
        fitting, held = fold_rows[0]
        original_model = comparison.fit(model, fitting, ["f"])
        _, original = comparison.source_holdout.parcel_metrics(original_model, held, ["f"])
        expected = comparison.earth_engine.score_predictions(
            original, [row["prediction"] for row in original], comparison.CROPS)
        events = []
        scores = comparison.spatial_scores(
            model, ["f"], fold_rows, prepared=comparison.prepare_spatial_folds(["f"], fold_rows),
            progress=lambda number, total: events.append((number, total)),
        )
        self.assertEqual(scores, expected)
        self.assertEqual(events, [(1, 1)])

    def test_comparison_reuses_only_intact_matching_receipts(self):
        with TemporaryDirectory() as root:
            folder = Path(root) / "pipeline_outputs/matched_experiments/run_001"
            folder.mkdir(parents=True)
            artifact = folder / "validation_comparisons.json"
            artifact.write_text("{}")
            receipt = notebook_workflow._seal(folder, "comparisons", comparison_inputs={"input": "abc"})
            self.assertEqual(matched_experiments.saved_comparison(root, {"input": "abc"}), receipt.resolve())
            self.assertIsNone(matched_experiments.saved_comparison(root, {"input": "xyz"}))
            artifact.write_text('{"changed": true}')
            self.assertIsNone(matched_experiments.saved_comparison(root, {"input": "abc"}))

    def test_paired_difference_aligns_shuffled_ids_and_keeps_missing_macro_unavailable(self):
        original = [
            {"partition_group": str(i), "test_cohort": "jecam", "crop": crop, "prediction": "carrot"}
            for i, crop in enumerate(followups.comparison.CROPS)
        ]
        tuned = [{**row, "prediction": row["crop"]} for row in reversed(original)]
        result = followups.paired_macro_difference(original, tuned, 20, np.random.default_rng(42))
        for key in ("estimate", "ci_low", "ci_high"):
            self.assertAlmostEqual(result[key], 5 / 6)
        self.assertEqual(result["valid_replicates"], 20)
        missing = followups.paired_macro_difference(original[:1], tuned[-1:], 20, np.random.default_rng(42))
        self.assertIsNone(missing["estimate"])
        self.assertEqual(missing["valid_replicates"], 0)

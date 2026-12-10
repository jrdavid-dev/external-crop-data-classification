"""Compare extra tropical cabbage weight on the balanced primary-test holdout."""

from pathlib import Path

from sklearn.base import clone

from crop_pipeline.common import save_json
from crop_pipeline.paoay.predictions import load_classifier
from crop_pipeline.training import (
    balanced_experiment as balanced, exploratory, matched_experiments,
    model_comparisons, notebook_workflow as workflow,
)
from crop_pipeline.windows import seasons

P1_MULTIPLIERS = (1, 1.25, 1.5, 2, 3)


def cabbage_weighted_scores(repository, adaptation_handoff):
    """Fit independent contrasts against the 1× cabbage control for each domain weight."""
    receipt, metadata = workflow._verify(Path(repository) / adaptation_handoff, "adaptation")
    scores_path, development, test, index = matched_experiments.baseline_inputs(
        repository, metadata["baseline_scores"],
    )
    selected = balanced.select_parcels(development, test, workflow._read(receipt.parent / "parcel_split.json"))
    inputs = balanced.experiment_inputs(development, test, selected)
    output = workflow._new_run(repository, "matched_experiments")
    save_json(output / "parcel_selection.json", selected)

    summary = []
    results = {}
    for window, partitions in inputs.items():
        baseline, recipe = load_classifier(index[window]["path"])
        columns = recipe["feature_columns"]
        temperate = partitions["train"]
        fitting = temperate + partitions["adaptation"]
        held_out = partitions["held_out"]
        matrix = exploratory.feature_matrix(fitting, columns)
        labels = [row["crop"] for row in fitting]
        tropical_cabbage = [index for index, row in enumerate(fitting)
                            if selected[row["partition_group"]]["partition"] == "adaptation"
                            and row["crop"] == "cabbage"]
        if not tropical_cabbage:
            raise ValueError("P1 requires tropical cabbage adaptation pixels")
        results[window] = {}
        for adaptation_weight in balanced.ADAPTATION_MULTIPLIERS:
            base_weights = balanced.adaptation_weights(fitting, len(temperate), adaptation_weight)
            cases = results[window][str(adaptation_weight)] = {}
            for cabbage_boost in P1_MULTIPLIERS:
                print(f"Fitting {window}: adaptation {adaptation_weight}×, P1 cabbage {cabbage_boost}×", flush=True)
                weights = base_weights.copy()
                if cabbage_boost != 1:
                    weights[tropical_cabbage] *= cabbage_boost
                    # Preserve the original bootstrap size without cancelling the extra crop weight.
                    weights *= base_weights.sum() / weights.sum()
                model = clone(baseline).fit(matrix, labels, sample_weight=weights)
                case = cases[str(cabbage_boost)] = balanced.score_partition(model, held_out, columns, selected)
                control = cases["1"]
                model_comparisons.require_shared_parcels(control["predictions"], case["predictions"])
                metrics, control_metrics = case["metrics"], control["metrics"]
                cabbage, control_cabbage = metrics["per_crop"]["cabbage"], control_metrics["per_crop"]["cabbage"]
                summary.append({
                    "window": window, "adaptation_weight": adaptation_weight, "cabbage_boost": cabbage_boost,
                    "cabbage_precision": cabbage["precision"], "cabbage_recall": cabbage["recall"],
                    "macro_f1": metrics["macro_f1"],
                    "delta_cabbage_precision_pp": 100 * (cabbage["precision"] - control_cabbage["precision"]),
                    "delta_cabbage_recall_pp": 100 * (cabbage["recall"] - control_cabbage["recall"]),
                    "delta_macro_f1_pp": 100 * (metrics["macro_f1"] - control_metrics["macro_f1"]),
                })
            seasons.write_records(output / "p1_metrics.csv", summary)
            save_json(output / "p1_scores.json", results)

    return workflow._seal(
        output, "p1_cabbage_weight_experiment", baseline_scores=str(scores_path), adaptation_receipt=str(receipt),
        adaptation_receipt_sha256=seasons.file_sha256(receipt), parcel_quotas=balanced.QUOTAS,
        adaptation_multipliers=balanced.ADAPTATION_MULTIPLIERS, p1_multipliers=P1_MULTIPLIERS,
        base_cabbage_adaptation_factor=balanced.CABBAGE_ADAPTATION_FACTOR,
        weighting="tropical_cabbage_boost_after_baseline_then_normalize_all_weights_together",
    )

"""Compare regional parcel budgets on the locked Testing 03 split."""

from math import isclose

from sklearn.base import clone

from crop_pipeline.common import save_json
from crop_pipeline.paoay.predictions import load_classifier
from crop_pipeline.training import (
    balanced_experiment as balanced, dtw_workflow, exploratory, model_comparisons,
    notebook_workflow as workflow, source_holdout,
)
from crop_pipeline.windows import seasons

BALANCED = (1, 3, 5, 10, 13)
EXTENDED = (15, 20, 25, 30)
SEEDS = (42, 43, 44, 45, 46)
CROPS = source_holdout.CROPS
FAMILIES = ("adaptation_only", "mixed")
ARCHIVE_MODELS = {"adaptation_only": "adaptation_only", "mixed": "temperate_plus_adaptation_1x"}


def parcel_draws(selected):
    """Use one seeded round-robin order per crop throughout both curves."""
    pools = {crop: {group: parcel for group, parcel in selected.items()
                    if parcel["partition"] == "adaptation" and parcel["crop"] == crop}
             for crop in CROPS}
    if {crop: len(pool) for crop, pool in pools.items()} != balanced.QUOTAS["adaptation"]:
        raise ValueError("Expected Testing 03's locked adaptation pool")
    for size in (*BALANCED, *EXTENDED):
        counts = {crop: min(13, size) if crop == "cabbage" else size for crop in CROPS}
        full_pool = counts == balanced.QUOTAS["adaptation"]
        for seed in (SEEDS[:1] if full_pool else SEEDS):
            ids = {crop: balanced.select_by_region(pools[crop], count, seed=seed)
                   for crop, count in counts.items()}
            yield {
                "budget": sum(counts.values()), "curve": "balanced" if size in BALANCED else "extended",
                "draw": "all" if full_pool else str(seed), "parcel_ids": ids,
            }


def fit_pair(template, columns, development, adaptation):
    regional = model_comparisons.fit(template, adaptation, columns)
    pooled = development + adaptation
    mixed = clone(template).fit(
        exploratory.feature_matrix(pooled, columns),
        [row["crop"] for row in pooled],
        sample_weight=balanced.adaptation_weights(pooled, len(development), 1),
    )
    return dict(zip(FAMILIES, (regional, mixed)))


def score_records(data, reference, label):
    predictions = data["predictions"]
    model_comparisons.require_shared_parcels(reference["predictions"], predictions)
    baseline = {row["partition_group"]: row["prediction"] for row in reference["predictions"]}
    changes = [{**label, **row, "baseline_prediction": baseline[row["partition_group"]]}
               for row in predictions]
    metrics = data["metrics"]
    summary = {**label, "macro_f1": metrics["macro_f1"],
               "delta_macro_f1": metrics["macro_f1"] - reference["metrics"]["macro_f1"]}
    per_crop = []
    for crop, values in metrics["per_crop"].items():
        rows = [row for row in changes if row["crop"] == crop]
        per_crop.append({
            **label, "crop": crop, **values,
            "wrong_to_right": sum(row["prediction"] == crop != row["baseline_prediction"] for row in rows),
            "right_to_wrong": sum(row["baseline_prediction"] == crop != row["prediction"] for row in rows),
            "correct_parcels": sum(row["prediction"] == crop for row in rows),
        })
    return summary, per_crop, changes


def verify_endpoint(result, archived):
    model_comparisons.require_shared_parcels(archived["predictions"], result["predictions"])
    if (result["metrics"]["confusion_matrix"] != archived["metrics"]["confusion_matrix"]
            or not isclose(result["metrics"]["macro_f1"], archived["metrics"]["macro_f1"], abs_tol=1e-9)):
        raise ValueError("Full-pool score differs from the archived Testing 03 result")
    predicted = {row["partition_group"]: row["prediction"] for row in result["predictions"]}
    if any(predicted[row["partition_group"]] != row["prediction"] for row in archived["predictions"]):
        raise ValueError("Full-pool predictions differ from the archived Testing 03 result")




def dtw_context(repository):
    """Historical inputs: the verified DTW split and its own frozen models."""
    receipt, metadata, selected, _, _, inputs, templates = dtw_workflow.verified_features(repository)
    models, model_metadata = workflow._verify(
        workflow._input(repository, None, "training", "models"), "models_stage")
    training, training_metadata = workflow._verify(model_metadata["training_handoff"], "training")
    receipt_hash = seasons.file_sha256(receipt)
    if (training_metadata.get("dtw_handoff_sha256") != receipt_hash
            or workflow._read(training.parent / "parcel_selection.json") != selected):
        raise ValueError("Frozen baseline must use the same Testing 03 parcel selection")
    frozen = workflow._read(models.parent / "models.json")
    archived = workflow._read(receipt.parent / "balanced_scores.json")
    return {
        "selection": "dtw", "receipt": receipt, "selected": selected, "inputs": inputs, "models": models,
        "templates": {window: templates[window]["path"] for window in inputs},
        "baselines": {window: frozen[window]["path"] for window in inputs},
        "archived": {window: {name: archived[window][key]["held_out"] for name, key in
                              (("temperate_only", "temperate_only"), *ARCHIVE_MODELS.items())}
                     for window in inputs},
        "metadata": {"baseline_scores": metadata["baseline_scores"]},
    }


def random_balanced_context(repository, demo="pipeline_outputs/random_balanced_demo"):
    """Random-balanced demo inputs: its sealed selection, frozen models and adaptation scores.

    The template and the frozen baseline are the same forest, as in the demo's
    adaptation stage, so the 73-parcel endpoint must reproduce that stage exactly.
    """
    from pathlib import Path

    demo = Path(repository) / demo
    handoff = lambda stage: Path(workflow._read(demo / f"{stage}.json")["artifact"])
    receipt, _ = workflow._verify(handoff("select"), "selection")
    models, _ = workflow._verify(handoff("freeze"), "models_stage")
    adaptation, _ = workflow._verify(handoff("adaptation"), "adaptation")
    selected = workflow._read(receipt.parent / "parcel_selection.json")
    development = workflow._read(receipt.parent / "features_development.json")["rows"]
    regional = workflow._read(receipt.parent / "features_adaptation.json")["rows"]
    holdout = workflow._read(receipt.parent / "features_holdout.json")["rows"]
    frozen = workflow._read(models.parent / "models.json")
    inputs, archived = {}, {}
    for window in model_comparisons.COHORTS:
        inputs[window] = {"train": [r for r in development[window] if r["partition"] == "train"],
                          "adaptation": regional[window], "held_out": holdout[window]}
        saved = workflow._read(adaptation.parent / f"{window}.json")
        archived[window] = {}
        for name, key in (("temperate_only", "temperate_only"), ("adaptation_only", "adaptation_only"),
                          ("mixed", "mixed_1x")):
            result = saved[key]
            archived[window][name] = {**result, "predictions": [
                {**row, "test_cohort": selected[row["partition_group"]]["test_cohort"],
                 "source_dataset": selected[row["partition_group"]]["source_dataset"]}
                for row in result["predictions"]]}
    paths = {window: frozen[window]["path"] for window in inputs}
    return {"selection": "random_balanced", "receipt": receipt, "selected": selected, "inputs": inputs,
            "models": models, "templates": paths, "baselines": paths, "archived": archived,
            "metadata": {"adaptation_handoff": str(adaptation),
                         "adaptation_sha256": seasons.file_sha256(adaptation)}}


CONTEXTS = {"random_balanced": random_balanced_context, "dtw": dtw_context}


def run(repository, *, progress=print, selection="random_balanced"):
    """Fit both families and seal predictions and metrics in a separate experiment run.

    ``selection="random_balanced"`` (default) uses the random-balanced demo's sealed split
    and frozen models; ``"dtw"`` reproduces the historical DTW-split curve.
    """
    context = CONTEXTS[selection](repository)
    receipt, selected, inputs, models = (context[key] for key in ("receipt", "selected", "inputs", "models"))
    receipt_hash = seasons.file_sha256(receipt)
    draws = list(parcel_draws(selected))
    output = workflow._new_run(repository, "adaptation_learning_curve")
    save_json(output / "parcel_draws.json", draws)
    summaries, crop_metrics, predictions = [], [], []
    for window, partitions in inputs.items():
        template, recipe = load_classifier(context["templates"][window])
        baseline, baseline_recipe = load_classifier(context["baselines"][window])
        columns = recipe["feature_columns"]
        if baseline_recipe["feature_columns"] != columns:
            raise ValueError("Frozen baseline and Testing 03 use different feature columns")
        archived = context["archived"][window]
        holdout = partitions["held_out"]
        reference = balanced.score_partition(baseline, holdout, columns, selected)
        verify_endpoint(reference, archived["temperate_only"])
        label = {"window": window, "budget": 0, "curve": "baseline", "draw": "all", "model": "temperate_only"}
        summary, crops, records = score_records(reference, reference, label)
        summaries.append(summary)
        crop_metrics.extend(crops)
        predictions.extend(records)
        for draw in draws:
            budget, name = draw["budget"], draw["draw"]
            progress(f"{window}: {budget} adaptation parcels, draw {name}")
            groups = {group for ids in draw["parcel_ids"].values() for group in ids}
            regional = [row for row in partitions["adaptation"] if row["partition_group"] in groups]
            if {row["partition_group"] for row in regional} != groups:
                raise ValueError("Adaptation feature rows differ from the saved draw")
            for family, model in fit_pair(template, columns, partitions["train"], regional).items():
                result = balanced.score_partition(model, holdout, columns, selected)
                if name == "all":
                    verify_endpoint(result, archived[family])
                label = {"window": window, "budget": budget, "curve": draw["curve"], "draw": name, "model": family}
                summary, crops, records = score_records(result, reference, label)
                summaries.append(summary)
                crop_metrics.extend(crops)
                predictions.extend(records)
    seasons.write_records(output / "scores.csv", summaries)
    seasons.write_records(output / "per_crop.csv", crop_metrics)
    seasons.write_records(output / "predictions.csv", predictions)
    return workflow._seal(
        output, "adaptation_learning_curve", selection=selection, split_handoff=str(receipt),
        split_sha256=receipt_hash, models_handoff=str(models), models_sha256=seasons.file_sha256(models),
        seeds=SEEDS, balanced=BALANCED, extended=EXTENDED,
        mixed_multiplier=1, cabbage_factor=balanced.CABBAGE_ADAPTATION_FACTOR, **context["metadata"],
    )

"""Rank development parcels against tropical adaptation features without test leakage."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.base import clone
from sklearn.model_selection import GroupKFold

from crop_pipeline.common import save_json
from crop_pipeline.features.experiments import interval_columns
from crop_pipeline.paoay.predictions import load_classifier
from crop_pipeline.sources.sampling import stable_rank
from crop_pipeline.training import (
    balanced_experiment as balanced, earth_engine, exploratory, matched_experiments,
    model_comparisons, notebook_workflow as workflow, source_holdout,
)
from crop_pipeline.windows import seasons

SIZES = (50, 100, 150, 250)
METHODS = ("euclidean", "dtw", "random")
NEIGHBORS = 3
DOMAIN_WEIGHT = 1


def adaptation_folds(selected):
    """Keep scarce-reference blocks in training and score the other whole blocks."""
    adaptation = {group: row for group, row in selected.items() if row["partition"] == "adaptation"}
    totals = Counter(row["crop"] for row in adaptation.values())
    blocks = defaultdict(Counter)
    for row in adaptation.values():
        blocks[row["block"]][row["crop"]] += 1
    anchored_blocks = {
        block for block, counts in blocks.items()
        if any(totals[crop] - counts[crop] < NEIGHBORS for crop in source_holdout.CROPS)
    }
    anchors = {group for group, row in adaptation.items() if row["block"] in anchored_blocks}
    eligible = sorted(set(adaptation) - anchors)
    if len({adaptation[group]["block"] for group in eligible}) < 3:
        raise ValueError("Not enough adaptation spatial blocks for three validation folds")
    if {adaptation[group]["crop"] for group in eligible} != set(source_holdout.CROPS):
        raise ValueError("Blocked validation cannot score all three crops with three fitting references each")
    folds = []
    for _, validation in GroupKFold(n_splits=3).split(eligible, groups=[
        adaptation[group]["block"] for group in eligible
    ]):
        held = {eligible[i] for i in validation}
        fit = set(adaptation) - held
        counts = Counter(adaptation[group]["crop"] for group in fit)
        if any(counts[crop] < NEIGHBORS for crop in source_holdout.CROPS):
            raise ValueError("An adaptation fold leaves fewer than three same-crop fitting references")
        folds.append((fit, held))
    return anchors, folds


def parcel_profiles(rows, columns):
    """Use an eight-bin median trajectory per parcel with nine predictors per bin."""
    if list(columns) != interval_columns():
        raise ValueError("Target-aware selection requires the saved ordered 72-predictor recipe")
    by_parcel = defaultdict(list)
    crops = {}
    for i, row in enumerate(rows):
        key = row["partition_group"]
        by_parcel[key].append(i)
        if crops.setdefault(key, row["crop"]) != row["crop"]:
            raise ValueError(f"Conflicting crop labels for parcel {key}")
    values = exploratory.feature_matrix(rows, columns)
    profiles = {
        key: np.median(values[indices], axis=0).reshape(8, 9)
        for key, indices in by_parcel.items()
    }
    return crops, profiles


def dtw_distances(source, target):
    """Multivariate DTW with squared Euclidean step cost and fixed endpoints."""
    costs = np.full((source.shape[1] + 1, target.shape[1] + 1, len(source), len(target)), np.inf)
    costs[0, 0] = 0
    for i in range(1, source.shape[1] + 1):
        for j in range(1, target.shape[1] + 1):
            step = cdist(source[:, i - 1], target[:, j - 1], "sqeuclidean")
            costs[i, j] = step + np.minimum(
                np.minimum(costs[i - 1, j], costs[i, j - 1]), costs[i - 1, j - 1],
            )
    return np.sqrt(costs[-1, -1])


def rank_parcels(temperate_profiles, adaptation_profiles, *, control_seed, methods=METHODS):
    """Fit the scaler and three-neighbor rankings using only supplied fitting parcels."""
    source_crops, source = temperate_profiles
    target_crops, target = adaptation_profiles
    # One trajectory per parcel, with a shared scale for each predictor across bins.
    values = np.stack([*source.values(), *target.values()]).reshape(-1, 9)
    mean, scale = values.mean(axis=0), values.std(axis=0)
    scale[scale == 0] = 1
    ranking = {method: {} for method in methods}
    for crop in source_holdout.CROPS:
        source_ids = sorted(group for group in source if source_crops[group] == crop)
        target_ids = sorted(group for group in target if target_crops[group] == crop)
        if len(target_ids) < NEIGHBORS:
            raise ValueError(f"{crop} needs at least three adaptation fitting parcels")
        a = (np.stack([source[group] for group in source_ids]) - mean) / scale
        b = (np.stack([target[group] for group in target_ids]) - mean) / scale
        for method in methods:
            if method == "random":
                random_ids = sorted(source_ids, key=lambda group: (stable_rank(group, seed=control_seed), group))
                ranking[method][crop] = dict.fromkeys(random_ids)
                continue
            distances = (cdist(a.reshape(len(a), -1), b.reshape(len(b), -1))
                         if method == "euclidean" else dtw_distances(a, b))
            averages = np.partition(distances, NEIGHBORS - 1, axis=1)[:, :NEIGHBORS].mean(axis=1)
            ranking[method][crop] = dict(sorted(zip(source_ids, map(float, averages), strict=True),
                                                key=lambda item: (item[1], item[0])))
    return ranking


def site_balanced_training(development, test, original_selection, *, method="euclidean"):
    """Rank the complete training pool, then select a shared, site-balanced subset."""
    if method not in {"euclidean", "dtw"}:
        raise ValueError(f"Unsupported similarity method: {method}")
    catalog = balanced.parcel_catalog(development)
    eligible = {group: row for group, row in catalog.items() if row["partition"] == "train"}
    adaptation = {group: row for group, row in original_selection.items() if row["partition"] == "adaptation"}
    madagascar = {group for group, row in adaptation.items()
                  if row["test_cohort"] == "jecam" and row["site_cell"] in {"-20,46", "-20,47"}}
    distances, madagascar_distances = Counter(), Counter()
    columns = interval_columns()
    for window in model_comparisons.COHORTS:
        source_rows = [row for row in development["rows"][window] if row["partition_group"] in eligible]
        references = [row for row in test["rows"][window] if row["partition_group"] in adaptation]
        source_profiles = parcel_profiles(source_rows, columns)
        for subset, totals in ((references, distances),
                               ([r for r in references if r["partition_group"] in madagascar], madagascar_distances)):
            ranking = rank_parcels(source_profiles, parcel_profiles(subset, columns),
                                   control_seed=42, methods=(method,))[method]
            for crop_distances in ranking.values():
                totals.update(crop_distances)

    selected = {group: row for group, row in original_selection.items() if row["partition"] != "train"}
    for crop, quota in balanced.QUOTAS["train"].items():
        candidates = {group: row for group, row in eligible.items() if row["crop"] == crop}
        for group in balanced.select_by_region(candidates, quota, scores=distances):
            selected[group] = candidates[group]

    cabbage_sites = defaultdict(list)
    for group, row in eligible.items():
        if row["crop"] == "cabbage":
            cabbage_sites[row["site_cell"]].append(group)
    window_count = len(model_comparisons.COHORTS)
    report = [
        {"site_cell": site, "eligible_cabbage_parcels": len(groups),
         "selected_cabbage_parcels": sum(group in selected for group in groups),
         "median_distance_all_tropical": float(np.median([distances[group] for group in groups])) / window_count,
         "median_distance_madagascar": float(np.median([madagascar_distances[group] for group in groups])) / window_count}
        for site, groups in cabbage_sites.items()
    ]
    report.sort(key=lambda row: (row["median_distance_madagascar"], row["site_cell"]))
    return selected, report


def configurations(temperate, ranking):
    """The full-pool configuration is identical for all three ranking methods."""
    yield "temperate_only", temperate, False
    yield "adaptation_only", [], True
    yield "mixed_all_375", temperate, True
    for method, by_crop in ranking.items():
        for size in SIZES:
            keep = {group for ranks in by_crop.values() for group in list(ranks)[:size]}
            yield f"{method}_{size}", [row for row in temperate if row["partition_group"] in keep], True


def fit_configuration(baseline, columns, source, adaptation, use_adaptation):
    if not use_adaptation or not source:
        return model_comparisons.fit(baseline, source or adaptation, columns)
    rows = source + adaptation
    weights = balanced.adaptation_weights(rows, len(source), DOMAIN_WEIGHT)
    return clone(baseline).fit(
        exploratory.feature_matrix(rows, columns), [row["crop"] for row in rows], sample_weight=weights,
    )


def score_oof(predictions):
    return earth_engine.score_predictions(
        predictions, [row["prediction"] for row in predictions], source_holdout.CROPS,
    )


def run(repository, balanced_handoff):
    """Select configurations on blocked adaptation predictions, then score the saved test."""
    prior, metadata = workflow._verify(Path(repository) / balanced_handoff, "balanced_experiment")
    selected = workflow._read(prior.parent / "parcel_selection.json")
    if metadata["parcel_quotas"] != balanced.QUOTAS:
        raise ValueError("Expected Testing 10's full matched 375-per-crop training and adaptation quotas")
    scores, development, test, index = matched_experiments.baseline_inputs(repository, metadata["baseline_scores"])
    inputs = balanced.experiment_inputs(development, test, selected)
    anchors, folds = adaptation_folds(selected)
    output = workflow._new_run(repository, "matched_experiments")
    save_json(output / "adaptation_cv_split.json", {
        "always_fit": sorted(anchors),
        "folds": [{"fit": sorted(fit), "validation": sorted(held)} for fit, held in folds],
    })
    nested_results, choices = {}, {}
    rankings = {}
    for window, partitions in inputs.items():
        baseline, recipe = load_classifier(index[window]["path"])
        columns = recipe["feature_columns"]
        temperate, adaptation = partitions["train"], partitions["adaptation"]
        source_profiles = parcel_profiles(temperate, columns)
        oof = defaultdict(list)
        rankings[window] = {}
        for fold, (fit, held) in enumerate(folds, 1):
            references = [row for row in adaptation if row["partition_group"] in fit]
            validation = [row for row in adaptation if row["partition_group"] in held]
            ranking = rank_parcels(source_profiles, parcel_profiles(references, columns), control_seed=42 + fold)
            rankings[window][f"fold_{fold}"] = ranking
            for name, source, use_adaptation in configurations(temperate, ranking):
                print(f"{window} adaptation fold {fold}: {name}", flush=True)
                model = fit_configuration(baseline, columns, source, references, use_adaptation)
                predictions = balanced.score_partition(model, validation, columns, selected)["predictions"]
                oof[name].extend(predictions)
        expected = set().union(*(held for _, held in folds))
        for predictions in oof.values():
            if len(predictions) != len(expected) or {row["partition_group"] for row in predictions} != expected:
                raise ValueError("OOF results must score each eligible adaptation parcel exactly once")
        nested_results[window] = {name: {"metrics": score_oof(rows), "predictions": rows}
                                  for name, rows in oof.items()}
        eligible = [name for name in oof if name.startswith(("euclidean_", "dtw_"))
                    or name == "mixed_all_375"]
        choices[window] = min(eligible, key=lambda name: (
            -nested_results[window][name]["metrics"]["macro_f1"], int(name.rsplit("_", 1)[1]), name,
        ))

    # Commit the choices before any model sees the held-out scores.
    save_json(output / "adaptation_cv_scores.json", nested_results)
    save_json(output / "selected_configurations.json", choices)
    held_out_results = {}
    for window, partitions in inputs.items():
        baseline, recipe = load_classifier(index[window]["path"])
        columns = recipe["feature_columns"]
        temperate, adaptation = partitions["train"], partitions["adaptation"]
        ranking = rank_parcels(parcel_profiles(temperate, columns), parcel_profiles(adaptation, columns), control_seed=42)
        rankings[window]["final"] = ranking
        held_out_results[window] = {}
        reference = None
        for name, source, use_adaptation in configurations(temperate, ranking):
            print(f"{window} held-out comparison: {name}", flush=True)
            model = fit_configuration(baseline, columns, source, adaptation, use_adaptation)
            result = balanced.score_partition(model, partitions["held_out"], columns, selected)
            if reference is None:
                reference = result["predictions"]
            model_comparisons.require_shared_parcels(reference, result["predictions"])
            held_out_results[window][name] = result
    save_json(output / "parcel_rankings.json", rankings)
    save_json(output / "holdout_scores.json", held_out_results)
    return workflow._seal(
        output, "target_aware_selection", balanced_receipt=str(prior),
        balanced_receipt_sha256=seasons.file_sha256(prior), baseline_scores=str(scores),
        sizes=[*SIZES, 375], neighbors=NEIGHBORS, mixed_domain_weight=DOMAIN_WEIGHT,
    )

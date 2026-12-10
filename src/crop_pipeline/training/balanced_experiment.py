"""Run the balanced temperate and tropical comparison from a saved adaptation run."""

from collections import Counter, defaultdict, deque
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.base import clone

from crop_pipeline.common import save_json
from crop_pipeline.paoay.predictions import load_classifier
from crop_pipeline.sources import sampling, test_cohort
from crop_pipeline.training import (
    exploratory, matched_experiments, model_comparisons, notebook_workflow as workflow, source_holdout,
)
from crop_pipeline.windows import seasons

QUOTAS = {
    "train": dict.fromkeys(source_holdout.CROPS, 375),
    "validation": dict.fromkeys(source_holdout.CROPS, 125),
    "adaptation": {"carrot": 30, "cabbage": 13, "potato": 30},
    "held_out": {"carrot": 70, "cabbage": 30, "potato": 70},
}


ADAPTATION_MULTIPLIERS = (1, 5, 8, 10, 12.5, 20, 37.5)
CABBAGE_ADAPTATION_FACTOR = QUOTAS["adaptation"]["carrot"] / QUOTAS["adaptation"]["cabbage"]


def adaptation_weights(rows, development_pixel_count, multiplier, *, cabbage_factor=CABBAGE_ADAPTATION_FACTOR):
    """Multiply adaptation weights while preserving each crop's original budget."""
    standard = exploratory.normalized_training_weights(rows, model_comparisons.WEIGHTS)
    weighted = standard.copy()
    labels = np.asarray([row["crop"] for row in rows])
    weighted[development_pixel_count:] *= multiplier * np.where(
        labels[development_pixel_count:] == "cabbage", cabbage_factor, 1.0,
    )
    for crop in np.unique(labels):
        mask = labels == crop
        weighted[mask] *= standard[mask].sum() / weighted[mask].sum()
    return weighted


def score_partition(model, rows, columns, selected):
    metrics, predictions = source_holdout.parcel_metrics(model, rows, columns)
    for row in predictions:
        parcel = selected[row["partition_group"]]
        row.update(test_cohort=parcel["test_cohort"], source_dataset=parcel["source_dataset"])
    return {"metrics": metrics, "predictions": predictions}


def parcel_catalog(data, *, tropical=False):
    rows = data["rows"]
    if set(rows) != set(model_comparisons.COHORTS) or data.get(
        "timing_policy", {}
    ).get("maximum_onset_gap_days") != 25:
        raise ValueError("Expected saved 25-day matched-only features")
    source_holdout.require_matching(rows)
    identities, sites = {}, defaultdict(set)
    for cohort in model_comparisons.COHORTS:
        for row in source_holdout.checked_rows(rows[cohort], tropical):
            group = row["partition_group"]
            identity = (row["crop"], row["partition"], row["source_dataset"], row.get("test_cohort", "jecam"))
            if identities.setdefault(group, identity) != identity:
                raise ValueError(f"Inconsistent parcel metadata across matched windows: {group}")
            sites[group].add(row["site_cell"])
    return {group: {
        "crop": crop, "partition": partition, "source_dataset": source, "test_cohort": cohort,
        "site_cell": min(sites[group]), "site_cells": sorted(sites[group]),
    } for group, (crop, partition, source, cohort) in identities.items()}


def select_by_region(candidates, quota, *, scores=None, seed=42):
    """Round-robin through available sites with stable parcel order within each."""
    if len(candidates) < quota:
        raise ValueError(f"Requested {quota} parcels but only {len(candidates)} are eligible")
    sites = defaultdict(list)
    for group, parcel in candidates.items():
        sites[parcel["site_cell"]].append(group)
    def parcel_order(group):
        return (scores[group], group) if scores is not None else (sampling.stable_rank(group, seed), group)

    queues = deque(deque(sorted(sites[site], key=parcel_order))
                   for site in sorted(sites, key=lambda site: (sampling.stable_rank(site, seed), site)))
    selected = []
    for _ in range(quota):
        queue = queues.popleft()
        selected.append(queue.popleft())
        if queue:
            queues.append(queue)
    return selected


def select_parcels(development, test, split, *, site_balanced_cabbage=False, balance_madagascar_sites=False):
    if balance_madagascar_sites and not site_balanced_cabbage:
        raise ValueError("The Madagascar allocation uses the site-balanced cabbage split")
    temperate = parcel_catalog(development)
    tropical = parcel_catalog(test, tropical=True)
    if set(tropical) != set(split) or set(temperate) & set(tropical):
        raise ValueError("The saved split does not match the tropical feature parcels")
    if site_balanced_cabbage:
        # Start from Testing 05. Keep whole spatial blocks together. Block 54
        # restores the potato adaptation capacity lost when block 104 moves out.
        overrides = {0: "adaptation", 419: "adaptation", 30: "held_out",
                     104: "held_out", 54: "adaptation"}
        if balance_madagascar_sites:
            # This whole block contains seven carrot and two potato parcels
            # from the smaller site, with no cabbage or larger-site parcels.
            overrides[237] = "adaptation"
        if not overrides.keys() <= {entry["block"] for entry in split.values()}:
            raise ValueError("The site-balanced experiment requires the original Testing 05 blocks")
    else:
        shifted = [group for group, spec in split.items() if spec["block"] == 31]
        if len(shifted) != 1:
            raise ValueError("Expected exactly one parcel in saved spatial block 31")
        moved = shifted[0]
        if split[moved]["partition"] != "held_out" or tropical[moved]["crop"] != "cabbage" or tropical[moved]["test_cohort"] != "jecam":
            raise ValueError("Block 31 must be the original held-out JECAM cabbage parcel")
        overrides = {31: "adaptation"}
    for group, parcel in tropical.items():
        spec = split[group]
        if (spec["crop"], spec["test_cohort"]) != (parcel["crop"], parcel["test_cohort"]):
            raise ValueError(f"The saved split disagrees with the features: {group}")
        if spec["test_cohort"] not in test_cohort.PRIMARY_TEST_COHORTS or spec["partition"] not in {"adaptation", "held_out"}:
            raise ValueError(f"Unexpected tropical split entry: {group}")
        parcel.update(partition=overrides.get(spec["block"], spec["partition"]), block=spec["block"])

    selected = {}
    for partition, quotas in QUOTAS.items():
        pool = temperate if partition in {"train", "validation"} else tropical
        for crop, quota in quotas.items():
            candidates = {group: parcel for group, parcel in pool.items()
                          if parcel["partition"] == partition and parcel["crop"] == crop}
            for group in select_by_region(candidates, quota):
                selected[group] = candidates[group]
    blocks = {
        partition: {row["block"] for row in selected.values() if row["partition"] == partition}
        for partition in ("adaptation", "held_out")
    }
    if blocks["adaptation"] & blocks["held_out"]:
        raise ValueError("Adaptation and held-out parcels share a saved spatial block")
    if balance_madagascar_sites:
        smaller_site = Counter(
            (row["crop"], row["partition"]) for row in selected.values()
            if row["site_cell"] == "-20,46" and row["partition"] in {"adaptation", "held_out"}
        )
        if smaller_site != {("carrot", "adaptation"): 7, ("carrot", "held_out"): 6,
                            ("potato", "adaptation"): 2, ("potato", "held_out"): 2}:
            raise ValueError(f"Unexpected smaller Madagascar site allocation: {smaller_site}")
    if site_balanced_cabbage:
        cabbage_sites = Counter(
            "Kenya" if row["test_cohort"] == test_cohort.KENYA_CABBAGE else row["site_cell"]
            for row in selected.values() if row["partition"] == "adaptation" and row["crop"] == "cabbage"
        )
        if cabbage_sites != {"-20,47": 5, "15,-17": 4, "Kenya": 4}:
            raise ValueError(f"Unexpected cabbage adaptation allocation by site: {cabbage_sites}")
    kenya = Counter(row["partition"] for row in selected.values()
                    if row["test_cohort"] == test_cohort.KENYA_CABBAGE)
    expected_kenya = {"adaptation": 4, "held_out": 5} if site_balanced_cabbage else {"adaptation": 2, "held_out": 7}
    if kenya != expected_kenya:
        raise ValueError(f"Unexpected Kenya parcel allocation: {kenya}")
    return selected


def experiment_inputs(development, test, selected, *, quotas=None):
    quotas = QUOTAS if quotas is None else quotas
    inputs = {}
    for cohort in model_comparisons.COHORTS:
        partitions = {name: [] for name in quotas}
        for row in development["rows"][cohort] + test["rows"][cohort]:
            parcel = selected.get(row["partition_group"])
            if parcel is not None:
                partitions[parcel["partition"]].append(row)
        locations = {}
        for name, rows in partitions.items():
            crop_counts = Counter(dict((row["partition_group"], row["crop"]) for row in rows).values())
            if crop_counts != quotas[name]:
                raise ValueError(f"Unexpected parcel quotas for {cohort}/{name}: {crop_counts}")
            locations[name] = {sampling.pixel_location(row) for row in rows}
        for left, right in combinations(locations, 2):
            if locations[left] & locations[right]:
                raise ValueError(f"Selected parcels in {left} and {right} share sampled ground locations")
        inputs[cohort] = partitions
    return inputs


def run(repository, adaptation_handoff=None, *, site_balanced_cabbage=False,
        exclude_kenya_adaptation=False, balance_madagascar_sites=False,
        similarity_training=False, similarity_method="euclidean", use_dtw=False):
    """Fit the single-source and weighted mixed forests in a separate result run."""
    multipliers = ADAPTATION_MULTIPLIERS
    provenance = {}
    if use_dtw:
        from crop_pipeline.training import dtw_workflow

        dtw, metadata, selected, _, _, inputs, index = dtw_workflow.verified_features(repository)
        provenance = {"dtw_handoff": str(dtw), "dtw_handoff_sha256": seasons.file_sha256(dtw)}
        receipt = Path(metadata["adaptation_receipt"])
        scores_path = Path(metadata["baseline_scores"])
        site_balanced_cabbage = balance_madagascar_sites = similarity_training = True
        similarity_method = "dtw"
        quotas, omitted, cabbage_factor = QUOTAS, [], CABBAGE_ADAPTATION_FACTOR
        multipliers = dtw_workflow.MIXED_WEIGHTS
    else:
        if exclude_kenya_adaptation and not site_balanced_cabbage:
            raise ValueError("Use the site-balanced split for the Kenya-excluded comparison")
        receipt, metadata = workflow._verify(Path(repository) / adaptation_handoff, "adaptation")
        scores_path, development, test, index = matched_experiments.baseline_inputs(repository, metadata["baseline_scores"])
        selected = select_parcels(
            development, test, workflow._read(receipt.parent / "parcel_split.json"),
            site_balanced_cabbage=site_balanced_cabbage, balance_madagascar_sites=balance_madagascar_sites,
        )
        quotas = QUOTAS
        omitted = []
        cabbage_factor = CABBAGE_ADAPTATION_FACTOR
        if exclude_kenya_adaptation:
            omitted = sorted(
                group for group, row in selected.items()
                if row["partition"] == "adaptation" and row["test_cohort"] == test_cohort.KENYA_CABBAGE
            )
            for group in omitted:
                del selected[group]
            remaining_cabbage = QUOTAS["adaptation"]["cabbage"] - len(omitted)
            quotas = {**QUOTAS, "adaptation": {**QUOTAS["adaptation"], "cabbage": remaining_cabbage}}
            # Preserve the original tropical-to-temperate cabbage weight ratio
            # within each sweep setting despite using fewer tropical parcels.
            cabbage_factor = QUOTAS["adaptation"]["carrot"] / remaining_cabbage
        if similarity_training:
            from crop_pipeline.training import target_aware_selection

            selected, cabbage_site_similarity = target_aware_selection.site_balanced_training(
                development, test, selected, method=similarity_method,
            )
        inputs = experiment_inputs(development, test, selected, quotas=quotas)
    output = workflow._new_run(repository, "matched_experiments")
    save_json(output / "parcel_selection.json", selected)
    if use_dtw:
        from shutil import copyfile

        copyfile(dtw.parent / "cabbage_site_similarity.csv", output / "cabbage_site_similarity.csv")
    elif similarity_training:
        seasons.write_records(output / "cabbage_site_similarity.csv", cabbage_site_similarity)
    counts = Counter((row["partition"], row["crop"], row["source_dataset"], row["site_cell"])
                     for row in selected.values())
    seasons.write_records(output / "regional_counts.csv", [
        {"partition": partition, "crop": crop, "source_dataset": source, "site_cell": site, "parcels": count}
        for (partition, crop, source, site), count in sorted(counts.items())
    ])

    results = {}
    for cohort, partitions in inputs.items():
        baseline, recipe = load_classifier(index[cohort]["path"])
        columns = recipe["feature_columns"]
        results[cohort] = {}
        for model_name, fit_partition, evaluations in (
            ("temperate_only", "train", ("validation", "held_out")),
            ("adaptation_only", "adaptation", ("held_out",)),
        ):
            print(f"Fitting {cohort}: {model_name}", flush=True)
            model = model_comparisons.fit(baseline, partitions[fit_partition], columns)
            results[cohort][model_name] = {
                name: score_partition(model, partitions[name], columns, selected) for name in evaluations
            }

        development_rows = partitions["train"]
        pooled = development_rows + partitions["adaptation"]
        matrix = exploratory.feature_matrix(pooled, columns)
        labels = [row["crop"] for row in pooled]
        for multiplier in multipliers:
            name = f"temperate_plus_adaptation_{multiplier}x"
            print(f"Fitting {cohort}: {name}", flush=True)
            weights = adaptation_weights(pooled, len(development_rows), multiplier, cabbage_factor=cabbage_factor)
            model = clone(baseline).fit(matrix, labels, sample_weight=weights)
            results[cohort][name] = {
                "held_out": score_partition(model, partitions["held_out"], columns, selected)
            }
        reference = results[cohort]["temperate_only"]["held_out"]["predictions"]
        for scores in results[cohort].values():
            model_comparisons.require_shared_parcels(reference, scores["held_out"]["predictions"])
    save_json(output / "balanced_scores.json", results)
    return workflow._seal(
        output, "balanced_experiment", baseline_scores=str(scores_path), adaptation_receipt=str(receipt),
        adaptation_receipt_sha256=seasons.file_sha256(receipt), parcel_quotas=quotas,
        adaptation_multipliers=multipliers, **provenance, weighting="equal_crop_budgets_compounded_cabbage",
        cabbage_adaptation_factor=cabbage_factor, site_balanced_cabbage=site_balanced_cabbage,
        excluded_kenya_adaptation_parcels=omitted, balance_madagascar_sites=balance_madagascar_sites,
        similarity_training=similarity_training, similarity_method=similarity_method if similarity_training else None,
    )

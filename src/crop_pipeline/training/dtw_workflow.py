"""Verified DTW parcel selection shared by the active notebooks."""

from collections import Counter
from pathlib import Path

from crop_pipeline.sources import test_cohort
from crop_pipeline.training import balanced_experiment, matched_experiments, notebook_workflow as workflow
from crop_pipeline.training import source_holdout
from crop_pipeline.windows import seasons


DEFAULT_HANDOFF = "pipeline_outputs/matched_experiments/run_501572658af5/balanced_experiment.json"
MIXED_WEIGHTS = (1, 10, 12.5, 20, 37.5)


def verify_partition(data, selected, partitions):
    source_holdout.require_matching(data["rows"])
    expected = {group for group, parcel in selected.items() if parcel["partition"] in partitions}
    for rows in data["rows"].values():
        if {row["partition_group"] for row in rows} != expected:
            raise ValueError(f"DTW features disagree with the saved parcel IDs for {partitions}")
        for row in rows:
            parcel = selected[row["partition_group"]]
            if row["crop"] != parcel["crop"]:
                raise ValueError("DTW features disagree with saved crop labels")
            if parcel["partition"] in {"train", "validation"}:
                if row["partition"] != parcel["partition"]:
                    raise ValueError("DTW selection disagrees with the locked development assignments")
            elif row.get("test_cohort", "jecam") != parcel["test_cohort"]:
                raise ValueError("DTW selection disagrees with the saved tropical sources")


def subset(data, selected, partitions):
    rows = {
        name: [row for row in data["rows"][name]
               if selected.get(row["partition_group"], {}).get("partition") in partitions]
        for name in ("fixed_matched", "aligned_matched")
    }
    filtered = {**data, "rows": rows}
    verify_partition(filtered, selected, partitions)
    return filtered


def load_selection(repository):
    path = Path(repository) / DEFAULT_HANDOFF
    if not path.is_file():
        raise ValueError(f"Missing verified Testing 03 DTW handoff: {path}")
    receipt, metadata = workflow._verify(path, "balanced_experiment")
    if (metadata.get("similarity_method") != "dtw"
            or not metadata.get("balance_madagascar_sites") or not metadata.get("site_balanced_cabbage")
            or metadata.get("parcel_quotas") != balanced_experiment.QUOTAS):
        raise ValueError("Expected the verified site-balanced Testing 03 DTW split")
    adaptation = Path(metadata["adaptation_receipt"])
    if not adaptation.is_file() or seasons.file_sha256(adaptation) != metadata["adaptation_receipt_sha256"]:
        raise ValueError("Testing 03's source adaptation handoff changed")
    workflow._verify(adaptation, "adaptation")
    selected = workflow._read(receipt.parent / "parcel_selection.json")
    for partition, quotas in balanced_experiment.QUOTAS.items():
        if Counter(p["crop"] for p in selected.values() if p["partition"] == partition) != quotas:
            raise ValueError(f"Incorrect saved DTW parcel counts for {partition}")
    if len(selected) != sum(sum(quotas.values()) for quotas in balanced_experiment.QUOTAS.values()):
        raise ValueError("Unexpected partition in the DTW parcel selection")
    blocks = {}
    for partition in ("adaptation", "held_out"):
        parcels = [p for p in selected.values() if p["partition"] == partition]
        if any(p["test_cohort"] not in test_cohort.PRIMARY_TEST_COHORTS for p in parcels):
            raise ValueError("DTW tropical partitions must contain only JECAM and Kenya")
        blocks[partition] = {p["block"] for p in parcels}
    if blocks["adaptation"] & blocks["held_out"]:
        raise ValueError("DTW adaptation and holdout share spatial blocks")
    return receipt, metadata, selected


def verified_features(repository):
    receipt, metadata, selected = load_selection(repository)
    _, historical_dev, historical_test, index = matched_experiments.baseline_inputs(
        repository, metadata["baseline_scores"])
    snapshots = []
    for test, historical, partitions in (
        (False, historical_dev, {"train", "validation"}),
        (True, historical_test, {"adaptation", "held_out"}),
    ):
        source = workflow._features(repository, None, test=test)
        current = subset(workflow._read(source), selected, partitions)
        archived = subset(historical, selected, partitions)
        if (current["rows"] != archived["rows"] or any(
                current.get(key) != archived.get(key) for key in ("quality", "window_sha256", "fixed_start_month"))):
            raise ValueError(f"Current preprocessing features differ from the verified DTW source: {source}")
        snapshots.append(current)
    development, tropical = snapshots
    inputs = balanced_experiment.experiment_inputs(development, tropical, selected)
    return receipt, metadata, selected, development, tropical, inputs, index

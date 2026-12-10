"""B1: shared per-parcel table, frozen-model class probabilities and reproduction checks."""

from collections import Counter
from math import isclose

import numpy as np

from crop_pipeline.revision import inputs, statistics
from crop_pipeline.training.source_holdout import CROPS

EXPECTED_COVERAGE = {"fixed_matched": 4, "aligned_matched": 137}
SCORED = ("validation", "adaptation", "held_out")


def probability_rows(window, partition, rows, probabilities):
    return [{"window": window, "partition": partition, "partition_group": row["partition_group"],
             "sample_id": row.get("sample_id", ""), "region_id": row["region_id"], "crop": row["crop"],
             **{f"p_{crop}": float(value) for crop, value in zip(CROPS, values, strict=True)}}
            for row, values in zip(rows, probabilities, strict=True)]


def parcel_rows(window, partition, rows, parcels):
    counts = inputs.pixel_counts(rows)
    labels = {row["partition_group"]: row["crop"] for row in rows}
    return [{"window": window, "partition": partition, "partition_group": group, "crop": labels[group],
             "usable_pixels": counts[group], "prediction": inputs.decision(values),
             **{f"p_{crop}": float(value) for crop, value in zip(CROPS, values, strict=True)}}
            for group, values in parcels.items()]


def check(condition, message, failures):
    if not condition:
        failures.append(message)
    return bool(condition)


def run(root, folder):
    _, selected = inputs.selection(root)
    rows = inputs.feature_rows(root)
    models = inputs.frozen_models(root)
    predictions = inputs.saved_predictions(root)
    failures, checks = [], {}
    pixel_table, parcel_table_rows = [], []
    for window, (model, columns, manifest) in models.items():
        validation_metrics = inputs.load_json(manifest)["validation"]
        for partition in SCORED:
            partition_rows = rows[window][partition]
            probabilities = inputs.class_probabilities(model, partition_rows, columns)
            parcels = inputs.parcel_probabilities(partition_rows, probabilities)
            pixel_table += probability_rows(window, partition, partition_rows, probabilities)
            parcel_table_rows += parcel_rows(window, partition, partition_rows, parcels)
            member = {g: (inputs.campaign(selected[g]), selected[g]["crop"], inputs.decision(p))
                      for g, p in parcels.items()}
            described = statistics.describe(member)
            checks[f"{window}:{partition}:frozen_macro_f1"] = described["macro_f1"]
            if partition == "validation":
                check(isclose(described["macro_f1"], validation_metrics["macro_f1"], abs_tol=1e-12)
                      and described["confusion_matrix"] == validation_metrics["confusion_matrix"],
                      f"{window}: validation rescoring differs from the frozen model manifest", failures)
            if partition == "held_out":
                saved = predictions[window, "direct"]
                check(member == saved, f"{window}: holdout rescoring differs from Testing predictions", failures)
                check(member == predictions[window, "temperate_only"],
                      f"{window}: holdout rescoring differs from adaptation temperate_only", failures)
    # Every saved holdout model reproduces its stored macro-F1.
    for stage in ("adaptation", "appendix"):
        receipt, _ = inputs.workflow._verify(inputs.handoff(root, stage), stage)
        for window in inputs.WINDOWS:
            data = inputs.read(receipt.parent / f"{window}.json")
            items = data.items() if stage == "adaptation" else (
                (name, value["holdout"]) for name, value in data["variants"].items())
            for name, value in items:
                recomputed = statistics.describe(predictions[window, name])["macro_f1"]
                checks[f"{window}:{name}:holdout_macro_f1"] = recomputed
                check(isclose(recomputed, value["metrics"]["macro_f1"], abs_tol=1e-12),
                      f"{window}:{name}: saved macro-F1 not reproduced", failures)
    packet = inputs.read(inputs.handoff(root, "packet"))
    for i, window in enumerate(inputs.WINDOWS):
        check(isclose(packet["primary_bootstrap"]["models"][i]["estimate"],
                      checks[f"{window}:held_out:frozen_macro_f1"], abs_tol=1e-12),
              f"{window}: final demo macro-F1 not reproduced", failures)
    references = inputs.reference_records(root, selected)
    regional = {w: rows[w]["adaptation"] + rows[w]["held_out"] for w in inputs.WINDOWS}
    table = inputs.parcel_table(selected, regional, references, predictions)
    holdout = [row for row in table if row["partition"] == "held_out"]
    coverage = {w: sum(row[f"covered:{w}"] for row in holdout) for w in inputs.WINDOWS}
    for window, expected in EXPECTED_COVERAGE.items():
        check(coverage[window] == expected,
              f"{window}: {coverage[window]} covered holdout parcels, expected {expected}", failures)
    counts = Counter((row["partition"], row["country"], row["crop"]) for row in table)
    dated = Counter((row["partition"], row["country"], row["crop"]) for row in table if row["observation_date"])
    holdout_member = predictions["fixed_matched", "direct"]
    crop_counts = Counter(row[1] for row in holdout_member.values())
    baselines = {
        "uniform_random_expected": statistics.uniform_random_expectation(crop_counts),
        "uniform_random_simulated": statistics.uniform_random_simulation(holdout_member),
        "constant_carrot": statistics.describe(statistics.constant_member(holdout_member, "carrot")),
        "holdout_crop_counts": dict(crop_counts),
    }
    inputs.write_csv(folder / "pixel_probabilities.csv", pixel_table)
    inputs.write_csv(folder / "parcel_probabilities.csv", parcel_table_rows)
    inputs.write_csv(folder / "parcel_table.csv", table)
    inputs.save(folder / "baselines.json", baselines)
    inputs.save(folder / "checks.json", {
        "failures": failures, "values": checks, "holdout_coverage": coverage,
        "regional_parcels": [[*key, n, dated[key]] for key, n in sorted(counts.items())],
    })
    if failures:
        raise ValueError("Foundation checks failed: " + "; ".join(failures))
    return {"holdout_coverage": coverage, "pixels_scored": len(pixel_table),
            "models_handoff": str(inputs.handoff(root, "freeze")),
            "selection_handoff": str(inputs.handoff(root, "select"))}


def load(root):
    """Notebook helper: sealed parcel table, probabilities and baselines."""
    import pandas as pd

    folder, metadata = inputs.load_stage(root, "foundation")
    return {"folder": folder, "metadata": metadata,
            "parcels": pd.read_csv(folder / "parcel_table.csv"),
            "parcel_probabilities": pd.read_csv(folder / "parcel_probabilities.csv"),
            "baselines": inputs.load_json(folder / "baselines.json"),
            "checks": inputs.load_json(folder / "checks.json")}


def pixel_probabilities(root):
    import pandas as pd

    folder, _ = inputs.load_stage(root, "foundation")
    return pd.read_csv(folder / "pixel_probabilities.csv")


def confidence(probabilities):
    """Top probability and its lead over the runner-up for each row."""
    ordered = np.sort(np.asarray(probabilities), axis=1)
    return ordered[:, -1], ordered[:, -1] - ordered[:, -2]

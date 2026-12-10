"""B7: E6 reliability of the Paoay confidence rule and E12 holdout area of applicability.

E6 reads the frozen-model probabilities sealed by the foundation stage. E12 applies the
Meyer & Pebesma (2021) dissimilarity index of ``crop_pipeline.paoay.applicability`` to the
European training pixels behind each frozen forest, computed in chunks so the full
pairwise distance matrix is never held in memory. Neither changes any prediction.
"""

from collections import Counter, defaultdict

import numpy as np

from crop_pipeline.paoay import applicability as paoay_applicability
from crop_pipeline.revision import inputs
from crop_pipeline.training import exploratory
from crop_pipeline.training.source_holdout import CROPS

MINIMUM_TOP = 0.60  # crop_pipeline.paoay.land_cover.DEFAULT_RULES
MINIMUM_LEAD = 0.10
PROBABILITIES = [f"p_{crop}" for crop in CROPS]


# ---------------------------------------------------------------- E6
def confident(probabilities, minimum_top=MINIMUM_TOP, minimum_lead=MINIMUM_LEAD):
    ordered = np.sort(np.asarray(probabilities, dtype=float), axis=1)
    return (ordered[:, -1] >= minimum_top - 1e-12) & (ordered[:, -1] - ordered[:, -2] >= minimum_lead - 1e-12)


def rule_table(frame, level):
    """Share passing and accuracy among passing / failing, by window, partition and crop."""
    probabilities = frame[PROBABILITIES].to_numpy()
    passed = confident(probabilities)
    correct = np.array(CROPS)[probabilities.argmax(axis=1)] == frame["crop"].to_numpy()
    rows = []
    keys = list(zip(frame["window"], frame["partition"], frame["crop"]))
    groups = defaultdict(list)
    for index, (window, partition, crop) in enumerate(keys):
        groups[window, partition, crop].append(index)
        groups[window, partition, "all"].append(index)
    for (window, partition, crop), members in sorted(groups.items()):
        members = np.array(members)
        p, c = passed[members], correct[members]
        rows.append({"level": level, "window": window, "partition": partition, "crop": crop, "n": int(len(members)),
                     "share_passing": float(p.mean()), "passing": int(p.sum()),
                     "accuracy_passing": float(c[p].mean()) if p.any() else None,
                     "accuracy_failing": float(c[~p].mean()) if (~p).any() else None,
                     "accuracy_all": float(c.mean())})
    return rows


# ---------------------------------------------------------------- E12
def training_reference(train, groups, weights, iqr_multiplier=1.5, chunk=2048):
    """Chunked equivalent of ``paoay.applicability.training_reference``."""
    from scipy.spatial.distance import cdist

    train = np.asarray(train, dtype="float64")
    groups = np.asarray(groups)
    weights = np.asarray(weights, dtype="float64")
    mean, scale = train.mean(axis=0), train.std(axis=0)
    scale = np.where(scale > 0, scale, 1.)
    space = paoay_applicability.weighted(train, mean, scale, weights)
    total, pairs = 0.0, 0
    nearest = np.full(len(space), np.inf)
    for start in range(0, len(space), chunk):
        block = cdist(space[start:start + chunk], space)
        rows = np.arange(start, min(start + chunk, len(space)))
        upper = np.arange(len(space))[None, :] > rows[:, None]
        total += float(block[upper].sum())
        pairs += int(upper.sum())
        block[groups[rows][:, None] == groups[None, :]] = np.inf
        nearest[rows] = block.min(axis=1)
    mean_distance = total / pairs
    training_di = nearest / mean_distance
    lower, upper_q = np.percentile(training_di, [25, 75])
    threshold = float(training_di[training_di <= upper_q + iqr_multiplier * (upper_q - lower)].max())
    return {"mean": mean, "scale": scale, "weights": weights, "space": space,
            "mean_distance": mean_distance, "training_di": training_di, "threshold": threshold}


def parcel_applicability(rows, di, threshold):
    inside = defaultdict(list)
    for row, value in zip(rows, di, strict=True):
        inside[row["partition_group"]].append(value <= threshold)
    return {group: float(np.mean(values)) for group, values in inside.items()}


def e12(model, columns, train_rows, scored, predictions, selected):
    reference = training_reference(exploratory.feature_matrix(train_rows, columns),
                                   [r["partition_group"] for r in train_rows], model.feature_importances_)
    threshold = reference["threshold"]
    result = {"threshold": threshold, "mean_training_distance": reference["mean_distance"],
              "training_inside_fraction": float((reference["training_di"] <= threshold).mean()),
              "training_pixels": len(train_rows)}
    parcels = []
    for partition, rows in scored.items():
        di = paoay_applicability.dissimilarity(reference, exploratory.feature_matrix(rows, columns))
        result[partition] = {"pixels": len(rows), "inside_fraction": float((di <= threshold).mean()),
                             "median_di": float(np.median(di))}
        for group, share in parcel_applicability(rows, di, threshold).items():
            row = {"partition": partition, "partition_group": group, "inside_pixel_share": share,
                   "inside_by_majority": share > 0.5, "crop": selected[group]["crop"]}
            if partition == "held_out":
                row["country"] = inputs.country(selected[group])
                row["correct"] = predictions[group][2] == predictions[group][1]
            parcels.append(row)
    held = [p for p in parcels if p["partition"] == "held_out"]
    for name, flag in (("inside", True), ("outside", False)):
        members = [p for p in held if p["inside_by_majority"] == flag]
        result[f"held_out_parcels_{name}"] = {
            "parcels": len(members), "accuracy": float(np.mean([p["correct"] for p in members])) if members else None,
            "crops": dict(Counter(p["crop"] for p in members))}
    return result, parcels


def run(root, folder):
    import pandas as pd

    _, selected = inputs.selection(root)
    foundation_folder, _ = inputs.load_stage(root, "foundation")
    pixels = pd.read_csv(foundation_folder / "pixel_probabilities.csv")
    parcels = pd.read_csv(foundation_folder / "parcel_probabilities.csv")
    e6 = rule_table(pixels, "pixel") + rule_table(parcels, "parcel")
    rows = inputs.feature_rows(root, ("train", "validation", "held_out"))
    models = inputs.frozen_models(root)
    predictions = inputs.saved_predictions(root)
    e12_summary, e12_parcels = {}, []
    for window, (model, columns, _) in models.items():
        summary, members = e12(model, columns, rows[window]["train"],
                               {"validation": rows[window]["validation"], "held_out": rows[window]["held_out"]},
                               predictions[window, "direct"], selected)
        e12_summary[window] = summary
        e12_parcels += [{"window": window, **m} for m in members]
    inputs.write_csv(folder / "e6_confidence_rule.csv", e6)
    inputs.write_csv(folder / "e12_parcels.csv", e12_parcels)
    inputs.save(folder / "summary.json", {
        "e6_rule": {"minimum_top_probability": MINIMUM_TOP, "minimum_lead": MINIMUM_LEAD},
        "e12": e12_summary,
        "paoay_aoa_map": "skipped: the frozen-forest study-area applicability map needs a Paoay feature bundle "
                         "rebuild and a full training-pixel search; not cheap enough for this revision",
    })
    return {"e12_holdout_inside_fraction": {w: s["held_out"]["inside_fraction"] for w, s in e12_summary.items()}}


def load(root):
    import pandas as pd

    folder, metadata = inputs.load_stage(root, "applicability")
    return {"folder": folder, "metadata": metadata, "summary": inputs.load_json(folder / "summary.json"),
            "e6": pd.read_csv(folder / "e6_confidence_rule.csv"), "e12": pd.read_csv(folder / "e12_parcels.csv")}

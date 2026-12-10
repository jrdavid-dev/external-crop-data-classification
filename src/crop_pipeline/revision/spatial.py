"""B2 / E9: random versus spatially blocked cross-validation on the 243 regional parcels.

This is a separate analysis that does not replace the fixed-holdout results (plan 5.6).
Each fold refits a clone of the frozen forest template on regional pixels with the
paper's training weights; a parcel's prediction is its mean pixel probability.
"""

from collections import Counter, defaultdict
import math

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from crop_pipeline.revision import inputs, statistics
from crop_pipeline.training import model_comparisons, source_holdout
from crop_pipeline.training.source_holdout import CROPS

BLOCK_SIZES = {"primary": 0.05, "sensitivity": 0.1}
FOLDS = 5
SEED = 42


def block_id(lat, lon, size):
    return f"{math.floor(lat / size)},{math.floor(lon / size)}"


def haversine_km(a, b):
    lat1, lon1, lat2, lon2 = map(np.radians, (a[0], a[1], b[0], b[1]))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return float(6371.0088 * 2 * np.arcsin(np.sqrt(h)))


def proximity_audit(parcels):
    """Nearest adaptation parcel and shared blocks for every holdout parcel.

    ``parcels``: ``{group: {"partition", "lat", "lon", "dtw_block", "country", "crop"}}``.
    """
    adaptation = {g: p for g, p in parcels.items() if p["partition"] == "adaptation"}
    rows = []
    for group, parcel in sorted(parcels.items()):
        if parcel["partition"] != "held_out":
            continue
        nearest, distance = min(((other, haversine_km((parcel["lat"], parcel["lon"]), (p["lat"], p["lon"])))
                                 for other, p in adaptation.items()), key=lambda item: item[1])
        row = {"partition_group": group, "crop": parcel["crop"], "country": parcel["country"],
               "nearest_adaptation": nearest, "nearest_adaptation_km": distance,
               "shares_dtw_block": parcel.get("dtw_block") in {p.get("dtw_block") for p in adaptation.values()}}
        for name, size in BLOCK_SIZES.items():
            own = block_id(parcel["lat"], parcel["lon"], size)
            row[f"shares_{size}_block"] = own in {block_id(p["lat"], p["lon"], size) for p in adaptation.values()}
        rows.append(row)
    return rows


def _valid(folds, crops):
    for train, test in folds:
        if {crops[i] for i in train} != set(CROPS) or {crops[i] for i in test} != set(CROPS):
            return False
    return True


def make_folds(groups, crops, blocks=None, folds=FOLDS, seed=SEED):
    """Parcel folds; with ``blocks`` folds are grouped by block.

    Starting at ``folds``, the count is reduced until every training and test fold
    contains all three crops. Returns ``(folds_used, [(train_idx, test_idx), ...])``.
    """
    labels = np.asarray(crops)
    for count in range(folds, 1, -1):
        if blocks is None:
            splitter = StratifiedKFold(n_splits=count, shuffle=True, random_state=seed)
            splits = list(splitter.split(np.zeros(len(labels)), labels))
        else:
            splitter = StratifiedGroupKFold(n_splits=count, shuffle=True, random_state=seed)
            splits = list(splitter.split(np.zeros(len(labels)), labels, groups=np.asarray(blocks)))
        if _valid(splits, labels):
            return count, splits
    raise ValueError("No fold count keeps every crop in every fold")


def cross_validate(template, columns, rows, parcels, splits, campaigns):
    """Out-of-fold parcel predictions pooled across folds."""
    by_group = defaultdict(list)
    for row in rows:
        by_group[row["partition_group"]].append(row)
    pooled, per_fold = {}, []
    for index, (train, test) in enumerate(splits):
        fit_rows = [row for i in train for row in by_group[parcels[i]]]
        held_rows = [row for i in test for row in by_group[parcels[i]]]
        model = model_comparisons.fit(template, fit_rows, columns)
        metrics, predictions = source_holdout.parcel_metrics(model, held_rows, columns)
        for row in predictions:
            pooled[row["partition_group"]] = (campaigns[row["partition_group"]], row["crop"], row["prediction"])
        per_fold.append({"fold": index, "train_parcels": len(train), "test_parcels": len(test),
                         "macro_f1": metrics.get("macro_f1")})
    return pooled, per_fold


def fold_composition(splits, parcels, info, blocks=None):
    rows = []
    for index, (_, test) in enumerate(splits):
        members = [info[parcels[i]] for i in test]
        rows.append({"fold": index, "parcels": len(test),
                     **{f"crop:{crop}": sum(m["crop"] == crop for m in members) for crop in CROPS},
                     **{f"country:{c}": n for c, n in sorted(Counter(m["country"] for m in members).items())},
                     **{f"partition:{p}": n for p, n in sorted(Counter(m["partition"] for m in members).items())},
                     "blocks": len({blocks[i] for i in test}) if blocks is not None else None})
    return rows


def run(root, folder):
    _, selected = inputs.selection(root)
    rows = inputs.feature_rows(root, ("adaptation", "held_out"))
    models = inputs.frozen_models(root)
    table = {row["partition_group"]: row for row in _parcel_info(selected, rows)}
    audit = proximity_audit(table)
    parcels = sorted(table)
    crops = [table[g]["crop"] for g in parcels]
    campaigns = {g: table[g]["test_cohort"] for g in parcels}
    results, composition, folds_used, summaries = {}, [], {}, []
    designs = {"random": None, **{f"blocked_{size}": [block_id(table[g]["lat"], table[g]["lon"], size)
                                                      for g in parcels] for size in BLOCK_SIZES.values()}}
    block_counts = {name: len(set(blocks)) for name, blocks in designs.items() if blocks is not None}
    for window, (template, columns, _) in models.items():
        regional = rows[window]["adaptation"] + rows[window]["held_out"]
        for design, blocks in designs.items():
            used, splits = make_folds(parcels, crops, blocks)
            folds_used[f"{window}:{design}"] = used
            pooled, per_fold = cross_validate(template, columns, regional, parcels, splits, campaigns)
            results[window, design] = pooled
            for row in fold_composition(splits, parcels, table, blocks):
                composition.append({"window": window, "design": design, **row,
                                    "fold_macro_f1": per_fold[row["fold"]]["macro_f1"]})
            described = statistics.describe(pooled)
            summaries.append({"window": window, "design": design, "folds": used,
                              "macro_f1": described["macro_f1"], "accuracy": described["accuracy"],
                              **{f"recall:{c}": v["recall"] for c, v in described["per_crop"].items()}})
    drops = []
    for window in models:
        for design in designs:
            if design == "random":
                continue
            result = statistics.paired_difference(results[window, design], results[window, "random"])
            drops.append({"window": window, "blocked_design": design, "random_macro_f1": result["second"],
                          "blocked_macro_f1": result["first"], "random_minus_blocked": result["difference"],
                          "verdict": statistics.verdict(result["difference"])})
    transfer = madagascar_to_other(models, rows, table)
    inputs.write_csv(folder / "proximity_audit.csv", audit)
    inputs.write_csv(folder / "cv_summary.csv", summaries)
    inputs.write_csv(folder / "fold_composition.csv", composition)
    inputs.write_csv(folder / "oof_predictions.csv", [
        {"window": w, "design": d, "partition_group": g, "campaign": v[0], "crop": v[1], "prediction": v[2]}
        for (w, d), pooled in results.items() for g, v in sorted(pooled.items())])
    inputs.save(folder / "summary.json", {
        "block_sizes_deg": BLOCK_SIZES, "block_counts": block_counts, "folds_used": folds_used,
        "requested_folds": FOLDS, "seed": SEED, "drops": drops, "madagascar_to_kenya_senegal": transfer,
        "audit_summary": {
            "holdout_parcels": len(audit),
            "nearest_adaptation_km_median": float(np.median([r["nearest_adaptation_km"] for r in audit])),
            "nearest_adaptation_km_min": float(min(r["nearest_adaptation_km"] for r in audit)),
            "share_dtw_block": sum(r["shares_dtw_block"] for r in audit),
            **{f"share_{size}_block": sum(r[f"shares_{size}_block"] for r in audit) for size in BLOCK_SIZES.values()},
        },
    })
    return {"folds_used": folds_used, "block_counts": block_counts}


def _parcel_info(selected, rows):
    regional = rows[inputs.WINDOWS[0]]["adaptation"] + rows[inputs.WINDOWS[0]]["held_out"]
    locations = inputs.parcel_lonlat(regional)
    return [{"partition_group": g, "partition": p["partition"], "crop": p["crop"],
             "country": inputs.country(p), "test_cohort": inputs.campaign(p), "dtw_block": p.get("block"),
             "lat": locations[g][0], "lon": locations[g][1]}
            for g, p in sorted(selected.items()) if p["partition"] in ("adaptation", "held_out")]


def madagascar_to_other(models, rows, table):
    """Optional: fit on Madagascar regional parcels, count Kenya and Senegal cabbage predictions."""
    result = {}
    for window, (template, columns, _) in models.items():
        regional = rows[window]["adaptation"] + rows[window]["held_out"]
        train = [r for r in regional if table[r["partition_group"]]["country"] == "Madagascar"]
        test = [r for r in regional if table[r["partition_group"]]["country"] in ("Kenya", "Senegal")]
        model = model_comparisons.fit(template, train, columns)
        _, predictions = source_holdout.parcel_metrics(model, test, columns)
        result[window] = {
            "train_parcels": dict(Counter(table[g]["crop"] for g in {r["partition_group"] for r in train})),
            "predictions": {country: dict(Counter(p["prediction"] for p in predictions
                                                  if table[p["partition_group"]]["country"] == country))
                            for country in ("Kenya", "Senegal")},
            "test_crops": dict(Counter(p["crop"] for p in predictions)),
        }
    return result


def load(root):
    import pandas as pd

    folder, metadata = inputs.load_stage(root, "spatial")
    return {"folder": folder, "metadata": metadata, "summary": inputs.load_json(folder / "summary.json"),
            "cv": pd.read_csv(folder / "cv_summary.csv"), "folds": pd.read_csv(folder / "fold_composition.csv"),
            "audit": pd.read_csv(folder / "proximity_audit.csv")}

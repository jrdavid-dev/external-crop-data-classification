"""B4: transfer-gap diagnostics E1 (date coverage), E3 (feature shift), E4 (nearest
European centroid) and E5 (usable pixels and parcel area).

Holdout labels only split descriptions by crop or score the saved predictions; nothing
here is fitted on holdout labels. The domain classifier separates European from
regional pixels and never sees crop labels as targets.
"""

from collections import Counter, defaultdict

import numpy as np
from scipy.stats import wasserstein_distance
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from crop_pipeline.revision import inputs, statistics
from crop_pipeline.training import exploratory
from crop_pipeline.training.source_holdout import CROPS

E1_MODELS = ("direct", "adaptation_only", "mixed_1x")
PIXEL_BINS = ((1, 3), (4, 6), (7, 20))
DOMAIN_PIXEL_CAP = 5
DOMAIN_FOLDS = 5
SEED = 42
TOP_FEATURES = 10
COMPONENTS = 10


# ---------------------------------------------------------------- E1
def coverage_split(table, window="aligned_matched"):
    held = [row for row in table if row["partition"] == "held_out"]
    covered = {row["partition_group"] for row in held if row[f"covered:{window}"]}
    return covered, {row["partition_group"] for row in held} - covered


def e1(table, predictions):
    covered, uncovered = coverage_split(table)
    results = []
    for model in E1_MODELS:
        member = predictions["aligned_matched", model]
        a, b = statistics.subset(member, covered), statistics.subset(member, uncovered)
        result = statistics.unpaired_difference(b, a, metric_name="overall_accuracy")
        results.append({"window": "aligned_matched", "model": model,
                        "covered": statistics.describe(a), "uncovered": statistics.describe(b),
                        "accuracy_covered_minus_uncovered": result["difference"],
                        "verdict": statistics.verdict(result["difference"])})
    fixed_covered = [{key: row[key] for key in ("partition_group", "crop", "country", "observation_date",
                                                "prediction:fixed_matched:direct",
                                                "prediction:aligned_matched:direct")}
                     for row in table if row["partition"] == "held_out" and row["covered:fixed_matched"]]
    return {"counts": {"covered": len(covered), "uncovered": len(uncovered)},
            "comparisons": results, "fixed_covered_parcels": fixed_covered}


# ---------------------------------------------------------------- E3
def feature_parts(column):
    """``bin_03_NDVI`` -> (3, 'NDVI')."""
    _, number, name = column.split("_", 2)
    return int(number), name


def standardizer(matrix):
    mean, scale = matrix.mean(axis=0), matrix.std(axis=0)
    return mean, np.where(scale > 0, scale, 1.0)


def shift_table(source, target, source_crops, target_crops, columns, mean, scale):
    """Per crop and feature: Wasserstein distance and SMD in European-train SD units."""
    source = (source - mean) / scale
    target = (target - mean) / scale
    rows = []
    for crop in CROPS:
        s, t = source[source_crops == crop], target[target_crops == crop]
        if not len(s) or not len(t):
            continue
        for index, column in enumerate(columns):
            number, name = feature_parts(column)
            rows.append({"crop": crop, "feature": column, "bin": number, "input": name,
                         "wasserstein": float(wasserstein_distance(s[:, index], t[:, index])),
                         "smd": float(t[:, index].mean() - s[:, index].mean()),
                         "source_pixels": int(len(s)), "target_pixels": int(len(t))})
    return rows


def capped(rows, cap, rng):
    by_group = defaultdict(list)
    for row in rows:
        by_group[row["partition_group"]].append(row)
    result = []
    for group in sorted(by_group):
        members = by_group[group]
        index = rng.permutation(len(members))[:cap]
        result.extend(members[i] for i in sorted(index))
    return result


def domain_sample(source_rows, target_rows, rng, cap=DOMAIN_PIXEL_CAP):
    """European parcels matched to the target's crop counts; pixels capped per parcel."""
    target_parcels = {row["partition_group"]: row["crop"] for row in target_rows}
    wanted = Counter(target_parcels.values())
    by_crop = defaultdict(set)
    for row in source_rows:
        by_crop[row["crop"]].add(row["partition_group"])
    chosen = set()
    for crop, count in wanted.items():
        pool = sorted(by_crop[crop])
        chosen.update(rng.choice(pool, size=min(count, len(pool)), replace=False).tolist())
    source = capped([row for row in source_rows if row["partition_group"] in chosen], cap, rng)
    return source, capped(target_rows, cap, rng)


def domain_classifier(source, target, columns, seed=SEED, folds=DOMAIN_FOLDS):
    """Out-of-fold ROC-AUC (overall and within crop) and mean importances, folds grouped by parcel."""
    rows = source + target
    matrix = exploratory.feature_matrix(rows, columns)
    domain = np.array([0] * len(source) + [1] * len(target))
    groups = np.array([row["partition_group"] for row in rows])
    crops = np.array([row["crop"] for row in rows])
    oof = np.zeros(len(rows))
    importances = []
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    for train, test in splitter.split(matrix, domain, groups):
        model = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced",
                                       random_state=seed, n_jobs=-1)
        model.fit(matrix[train], domain[train])
        oof[test] = model.predict_proba(matrix[test])[:, 1]
        importances.append(model.feature_importances_)
    result = {"auc": float(roc_auc_score(domain, oof)), "pixels": {"european": len(source), "regional": len(target)},
              "parcels": {"european": len({r["partition_group"] for r in source}),
                          "regional": len({r["partition_group"] for r in target})},
              "auc_by_crop": {crop: float(roc_auc_score(domain[crops == crop], oof[crops == crop]))
                              for crop in CROPS if len(set(domain[crops == crop])) == 2}}
    mean = np.mean(importances, axis=0)
    result["importances"] = sorted(({"feature": c, "importance": float(v)} for c, v in zip(columns, mean)),
                                   key=lambda item: -item["importance"])
    return result


# ---------------------------------------------------------------- E4
def parcel_means(rows, columns):
    groups = defaultdict(list)
    labels = {}
    for row in rows:
        groups[row["partition_group"]].append([float(row[c]) for c in columns])
        labels[row["partition_group"]] = row["crop"]
    keys = sorted(groups)
    return keys, np.array([np.mean(groups[k], axis=0) for k in keys]), np.array([labels[k] for k in keys])


def nearest_centroid(train, train_labels, test):
    centroids = np.array([train[train_labels == crop].mean(axis=0) for crop in CROPS])
    distances = np.linalg.norm(test[:, None, :] - centroids[None, :, :], axis=2)
    return np.array(CROPS)[distances.argmin(axis=1)]


def confusion(actual, predicted):
    matrix = np.zeros((len(CROPS), len(CROPS)), dtype=int)
    for a, p in zip(actual, predicted):
        matrix[CROPS.index(a), CROPS.index(p)] += 1
    return matrix.tolist()


def e4(train_rows, holdout_rows, columns, model_predictions, top_features):
    _, train, train_labels = parcel_means(train_rows, columns)
    keys, test, test_labels = parcel_means(holdout_rows, columns)
    mean, scale = standardizer(train)
    train, test = (train - mean) / scale, (test - mean) / scale
    model = np.array([model_predictions[k][2] for k in keys])
    spaces = {"all_features": (train, test)}
    index = [columns.index(c) for c in top_features]
    spaces["top_shift_features"] = (train[:, index], test[:, index])
    pca = PCA(n_components=COMPONENTS, random_state=SEED).fit(train)
    spaces["pca_10"] = (pca.transform(train), pca.transform(test))
    result = {"model_confusion": confusion(test_labels, model), "top_features": list(top_features),
              "pca_explained_variance": float(pca.explained_variance_ratio_.sum())}
    for name, (a, b) in spaces.items():
        nearest = nearest_centroid(a, train_labels, b)
        result[name] = {"confusion": confusion(test_labels, nearest),
                        "accuracy": float((nearest == test_labels).mean()),
                        "agreement_with_model": float((nearest == model).mean())}
    return result


# ---------------------------------------------------------------- E5
def pixel_bin(count):
    for low, high in PIXEL_BINS:
        if low <= count <= high:
            return f"{low}-{high}"
    raise ValueError(f"Unexpected usable pixel count {count}")


def area_bins(values):
    finite = np.array([v for v in values if v is not None and np.isfinite(v)])
    return np.quantile(finite, [1 / 3, 2 / 3]).tolist()


def area_bin(value, edges):
    if value is None or not np.isfinite(value):
        return "unknown"
    return "small" if value < edges[0] else "medium" if value < edges[1] else "large"


def e5(table, predictions, validation):
    held = [row for row in table if row["partition"] == "held_out"]
    edges = area_bins([row.get("area_ha") for row in held])
    rows = []
    for window in inputs.WINDOWS:
        for model in ("direct", "adaptation_only"):
            member = predictions[window, model]
            for row in held:
                group = row["partition_group"]
                rows.append({"window": window, "model": model, "partition_group": group, "crop": row["crop"],
                             "usable_pixels": row[f"usable_pixels:{window}"],
                             "pixel_bin": pixel_bin(row[f"usable_pixels:{window}"]),
                             "area_ha": row.get("area_ha"), "area_bin": area_bin(row.get("area_ha"), edges),
                             "correct": member[group][2] == row["crop"]})
    reference = [{"window": v["window"], "partition_group": v["partition_group"], "crop": v["crop"],
                  "usable_pixels": v["usable_pixels"], "correct": v["prediction"] == v["crop"]}
                 for v in validation if v["usable_pixels"] <= 6]
    return rows, reference, edges


# ---------------------------------------------------------------- stage
def run(root, folder):
    _, selected = inputs.selection(root)
    rows = inputs.feature_rows(root)
    models = inputs.frozen_models(root)
    predictions = inputs.saved_predictions(root)
    foundation_folder, _ = inputs.load_stage(root, "foundation")
    table = _read_table(foundation_folder / "parcel_table.csv")
    validation = [r for r in _read_table(foundation_folder / "parcel_probabilities.csv")
                  if r["partition"] == "validation"]
    summary = {"e1": e1(table, predictions)}
    shift_rows, domain, centroid = [], {}, {}
    rng = np.random.default_rng(SEED)
    for window, (_, columns, _) in models.items():
        source_rows = rows[window]["train"]
        source = exploratory.feature_matrix(source_rows, columns)
        mean, scale = standardizer(source)
        source_crops = np.array([r["crop"] for r in source_rows])
        for target_name in ("held_out", "adaptation"):
            target_rows = rows[window][target_name]
            target = exploratory.feature_matrix(target_rows, columns)
            for item in shift_table(source, target, source_crops, np.array([r["crop"] for r in target_rows]),
                                    columns, mean, scale):
                shift_rows.append({"window": window, "target": target_name, **item})
            sampled_source, sampled_target = domain_sample(source_rows, target_rows, rng)
            domain[f"{window}:{target_name}"] = domain_classifier(sampled_source, sampled_target, columns)
        held_shift = defaultdict(list)
        for item in shift_rows:
            if item["window"] == window and item["target"] == "held_out":
                held_shift[item["feature"]].append(abs(item["smd"]))
        top = sorted(held_shift, key=lambda c: -np.mean(held_shift[c]))[:TOP_FEATURES]
        centroid[window] = e4(source_rows, rows[window]["held_out"], columns, predictions[window, "direct"], top)
    summary["e3_domain_classifier"] = domain
    summary["e4_nearest_centroid"] = centroid
    e5_rows, reference, edges = e5(table, predictions, validation)
    summary["e5_area_tertile_edges_ha"] = edges
    summary["e5_pixel_bins"] = [f"{a}-{b}" for a, b in PIXEL_BINS]
    summary["settings"] = {"domain_pixel_cap": DOMAIN_PIXEL_CAP, "domain_folds": DOMAIN_FOLDS, "seed": SEED,
                           "top_features": TOP_FEATURES, "pca_components": COMPONENTS,
                           "standardization": "European training pixels (E3) or parcel means (E4)"}
    inputs.write_csv(folder / "e3_feature_shift.csv", shift_rows)
    inputs.write_csv(folder / "e5_parcels.csv", e5_rows)
    inputs.write_csv(folder / "e5_validation_reference.csv", reference)
    inputs.save(folder / "summary.json", summary)
    return {"aucs": {key: value["auc"] for key, value in domain.items()},
            "e1_counts": summary["e1"]["counts"]}


def _read_table(path):
    import csv

    def convert(value):
        if value in ("", None):
            return None
        if value in ("True", "False"):
            return value == "True"
        try:
            number = float(value)
        except ValueError:
            return value
        return int(number) if number.is_integer() and "." not in value and "e" not in value.lower() else number

    with open(path, newline="", encoding="utf-8") as stream:
        return [{key: (value if key in ("partition_group", "site_cell", "observation_date") else convert(value))
                 for key, value in row.items()} for row in csv.DictReader(stream)]


def load(root):
    import pandas as pd

    folder, metadata = inputs.load_stage(root, "diagnostics")
    return {"folder": folder, "metadata": metadata, "summary": inputs.load_json(folder / "summary.json"),
            "shift": pd.read_csv(folder / "e3_feature_shift.csv"), "e5": pd.read_csv(folder / "e5_parcels.csv"),
            "e5_reference": pd.read_csv(folder / "e5_validation_reference.csv")}

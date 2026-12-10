"""Stage a random-within-site crop experiment without replacing the DTW archive."""

import argparse
import base64
from collections import Counter
import json
import re
from pathlib import Path

import numpy as np
from sklearn.base import clone

from crop_pipeline.common import save_json
from crop_pipeline.features.experiments import shape_columns
from crop_pipeline.paoay import predictions, whole_barangay
from crop_pipeline.training import (
    balanced_experiment as balanced,
    classifier_comparison,
    dtw_workflow,
    exploratory,
    external_report,
    geographic_validation,
    matched_experiments,
    model_comparisons as comparisons,
    model_followups,
    notebook_workflow as workflow,
    source_holdout,
)
from crop_pipeline.windows.seasons import file_sha256

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "pipeline_outputs/random_balanced_demo"
GRID = (1, 5, 10, 15, 20, 25, 30, 35, 40)
CROPS = source_holdout.CROPS


def read(path):
    return workflow._read(path)


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    save_json(temporary, data)
    temporary.replace(path)


def select():
    receipt, metadata, original = dtw_workflow.load_selection(ROOT)
    _, development, tropical, _ = matched_experiments.baseline_inputs(ROOT, metadata["baseline_scores"])
    catalog = balanced.parcel_catalog(development)
    selected = {group: row for group, row in original.items() if row["partition"] != "train"}
    eligible = Counter()
    for crop in CROPS:
        candidates = {group: row for group, row in catalog.items()
                      if row["partition"] == "train" and row["crop"] == crop}
        eligible[crop] = len(candidates)
        for group in balanced.select_by_region(candidates, 375, seed=42):
            selected[group] = candidates[group]
    balanced.experiment_inputs(development, tropical, selected)
    folder = OUTPUT / "selection"
    save(folder / "parcel_selection.json", selected)
    save(folder / "features_development.json", dtw_workflow.subset(development, selected, {"train", "validation"}))
    save(folder / "features_adaptation.json", dtw_workflow.subset(tropical, selected, {"adaptation"}))
    save(folder / "features_holdout.json", dtw_workflow.subset(tropical, selected, {"held_out"}))
    save(folder / "selection_summary.json", {
        "seed": 42, "method": "site round-robin with seeded random order within each site",
        "eligible_training_parcels": eligible,
        "parcel_counts": [list(key) + [count] for key, count in sorted(Counter(
            (row["partition"], row["source_dataset"], row["crop"], row["site_cell"])
            for row in selected.values()).items())],
        "locked_assignments_source": str(receipt), "locked_assignments_sha256": file_sha256(receipt),
    })
    return workflow._seal(folder, "selection")


def train():
    selection, _ = workflow._verify(OUTPUT / "selection/selection.json", "selection")
    return workflow.train(ROOT, selection.parent / "features_development.json", use_dtw=False)


def freeze():
    return workflow.freeze(ROOT, handoff("train"))


def score(population):
    selection, _ = workflow._verify(OUTPUT / "selection/selection.json", "selection")
    features = (selection.parent / "features_holdout.json" if population == "primary"
                else ROOT / "pipeline_outputs/supplemental_testing/run_ce8b52b13c09/features_test.json")
    return workflow.evaluate(ROOT, features, handoff("freeze"), population=population)


def handoff(stage):
    return Path(read(OUTPUT / f"{stage}.json")["artifact"])


def inputs(window):
    models, _ = workflow._verify(handoff("freeze"), "models_stage")
    selection, _ = workflow._verify(handoff("select"), "selection")
    dev = read(selection.parent / "features_development.json")["rows"][window]
    adap = read(selection.parent / "features_adaptation.json")["rows"][window]
    test = read(selection.parent / "features_holdout.json")["rows"][window]
    model, recipe = predictions.load_classifier(read(models.parent / "models.json")[window]["path"])
    return (model, recipe["feature_columns"], [r for r in dev if r["partition"] == "train"],
            [r for r in dev if r["partition"] == "validation"], adap, test)


def evaluate(model, rows, columns):
    metrics, rows = source_holdout.parcel_metrics(model, rows, columns)
    return {"metrics": metrics, "predictions": rows}


def window_output(stage, runner):
    folder = OUTPUT / stage
    for window in comparisons.COHORTS:
        result = folder / f"{window}.json"
        if not result.exists():
            save(result, runner(window))
    return workflow._seal(folder, stage, models_handoff=str(handoff("freeze")))


def adaptation(window):
    model, columns, train_rows, _, adapt_rows, held_out = inputs(window)
    pool = train_rows + adapt_rows
    results = {}
    reference = evaluate(model, held_out, columns)
    for label, rows, weights in [
        ("temperate_only", train_rows, exploratory.normalized_training_weights(train_rows, comparisons.WEIGHTS)),
        ("adaptation_only", adapt_rows, exploratory.normalized_training_weights(adapt_rows, comparisons.WEIGHTS)),
        *((f"mixed_{m}x", pool, balanced.adaptation_weights(pool, len(train_rows), m)) for m in GRID),
    ]:
        print(window, label, flush=True)
        fit = model if label == "temperate_only" else clone(model).fit(
            exploratory.feature_matrix(rows, columns), [r["crop"] for r in rows], sample_weight=weights)
        result = evaluate(fit, held_out, columns)
        comparisons.require_shared_parcels(reference["predictions"], result["predictions"])
        shares = {crop: {"temperate": 0.0, "regional": 0.0} for crop in CROPS}
        for index, (row, weight) in enumerate(zip(rows, weights / weights.sum(), strict=True)):
            regional = label == "adaptation_only" or (label.startswith("mixed") and index >= len(train_rows))
            shares[row["crop"]]["regional" if regional else "temperate"] += float(weight)
        results[label] = {**result, "normalized_sampling_shares": shares}
    return results


def appendix(window):
    model, columns, train_rows, validation, _, held_out = inputs(window)
    folds = list(geographic_validation.spatial_folds(train_rows))
    bins = comparisons.candidate_bins(columns)
    number, bin_scores = comparisons.select_bin(model, train_rows, bins, folds)
    setting, tuning = model_followups.select_settings(model, train_rows, columns, folds)
    variants = [
        ("baseline_rf", model, columns),
        ("shape_only", comparisons.fit(model, train_rows, shape_columns()), shape_columns()),
        ("single_half_month", comparisons.fit(model, train_rows, bins[number]), bins[number]),
        ("tuned_rf", comparisons.fit(clone(model).set_params(**model_followups.TUNING_CANDIDATES[setting]),
                                    train_rows, columns), columns),
        ("xgboost", classifier_comparison.fit_classifier(
            "xgboost", {"max_depth": 4, "learning_rate": .05, "n_estimators": 150}, train_rows, columns), columns),
    ]
    results = {}
    for name, variant, cols in variants:
        results[name] = {"validation": evaluate(variant, validation, cols),
                         "holdout": evaluate(variant, held_out, cols)}
        for split in ("validation", "holdout"):
            comparisons.require_shared_parcels(results["baseline_rf"][split]["predictions"],
                                               results[name][split]["predictions"])
    return {"bin": number, "bin_scores": bin_scores, "rf_setting": setting,
            "tuning": tuning, "variants": results}


def paoay_artifacts(maps, previous, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import rasterio
    from affine import Affine
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch
    from rasterio.features import geometry_mask

    figure = whole_barangay.plot_maps(maps["whole_barangay"])
    figure.savefig(output / "whole_barangay.png", dpi=155)
    plt.close(figure)
    study = Path(maps["professor_boundary"]).parent
    archived = previous / "professor_boundary/73f1b11dda8d3128b9aa"
    template = (archived / "paoay-study-area-qualified.html").read_text()
    match = re.search(r'id="map-data">(.*?)</script>', template, re.S)
    payload = json.loads(match[1])
    with rasterio.open(study / "crop_map.tif") as raster:
        codes = raster.read(1)
    with rasterio.open(study / "crop_probabilities.tif") as raster:
        top = raster.read().max(axis=0)
    if codes.shape != (payload["height"], payload["width"]):
        raise ValueError("Study-area grid changed")
    scores = np.where(top >= 0, np.rint(np.clip(top, 0, 1) * 100), 255).astype("uint8")
    payload["codes"] = base64.b64encode(codes.tobytes()).decode()
    payload["score"] = base64.b64encode(scores.tobytes()).decode()
    template = template[:match.start(1)] + json.dumps(payload, ensure_ascii=False) + template[match.end(1):]
    template = template.replace("Target-informed fixed-window Random Forest trained on 1,125 European parcels. DTW selection used regional adaptation references.",
                                "Fixed-window Random Forest trained on 1,125 geographically balanced European parcels, randomly selected within sites.")
    (output / "paoay-study-area.html").write_text(template)
    summary = {}
    union = np.zeros(codes.shape, dtype=bool)
    figure, axis = plt.subplots(figsize=(8, 7), layout="constrained")
    for area in payload["areas"]:
        geometry = {"type": "MultiPolygon", "coordinates": area["polygons"]}
        mask = geometry_mask([geometry], out_shape=codes.shape, transform=Affine.identity(), invert=True)
        union |= mask
        summary[area["name"]] = {
            **{crop: int(((codes == code) & mask).sum()) for code, crop in enumerate(CROPS, 1)},
            "without_crop_label": int((mask & ~np.isin(codes, (1, 2, 3))).sum()),
        }
        for polygon in area["polygons"]:
            for ring in polygon:
                axis.plot(*np.asarray(ring).T, color="#253342", linewidth=.8)
        center = np.asarray(area["polygons"][0][0]).mean(axis=0)
        axis.annotate(area["name"], center, fontsize=8)
    axis.imshow(np.ma.masked_where(~union | (codes == 0), codes),
                cmap=ListedColormap(payload["colors"]), norm=BoundaryNorm(np.arange(-.5, 8), 8))
    y, x = np.nonzero(union)
    axis.set(xlim=(x.min() - 8, x.max() + 8), ylim=(y.max() + 8, y.min() - 8),
             title="Paoay reference outlines · NAMRIA Crops mask")
    axis.axis("off")
    axis.legend(handles=[Patch(color=payload["colors"][int(code)], label=label)
                         for code, label in payload["labels"].items()],
                loc="upper center", bbox_to_anchor=(.5, -.01), ncol=2,
                frameon=False, fontsize=8)
    figure.savefig(output / "reference-overlay.png", dpi=155)
    plt.close(figure)
    save(output / "seven_outlines.json", summary)


def paoay():
    models, _ = workflow._verify(handoff("freeze"), "models_stage")
    model = read(models.parent / "models.json")["fixed_matched"]["path"]
    previous = ROOT / "data/pipeline_workspace/paoay_application/namria_elum_2023"
    output = OUTPUT / "paoay"
    maps = {}
    for scope, old in (("whole_barangay", "4f1a81242ba7c8fe931d"),
                       ("professor_boundary", "73f1b11dda8d3128b9aa")):
        archived = read(previous / scope / old / "map_handoff.json")
        maps[scope] = str(whole_barangay.map_bundle(
            archived["sentinel_handoff"], archived["guidance_handoff"], model, output / scope,
            permit_shifted_fixed=True, namria_path=archived["namria_cropland"],
        ))
    paoay_artifacts(maps, previous, output)
    artifact = output / "maps.json"
    save(artifact, maps)
    return artifact


def bootstrap(members):
    ordered = sorted(members[0])
    for member in members[1:]:
        external_report.require_matched(members[0], member)
    rows = [members[0][key] for key in ordered]
    draws = external_report.parcel_draws(rows, 10_000, np.random.default_rng(42))
    actual = np.array([CROPS.index(row[1]) for row in rows])
    values = []
    for member in members:
        labels = np.array([CROPS.index(member[key][2]) for key in ordered])
        matrix = external_report.confusion(actual, labels)
        macro = external_report.metric_values(matrix)["macro_f1", ""]
        samples = external_report.metric_values(
            external_report.confusion(actual[draws], labels[draws]))["macro_f1", ""]
        values.append((macro, samples))
    def interval(point, samples):
        result = external_report.interval(point, samples)
        return {**result, "sd": float(samples.std(ddof=1))}
    return {"models": [interval(point, samples) for point, samples in values],
            "paired_against_first": [interval(point - values[0][0], samples - values[0][1])
                                     for point, samples in values[1:]]}


def packet():
    results = {stage: str(handoff(stage)) for stage in STAGES if stage != "packet"}
    for stage, scope in (("primary", "primary"), ("supplemental", None)):
        folder = handoff(stage).parent
        scopes = [folder / "predictions" / scope] if scope else sorted(
            path for path in (folder / "predictions").iterdir() if path.is_dir())
        windows = [{key: row for p in scopes for key, row in external_report.read_predictions(
            p / f"{window}_test_parcels.csv").items()} for window in comparisons.COHORTS]
        if scope:
            majority = read(folder / "reports/primary/majority_baseline.json")
            for i, window in enumerate(comparisons.COHORTS):
                label = majority[window]["training_majority_class"]
                baseline = {k: (row[0], row[1], label) for k, row in windows[i].items()}
                results[f"{window}_versus_majority"] = bootstrap([baseline, windows[i]])
        results[f"{stage}_bootstrap"] = bootstrap(windows)
        if scope:
            fixed, aligned = windows
            results["primary_agreement"] = {
                "parcels": len(fixed), "same_prediction": sum(row[2] == aligned[k][2] for k, row in fixed.items()),
                "either_correct": sum(row[1] == row[2] or row[1] == aligned[k][2] for k, row in fixed.items()),
            }
            assignments = read(handoff("select").parent / "parcel_selection.json")
            countries = {
                "Madagascar": lambda row: row["site_cell"].startswith("-20,"),
                "Senegal": lambda row: row["site_cell"].startswith(("13,", "15,")),
                "Kenya": lambda row: row["test_cohort"] == "jrc_kenya_field_campaign",
            }
            results["regional"] = {}
            for country, match in countries.items():
                metrics = []
                for predictions_by_id in windows:
                    counts = np.zeros((3, 3), dtype=int)
                    for key, (_, crop, predicted) in predictions_by_id.items():
                        if match(assignments[key]):
                            counts[CROPS.index(crop), CROPS.index(predicted)] += 1
                    metrics.append(counts.tolist())
                results["regional"][country] = metrics
    selected = read(handoff("select").parent / "parcel_selection.json")
    for window in comparisons.COHORTS:
        adaptations = read(handoff("adaptation").parent / f"{window}.json")
        populations = [{
            row["partition_group"]: (selected[row["partition_group"]]["test_cohort"],
                                     row["crop"], row["prediction"])
            for row in result["predictions"]
        } for result in adaptations.values()]
        results[f"{window}_adaptation_bootstrap"] = {
            "configurations": list(adaptations),
            **bootstrap(populations),
        }
    artifact = OUTPUT / "final_demo_inputs.json"
    save(artifact, results)
    return artifact


STAGES = {
    "select": select, "train": train, "freeze": freeze,
    "primary": lambda: score("primary"), "supplemental": lambda: score("supplemental"),
    "adaptation": lambda: window_output("adaptation", adaptation),
    "appendix": lambda: window_output("appendix", appendix),
    "paoay": paoay, "packet": packet,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    args = parser.parse_args()
    progress = OUTPUT / f"{args.stage}.json"
    if progress.exists():
        artifact = handoff(args.stage)
        if file_sha256(artifact) != read(progress)["sha256"]:
            raise ValueError(f"Saved stage artifact changed: {artifact}")
        print(f"Already complete: {artifact}")
        return
    artifact = STAGES[args.stage]()
    save(progress, {"artifact": str(artifact), "sha256": file_sha256(artifact)})
    print(artifact)


if __name__ == "__main__":
    main()

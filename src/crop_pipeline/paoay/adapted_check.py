"""Exploratory Paoay check of the JECAM-adapted forest on a common calendar stack."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rasterio
from sklearn.base import clone

from crop_pipeline.paoay import features, imagery, interactive_map, predictions, references, whole_barangay
from crop_pipeline.training import exploratory, model_comparisons, source_holdout
from crop_pipeline.windows import external


def _csv_rows(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def refit(adaptation_dir):
    """Rebuild the 3× fit and verify the held-out predictions before mapping."""
    folder = Path(adaptation_dir)
    meta = json.loads((folder / "jecam_adaptation.json").read_text())
    forest, recipe = predictions.load_classifier(meta["frozen_model"])
    columns = recipe["feature_columns"]
    development = json.loads(Path(meta["development_features"]).read_text())
    development_window = development["window_sha256"]
    train = [r for r in development["rows"]["aligned_matched"] if r["partition"] == "train"]
    del development
    test = json.loads(Path(meta["test_features"]).read_text())
    if test["window_sha256"] != development_window:
        raise ValueError("Development and JECAM features come from different snapshots")
    jecam = [r for r in test["rows"]["aligned_matched"] if r.get("test_cohort") == "jecam"]
    split = {r["partition_group"]: r["partition"] for r in _csv_rows(folder / "jecam_site_split.csv")}
    adapt = [r for r in jecam if split[r["partition_group"]] == "adaptation"]
    held = [r for r in jecam if split[r["partition_group"]] == "held_out"]
    groups = lambda rows: {r["partition_group"] for r in rows}
    if (len(groups(train)), len(groups(adapt)), len(groups(held))) != (472, 23, 88):
        raise ValueError("The development, adaptation, or held-out field count has changed")
    if (groups(train) & set(split) or groups(adapt) & groups(held)
            or {external.pixel_key(r)[2:] for r in train + adapt} & {external.pixel_key(r)[2:] for r in held}):
        raise ValueError("Training and JECAM holdout share a parcel or pixel location")
    fitting = train + adapt
    weights = exploratory.normalized_training_weights(fitting, model_comparisons.WEIGHTS)
    weights[len(train):] *= 3
    weights *= len(weights) / weights.sum()
    model = clone(forest).fit(exploratory.feature_matrix(fitting, columns),
                              [r["crop"] for r in fitting], sample_weight=weights)
    metrics, scored = source_holdout.parcel_metrics(model, held, columns)
    saved = _csv_rows(folder / "jecam_predictions_3x.csv")
    model_comparisons.require_shared_parcels(saved, scored)
    if ([r["prediction"] for r in saved] != [r["prediction"] for r in scored]
            or not np.isclose(metrics["macro_f1"], meta["metrics"]["3x"]["macro_f1"], atol=1e-12, rtol=0)):
        raise ValueError("Refit did not reproduce the saved 3× JECAM holdout result")
    return model, recipe, meta["frozen_model"], metrics["macro_f1"]


def run(base_map, adaptation_dir, output):
    """Compare crop scores on the same January–April inputs and farmland mask."""
    base_map, output = Path(base_map), Path(output)
    base = json.loads(base_map.read_text())
    for file, digest in base["files"].items():
        if references.checksum(base_map.parent / file) != digest:
            raise ValueError(f"Base map dependency changed: {file}")
    forest, recipe, model_manifest, jecam_f1 = refit(adaptation_dir)
    image = imagery.load_imagery_bundle(base["sentinel_handoff"])
    period = image["manifest"]["period"]
    if recipe.get("window_recipe", {}).get("type") != "aligned":
        raise ValueError("Expected the aligned-matched adaptation recipe")
    # Validate bands, grid, and cloud rules while recording the calendar proxy.
    proxy_recipe = {**recipe, "window_recipe": {
        "type": "fixed", "start_month": int(period["start"][5:7]),
    }}
    features.validate_imagery(proxy_recipe, image)
    grid = base["grid"]
    with rasterio.open(base_map.parent / "land_cover.tif") as src:
        cover = src.read(1)
        profile = src.profile
    with rasterio.open(base_map.parent / "crop_map.tif") as src:
        original = src.read(1)
    rasters = []
    for file in image["rasters"]:
        with rasterio.open(file) as src:
            rasters.append(src.read())
    cube = np.asarray(rasters)
    positions, matrix = [], []
    for row, col in zip(*np.nonzero(np.isin(original, [1, 2, 3, 4]))):
        feature, _ = features.pixel_row(cube, row, col, period, grid, recipe["feature_policy"])
        if feature is None:
            raise ValueError("A formerly scored pixel lacks complete aligned-model inputs")
        matrix.append([feature[name] for name in recipe["feature_columns"]])
        positions.append((row, col))
    if not positions or np.any(np.isin(original, [1, 2, 3, 4]) & (cover != 1)):
        raise ValueError("Expected a nonempty scored subset wholly inside the farmland mask")
    posterior = forest.predict_proba(np.asarray(matrix))
    posterior = posterior[:, [list(forest.classes_).index(c) for c in ("carrot", "cabbage", "potato")]]
    top = np.sort(posterior, axis=1)[:, -2:]
    accepted = (top[:, 1] >= .6) & (top[:, 1] - top[:, 0] >= .1)
    rows, cols = np.asarray(positions).T
    codes = original.copy()
    codes[rows, cols] = np.where(accepted, posterior.argmax(axis=1) + 1, 4)
    probabilities = np.full((3, *codes.shape), -9999, dtype="float32")
    probabilities[:, rows, cols] = posterior.T
    identity = {"mode": "exploratory_aligned_calendar_proxy", "base_map": references.checksum(base_map),
                "adaptation": references.checksum(Path(adaptation_dir) / "jecam_adaptation.json"),
                "weight": 3, "implementation": references.checksum(__file__)}
    folder = output / imagery._digest(identity)[:20]
    output.mkdir(parents=True, exist_ok=True)
    handoff = folder / "map_handoff.json"
    if not handoff.exists():
        with TemporaryDirectory(prefix=".adapted-", dir=output) as temp:
            stage = Path(temp) / folder.name
            stage.mkdir()
            for name, array in (("crop_map.tif", codes), ("land_cover.tif", cover)):
                with rasterio.open(stage / name, "w", **profile) as dst:
                    dst.write(array, 1)
            with rasterio.open(stage / "crop_probabilities.tif", "w",
                               **{**profile, "count": 3, "dtype": "float32", "nodata": -9999}) as dst:
                dst.write(probabilities)
                dst.descriptions = ("carrot", "cabbage", "potato")
            classes = {label: int((codes == key).sum()) for key, label in whole_barangay.PREDICTION_CODES.items()}
            whole_barangay.write_csv(stage / "areas.csv", [
                {"status": label, "pixels": count, "area_ha": count * .01} for label, count in classes.items()])
            references._json(stage / "map_handoff.json", {
                "identity": identity, "period": period, "grid": grid,
                "model_manifest": model_manifest, "base_map": str(base_map.resolve()),
                "adaptation_run": str(Path(adaptation_dir).resolve()), "jecam_holdout_macro_f1": jecam_f1,
                "regional_cropland": base.get("regional_cropland"),
                "summary": {"scored_farmland_pixels": len(positions), "classes": classes},
                "files": {path.name: references.checksum(path) for path in stage.iterdir()},
            })
            stage.rename(folder)
    reference = image["manifest"]["reference_handoff"]
    interactive_map.export(handoff, reference, folder / "paoay-adapted-study-area.html")
    return handoff

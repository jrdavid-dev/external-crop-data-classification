"""One per-parcel view of the frozen random-balanced demo for the revision analyses.

Everything here reads sealed demo artifacts. Nothing is refitted: the frozen
forests only score rows they already scored (or the European validation and
adaptation rows they were never trained on), and observation dates are used to
describe the evaluation, never to train or to choose windows.
"""

from collections import defaultdict
import csv
import json
from pathlib import Path
import sqlite3

import numpy as np

from crop_pipeline.training import external_report, model_comparisons, notebook_workflow as workflow
from crop_pipeline.training.source_holdout import CROPS

DEMO = Path("pipeline_outputs/random_balanced_demo")
REVISION = DEMO / "revision"
WINDOWS = model_comparisons.COHORTS
PARTITIONS = ("train", "validation", "adaptation", "held_out")
SCREENED_LABELS = Path("data/source_datasets/reference_audit_reports/cropharvest/labels/target_crop_labels_screened.csv")
KENYA = Path("data/source_datasets/jrc_kenya_field_campaign")
KENYA_LAYERS = {"Short_Rain2022": "kenya_shortrain2022", "Long_Rain2023": "kenya_longrain2023"}
KENYA_COHORT = "jrc_kenya_field_campaign"
MODEL_LABELS = {
    "direct": "Direct transfer (frozen European forest)",
    "adaptation_only": "Target-only (73 regional parcels)",
    "mixed_1x": "Joint European + regional, 1×",
}


def read(path):
    return workflow._read(path)


def handoff(root, stage):
    """Artifact path recorded by ``tools/run_random_balanced_demo.py`` for ``stage``."""
    return Path(read(Path(root) / DEMO / f"{stage}.json")["artifact"])


def selection(root):
    receipt, _ = workflow._verify(handoff(root, "select"), "selection")
    return receipt.parent, read(receipt.parent / "parcel_selection.json")


def feature_rows(root, partitions=PARTITIONS):
    """``{window: {partition: rows}}`` from the sealed selection snapshot."""
    folder, _ = selection(root)
    files = {"train": "features_development.json", "validation": "features_development.json",
             "adaptation": "features_adaptation.json", "held_out": "features_holdout.json"}
    result = {window: {} for window in WINDOWS}
    for name in sorted({files[p] for p in partitions}):
        data = read(folder / name)
        for window in WINDOWS:
            rows = data["rows"][window]
            if name == "features_development.json":
                for partition in ("train", "validation"):
                    if partition in partitions:
                        result[window][partition] = [r for r in rows if r["partition"] == partition]
            else:
                result[window]["adaptation" if "adaptation" in name else "held_out"] = rows
    return result


def frozen_models(root):
    """``{window: (classifier, feature columns, manifest path)}`` for the sealed frozen forests."""
    from crop_pipeline.paoay.predictions import load_classifier

    receipt, _ = workflow._verify(handoff(root, "freeze"), "models_stage")
    index = read(receipt.parent / "models.json")
    result = {}
    for window in WINDOWS:
        model, recipe = load_classifier(index[window]["path"])
        result[window] = (model, recipe["feature_columns"], Path(index[window]["path"]))
    return result


def country(parcel):
    if parcel.get("test_cohort") == KENYA_COHORT:
        return "Kenya"
    if parcel["partition"] in ("train", "validation"):
        return "Europe"
    cell = parcel["site_cell"]
    if cell.startswith("-20,"):
        return "Madagascar"
    if cell.startswith(("13,", "15,")):
        return "Senegal"
    raise ValueError(f"Unknown regional site cell {cell!r}")


def campaign(parcel):
    """Bootstrap campaign stratum, as used by the saved demo intervals."""
    return parcel.get("test_cohort") or "jecam"


def pixel_counts(rows):
    counts = defaultdict(int)
    for row in rows:
        counts[row["partition_group"]] += 1
    return dict(counts)


def parcel_lonlat(rows):
    """Mean usable-pixel location of each parcel in WGS84 ``(lat, lon)``."""
    from pyproj import Transformer

    by_crs = defaultdict(list)
    for row in rows:
        by_crs[row["source_crs"]].append(row)
    sums = defaultdict(lambda: np.zeros(3))
    for crs, members in by_crs.items():
        transformer = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        lon, lat = transformer.transform([float(r["x"]) for r in members], [float(r["y"]) for r in members])
        for row, a, b in zip(members, lat, lon, strict=True):
            sums[row["partition_group"]] += (a, b, 1)
    return {group: (float(s[0] / s[2]), float(s[1] / s[2])) for group, s in sums.items()}


def _kenya_record(root, group):
    season, layer, fid = group.split(":")
    stem = KENYA_LAYERS[season]
    if layer != f"{stem}_survey_polygons":
        raise ValueError(f"Unexpected Kenya layer in {group}")
    gpkg = next((Path(root) / KENYA / season).rglob(f"{stem}_polygons.gpkg"))
    return gpkg, layer, int(fid)


def reference_records(root, selected, partitions=("adaptation", "held_out")):
    """Observation date and area for regional parcels.

    CropHarvest dates come from ``collection_date``; January 1 annual placeholders are
    treated as undated. Kenya dates and areas come from the original survey polygons.
    """
    import geopandas

    screened = {}
    with (Path(root) / SCREENED_LABELS).open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            screened[row["uid"]] = row
    kenya_frames = {}
    result = {}
    for group, parcel in selected.items():
        if parcel["partition"] not in partitions:
            continue
        record = {"observation_date": None, "area_ha": None, "date_source": None}
        if parcel.get("test_cohort") == KENYA_COHORT:
            gpkg, layer, fid = _kenya_record(root, group)
            with sqlite3.connect(f"file:{gpkg}?mode=ro", uri=True) as connection:
                date, crop = connection.execute(
                    f'SELECT date_survey, croptype_mono FROM "{layer}" WHERE fid=?', (fid,)).fetchone()
            if crop != parcel["crop"]:
                raise ValueError(f"Kenya survey crop differs for {group}")
            if (gpkg, layer) not in kenya_frames:
                frame = geopandas.read_file(gpkg, layer=layer, fid_as_index=True)
                kenya_frames[gpkg, layer] = frame.to_crs(frame.estimate_utm_crs())
            record.update(observation_date=(date or "")[:10] or None, date_source="kenya_survey",
                          area_ha=float(kenya_frames[gpkg, layer].loc[fid].geometry.area / 1e4))
        else:
            label = screened.get(group.split("|")[-1])
            if label is not None:
                day = label["collection_date"][:10]
                record.update(observation_date=day if day and day[5:] != "01-01" else None,
                              date_source="cropharvest_collection_date",
                              area_ha=float(label["area_ha"]) if label["area_ha"] else None)
        result[group] = record
    return result


def window_coverage(rows, dates):
    """Whether a parcel's observation date lies in any of its retained windows [start, end)."""
    windows = defaultdict(set)
    for row in rows:
        windows[row["partition_group"]].add((row["window_start"], row["window_end"]))
    return {group: bool(dates.get(group) and any(a <= dates[group] < b for a, b in spans))
            for group, spans in windows.items()}


def _prediction_map(predictions, selected):
    return {row["partition_group"]: (campaign(selected[row["partition_group"]]), row["crop"], row["prediction"])
            for row in predictions}


def saved_predictions(root):
    """``{(window, model): {parcel: (campaign, crop, prediction)}}`` from sealed demo results.

    Holdout models: ``direct`` (Testing scores), every adaptation configuration, and the
    Experiment 3 variants. European validation predictions of the variants use the key
    ``validation:<variant>``.
    """
    _, selected = selection(root)
    primary, _ = workflow._verify(handoff(root, "primary"), "scores")
    result = {}
    for window in WINDOWS:
        result[window, "direct"] = external_report.read_predictions(
            primary.parent / "predictions/primary" / f"{window}_test_parcels.csv")
    for stage, receipt_stage in (("adaptation", "adaptation"), ("appendix", "appendix")):
        receipt, _ = workflow._verify(handoff(root, stage), receipt_stage)
        for window in WINDOWS:
            data = read(receipt.parent / f"{window}.json")
            if stage == "adaptation":
                for name, value in data.items():
                    result[window, name] = _prediction_map(value["predictions"], selected)
            else:
                for name, value in data["variants"].items():
                    result[window, name] = _prediction_map(value["holdout"]["predictions"], selected)
                    result[window, f"validation:{name}"] = _prediction_map(
                        value["validation"]["predictions"], selected)
    return result


def class_probabilities(model, rows, columns):
    """Pixel class probabilities in ``CROPS`` order."""
    from crop_pipeline.training import exploratory

    if not rows:
        return np.empty((0, len(CROPS)))
    raw = model.predict_proba(exploratory.feature_matrix(rows, columns))
    order = [list(model.classes_).index(crop) for crop in CROPS]
    return raw[:, order]


def parcel_probabilities(rows, probabilities):
    """Mean pixel probability per parcel, the demo's parcel decision rule."""
    sums, counts = {}, defaultdict(int)
    for row, values in zip(rows, probabilities, strict=True):
        group = row["partition_group"]
        sums[group] = sums.get(group, 0) + values
        counts[group] += 1
    return {group: sums[group] / counts[group] for group in sorted(sums)}


def decision(probabilities):
    return CROPS[int(np.argmax(probabilities))]


def parcel_table(selected, rows_by_window, references, predictions, partitions=("adaptation", "held_out")):
    """One row per regional parcel with location, dates, coverage, pixels and predictions."""
    locations = parcel_lonlat(rows_by_window[WINDOWS[0]])
    counts = {window: pixel_counts(rows) for window, rows in rows_by_window.items()}
    coverage = {window: window_coverage(rows, {g: r["observation_date"] for g, r in references.items()})
                for window, rows in rows_by_window.items()}
    table = []
    for group in sorted(g for g, p in selected.items() if p["partition"] in partitions):
        parcel = selected[group]
        lat, lon = locations[group]
        row = {"partition_group": group, "partition": parcel["partition"], "crop": parcel["crop"],
               "test_cohort": campaign(parcel), "source_dataset": parcel["source_dataset"],
               "country": country(parcel), "site_cell": parcel["site_cell"], "dtw_block": parcel.get("block"),
               "lat": lat, "lon": lon, **references.get(group, {})}
        for window in WINDOWS:
            row[f"usable_pixels:{window}"] = counts[window].get(group, 0)
            row[f"covered:{window}"] = coverage[window].get(group, False)
        for (window, model), values in sorted(predictions.items()):
            if group in values:
                row[f"prediction:{window}:{model}"] = values[group][2]
        table.append(row)
    return table


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save(path, data):
    from crop_pipeline.common import save_json

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_json(path, data)


def load_stage(root, stage):
    """Verify a sealed revision stage and return its folder."""
    receipt, metadata = workflow._verify(Path(root) / REVISION / stage / f"{stage}.json", stage)
    return receipt.parent, metadata


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

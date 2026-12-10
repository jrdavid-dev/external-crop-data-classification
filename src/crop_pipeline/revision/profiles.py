"""B5 / E2: crop NDVI curves, European training parcels versus Madagascar holdout parcels.

Each parcel's annual archive is read with ``annual_tif.audit_region``. A half-month bin
gets the median NDVI over the parcel's usable (matched feature) pixels that are valid in
that bin, and stays empty when the region fails the 80% coverage rule for that bin.
Archives are calendar years, so a Madagascar season crossing 1 January is cut at the
year boundary (see the notebook caveat).
"""

from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from crop_pipeline.revision import inputs
from crop_pipeline.training.source_holdout import CROPS

MINIMUM_FRACTION = 0.8
INDICES = {"NDVI": ("B8", "B4"), "NDRE": ("B8", "B5"), "NDMI": ("B8", "B11")}


def normalized_difference(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((a + b) != 0, (a - b) / (a + b), np.nan)


def region_index(source_inputs):
    """``{fragment_id: (source, region feature)}`` for sources with annual archives."""
    index = {}
    for source in source_inputs:
        if not source.get("annual_tif_index"):
            continue
        path = Path(source["field_folder"]) / "sampled_download_regions.geojson"
        for region in json.loads(path.read_text())["features"]:
            identifier = region["properties"]["fragment_id"]
            if identifier in source["annual_tif_index"]:
                index.setdefault(identifier, (source, region))
    return index


def parcel_bins(quality_rows, pixel_rows, usable, minimum_fraction=MINIMUM_FRACTION):
    """Per half-month: median index over usable valid pixels, None when the 80% rule fails."""
    status = {row["name"]: row for row in quality_rows}
    values = defaultdict(lambda: defaultdict(list))
    for row in pixel_rows:
        if row["valid"] and (round(row["x"], 3), round(row["y"], 3)) in usable:
            for name, (a, b) in INDICES.items():
                values[row["name"]][name].append(float(normalized_difference(row[a], row[b])))
    result = []
    for number, (name, quality) in enumerate(status.items(), 1):
        passed = quality["valid_fraction"] >= minimum_fraction
        entry = {"bin": number, "interval": name, "start": quality["start"], "passes_80pct": passed,
                 "usable_valid_pixels": len(values[name]["NDVI"]) if passed else 0}
        for index in INDICES:
            samples = values[name][index]
            entry[index] = float(np.median(samples)) if passed and samples else None
        result.append(entry)
    return result


def collect(root, rows_by_partition, selected, progress=print):
    """Parcel x half-month table for European train and Madagascar holdout parcels."""
    from crop_pipeline.imagery import annual_tif
    from crop_pipeline.revision.exclusions import preprocessing_folder

    sources = inputs.load_json(preprocessing_folder(root) / "source_inputs.json")
    index = region_index(sources)
    usable = defaultdict(set)
    meta = {}
    for partition, domain in (("train", "Europe"), ("held_out", "Madagascar")):
        for row in rows_by_partition[partition]:
            group = row["partition_group"]
            if domain == "Madagascar" and inputs.country(selected[group]) != "Madagascar":
                continue
            usable[row["region_id"]].add((round(float(row["x"]), 3), round(float(row["y"]), 3)))
            meta[row["region_id"]] = {"partition_group": group, "crop": row["crop"], "domain": domain}
    table, missing = [], []
    for number, (region_id, info) in enumerate(sorted(meta.items()), 1):
        if region_id not in index:
            missing.append(region_id)
            continue
        if number % 200 == 0:
            progress(f"{number}/{len(meta)} regions")
        source, region = index[region_id]
        quality_rows, pixel_rows = annual_tif.audit_region(source, region, MINIMUM_FRACTION)
        for entry in parcel_bins(quality_rows, pixel_rows, usable[region_id]):
            table.append({**info, "region_id": region_id, "year": int(source["year"]), **entry})
    return table, missing


def combine_regions(table):
    """A parcel with several regions: median over its regions' bin values."""
    grouped = defaultdict(list)
    for row in table:
        grouped[row["partition_group"], row["bin"]].append(row)
    result = []
    for (group, number), members in sorted(grouped.items()):
        first = members[0]
        entry = {key: first[key] for key in ("partition_group", "crop", "domain", "year", "bin", "interval", "start")}
        entry["regions"] = len(members)
        entry["usable_valid_pixels"] = sum(m["usable_valid_pixels"] for m in members)
        for index in INDICES:
            values = [m[index] for m in members if m[index] is not None]
            entry[index] = float(np.median(values)) if values else None
        result.append(entry)
    return result


def curve_summary(parcels, index="NDVI"):
    """Median and IQR per crop x domain x half-month, with contributing parcel counts."""
    grouped = defaultdict(list)
    for row in parcels:
        if row[index] is not None:
            grouped[row["crop"], row["domain"], row["bin"]].append(row[index])
    rows = []
    for (crop, domain, number), values in sorted(grouped.items()):
        q1, median, q3 = np.percentile(values, [25, 50, 75])
        rows.append({"index": index, "crop": crop, "domain": domain, "bin": number, "parcels": len(values),
                     "median": float(median), "q1": float(q1), "q3": float(q3)})
    return rows


def plot(summary, ticks, path_stem, index="NDVI"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"Europe": "#4C72B0", "Madagascar": "#C44E52"}
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    figure, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True, layout="constrained")
    for ax, crop in zip(axes, CROPS):
        ax.axvspan(8, 16, color="#999999", alpha=0.15, label="May–Aug (fixed window)")
        for domain, color in colors.items():
            rows = [r for r in summary if r["crop"] == crop and r["domain"] == domain and r["index"] == index]
            if not rows:
                continue
            x = np.array([r["bin"] for r in rows]) - 0.5
            ax.plot(x, [r["median"] for r in rows], color=color, label=f"{domain} median")
            ax.fill_between(x, [r["q1"] for r in rows], [r["q3"] for r in rows], color=color, alpha=0.2)
            for kind, marker, y in (("aligned_start", "|", -0.05), ("observation", "v", -0.12)):
                positions = ticks.get((crop, domain, kind), [])
                ax.plot(positions, [y] * len(positions), marker, color=color, alpha=0.5, ms=7, ls="")
        ax.set_xticks(np.arange(0, 24, 2), months)
        ax.set(xlim=(0, 24), ylim=(-0.18, 1), title=crop.capitalize(), xlabel="Calendar half-month")
    axes[0].set_ylabel(f"Parcel median {index}")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    figure.text(0.01, -0.04, "Ticks: | aligned window start, ▼ Madagascar observation date. Shaded band: IQR across parcels.",
                fontsize=8)
    for suffix in (".png", ".pdf"):
        figure.savefig(f"{path_stem}{suffix}", dpi=160, bbox_inches="tight")
    plt.close(figure)


def half_month_position(date):
    year, month, day = (int(part) for part in date[:10].split("-"))
    return (month - 1) * 2 + (0 if day <= 15 else 1) + (day - (1 if day <= 15 else 16)) / 15


def ticks_for(rows_by_partition, selected, references):
    ticks = defaultdict(list)
    seen = set()
    for partition, domain in (("train", "Europe"), ("held_out", "Madagascar")):
        for row in rows_by_partition[partition]:
            group = row["partition_group"]
            if domain == "Madagascar" and inputs.country(selected[group]) != "Madagascar":
                continue
            if (group, "aligned") not in seen:
                seen.add((group, "aligned"))
                ticks[row["crop"], domain, "aligned_start"].append(half_month_position(row["window_start"]))
            if domain == "Madagascar" and (group, "obs") not in seen:
                seen.add((group, "obs"))
                date = references.get(group, {}).get("observation_date")
                if date:
                    ticks[row["crop"], domain, "observation"].append(half_month_position(date))
    return ticks


def run(root, folder):
    _, selected = inputs.selection(root)
    rows = inputs.feature_rows(root, ("train", "held_out"))
    aligned = rows["aligned_matched"]
    table, missing = collect(root, rows["fixed_matched"], selected)
    if missing:
        raise ValueError(f"{len(missing)} regions have no annual archive, e.g. {missing[:3]}")
    parcels = combine_regions(table)
    summary = [row for index in INDICES for row in curve_summary(parcels, index)]
    references = inputs.reference_records(root, selected, ("held_out",))
    ticks = ticks_for(aligned, selected, references)
    inputs.write_csv(folder / "region_bins.csv", table)
    inputs.write_csv(folder / "parcel_bins.csv", parcels)
    inputs.write_csv(folder / "curves.csv", summary)
    inputs.save(folder / "ticks.json", {"|".join(key): value for key, value in ticks.items()})
    for index in INDICES:
        plot(summary, ticks, folder / f"e2_{index.lower()}_curves", index)
    years = sorted({(row["domain"], row["year"]) for row in parcels})
    return {"parcels": {domain: len({r["partition_group"] for r in parcels if r["domain"] == domain})
                        for domain in ("Europe", "Madagascar")}, "archive_years": years,
            "minimum_fraction": MINIMUM_FRACTION}


def load(root):
    import pandas as pd

    folder, metadata = inputs.load_stage(root, "profiles")
    return {"folder": folder, "metadata": metadata, "curves": pd.read_csv(folder / "curves.csv"),
            "parcels": pd.read_csv(folder / "parcel_bins.csv"),
            "ticks": {tuple(k.split("|")): v for k, v in inputs.load_json(folder / "ticks.json").items()}}

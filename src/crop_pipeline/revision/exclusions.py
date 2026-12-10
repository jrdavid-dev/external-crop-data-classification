"""B3 / E7 exclusion audit: regional parcels left after each preprocessing rule.

Counts are rebuilt per parcel from saved preprocessing artifacts. A step that the
saved artifacts cannot separate is reported as combined, and a count that cannot be
rebuilt is marked as such instead of being estimated.
"""

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sqlite3
import sys

from crop_pipeline.revision import inputs
from crop_pipeline.training.source_holdout import CROPS

LABELS = Path("data/source_datasets/cropharvest/labels.geojson")
YEAR_AUDIT = Path("data/source_datasets/reference_audit_reports/cropharvest/labels/observation_year_audit.csv")
BUFFER_COUNTS = Path("data/buffer_audit/parcel_pixel_counts.csv")
KENYA_REGISTRATION = Path("data/pipeline_workspace/collection_campaigns/kenya_cabbage_primary.json")
TARGET_ALIASES = {"potato": "potato", "potatoes": "potato", "carrot": "carrot", "carrots": "carrot",
                  "cabbage": "cabbage"}
KENYA_CROPS = {"cabbage": "cabbage", "carrot": "carrot", "potatoes": "potato", "potato": "potato"}
MINIMUM_YEAR = 2017


def _csv(path):
    csv.field_size_limit(sys.maxsize)
    with Path(path).open(newline="", encoding="utf-8") as stream:
        yield from csv.DictReader(stream)


def jecam_country(lat):
    return "Madagascar" if float(lat) < 0 else "Senegal"


def regional(group):
    return group.startswith(("cropharvest|jecam|", "Long_Rain", "Short_Rain"))


def uid(group):
    return group.split("|")[-1] if group.startswith("cropharvest|") else group


def preprocessing_folder(root):
    """The preprocessing run behind the sealed selection snapshot."""
    folder, _ = inputs.selection(root)
    quality = Path(inputs.read(folder / "features_holdout.json")["quality"])
    return quality.parent


def source_inventory(root):
    """Raw CropHarvest JECAM and Kenya survey labels for the three crops."""
    raw = {}
    data = inputs.load_json(Path(root) / LABELS)
    for feature in data["features"]:
        props = feature["properties"]
        crop = TARGET_ALIASES.get((props.get("label") or "").strip().casefold())
        if props.get("dataset") != "jecam" or crop is None or props.get("is_crop") != 1:
            continue
        raw[f"jecam:{props['index']}"] = {"crop": crop, "country": jecam_country(props["lat"]),
                                         "source": "cropharvest_jecam",
                                         "geometry": (feature.get("geometry") or {}).get("type")}
    for season, stem in inputs.KENYA_LAYERS.items():
        gpkg = next((Path(root) / inputs.KENYA / season).rglob(f"{stem}_polygons.gpkg"))
        layer = f"{stem}_survey_polygons"
        with sqlite3.connect(f"file:{gpkg}?mode=ro", uri=True) as connection:
            for fid, crop in connection.execute(f'SELECT fid, lower(croptype_mono) FROM "{layer}"'):
                if crop in KENYA_CROPS:
                    raw[f"{season}:{layer}:{fid}"] = {"crop": KENYA_CROPS[crop], "country": "Kenya",
                                                    "source": "jrc_kenya_field_campaign", "geometry": "Polygon"}
    return raw


def parcel_flags(root, selected):
    """One record per raw regional label with a boolean per rule."""
    raw = source_inventory(root)
    years = {row["uid"]: row for row in _csv(Path(root) / YEAR_AUDIT) if row["uid"].startswith("jecam:")}
    screened = {row["uid"]: row for row in _csv(Path(root) / inputs.SCREENED_LABELS) if row["dataset"] == "jecam"}
    buffered = {row["uid"]: int(row["pixels_2.5m"]) for row in _csv(Path(root) / BUFFER_COUNTS)
                if row["dataset"] == "jecam" and row["status"] == "ok"}
    kenya = set(inputs.load_json(Path(root) / KENYA_REGISTRATION)["parcel_groups"])
    folder = preprocessing_folder(root)
    entered = {uid(row["partition_group"]) for row in _csv(folder / "quality/composite_quality.csv")
               if regional(row["partition_group"]) and int(row["selected_pixels"] or 0) > 0}
    # Test parcels keep every accepted green-up window in estimated_windows.csv (their
    # ``decision`` column is blank because test windows are never reviewed by hand).
    greenup = {uid(row["partition_group"]) for row in _csv(folder / "seasons/estimated_windows.csv")
               if regional(row["partition_group"])}
    fixed = defaultdict(int)
    for row in _csv(folder / "fixed_losses.csv"):
        if regional(row["partition_group"]):
            fixed[uid(row["partition_group"])] += int(row["accepted_pixels"])
    matched = defaultdict(int)
    for row in inputs.read(folder / "features_test.json")["rows"]["fixed_matched"]:
        if regional(row["partition_group"]):
            matched[uid(row["partition_group"])] += 1
    chosen = {uid(group): parcel["partition"] for group, parcel in selected.items()
              if parcel["partition"] in ("adaptation", "held_out")}
    records = []
    for key, item in sorted(raw.items()):
        jecam = item["source"] == "cropharvest_jecam"
        year = years.get(key)
        label = screened.get(key)
        record = {"uid": key, **{k: item[k] for k in ("crop", "country", "source")},
                  "year_in_range": (year is not None and year["observation_year"] != ""
                                    and int(year["observation_year"]) >= MINIMUM_YEAR) if jecam else None,
                  "in_screened_table": label is not None if jecam else None,
                  "dup_in_source": label["dup_in_source"] == "True" if label else None,
                  "dup_across_sources": label["dup_across_sources"] == "True" if label else None,
                  "reliable": label["reliable"] == "True" if label else None,
                  "pixels_2_5m_buffer": buffered.get(key) if jecam else None,
                  "kenya_primary_registration": key in kenya if not jecam else None,
                  "entered_imagery": key in entered, "greenup_window": key in greenup,
                  "fixed_80pct_pixels": fixed.get(key, 0), "matched_pixels": matched.get(key, 0),
                  "selected_partition": chosen.get(key, "")}
        records.append(record)
    missing = set(chosen) - set(raw)
    if missing:
        raise ValueError(f"Selected parcels absent from the raw inventory: {sorted(missing)[:3]}")
    return records


STEPS = (
    ("raw source labels", lambda r: True),
    ("screened: year resolved ≥ 2017, polygon, reliable (JECAM) / primary registration (Kenya)",
     lambda r: (r["in_screened_table"] and r["reliable"]) if r["source"] == "cropharvest_jecam"
     else r["kenya_primary_registration"]),
    ("≥ 1 interior pixel at the 2.5 m inward buffer, entered imagery collection",
     lambda r: r["entered_imagery"]),
    ("green-up window found (aligned timing accepted)", lambda r: r["greenup_window"]),
    ("fixed May–Aug window passes the 80% rule", lambda r: r["fixed_80pct_pixels"] > 0),
    ("aligned window passes the 80% rule and pixel locations match", lambda r: r["matched_pixels"] > 0),
    ("selected (73 adaptation + 170 holdout)", lambda r: r["selected_partition"] != ""),
)


def funnel(records):
    rows, alive = [], list(records)
    for step, rule in STEPS:
        alive = [r for r in alive if rule(r)]
        counts = Counter((r["country"], r["source"], r["crop"]) for r in alive)
        for (country, source, crop), n in sorted(counts.items()):
            rows.append({"step": step, "country": country, "source": source, "crop": crop, "parcels": n})
        rows.append({"step": step, "country": "all", "source": "all", "crop": "all", "parcels": len(alive)})
    return rows


def run(root, folder):
    _, selected = inputs.selection(root)
    records = parcel_flags(root, selected)
    rows = funnel(records)
    final = Counter(r["selected_partition"] for r in records if r["selected_partition"])
    if final != Counter({"held_out": 170, "adaptation": 73}):
        raise ValueError(f"Funnel ends at {dict(final)}, expected 73 + 170")
    survivors = [r for r in records if r["selected_partition"]]
    if any(not rule(r) for r in survivors for _, rule in STEPS):
        raise ValueError("A selected parcel fails an earlier rule; the funnel order is inconsistent")
    jecam = [r for r in records if r["source"] == "cropharvest_jecam"]
    notes = {
        "buffers": {
            "cropharvest_jecam": "2.5 m inward (test_cohort.JECAM_INWARD_BUFFER_METRES)",
            "jrc_kenya_field_campaign": "2.5 m inward (kenya_cabbage_primary.json)",
            "european_development": ("10 m inward is the collection code default (sources.adaptive); "
                                     "the per-source value is not recorded in the saved preprocessing "
                                     "inputs, so it is not verified here"),
            "buffer_audit_source": str(BUFFER_COUNTS),
            "jecam_labels_with_zero_pixels_at_2_5m": sum(r["pixels_2_5m_buffer"] == 0 for r in jecam),
            "jecam_entered_imagery_with_zero_audit_pixels": sum(
                r["entered_imagery"] and r["pixels_2_5m_buffer"] == 0 for r in jecam),
        },
        "duplicates": {
            "jecam_dup_in_source": sum(bool(r["dup_in_source"]) for r in jecam),
            "jecam_dup_across_sources": sum(bool(r["dup_across_sources"]) for r in jecam),
            "jecam_not_reliable": sum(r["reliable"] is False for r in jecam),
            "jecam_dropped_before_screening_table": sum(not r["in_screened_table"] for r in jecam),
            "jecam_year_before_2017_or_unresolved": sum(not r["year_in_range"] for r in jecam),
        },
        "matched_pixel_locations": {
            "holdout_pixels": sum(r["matched_pixels"] for r in survivors if r["selected_partition"] == "held_out"),
            "adaptation_pixels": sum(r["matched_pixels"] for r in survivors if r["selected_partition"] == "adaptation"),
        },
        "not_rebuilt": [
            "Aligned-window 80% rule and pixel matching are one step: the saved windows "
            "(windows.json) hold matched pixel windows only, so aligned completeness before "
            "matching cannot be counted per parcel.",
            "Kenya before the pinned nine-parcel registration: the full-year Kenya candidate "
            "screening is not rebuilt; only raw survey counts and the registration are shown.",
            "The step 'entered imagery' depends on the collection campaign's sampling; parcels "
            "never requested are counted as excluded at that step, not by a quality rule.",
        ],
        "quota_note": "The last step is the locked DTW adaptation split and holdout quotas "
                      "(70 carrot, 30 cabbage, 70 potato held out), not a quality rule.",
    }
    inputs.write_csv(folder / "parcel_flags.csv", records)
    inputs.write_csv(folder / "funnel.csv", rows)
    inputs.save(folder / "notes.json", notes)
    return {"preprocessing_run": str(preprocessing_folder(root))}


def load(root):
    import pandas as pd

    folder, metadata = inputs.load_stage(root, "exclusions")
    return {"folder": folder, "metadata": metadata, "funnel": pd.read_csv(folder / "funnel.csv"),
            "flags": pd.read_csv(folder / "parcel_flags.csv"), "notes": inputs.load_json(folder / "notes.json")}

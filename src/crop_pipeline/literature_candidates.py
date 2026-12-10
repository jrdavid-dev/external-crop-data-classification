"""Sentinel-2 availability and matched-window checks for audited literature sites."""

import json
from collections import Counter
from pathlib import Path
from tempfile import mkdtemp

from shapely.geometry import Point, shape

from crop_pipeline.cabbage_test_check import development_footprints, discover
from crop_pipeline.common import interval_bins, save_json
from crop_pipeline.preprocessing_workflow import collection_signature
from crop_pipeline.sources import annual, pilot_sources, test_cohort
from crop_pipeline.sources.timing_report import apply_demo_timing
from crop_pipeline.windows import external, seasons
from crop_pipeline.windows.workflow import WindowAnalysis

SOURCE = "literature_candidates"


def inventory():
    """Return scoped anchors in latitude/longitude order with documented campaign years."""
    rows = []

    def add(site, crop, years, start, end, points, exact=False):
        for suffix, lat, lon in points:
            rows.append(dict(candidate_id=f"{site}-{suffix}", site=site, crop=crop,
                             years=years, start=start, end=end, latitude=lat,
                             longitude=lon, exact_sampling_point=exact))

    add("kazaure", "cabbage", (2020, 2021), "2020-12-01", "2021-04-01", [
        ("gada-a", 12.583733, 8.460783), ("gada-b", 12.583633, 8.460367),
        ("gada-c", 12.583583, 8.460100), ("wawan-a", 12.630650, 8.370000),
        ("wawan-b", 12.630483, 8.371433), ("wawan-c", 12.630183, 8.370150),
        ("dambo-a", 12.653650, 8.374200), ("dambo-b", 12.653533, 8.374150),
        ("dambo-c", 12.653433, 8.374267),
    ], exact=True)
    add("mubuku", "cabbage", (2024,), "2024-08-01", "2024-09-01",
        [("map", .197, 30.148)])
    add("dschang-2018-2019", "cabbage", (2018, 2019), "2018-12-01", "2019-07-01",
        [("university", 5.4436, 10.0691), ("irad", 5.4452, 10.0633)])
    add("dschang-2022", "cabbage", (2022,), "2022-08-01", "2023-01-01",
        [("town-reference", 5.443617, 10.069733)])
    add("eden-ii", "cabbage", (2023,), "2023-07-12", "2023-07-13",
        [("farm", 11.817422, -.378557)])
    for crop, points in (
        ("cabbage", [("akum", 5.850278, 10.164556), ("mbei", 5.815972, 10.153667),
                     ("matazem", 5.772944, 10.153389), ("moforbe", 5.780639, 10.156306)]),
        ("carrot", [("akum", 5.851972, 10.165389), ("mbei", 5.820694, 10.151583),
                    ("matazem", 5.774500, 10.143000), ("moforbe", 5.780278, 10.157472)]),
    ):
        add("santa", crop, (), None, None, [(f"{name}-{crop}", lat, lon)
                                           for name, lat, lon in points], exact=True)
    for crop in ("cabbage", "carrot", "potato"):
        add("niayes", crop, (2022, 2023), None, None, [(crop, None, None)])
    for district, points in (
        ("ne", [(26.013, 28.170, 21, 27), (28.718, 31.533, 21, 27), (26.013, 32.100, 21, 27)]),
        ("central", [(26.013, 44.709, 22, 26), (34.965, 5.266, 22, 27), (6.628, 43.079, 23, 26)]),
        ("se", [(36.864, 58.149, 24, 25), (36.500, 58.293, 24, 25), (36.256, 58.574, 24, 25)]),
    ):
        add("botswana", "cabbage", (), None, None, [
            (f"{district}-{i}", -(lat_deg + lat / 60), lon_deg + lon / 60)
            for i, (lat, lon, lat_deg, lon_deg) in enumerate(points, 1)
        ])
    return rows


def scene_inventory(ee):
    """Count intersecting catalog granules in the evidence period and each fixed bin."""
    collection = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
    results = []
    for row in inventory():
        results.append(result := dict(row))
        if not row["start"] or row["longitude"] is None:
            result["status"] = "missing_date_or_location"
            continue
        longitude, latitude = row["longitude"], row["latitude"]
        scene_set = collection.filterBounds(ee.Geometry.Point([longitude, latitude]))
        spans = [(row["start"], row["end"])]
        offset = 2 * (external.FIXED_START_MONTH - 1)
        spans.extend((bin_["start"], bin_["end"]) for year in row["years"]
                     for bin_ in interval_bins(year)[offset:offset + 8])
        values = ee.List([scene_set.filterDate(start, end).size() for start, end in spans]).getInfo()
        result.update(status="checked", evidence_period_granules=values[0],
                      fixed_bins_occupied={str(year): sum(n > 0 for n in values[1+i*8:9+i*8])
                                           for i, year in enumerate(row["years"])})
    return results


def reviewed_features(document):
    """Normalize reviewed WGS84 parcel outlines and reject duplicate field claims."""
    catalog = {r["candidate_id"]: r for r in inventory()}
    if document.get("type") != "FeatureCollection":
        raise ValueError("Provide a WGS84 GeoJSON FeatureCollection.")
    features = []
    for feature in document["features"]:
        p = feature["properties"]
        entry = catalog.get(p.get("candidate_id"))
        if entry is None:
            raise ValueError(f"Unknown audit candidate {p.get('candidate_id')!r}")
        parcel = p.get("parcel_id")
        year = p.get("year")
        if (not isinstance(parcel, str) or not parcel.strip() or type(year) is not int
                or not str(p.get("evidence") or "").strip()):
            raise ValueError("Each parcel requires parcel_id, integer year and crop/date/boundary evidence.")
        if (entry["years"] and year not in entry["years"]
                or year < 2017 or entry["site"] == "santa" and year > 2020
                or entry["site"] == "botswana" and year > 2018):
            raise ValueError(f"Observation year outside the supported evidence for {parcel}")
        geom = shape(feature["geometry"])
        if geom.geom_type not in {"Polygon", "MultiPolygon"} or geom.is_empty or not geom.is_valid:
            raise ValueError(f"Expected a valid field outline for {parcel}")
        x, y = geom.representative_point().coords[0]
        if not (-180 <= geom.bounds[0] <= geom.bounds[2] <= 180
                and -80 <= geom.bounds[1] <= geom.bounds[3] <= 84):
            raise ValueError(f"Expected WGS84 longitude/latitude for {parcel}")
        if entry["exact_sampling_point"] and not geom.covers(Point(entry["longitude"], entry["latitude"])):
            raise ValueError(f"Outline must cover the linked GPS point for {parcel}")
        group = f"{SOURCE}:{parcel.strip()}"
        for previous in features:
            if (group == previous["properties"]["partition_group"]
                    or geom.intersection(shape(previous["geometry"])).area > 0):
                raise ValueError(f"Repeated or overlapping field {parcel}. Supply one outline and year per field.")
        zone = min(60, int((x + 180) // 6) + 1)
        features.append({**feature, "properties": {
            **p, "crop": entry["crop"], "partition": "test", "test_cohort": SOURCE,
            "source_dataset": SOURCE, "year": year,
            "source_crs": f"EPSG:{(32600 if y >= 0 else 32700) + zone}",
            "partition_group": group, "fragment_id": group,
        }})
    return features


def matched_counts(windows):
    """Count the same finite, qualified pixel identities in both recipes."""
    fixed = {external.pixel_key(r) for r in windows["fixed"]}
    aligned = {external.pixel_key(r) for r in windows["aligned"]}
    return Counter(key[0] for key in external.capped_keys(fixed & aligned))


def check_parcels(features, output, report, project, *, collect=False):
    """Screen reviewed outlines, collect in isolation and report matched coverage."""
    snapshot = collection_signature(report)
    occupied, _ = development_footprints(report)
    cohorts = discover(report)
    if not any(c["cohort"] == "jecam" and c["sources"] for c in cohorts):
        raise FileNotFoundError("Existing JECAM footprints are needed for independence screening.")
    for cohort in cohorts:
        occupied.extend(test_cohort.source_footprints(cohort["sources"]))
    eligible, excluded = test_cohort.exclude_overlap(features, occupied)
    outcomes = [{"candidate_id": f["properties"]["candidate_id"],
                 "parcel_id": f["properties"]["parcel_id"],
                 "parcel_group": f["properties"]["partition_group"],
                 "year": f["properties"]["year"], "crop": f["properties"]["crop"],
                 "matched_pixels": None,
                 "status": "overlap_excluded" if f["properties"]["partition_group"] in excluded
                 else "awaiting_imagery"} for f in features]
    if not eligible:
        return outcomes
    try:
        plan = annual.prepare_source(SOURCE, eligible, output / "archive",
                                     {"study_inventory": SOURCE, "scope": "isolated diagnostic"})
    except ValueError as error:
        if str(error) != f"No eligible interior cells remain for {SOURCE}":
            raise
        plan = {"exclusions": [{"partition_group": f["properties"]["partition_group"]}
                               for f in eligible]}
    empty = {item["partition_group"] for item in plan["exclusions"]}
    for row in outcomes:
        if row["parcel_group"] in empty:
            row.update(status="no_interior_pixels", matched_pixels=0)
    if "years" not in plan:
        return outcomes
    private_report = Path(plan["run_folder"]) / "diagnostic" / "reports"
    result = annual.collect_source(plan, private_report, project, enabled=collect)
    if result["status"] == "disabled":
        registry = annual.registry_path(private_report, SOURCE)
        if not registry.is_file():
            return outcomes
    elif result["status"] != "completed":
        return outcomes
    else:
        registry = Path(result["registry"])
    bundle = json.loads(registry.read_text())
    if bundle["revision"] != plan["revision"]:
        return outcomes
    for record in bundle["handoffs"]:
        if seasons.file_sha256(record["path"]) != record["sha256"]:
            raise ValueError(f"Candidate imagery handoff changed: {record['path']}")
    sources = pilot_sources.load_sources([record["path"] for record in bundle["handoffs"]])
    run = Path(mkdtemp(prefix="matched_", dir=output))
    analysis = WindowAnalysis(sources, [], run, private_report, annual.COLLECTION_NAME)
    analysis.audit()
    for region in analysis.regions:
        region["properties"].update(partition="test", test_cohort=SOURCE)
    quality = run / "quality.json"
    save_json(quality, {
        "regions": analysis.regions, "sources": sources, "quality_rows": analysis.quality_rows,
        "composite_rows": analysis.composite_rows,
        "pixel_paths": {key: str(path) for key, path in analysis.pixel_rows.paths.items()},
        "supplemental_batches": {SOURCE: []},
    })
    windows = apply_demo_timing(external.select(quality, private_report), private_report)
    counts = matched_counts(json.loads(windows.read_text()))
    audited = {r["properties"]["partition_group"] for r in analysis.regions}
    for row in outcomes:
        group = row["parcel_group"]
        if group not in excluded:
            row["matched_pixels"] = counts[group]
            row["status"] = ("no_interior_pixels" if group not in audited else
                             "matched" if counts[group] else "no_matched_pixels")
    if snapshot != collection_signature(report):
        raise RuntimeError("Collection changed during overlap screening. Rerun the diagnostic.")
    save_json(run / "parcel_outcomes.json", outcomes)
    return outcomes

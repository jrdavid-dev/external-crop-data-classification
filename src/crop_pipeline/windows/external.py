"""Local quality, window and feature handoffs for the external experiment."""

from collections import Counter
from contextlib import ExitStack
from datetime import date
import json
from pathlib import Path
from sys import intern
from tempfile import mkdtemp
from math import floor

from shapely.geometry import shape

from crop_pipeline.common import save_json
from crop_pipeline.sources import adaptive, sampling, test_cohort
from crop_pipeline.windows import annual_archive, json_rows, seasons
from crop_pipeline.windows.workflow import WindowAnalysis

FIXED_START_MONTH = 5
DEVELOPMENT = "development"
SPLIT_POLICY = "matched_first"
SPLIT_FILENAME = "development_split.json"


def snapshot(report_folder):
    development = [s for s in test_cohort.completed_sources(report_folder)
                   if test_cohort.source_role(s["source_name"]) in test_cohort.DEVELOPMENT]
    if not test_cohort.REQUIRED_DEVELOPMENT.issubset(
        test_cohort.source_role(s["source_name"]) for s in development
    ):
        raise ValueError("Complete Sen4AgriNet and FranceCrops imagery batches first")
    try:
        test = test_cohort.completed_sources(report_folder, test_cohort.TEST_POLICY)
    except FileNotFoundError as error:
        raise FileNotFoundError("Import a completed Notebook 04 JECAM bundle or finish Notebook 04 locally") from error
    if {test_cohort.source_role(s["source_name"]) for s in test} != {test_cohort.TEST}:
        raise ValueError("Complete the dedicated CropHarvest JECAM collection first")
    eurocrops = [s for s in development if test_cohort.source_role(s["source_name"]) == "eurocrops"]
    if eurocrops:
        other = [s for s in development if s not in eurocrops]
        _, collision = test_cohort.exclude_overlap(
            test_cohort.source_footprints(eurocrops), test_cohort.source_footprints(other)
        )
        if collision:
            raise ValueError(f"{len(collision)} EuroCrops parcels overlap existing development parcels")
    _, overlaps = test_cohort.exclude_overlap(
        test_cohort.source_footprints(test), test_cohort.source_footprints(development)
    )
    return development + test, overlaps


def reference_profile(regions, quality_rows):
    """Count distinct parcels and summarize the bin evidence available per cohort."""
    profiles = {}
    by_region = {}
    for region in regions:
        p = region["properties"]
        key = p["source_dataset"], p["source_year"], p["crop"], p["partition"]
        profile = profiles.setdefault(key, {
            "groups": set(), "sampled_pixels": 0, "available_bins": 0,
            "quality_pass_bins": 0, "clear_pixel_dates": 0,
        })
        profile["groups"].add(p["partition_group"])
        profile["sampled_pixels"] += p["selected_pixels"]
        by_region[p["fragment_id"]] = profile
    for row in quality_rows:
        profile = by_region.get(row["region_id"])
        if profile is None:
            continue
        profile["available_bins"] += bool(row.get("image_path"))
        profile["quality_pass_bins"] += row["status"] == "quality_pass"
        profile["clear_pixel_dates"] += row.get("clear_pixel_dates", 0)
    return [
        {"source": source, "year": year, "crop": crop, "partition": partition,
         "parcels": len(profile["groups"]),
         **{k: v for k, v in profile.items() if k != "groups"}}
        for (source, year, crop, partition), profile in sorted(profiles.items())
    ]


def supplemental_inputs(report_folder, primary_sources):
    from crop_pipeline.cabbage_test_check import discover

    sources = []
    occupied = [
        item for source in primary_sources
        for item in test_cohort.source_footprints([source])
        if item["properties"]["partition_group"] not in source.get("excluded_test_groups", ())
    ]
    occupied_groups = {item["properties"]["partition_group"] for item in occupied}
    exclusions = {}
    supplemental_batches = {}
    jecam_campaigns = {adaptive.policy_key(policy) for policy in (
        test_cohort.TEST_POLICY, test_cohort.LEGACY_TEST_POLICY)}
    for cohort in discover(report_folder):
        name = cohort["cohort"]
        if name == "jecam" or cohort.get("campaign") in jecam_campaigns:
            continue
        supplemental_batches[name] = cohort["batches"]
        eligible, exclusions[name] = test_cohort.exclude_overlap(
            test_cohort.source_footprints(cohort["sources"]), occupied)
        exclusions[name].update(item["properties"]["partition_group"] for item in eligible
                                if item["properties"]["partition_group"] in occupied_groups)
        eligible = [item for item in eligible
                    if item["properties"]["partition_group"] not in exclusions[name]]
        occupied.extend(eligible)
        occupied_groups.update(item["properties"]["partition_group"] for item in eligible)
        print(f"{name}: {len(eligible)} test footprints, {len(exclusions[name])} overlap exclusions")
        sources.extend({**source, "test_cohort": name,
                        "excluded_test_groups": sorted(exclusions[name])}
                       for source in cohort["sources"])
    return sources, exclusions, supplemental_batches


def audit(report_folder, output_root):
    sources, overlaps = snapshot(report_folder)
    kenya = test_cohort.kenya_cabbage_sources(report_folder)
    occupied = list(test_cohort.source_footprints(sources)) if kenya else []
    kenya_eligible, kenya_excluded = test_cohort.exclude_overlap(
        test_cohort.source_footprints(kenya), occupied)
    occupied_groups = {item["properties"]["partition_group"] for item in occupied}
    kenya_excluded.update(item["properties"]["partition_group"] for item in kenya_eligible
                          if item["properties"]["partition_group"] in occupied_groups)
    kenya = [{**source, "excluded_test_groups": sorted(kenya_excluded)} for source in kenya]
    supplements, exclusions, supplemental_batches = supplemental_inputs(report_folder, sources + kenya)
    if kenya:
        exclusions[test_cohort.KENYA_CABBAGE] = kenya_excluded
    sources = sources + kenya + supplements
    exclusions["jecam"] = overlaps
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix="external_", dir=root))
    analysis = WindowAnalysis(sources, [], run, report_folder, adaptive.COLLECTION_NAME)
    analysis.audit()
    assignment = adaptive.assignments(report_folder)
    regions = []
    for region in analysis.regions:
        p = region["properties"]
        group = p["partition_group"]
        source = test_cohort.source_role(p["source_dataset"])
        cohort = p.get("test_cohort") or ("jecam" if source == test_cohort.TEST else None)
        is_test = cohort is not None
        partition = "test" if is_test else DEVELOPMENT
        if group not in exclusions.get(cohort, ()) and (is_test or assignment[group] in {"train", "validation"}):
            metadata = {"test_cohort": cohort} if is_test else {}
            regions.append({**region, "properties": {**p, **metadata,
                            "partition": partition, "source_dataset": source}})
    eligible_ids = {region["properties"]["fragment_id"] for region in regions}
    quality_rows = [row for row in analysis.quality_rows if row["region_id"] in eligible_ids]
    seasons.write_records(run / "reference_profile.csv", reference_profile(regions, quality_rows))
    overlap_report = run / "jecam_overlap.json"
    save_json(overlap_report, {"excluded_parcels": sorted(overlaps)})
    save_json(run / "test_overlap_exclusions.json",
              {name: sorted(groups) for name, groups in exclusions.items()})
    print(f"Excluded {len(overlaps)} overlapping JECAM parcels. Report: {overlap_report}")
    handoff = run / "quality.json"
    save_json(handoff, {
        "regions": regions, "quality_rows": quality_rows,
        "composite_rows": [row for row in analysis.composite_rows if row["region_id"] in eligible_ids],
        "pixel_paths": {key: str(path) for key, path in analysis.pixel_rows.paths.items() if key in eligible_ids},
        "development_split_policy": SPLIT_POLICY,
        "sources": sources, "overlap_exclusions": sorted(overlaps),
        "supplemental_batches": supplemental_batches,
        "mask_loss": {
            "intervals_with_pre_mask_counts": sum(row.get("pre_mask_count") is not None for row in quality_rows),
            "intervals_without_pre_mask_counts": sum(row.get("pre_mask_count") is None for row in quality_rows),
            "note": "legacy archives without pre-mask counts report loss as unavailable, not zero",
        },
    })
    return handoff


def fixed_windows(regions):
    for region in regions:
        p = region["properties"]
        year = int(p["source_year"])
        start = date(year, FIXED_START_MONTH, 1)
        yield {
            **p, "field_id": p["partition_group"], "region_id": p["fragment_id"], "season_key": p["fragment_id"] + "|fixed",
            "window_start": start.isoformat(),
            "window_end": seasons.add_calendar_months(start, 4).isoformat(),
            "window_status": "fixed_calendar", "label_status": "reported",
        }


def select(quality_handoff, report_folder, *, summarize=None, final_timing=False, output=None):
    quality_handoff = Path(quality_handoff)
    saved = json.loads(quality_handoff.read_text())
    run = Path(output) if output is not None else quality_handoff.parent
    analysis = WindowAnalysis(saved["sources"], [], run, report_folder, adaptive.COLLECTION_NAME)
    analysis.regions = saved["regions"]
    ids = {r["properties"]["fragment_id"] for r in analysis.regions}
    analysis.quality_rows = saved["quality_rows"]
    analysis.pixel_rows = annual_archive.PixelPartitions(saved["pixel_paths"])
    analysis.timeline_folder = quality_handoff.parent / "timelines"
    analysis.composite_rows = [r for r in saved["composite_rows"] if r["region_id"] in ids]
    analysis.example_regions = ids.intersection(
        next(row["region_id"] for row in analysis.composite_rows if row["crop"] == crop)
        for crop in {row["crop"] for row in analysis.composite_rows}
    )
    observed_path = analysis.timeline_folder / "observed_timelines.json"
    if not final_timing and observed_path.is_file():
        observed = json.loads(observed_path.read_text())
        save_json(observed_path, [row for row in observed if row["region_id"] in ids])
    analysis.select(candidates_only=True, final_timing=final_timing, timing_only=final_timing, excluded_sensitivity_groups={
        r["properties"]["partition_group"] for r in analysis.regions
        if r["properties"]["partition"] == "test"
    })
    metadata = {"quality": str(quality_handoff),
               "test_cohorts": ["jecam", *saved.get("supplemental_batches", {}),
                                *([test_cohort.KENYA_CABBAGE] if any(
                                    source.get("test_cohort") == test_cohort.KENYA_CABBAGE
                                    for source in saved["sources"]) else [])],
               "fixed_start_month": FIXED_START_MONTH, "matched_only": final_timing,
               "maximum_onset_gap_days": 25 if final_timing else 20,
               "development_split_policy": saved.get("development_split_policy")}
    if final_timing:
        from crop_pipeline.windows import matched_window_export

        # The parcel export uses only the candidate windows, saved pixel partitions
        # and quality rows. Release the timing inputs before building features.
        del saved
        analysis.observed_rows.clear()
        analysis.detector_rows.clear()
        analysis.composite_rows.clear()
        return matched_window_export.save_windows(analysis, run, metadata)
    fixed, _, losses, _ = annual_archive.build_partitioned_features(
        fixed_windows(analysis.regions), analysis.pixel_rows, analysis.quality_rows, .8, 0,
    )
    aligned = analysis.feature_rows + analysis.estimated_feature_rows
    partitions = {r["properties"]["fragment_id"]: r["properties"]["partition"] for r in analysis.regions}
    test_cohorts = {r["properties"]["fragment_id"]: r["properties"]
                    for r in analysis.regions if r["properties"]["partition"] == "test"}
    sites = {}
    for region in analysis.regions:
        point = shape(region["geometry"]).representative_point()
        sites[region["properties"]["fragment_id"]] = f"{floor(point.y)},{floor(point.x)}"
    for row in fixed + aligned:
        row["site_cell"] = sites[row["region_id"]]
        row["partition"] = partitions[row["region_id"]]
        if row["partition"] == "test":
            reference = test_cohorts[row["region_id"]]
            row["test_cohort"] = reference.get("test_cohort", "jecam")
            row["source_dataset"] = reference["source_dataset"]
        if not row.get("field_id"):
            row["field_id"] = row["partition_group"]
    seasons.write_records(run / "fixed_losses.csv", losses)
    handoff = run / "windows.json"
    windows = {**metadata, "fixed": fixed, "aligned": aligned}
    if summarize is not None:
        summarize(run / "window_counts.csv", windows)
    save_json(handoff, windows)
    return handoff


def pixel_key(row):
    return row["partition_group"], row["region_id"], *sampling.pixel_location(row)


def capped_keys(keys):
    counts = Counter()
    for key in sorted(keys, key=lambda key: sampling.stable_rank(str(key))):
        group = key[0]
        if counts[group] < adaptive.DEFAULT_POLICY["pixels_per_parcel"]:
            counts[group] += 1
            yield key


def capped(rows):
    return [rows[key] for key in capped_keys(rows)]


def index_windows(path):
    """Keep pixel identities, byte spans, and shared parcel metadata in memory."""
    indexed = {"fixed": {}, "aligned": {}}
    metadata, parcel_details = {}, {}
    for name, row, span in json_rows.read_rows(path, indexed):
        if span is None:
            metadata[name] = row
            continue
        group, region, crs, x, y = pixel_key(row)
        key = (intern(group), intern(region), intern(crs), x, y)
        details = (key[0], row["partition"], row["source_dataset"], row["crop"],
                   row.get("test_cohort", "jecam"))
        shared = parcel_details.get(details)
        if shared is None:
            group, partition, source, crop, test_cohort = details
            shared = parcel_details[details] = {
                "partition_group": group, "partition": partition, "source_dataset": source,
                "crop": crop, "test_cohort": test_cohort,
            }
        indexed[name].setdefault(key, (span, shared))
    return indexed, metadata


def exclude_shared_development_locations(rows):
    """Drop ambiguous ground coordinates from the index before matching and capping."""
    owners, shared = {}, set()
    for key, (_, row) in rows.items():
        if row["partition"] != "test":
            location = key[2:]
            if owners.setdefault(location, key[0]) != key[0]:
                shared.add(location)
    exclusions = Counter()
    if shared:
        for key in list(rows):
            _, row = rows[key]
            if row["partition"] != "test" and key[2:] in shared:
                exclusions[row["partition"], row["source_dataset"], row["crop"], key[0]] += 1
                del rows[key]
    return {
        "shared_locations": len(shared),
        "excluded": [
            {"partition": partition, "source": source, "crop": crop, "parcel_group": group, "pixel_rows": count}
            for (partition, source, crop, group), count in sorted(exclusions.items())
        ],
    }


def split_development(full, matched):
    """Assign stable parcel IDs, stratifying first by crop and matched availability."""
    crops = {}
    for rows in full.values():
        for row in rows:
            if row["partition"] == DEVELOPMENT:
                group, crop = row["partition_group"], row["crop"]
                if crops.setdefault(group, crop) != crop:
                    raise ValueError(f"Inconsistent crop labels for parcel group {group}")
    usable = {
        name: {row["partition_group"] for row in rows if row["partition"] == DEVELOPMENT}
        for name, rows in full.items()
    }
    matched_groups = {row["partition_group"] for row in matched if row["partition"] == DEVELOPMENT}
    strata = {}
    for group, crop in crops.items():
        availability = (group in matched_groups, group in usable["fixed"], group in usable["aligned"])
        strata.setdefault((crop, availability), []).append(group)

    policy = adaptive.DEFAULT_POLICY
    targets = policy["targets"]
    train = targets["train"]["parcels"]
    validation = targets["validation"]["parcels"]
    fraction = validation / (train + validation)
    assignments = {}
    coverage = set()
    for (crop, (is_matched, fixed, aligned)), groups in sorted(strata.items(), reverse=True):
        groups.sort(key=lambda group: (sampling.stable_rank(group, policy["seed"]), group))
        recipes = [name for name, available in (("fixed", fixed), ("aligned", aligned)) if available]
        if len(groups) > 1:
            validation_count = max(1, min(len(groups) - 1, floor(len(groups) * fraction + .5)))
        else:
            # Prefer training for a singleton matched crop. Fill missing full-cohort
            # validation coverage when all of its recipes already have training support.
            validation_count = int(not is_matched
                                   and all((crop, name, "train") in coverage for name in recipes)
                                   and any((crop, name, "validation") not in coverage for name in recipes))
        for index, group in enumerate(groups):
            partition = "validation" if index < validation_count else "train"
            assignments[group] = partition
            coverage.update((crop, name, partition) for name in recipes)
    return {"policy": SPLIT_POLICY, "seed": policy["seed"], "validation_fraction": fraction,
            "matched_parcel_groups": sorted(matched_groups), "assignments": assignments}


def write_feature_packages(path, indexed, selected, summaries, metadata, test_cohorts):
    from crop_pipeline.features import experiments

    outputs = {split: path.parent / f"features_{split}.json" for split in ("development", "test")}
    temporary = {split: target.with_suffix(".json.tmp") for split, target in outputs.items()}
    try:
        with ExitStack() as stack:
            source = stack.enter_context(path.open("rb"))
            streams = {split: stack.enter_context(target.open("w", encoding="utf-8"))
                       for split, target in temporary.items()}
            for split, stream in streams.items():
                header = {**metadata, "test_cohorts": test_cohorts} if split == "test" else metadata
                stream.write(json.dumps(header)[:-1] + ', "rows": {')
            for index, (cohort, keys) in enumerate(selected.items()):
                rows = indexed[cohort.split("_", 1)[0]]
                positions = dict.fromkeys(streams, 0)
                for stream in streams.values():
                    stream.write(("," if index else "") + json.dumps(cohort) + ":[")
                for key, details in zip(keys, summaries[cohort], strict=True):
                    (offset, length), _ = rows[key]
                    source.seek(offset)
                    row = json.loads(source.read(length))
                    row["partition"] = details["partition"]
                    enhanced = experiments.enhance_window(row, experiments.FEATURE_POLICY)
                    split = "test" if details["partition"] == "test" else "development"
                    stream = streams[split]
                    if positions[split]:
                        stream.write(",")
                    stream.write(json.dumps(enhanced, separators=(",", ":"), allow_nan=False))
                    positions[split] += 1
                for stream in streams.values():
                    stream.write("]")
            for stream in streams.values():
                stream.write("}}")
        for split, target in outputs.items():
            temporary[split].replace(target)
    finally:
        for target in temporary.values():
            target.unlink(missing_ok=True)


def export_features(window_handoff, *, summarize=None):
    path = Path(window_handoff)
    indexed, data = index_windows(path)
    exclusions = data.get("development_overlap_exclusions")
    if exclusions is None:
        exclusions = {name: exclude_shared_development_locations(rows) for name, rows in indexed.items()}
    fixed, aligned = indexed["fixed"], indexed["aligned"]
    matched = list(capped_keys(key for key in fixed if key in aligned))
    selected = {"fixed_matched": matched, "aligned_matched": matched}
    if not data.get("matched_only"):
        selected.update(fixed_full=list(capped_keys(fixed)), aligned_full=list(capped_keys(aligned)))
    summaries = {cohort: [indexed[cohort.split("_", 1)[0]][key][1] for key in keys]
                 for cohort, keys in selected.items()}
    metadata = {"window_sha256": seasons.file_sha256(path), "quality": data["quality"],
                "fixed_start_month": data.get("fixed_start_month", 1),
                "maximum_onset_gap_days": data.get("maximum_onset_gap_days", 20)}
    if data.get("matched_only"):
        from crop_pipeline.lean_preprocessing import POLICY

        metadata.update(timing_policy=POLICY, split_mode="fresh_matched_first")
    if data.get("development_split_policy") == SPLIT_POLICY:
        pools = {
            name: (summaries[f"{name}_matched"] if data.get("matched_only") else
                   list({id(details): details for _, details in rows.values()}.values()))
            for name, rows in indexed.items()
        }
        split = split_development(pools, summaries["fixed_matched"])
        assignments = split["assignments"]
        test_groups = {row["partition_group"] for rows in pools.values() for row in rows
                       if row["partition"] == "test"}
        if test_groups.intersection(assignments):
            raise ValueError("Parcel groups shared by development and reserved test windows")
        save_json(path.parent / SPLIT_FILENAME, {**split, "window_sha256": metadata["window_sha256"]})
        # Detail records are shared by all indexed pixels of the parcel.
        for rows in pools.values():
            for row in rows:
                if row["partition"] == DEVELOPMENT:
                    row["partition"] = assignments[row["partition_group"]]

    test_cohorts = data.get("test_cohorts", ["jecam"])
    write_feature_packages(path, indexed, selected, summaries, metadata, test_cohorts)
    save_json(path.parent / "development_overlap_exclusions.json", exclusions)
    coverage = {}
    for name in indexed:
        groups = {}
        for row in summaries.get(f"{name}_full", summaries[f"{name}_matched"]):
            groups.setdefault((row["partition"], row["crop"]), set()).add(row["partition_group"])
        coverage[name] = {f"{partition}/{crop}": len(ids)
                          for (partition, crop), ids in sorted(groups.items())}
    save_json(path.parent / "window_coverage.json", coverage)
    handoff = path.parent / "features.json"
    if summarize is not None:
        development = {"rows": {name: [row for row in rows if row["partition"] != "test"]
                                for name, rows in summaries.items()}}
        test = {"test_cohorts": test_cohorts,
                "rows": {name: [row for row in rows if row["partition"] == "test"]
                         for name, rows in summaries.items()}}
        summarize(handoff, development, test)
    save_json(handoff, metadata)
    return handoff

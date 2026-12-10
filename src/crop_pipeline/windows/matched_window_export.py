"""Build final matched windows one parcel at a time from a saved imagery audit."""

from collections import Counter, defaultdict
from itertools import groupby
import gzip
import json
from math import floor
from pathlib import Path
from sys import intern
from tempfile import TemporaryDirectory

from shapely.geometry import shape

from crop_pipeline.lean_preprocessing import compact_row
from crop_pipeline.windows import cycle_windows, external, seasons


def index_parcels(analysis):
    regions, estimated, reference, quality = (
        defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list))
    for region in analysis.regions:
        regions[region["properties"]["partition_group"]].append(region)
    for windows, index in ((analysis.estimated_windows, estimated), (analysis.accepted_seasons, reference)):
        for window in windows:
            index[window["partition_group"]].append(window)
    for row in analysis.quality_rows:
        quality[row["region_id"]].append(row)
    return regions, estimated, reference, quality


def parcel_windows(analysis):
    groups, estimated, reference, quality = index_parcels(analysis)
    for number, (group, regions) in enumerate(groups.items(), 1):
        fixed, aligned, estimated_features, losses = [], [], [], []
        fixed_windows = {window["region_id"]: window for window in external.fixed_windows(regions)}
        estimates_by_region, references_by_region = defaultdict(list), defaultdict(list)
        for windows, index in ((estimated[group], estimates_by_region), (reference[group], references_by_region)):
            for window in windows:
                index[window["region_id"]].append(window)
        props = {region["properties"]["fragment_id"]: region["properties"] for region in regions}
        for region in regions:
            region_id = region["properties"]["fragment_id"]
            fixed_window = fixed_windows[region_id]
            fixed_key = fixed_window["season_key"]
            reference_keys = {window["season_key"] for window in references_by_region[region_id]}
            rows, _, tile_losses, _ = seasons.build_features(
                [fixed_window, *references_by_region[region_id], *estimates_by_region[region_id]],
                analysis.pixel_rows.for_regions([region_id]), quality[region_id], .8,
            )
            point = shape(region["geometry"]).representative_point()
            for row in rows:
                key = row["season_key"]
                if key == fixed_key:
                    fixed.append(row)
                else:
                    (aligned if key in reference_keys else estimated_features).append(row)
                row["site_cell"] = f"{floor(point.y)},{floor(point.x)}"
            losses.extend(row for row in tile_losses if row["season_key"] == fixed_key)
        # Keep the established order: reference-supported rows take precedence.
        _, selected, _, _, _, audit = cycle_windows.choose_complete_cycles(
            estimated[group], estimated_features, [], [], [])
        aligned.extend(selected)
        if any(properties.get("source_split", "train") != "train" for properties in props.values()):
            aligned = []
        if number % 500 == 0:
            print(f"Matched-window candidates checked for {number:,}/{len(groups):,} parcels.", flush=True)
        yield props, (fixed, aligned), losses, audit


def save_windows(analysis, run, metadata):
    owner_by_recipe = ({}, {})
    shared_by_recipe = (defaultdict(Counter), defaultdict(Counter))
    counts, groups = Counter(), defaultdict(set)
    fixed_losses, cycle_audit = [], []
    group_details = {}
    with TemporaryDirectory(dir=run, prefix="matched_spool_") as scratch:
        spool = Path(scratch) / "pairs.jsonl.gz"
        with gzip.open(spool, "wt", compresslevel=1, encoding="utf-8") as stream:
            for props, recipes, losses, audit in parcel_windows(analysis):
                fixed_losses.extend(losses)
                cycle_audit.extend(audit)
                indexed = []
                for recipe, rows in enumerate(recipes):
                    owners, shared = owner_by_recipe[recipe], shared_by_recipe[recipe]
                    selected = {}
                    for row in rows:
                        key = external.pixel_key(row)
                        if key in selected:
                            continue
                        properties = props[row["region_id"]]
                        selected[key] = row
                        group = key[0]
                        partition, crop = properties["partition"], properties["crop"]
                        counts[recipe, partition, crop] += 1
                        groups[recipe, partition, crop].add(group)
                        if partition == "test":
                            continue
                        group_details[group] = (partition, properties["source_dataset"], crop)
                        location = (intern(key[2]), key[3], key[4])
                        if location in shared:
                            shared[location][group] += 1
                            continue
                        owner, count = owners.get(location, (group, 0))
                        if owner == group:
                            owners[location] = (owner, count + 1)
                        else:
                            shared[location].update({owner: count, group: 1})
                            del owners[location]
                    indexed.append(selected)
                fixed, aligned = indexed
                for key in fixed.keys() & aligned.keys():
                    pair = [compact_row(recipe[key], props[key[1]]) for recipe in indexed]
                    stream.write(json.dumps(pair, separators=(",", ":"), allow_nan=False) + "\n")
        del owner_by_recipe
        exclusions = {}
        for name, shared in zip(("fixed", "aligned"), shared_by_recipe, strict=True):
            excluded = Counter()
            for claims in shared.values():
                excluded.update(claims)
            exclusions[name] = {"shared_locations": len(shared), "excluded": [
                {"partition": group_details[group][0], "source": group_details[group][1],
                 "crop": group_details[group][2], "parcel_group": group, "pixel_rows": count}
                for group, count in sorted(excluded.items())
            ]}
        metadata = {**metadata, "development_overlap_exclusions": exclusions}
        write_matched_arrays(run / "windows.json", spool, shared_by_recipe, metadata)
    seasons.write_records(run / "fixed_losses.csv", fixed_losses)
    seasons.write_records(run / "seasons/cycle_selection_audit.csv", cycle_audit)
    seasons.write_records(run / "window_counts.csv", [
        {"window": name, "partition": partition, "crop": crop,
         "complete_pixel_windows_before_cap": counts[recipe, partition, crop],
         "parcel_groups": len(groups[recipe, partition, crop])}
        for recipe, name in enumerate(("fixed", "aligned")) for partition in (external.DEVELOPMENT, "test")
        for crop in ("carrot", "cabbage", "potato")
    ])
    return run / "windows.json"


def write_matched_arrays(path, spool, shared_by_recipe, metadata):
    def eligible_pairs():
        with gzip.open(spool, "rt", encoding="utf-8") as stream:
            for line in stream:
                pair = json.loads(line)
                row = pair[0]
                key = external.pixel_key(row)
                if row["partition"] == "test" or all(key[2:] not in shared for shared in shared_by_recipe):
                    yield key, pair

    chosen = set()
    for _, records in groupby(eligible_pairs(), key=lambda record: record[0][0]):
        chosen.update(external.capped_keys(key for key, _ in records))
    # Each parcel contributes at most twenty rows to either recipe.
    temporary = path.with_suffix(".json.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        stream.write(json.dumps(metadata, separators=(",", ":"))[:-1])
        for index, name in enumerate(("fixed", "aligned")):
            stream.write(f',"{name}":[')
            comma = ""
            for key, pair in eligible_pairs():
                if key in chosen:
                    stream.write(comma + json.dumps(pair[index], separators=(",", ":"), allow_nan=False))
                    comma = ","
            stream.write("]")
        stream.write("}\n")
    temporary.replace(path)

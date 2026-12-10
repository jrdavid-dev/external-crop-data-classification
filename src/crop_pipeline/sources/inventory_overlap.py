"""Screen new inventory snapshots against previously handled parcel footprints."""

import gzip
import json
from collections import defaultdict
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import shape

CLASSES = ("Carrot", "Cabbage", "Potato", "Other Crop")
SNAPSHOTS = {
    "Morocco ground truth": "morocco_ground_truth",
    "Réunion RPG": "reunion_rpg",
    "Netherlands BRP": "netherlands_brp",
    "Mainland France RPG": "mainland_france_rpg",
}
OVERLAP_THRESHOLD = 0.8


def handled_footprints(root, handled_ids):
    """Recover WGS84 parcel polygons from source snapshots, keyed by handled ID."""
    footprints = defaultdict(dict)
    for path in (Path(root) / "data/pipeline_workspace/imagery_collection_records").glob(
        "**/fields/*/source_footprints.geojson"
    ):
        for feature in json.loads(path.read_text())["features"]:
            row = feature["properties"]
            group = row["partition_group"]
            source, _, year, identifier = group.split("|", 3)
            key = (source, int(year), group if source == "sen4agrinet" else identifier)
            if key not in handled_ids or not feature["geometry"]:
                continue
            geometry = shape(feature["geometry"])
            if geometry.geom_type in {"Polygon", "MultiPolygon"} and not geometry.is_empty:
                footprints[key][geometry.wkb] = geometry
    return footprints


def overlap_mask(candidates, references, threshold=OVERLAP_THRESHOLD):
    """Flag candidates sharing at least the threshold of both parcel areas."""
    mask = np.zeros(len(candidates), dtype=bool)
    if not len(references) or not len(candidates):
        return mask
    incoming, existing = shapely.make_valid(candidates), shapely.make_valid(references)
    rows, matches = shapely.STRtree(existing).query(incoming, predicate="intersects")
    if len(rows):
        left, right = incoming[rows], existing[matches]
        area = shapely.area(shapely.intersection(left, right))
        larger = np.maximum(shapely.area(left), shapely.area(right))
        mask[rows[(larger > 0) & (area >= threshold * larger)]] = True
    return mask


def new_source_counts(root, handled_ids):
    """Return per-release, year and class counts plus footprint coverage."""
    root = Path(root)
    footprints = handled_footprints(root, handled_ids)
    references = gpd.GeoSeries(
        [shapely.union_all(list(geometries.values())) for geometries in footprints.values()],
        crs=4326,
    ).to_crs(6933).to_numpy()
    folder = root / "data/source_datasets/crop_reference_inventory_2025"
    counts = []
    scope = []
    for dataset, name in SNAPSHOTS.items():
        path = folder / f"{name}.geojson.gz"
        if not path.is_file():
            scope.append((dataset, "Missing snapshot", None))
            continue
        with gzip.open(path, "rt") as stream:
            records = gpd.GeoDataFrame.from_features(json.load(stream)["features"], crs=4326)
        if records["record_id"].duplicated().any():
            raise ValueError(f"Duplicate reference IDs in {dataset}")
        initial_count = len(records)
        if name.endswith("_rpg"):
            # Keep garden carrot/cabbage labels from the official precision field.
            is_carrot_or_cabbage = records["native_label"].isin(["CAR", "CHU"])
            records = records.loc[~is_carrot_or_cabbage | records["precision"].eq("001")].copy()
        if name == "mainland_france_rpg":
            # The broad metropolitan query also reaches Corsica. Exclude the island.
            bounds = records.geometry.bounds
            corsica = bounds["minx"].gt(8.4) & bounds["maxy"].lt(43.1)
            records = records.loc[~corsica].copy()
        scope.append((dataset, "Available", initial_count - len(records)))
        projected = records.to_crs(6933).geometry.to_numpy()
        records["screenable"] = (
            records.geometry.geom_type.isin(["Polygon", "MultiPolygon"])
            & (shapely.area(shapely.make_valid(projected)) > 0)
        )
        records["overlap"] = overlap_mask(projected, references)
        for year, group in records.groupby("year"):
            for crop in CLASSES:
                pool = group[group["class"].eq(crop)]
                excluded = int((pool["screenable"] & pool["overlap"]).sum())
                unscreenable = int((~pool["screenable"]).sum())
                counts.append((dataset, year, crop, len(pool), excluded, unscreenable,
                               len(pool) - excluded - unscreenable))
    table = pd.DataFrame(counts, columns=[
        "dataset", "year", "crop", "records", "overlap_excluded", "unscreenable", "remaining",
    ])
    availability = pd.DataFrame(scope, columns=["dataset", "availability", "scope_excluded"])
    coverage = {"handled_ids": len(handled_ids), "with_source_footprints": len(footprints)}
    return table, availability, coverage

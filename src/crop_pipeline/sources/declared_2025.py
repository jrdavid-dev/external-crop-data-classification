"""Read portable 2025 crop declaration footprints for annual collection."""

import gzip
import json
import math
from pathlib import Path

from shapely.geometry import shape

SOURCES = {"netherlands_brp": "NL", "mainland_france_rpg": "FR"}
YEAR = 2025
CROPS = ("carrot", "cabbage", "potato")
REFERENCE_FOLDER = Path("data/source_datasets/collection_ready_references_2025")


def load_references(path, source):
    """Validate the screened snapshot and preserve native parcel IDs and codes."""
    country = SOURCES[source]
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        snapshot = json.load(stream)
    provenance = snapshot["provenance"]
    if provenance["source"] != source or provenance["year"] != YEAR:
        raise ValueError(f"Snapshot must contain {source} {YEAR} references")
    features = []
    seen = set()
    for feature in snapshot["features"]:
        record = feature["properties"]
        identifier = str(record["record_id"])
        crop = record["class"].lower()
        geometry = shape(feature["geometry"])
        if (not identifier or "|" in identifier or identifier in seen
                or crop not in CROPS or record["year"] != YEAR
                or geometry.geom_type not in {"Polygon", "MultiPolygon"}
                or geometry.is_empty or not geometry.is_valid):
            raise ValueError(f"Invalid or repeated {source} parcel: {identifier}")
        longitude = geometry.representative_point().x
        zone = math.floor((longitude + 180) / 6) + 1
        group = f"{source}|{country}|{YEAR}|{identifier}"
        features.append({
            "type": "Feature",
            "geometry": feature["geometry"],
            "properties": {
                "fragment_id": group, "partition_group": group, "parcel_id": identifier,
                "source_crs": f"EPSG:{32600 + zone}", "country": country, "year": YEAR,
                "crop": crop, "source_split": "train", "source_class_code": record["native_label"],
                "dataset": provenance["dataset"], "dataset_revision": provenance["input_sha256"],
                "label_status": "reported",
                "label_evidence": f"2025 declaration {record['native_label']}"
                                  + (f", precision {record['precision']}" if record.get("precision") else ""),
            },
        })
        seen.add(identifier)
    return features, provenance

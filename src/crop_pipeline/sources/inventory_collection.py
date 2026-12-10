"""Match local collection evidence to the reference IDs used by crop inventory."""

import json
import os
import re
from collections import Counter
from pathlib import Path


def local_collection_evidence(root):
    """Return unique reference keys and evidence totals from the local archive."""
    work = Path(root) / "data/pipeline_workspace"
    tiffs = set()
    for path in (work / "annual_sentinel2_imagery").glob("*/*/**/annual_*.tif"):
        source, year = path.relative_to(work / "annual_sentinel2_imagery").parts[:2]
        if match := re.fullmatch(r"(annual_[^_]+)_(\d{4})", path.stem):
            if year == match[2]:
                tiffs.add((source, int(year), match[1]))

    queried, imaged, matched_tiffs = set(), set(), set()
    unmatched_requests = set()
    for folder, dirs, files in os.walk(work / "imagery_collection_records"):
        dirs[:] = [name for name in dirs if name not in {
            "reference_masks", "sampling_masks", "imagery", "timelines",
        }]
        if "sampled_download_regions.geojson" not in files:
            continue
        field_folder = Path(folder)
        run_folder = field_folder.parent.parent
        batch = run_folder / "batch/pixel_tables" / f"{field_folder.name}.json"
        requested_regions = set()
        if batch.is_file():
            for task in json.loads(batch.read_text()):
                if task.get("task_id") and task.get("submitted_at"):
                    requested_regions.update(task.get("request_fingerprints", {}))
        data = json.loads((field_folder / "sampled_download_regions.geojson").read_text())
        year = int(field_folder.name)
        for feature in data["features"]:
            row = feature["properties"]
            source, _, group_year, identifier = row["partition_group"].split("|", 3)
            if int(group_year) != year:
                raise ValueError(f"Conflicting collection year in {field_folder}")
            region_id = row["fragment_id"]
            reference_id = row["partition_group"] if source == "sen4agrinet" else identifier
            key = (source, year, reference_id)
            if region_id in requested_regions:
                queried.add(key)
                requested_regions.remove(region_id)
            tile = (source, year, region_id)
            if tile in tiffs:
                imaged.add(key)
                matched_tiffs.add(tile)
        unmatched_requests.update((str(run_folder), year, region) for region in requested_regions)

    diagnostics = Counter(
        submitted=len(queried), with_tiff=len(imaged), both=len(queried & imaged),
        unique_exclusions=len(queried | imaged), unmapped_tiff_tiles=len(tiffs - matched_tiffs),
        unmapped_request_regions=len(unmatched_requests),
    )
    return queried | imaged, dict(diagnostics)

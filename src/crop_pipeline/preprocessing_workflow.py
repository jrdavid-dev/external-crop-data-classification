"""Safe notebook handoffs and coverage reporting for external preprocessing.

Only new analysis outputs and navigation pointers are written. Collection state,
source selection, imagery rules and external model feature schemas are unchanged.
"""

from collections import Counter
import json
from pathlib import Path
from shutil import copyfile
from tempfile import mkdtemp

from crop_pipeline.analysis_workflow import resolve_stage_pointer, write_stage_pointer
from crop_pipeline.common import save_json
from crop_pipeline.output_layout import refresh
from crop_pipeline.sources import adaptive, test_cohort
from crop_pipeline.windows import external, seasons

STAGES = ("quality", "windows", "features")
CROPS = ("carrot", "cabbage", "potato")
PARTITIONS = ("train", "validation", "test")

# These exact implementations produced compatible audit or window handoffs
# before the memory changes. Data artifacts still require their original hashes.
_PRE_STREAMING_CODE = {
    Path(__file__).resolve(): "290527ef7b619068fd48dccf1ccecde91f42e5000acc4765357258e293938101",
    Path(external.__file__).resolve(): "81006b141e46dfcc2d318fde67fe44de44fb38b8d07d106c1e8ef4f6c9f543a0",
}
_COMPATIBLE_QUALITY_CODE = {
    Path(__file__).resolve(): "704dc217236aa7918b6a0152a5098088f21eecf2f0d74c86d7e4568d1d5a2ced",
    Path(external.__file__).resolve(): "e2d072d4ccb123d0e4acb11e25891c9c30c1640162ecdae48ebcc05b185a5bae",
}
# The first final-timing implementation produced the same quality-stage data.
_PRE_MATCHED_EXPORT_QUALITY_CODE = {
    Path(__file__).resolve(): "589206e9aa36cbcef8c472c30995a72733679098bbdc572c866405796eff4e3f",
    Path(external.__file__).resolve(): "2f1059c28ca281f21d6d2079dde906d0377849c9d8977ed8d36d774ee990fde9",
}


def paths(repository):
    root = Path(repository).resolve()
    settings_path = root / "settings.local.json"
    settings = json.loads(settings_path.read_text()) if settings_path.exists() else {}
    report = (root / Path(settings.get("report_root", "data/pipeline_workspace/inventory")).expanduser()).resolve()
    return root, report, report.parent / "analysis/external"


def collection_signature(report):
    """Fingerprint saved campaign metadata, including additions and pending states."""
    campaign_root = Path(report).parent / adaptive.COLLECTION_NAME
    return {str(p.resolve()): seasons.file_sha256(p)
            for p in sorted(campaign_root.rglob("*.json")) if p.is_file()}


def pointer(root, stage):
    return Path(root) / "pipeline_outputs/preprocessing" / f"current_{stage}.json"


def pending(root, stage):
    for name in STAGES[STAGES.index(stage):]:
        write_stage_pointer(pointer(root, name), status="pending",
                            reason=f"Preprocessing {stage} has not completed this attempt")


def record_path(handoff):
    return Path(handoff).parent / (Path(handoff).stem + "_stage_receipt.json")


def publish(root, stage, handoff, files):
    handoff = Path(handoff).resolve()
    receipt = {"kind": "external_preprocessing_stage", "stage": stage,
               "files": {str(Path(p).resolve()): seasons.file_sha256(p)
                         for p in [*files, __file__, external.__file__]}}
    save_json(record_path(handoff), receipt)
    refresh(root)
    write_stage_pointer(pointer(root, stage), handoff)
    return handoff


def verify(handoff, stage):
    handoff = Path(handoff).resolve()
    receipt = record_path(handoff)
    if not receipt.is_file():
        raise ValueError("Use a handoff from the new preprocessing notebooks; start a new imagery audit")
    data = json.loads(receipt.read_text())
    if data.get("kind") != "external_preprocessing_stage" or data.get("stage") != stage:
        raise ValueError("Preprocessing stage receipt does not match its handoff")
    if str(handoff) not in data["files"]:
        raise ValueError("Preprocessing receipt does not include its handoff")
    for path, digest in data["files"].items():
        saved_path = Path(path)
        compatible = (
            (stage in {"quality", "windows"} and _PRE_STREAMING_CODE.get(saved_path) == digest)
            or (stage == "quality" and digest in {
                _COMPATIBLE_QUALITY_CODE.get(saved_path), _PRE_MATCHED_EXPORT_QUALITY_CODE.get(saved_path),
            })
        )
        if compatible and saved_path.is_file():
            continue
        if not saved_path.is_file() or seasons.file_sha256(saved_path) != digest:
            raise ValueError(f"Saved preprocessing output changed: {path}")
    return handoff


def check_snapshot(handoff, report):
    saved = json.loads((Path(handoff).parent / "collection_snapshot.json").read_text())
    if saved["campaign_metadata"] != collection_signature(report):
        raise RuntimeError("Collection changed since the imagery audit. Finish collection and start a new audit; existing outputs remain saved.")


def input_partitions(data):
    if data.get("development_split_policy") == external.SPLIT_POLICY:
        return (external.DEVELOPMENT, "test")
    return PARTITIONS


def quality_counts(data):
    rows = []
    for partition in input_partitions(data):
        for crop in CROPS:
            regions = [r["properties"] for r in data["regions"]
                       if r["properties"]["partition"] == partition and r["properties"]["crop"] == crop]
            ids = {r["fragment_id"] for r in regions}
            outcomes = Counter(r["status"] for r in data["quality_rows"] if r["region_id"] in ids)
            rows.append({"partition": partition, "crop": crop,
                         "input_parcel_groups": len({r["partition_group"] for r in regions}),
                         "selected_pixels_across_fragments": sum(r["selected_pixels"] for r in regions),
                         "audited_tile_intervals": sum(outcomes.values()),
                         "quality_pass_tile_intervals": outcomes["quality_pass"],
                         "other_tile_intervals": sum(v for k, v in outcomes.items() if k != "quality_pass")})
    return rows


LOSS_FIELDS = ("pre_mask_count", "cloud_shadow_count", "other_rejection_count", "clear_pixel_dates")


def _loss_row(rows):
    counted = [r for r in rows if r.get("pre_mask_count") is not None]
    totals = {field: sum(int(r.get(field) or 0) for r in counted) for field in LOSS_FIELDS}
    acquired = totals["pre_mask_count"]
    return {"audited_tile_intervals": len(rows), "intervals_without_pre_mask_counts": len(rows) - len(counted),
            "pixel_dates_with_acquisition": acquired, "cloud_or_shadow_pixel_dates": totals["cloud_shadow_count"],
            "other_rejected_pixel_dates": totals["other_rejection_count"], "clear_pixel_dates": totals["clear_pixel_dates"],
            "cloud_or_shadow_share": round(totals["cloud_shadow_count"] / acquired, 4) if acquired else None,
            "clear_share": round(totals["clear_pixel_dates"] / acquired, 4) if acquired else None,
            "quality_pass_tile_intervals": sum(r["status"] == "quality_pass" for r in rows)}


def observation_loss(data):
    """Pixel-date losses before compositing, by partition/crop and by calendar half-month.

    A pixel-date is one selected parcel pixel on one Sentinel-2 acquisition date. Rows from
    legacy archives without pre-mask counts are counted separately, never as zero loss.
    """
    partitions = {r["properties"]["fragment_id"]: r["properties"]["partition"] for r in data["regions"]}
    by_crop, by_half_month = {}, {}
    for row in data["quality_rows"]:
        by_crop.setdefault((partitions.get(row["region_id"], "unassigned"), row["crop"]), []).append(row)
        by_half_month.setdefault(row["start"][5:10], []).append(row)
    crop_rows = [{"partition": partition, "crop": crop, **_loss_row(by_crop[(partition, crop)])}
                 for partition in input_partitions(data) for crop in CROPS if (partition, crop) in by_crop]
    month_rows = [{"half_month_start": start, **_loss_row(rows)} for start, rows in sorted(by_half_month.items())]
    return crop_rows, month_rows, _loss_row(data["quality_rows"])


def audit(repository):
    root, report, output = paths(repository)
    pending(root, "quality")
    before = collection_signature(report)
    # Existing snapshot/resolve_collection rejects pending batches; no import,
    # acquisition, or mutation of campaign files is performed here.
    handoff = external.audit(report, output)
    if before != collection_signature(report):
        raise RuntimeError("Collection changed during auditing; finish collection and start a new audit")
    snapshot = handoff.parent / "collection_snapshot.json"
    save_json(snapshot, {"campaign_metadata": before, "report_root": str(report)})
    data = json.loads(handoff.read_text())
    counts = handoff.parent / "quality_counts.csv"
    seasons.write_records(counts, quality_counts(data))
    overlap_report = handoff.parent / "test_overlap_exclusions.json"
    audit_reports = [overlap_report] if overlap_report.exists() else []
    loss_by_crop, loss_by_half_month, _ = observation_loss(data)
    loss = handoff.parent / "observation_loss.csv"
    loss_months = handoff.parent / "observation_loss_by_half_month.csv"
    seasons.write_records(loss, loss_by_crop)
    seasons.write_records(loss_months, loss_by_half_month)
    return publish(root, "quality", handoff, [handoff, snapshot, counts, *audit_reports, loss, loss_months,
                   *[Path(p) for p in data["pixel_paths"].values()]])


def choose_input(root, explicit, stage):
    path = Path(explicit).expanduser() if explicit else resolve_stage_pointer(pointer(root, stage))
    if not path.is_absolute():
        path = root / path
    return verify(path, stage)


def write_window_counts(path, data):
    counts = Counter()
    groups = {}
    for name in ("fixed", "aligned"):
        for row in data[name]:
            key = (name, row["partition"], row["crop"])
            counts[key] += 1
            groups.setdefault(key, set()).add(row["partition_group"])
    seasons.write_records(path, [
        {"window": name, "partition": partition, "crop": crop,
         "complete_pixel_windows_before_cap": counts[name, partition, crop],
         "parcel_groups": len(groups.get((name, partition, crop), ()))}
        for name in ("fixed", "aligned") for partition in input_partitions(data) for crop in CROPS
    ])


def select(repository, quality_handoff=None, *, final_timing=False):
    root, report, _ = paths(repository)
    pending(root, "windows")
    quality = choose_input(root, quality_handoff, "quality")
    check_snapshot(quality, report)
    retry_pointer = quality.parent / "windows_retry.json"
    existing = (resolve_stage_pointer(retry_pointer) if final_timing and retry_pointer.is_file()
                else quality.parent / "windows.json")
    if record_path(existing).exists():
        handoff = verify(existing, "windows")
        policy = handoff.parent / "seasons/automatic_timing_policy.json"
        saved_mode = policy.is_file() and json.loads(policy.read_text()).get("final_timing", False)
        if saved_mode != final_timing:
            raise ValueError("Saved windows use a different recipe. Choose the original recipe or start a fresh imagery audit.")
        refresh(root)
        write_stage_pointer(pointer(root, "windows"), handoff)
        return handoff

    options = {"final_timing": True} if final_timing else {}
    run = quality.parent
    if existing.exists() or (run / "greenup").exists() or (run / "seasons").exists():
        if not final_timing:
            raise FileExistsError("Partial window outputs exist. Start a new imagery audit to preserve this attempt")
        run = Path(mkdtemp(dir=run.parent, prefix="external_windows_retry_"))
        copyfile(quality.parent / "collection_snapshot.json", run / "collection_snapshot.json")
        options["output"] = run
        print(f"Reusing the saved quality audit in a new window attempt: {run}", flush=True)
    handoff = external.select(quality, report, summarize=write_window_counts, **options)
    check_snapshot(quality, report)
    counts = handoff.parent / "window_counts.csv"
    timing = handoff.parent / "seasons/automatic_timing_policy.json"
    timing_files = [timing] if timing.is_file() else []
    if final_timing:
        from crop_pipeline import aligned_month_check
        from crop_pipeline.windows import matched_window_export, workflow

        timing_files.extend([aligned_month_check.__file__, matched_window_export.__file__, workflow.__file__])
    handoff = publish(root, "windows", handoff, [
        handoff, quality, handoff.parent / "collection_snapshot.json", counts, *timing_files])
    if run != quality.parent:
        write_stage_pointer(retry_pointer, handoff)
    return handoff


def coverage_rows(development, test):
    """Final capped field/pixel counts, including absent crops and unmet budgets."""
    result = []
    for cohort in development["rows"]:
        rows = development["rows"][cohort] + test["rows"][cohort]
        for partition in PARTITIONS:
            for crop in CROPS:
                selected = [r for r in rows if r["partition"] == partition and r["crop"] == crop]
                fields = len({r["partition_group"] for r in selected})
                target = adaptive.DEFAULT_POLICY["targets"][partition]
                result.append({"cohort": cohort, "partition": partition, "crop": crop,
                               "usable_parcel_groups": fields, "usable_pixels": len(selected),
                               "target_parcels": target["parcels"], "target_pixels": target["pixels"],
                               "parcel_shortfall": max(0, target["parcels"] - fields),
                               "pixel_shortfall": max(0, target["pixels"] - len(selected)),
                               "budget_met": fields >= target["parcels"] and len(selected) >= target["pixels"]})
    return result


def test_population_coverage(test):
    populations = set(test.get("test_cohorts", ())) | {"jecam"}
    populations.update(row.get("test_cohort", "jecam")
                       for rows in test["rows"].values() for row in rows)
    empty_development = {"rows": {name: [] for name in test["rows"]}}
    result = []
    scopes = sorted(populations)
    if test_cohort.KENYA_CABBAGE in populations:
        scopes.append("primary")
    for population in [*scopes, "combined"]:
        scoped = {"rows": {
            name: [r for r in rows if population == "combined"
                   or r.get("test_cohort", "jecam") == population
                   or (population == "primary"
                       and r.get("test_cohort", "jecam") in test_cohort.PRIMARY_TEST_COHORTS)]
            for name, rows in test["rows"].items()
        }}
        result.extend({"test_population": population, **row}
                      for row in coverage_rows(empty_development, scoped)
                      if row["partition"] == "test")
    return result


def export_features(repository, window_handoff=None):
    root, report, _ = paths(repository)
    pending(root, "features")
    windows = choose_input(root, window_handoff, "windows")
    check_snapshot(windows, report)
    existing = windows.parent / "features.json"
    if record_path(existing).exists():
        handoff = verify(existing, "features")
        refresh(root)
        write_stage_pointer(pointer(root, "features"), handoff)
        return handoff
    if any((windows.parent / name).exists() for name in
           ("features.json", "features_development.json", "features_test.json", external.SPLIT_FILENAME)):
        raise FileExistsError("Partial feature outputs exist. Start a new imagery audit to preserve this attempt")
    handoff = external.export_features(windows, summarize=write_feature_reports)
    check_snapshot(windows, report)
    development = handoff.parent / "features_development.json"
    test = handoff.parent / "features_test.json"
    split_path = handoff.parent / external.SPLIT_FILENAME
    split_files = [split_path] if split_path.is_file() else []
    return publish(root, "features", handoff, [handoff, windows, development, test,
                   handoff.parent / "usable_samples.csv", handoff.parent / "test_population_coverage.csv",
                   handoff.parent / "preprocessing_report.md", handoff.parent / "window_coverage.json",
                   handoff.parent / "collection_snapshot.json", handoff.parent / "development_overlap_exclusions.json",
                   *split_files])


def write_feature_reports(handoff, development, test_data):
    primary = {"rows": {name: [r for r in rows if r.get("test_cohort", "jecam") in test_cohort.PRIMARY_TEST_COHORTS]
                        for name, rows in test_data["rows"].items()}}
    rows = coverage_rows(development, primary)
    counts = handoff.parent / "usable_samples.csv"
    seasons.write_records(counts, rows)
    population_counts = handoff.parent / "test_population_coverage.csv"
    seasons.write_records(population_counts, test_population_coverage(test_data))
    report_path = handoff.parent / "preprocessing_report.md"
    split_path = handoff.parent / external.SPLIT_FILENAME
    text = ["# Usable external samples", "",
            *([f"Development assignments were locked by parcel after matching. See {split_path.name}."]
              if split_path.is_file() else []),
            "Counts below are after window qualification, complete features and the existing per-parcel cap.",
            "Shared development pixel locations are excluded from both parcel records before capping. See development_overlap_exclusions.json.",
            "Budgets are collection targets, not accuracy guarantees. Zero means no usable samples for that cohort.",
            "Matched recipes use identical locations; full cohorts have separate coverage. Do not add the cohorts together.", "",
            "| Cohort | Partition | Crop | Parcel groups | Pixels | Parcel shortfall | Pixel shortfall |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: |"]
    text += [f"| {r['cohort']} | {r['partition']} | {r['crop']} | {r['usable_parcel_groups']} | {r['usable_pixels']} | {r['parcel_shortfall']} | {r['pixel_shortfall']} |" for r in rows]
    text += ["", "The table shows development and main test coverage.",
             "See test_population_coverage.csv for each source cohort and the combined external pool.",
             "Original imagery masks, 0.80 coverage requirement, eight-bin completeness and timing rules apply to all cohorts."]
    report_path.write_text("\n".join(text) + "\n")

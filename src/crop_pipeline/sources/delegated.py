"""Targeted collection and local quality reports for delegated source campaigns."""

import json
from collections import Counter
from pathlib import Path
from tempfile import mkdtemp

from crop_pipeline.common import save_json
from crop_pipeline.sources import adaptive, declared_2025, pilot_sources
from crop_pipeline.windows import external, seasons
from crop_pipeline.windows.workflow import WindowAnalysis


def prepare(source, features, archive_root, report_root, provenance, targets, batch_size=500):
    """Resume existing work and add one capped batch toward requested totals."""
    if set(targets) != set(declared_2025.CROPS) or any(
        type(value) is not int or value < 0 for value in targets.values()
    ):
        raise ValueError("Provide nonnegative integer targets for all three crops")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Batch size must be a positive integer")
    if source not in declared_2025.SOURCES:
        raise ValueError("Choose Netherlands BRP or mainland France RPG")
    campaign = adaptive.root(report_root)
    batches = []
    counts = Counter()
    selections = sorted(campaign.glob("rounds/*/*/selection.json"))
    own = [path for path in selections if adaptive.read_json(path, {}).get("source") == source]
    crops = {f["properties"]["partition_group"]: f["properties"]["crop"] for f in features}
    active = []
    for path in own:
        selection = adaptive.read_json(path, {})
        counts.update(crops[group] for group in selection["groups"])
        state = adaptive.read_json(path.with_name("state.json"), {})
        if state.get("status") not in {"completed", "skipped"} and selection["groups"]:
            active.append(path)
    # Every saved active slot resumes before another slot is opened.
    slots = []
    for path in active:
        name = path.parent.name
        slots.append(int(name.rsplit("_", 1)[1]) if name.rsplit("_", 1)[-1].isdigit() else 1)
    if not active and any(counts[crop] < targets[crop] for crop in targets):
        slots = [max([1] + [int(p.parent.name.rsplit("_", 1)[1])
                           for p in own if p.parent.name.rsplit("_", 1)[-1].isdigit()]) + bool(own)]
    for slot in slots:
        limit = min(batch_size, max(targets[crop] - counts[crop] for crop in targets)) if not active else batch_size
        # Filter newly exhausted crops while retaining saved groups for resume.
        retained = {group for p in own for group in adaptive.read_json(p, {})["groups"]}
        pool = []
        added = Counter()
        for feature in features:
            props = feature["properties"]
            crop = props["crop"]
            if props["partition_group"] in retained:
                pool.append(feature)
            elif (added[crop] < max(0, targets[crop] - counts[crop])
                  and adaptive.partition_for(adaptive.physical_key(source, props)) in {"train", "validation"}):
                pool.append(feature)
                added[crop] += 1
        available = Counter(f["properties"]["crop"] for f in pool
                            if f["properties"]["partition_group"] not in retained)
        print("Unselected development candidates in this target pool:", dict(available))
        if not active and not available:
            print("Eligible reference pool exhausted for the requested targets.")
            continue
        batches.extend(adaptive.prepare_round_batches(
            source, pool, archive_root, report_root, provenance, parcels_per_crop=limit,
            top_up_number=slot, candidate_crops=declared_2025.CROPS,
            development_top_up={crop: ("train", "validation") for crop in declared_2025.CROPS},
        ))
    return batches


def quality_report(report_root, source, output_root):
    """Assess completed batches even while other source batches remain pending."""
    if source not in declared_2025.SOURCES:
        raise ValueError("Choose Netherlands BRP or mainland France RPG")
    receipts, states = [], []
    requested = {}
    campaign = adaptive.root(report_root)
    for path in sorted(campaign.glob("rounds/*/*/selection.json")):
        selection = adaptive.read_json(path, {})
        if selection.get("source") != source:
            continue
        state = adaptive.read_json(path.with_name("state.json"), {})
        states.append({"batch": path.parent.name, "status": state.get("status", "prepared")})
        receipt = path.with_name("completed.json")
        if state.get("status") == "completed" and receipt.is_file():
            for item in adaptive.read_json(receipt, {})["handoffs"]:
                manifest = Path(item["path"])
                if seasons.file_sha256(manifest) != item["sha256"]:
                    raise ValueError(f"Changed completed handoff: {manifest}")
                receipts.append(manifest)
        context = adaptive.read_json(path.with_name("context.json"), {})
        plan_path = context.get("plan_path")
        if plan_path:
            plan = adaptive.read_json(Path(plan_path), {})
            for year in plan.get("years", {}).values():
                region_file = Path(year["field_folder"]) / "sampled_download_regions.geojson"
                for feature in json.loads(region_file.read_text())["features"]:
                    props = feature["properties"]
                    requested[props["partition_group"]] = props["crop"]
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix=source + "_", dir=output_root))
    rows = []
    sources = pilot_sources.load_sources(list(dict.fromkeys(receipts))) if receipts else []
    if sources:
        analysis = WindowAnalysis(sources, receipts, run, report_root, adaptive.COLLECTION_NAME)
        analysis.audit()
        for region in analysis.regions:
            region["properties"]["partition"] = "development"
        quality = run / "quality.json"
        save_json(quality, {
            "sources": sources, "regions": analysis.regions,
            "quality_rows": analysis.quality_rows, "composite_rows": analysis.composite_rows,
            "pixel_paths": {k: str(v) for k, v in analysis.pixel_rows.paths.items()},
        })
        window_path = external.select(quality, report_root)
        from crop_pipeline.sources.timing_report import apply_demo_timing
        window_path = apply_demo_timing(window_path, report_root)
        windows = json.loads(window_path.read_text())
        fixed = {r["partition_group"] for r in windows["fixed"]}
        aligned = {r["partition_group"] for r in windows["aligned"]}
        both_locations = {external.pixel_key(r) for r in windows["fixed"]} & {
            external.pixel_key(r) for r in windows["aligned"]}
        matched = {key[0] for key in both_locations}
        for crop in declared_2025.CROPS:
            groups = {r["properties"]["partition_group"] for r in analysis.regions
                      if r["properties"]["crop"] == crop}
            passes = {r["partition_group"] for r in analysis.quality_rows
                      if r["crop"] == crop and r["status"] == "quality_pass"}
            rows.append({"crop": crop, "downloaded": len(groups), "imagery_pass": len(groups & passes),
                         "fixed": len(groups & fixed), "aligned": len(groups & aligned),
                         "matched": len(groups & matched)})
        seasons.write_records(run / "quality_failures.csv", [
            r for r in analysis.quality_rows if r["status"] != "quality_pass"])
    else:
        rows = [{"crop": crop, "downloaded": 0, "imagery_pass": 0, "fixed": 0,
                 "aligned": 0, "matched": 0} for crop in declared_2025.CROPS]
    for row in rows:
        row["requested"] = sum(crop == row["crop"] for crop in requested.values())
        row["awaiting_completed_batch"] = max(0, row["requested"] - row["downloaded"])
    seasons.write_records(run / "progress.csv", rows)
    save_json(run / "batch_states.json", states)
    return run, rows, states

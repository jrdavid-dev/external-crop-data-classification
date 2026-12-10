"""Collect small parcel batches and top up from measured, quality-passing windows."""
import json
import math
from collections import Counter, defaultdict, deque
from pathlib import Path

from shapely.geometry import shape

from crop_pipeline.common import save_json
from crop_pipeline.source_workflow import ROUND_PARCELS_PER_CROP
from crop_pipeline.sources import annual, sampling
from crop_pipeline.windows.seasons import file_sha256

COLLECTION_NAME = "collection_campaigns"
# Keep the legacy policy key stable: changing it would create another campaign
# and abandon existing locked partitions. Source notebooks use the shared round
# limit through prepare_round_batches instead.
DEFAULT_POLICY = {
    "version": 1, "seed": 42, "candidate_parcels_per_crop_per_source": 25,
    "pixels_per_parcel": 20,
    "targets": {"train": {"pixels": 1200, "parcels": 60},
                "validation": {"pixels": 400, "parcels": 20},
                "test": {"pixels": 400, "parcels": 20}},
}


def policy_key(policy):
    from crop_pipeline.imagery.batch_export import content_key
    if set(policy["targets"]) != {"train", "validation", "test"}:
        raise ValueError("Provide train, validation and test targets")
    if any(type(v) is not int or v <= 0 for v in [policy["pixels_per_parcel"],
            policy["candidate_parcels_per_crop_per_source"],
            *[v for target in policy["targets"].values() for v in target.values()]]):
        raise ValueError("Sampling targets and batch sizes must be positive integers")
    return content_key(policy)[:12]


def root(report_folder, policy=None):
    policy = policy or DEFAULT_POLICY
    return Path(report_folder).parent / COLLECTION_NAME / policy_key(policy)


def read_json(path, default):
    return json.loads(Path(path).read_text()) if Path(path).exists() else default


def partition_for(key, seed=42):
    bucket = int(sampling.stable_rank(key, seed)[:12], 16) % 100
    return "train" if bucket < 60 else "validation" if bucket < 80 else "test"


def physical_key(source, properties):
    return "|".join((source, str(properties.get("country", "")),
                     str(properties.get("parcel_id") or properties["partition_group"])))


def prepare_batch(source, features, archive_root, report_folder, provenance,
                  inward_buffer_metres=10, policy=None, batch_label=None, round_parcels_per_crop=None, candidate_crops=None,
                  count_existing_round=True, require_full_batch=False, eligible_groups=None, ignore_target_feedback=False):
    """Select references before rasterization. Re-running a round selects the same parcels."""
    policy = policy or DEFAULT_POLICY
    candidate_crops = set(annual.TARGET_CROPS if candidate_crops is None else candidate_crops)
    if not candidate_crops or candidate_crops - set(annual.TARGET_CROPS):
        raise ValueError("Provide known candidate crops")
    campaign = root(report_folder, policy)
    campaign.mkdir(parents=True, exist_ok=True)
    save_json(campaign / "policy.json", policy)
    feedback = read_json(campaign / "feedback.json", {})
    round_number = feedback.get("next_round", 1)
    if round_parcels_per_crop is not None and (type(round_parcels_per_crop) is not int or round_parcels_per_crop <= 0):
        raise ValueError("round_parcels_per_crop must be a positive integer")
    if batch_label is not None and (not batch_label or not all(c.isalnum() or c in "_-" for c in batch_label)):
        raise ValueError("Use letters, digits, underscores or hyphens in a batch label")
    folder = campaign / "rounds" / f"{round_number:04d}" / (f"{source}_{batch_label}" if batch_label else source)
    selection_path = folder / "selection.json"
    selected = read_json(selection_path, None)
    groups = defaultdict(list)
    for feature in features:
        p = feature["properties"]
        if p.get("crop") in candidate_crops and p.get("source_split", "train") == "train":
            groups[p["partition_group"]].append(feature)
    new_selection = selected is None
    if new_selection:
        previous = [read_json(path, {}) for path in campaign.glob("rounds/*/*/selection.json")
                    if read_json(path, {}).get("source") == source]
        seen = {key for selection in previous for key in selection.get("physical_keys", [])}
        round_counts = Counter(groups[group][0]["properties"]["crop"]
            for selection in previous if count_existing_round and selection.get("round") == round_number
            for group in selection.get("groups", []) if group in groups)
        candidates = defaultdict(lambda: defaultdict(list))
        unique_physical = set()
        for group in sorted(groups, key=lambda key: sampling.stable_rank(key, policy["seed"])):
            if eligible_groups is not None and group not in eligible_groups:
                continue
            p = groups[group][0]["properties"]
            if len({f["properties"]["crop"] for f in groups[group]}) != 1:
                continue
            key = physical_key(source, p)
            if key in seen or key in unique_physical:
                continue
            unique_physical.add(key)
            partition = "test" if policy.get("test_source") == source else partition_for(key, policy["seed"])
            deficit = feedback.get("counts", {}).get(p["crop"], {}).get(partition)
            if not ignore_target_feedback and (feedback.get("targets_met") or (deficit and deficit["target_met"])):
                continue
            centre = shape(groups[group][0]["geometry"]).representative_point()
            stratum = (str(p.get("country", "")), str(p.get("year", "")),
                       math.floor(centre.x * 2), math.floor(centre.y * 2))
            candidates[p["crop"]][stratum].append((group, key, partition))
        chosen = []
        for crop in annual.TARGET_CROPS:
            limit = (max(0, round_parcels_per_crop - round_counts[crop]) if round_parcels_per_crop is not None
                     else policy["candidate_parcels_per_crop_per_source"])
            queues = [deque(candidates[crop][key]) for key in sorted(candidates[crop],
                       key=lambda key: sampling.stable_rank(str(key), policy["seed"]))]
            while queues and sum(item[3] == crop for item in chosen) < limit:
                queue = queues.pop(0)
                group, key, partition = queue.popleft()
                chosen.append((group, key, partition, crop))
                if queue:
                    queues.append(queue)
        counts = Counter(item[3] for item in chosen)
        short = require_full_batch and any(counts[crop] != round_parcels_per_crop for crop in candidate_crops)
        if short:
            print(f"{source}: batch held for balance. "
                  + ", ".join(f"{crop} {counts[crop]}/{round_parcels_per_crop}" for crop in sorted(candidate_crops)))
            chosen = []
        selected = {"round": round_number, "source": source, "policy": policy,
                    "groups": [item[0] for item in chosen],
                    "physical_keys": [item[1] for item in chosen],
                    "assignments": {item[0]: item[2] for item in chosen},
                    "status": "selected" if chosen else "targets_met" if feedback.get("targets_met") else "no_candidates_for_deficits"}
        if not require_full_batch or not chosen:
            save_json(selection_path, selected)
    if set(selected["groups"]) - groups.keys():
        raise ValueError("Selected reference parcels changed; use a new campaign")
    selected_features = [f for group in selected["groups"] for f in groups[group]]
    context = {"campaign": str(campaign), "folder": str(folder), "round": round_number,
               "source": source, "policy": policy,
               "report_folder": str(folder / "inventory"),
               "annual_tif_root": str(Path(archive_root).parent / "annual_sentinel2_imagery"),
               "candidate_parcels": len(selected["groups"]), "selection_status": selected["status"]}
    if not (require_full_batch and new_selection and selected_features):
        save_json(folder / "context.json", context)
    if not selected_features:
        print(f"{source}: no new eligible candidates for this batch.")
        return None, context
    archive_batch_root = Path(archive_root) / COLLECTION_NAME / campaign.name / f"round_{round_number:04d}"
    if batch_label:
        archive_batch_root /= batch_label
    plan = annual.prepare_source(source, features, archive_batch_root, provenance,
                                 inward_buffer_metres=inward_buffer_metres,
                                 candidate_groups=selected["groups"])
    if require_full_batch and new_selection:
        planned = {region["properties"]["partition_group"]
                   for inputs in plan["years"].values() for region in annual.read_regions(inputs)}
        if planned != set(selected["groups"]):
            print(f"{source}: batch held because some selected parcels have no eligible imagery tiles.")
            status = "no_candidates_for_deficits"
            selected.update(groups=[], physical_keys=[], assignments={}, status=status)
            context.update(candidate_parcels=0, selection_status=status)
            save_json(selection_path, selected)
            save_json(folder / "context.json", context)
            return None, context
        save_json(selection_path, selected)
    context["plan_path"] = str(Path(plan["run_folder"]) / "collection_plan.json")
    save_json(folder / "context.json", context)
    print(f"Adaptive round {round_number}: {len(selected['groups'])} {source} candidate parcels; "
          "annual histories retained, usable targets checked after four-month selection.")
    return plan, context


def collect_batch(plan, context, project, enabled=False, authenticate=False, **kwargs):
    folder = Path(context["folder"])
    state_path = folder / "state.json"
    # Offline inspection must not erase the operational state of launched work.
    # In particular, replacing pending_retry with disabled would let notebook 04
    # overlook unfinished jobs. A new preparation can still record its disabled state.
    if enabled and kwargs.get("submit_only") and read_json(state_path, {}).get("status") == "completed":
        return read_json(state_path, {})
    persist_state = enabled or not state_path.exists()
    if plan is None:
        result = {"status": "skipped", "reason": context["selection_status"]}
        if persist_state:
            save_json(state_path, result)
        return result
    result = annual.collect_source(plan, Path(context["report_folder"]), project,
        enabled=enabled, authenticate=authenticate, archive_format="pixel_tables",
        collection_backend="batch", **kwargs)
    if result["status"] == "completed":
        pending = {**result, "status": "pending_retry", "reason": "annual_tiff_publication_pending"}
        # Keep assessment blocked even if this process stops during local publication.
        save_json(state_path, pending)
        try:
            bundle = read_json(result["registry"], {})
            from crop_pipeline.imagery import annual_tif
            for handoff in bundle["handoffs"]:
                manifest_path = Path(handoff["path"])
                manifest = read_json(manifest_path, {})
                output_root = Path(context["annual_tif_root"]) / context["source"] / str(manifest["year"]) / Path(context["campaign"]).name / f"round_{context['round']:04d}"
                index = annual_tif.export_source(manifest, output_root)
                manifest.update(adaptive_collection=COLLECTION_NAME, adaptive_round=context["round"],
                                annual_tif_index=index, annual_tif_root=str(output_root.resolve()))
                save_json(manifest_path, manifest)
                handoff["sha256"] = file_sha256(manifest_path)
            save_json(Path(result["registry"]), bundle)
            save_json(folder / "completed.json", {"source": context["source"], "round": context["round"],
                                                   "handoffs": bundle["handoffs"]})
        except Exception as error:
            save_json(state_path, {**pending, "reason": "annual_tiff_publication_failed",
                                   "error": str(error)})
            raise
        save_json(state_path, result)
    elif persist_state:
        save_json(state_path, result)
    return result


def resolve_collection(report_folder, policy=None):
    campaign = root(report_folder, policy)
    pending = [path for path in campaign.glob("rounds/*/*/state.json")
               if read_json(path, {}).get("status") not in {"completed", "disabled", "skipped"}]
    if pending:
        raise RuntimeError("Finish the current candidate batches before window assessment: " + ", ".join(map(str, pending)))
    records = registered_handoffs(campaign)
    if not records:
        raise FileNotFoundError("Run source notebooks to complete a small adaptive candidate batch first")
    from crop_pipeline.imagery.batch_export import content_key
    return [Path(record["path"]) for record in records], f"{COLLECTION_NAME}_{policy_key(policy or DEFAULT_POLICY)}_{content_key(records)[:12]}"


def registered_handoffs(campaign):
    """Read verified completed handoffs even while new collection is pending."""
    records = [record for path in sorted(campaign.glob("rounds/*/*/completed.json"))
               for record in read_json(path, {})["handoffs"]]
    for record in records:
        if file_sha256(Path(record["path"])) != record["sha256"]:
            raise ValueError("Adaptive handoff changed after registration")
    return records


def assignments(report_folder, policy=None):
    result = {}
    for path in root(report_folder, policy).glob("rounds/*/*/selection.json"):
        for group, partition in read_json(path, {})["assignments"].items():
            if group in result and result[group] != partition:
                raise ValueError("A reserved parcel partition changed")
            result[group] = partition
    return result


def select_usable(reference_rows, estimated_rows, report_folder, policy=None):
    """Count complete windows only, cap pixels per parcel, preserve locked evaluation groups."""
    policy = policy or DEFAULT_POLICY
    campaign = root(report_folder, policy)
    locked = assignments(report_folder, policy)
    from crop_pipeline.windows import seasons
    by_group = defaultdict(list)
    seen = set()
    # Reference-supported observations take precedence at an identical location.
    for origin, rows in [("reference", reference_rows), ("estimated", estimated_rows)]:
        for row in sorted(rows, key=lambda row: sampling.stable_rank(str(sampling.pixel_location(row)), policy["seed"])):
            if origin == "estimated" and not seasons.timing_is_qualified(row):
                continue
            group = row["partition_group"]
            if group not in locked:
                raise ValueError("Usable parcel is absent from the locked candidate assignments")
            location = sampling.pixel_location(row)
            if location in seen:
                continue
            seen.add(location)
            by_group[group].append((origin, row))
    counts = {crop: {partition: {"pixels": 0, "parcels": 0, "target_met": False}
                    for partition in policy["targets"]} for crop in annual.TARGET_CROPS}
    selected = {"reference": [], "estimated": []}
    for group in sorted(by_group, key=lambda group: sampling.stable_rank(group, policy["seed"])):
        partition = locked[group]
        rows = by_group[group]
        crop = rows[0][1]["crop"]
        if len({row["crop"] for _, row in rows}) != 1:
            raise ValueError("A parcel has conflicting crop labels")
        status, target = counts[crop][partition], policy["targets"][partition]
        remaining = target["pixels"] - status["pixels"]
        # Keep at least one pixel from additional groups if parcel diversity is still deficient.
        take = min(policy["pixels_per_parcel"], len(rows), max(remaining, 1 if status["parcels"] < target["parcels"] else 0))
        if take:
            for origin, row in rows[:take]:
                selected[origin].append(row)
            status["pixels"] += take
            status["parcels"] += 1
    for crop, partitions in counts.items():
        for partition, status in partitions.items():
            target = policy["targets"][partition]
            status.update(pixel_deficit=max(0, target["pixels"] - status["pixels"]),
                          parcel_deficit=max(0, target["parcels"] - status["parcels"]))
            status["target_met"] = not status["pixel_deficit"] and not status["parcel_deficit"]
    completed = [read_json(path, {})["round"] for path in campaign.glob("rounds/*/*/completed.json")]
    feedback = {"policy": policy, "counts": counts,
                "targets_met": all(status["target_met"] for partitions in counts.values() for status in partitions.values()),
                "next_round": max(completed, default=0) + 1,
                "rule": "Complete quality-passing four-month pixels only; no model/test scores used for top-ups"}
    save_json(campaign / "feedback.json", feedback)
    save_json(campaign / "locked_split.json", {"kind": "exploratory_existing_source_parcel_evaluation", "group_assignments": locked})
    print("Usable sample counts after four-month quality checks:")
    for crop, partitions in counts.items():
        for partition, status in partitions.items():
            target = policy["targets"][partition]
            print(f"  {crop} {partition}: {status['pixels']}/{target['pixels']} pixels, "
                  f"{status['parcels']}/{target['parcels']} parcels")
    print("Targets met:", feedback["targets_met"], "Next candidate round:", feedback["next_round"])
    return selected["reference"], selected["estimated"], [
        {"crop": crop, "partition": partition, **status}
        for crop, partitions in counts.items() for partition, status in partitions.items()]


def require_targets(report_folder, policy=None):
    feedback = read_json(root(report_folder, policy) / "feedback.json", {})
    if not feedback.get("targets_met"):
        raise RuntimeError("Usable training/validation/test targets are not met. Run source notebooks for deficit crops, then rerun notebook 04.")
    return root(report_folder, policy) / "locked_split.json"


def prepare_round_batches(source, features, archive_root, report_folder, provenance,
                          parcels_per_crop=ROUND_PARCELS_PER_CROP, inward_buffer_metres=10, candidate_crops=None,
                          extra_batches=0, policy=None, require_full_batch=False,
                          development_top_up=None, top_up_number=1, ignore_target_feedback=False):
    """Resume saved plans and optionally add numbered batches in the current round."""
    if type(extra_batches) is not int or extra_batches < 0:
        raise ValueError("extra_batches must be a nonnegative integer")
    campaign = root(report_folder, policy)
    round_number = read_json(campaign / "feedback.json", {}).get("next_round", 1)
    round_folder = campaign / "rounds" / f"{round_number:04d}"
    label = None if policy and policy.get("test_source") == source else f"overnight_{parcels_per_crop}"

    if type(top_up_number) is not int or top_up_number < 1 or (top_up_number > 1 and development_top_up is None):
        raise ValueError("A top-up number must be a positive integer for a development top-up")
    eligible_groups = None
    if development_top_up is not None:
        if extra_batches or policy and policy.get("test_source"):
            raise ValueError("Use one development-only batch per top-up")
        if not development_top_up or any(
            crop not in annual.TARGET_CROPS or not splits or set(splits) - {"train", "validation"}
            for crop, splits in development_top_up.items()
        ):
            raise ValueError("Top-ups need known crops and training or validation splits")
        if candidate_crops is not None and set(candidate_crops) != set(development_top_up):
            raise ValueError("Candidate crops must match the development top-up")
        candidate_crops = tuple(development_top_up)
        scope = ("_".join((crop, *sorted(splits))) for crop, splits in sorted(development_top_up.items()))
        label = "matched_top_up_" + "_".join(scope)
        if top_up_number > 1:
            label += f"_{top_up_number:04d}"
        seed = (policy or DEFAULT_POLICY)["seed"]
        eligible_groups = set()
        for feature in features:
            properties = feature["properties"]
            splits = development_top_up.get(properties.get("crop"), ())
            if splits and partition_for(physical_key(source, properties), seed) in splits:
                eligible_groups.add(properties["partition_group"])
        from crop_pipeline.cabbage_test_check import discover
        from crop_pipeline.sources import test_cohort

        test_sources = [entry for cohort in discover(report_folder) for entry in cohort["sources"]]
        _, overlaps = test_cohort.exclude_overlap(
            (feature for feature in features if feature["properties"]["partition_group"] in eligible_groups),
            test_cohort.source_footprints(test_sources),
        )
        eligible_groups.difference_update(overlaps)
        print(f"Development top-up: {len(overlaps)} candidate groups overlap saved test footprints.")
        if source == "eurocrops":
            from crop_pipeline.sources import pilot_sources

            # Dutch fields can recur under different identifiers in yearly tables.
            prior_paths = list(dict.fromkeys(
                Path(record["path"]) for record in registered_handoffs(campaign)
            ))
            prior_sources = pilot_sources.load_sources(prior_paths) if prior_paths else []
            _, repeated = test_cohort.exclude_overlap(
                (feature for feature in features if feature["properties"]["partition_group"] in eligible_groups),
                test_cohort.source_footprints(prior_sources),
            )
            eligible_groups.difference_update(repeated)
            print(f"EuroCrops top-up: {len(repeated)} candidate groups overlap saved development footprints.")

    def selection_folder(batch_label):
        return round_folder / (f"{source}_{batch_label}" if batch_label else source)

    def expand_empty_selection(batch_label):
        selection = read_json(selection_folder(batch_label) / "selection.json", {})
        if selection.get("status") != "no_candidates_for_deficits":
            return batch_label
        prefix = f"{batch_label or 'initial'}_refs_"
        for path in sorted(round_folder.glob(f"{source}_{prefix}*/selection.json")):
            if read_json(path, {}).get("groups"):
                return path.parent.name.removeprefix(f"{source}_")
        from crop_pipeline.imagery.batch_export import content_key
        pool = sorted({physical_key(source, feature["properties"]) for feature in features
                       if feature["properties"].get("source_split", "train") == "train"
                       and feature["properties"].get("crop") in (candidate_crops or annual.TARGET_CROPS)
                       and (eligible_groups is None or feature["properties"]["partition_group"] in eligible_groups)})
        return f"{prefix}{content_key(pool)[:8]}"

    label = expand_empty_selection(label)
    extension_folder = selection_folder(label)
    batches = []
    for path in sorted(round_folder.glob("*/context.json")):
        context = read_json(path, {})
        if context.get("source") != source or (
                development_top_up is not None and path.parent != extension_folder):
            continue
        state = read_json(path.parent / "state.json", {})
        if state.get("status") in {"completed", "skipped"} and path.parent != extension_folder:
            continue
        if not context.get("candidate_parcels") and not context.get("plan_path"):
            batches.append((None, context))
            continue
        plan_path = context.get("plan_path")
        if not plan_path and state.get("retry_queue"):
            plan_path = str(Path(state["retry_queue"]).parents[2] / "collection_plan.json")
        if not plan_path:
            # A prepared batch may have been interrupted before its first collection pass.
            configuration = read_json(path.parent / "selection.json", {})
            wanted = set(configuration.get("groups", []))
            for candidate in (Path(archive_root) / COLLECTION_NAME / campaign.name / f"round_{round_number:04d}").glob(
                    f"**/{source}/runs/{annual.COLLECTION_NAME}/*/collection_plan.json"):
                saved = read_json(candidate.parent / "run_configuration.json", {})
                if set(saved.get("candidate_groups", [])) == wanted:
                    plan_path = str(candidate)
                    break
        if not plan_path or not Path(plan_path).is_file():
            raise ValueError(f"Cannot resume the existing batch in {path.parent}; its saved plan is missing")
        saved_plan = read_json(plan_path, {})
        from crop_pipeline.sources import preparation_cache
        run_folder = Path(saved_plan["run_folder"])
        if saved_plan.get("years") and preparation_cache.load_prepared(run_folder) is None:
            configuration = read_json(run_folder / "run_configuration.json", {})
            from crop_pipeline.sources import annual_identity
            original_planner = configuration.get("planning_sha256") or annual_identity.LEGACY_PLANNERS.get(configuration.get("helper_sha256"))
            if original_planner != annual_identity.planning_fingerprint(Path(annual.__file__)):
                raise ValueError("Saved masks need the original planner for repair; existing jobs were preserved.")
            import hashlib
            # Older JECAM plans were built from references screened against
            # local development data. Recreate that exact input if masks need repair.
            excluded = set(configuration["provenance"].get("excluded_overlap_groups", []))
            original_features = [feature for feature in features
                                 if feature["properties"]["partition_group"] not in excluded]
            current = [feature for feature in original_features
                       if feature["properties"].get("crop") in annual.TARGET_CROPS]
            footprint_hash = hashlib.sha256(json.dumps(current, sort_keys=True).encode()).hexdigest()
            if configuration.get("footprints_sha256") != footprint_hash:
                raise ValueError("Saved masks need repair but the reference inventory changed. Restore the original references; existing jobs were preserved.")
            repaired = annual.prepare_source(source, original_features, run_folder.parents[3],
                configuration["provenance"], inward_buffer_metres=configuration["inward_buffer_metres"],
                tile_pixels=configuration["tile_pixels"], candidate_groups=configuration.get("candidate_groups"))
            if Path(repaired["run_folder"]) != run_folder:
                raise ValueError("Mask repair requires the original planner/recipe; existing jobs were preserved.")
            saved_plan = repaired
        if saved_plan.get("source", source) != source:
            raise ValueError(f"Saved plan source differs in {path.parent}; existing jobs were preserved")
        # A selected round is immutable. Resume its original plan/provenance rather
        # than generating another archive when notebook orchestration changes.
        batches.append((saved_plan, context))
    resumed_folders = {Path(context["folder"]) for _, context in batches}
    if extension_folder in resumed_folders:
        print(f"Round {round_number}: resuming saved {source} selections and original collection plans.")
    else:
        batches.append(prepare_batch(source, features, archive_root, report_folder, provenance,
            inward_buffer_metres=inward_buffer_metres, batch_label=label, policy=policy,
            round_parcels_per_crop=parcels_per_crop, candidate_crops=candidate_crops,
            require_full_batch=require_full_batch, ignore_target_feedback=ignore_target_feedback,
            count_existing_round=development_top_up is None, eligible_groups=eligible_groups))
    for index in range(1, extra_batches + 1):
        batch_label = expand_empty_selection(f"extra_{index:04d}")
        folder = selection_folder(batch_label)
        if folder in resumed_folders or read_json(folder / "state.json", {}).get("status") in {"completed", "skipped"}:
            continue
        plan, context = prepare_batch(source, features, archive_root, report_folder, provenance,
            inward_buffer_metres=inward_buffer_metres, batch_label=batch_label, policy=policy,
            round_parcels_per_crop=parcels_per_crop, candidate_crops=candidate_crops,
            count_existing_round=False, require_full_batch=require_full_batch,
            ignore_target_feedback=ignore_target_feedback)
        batches.append((plan, context))
        if plan is None:
            break
    print(f"Round {round_number}: up to {parcels_per_crop} candidates per crop in each new batch. "
          f"Resume/submit {len(batches)} batches.")
    return batches


def collect_batches(batches, project, enabled=False, authenticate=False, **kwargs):
    """Collect/submit every active batch once; never wait overnight inside this call."""
    results = []
    authenticate_next = authenticate
    for plan, context in batches:
        result = collect_batch(plan, context, project, enabled=enabled,
                               authenticate=authenticate_next and plan is not None, **kwargs)
        if plan is not None:
            authenticate_next = False
        results.append({"batch": Path(context["folder"]).name, "result": result})
    states = [entry["result"]["status"] for entry in results]
    status = ("disabled" if not enabled else "completed"
              if all(state in {"completed", "skipped"} for state in states) else "pending_retry")
    return {"status": status, "batches": results,
            "progress_by_year": {f"{entry['batch']}/{year}": progress
                for entry in results for year, progress in entry["result"].get("progress_by_year", {}).items()}}

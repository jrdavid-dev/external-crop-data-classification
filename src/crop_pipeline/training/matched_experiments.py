"""Development comparisons and spatially separated primary-test adaptation."""

from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path
import platform

from pyproj import Transformer
from scipy.spatial import cKDTree
from shapely import union_all
from shapely.geometry import shape
from shapely.strtree import STRtree
from sklearn.base import clone
from sklearn.model_selection import GroupShuffleSplit

from crop_pipeline import preprocessing_workflow
from crop_pipeline.common import save_json
from crop_pipeline.paoay.predictions import load_classifier
from crop_pipeline.sources import adaptive, sampling, test_cohort
from crop_pipeline.training import (
    classifier_comparison, geographic_validation, model_comparisons,
    model_followups, notebook_workflow as workflow, source_holdout,
)
from crop_pipeline.windows import seasons


def baseline_inputs(repository, scores_handoff):
    scores_path, scores = workflow._verify(
        workflow._input(repository, scores_handoff, "testing", "scores"), "scores")
    if scores.get("population") != "primary":
        raise ValueError("Run Testing 01 on the matched main test set before the experiments")
    models_path = Path(scores["models_handoff"])
    if seasons.file_sha256(models_path) != scores["models_handoff_sha256"]:
        raise ValueError("The frozen baseline changed after testing")
    models_path, models = workflow._verify(models_path, "models_stage")
    training_path, _ = workflow._verify(models["training_handoff"], "training")
    development = workflow._read(training_path.parent / "features_development.json")
    test = workflow._read(scores_path.parent / "features_test.json")
    index = workflow._read(models_path.parent / "models.json")
    for data in (development, test):
        source_holdout.require_matching(data["rows"])
    return scores_path, development, test, index


def comparison_inputs(models_path, training_path):
    package = Path(__file__).resolve().parents[1]
    return {
        "models_sha256": seasons.file_sha256(models_path),
        "training_sha256": seasons.file_sha256(training_path),
        "code": {str(path.relative_to(package)): seasons.file_sha256(path)
                 for path in sorted(package.rglob("*.py"))},
        "runtime": {
            "python": platform.python_version(), "system": platform.system(), "machine": platform.machine(),
            **{name: version(name) for name in ("numpy", "scipy", "scikit-learn", "xgboost", "joblib")},
        },
    }


def saved_comparison(repository, inputs):
    folder = Path(repository) / "pipeline_outputs" / "matched_experiments"
    for path in sorted(folder.glob("run_*/comparisons.json")):
        try:
            data = workflow._read(path)
            if data.get("comparison_inputs") == inputs:
                receipt, _ = workflow._verify(path, "comparisons")
                return receipt
        except (OSError, ValueError):
            # Old or damaged runs are preserved. Only sealed outputs can be reused.
            continue
    return None


def compare(repository, scores_handoff=None, *, use_dtw=False, reuse=True, progress=None):
    """Tune on geographic development folds and compare on locked validation."""
    def report(message):
        if progress is not None:
            progress(message)

    if use_dtw and not scores_handoff:
        from crop_pipeline.training import dtw_workflow

        models_path, models = workflow._verify(workflow._input(repository, None, "training", "models"), "models_stage")
        training_path, training = workflow._verify(models["training_handoff"], "training")
        if not training.get("dtw_handoff"):
            raise ValueError("Run Training 01 and 02 with the default DTW split before Training 03")
        inputs = comparison_inputs(models_path, training_path)
        if reuse:
            saved = saved_comparison(repository, inputs)
            if saved is not None:
                report(f"Reusing verified model comparison: {saved.parent.name}")
                return saved
        development = workflow._read(training_path.parent / "features_development.json")
        selected = workflow._read(training_path.parent / "parcel_selection.json")
        dtw_workflow.verify_partition(development, selected, {"train", "validation"})
        index = workflow._read(models_path.parent / "models.json")
        test = None
        provenance = {"models_handoff": str(models_path), "training_handoff": str(training_path),
                      "dtw_handoff": training["dtw_handoff"], "comparison_inputs": inputs}
    else:
        scores_path, development, test, index = baseline_inputs(repository, scores_handoff)
        provenance = {"baseline_scores": str(scores_path)}
    workflow._check_development(development)
    results = {}
    for cohort in model_comparisons.COHORTS:
        window = {"fixed_matched": "Fixed matched", "aligned_matched": "Green-up matched"}[cohort]
        report(f"{window} · Preparing geographic folds")
        baseline, recipe = load_classifier(index[cohort]["path"])
        columns = recipe["feature_columns"]
        rows = development["rows"][cohort]
        train = [row for row in rows if row["partition"] == "train"]
        validation = [row for row in rows if row["partition"] == "validation"]
        setting, cv = model_followups.select_settings(
            baseline, train, columns, list(geographic_validation.spatial_folds(train)),
            progress=lambda message: report(f"{window} · {message}"))
        tuned = clone(baseline).set_params(**model_followups.TUNING_CANDIDATES[setting])
        report(f"{window} · Fitting tuned Random Forest ({setting})")
        tuned_model = model_comparisons.fit(tuned, train, columns)
        report(f"{window} · Fitting RBF SVM")
        svm = classifier_comparison.fit_classifier(
            "rbf_svm", {"C": 1.0, "gamma": 1 / len(columns)}, train, columns)
        report(f"{window} · Fitting XGBoost")
        xgb = classifier_comparison.fit_classifier(
            "xgboost", {"max_depth": 4, "learning_rate": .05, "n_estimators": 150}, train, columns)
        models = {"baseline_rf": baseline, "tuned_rf": tuned_model, "rbf_svm": svm, "xgboost": xgb}
        results[cohort] = {"selected_rf_setting": setting, "training_cv": cv, "validation": {}}
        test_rows = source_holdout.checked_rows(test["rows"][cohort], True) if test is not None else []
        if test is not None:
            results[cohort]["exploratory_primary_test"] = {}
        for name, model in models.items():
            report(f"{window} · Scoring {name} on validation")
            metrics, predictions = source_holdout.parcel_metrics(model, validation, columns)
            results[cohort]["validation"][name] = {"metrics": metrics, "predictions": predictions}
            if test_rows:
                metrics, predictions = source_holdout.parcel_metrics(model, test_rows, columns)
                results[cohort]["exploratory_primary_test"][name] = {
                    "metrics": metrics, "predictions": predictions}
    output = workflow._new_run(repository, "matched_experiments")
    save_json(output / "validation_comparisons.json", results)
    return workflow._seal(output, "comparisons", **provenance)


def spatial_blocks(parcels, footprints):
    """Keep intersecting or nearby fields and repeated source identities together."""
    groups = sorted(parcels)
    positions = {group: i for i, group in enumerate(groups)}
    parents = list(range(len(groups)))

    def root(index):
        while parents[index] != index:
            index = parents[index]
        return index

    def join(left, right):
        parents[root(right)] = root(left)

    geometries = defaultdict(list)
    identities = {}
    for feature in footprints:
        props = feature["properties"]
        group = props["partition_group"]
        if group not in positions:
            continue
        crop, source = parcels[group]
        geometry = shape(feature["geometry"])
        if geometry.is_empty or not geometry.is_valid or props["crop"] != crop:
            raise ValueError(f"Invalid original reference footprint for {group}")
        geometries[group].append(geometry)
        key = adaptive.physical_key(source, props)
        if source == test_cohort.KENYA_CABBAGE:
            key = (source, props.get("footprint_group") or group)
        index = positions[group]
        join(index, identities.setdefault(key, index))
    if geometries.keys() != positions.keys():
        raise ValueError("Original footprints are required for every matched main test parcel")
    shapes = [union_all(geometries[group]) for group in groups]
    for left, right in STRtree(shapes).query(shapes, predicate="intersects").T:
        join(left, right)
    to_metres = Transformer.from_crs("EPSG:4979", "EPSG:4978", always_xy=True)
    centers = [to_metres.transform(geometry.centroid.x, geometry.centroid.y, 0) for geometry in shapes]
    for left, right in sorted(cKDTree(centers).query_pairs(500)):
        join(left, right)
    return groups, [int(root(index)) for index in range(len(groups))]


def adaptation_split(parcels, footprints):
    groups, blocks = spatial_blocks(parcels, footprints)
    totals = Counter(parcels.values())
    best = None
    for add, held in GroupShuffleSplit(n_splits=512, train_size=.25, random_state=42).split(groups, groups=blocks):
        added = Counter(parcels[groups[i]] for i in add)
        holdout = totals - added
        if any({crop for crop, _ in counts} != set(source_holdout.CROPS) for counts in (added, holdout)):
            continue
        if test_cohort.KENYA_CABBAGE not in {source for _, source in holdout}:
            continue
        missing_kenya = test_cohort.KENYA_CABBAGE not in {source for _, source in added}
        imbalance = sum(abs(added[key] / count - .25) for key, count in totals.items())
        rank = (missing_kenya, imbalance)
        if best is None or rank < best[0]:
            best = rank, {groups[i] for i in add}
    if best is None:
        raise ValueError("No spatially separated split preserves all crops and Kenya holdout coverage")
    return {group: {"partition": "adaptation" if group in best[1] else "held_out",
                    "block": block, "crop": parcels[group][0], "test_cohort": parcels[group][1]}
            for group, block in zip(groups, blocks, strict=True)}


def adapt(repository, scores_handoff=None):
    """Compare frozen, development-plus-adaptation, and adaptation-only forests."""
    scores_path, development, test, index = baseline_inputs(repository, scores_handoff)
    quality_path = preprocessing_workflow.verify(test["quality"], "quality")
    source_holdout.checked_rows(test["rows"]["fixed_matched"], True)
    parcels = {row["partition_group"]: (row["crop"], row.get("test_cohort", "jecam"))
               for row in test["rows"]["fixed_matched"]}
    population = {source for _, source in parcels.values()}
    if population != test_cohort.PRIMARY_TEST_COHORTS:
        raise ValueError("Adaptation requires matched parcels from both JECAM and Kenya")
    quality = workflow._read(quality_path)
    primary = [source for source in quality["sources"]
               if source.get("test_cohort") == test_cohort.KENYA_CABBAGE
               or test_cohort.source_role(source["source_name"]) == test_cohort.TEST
               and not source.get("test_cohort")]
    split = adaptation_split(parcels, test_cohort.source_footprints(primary))
    results = {}
    for cohort in model_comparisons.COHORTS:
        baseline, recipe = load_classifier(index[cohort]["path"])
        columns = recipe["feature_columns"]
        train = [row for row in development["rows"][cohort] if row["partition"] == "train"]
        rows = test["rows"][cohort]
        if any(parcels[row["partition_group"]] != (row["crop"], row.get("test_cohort", "jecam")) for row in rows):
            raise ValueError("Matched test labels or cohorts differ between windows")
        added = [row for row in rows if split[row["partition_group"]]["partition"] == "adaptation"]
        held = [row for row in rows if split[row["partition_group"]]["partition"] == "held_out"]
        development_groups = {row["partition_group"] for row in development["rows"][cohort]}
        if development_groups & parcels.keys():
            raise ValueError("Primary test parcels overlap development")
        if {sampling.pixel_location(row) for row in train + added} & {sampling.pixel_location(row) for row in held}:
            raise ValueError("Fitting and holdout pixels share a location")
        models = {
            "frozen_development_only": baseline,
            "development_plus_adaptation": model_comparisons.fit(baseline, train + added, columns),
            "adaptation_only": model_comparisons.fit(baseline, added, columns),
        }
        results[cohort] = {}
        for name, model in models.items():
            metrics, predictions = source_holdout.parcel_metrics(model, held, columns)
            for row in predictions:
                row["test_cohort"] = split[row["partition_group"]]["test_cohort"]
            results[cohort][name] = {"metrics": metrics, "predictions": predictions}
    output = workflow._new_run(repository, "matched_experiments")
    save_json(output / "parcel_split.json", split)
    save_json(output / "adaptation_scores.json", results)
    return workflow._seal(output, "adaptation", baseline_scores=str(scores_path))


def compare_adaptation_weights(repository, adaptation_handoff):
    """Refit with 2×, 3× and 4× adaptation weights on the saved Testing 05 split."""
    from crop_pipeline.training import exploratory

    receipt, metadata = workflow._verify(Path(repository) / adaptation_handoff, "adaptation")
    scores, development, test, index = baseline_inputs(repository, metadata["baseline_scores"])
    split = workflow._read(receipt.parent / "parcel_split.json")
    archived = workflow._read(receipt.parent / "adaptation_scores.json")
    if set(split) != {row["partition_group"] for row in test["rows"]["fixed_matched"]}:
        raise ValueError("The adaptation split does not match the saved main test features")

    results = {}
    for cohort in model_comparisons.COHORTS:
        baseline, recipe = load_classifier(index[cohort]["path"])
        columns = recipe["feature_columns"]
        train = [row for row in development["rows"][cohort] if row["partition"] == "train"]
        rows = test["rows"][cohort]
        added = [row for row in rows if split[row["partition_group"]]["partition"] == "adaptation"]
        held = [row for row in rows if split[row["partition_group"]]["partition"] == "held_out"]
        fitting = train + added
        if ({row["partition_group"] for row in fitting} & {row["partition_group"] for row in held}
                or {sampling.pixel_location(row) for row in fitting} & {sampling.pixel_location(row) for row in held}):
            raise ValueError("Adaptation fitting and holdout overlap")
        reference = archived[cohort]["development_plus_adaptation"]
        results[cohort] = {"1": reference}
        matrix = exploratory.feature_matrix(fitting, columns)
        labels = [row["crop"] for row in fitting]
        base_weights = exploratory.normalized_training_weights(fitting, model_comparisons.WEIGHTS)
        for multiplier in (2, 3, 4):
            print(f"Fitting {cohort} with {multiplier}× adaptation weight", flush=True)
            weights = base_weights.copy()
            weights[len(train):] *= multiplier
            weights /= weights.mean()
            model = clone(baseline).fit(matrix, labels, sample_weight=weights)
            metrics, predictions = source_holdout.parcel_metrics(model, held, columns)
            for row in predictions:
                row["test_cohort"] = split[row["partition_group"]]["test_cohort"]
            model_comparisons.require_shared_parcels(reference["predictions"], predictions)
            results[cohort][str(multiplier)] = {"metrics": metrics, "predictions": predictions}

    output = workflow._new_run(repository, "matched_experiments")
    save_json(output / "parcel_split.json", split)
    save_json(output / "weight_scores.json", results)
    return workflow._seal(
        output, "adaptation_weights", baseline_scores=str(scores), adaptation_receipt=str(receipt),
        adaptation_receipt_sha256=seasons.file_sha256(receipt), multipliers=[1, 2, 3, 4],
        weighting="multiply_adaptation_pixels_after_standard_balancing_then_normalize_mean_one",
    )

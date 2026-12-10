"""Separate, immutable local training and external-test notebook outputs.

Collection state is never read or written. The active notebooks opt into the
verified DTW split; explicit paths support historical snapshots.
"""

import csv
import json
from pathlib import Path
import shutil
from uuid import uuid4

from crop_pipeline.analysis_workflow import resolve_stage_pointer, write_stage_pointer
from crop_pipeline.common import save_json
from crop_pipeline import preprocessing_workflow
from crop_pipeline.training import earth_engine, source_holdout
from crop_pipeline.sources import test_cohort
from crop_pipeline.windows import seasons


def _read(path):
    return json.loads(Path(path).read_text())


def _pointer(root, area, stage):
    return Path(root).resolve() / 'pipeline_outputs' / area / f'current_{stage}.json'


def _input(root, explicit, area, stage):
    if not explicit:
        return resolve_stage_pointer(_pointer(root, area, stage))
    path = Path(explicit).expanduser()
    return (Path(root) / path).resolve()


def _features(root, explicit, test=False):
    if explicit:
        return _input(root, explicit, 'preprocessing', 'features')
    handoff = preprocessing_workflow.verify(
        resolve_stage_pointer(_pointer(root, 'preprocessing', 'features')), 'features')
    return handoff.parent / ('features_test.json' if test else 'features_development.json')


def _new_run(root, area):
    parent = Path(root).resolve() / 'pipeline_outputs' / area
    # Never follow a redirected output root into existing archives.
    for path in (parent.parent, parent):
        if path.is_symlink():
            raise ValueError(f'Output directory must not be a symlink: {path}')
    parent.mkdir(parents=True, exist_ok=True)
    run = parent / ('run_' + uuid4().hex[:12])
    run.mkdir(exist_ok=False)
    return run


def _seal(folder, stage, **metadata):
    receipt = folder / f'{stage}.json'
    save_json(receipt, {'kind': 'external_notebook_stage', 'stage': stage, **metadata,
                       'files': {str(p.relative_to(folder)): seasons.file_sha256(p)
                                 for p in sorted(folder.rglob('*')) if p.is_file() and p != receipt}})
    return receipt


def _verify(receipt, stage):
    receipt = Path(receipt).resolve()
    data = _read(receipt)
    if data.get('kind') != 'external_notebook_stage' or data.get('stage') != stage or not data.get('files'):
        raise ValueError(f'Expected completed {stage} handoff')
    for name, digest in data['files'].items():
        path = receipt.parent / name
        if not path.is_file() or seasons.file_sha256(path) != digest:
            raise ValueError(f'Saved {stage} artifact changed: {name}')
    return receipt, data


def _pending(root, area, stage):
    write_stage_pointer(_pointer(root, area, stage), status='pending', reason=f'{stage} attempt has not completed')


def _publish(root, area, stage, receipt):
    write_stage_pointer(_pointer(root, area, stage), receipt)
    return receipt


def _check_development(data):
    source_holdout.require_matching(data['rows'])
    groups = {}
    for rows in data['rows'].values():
        source_holdout.checked_rows(rows, False)
        for row in rows:
            identity = (row['partition'], row['crop'])
            group = row['partition_group']
            if group in groups and groups[group] != identity:
                raise ValueError('Development parcels cross partitions or crop labels across cohorts')
            groups[group] = identity


def train(repository, development_path=None, *, use_dtw=False):
    """Fit/tune development models only; each deliberate call creates a new run."""
    _pending(repository, 'training', 'training')
    _pending(repository, 'training', 'models')
    source = _features(repository, development_path)
    provenance = {}
    if use_dtw and not development_path:
        from crop_pipeline.training import dtw_workflow

        dtw, _, selected, data, tropical, _, _ = dtw_workflow.verified_features(repository)
        holdout = dtw_workflow.subset(tropical, selected, {"held_out"})
        provenance = {"dtw_handoff": str(dtw), "dtw_handoff_sha256": seasons.file_sha256(dtw)}
    else:
        data = _read(source)
    _check_development(data)
    run = _new_run(repository, 'training')
    # Snapshot the verified feature bytes without expanding the compact export.
    snapshot = run / 'features_development.json'
    if provenance:
        save_json(run / 'parcel_selection.json', selected)
        save_json(run / 'features_holdout.json', holdout)
        save_json(snapshot, data)
    elif data.get('split_mode') == 'fresh_matched_first':
        shutil.copyfile(source, snapshot)
    else:
        save_json(snapshot, data)
    index = source_holdout.freeze(snapshot, destination=run / 'validation')
    receipt = _seal(run, 'training', development_source=str(source),
                    candidate_index=str(index), **provenance, implementation_sha256=seasons.file_sha256(source_holdout.__file__))
    return _publish(repository, 'training', 'training', receipt)


def freeze(repository, training_handoff=None):
    """Publish selected fitted models; no fitting and no test features are read."""
    _pending(repository, 'training', 'models')
    handoff, data = _verify(_input(repository, training_handoff, 'training', 'training'), 'training')
    run = handoff.parent
    destination = run / 'models'
    # Repeat execution reuses only a completely verified package.
    receipt = destination / 'models_stage.json'
    if destination.exists():
        _verify(receipt, 'models_stage')
        return _publish(repository, 'training', 'models', receipt)
    index = _read(data['candidate_index'])
    destination.mkdir()
    shutil.copyfile(run / 'validation/development.json', destination / 'development.json')
    published = {}
    for name, entry in index.items():
        original = Path(entry['path'])
        folder = destination / name
        shutil.copytree(original.parent, folder)
        manifest = _read(folder / 'model_manifest.json')
        manifest['feature_handoff'] = str(destination / 'development.json')
        save_json(folder / 'model_manifest.json', manifest)
        target = folder / 'model_manifest.json'
        published[name] = {'path': str(target), 'sha256': seasons.file_sha256(target)}
    save_json(destination / 'models.json', published)
    receipt = _seal(destination, 'models_stage', training_handoff=str(handoff))
    return _publish(repository, 'training', 'models', receipt)


def evaluate(repository, test_path=None, models_handoff=None, *, population="all", require_dtw=False):
    """Score the frozen model set once per output run; never alter training."""
    if population not in {"all", "primary", "supplemental"}:
        raise ValueError("Unknown test population")
    area = "supplemental_testing" if population == "supplemental" else "testing"
    _pending(repository, area, 'scores')
    _pending(repository, area, 'report')
    handoff, models = _verify(_input(repository, models_handoff, 'training', 'models'), 'models_stage')
    training_path, training = _verify(models["training_handoff"], "training")
    provenance = {}
    if training.get("dtw_handoff") and population != "supplemental":
        population = "primary"
        from crop_pipeline.training import dtw_workflow

        source = training_path.parent / "features_holdout.json"
        data = _read(source)
        selected = _read(training_path.parent / "parcel_selection.json")
        dtw_workflow.verify_partition(data, selected, {"held_out"})
        if test_path and _read(_features(repository, test_path, test=True)) != data:
            raise ValueError("DTW models require the exact saved DTW holdout feature snapshot")
        provenance = {"training_handoff": str(training_path), "dtw_handoff": training["dtw_handoff"],
                      "holdout_ids": sorted(group for group, parcel in selected.items()
                                            if parcel["partition"] == "held_out")}
    else:
        if require_dtw:
            raise ValueError("Run Training 01 and 02 with the default DTW split before Testing 01")
        source = _features(repository, test_path, test=True)
        data = _read(source)
    source_holdout.require_matching(data['rows'])
    for rows in data['rows'].values():
        source_holdout.checked_rows(rows, True)
    if population != "all":
        primary = population == "primary"
        data["rows"] = {name: [
            row for row in rows
            if (row.get("test_cohort", "jecam") in test_cohort.PRIMARY_TEST_COHORTS) == primary
        ] for name, rows in data["rows"].items() if name.endswith("_matched")}
        data["test_cohorts"] = [
            name for name in data.get("test_cohorts", ())
            if (name in test_cohort.PRIMARY_TEST_COHORTS) == primary
        ]
    run = _new_run(repository, area)
    snapshot = run / 'features_test.json'
    save_json(snapshot, data)
    reports, predictions = run / 'reports', run / 'predictions'
    reports.mkdir()
    predictions.mkdir()
    model_index = handoff.parent / 'models.json'
    cohorts = set(data.get("test_cohorts", ()))
    groups = {}
    for rows in data['rows'].values():
        for row in rows:
            cohort = row.get("test_cohort", "jecam")
            cohorts.add(cohort)
            if groups.setdefault(row["partition_group"], cohort) != cohort:
                raise ValueError("Test parcel appears in multiple test cohorts")
    supplements = cohorts - test_cohort.PRIMARY_TEST_COHORTS
    has_kenya = test_cohort.KENYA_CABBAGE in cohorts
    if any(not name.isascii() or not name.replace("_", "").isalnum() or name in {"combined", "primary"}
           for name in supplements):
        raise ValueError("Invalid supplemental test cohort name")
    scopes = ["jecam"]
    if has_kenya:
        scopes.extend(["primary", test_cohort.KENYA_CABBAGE])
    scopes.extend(sorted(supplements))
    if supplements:
        scopes.append("combined")
    if population == "primary":
        scopes = ["primary", "jecam", *([test_cohort.KENYA_CABBAGE] if has_kenya else [])]
    elif population == "supplemental":
        if not supplements:
            raise ValueError("No supplemental cohorts are registered in this feature export")
        scopes = sorted(supplements)
    for scope in scopes:
        report_folder = reports if scope == "jecam" else reports / scope
        prediction_folder = predictions if scope == "jecam" else predictions / scope
        report_folder.mkdir(exist_ok=True)
        prediction_folder.mkdir(exist_ok=True)
        _score_scope(snapshot, model_index, report_folder, prediction_folder, scope)
    if provenance:
        for name in ("fixed_matched", "aligned_matched"):
            with (predictions / "primary" / f"{name}_test_parcels.csv").open(newline="") as stream:
                scored_ids = sorted(row["partition_group"] for row in csv.DictReader(stream))
            if scored_ids != provenance["holdout_ids"]:
                raise ValueError(f"{name} predictions do not match the saved DTW holdout IDs")
    save_json(reports / "test_scopes.json", scopes)
    receipt = _seal(run, 'scores', models_handoff=str(handoff),
                    models_handoff_sha256=seasons.file_sha256(handoff), test_source=str(source), population=population, **provenance)
    return _publish(repository, area, 'scores', receipt)


def _score_scope(snapshot, model_index, reports, predictions, scope):
    scores = source_holdout.score(snapshot, model_index, destination=reports, predictions_directory=predictions, scope=scope)
    baseline = {}
    for name, entry in _read(model_index).items():
        manifest = _read(entry['path'])
        path = predictions / f'{name}_test_parcels.csv'
        if not path.exists():
            continue
        with path.open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        crop = manifest['training_majority_class']
        metrics = earth_engine.score_predictions(rows, [crop] * len(rows), source_holdout.CROPS)
        if 'macro_f1' not in scores[name]:
            metrics.pop('macro_f1', None)
            metrics.pop('balanced_accuracy', None)
        baseline[name] = {'training_majority_class': crop, 'metrics': metrics}
    save_json(reports / 'majority_baseline.json', baseline)


def report(repository, scores_handoff=None, *, area="testing", require_dtw=False):
    """Summarize saved scores without selecting or refitting any model."""
    _pending(repository, area, 'report')
    handoff, scores_data = _verify(_input(repository, scores_handoff, area, 'scores'), 'scores')
    if require_dtw and not scores_data.get("dtw_handoff"):
        raise ValueError("Run Testing 01 with the default DTW models before Testing 02")
    if scores_data.get("dtw_handoff"):
        from crop_pipeline.training import dtw_workflow

        training_path, _ = _verify(scores_data["training_handoff"], "training")
        selected = _read(training_path.parent / "parcel_selection.json")
        test_data = _read(handoff.parent / "features_test.json")
        dtw_workflow.verify_partition(test_data, selected, {"held_out"})
        if set(scores_data["holdout_ids"]) != {
            group for group, parcel in selected.items() if parcel["partition"] == "held_out"
        }:
            raise ValueError("Testing 01 holdout IDs differ from the saved DTW split")
    reports = handoff.parent / 'reports'
    receipt = reports / 'diagnostics/report.json'
    if receipt.exists():
        _verify(receipt, 'report')
        return _publish(repository, area, 'report', receipt)
    scope_file = reports / "test_scopes.json"
    scopes = _read(scope_file) if scope_file.exists() else ["jecam"]
    supplemental = scores_data.get("population") == "supplemental"
    per_crop, confusion = [], []
    lines = ['# External test results', '',
             'Frozen development models evaluated on the selected external test cohorts. '
             'Predictions average pixel probabilities within each parcel. '
             'These results do not measure Paoay accuracy.', '',
             'Matched comparisons use the same parcel and pixel locations. '
             'The baseline predicts the most common training parcel crop. '
             'Missing crops suppress the three-class macro-F1. No test-based model selection.', '',
             '| Test population | Window cohort | Coverage status | Macro-F1 | Training-majority baseline F1 | Meets F1 criteria |',
             '| --- | --- | --- | --- | --- | --- |']
    for scope in scopes:
        folder = reports if scope == "jecam" else reports / scope
        scores = _read(folder / "test_scores.json")
        baselines = {} if supplemental else _read(folder / "majority_baseline.json")
        for name, metrics in scores.items():
            baseline = baselines.get(name, {}).get('metrics', {})
            macro, baseline_macro = metrics.get('macro_f1'), baseline.get('macro_f1')
            outcome = 'unavailable'
            if macro is not None and baseline_macro is not None:
                passes = (macro >= .5 and macro > baseline_macro
                          and all(item['f1'] >= .5 for item in metrics['per_crop'].values()))
                outcome = 'yes' if passes else 'no'
            if not supplemental:
                lines.append(f"| {scope} | {name} | {metrics['status']} | {metrics.get('macro_f1', 'unavailable')} | "
                             f"{baseline.get('macro_f1', 'unavailable')} | {outcome} |")
            for crop, values in metrics.get('per_crop', {}).items():
                coverage = metrics['coverage'][crop]
                if not supplemental or coverage['parcels']:
                    per_crop.append({'test_population': scope, 'cohort': name, 'crop': crop, **values, **coverage})
            for i, actual in enumerate(metrics.get('classes', [])):
                for j, predicted in enumerate(metrics['classes']):
                    confusion.append({'test_population': scope, 'cohort': name, 'actual': actual, 'predicted': predicted,
                                      'parcels': metrics['confusion_matrix'][i][j]})
    # Diagnostics live separately from sealed scoring files.
    diagnostics = reports / 'diagnostics'
    diagnostics.mkdir(exist_ok=False)
    if supplemental:
        lines = [
            '# Supplemental test results', '',
            'Parcel-level scores for each crop represented in a supplemental campaign.', '',
            '| Campaign | Window cohort | Crop | Parcels | Pixels | Precision | Recall | F1 |',
            '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |',
        ]
        lines.extend(
            f"| {row['test_population']} | {row['cohort']} | {row['crop']} | {row['parcels']} | {row['pixels']} | "
            f"{row['precision']:.3f} | {row['recall']:.3f} | {row['f1']:.3f} |"
            for row in per_crop
        )
    else:
        lines += ['', 'The F1 criteria require macro-F1 of at least 0.50, a score above the baseline, '
                   'and F1 of at least 0.50 for every crop.']
    seasons.write_records(diagnostics / 'per_crop.csv', per_crop)
    seasons.write_records(diagnostics / 'confusion_matrices.csv', confusion)
    (diagnostics / 'results.md').write_text('\n'.join(lines) + '\n')
    receipt = _seal(diagnostics, 'report', scores_handoff=str(handoff))
    return _publish(repository, area, 'report', receipt)

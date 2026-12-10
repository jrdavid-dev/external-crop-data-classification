"""Default handoffs across the supported notebook chain, in isolated kernels.

Collection transfer uses tiny real TIFF fixtures. Imagery audit/window algorithms
are mocked here (covered separately); feature export, fit, freeze, score and
report run locally. Small forests keep this an integration test, not an experiment.
"""
from contextlib import chdir, redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
from sklearn.ensemble import RandomForestClassifier

from crop_pipeline import preprocessing_workflow, share
from crop_pipeline.analysis_workflow import resolve_stage_pointer
from crop_pipeline.training import dtw_workflow, notebook_workflow, source_holdout
from crop_pipeline.sources.test_cohort import KENYA_CABBAGE
from test_jecam_transfer import completed_batch
from test_preprocessing_workflow import fake_audit, reference_rows

REPOSITORY = Path(__file__).resolve().parents[1]


def select_fixture(quality, report, *, summarize, final_timing=False):
    from crop_pipeline.common import save_json
    rows = [{**r, 'window_start': '2020-05-01', 'window_end': '2020-09-01'} for r in reference_rows()]
    cabbage = next(r for r in rows if r["partition"] == "test" and r["crop"] == "cabbage")
    rows.extend({**cabbage, "partition_group": source, "region_id": source, "field_id": source,
                 "test_cohort": source, "source_dataset": source, "x": coordinate}
                for source, coordinate in ((KENYA_CABBAGE, 3000), ("denmark_marker", 4000)))
    windows = {'fixed': rows, 'aligned': rows, 'quality': str(quality), 'fixed_start_month': 5,
               'matched_only': final_timing, 'maximum_onset_gap_days': 25 if final_timing else 20}
    summarize(quality.parent/'window_counts.csv', windows)
    save_json(quality.parent/'windows.json', windows)
    return quality.parent/'windows.json'


def execute(name, root):
    namespace = {}
    book = json.loads((REPOSITORY/'notebooks'/name).read_text())
    with chdir(root), redirect_stdout(io.StringIO()):
        for i, cell in enumerate(book['cells']):
            if cell['cell_type'] == 'code':
                exec(compile(''.join(cell['source']), f'{name}:cell{i}', 'exec'), namespace)
    return namespace


class CompleteNotebookWorkflowTests(unittest.TestCase):
    def test_import_to_report_default_handoffs_and_snapshot_rejection(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp); sender = base/'sender'; root=base/'receiver'
            report=sender/'data/pipeline_workspace/inventory'
            for source in ('sen4agrinet', 'francecrops', 'cropharvest'):
                completed_batch(report, source, {source: (1,1,2,2)})
            package=share.export(sender, base/'package')
            share.import_package(root, package)
            (root/'pyproject.toml').touch()
            campaign=root/'data/pipeline_workspace/collection_campaigns'
            before={p: p.read_bytes() for p in campaign.rglob('*') if p.is_file()}
            with patch('requests.sessions.Session.request', side_effect=AssertionError('No network')):
                execute('data_collection/11_dataset_summary.ipynb', root)
                with patch.object(preprocessing_workflow.external, 'audit', side_effect=fake_audit), \
                     patch.object(preprocessing_workflow.external, 'select', side_effect=select_fixture):
                    for name in ('01_imagery_quality', '02_window_selection', '03_feature_engineering'):
                        execute(f'preprocessing/{name}.ipynb', root)
                development = notebook_workflow._read(notebook_workflow._features(root, None))
                test = notebook_workflow._read(notebook_workflow._features(root, None, test=True))
                selected = {row["partition_group"]: {"crop": row["crop"], "partition": row["partition"]}
                            for row in development["rows"]["fixed_matched"]}
                selected.update({
                    row["partition_group"]: {"crop": row["crop"], "partition": "held_out",
                                             "test_cohort": row.get("test_cohort", "jecam")}
                    for row in test["rows"]["fixed_matched"]
                    if row.get("test_cohort", "jecam") in {"jecam", KENYA_CABBAGE}
                })
                dtw_receipt = root / "fixture_dtw.json"
                dtw_receipt.write_text("{}")
                with patch.object(dtw_workflow, "verified_features",
                                  return_value=(dtw_receipt, {}, selected, development, test, {}, {})), \
                     patch.object(source_holdout, 'RandomForestClassifier', side_effect=lambda **kw:
                                  RandomForestClassifier(**{**kw, 'n_estimators': 3, 'n_jobs': 1})):
                    trained=execute('training/01_train_and_validate.ipynb', root)['training_handoff']
                # Freeze, scoring and reporting must never fit again.
                with patch.object(RandomForestClassifier, 'fit', side_effect=AssertionError('No refit')):
                    frozen=execute('training/02_freeze_models.ipynb', root)['models_handoff']
                    scores=execute('testing/01_test_eval.ipynb', root)['scores_handoff']
                    diagnostics=execute('testing/02_results_and_diagnostics.ipynb', root)['report_handoff']
                    supplemental_run = execute('testing/04_supplemental.ipynb', root)
                    supplemental = supplemental_run['scores']
                    supplemental_results = (supplemental_run['report'].parent / 'results.md').read_text()
                    self.assertNotIn('Macro-F1', supplemental_results)
                    self.assertIn('| Precision | Recall | F1 |', supplemental_results)
                    self.assertIn('| denmark_marker | fixed_matched | cabbage |', supplemental_results)
                    self.assertNotIn('| denmark_marker | fixed_matched | carrot |', supplemental_results)
                    self.assertEqual(set(json.loads((scores.parent/'reports/primary/test_scores.json').read_text())),
                                     {'fixed_matched', 'aligned_matched'})
                    expected_ids = sorted(group for group, parcel in selected.items()
                                          if parcel["partition"] == "held_out")
                    self.assertEqual(notebook_workflow._read(scores)["holdout_ids"], expected_ids)
                    self.assertEqual(notebook_workflow._read(trained.parent / "parcel_selection.json"), selected)
                    self.assertFalse((scores.parent/'reports/denmark_marker').exists())
                    self.assertEqual(json.loads((supplemental.parent/'reports/test_scopes.json').read_text()),
                                     ['denmark_marker'])
                    self.assertEqual(resolve_stage_pointer(root/'pipeline_outputs/testing/current_scores.json'), scores)
                    self.assertEqual(notebook_workflow.freeze(root, trained), frozen)
                    self.assertEqual(notebook_workflow.report(root, scores), diagnostics)
            self.assertTrue((diagnostics.parent/'per_crop.csv').is_file())
            self.assertTrue((diagnostics.parent/'confusion_matrices.csv').is_file())
            self.assertEqual(resolve_stage_pointer(root/'pipeline_outputs/testing/current_report.json'), diagnostics)
            self.assertTrue(all(p.read_bytes()==b for p,b in before.items()))
            self.assertEqual(set(before), {p for p in campaign.rglob('*') if p.is_file()})
            # An unrelated test snapshot must fail rather than score old models.
            feature_pointer=resolve_stage_pointer(preprocessing_workflow.pointer(root, 'features'))
            test=json.loads((feature_pointer.parent/'features_test.json').read_text())
            test['window_sha256']='different-snapshot'
            wrong=root/'wrong_test.json'; wrong.write_text(json.dumps(test))
            with self.assertRaisesRegex(ValueError, 'exact saved DTW holdout'):
                notebook_workflow.evaluate(root, wrong, frozen)
            with self.assertRaisesRegex(RuntimeError, 'pending'):
                resolve_stage_pointer(root/'pipeline_outputs/testing/current_scores.json')

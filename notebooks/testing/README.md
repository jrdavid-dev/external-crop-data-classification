# Testing notebooks

| Notebook | Purpose |
| --- | --- |
| [Testing 01](01_test_eval.ipynb) | Score the frozen fixed and green-up models on the same 170 matched JECAM-plus-Kenya holdout parcels. |
| [Testing 02](02_results_and_diagnostics.ipynb) | Report parcel metrics, confusion matrices, and source breakdowns from Testing 01. |
| [Testing 03](03_adaptation.ipynb) | Compare temperate-only, adaptation-only, and mixed forests at 1×, 10×, 12.5×, 20×, and 37.5×. |
| [Testing 04](04_supplemental.ipynb) | Evaluate supplemental campaigns separately. |
| [Testing 05](05_adaptation_learning_curve.ipynb) | Compare adaptation-only and mixed models by regional parcel budget, then measure how cabbage recall changes as carrot and potato samples increase. |
| [Testing 06](06_transfer_gap_diagnostics.ipynb) | Revision E1–E5: observation-date coverage, Europe-versus-Madagascar NDVI curves, per-feature shift and a domain classifier, nearest European crop centroid, and accuracy by usable pixels and parcel area. |
| [Testing 07](07_statistical_evaluation.ipynb) | Revision E7: principal holdout results with 95% parcel-bootstrap intervals, constant and uniform-random baselines, paired differences (alignment, target-only, negative transfer, Experiment 3 variants), and the regional exclusion audit. |
| [Testing 08](08_spatial_generalization.ipynb) | Revision E9: compare random and spatially blocked (0.05° and 0.1°) cross-validation of target-only forests on the 243 regional parcels, and audit holdout proximity to the adaptation pool. |
| [Testing 09](09_model_applicability.ipynb) | Revision E6 and E12: reliability of the Paoay confidence rule on European validation versus the regional holdout, and the holdout area of applicability of the frozen forests. |

[Training 03](../training/03_matched_model_tuning.ipynb) compares classifiers on development validation. Saved runs and receipts remain in their existing locations. The revision notebooks (06–09) only read sealed stages written by `tools/run_revision_experiments.py` under `pipeline_outputs/random_balanced_demo/revision/`; see the [analysis plan](../../docs/analysis_plan_2026-12-10.md).

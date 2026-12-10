# Training

Run Training 01 after Preprocessing 03. It uses the verified Testing 03 DTW
selection of 375 training and 125 locked validation parcels per crop for both
matched window models. Training 02 freezes the fitted baselines.

[Training 03](03_matched_model_tuning.ipynb) then tunes the forest on geographic
training folds and compares Random Forest, RBF SVM and XGBoost on the locked
development validation split. It prints each Random Forest candidate and fold,
then the final model fits and scoring. A matching verified comparison is reused
by default. Set `reuse_completed = False` in the notebook to refit all candidates.
Testing 01 reads the frozen baselines and the
170-parcel holdout sealed by Training 01. See [workflow details](../../docs/workflow.md#training-and-external-testing).

For an optional geographic validation diagnostic, pass the saved development
features, their run's validation directory, and a new output path:

```text
.venv/bin/python -m crop_pipeline.training.geographic_validation FEATURES_DEVELOPMENT_JSON VALIDATION_DIR REPORT_JSON
```

The diagnostic refits the selected 72-feature forest settings in five folds
within the locked training split. Folds hold out complete one-degree site cells
and merge cells linked by a shared parcel. The report includes per-fold
predictions and pooled parcel scores. Adjacent cells have no buffer between them.

[04_aligned_gap_validation.ipynb](04_aligned_gap_validation.ipynb) compares the
20-day and 25-day green-up onset gaps using the aligned-matched Random Forest
recipe. It includes completed development downloads, preserves existing split
assignments, and scores both models on identical locked validation features.
Models, membership, predictions, and metrics go to a separate training run.

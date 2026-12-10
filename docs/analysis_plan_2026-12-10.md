# Analysis plan for the IGARSS 2027 revision analyses

- **Date written:** 10 December 2026, before any of the analyses listed here were run.
- **Paper:** "How well do European Sentinel-2 crop classifiers transfer to tropical smallholder vegetables?"
- **Purpose:** The 170-parcel holdout was inspected during development. This plan fixes the metric, test set, statistical protocol and primary comparisons for the analyses added in this revision. It was written before running them, so the new results cannot have been tuned on the holdout. Any deviation is recorded at the end of this file with its date and reason.

## 1. Frozen inputs

No parcel, window, feature or model below is reselected, refitted or retuned for the primary results.

| Item | Artifact | SHA-256 |
|---|---|---|
| Parcel selection (site round-robin, seed 42) | `pipeline_outputs/random_balanced_demo/selection/selection.json` | `2396ed5190b7d3d2250e703305be3b27dd803e6e52134ab273d2f8d389bab50d` |
| Frozen fixed and aligned models | `pipeline_outputs/training/run_29fdb980e2b4/models/models_stage.json` | `ac2a390a2f58622b5f3f2bb1606cfb7cc01e4a7b412a45b0702129de66180b0b` |
| Direct-transfer holdout scores | `pipeline_outputs/testing/run_1a55cb168ea1/scores.json` | `c7498be1ee7baa3b38ebc0d1053c01f5b5a4fde7c41b43ce9efe115c6057c973` |
| Target-only and joint runs | `pipeline_outputs/random_balanced_demo/adaptation/adaptation.json` | `c5a4c12a5156f83d81e0865e1e272dbcf5690bba3d3df5c9fcabad540f312461` |
| Experiment 3 variants | `pipeline_outputs/random_balanced_demo/appendix/appendix.json` | `3ac814669837df0cc3209f1a3d42a4f6131e79af4c947817de13a387e27d239a` |

- **Test set:** the 170 matched holdout parcels (Madagascar JECAM, Senegal, Kenya), unchanged.
- **Regional training pool:** the 73 adaptation parcels, unchanged.
- **Windows:** fixed (May–August) and green-up aligned, as frozen in the selection.

## 2. Metrics

- **Primary:** parcel-level three-class macro-F1 (carrot, cabbage, potato). A parcel's prediction is the class with the highest mean pixel probability.
- **Secondary:** overall accuracy, per-crop F1 and per-crop recall.
- Where a subset lacks one of the crops, macro-F1 is not reported; accuracy and per-crop recall are.

## 3. Statistical protocol

- 10,000 parcel bootstrap resamples, seed 42, stratified by campaign × reference crop.
- 95% percentile intervals.
- **Paired differences** between models scored on the same parcels reuse the same resampled parcel sets.
- **Unpaired differences** (different parcel subsets, e.g. E1 covered vs uncovered) resample each subset independently.
- **Wording rule:** a difference is called "supported" when its 95% interval excludes zero, and "not distinguishable" otherwise. No other significance test is added after seeing results, and no correction is used to turn a non-supported difference into a supported one.

## 4. Baselines

- Constant crop: the training-majority crop (carrot), as already reported.
- Uniform random guessing: expected macro-F1 and accuracy computed analytically from the holdout crop counts (70 carrot, 30 cabbage, 70 potato: macro-F1 0.323, accuracy 33.3%), plus the 2.5–97.5 percentiles of its finite-sample distribution from 10,000 simulations.
- "Below chance" is claimed only if a model's macro-F1 interval lies wholly below the uniform-random expectation.

## 5. Primary comparisons

1. Direct transfer against both baselines, both windows.
2. Aligned minus fixed, direct transfer (effect of alignment).
3. Target-only minus direct transfer, both windows (regional-label contribution).
4. Joint 1× minus target-only, both windows. This is the negative-transfer test: negative transfer is claimed for a window only if the interval lies wholly below zero.
5. **E1:** aligned direct transfer on parcels whose aligned window contains the field observation date (137) against parcels whose window does not (33), using accuracy and per-crop recall. Observation dates are used only to split the evaluation, never for training or window selection.
6. **E9:** target-only macro-F1 from random parcel-level cross-validation minus spatially blocked cross-validation on the 243 regional parcels (5 folds; 0.05° blocks primary, 0.1° as sensitivity). This is a separate analysis and does not replace the fixed-holdout results.

## 6. Secondary and exploratory analyses

These are reported as descriptive or exploratory. They do not change the primary claims.

- **Secondary paired comparisons:** shape-only, single half-month, tuned RF and XGBoost, each minus baseline RF, on both windows; aligned target-only minus fixed target-only.
- **E2:** crop-level NDVI curves, Europe vs Madagascar.
- **E3:** per-feature Wasserstein distance and standardized mean difference, plus a domain classifier (ROC-AUC, folds grouped by parcel). Holdout labels are used only to split the description by crop, and the analysis is repeated on the adaptation pool.
- **E4:** nearest European crop centroid.
- **E5:** accuracy by usable pixels per parcel (1–3, 4–6, 7–20), within crop.
- **E6:** reliability of the Paoay confidence rule (top probability ≥ 0.60, lead ≥ 0.10).
- **E7:** counts of excluded parcels at each preprocessing rule.
- **E8:** label-budget learning curve. The spread across draws is subset variation, not test uncertainty.
- **E12:** area of applicability.
- The mixed-weight sweep (1×–40×) and any results from it.

## 7. Research questions

- **RQ1.** How large is the temperate-to-tropical transfer gap, and what drives it?
- **RQ2.** Can temporal alignment and model changes reduce the gap?
- **RQ3.** How many local labels are needed, and how local must they be?

## 8. Not done in this revision

Label-free domain adaptation (E10, including CORAL and month-shift selection), the source ablation (E11), AlphaEarth embeddings (E13), Sentinel-1 features (E14) and DTW optimisation are deferred to the thesis. The paper says so in its limitations: "Domain-adaptation methods such as CORAL were not tested."

## 9. Deviations

| Date | Change | Reason |
|---|---|---|
| | | |

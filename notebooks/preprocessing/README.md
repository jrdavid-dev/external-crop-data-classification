# External preprocessing — batch 2

| Notebook | Responsibility | Main output |
| --- | --- | --- |
| 01_imagery_quality.ipynb | Verify completed development, main JECAM plus Kenya and available supplements, exclude test overlaps, audit original imagery quality | Quality counts, collection snapshot, quality.json |
| 02_window_selection.ipynb | Apply fixed May–August and the 25-day green-up-aligned timing recipe | Complete-window counts before pixel cap, windows.json |
| 03_feature_engineering.ipynb | Select and cap matched pixels, lock the development split by parcel ID, and export the 72 interval predictors | development_split.json, separate development/test packages, usable_samples.csv, readable report |

Run 01 → 02 → 03 with a fresh kernel per notebook if desired. Notebooks 02 and 03
use verified stage pointers from the preceding notebook; no stale hard-coded run
folder or automatic newest-folder selection is used. Optional explicit paths must
refer to successful runs of these new notebooks.

## Kenya cabbage quality

Use [09 Kenya cabbage quality check](09_kenya_cabbage_quality_check.ipynb) to review saved catalogue coverage for the 35 cabbage observations and run matched-window checks when local annual imagery handoffs are available. This diagnostic writes to its own run folder.

## Running while collection is active

Developing this code does not affect collection. Running a new live audit still
requires pending launched batches to finish, exactly as before. Nothing here
submits jobs, downloads data, imports teammate batches, or changes
campaign state. Prepare/import collection inputs before starting 01.

The audit records campaign metadata hashes. If batches, assignments or saved job
states change during an audit or between stages, downstream preparation stops.
Finish collection and start a new 01 run. The earlier attempt remains saved.

A failed stage marks its pointer pending so it cannot silently fall back to an old
result. Successful unchanged stages are verified and reused. An interrupted
matched window export can start a separate attempt from the same verified quality
audit. Earlier files remain available. Every new audit uses its own run folder. Quality masks, the 0.80 coverage requirement, eight-bin completeness,
timing rules, and the 20-pixel cap apply to both development and test.

For the post-matching split, start a fresh run at Preprocessing 01 using the
existing completed imagery. Then run Preprocessing 02–03, Training 01–02,
and Testing 01–02. Collection can be skipped when the imagery is already local.

## Outputs and interpretation

Preprocessing 02 builds windows parcel by parcel and writes only the capped
matched pairs. It preserves window counts, cycle selection, overlap exclusions,
and fixed-window loss summaries. Preprocessing 03 indexes pixel identities and
file offsets from the verified `windows.json` handoff, then reads selected rows and writes feature packages
incrementally. A completed Preprocessing 02 handoff can be reused with this export.

The canonical artifacts remain under the configured report root's sibling
`analysis/external/external_<id>/`. Organized views are refreshed under
`pipeline_outputs/preprocessing/<run>/{quality,windows,features}/`.

- Quality counts describe input parcel groups and tile/interval outcomes, not usable training rows.
- Window counts describe complete pixel windows before capping.
- Feature export excludes ground coordinates shared by different development parcel groups within each window recipe. It removes the shared pixels from both records before sampling and matching. See `development_overlap_exclusions.json` for the affected groups and counts.
- `usable_samples.csv` reports final usable pixels and parcel groups for **each crop and partition**, including zeros, targets and shortfalls.
- Preprocessing 03 saves one assignment per usable development parcel group in `development_split.json`. Assignments are deterministic and stratified by crop and recipe availability, with the matched cohort prioritized. The split aims for 75% training and 25% validation within strata, with at least one parcel on each side when a stratum has two or more parcels. The same assignments apply across all development exports.
- Current fixed and aligned exports contain the same matched locations.
- Budgets are collection targets, not scientific accuracy criteria. Green-up estimates are not verified crop dates. Legacy cloud-loss diagnostics remain unavailable where counts were not collected.

The test feature export carries cohort labels. `usable_samples.csv` reports development and the main JECAM-plus-Kenya set. `test_population_coverage.csv` also reports each registered supplement and the combined pool. Only completed supplemental batches contribute imagery. Earlier cohorts take precedence over overlapping supplements, with JECAM first among test cohorts.

Continue with [training](../training) and [testing](../testing) after feature export.

Original notebooks and saved outputs are available in the [preprocessing archive](https://github.com/jrdavid-dev/external-crop-data-classification/tree/c1fe80c/notebooks/archive/preprocessing_before_reorganization) and [collection archive](https://github.com/jrdavid-dev/external-crop-data-classification/tree/c1fe80c/notebooks/archive/collection_before_reorganization).

To check only the new carrot and cabbage top-ups, open
[05_matched_coverage.ipynb](05_matched_coverage.ipynb). It processes the locally
completed top-up batches and checks them against the saved development windows.
The report shows new matched candidates before train/validation assignment.

[06_aligned_month_check.ipynb](06_aligned_month_check.ipynb) compares the strict
aligned timing rule with trying both adjacent months for supported green-up
intervals that cross a month boundary. A second comparison also allows adjacent
month disagreement across NDVI thresholds for the same supported cycle. A third
comparison raises only the onset-bracketing gap from 20 to 25 days and reports
matched coverage for development and primary JECAM. The notebook reuses a saved
preprocessing run,
adds newly completed development downloads to both sides, and reports aligned-full
and matched field gains and losses by crop. It uses local imagery and leaves the
saved splits and preprocessing pointers in place.

## Final 25-day run

Start at [02_window_selection.ipynb](02_window_selection.ipynb) with blank
inputs when the saved feature pointer is available. It reuses the verified
original audit and windows, audits only newly completed development downloads,
and publishes compact development and external features. This run splits the
current development pool by crop and recipe availability, prioritizing matched
fields, with about 75% for training and 25% for validation. The new assignments
are locked within the new run. The previous exact 69-field benchmark remains
available in its own archive. Pending downloads enter a subsequent run once
completed. If the feature pointer is unavailable, set `baseline_features` to
the original verified `features.json`.

Run 03 to review and verify the export, then Training 01–02 and Testing 01–02.
The 25-day limit applies to the observations bracketing green-up. The
20-day later confirmation limit, 80% imagery threshold, eight-bin
completeness, pixel cap, and shared-location checks still apply. The
25-day recipe tries adjacent months for eligible boundary and threshold
disagreements. The official feature package contains development and reserved
external parcels. Local JECAM adaptation has its own exploratory reports.

Use [07 JECAM test matched progress](07_jecam_test_matched_progress.ipynb) to assess completed primary JECAM parcels per crop while other test batches remain pending. Development inputs must be complete for overlap checks.

[08 Literature candidate check](08_literature_candidate_check.ipynb) inventories
Sentinel-2 scenes for the audited literature sites and checks fixed/aligned
matched coverage for independently reviewed parcel outlines. Run All queries the catalog using your local Earth Engine project.
Imagery downloads are opt-in. It uses a separate archive and screens reviewed
outlines against existing development and test footprints before collection.

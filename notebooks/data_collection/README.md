# Data collection

| Notebook | Responsibility |
| --- | --- |
| [01 External reference audit](01_external_reference_audit.ipynb) | Inspect local reference availability and saved selection coverage; record source roles |
| [02 Sen4AgriNet collection](02_sen4agrinet_collection.ipynb) | Development references and imagery, mostly potato with some carrot |
| [03 FranceCrops collection](03_francecrops_collection.ipynb) | Potato/cabbage development references and imagery |
| [04 EuroCrops collection](04_eurocrops_collection.ipynb) | Additional Dutch carrot development references and imagery |
| [05 CropHarvest test collection](05_cropharvest_test_collection.ipynb) | Primary JECAM test imagery or separate non-JECAM carrot/potato and cabbage supplements |
| [06 California carrot test supplement](06_california_dwr_carrot_collection.ipynb) | Supplemental California DWR carrot parcels |
| [07 Denmark cabbage test supplement](07_denmark_marker_cabbage_collection.ipynb) | Supplemental Denmark Marker cabbage parcels |
| [08 Netherlands BRP 2025](08_netherlands_brp_2025_collection.ipynb) | Collect and export screened Dutch development parcels |
| [09 Mainland France RPG 2025](09_mainland_france_rpg_2025_collection.ipynb) | Collect and export screened mainland French development parcels |
| [10 Kenya cabbage](10_kenya_cabbage_collection.ipynb) | Plan and collect annual imagery for the 35 cabbage parcels and verify completed local handoffs |
| [11 Dataset summary](11_dataset_summary.ipynb) | Review the saved dataset profile and batch status, and save a versioned local manifest |

Run 01 when reviewing references, then only the source notebooks needed for top-ups.
Run 11 after collection or whenever a local progress snapshot is useful. Continue
with [preprocessing 01](../preprocessing/01_imagery_quality.ipynb), then
preprocessing 02–03. Collection and preprocessing numbering are separate.

## Matched development top-up

Use **Run All** in 03 for FranceCrops cabbage training and validation, then in
02 for Sen4AgriNet potato training. Each notebook plans
one named batch and resumes it on reruns. The existing locked split rule selects
new candidates. Use **Run All** in 04 for EuroCrops carrot validation. It uses
the [Dutch 2020 release from Zenodo](https://zenodo.org/records/10118572), caches
the archive locally, and screens candidate footprints against saved development
and test parcels. Keep notebooks 05–07 out of this top-up.

If a run reports pending exports, rerun the same notebook until it reports
completion. Then run preprocessing 01–03 in order. Check the matched rows in
`usable_samples.csv` before running Training 01 and, if you need frozen models,
Training 02. A top-up can still leave shortfalls, especially for carrot validation.

A confirmed match needs the same locations to pass both window recipes. For
archive triage, start with fixed-window parcels that have a detected green-up
candidate. Cross-reference the saved development features with
`windows/greenup/candidate_greenup.csv`, then check the aligned-window quality
and complete pixel overlap. A detected candidate only identifies parcels to
review. Newly queried parcels become confirmed matches during preprocessing.

## Outputs and safety

Each notebook refreshes `pipeline_outputs/collection/` when it finishes. References,
imagery and source state are linked to their original locations. Notebook 01 saves
new audit folders under `collection/reports/reference_audit_*`; notebook 11 saves
content-keyed `summary_*` folders there. Source downloads, selections and jobs are
never moved by output refresh or summary. New summaries do not replace old ones.

Notebook 11 is local-only and supports incomplete batches. Its status is what was
last saved, not a live Earth Engine query. Registered tiles are not newly verified
imagery. Selection counts are not usable-feature counts. Overlap and imagery quality
remain checked in preprocessing 01; this report does not replace existing handoffs
or declare the data scientifically ready. Metadata issues are recorded explicitly.

The existing source collection controls still apply: `reuse` concerns references,
not satellite downloads. Use `offline` in 02, 03 and 05 for local preparation. In 04,
set `run_satellite_collection = False` to disable setup downloads and satellite calls.
These preparation modes may still create saved selections; use 11 for a metadata-only
review that never selects fields or changes job state.

Original notebooks, outputs and metadata are in the [collection archive](https://github.com/jrdavid-dev/external-crop-data-classification/tree/c1fe80c/notebooks/archive/collection_before_reorganization). Saved output in the active notebooks reflects earlier runs.

See [output layout](../../docs/storage_layout.md#organized-outputs) for link behavior and backup details.

Notebook 05 is set to `jecam` for primary test collection. Select
`carrot_potato_supplement` for the separate non-JECAM carrot and potato campaign. Set
`collection_cohort = "cabbage_supplement"` for separate non-JECAM cabbage after
development and primary JECAM collection complete. Preprocessing retains primary JECAM and adds completed supplemental batches.

Optional supplemental test collection:

- [06 California carrot](06_california_dwr_carrot_collection.ipynb) collects a
  pilot from DWR 2023 single-crop carrot polygons, at most two batches of 50.
- [07 Denmark cabbage](07_denmark_marker_cabbage_collection.ipynb) downloads
  the 2023 Marker declarations once, counts distinct white and red cabbage
  polygons, and collects them in up to two batches of 50. Run All to resume
  pending imagery and report usable green-up parcels from completed batches.

These supplements check existing development and CropHarvest test footprints and use separate
test campaigns. Preprocessing reports their usable windows by campaign alongside primary JECAM.

For the complete notebook order and handoffs, use [the workflow guide](../../docs/workflow.md). To use shared TIFFs, [import the package](../../docs/sharing_imagery.md) and start preprocessing 01.

The delegated 2025 notebooks default to 50 candidates per crop per batch and targets of 500 per crop. Edit targets to collect more. Active batches resume on rerun. Completed batches allow another numbered batch toward the targets. Candidate availability and locked development assignments can limit totals.

## Groupmate workflow for 2025 collection

Give each collector the matching project code and screened reference file under
`data/source_datasets/collection_ready_references_2025/`. Notebook 08 uses
`netherlands_brp.geojson.gz`; notebook 09 uses `mainland_france_rpg.geojson.gz`.
Each collector configures their own Earth Engine project in local settings.

1. Open the assigned collection notebook and run with collection disabled to inspect the plan.
2. Set total `target_parcels` per crop and `parcels_per_batch`. Defaults are 500 per crop and
   50 per crop per batch. Targets count requested candidates; eligible pool size can limit totals.
3. Enable `run_satellite_collection` and rerun. Keep the working folders between runs.
   Active work resumes first. After a batch completes, the next run can open another batch.
4. After the batch finishes, transfer the complete imagery package using the
   [export/import guide](../../docs/sharing_imagery.md). Keep the saved batch
   state for future collection or resumption.
5. Review the imported batches in Collection 11, then run Preprocessing 01–03
   to check combined coverage and create the matched feature export.

For Kenya, Collection 10 verifies completed handoffs in its collection workspace.
Preprocessing 01 includes Kenya handoffs registered in `kenya_cabbage_primary.json`.

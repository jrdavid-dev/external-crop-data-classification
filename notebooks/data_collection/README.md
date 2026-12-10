# Data collection

| Notebook | Responsibility |
| --- | --- |
| 01 External reference audit | Inspect local reference availability and saved selection coverage; record source roles |
| 02 Sen4AgriNet collection | Development references and imagery, mostly potato with some carrot |
| 03 FranceCrops collection | Potato/cabbage development references and imagery |
| 04 EuroCrops collection | Additional Dutch carrot development references and imagery |
| 05 CropHarvest test collection | Primary JECAM test imagery or separate non-JECAM carrot/potato and cabbage supplements |
| 06 California carrot test supplement | Supplemental California DWR carrot parcels |
| 07 Denmark cabbage test supplement | Supplemental Denmark Marker cabbage parcels |
| 08 Dataset summary | Read saved batches, report selected groups and status, save a versioned local manifest |
| [09 Local crop inventory](09_local_crop_inventory.ipynb) | Count local crop labels and screen four new source releases against previously handled footprints |
| [10 Netherlands BRP 2025](10_netherlands_brp_2025_collection.ipynb) | Collect and export screened Dutch development parcels |
| [11 Mainland France RPG 2025](11_mainland_france_rpg_2025_collection.ipynb) | Collect and export screened mainland French development parcels |
| [12 Collector quality](12_collector_quality.ipynb) | Track completed source imagery and usable fixed, aligned and matched parcels |
| [13 Kenya cabbage scene availability](13_kenya_cabbage_scene_availability.ipynb) | Query the Level-2A catalogue near the 35 recorded survey dates and save scene metadata |
| [14 Kenya cabbage matched imagery](14_kenya_cabbage_matched_imagery.ipynb) | Plan and optionally collect annual imagery for the 35 cabbage parcels, then publish local handoffs for Preprocessing 09 |

Run 01 when reviewing references, then only the source notebooks needed for top-ups.
Run 08 after collection or whenever a local progress snapshot is useful. Continue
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
new audit folders under `collection/reports/reference_audit_*`; notebook 08 saves
content-keyed `summary_*` folders there. Source downloads, selections and jobs are
never moved by output refresh or summary. New summaries do not replace old ones.

Notebook 08 is local-only and supports incomplete batches. Its status is what was
last saved, not a live Earth Engine query. Registered tiles are not newly verified
imagery. Selection counts are not usable-feature counts. Overlap and imagery quality
remain checked in preprocessing 01; this report does not replace existing handoffs
or declare the data scientifically ready. Metadata issues are recorded explicitly.

The existing source collection controls still apply: `reuse` concerns references,
not satellite downloads. Use `offline` in 02, 03 and 05 for local preparation. In 04,
set `run_satellite_collection = False` to disable setup downloads and satellite calls.
These preparation modes may still create saved selections; use 08 for a metadata-only
review that never selects fields or changes job state.

Original notebooks, outputs and metadata are in the [collection archive](https://github.com/jrdavid-dev/external-crop-data-classification/tree/c1fe80c/notebooks/archive/collection_before_reorganization). Saved output in the active notebooks reflects earlier runs.

See [output layout](../../docs/storage_layout.md#organized-outputs) for link behavior and backup details.

Notebook 05 is set to `jecam` for primary test collection. Select
`carrot_potato_supplement` for the separate non-JECAM carrot and potato campaign. Set
`collection_cohort = "cabbage_supplement"` for separate non-JECAM cabbage after
development and primary JECAM collection complete. Preprocessing retains primary JECAM and adds completed supplemental batches.

Optional supplemental test collection:

- [06 California carrot](06_california_carrot_test_supplement.ipynb) collects a
  pilot from DWR 2023 single-crop carrot polygons, at most two batches of 50.
- [07 Denmark cabbage](07_denmark_cabbage_test_supplement.ipynb) downloads
  the 2023 Marker declarations once, counts distinct white and red cabbage
  polygons, and collects them in up to two batches of 50. Run All to resume
  pending imagery and report usable green-up parcels from completed batches.

These supplements check existing development and CropHarvest test footprints and use separate
test campaigns. Preprocessing reports their usable windows by campaign alongside primary JECAM.

For the complete notebook order and handoffs, use [the workflow guide](../../docs/workflow.md). To use shared TIFFs, [import the package](../../docs/sharing_imagery.md) and start preprocessing 01.

The delegated 2025 notebooks default to 50 candidates per crop per batch and targets of 500 per crop. Edit targets to collect more. Active batches resume on rerun. Completed batches allow another numbered batch toward the targets. Candidate availability and locked development assignments can limit totals. Run 12 with the assigned source to assess completed batches while other work remains pending.

## Groupmate workflow for 2025 collection

Give each collector the matching project code and screened reference file under
`data/source_datasets/collection_ready_references_2025/`. Notebook 10 uses
`netherlands_brp.geojson.gz`; notebook 11 uses `mainland_france_rpg.geojson.gz`.
Each collector configures their own Earth Engine project in local settings.

1. Open the assigned collection notebook and run with collection disabled to inspect the plan.
2. Set total `target_parcels` per crop and `parcels_per_batch`. Defaults are 500 per crop and
   50 per crop per batch. Targets count requested candidates; eligible pool size can limit totals.
3. Enable `run_satellite_collection` and rerun. Keep the working folders between runs.
   Active work resumes first. After a batch completes, the next run can open another batch.
4. Open notebook 12, set `source` to the assigned source, and run it to track completed
   imagery and fixed/aligned/matched usable parcels. Pending batch states are shown.
   Reports go to `pipeline_outputs/collector_quality/<source>/`.
5. Increase targets when more candidates are needed. A completed source pool can have
   fewer usable parcels after geometry and imagery checks.

The quality notebook reads the collection handoffs and their associated TIFFs, masks,
labels and timelines. Preserve those folders together. Its reports assess local progress;
final combined preprocessing still screens received datasets together.

## Standalone collector notebooks

The standalone notebook pairs are under `notebooks/standalone/`.
Give the Netherlands collector `netherlands_brp_collection.ipynb` and
`netherlands_brp_quality.ipynb`. Give the France collector
`mainland_france_rpg_collection.ipynb` and `mainland_france_rpg_quality.ipynb`.

Each notebook embeds the matching code and screened references. A Python 3.12+
Jupyter kernel is required. First-run setup installs missing dependencies and
requires internet access. The collector provides their own Earth Engine project.
Set the same persistent `workspace_folder` in both notebooks and keep that folder
between sessions. Run the collection notebook with acquisition disabled to inspect
the first plan, then enable it to collect. Reruns resume active work and open another
batch after completion, up to 50 candidates per crop per batch and 500 per crop total.
Run the matching quality notebook to assess completed batches.

The notebooks create working files automatically. Keep those files together for
resuming and exporting. After a batch finishes, close the notebooks and send the entire working folder through Drive.
Build updated standalone notebooks with
`python tools/build_standalone_collectors.py`.

To transfer an unfinished standalone collection, close the collector's notebook
and copy its entire working folder. On the receiving computer, set
`workspace_folder` to the copied folder and enter the receiver's
`earth_engine_project` in the collection settings. Use a fresh kernel.
The setup cell relocates local metadata paths and updates dependent checksums,
with backups and an interruption recovery journal. Completed selections remain
registered and count toward the 500-per-crop target. Pending cloud tasks still
belong to the original project and require access to it to retrieve results.

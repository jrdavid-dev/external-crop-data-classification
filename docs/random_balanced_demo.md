# Random, geographically balanced Final Demo run

Run these commands from the repository root with the existing environment and archived data. Each command prints its artifact path. A completed stage is reused on repeat invocation. Adaptation and appendix also save each completed window so a stopped run can resume.

```sh
.venv/bin/python tools/run_random_balanced_demo.py select
.venv/bin/python tools/run_random_balanced_demo.py train
.venv/bin/python tools/run_random_balanced_demo.py freeze
.venv/bin/python tools/run_random_balanced_demo.py primary
.venv/bin/python tools/run_random_balanced_demo.py supplemental
.venv/bin/python tools/run_random_balanced_demo.py adaptation
.venv/bin/python tools/run_random_balanced_demo.py appendix
.venv/bin/python tools/run_random_balanced_demo.py paoay
.venv/bin/python tools/run_random_balanced_demo.py packet
```

Selection visits one-degree site cells round-robin and uses seeded random parcel ordering within each cell. It selects 375 European training parcels per crop from the eligible pool with seed 42. Both temporal windows use the same assignments. The scripted selection preserves the existing 375 validation parcels, 73 regional adaptation parcels, and 170 holdout parcels. The DTW archive supplies those locked assignments. Regional labels and DTW distances do not determine which European training parcels are selected.

The runner uses explicit features and model receipts. The normal Training and Testing current-stage pointers advance when those stages are run. Archived run directories and the current Final Demo remain available. Each command uses local inputs. Paoay reuses the January–April 2024 imagery, NAMRIA class 11 mask, and score thresholds. Its model was trained on May–August inputs and local accuracy remains unknown.

## Copy to Final Demo

Use `pipeline_outputs/random_balanced_demo/final_demo_inputs.json` as the receipt index.

- **Sections 2–3.** Read the selection summary and matched feature snapshots for source, site and partition totals, parcel and pixel counts, and chart inputs. Read the training receipt and its validation results for both windows. The archive-wide imagery audit can be carried forward. Recalculate the pinned-training subset of that audit from the new IDs.
- **Section 4.** Read the primary and supplemental score directories for per-crop scores, confusion matrices, and campaign support. The packet provides pooled bootstrap results, paired baseline and window differences, agreement, and regional confusion counts. The holdout observation dates and window boundaries are unchanged.
- **Section 5.** Use both saved adaptation JSON files for the controls, full mixed grid, crop-level results, predictions, and actual normalized weights. The packet provides paired intervals. Use the holdout rankings descriptively.
- **Section 6.** Use `paoay/maps.json` and each map bundle's `areas.csv`, plus the PNGs, interactive HTML, and `paoay/seven_outlines.json`. Keep the earlier 472-parcel and DTW-based maps as historical artifacts. The interactive HTML and figures are ready to copy or link.
- **Section 7 and appendix.** Use the two appendix JSON files for the five current-split feature and classifier comparisons. Update the takeaway and replace current-run DTW wording and links. Keep prior comparisons historical.

The packet stages evidence for the notebook edit. It does not overwrite the current notebook.

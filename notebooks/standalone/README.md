# Groupmate setup, collection and Drive handoff

Collect carrot, cabbage and potato in batches of **50 candidates per crop**, toward **500 requested candidates per crop**. The quality notebook reports how many are usable.

## 1. Download your two notebooks

On GitHub, use **Download raw file** and keep the `.ipynb` extension. Save your two files together.

| Assignment | Collection | Quality |
|---|---|---|
| Netherlands | `netherlands_brp_collection.ipynb` | `netherlands_brp_quality.ipynb` |
| Mainland France | `mainland_france_rpg_collection.ipynb` | `mainland_france_rpg_quality.ipynb` |

Each notebook embeds supporting code and screened references. The Dutch files are approximately 51 MB each and the French files approximately 14 MB each.

## 2. Set up Python and Jupyter

1. Install Python **3.12 or newer**. Python 3.13 matches the tested environment.
2. Open Terminal or PowerShell in the folder where you saved the notebooks.
3. Run the commands for your operating system.

Windows PowerShell:

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip jupyterlab ipykernel
.venv\Scripts\python.exe -m ipykernel install --user --name crop-collector --display-name "Crop collector"
.venv\Scripts\python.exe -m jupyter lab
```

macOS/Linux:

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install --upgrade pip jupyterlab ipykernel
.venv/bin/python -m ipykernel install --user --name crop-collector --display-name "Crop collector"
.venv/bin/python -m jupyter lab
```

4. Open your collection notebook in Jupyter.
5. Select the **Crop collector** kernel.
6. Use persistent local storage with enough space for imagery. Keep the working folder between sessions.

## 3. Create your Google Earth Engine project

1. Sign into Google Cloud with the Google account you will use for collection.
2. Open the project selector and choose **New Project**.
3. Give the project a recognizable name, create it, and select it.
4. Copy the **project ID** from project information. This is the identifier you enter in the notebook.
5. Open Earth Engine configuration with that project selected.
6. Register for the applicable use type. For eligible noncommercial research, complete the noncommercial registration and verification questionnaire.
7. Complete any verification Google requests.
8. Open the Earth Engine API page with the same project selected and click **Enable** if needed.
9. For an institution-managed project, ask its administrator for the permissions needed to use Earth Engine.

The project needs registration, the enabled API and appropriate permissions. Follow Google's current instructions if the screens differ. [Cloud Console](https://console.cloud.google.com/) · [Earth Engine configuration](https://console.cloud.google.com/earth-engine/configuration) · [Enable the API](https://console.cloud.google.com/apis/library/earthengine.googleapis.com) · [Official access instructions](https://developers.google.com/earth-engine/guides/access)

## 4. Configure the collection notebook

Find the settings cell near the top and start with:

```python
run_satellite_collection = False
submit_only = False
parcels_per_batch = 50
target_parcels = {"carrot": 500, "cabbage": 500, "potato": 500}
candidate_crops = ("carrot", "cabbage", "potato")
install_dependencies = True
earth_engine_project = "YOUR_ACTUAL_PROJECT_ID"
```

Use your assigned working folder.

Netherlands:

```python
workspace_folder = "netherlands_brp_2025_work"
```

Mainland France:

```python
workspace_folder = "mainland_france_rpg_2025_work"
```

The setup cell prints the full working-folder location. Use that same location in both notebooks. An absolute path is useful if Jupyter starts in a different folder later.

| Setting | When to use it |
|---|---|
| `install_dependencies = True` | First run or when packages are missing. Setup installs missing packages. |
| `install_dependencies = False` | Later runs in the same configured Python environment. If setup reports missing packages, change it back to `True`. |
| `run_satellite_collection = False` | Review references and the local collection plan. |
| `run_satellite_collection = True` | Submit imagery requests and retrieve finished results. |
| `submit_only = False` | Normal operation, including retrieval of finished results on reruns. |
| `submit_only = True` | Submit work for later retrieval. Change it back to `False` to collect finished results. |

Keep the working folder, crop list and batch size consistent while a batch is active.

## 5. Review the first plan

1. Keep `run_satellite_collection = False`.
2. Choose **Run → Run All Cells**.
3. Wait for installation and reference validation.
4. Review the parcel counts and workload table.
5. Confirm a maximum of **150 selected parcels**, up to 50 per crop.
6. Confirm collection status is **Disabled**.
7. Note the printed working-folder location.

This saves the first selection and plan locally.

## 6. Authenticate and collect imagery

1. Set `run_satellite_collection = True`.
2. Keep `submit_only = False`.
3. Run the notebook again from top to bottom.
4. Complete any Google sign-in and permission prompts.
5. Use the Google account with access to the configured project.
6. Review the collection status when the run ends.

Saved credentials may allow authentication without another browser popup. If the project setting is blank, the project-ID prompt appears beneath the running cell in Jupyter. [Official authentication instructions](https://developers.google.com/earth-engine/guides/auth)

If you need to authenticate again, run a separate cell and then rerun collection:

```python
import ee
ee.Authenticate(force=True)
ee.Initialize(project=earth_engine_project)
```

## 7. Repeat collection until the target is reached

1. If work is pending, rerun with the same working folder and `submit_only = False`.
2. Finished imagery is downloaded and published as annual TIFFs.
3. After a batch completes, the next run can open another batch toward the targets.
4. Continue until 500 requested candidates per crop are reached or the eligible pool is exhausted.

There are up to **10 full batches**. One batch can require multiple notebook runs. Saved selections prevent subsequent batches from selecting the same parcel records again.

Targets count requested candidates. Geometry checks, imagery quality and window eligibility can reduce the usable count.

## 8. Run the quality notebook

1. Open the matching quality notebook.
2. Select the **Crop collector** kernel environment.
3. Set `workspace_folder` to the same full path used by collection.
4. Set `install_dependencies = False` once setup has succeeded in that Python environment.
5. Run all cells after a collection batch completes.

| Column | Meaning |
|---|---|
| `requested` | Unique planned parcel groups found in saved plans |
| `downloaded` | Parcels in completed batches available to the audit |
| `imagery_pass` | Parcels with at least one interval passing the imagery gate |
| `fixed` | Parcels producing usable fixed-window features |
| `aligned` | Parcels producing usable aligned-window features |
| `matched` | Parcels sharing a usable pixel location in both window recipes |
| `awaiting_completed_batch` | Requested parcels outside the assessed completed batches |

The notebook also shows pending batch states and saves interval failure details. Check **matched** for the paired window comparison. An imagery pass alone can still lack a complete usable window.

Reports are inside the working folder under `pipeline_outputs/collector_quality/`.

## 9. Send the whole working folder through Google Drive

1. Wait for the current collection batch to finish.
2. Run the quality notebook and save both notebooks.
3. Shut down both notebook kernels so files stop changing.
4. Upload the **entire working folder** to Google Drive.
5. Include the matching collection and quality notebooks alongside it.
6. Share the Drive folder with the project lead and send its link.
7. Report the dataset and whether the latest batch completed.

Upload the complete `netherlands_brp_2025_work/` or `mainland_france_rpg_2025_work/` folder.

```text
<dataset>_2025_work/
├── workspace_location.json
├── settings.local.json
├── runtime_<version>/
├── data/
│   ├── external/
│   └── pipeline_workspace/
│       ├── collection_campaigns/
│       ├── imagery_collection_records/
│       └── annual_sentinel2_imagery/
└── pipeline_outputs/
    ├── collection/
    └── collector_quality/
```

Folders appear as their stages run. Preserve all existing contents, including TIFFs, labels, masks, timelines and collection state. Upload to Drive manually using its folder-upload feature. Keep the local copy until the receiver confirms the transfer.

## 10. Continue on the receiver's computer

1. Download the whole working folder and matching notebooks.
2. Open the collection notebook in a fresh Python 3.12+ kernel.
3. Set `workspace_folder` to the received folder's full path.
4. Enter the receiver's `earth_engine_project`.
5. Use `install_dependencies = True` for first-time setup on that computer.
6. Start with `run_satellite_collection = False` and review the saved state.
7. Setup relocates paths and updates dependent checksums, preserving metadata backups.
8. Set collection to `True` and rerun to continue toward the target.
9. Point the quality notebook to the same received working folder.

Completed selections count toward the existing target. Pending cloud jobs require access to the original collector's project. Hand over after a batch completes for the simplest continuation.

## Troubleshooting

| Situation | Action |
|---|---|
| No Earth Engine popup | Check collection is `True`. Existing credentials can already authorize the session. |
| Project or API access error | Verify the project ID, registration, API enablement and account permissions. |
| Missing packages | Set `install_dependencies = True` and rerun setup. Restart the kernel if requested. |
| Runtime-change message | Restart the kernel and run from the beginning. |
| Zero quality counts | Confirm a batch completed and both notebooks use the same working folder. |
| Pending imagery | Rerun with `submit_only = False` to retrieve finished results. |
| Matched counts below the collection target | Review quality and window failures. The target counts candidates. |

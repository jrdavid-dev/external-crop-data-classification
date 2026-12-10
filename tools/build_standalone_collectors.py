"""Build self-contained collector notebooks with embedded code and reference data."""

import base64
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]


def payload(files):
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w") as archive:
        for path in files:
            archive.add(path, arcname=path.relative_to(ROOT), recursive=False)
    return gzip.compress(stream.getvalue(), mtime=0)


def bootstrap(data, source):
    encoded = base64.b64encode(data).decode()
    digest = hashlib.sha256(data).hexdigest()
    return f'''# Embedded runtime and screened references. Run this cell before collection or quality.
import base64
import gzip
import hashlib
import io
import os
import sys
import tarfile
from pathlib import Path

if sys.version_info < (3, 12):
    raise RuntimeError("Choose a Python 3.12+ kernel.")
source = {source!r}
workspace = Path(workspace_folder).expanduser().resolve()
workspace.mkdir(parents=True, exist_ok=True)
embedded = {encoded!r}
data = base64.b64decode(embedded)
if hashlib.sha256(data).hexdigest() != {digest!r}:
    raise ValueError("Embedded runtime checksum mismatch")
runtime = workspace / "runtime_{digest[:12]}"
if not (runtime / ".ready").exists():
    runtime.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(gzip.decompress(data)), mode="r") as archive:
        archive.extractall(runtime, filter="data")
    (runtime / ".ready").write_text({digest!r})
# Keep collection data outside the versioned runtime so reruns retain their state.
root = workspace
reference_folder = root / "data/source_datasets/collection_ready_references_2025"
reference_folder.mkdir(parents=True, exist_ok=True)
import shutil
for path in (runtime / "data/source_datasets/collection_ready_references_2025").glob("*.gz"):
    target = reference_folder / path.name
    if target.exists() and hashlib.sha256(target.read_bytes()).digest() != hashlib.sha256(path.read_bytes()).digest():
        raise ValueError(f"Reference changed: {{target}}")
    if not target.exists():
        shutil.copyfile(path, target)
sys.path.insert(0, str(runtime / "src"))
if "crop_pipeline" in sys.modules and not Path(sys.modules["crop_pipeline"].__file__).resolve().is_relative_to(runtime):
    raise RuntimeError("Restart the kernel before switching embedded runtime versions.")
from crop_pipeline import notebook_setup
from crop_pipeline.sources.portable_workspace import relocate
relocate(root)
notebook_setup.prepare_environment(runtime, install_missing=install_dependencies)
os.chdir(root)
settings_path = root / "settings.local.json"
settings = notebook_setup.ensure_local_settings(settings_path)
if globals().get("earth_engine_project", "").strip():
    settings["earth_engine_project"] = earth_engine_project.strip()
    notebook_setup.save_settings(settings_path, settings)
report_root = (root / Path(settings.get("report_root", "data/pipeline_workspace/inventory")).expanduser()).resolve()
from crop_pipeline.notebook_display import show_mapping, show_table
print("Working folder:", root)
'''


def code(text, identifier):
    return {"cell_type": "code", "id": identifier, "metadata": {},
            "source": text.splitlines(keepends=True), "execution_count": None, "outputs": []}


def main():
    output = ROOT / "notebooks/standalone"
    output.mkdir(parents=True, exist_ok=True)
    files = sorted((ROOT / "src/crop_pipeline").rglob("*.py"))
    files += [ROOT / "requirements-notebooks.txt", ROOT / "pyproject.toml"]
    for number, source in [("10", "netherlands_brp"), ("11", "mainland_france_rpg")]:
        reference = ROOT / f"data/source_datasets/collection_ready_references_2025/{source}.geojson.gz"
        data = payload(files + [reference])
        setup = bootstrap(data, source)
        path = ROOT / f"notebooks/data_collection/{number}_{source}_2025_collection.ipynb"
        notebook = json.loads(path.read_text())
        notebook["cells"][0]["source"] = [
            f"# Standalone {source.replace('_', ' ').title()} 2025 collection\n",
            "Save this notebook and the matching quality notebook in your notebook folder. ",
            "Choose a Python 3.12+ kernel. Set a persistent working folder below. ",
            "Keep that folder for every rerun. Embedded code and references are restored automatically.\nTransfer the entire working folder to continue on another computer. Set workspace_folder to its new location and enter your own earth_engine_project. Pending cloud jobs require access to the original project.\n",
        ]
        settings = "".join(notebook["cells"][2]["source"])
        settings += f'\nworkspace_folder = "{source}_2025_work"\ninstall_dependencies = True\nearth_engine_project = ""  # Enter your own project ID when taking over collection\n'
        notebook["cells"][2] = code(settings, "settings")
        notebook["cells"][3] = code(setup, "embedded-runtime")
        notebook["cells"][4]["source"] = ["## 2. Obtain references\nThe embedded screened snapshot is restored in the working folder automatically."]
        notebook["cells"] = notebook["cells"][:16]
        notebook["cells"].append({
            "cell_type": "markdown", "id": "whole-workspace-handoff", "metadata": {},
            "source": [
                "## Send your working folder\n",
                "After a batch finishes, close both notebooks and upload the entire workspace_folder to Drive. ",
                "Send its link with the matching collection and quality notebooks. ",
                "The receiver sets workspace_folder to the received location, enters their own Earth Engine project, ",
                "and runs the collection notebook in a fresh kernel to continue from the saved selections.\n",
            ],
        })
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                cell["execution_count"], cell["outputs"] = None, []
        (output / f"{source}_collection.ipynb").write_text(json.dumps(notebook, indent=1)+"\n")
        quality = json.loads((ROOT / "notebooks/data_collection/12_collector_quality.ipynb").read_text())
        quality["cells"].insert(1, code(
            f'workspace_folder = "{source}_2025_work"\ninstall_dependencies = True', "settings"))
        quality["cells"].insert(2, code(setup, "embedded-runtime"))
        body = "".join(quality["cells"][3]["source"])
        start = body.index("run, counts, states")
        quality["cells"][3] = code(
            "from crop_pipeline.sources import delegated\nfrom IPython.display import display\nimport pandas as pd\n"
            + body[start:].replace("report, source,", "report_root, source,"), "quality-report")
        quality["cells"][0]["source"] += [
            "\nUse the same workspace_folder as the collection notebook. ",
            "This notebook assesses completed batches while other batches remain pending. It uses the final demo 25-day onset timing recovery with the existing 80% imagery gate.\n"]
        (output / f"{source}_quality.ipynb").write_text(json.dumps(quality, indent=1)+"\n")
        print(source, "collection and quality notebooks built")


if __name__ == "__main__":
    main()

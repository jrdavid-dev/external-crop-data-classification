"""Apply the final demo's 25-day timing recovery to a local diagnostic run."""

import json
from pathlib import Path

from crop_pipeline import lean_preprocessing as lean
from crop_pipeline.common import save_json


def apply_demo_timing(window_path, report):
    """Reuse the demo recipe and materialize its fixed/aligned window records."""
    window_path = Path(window_path)
    run = window_path.parent
    saved = json.loads((run / "quality.json").read_text())
    settings = json.loads((run / "seasons/automatic_timing_policy.json").read_text())
    configuration = json.loads((run / "seasons/review/frozen_configuration.template.json").read_text())
    configuration.update(cycle_selection_policy="earliest_complete",
                         automatic_timing_policy=settings["quality_policy"])
    scratch = run / "demo_timing"
    scratch.mkdir(exist_ok=True)
    indexed, _, _ = lean.finalize_indices(
        window_path, saved["regions"], saved, report, scratch,
        settings["detector_parameters"], settings["quality_policy"], configuration, [],
    )
    data = json.loads(window_path.read_text())
    for recipe in ("fixed", "aligned"):
        rows = []
        for (path, span), details in indexed[recipe].values():
            with Path(path).open("rb") as stream:
                stream.seek(span[0])
                row = json.loads(stream.read(span[1]))
            rows.append({**row, **details})
        data[recipe] = rows
    data["timing_policy"] = lean.POLICY
    destination = run / "windows_25d.json"
    save_json(destination, data)
    return destination

"""Run the IGARSS 2027 revision analyses as sealed stages under random_balanced_demo/revision.

Each stage writes into ``pipeline_outputs/random_balanced_demo/revision/<stage>/`` and seals
it with ``notebook_workflow._seal``. A completed stage is never recomputed; delete nothing,
start a new stage name instead. See docs/analysis_plan_2026-12-10.md.
"""

import argparse
from pathlib import Path

from crop_pipeline.revision import inputs
from crop_pipeline.training import notebook_workflow as workflow
from crop_pipeline.windows.seasons import file_sha256

ROOT = Path(__file__).resolve().parents[1]
REVISION = ROOT / inputs.REVISION


def foundation(folder):
    from crop_pipeline.revision import foundation as stage
    return stage.run(ROOT, folder)


def spatial(folder):
    from crop_pipeline.revision import spatial as stage
    return stage.run(ROOT, folder)


def statistics(folder):
    from crop_pipeline.revision import evaluation as stage
    return stage.run(ROOT, folder)


def exclusions(folder):
    from crop_pipeline.revision import exclusions as stage
    return stage.run(ROOT, folder)


def diagnostics(folder):
    from crop_pipeline.revision import diagnostics as stage
    return stage.run(ROOT, folder)


def profiles(folder):
    from crop_pipeline.revision import profiles as stage
    return stage.run(ROOT, folder)


def applicability(folder):
    from crop_pipeline.revision import applicability as stage
    return stage.run(ROOT, folder)


STAGES = {"foundation": foundation, "spatial": spatial, "statistics": statistics,
          "exclusions": exclusions, "diagnostics": diagnostics, "profiles": profiles,
          "applicability": applicability}


def run(stage):
    pointer = REVISION / f"{stage}.json"
    if pointer.exists():
        recorded = inputs.load_json(pointer)
        if file_sha256(recorded["artifact"]) != recorded["sha256"]:
            raise ValueError(f"Saved stage artifact changed: {recorded['artifact']}")
        workflow._verify(recorded["artifact"], stage)
        print(f"Already complete: {recorded['artifact']}")
        return Path(recorded["artifact"])
    folder = REVISION / stage
    if folder.exists() and any(folder.iterdir()):
        raise ValueError(f"Incomplete earlier attempt in {folder}; move it aside before rerunning")
    folder.mkdir(parents=True, exist_ok=True)
    metadata = STAGES[stage](folder) or {}
    receipt = workflow._seal(folder, stage, plan="docs/analysis_plan_2026-12-10.md", **metadata)
    inputs.save(pointer, {"artifact": str(receipt), "sha256": file_sha256(receipt)})
    print(receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=[*STAGES, "all"])
    args = parser.parse_args()
    for stage in (STAGES if args.stage == "all" else [args.stage]):
        run(stage)


if __name__ == "__main__":
    main()

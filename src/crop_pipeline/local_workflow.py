"""Run the existing preprocessing and training stages on verified local data."""

import argparse
from pathlib import Path

from crop_pipeline import preprocessing_workflow as preprocessing
from crop_pipeline.sources import test_cohort
from crop_pipeline.training import notebook_workflow
from crop_pipeline.windows import external


def run(repository):
    root, report, _ = preprocessing.paths(repository)
    # Fail before publishing stage outputs if the intended inputs are incomplete.
    sources, _ = external.snapshot(report)
    development = {test_cohort.source_role(source["source_name"]) for source in sources}
    missing = {"mainland_france_rpg", "netherlands_brp"} - development
    if missing:
        raise FileNotFoundError("Missing registered development handoffs: " + ", ".join(sorted(missing)))
    if not test_cohort.kenya_cabbage_sources(report):
        raise FileNotFoundError("Missing registered Kenya cabbage primary test handoffs")
    quality = preprocessing.audit(root)
    windows = preprocessing.select(root, quality, final_timing=True)
    features = preprocessing.export_features(root, windows)
    return notebook_workflow.train(root, features.parent / "features_development.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, default=Path.cwd())
    args = parser.parse_args()
    try:
        print(run(args.repository))
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")

"""B8: markdown for the final demo, built only from sealed revision receipts.

Nothing is computed here beyond formatting numbers that the sealed stages already hold.
"""

import base64
from pathlib import Path

from crop_pipeline.revision import (applicability, diagnostics, evaluation, exclusions, foundation, inputs,
                                    profiles, spatial)
from crop_pipeline.revision.statistics import format_interval
from crop_pipeline.training import notebook_workflow as workflow

ANCHOR = '<a id="revision-analyses"></a>'
WINDOWS = {"fixed_matched": "Fixed", "aligned_matched": "Green-up"}
MODELS = {"constant_carrot": "Constant carrot", "direct": "Direct transfer", "adaptation_only": "Target-only",
          "mixed_1x": "Joint 1×"}


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def percent(value):
    return "—" if value is None else f"{100 * value:.1f}%"


def number(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}"


def link(root, path, label):
    relative = Path(path).resolve().relative_to(Path(root).resolve())
    return f"[{label}](../{relative.as_posix()})"


def learning_curve_run(root):
    """Most recent sealed learning-curve run that used the random-balanced selection."""
    runs = sorted((Path(root) / "pipeline_outputs/adaptation_learning_curve").glob("run_*/adaptation_learning_curve.json"),
                  key=lambda path: path.stat().st_mtime)
    for receipt in reversed(runs):
        _, metadata = workflow._verify(receipt, "adaptation_learning_curve")
        if metadata.get("selection") == "random_balanced":
            return receipt, metadata
    return None, None


def principal_table(stats):
    uniform = stats["uniform_random"]
    rows = []
    for window, name in WINDOWS.items():
        for entry in stats["principal"]:
            if entry["window"] == window and entry["model"] in MODELS:
                verdict = ("below chance" if entry["below_uniform_chance"] else
                           "above chance" if entry["above_uniform_chance"] else "not distinguishable from chance")
                rows.append([name, MODELS[entry["model"]], format_interval(entry["macro_f1"]),
                             format_interval(entry["overall_accuracy"]),
                             verdict if entry["model"] != "constant_carrot" else "—"])
    sim = uniform["simulated"]["macro_f1"]
    rows.append(["Both", "Uniform random", f"{uniform['expected']['macro_f1']:.3f} "
                 f"(2.5–97.5%: {sim['p2_5']:.3f}–{sim['p97_5']:.3f})",
                 f"{uniform['expected']['overall_accuracy']:.3f}", "—"])
    return table(["Window", "Model", "Macro-F1 [95% CI]", "Accuracy [95% CI]", "Versus uniform random"], rows)


def difference_rows(stats, family):
    return [[d["comparison"], format_interval(d["difference"]), d["verdict"]]
            for d in stats["differences"] if d["family"] == family and d["metric"] == "macro_f1"]


def sections(root):
    stats = evaluation.load(root)
    space = spatial.load(root)
    diag = diagnostics.load(root)
    curves = profiles.load(root)
    apply = applicability.load(root)
    audit = exclusions.load(root)
    base = foundation.load(root)
    cells = []
    nt = stats["negative_transfer_claimed"]
    cells.append(("markdown", f"""{ANCHOR}

## Revision analyses (IGARSS 2027)

These results follow the [analysis plan](../docs/analysis_plan_2026-12-10.md) written on 10 December 2026, before the analyses were run. Every number below is read from a sealed receipt under `pipeline_outputs/random_balanced_demo/revision/`; the frozen forests, parcels, windows and holdout are unchanged. The saved demo predictions were reproduced exactly from the frozen models (validation Macro-F1 {base['checks']['values']['fixed_matched:validation:frozen_macro_f1']:.3f} fixed and {base['checks']['values']['aligned_matched:validation:frozen_macro_f1']:.3f} green-up; reproduction failures: {len(base['checks']['failures'])}).

Intervals use 10,000 parcel resamples stratified by campaign × reference crop (seed 42). A difference is **supported** when its 95% interval excludes zero and **not distinguishable** otherwise. A model is **below chance** only if its whole Macro-F1 interval lies below the uniform-random expectation.

### Principal results with intervals (E7)

{principal_table(stats)}

| Primary comparison (Macro-F1) | Difference [95% CI] | Verdict |
| --- | --- | --- |
""" + "\n".join("| " + " | ".join(row) + " |" for row in difference_rows(stats, "primary")) + f"""

Negative transfer (joint 1× wholly below target-only) is claimed for the **green-up window: {'yes' if nt['aligned_matched'] else 'no'}** and the **fixed window: {'yes' if nt['fixed_matched'] else 'no'}**.

<details>
<summary>Secondary comparisons and the baseline check</summary>

{table(["Comparison (Macro-F1)", "Difference [95% CI]", "Verdict"], difference_rows(stats, "secondary") + difference_rows(stats, "baseline"))}

</details>

{link(root, stats['folder'] / 'statistics.json', 'Statistics receipt')} · [Testing 07](testing/07_statistical_evaluation.ipynb)"""))

    cv = space["summary"]
    cv_rows = []
    for row in space["cv"].to_dict("records"):
        cv_rows.append([WINDOWS[row["window"]], row["design"].replace("_", " "), row["folds"], number(row["macro_f1"]),
                        percent(row["accuracy"]), number(row["recall:cabbage"], 2)])
    drop_rows = [[WINDOWS[d["window"]], d["blocked_design"].replace("_", " "), format_interval(d["random_minus_blocked"]),
                  d["verdict"]] for d in cv["drops"]]
    audit_summary = cv["audit_summary"]
    cells.append(("markdown", f"""### Does random cross-validation overstate regional accuracy? (E9)

Target-only forests were cross-validated on all 243 regional parcels (73 adaptation + 170 holdout), once with random parcel folds and once with spatially blocked folds ({cv['block_counts']['blocked_0.05']} blocks at 0.05°, {cv['block_counts']['blocked_0.1']} at 0.1°). This is separate from the fixed-holdout results.

{table(["Window", "Design", "Folds", "Pooled Macro-F1", "Accuracy", "Cabbage recall"], cv_rows)}

{table(["Window", "Blocked design", "Random − blocked [95% CI]", "Verdict"], drop_rows)}

At 0.1°, no 5-fold split kept all three crops in every fold, so 3 folds were used. Holdout parcels lie a median {audit_summary['nearest_adaptation_km_median']:.1f} km from the nearest adaptation parcel; {audit_summary['share_0.05_block']} of 170 share a 0.05° block with one and {audit_summary['share_dtw_block']} share a DTW spatial block.

{link(root, space['folder'] / 'spatial.json', 'Spatial receipt')} · [Testing 08](testing/08_spatial_generalization.ipynb)"""))

    e1 = diag["summary"]["e1"]
    e1_rows = []
    for item in e1["comparisons"]:
        for subset in ("covered", "uncovered"):
            d = item[subset]
            e1_rows.append([MODELS[item["model"]], subset, d["parcels"], percent(d["accuracy"]),
                            number(d["macro_f1"]),
                            " / ".join(f"{v['correct']}/{v['support']}" for v in d["per_crop"].values())])
    e1_diff = [[MODELS[i["model"]], format_interval(i["accuracy_covered_minus_uncovered"]), i["verdict"]]
               for i in e1["comparisons"]]
    domain = diag["summary"]["e3_domain_classifier"]
    image = base64.b64encode((curves["folder"] / "e2_ndvi_curves.png").read_bytes()).decode()
    centroid = diag["summary"]["e4_nearest_centroid"]
    e5 = diag["e5"]
    small = (e5[(e5["window"] == "aligned_matched") & (e5["pixel_bin"] == "1-3")]
             .groupby("model")["correct"].mean().to_dict())
    cells.append(("markdown", f"""### What drives the transfer gap? (E1–E5)

**E1. Is the observation date inside the window?** The green-up window covers the field observation date for {e1['counts']['covered']} of 170 holdout parcels, the fixed May–August window for {len(e1['fixed_covered_parcels'])} (all Kenya cabbage). Green-up models, covered versus uncovered parcels:

{table(["Model", "Subset", "Parcels", "Accuracy", "Macro-F1", "Correct carrot / cabbage / potato"], e1_rows)}

{table(["Model", "Accuracy covered − uncovered [95% CI, unpaired]", "Verdict"], e1_diff)}

The uncovered subset is small and mostly carrot and cabbage, so coverage and crop mix are confounded.

**E2. Crop NDVI curves.** Madagascar crops peak in March, before the May–August fixed window; European potato peaks in early July and carrot and cabbage later. Archives are calendar years, so Madagascar seasons that cross 1 January are cut.

![E2: parcel median NDVI per half-month, Europe versus Madagascar holdout.](attachment:e2_ndvi_curves.png)

**E3. Feature shift.** A domain classifier separates European training pixels from regional pixels almost perfectly (ROC-AUC {domain['fixed_matched:held_out']['auc']:.3f} fixed and {domain['aligned_matched:held_out']['auc']:.3f} green-up on the holdout; {domain['fixed_matched:adaptation']['auc']:.3f} and {domain['aligned_matched:adaptation']['auc']:.3f} on the adaptation pool), even with crop mix matched.

**E4. Nearest European centroid.** Assigning each holdout parcel to the nearest European crop centroid gives {percent(centroid['fixed_matched']['all_features']['accuracy'])} (fixed) and {percent(centroid['aligned_matched']['all_features']['accuracy'])} (green-up) accuracy and agrees with the forest on {percent(centroid['fixed_matched']['all_features']['agreement_with_model'])} and {percent(centroid['aligned_matched']['all_features']['agreement_with_model'])} of parcels.

**E5. Usable pixels.** On parcels with only 1–3 usable pixels, green-up accuracy is {percent(small['direct'])} for direct transfer and {percent(small['adaptation_only'])} for target-only forests, so few pixels alone do not explain the transfer gap (within-crop tables in Testing 06).

{link(root, diag['folder'] / 'diagnostics.json', 'Diagnostics receipt')} · {link(root, curves['folder'] / 'profiles.json', 'NDVI curves receipt')} · [Testing 06](testing/06_transfer_gap_diagnostics.ipynb)""",
                  {"e2_ndvi_curves.png": {"image/png": image}}))

    e6 = apply["e6"]
    e6_rows = []
    for level in ("pixel", "parcel"):
        for window, name in WINDOWS.items():
            for partition, label in (("validation", "European validation"), ("held_out", "Holdout")):
                r = e6[(e6["level"] == level) & (e6["window"] == window) & (e6["partition"] == partition)
                       & (e6["crop"] == "all")].iloc[0]
                e6_rows.append([level, name, label, percent(r["share_passing"]),
                                percent(None if r["accuracy_passing"] != r["accuracy_passing"] else r["accuracy_passing"])])
    e12 = apply["summary"]["e12"]
    e12_rows = [[name, percent(e12[w]["held_out"]["inside_fraction"]),
                 f"{e12[w]['held_out_parcels_inside']['parcels']} / {percent(e12[w]['held_out_parcels_inside']['accuracy'])}",
                 f"{e12[w]['held_out_parcels_outside']['parcels']} / {percent(e12[w]['held_out_parcels_outside']['accuracy'])}"]
                for w, name in WINDOWS.items()]
    cells.append(("markdown", f"""### Can the model tell when it is wrong? (E6, E12)

The Paoay confidence rule (top probability ≥ 0.60 and lead ≥ 0.10) on the frozen forests:

{table(["Level", "Window", "Population", "Share passing", "Accuracy when passing"], e6_rows)}

Area of applicability (Meyer & Pebesma 2021) of holdout pixels against the European training pixels:

{table(["Window", "Holdout pixels inside", "Parcels inside / accuracy", "Parcels outside / accuracy"], e12_rows)}

The confidence rule passes far fewer holdout predictions than validation predictions, but almost every holdout prediction it passes is wrong. The area of applicability keeps most holdout pixels inside, and parcels inside are no more accurate than parcels outside. Neither check identifies which holdout predictions are correct. The Paoay applicability map was not rebuilt.

{link(root, apply['folder'] / 'applicability.json', 'Applicability receipt')} · [Testing 09](testing/09_model_applicability.ipynb)"""))

    funnel = audit["funnel"]
    totals = funnel[funnel["country"] == "all"]
    steps = [[i, row["step"], row["parcels"]] for i, row in enumerate(totals.to_dict("records"))]
    receipt, metadata = learning_curve_run(root)
    curve_text = "The learning curve was not rerun on the random-balanced split."
    if receipt is not None:
        import pandas as pd

        scores = pd.read_csv(receipt.parent / "scores.csv")
        positive = scores[scores["budget"] > 0]
        median = positive.groupby(["window", "model", "budget"])["macro_f1"].median().unstack("budget")
        header = ["Window", "Model", *[str(b) for b in median.columns]]
        rows = [[WINDOWS[w], {"adaptation_only": "Target-only", "mixed": "Joint 1×"}[m],
                 *[number(v) for v in values]] for (w, m), values in median.iterrows()]
        curve_text = (f"Median holdout Macro-F1 across five nested draws by regional parcel budget (73 = full pool, one fit). "
                      f"The spread across draws is subset variation, not test uncertainty.\n\n{table(header, rows)}\n\n"
                      f"{link(root, receipt, 'Learning-curve receipt')} · [Testing 05](testing/05_adaptation_learning_curve.ipynb)")
    cells.append(("markdown", f"""### How many regional labels? (E8)

{curve_text}

### Exclusion audit (E7)

Regional parcels remaining after each rule, rebuilt per parcel from the saved preprocessing run:

{table(["Step", "Rule", "Parcels"], steps)}

The aligned-window 80% rule and pixel matching cannot be separated in the saved artifacts, and Kenya screening before the pinned nine-parcel registration is not rebuilt. {link(root, audit['folder'] / 'exclusions.json', 'Exclusion receipt')}"""))
    return cells


def percent_interval(interval):
    if interval["ci_low"] is None:
        return percent(interval["estimate"])
    return (f"{100 * interval['estimate']:.1f}% [{100 * interval['ci_low']:.1f}, "
            f"{100 * interval['ci_high']:.1f}]")


def primary_interval_table(root):
    """Replacement for the demo's primary parcel-level table, with intervals."""
    stats = evaluation.load(root)
    checks = foundation.load(root)["checks"]["values"]
    get = {(p["window"], p["model"]): p for p in stats["principal"]}
    columns = [(w, m) for m in ("direct", "constant_carrot") for w in WINDOWS]
    rows = [["Macro-F1 [95% CI]"] + [format_interval(get[key]["macro_f1"]) for key in columns],
            ["Accuracy [95% CI]"] + [percent_interval(get[key]["overall_accuracy"]) for key in columns],
            ["Validation minus holdout Macro-F1"] + [
                f"{checks[f'{w}:validation:frozen_macro_f1'] - checks[f'{w}:held_out:frozen_macro_f1']:.3f}"
                for w in WINDOWS] + ["—", "—"]]
    expected = stats["uniform_random"]["expected"]
    header = ["Parcel-level metric", "Fixed", "Green-up", "Fixed majority", "Green-up majority"]
    note = (f"Uniform random guessing on these crop counts would score Macro-F1 {expected['macro_f1']:.3f} and "
            f"accuracy {100 * expected['overall_accuracy']:.1f}%. Both frozen forests fall wholly below that "
            f"Macro-F1 expectation (Testing 07).")
    below = all(get[w, "direct"]["below_uniform_chance"] for w in WINDOWS)
    return table(header, rows) + ("\n\n" + note if below else "")

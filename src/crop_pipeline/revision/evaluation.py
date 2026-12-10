"""B3 / E7: principal results with intervals, chance baselines and paired differences."""

from collections import Counter

from crop_pipeline.revision import inputs, statistics

WINDOW_NAMES = {"fixed_matched": "fixed", "aligned_matched": "aligned"}
PRINCIPAL = ("direct", "adaptation_only", "mixed_1x")
VARIANTS = ("shape_only", "single_half_month", "tuned_rf", "xgboost")


def comparisons():
    """``(family, label, (window, model) first, (window, model) second)``: second − first."""
    yield ("primary", "aligned − fixed, direct transfer", ("fixed_matched", "direct"), ("aligned_matched", "direct"))
    for window, name in WINDOW_NAMES.items():
        yield ("primary", f"target-only − direct, {name}", (window, "direct"), (window, "adaptation_only"))
    for window, name in WINDOW_NAMES.items():
        yield ("primary", f"joint 1× − target-only, {name} (negative-transfer test)",
               (window, "adaptation_only"), (window, "mixed_1x"))
    yield ("secondary", "aligned target-only − fixed target-only",
           ("fixed_matched", "adaptation_only"), ("aligned_matched", "adaptation_only"))
    for window, name in WINDOW_NAMES.items():
        for variant in VARIANTS:
            yield ("secondary", f"{variant} − baseline RF, {name}", (window, "baseline_rf"), (window, variant))
    for window, name in WINDOW_NAMES.items():
        yield ("baseline", f"direct − constant carrot, {name}", (window, "constant_carrot"), (window, "direct"))


def members(root):
    predictions = inputs.saved_predictions(root)
    for window in WINDOW_NAMES:
        predictions[window, "constant_carrot"] = statistics.constant_member(predictions[window, "direct"], "carrot")
    return predictions


def run(root, folder):
    predictions = members(root)
    holdout = predictions["fixed_matched", "direct"]
    expectation = statistics.uniform_random_expectation(Counter(row[1] for row in holdout.values()))
    simulated = statistics.uniform_random_simulation(holdout)
    principal = []
    for window, name in WINDOW_NAMES.items():
        names = ["constant_carrot", *PRINCIPAL, "baseline_rf", *VARIANTS]
        for entry in statistics.interval_table([predictions[window, model] for model in names], names):
            macro = entry["macro_f1"]
            principal.append({"window": window, **entry,
                              "below_uniform_chance": statistics.below_chance(macro, expectation["macro_f1"]),
                              "above_uniform_chance": macro["ci_low"] is not None
                              and macro["ci_low"] > expectation["macro_f1"]})
    differences = []
    for family, label, first, second in comparisons():
        for metric_name in ("macro_f1", "overall_accuracy"):
            result = statistics.paired_difference(predictions[first], predictions[second], metric_name=metric_name)
            differences.append({"family": family, "comparison": label, "metric": metric_name,
                                "first": "/".join(first), "second": "/".join(second),
                                "first_value": result["first"], "second_value": result["second"],
                                "difference": result["difference"], "verdict": statistics.verdict(result["difference"])})
    negative_transfer = {
        window: next(d for d in differences if d["metric"] == "macro_f1"
                     and d["first"] == f"{window}/adaptation_only" and d["second"] == f"{window}/mixed_1x")
        for window in WINDOW_NAMES
    }
    inputs.save(folder / "results.json", {
        "uniform_random": {"expected": expectation, "simulated": simulated},
        "principal": principal, "differences": differences,
        "negative_transfer_claimed": {w: d["difference"]["ci_high"] < 0 for w, d in negative_transfer.items()},
        "protocol": {"repetitions": statistics.REPETITIONS, "seed": statistics.SEED,
                     "strata": "campaign x reference crop", "interval": "95% percentile"},
    })
    return {"comparisons": len(differences)}


def load(root):
    folder, metadata = inputs.load_stage(root, "statistics")
    return {"folder": folder, "metadata": metadata, **inputs.load_json(folder / "results.json")}

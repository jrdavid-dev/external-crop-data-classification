"""Parcel bootstrap intervals, paired and unpaired differences, and chance baselines.

Protocol (analysis plan, section 3): 10,000 parcel resamples, seed 42, stratified by
campaign x reference crop, 95% percentile intervals. Paired differences reuse the same
resampled parcel sets; unpaired differences resample each subset independently.

A *member* is ``{parcel: (campaign, reference crop, predicted crop)}``.
"""

from collections import Counter

import numpy as np

from crop_pipeline.training import external_report
from crop_pipeline.training.source_holdout import CROPS

REPETITIONS = external_report.DEFAULT_REPETITIONS
SEED = external_report.DEFAULT_SEED


def _arrays(members):
    ordered = sorted(members[0])
    for member in members[1:]:
        external_report.require_matched(members[0], member)
    rows = [members[0][key] for key in ordered]
    actual = np.array([CROPS.index(row[1]) for row in rows])
    predicted = [np.array([CROPS.index(member[key][2]) for key in ordered]) for member in members]
    return rows, actual, predicted


def metric(matrix, name="macro_f1"):
    """``macro_f1``, ``overall_accuracy``, ``balanced_accuracy`` or ``<recall|f1|precision>:<crop>``."""
    key = tuple(name.split(":")) if ":" in name else (name, "")
    return external_report.metric_values(matrix)[key]


def summary(point, samples):
    result = external_report.interval(point, samples)
    valid = samples[np.isfinite(samples)]
    return {**result, "sd": float(valid.std(ddof=1)) if len(valid) > 1 else None}


def paired_bootstrap(members, repetitions=REPETITIONS, seed=SEED, metric_name="macro_f1"):
    """Intervals for each member and for each member minus the first, on shared draws.

    This is the protocol of ``tools/run_random_balanced_demo.bootstrap`` and reproduces
    its saved numbers exactly for ``metric_name="macro_f1"``.
    """
    rows, actual, predicted = _arrays(members)
    draws = external_report.parcel_draws(rows, repetitions, np.random.default_rng(seed))
    values = []
    for labels in predicted:
        point = metric(external_report.confusion(actual, labels), metric_name)
        samples = metric(external_report.confusion(actual[draws], labels[draws]), metric_name)
        values.append((point, samples))
    return {"models": [summary(point, samples) for point, samples in values],
            "paired_against_first": [summary(point - values[0][0], samples - values[0][1])
                                     for point, samples in values[1:]]}


def interval_table(members, names, repetitions=REPETITIONS, seed=SEED,
                   metrics=("macro_f1", "overall_accuracy")):
    """Point estimates and intervals for several matched members and metrics."""
    rows, actual, predicted = _arrays(members)
    draws = external_report.parcel_draws(rows, repetitions, np.random.default_rng(seed))
    table = []
    for name, labels in zip(names, predicted, strict=True):
        point_matrix = external_report.confusion(actual, labels)
        sample_matrix = external_report.confusion(actual[draws], labels[draws])
        entry = {"model": name, "parcels": len(rows)}
        for metric_name in metrics:
            entry[metric_name] = summary(metric(point_matrix, metric_name), metric(sample_matrix, metric_name))
        table.append(entry)
    return table


def paired_difference(first, second, repetitions=REPETITIONS, seed=SEED, metric_name="macro_f1"):
    """``second - first`` on shared parcel draws."""
    result = paired_bootstrap([first, second], repetitions, seed, metric_name)
    return {"first": result["models"][0], "second": result["models"][1],
            "difference": result["paired_against_first"][0]}


def unpaired_difference(first, second, repetitions=REPETITIONS, seed=SEED, metric_name="overall_accuracy"):
    """``second - first`` for two different parcel subsets, each resampled independently."""
    rng = np.random.default_rng(seed)
    values = []
    for member in (first, second):
        rows, actual, (labels,) = _arrays([member])
        draws = external_report.parcel_draws(rows, repetitions, rng)
        values.append((metric(external_report.confusion(actual, labels), metric_name),
                       metric(external_report.confusion(actual[draws], labels[draws]), metric_name)))
    (a, a_samples), (b, b_samples) = values
    return {"first": summary(a, a_samples), "second": summary(b, b_samples),
            "difference": summary(b - a, b_samples - a_samples)}


def verdict(interval):
    """Plan wording rule: 'supported' only when the 95% interval excludes zero."""
    low, high = interval["ci_low"], interval["ci_high"]
    if low is None or high is None:
        return "not estimable"
    return "supported" if low > 0 or high < 0 else "not distinguishable"


def constant_member(member, crop):
    return {key: (row[0], row[1], crop) for key, row in member.items()}


def uniform_random_expectation(counts):
    """Expected accuracy and plug-in macro-F1 of uniform guessing for reference crop counts.

    Expected precision of class k is n_k / N and expected recall is 1 / K; the reported
    macro-F1 is the mean of 2PR / (P + R) at those expectations (plan, section 4).
    """
    total = sum(counts[crop] for crop in CROPS)
    recall = 1 / len(CROPS)
    f1 = [2 * (counts[crop] / total) * recall / (counts[crop] / total + recall) for crop in CROPS]
    return {"macro_f1": float(np.mean(f1)), "overall_accuracy": recall,
            "per_crop_f1": dict(zip(CROPS, map(float, f1), strict=True))}


def uniform_random_simulation(member, repetitions=REPETITIONS, seed=SEED):
    """Finite-sample distribution of uniform guessing on the fixed parcels."""
    rows, actual, _ = _arrays([member])
    rng = np.random.default_rng(seed)
    guesses = rng.integers(0, len(CROPS), size=(repetitions, len(rows)))
    matrices = external_report.confusion(np.broadcast_to(actual, guesses.shape), guesses)
    result = {}
    for name in ("macro_f1", "overall_accuracy"):
        values = metric(matrices, name)
        low, high = np.quantile(values, [0.025, 0.975])
        result[name] = {"mean": float(values.mean()), "p2_5": float(low), "p97_5": float(high)}
    return result


def below_chance(model_interval, expectation):
    """Below chance only if the model's whole interval lies below the uniform expectation."""
    return model_interval["ci_high"] is not None and model_interval["ci_high"] < expectation


def subset(member, keys):
    return {key: member[key] for key in keys if key in member}


def per_crop_recall(member):
    support, correct = Counter(), Counter()
    for _, crop, predicted in member.values():
        support[crop] += 1
        correct[crop] += crop == predicted
    return {crop: {"support": support[crop], "correct": correct[crop],
                   "recall": correct[crop] / support[crop] if support[crop] else None} for crop in CROPS}


def describe(member):
    """Counts, accuracy, per-crop recall and macro-F1 only when all crops are present."""
    if not member:
        return {"parcels": 0, "accuracy": None, "macro_f1": None, "per_crop": per_crop_recall(member)}
    _, actual, (labels,) = _arrays([member])
    matrix = external_report.confusion(actual, labels)
    macro = float(metric(matrix, "macro_f1"))
    return {"parcels": len(member), "accuracy": float(metric(matrix, "overall_accuracy")),
            "macro_f1": macro if np.isfinite(macro) else None, "per_crop": per_crop_recall(member),
            "confusion_matrix": matrix.tolist()}


def format_interval(interval, digits=3):
    """``estimate [low, high]`` for notebook tables."""
    if interval is None or interval.get("estimate") is None:
        return "n/a"
    if interval.get("ci_low") is None:
        return f"{interval['estimate']:.{digits}f}"
    return f"{interval['estimate']:.{digits}f} [{interval['ci_low']:.{digits}f}, {interval['ci_high']:.{digits}f}]"

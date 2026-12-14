"""Audit one set of out-of-fold model scores against the matching B7 baseline."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from reproduce_results import (
    BOOT_DRAWS, BOOT_SEED, DATA, ap_draws, average_precision, bootstrap_counts, local_auc,
    local_support, quantile, read, read_csv,
)


def benchmark(arm):
    registry = defaultdict(dict)
    components = {}
    baseline = defaultdict(dict)
    for row in read("predictions.csv"):
        if row["arm"] != arm or row["model_seed"] != "B7":
            continue
        i, repeat = row["sample_id"], row["repeat"]
        registry[repeat][i] = int(row["fold"])
        baseline[repeat][i] = float(row["score"])
        components[i] = row["component"]
    return registry, components, baseline


def audit(path, arm, draw_count, model_seed=None, allow_partial_repeats=False):
    records = {row["sample_id"]: row for row in read("records.csv")}
    ids = sorted(records)
    y = {i: int(records[i]["label"]) for i in ids}
    registry, components, baseline = benchmark(arm)
    predictions = defaultdict(dict)
    for row in read_csv(path):
        if model_seed is not None and (row.get("arm") != arm or row.get("model_seed") != model_seed):
            continue
        i, repeat, fold, score = (row[k] for k in ("sample_id", "repeat", "fold", "score"))
        if repeat not in registry or i not in registry[repeat]:
            raise ValueError(f"Unknown record/repeat: {i!r}, {repeat!r}")
        if int(fold) != registry[repeat][i]:
            raise ValueError(f"Fold mismatch for {i} in repeat {repeat}; expected {registry[repeat][i]}")
        if i in predictions[repeat]:
            raise ValueError(f"Duplicate score for {i} in repeat {repeat}")
        if not math.isfinite(float(score)):
            raise ValueError(f"Non-finite score for {i} in repeat {repeat}")
        predictions[repeat][i] = float(score)
    if not predictions:
        raise ValueError("No input predictions match the selection")
    missing_repeats = sorted(set(registry) - set(predictions), key=int)
    if missing_repeats and not allow_partial_repeats:
        raise ValueError(
            f"Missing locked repeat(s) {missing_repeats} for arm {arm}; "
            "provide all 5 repeats for a benchmark summary or pass --allow-partial-repeats."
        )
    for repeat, scores in predictions.items():
        if set(scores) != set(ids):
            raise ValueError(f"Incomplete repeat {repeat}: got {len(scores)} of {len(ids)} records")

    codes, counts = bootstrap_counts(ids, components, draw_count)
    labels = np.array([y[i] for i in ids], dtype=np.int8)
    details = {}
    paired = []
    for repeat, scores in sorted(predictions.items()):
        ref = baseline[repeat]
        strata, coverage = local_support(records, y, registry[repeat])
        candidate = np.array([[scores[i] for i in ids]])
        reference = np.array([[ref[i] for i in ids]])
        paired.append(ap_draws(labels, candidate, codes, counts) -
                      ap_draws(labels, reference, codes, counts))
        details[repeat] = {
            "pooled_ap": average_precision(ids, y, scores),
            "b7_pooled_ap": average_precision(ids, y, ref),
            "within_background_macro_auroc": local_auc(scores, strata),
            "b7_within_background_macro_auroc": local_auc(ref, strata),
            "coverage": coverage,
        }
    diffs = 100 * np.mean(paired, axis=0)
    ci, valid = quantile(diffs[1:])
    return {
        "arm": arm,
        "evaluated_model_seed": model_seed or "all_provided",
        "records_per_repeat": len(ids),
        "repeats_evaluated": sorted(predictions, key=int),
        "complete_repeats": not missing_repeats,
        **{metric: mean(r[metric] for r in details.values()) for metric in (
            "pooled_ap", "b7_pooled_ap", "within_background_macro_auroc", "b7_within_background_macro_auroc",
        )},
        "ap_difference_vs_b7_pp": float(diffs[0]),
        "ap_difference_ci_95_pp": ci,
        "bootstrap": {"components": counts.shape[1], "seed": BOOT_SEED,
                      "requested_draws": draw_count, "valid_draws": valid},
        "by_repeat": details,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?", help="Score CSV; omit to run the bundled demo.")
    parser.add_argument("--arm", choices=("F", "J"), default="J", help="Which locked fold registry to use.")
    parser.add_argument("--draws", type=int, default=BOOT_DRAWS)
    parser.add_argument("--model-seed", help="Select one model_seed from a bundled multi-model CSV.")
    parser.add_argument("--allow-partial-repeats", action="store_true",
                        help="Allow evaluating a subset of the 5 locked repeats.")
    args = parser.parse_args()
    if args.draws < 1:
        parser.error("--draws must be positive.")
    try:
        result = audit(args.csv or DATA / "predictions.csv", args.arm, args.draws,
                       args.model_seed if args.csv else (args.model_seed or "42"),
                       allow_partial_repeats=args.allow_partial_repeats)
    except (KeyError, OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

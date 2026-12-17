"""Replay the split-protocol AP analyses in Tables S4 and S7 from fixed scores."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reproduce_results import (
    BOOT_DRAWS, BOOT_SEED, MODELS, REPEATS, ap_draws, bootstrap_counts,
    load_predictions, quantile, read,
)

ARMS = ("F", "J")
ZERO_SUPPORT_DRAWS = 2000


def load_panel():
    labels = {r["sample_id"]: int(r["label"]) for r in read("records.csv")}
    ids = sorted(labels)
    folds, support, scores, components = load_predictions()
    y = np.array([labels[i] for i in ids], dtype=np.int8)
    fold = np.array([[[folds[r, a][i] for i in ids] for a in ARMS] for r in REPEATS])
    n = np.array([[[support[r, a][i] for i in ids] for a in ARMS] for r in REPEATS])
    predictions = {
        model: np.array([[[[scores[r, a, seed][i] for i in ids] for seed in seeds]
                           for a in ARMS] for r in REPEATS])
        for model, seeds in MODELS.items()
    }
    if (n < 0).any() or not all(np.isfinite(s).all() for s in predictions.values()):
        raise ValueError("Expected nonnegative training counts and finite scores.")
    return ids, components, y, fold, n, predictions


def limits(values):
    return [np.min(values).item(), np.max(values).item()]


def pooled_ap(y, predictions, masks, codes, counts):
    """Use the same component draws for each repeat, model and protocol."""
    estimates = {}
    for model, scores in predictions.items():
        by_repeat = []
        for repeat, keep in zip(scores, masks):
            by_repeat.append([ap_draws(y[keep], arm[:, keep], codes[keep], counts)
                              for arm in repeat])
        estimates[model] = 100 * np.mean(by_repeat, axis=0)
    return estimates


def summarize(estimates):
    result, changes = {}, {}
    for model, (f, j) in estimates.items():
        result[model] = {"F_ap_pct": float(f[0]), "J_ap_pct": float(j[0])}
        changes[model] = j - f
    changes["LightGBM_minus_B7"] = changes["LightGBM"] - changes["B7"]
    for key, change in changes.items():
        entry = result.setdefault(key, {})
        entry["delta_pp"] = float(change[0])
        if len(change) > 1:
            entry["ci_95_pp"], entry["valid_draws"] = quantile(change[1:])
    return result


def fold_summary(y, predictions, masks, folds, codes, counts):
    # Each fold contributes one AP per seed, irrespective of its test-set size.
    rates = {a: [] for a in ARMS}
    estimates = {model: np.zeros((2, 1)) for model in predictions}
    for r, keep in enumerate(masks):
        for a, arm in enumerate(ARMS):
            for k in range(5):
                test = keep & (folds[r, a] == k)
                rates[arm].append(100 * y[test].mean())
                for model, scores in predictions.items():
                    estimates[model][a] += ap_draws(
                        y[test], scores[r, a][:, test], codes[test], counts[:1]
                    ) / (len(masks) * 5)
    return {
        "repeat_positive_rate_pct": limits([100 * y[m].mean() for m in masks]),
        "fold_positive_rate_pct": {a: limits(v) for a, v in rates.items()},
        "mean_fold_ap": summarize({m: 100 * v for m, v in estimates.items()}),
    }


def omissions(y, predictions, matched, codes, counts, names, baseline):
    sizes = np.bincount(codes)
    rows = {}
    for c, name in enumerate(names):
        keep = matched & (codes != c)
        removed = matched.sum(axis=1) - keep.sum(axis=1)
        estimates = pooled_ap(y, predictions, keep, codes, counts[:1])
        rows[name] = {
            "component_size": int(sizes[c]),
            "removed_n": limits(removed),
            "remaining_n": limits(keep.sum(axis=1)),
            "pooled_ap": summarize(estimates),
        }
    contributing = [row for row in rows.values() if row["removed_n"][1] > 0]
    return {
        "no_omission": baseline,
        "contributing_components": len(contributing),
        "range_pp": {m: limits([row["pooled_ap"][m]["delta_pp"] for row in contributing])
                     for m in baseline},
        "largest_component": names[np.argmax(sizes)],
        "omissions": rows,
    }


def replay(draws=BOOT_DRAWS, zero_draws=ZERO_SUPPORT_DRAWS):
    ids, components, y, folds, support, predictions = load_panel()
    codes, counts = bootstrap_counts(ids, components, max(draws, zero_draws))
    matched = (support > 0).all(axis=1)
    panels = {"all": np.ones_like(matched), "matched": matched,
              "zero_support": (support == 0).all(axis=1)}
    s4 = {"seed": BOOT_SEED, "outside_matched_n": limits((~matched).sum(axis=1))}
    for name, masks in panels.items():
        n = zero_draws if name == "zero_support" else draws
        estimates = pooled_ap(y, predictions, masks, codes, counts[:n + 1])
        s4[name] = {"records": limits(masks.sum(axis=1)), "draws": n,
                    "pooled_ap": summarize(estimates)}
        if name != "zero_support":
            s4[name].update(fold_summary(y, predictions, masks, folds, codes, counts))
        if name == "matched":
            baseline = summarize({m: v[:, :1] for m, v in estimates.items()})
    names = sorted({components[i] for i in ids})
    s7 = omissions(y, predictions, matched, codes, counts, names, baseline)
    return {"table_s4_protocols": s4, "table_s7": s7}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--point-only", action="store_true", help="Skip bootstrap intervals.")
    parser.add_argument("--draws", type=int, default=BOOT_DRAWS, help="All and matched panels (default: 20000).")
    parser.add_argument("--zero-draws", type=int, default=ZERO_SUPPORT_DRAWS,
                        help="Zero-support panel (default: 2000).")
    args = parser.parse_args()
    if min(args.draws, args.zero_draws) < 1:
        parser.error("Draw counts must be positive.")
    result = replay(0, 0) if args.point_only else replay(args.draws, args.zero_draws)
    print(json.dumps(result, indent=2, allow_nan=False))

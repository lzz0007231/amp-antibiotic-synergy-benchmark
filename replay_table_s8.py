"""Replay Table S8 on identical eligible records using fixed joint-panel scores."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reproduce_results import BOOT_DRAWS, DATA, REPEATS, bootstrap_counts, local_pairs, quantile

SEED = 20261124
REFERENCE_MODELS = ("b7", "lgb_base", "xgb_base")
MODELS = REFERENCE_MODELS + ("lgb_two", "xgb_two")
METRICS = ("pooled", "within_fold", "local_pair", "local_macro")


def pair_counts(pos, neg, same_fold, same_bg):
    local = sum(len(p) * len(n) for p, n in zip(pos, neg))
    if local != (same_fold & same_bg).sum():
        raise ValueError("Local pair counts disagree with the fold and background keys.")
    return {
        "eligible_records": sum(same_fold.shape),
        "total_pairs": same_fold.size,
        "different_bg_pairs": int((~same_bg).sum()),
        "same_bg_cross_fold_pairs": int((same_bg & ~same_fold).sum()),
        "local_pairs": local,
        "within_fold_pairs": int(same_fold.sum()),
        "within_fold_different_bg_pct": float(100 * (same_fold & ~same_bg).sum() / same_fold.sum()),
        "different_bg_pct": float(100 * (~same_bg).mean()),
        "local_pct": 100 * local / same_fold.size,
    }


def cells(parts, ids, codes, counts):
    # Records in one stratum and component have identical weights in every draw.
    strata = np.repeat(np.arange(len(parts)), list(map(len, parts)))
    keys, inverse = np.unique(np.c_[strata, codes[ids]], axis=0, return_inverse=True)
    return keys[:, 0], counts[:, keys[:, 1]], inverse.ravel()


def auc_draws(scores, pos, neg, same_fold, codes, counts):
    p, n = np.concatenate(pos), np.concatenate(neg)
    sp, sn = scores[:, p, None], scores[:, None, n]
    win = ((sp > sn) + 0.5 * (sp == sn)).mean(axis=0)
    kp, wp, ip = cells(pos, p, codes, counts)
    kn, wn, ineg = cells(neg, n, codes, counts)
    cell_index = (ip[:, None] * len(kn) + ineg[None, :]).ravel()

    def aggregate(values):
        return np.bincount(cell_index, weights=values.ravel(),
                           minlength=len(kp) * len(kn)).reshape(len(kp), len(kn))

    pairs, wins = aggregate(np.ones_like(win)), aggregate(win)
    local_num, local_den = [], []
    for k in range(len(pos)):
        a, b = np.flatnonzero(kp == k), np.flatnonzero(kn == k)
        weights = wp[:, a, None] * wn[:, None, b]
        local_den.append((weights * pairs[np.ix_(a, b)]).sum(axis=(1, 2)))
        local_num.append((weights * wins[np.ix_(a, b)]).sum(axis=(1, 2)))
    den, num = np.column_stack(local_den), np.column_stack(local_num)

    # Exclude single-class strata from all four metrics in the same draw.
    valid = den > 0
    if not valid.any(axis=1).all():
        raise ValueError("A draw contained no eligible stratum.")
    wp *= valid[:, kp]
    wn *= valid[:, kn]

    def weighted_sum(matrix):
        return np.einsum("ij,ij->i", wp @ matrix, wn)

    pooled = weighted_sum(wins) / weighted_sum(pairs)
    within = weighted_sum(aggregate(win * same_fold)) / weighted_sum(aggregate(same_fold))
    pair = num.sum(axis=1) / den.sum(axis=1)
    macro = (num / np.maximum(den, 1)).sum(axis=1) / valid.sum(axis=1)
    return np.column_stack((pooled, within, pair, macro))


def replay(draws=BOOT_DRAWS):
    comparisons, estimates = {}, defaultdict(list)
    with np.load(DATA / "scalar_oof.npz", allow_pickle=False) as data:
        ids = data["balanced_dual_ids"].tolist()
        groups = data["balanced_dual_groups"]
        if draws:
            codes, counts = bootstrap_counts(ids, dict(zip(ids, groups)), draws,
                                             seed=SEED, multinomial=False)
            counts = counts.astype(float)
        else:
            names, codes = np.unique(groups, return_inverse=True)
            counts = np.ones((1, len(names)))
        entities = data["balanced_dual_entities"]
        records = {i: dict(zip(("chemical_peptide_id", "drug_id", "species_id"), row))
                   for i, row in enumerate(entities)}
        labels = data["balanced_dual_y"]
        bg = np.unique(entities[:, 1:], axis=0, return_inverse=True)[1].ravel()
        for repeat in REPEATS:
            fold = data[f"{repeat}_fold"]
            pos, neg = zip(*local_pairs(records, labels, fold))
            p, n = np.concatenate(pos), np.concatenate(neg)
            same_fold = fold[p, None] == fold[None, n]
            same_bg = bg[p, None] == bg[None, n]
            comparisons[repeat] = pair_counts(pos, neg, same_fold, same_bg)
            for model in MODELS:
                scores = data[f"{repeat}_score_{model}"]
                if not np.isfinite(scores).all():
                    raise ValueError(f"Nonfinite scores for repeat {repeat}, model {model}.")
                weights = counts if model in REFERENCE_MODELS else counts[:1]
                estimates[model].append(auc_draws(scores, pos, neg, same_fold, codes, weights))

    summary = {}
    for model, repeats in estimates.items():
        values = np.mean(repeats, axis=0)
        row = dict(zip(METRICS, values[0].tolist()))
        delta = 100 * (values[:, 0] - values[:, 2])
        row["pooled_minus_pair_pp"] = float(delta[0])
        if len(delta) > 1:
            row["ci_95_pp"], row["valid_draws"] = quantile(delta[1:])
        summary[model] = row
    return {"seed": SEED, "draws": draws, "table_s8_pairs": comparisons, "table_s8_auroc": summary}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--point-only", action="store_true", help="Skip bootstrap intervals.")
    parser.add_argument("--draws", type=int, default=BOOT_DRAWS, help="Bootstrap draws (default: 20000).")
    args = parser.parse_args()
    if args.draws < 1:
        parser.error("Draw count must be positive.")
    print(json.dumps(replay(0 if args.point_only else args.draws), indent=2, allow_nan=False))

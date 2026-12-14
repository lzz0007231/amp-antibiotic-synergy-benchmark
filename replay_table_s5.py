"""Replay Supplementary Table S5 from archived arm=J out-of-fold predictions."""

import argparse
import json
import sys
from pathlib import Path
from statistics import mean

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reproduce_results import (
    BOOT_DRAWS, DATA, REPEATS, ap_draws, bootstrap_counts, local_draws, local_pairs, quantile, read,
)

ARMS = (
    "b7",
    "lgb_ref",
    "lgb_no_offset",
    "lgb_legacy_no_offset",
    "lgb_lambdarank",
    "lgb_esm_pca16",
    "lgb_esm_direct",
)


def replay_table_s5(with_intervals: bool = True, draws: int = BOOT_DRAWS) -> dict:
    records = {row["sample_id"]: row for row in read("records.csv")}
    ids = sorted(records)
    y_dict = {i: int(records[i]["label"]) for i in ids}
    y_arr = np.array([y_dict[i] for i in ids], dtype=np.int8)
    pos_map = {i: idx for idx, i in enumerate(ids)}

    folds_by_rep = {rep: {} for rep in REPEATS}
    components = {}
    for row in read("folds.csv"):
        if row["arm"] != "J":
            continue
        rep = row["repeat"]
        if rep in folds_by_rep:
            folds_by_rep[rep][row["sample_id"]] = int(row["fold"])
            components[row["sample_id"]] = row["component"]

    strata_by_rep = {}
    ge5_by_rep = {}
    for rep in REPEATS:
        raw = [
            (list(map(pos_map.__getitem__, p)), list(map(pos_map.__getitem__, n)))
            for p, n in local_pairs(records, y_dict, folds_by_rep[rep])
        ]
        strata_by_rep[rep] = raw
        ge5_by_rep[rep] = [(p, n) for p, n in raw if len(p) + len(n) >= 5]

    if with_intervals:
        codes, counts = bootstrap_counts(ids, components, draws, seed=20261124, multinomial=False)
    else:
        keys, codes = np.unique([components[i] for i in ids], return_inverse=True)
        counts = np.ones((1, len(keys)), dtype=np.int32)

    with np.load(DATA / "table_s5_controls_oof.npz", allow_pickle=False) as frozen:
        ap_series = {}
        loc_series = {}
        ge5_means = {}
        pw_means = {}
        for arm in ARMS:
            ap_series[arm] = np.mean(
                [ap_draws(y_arr, frozen[f"{rep}_{arm}"], codes, counts) for rep in REPEATS], axis=0
            )
            loc_series[arm] = np.mean(
                [local_draws(strata_by_rep[rep], frozen[f"{rep}_{arm}"], codes, counts) for rep in REPEATS], axis=0
            )
            ge5_vals, pw_vals = [], []
            for rep in REPEATS:
                for s_row in frozen[f"{rep}_{arm}"]:
                    ge5_vals.append(mean(
                        mean(float(s_row[p] > s_row[n]) + 0.5 * (s_row[p] == s_row[n]) for p in pos for n in neg)
                        for pos, neg in ge5_by_rep[rep]
                    ))
                    tot_w, tot_pairs = 0.0, 0
                    for pos, neg in strata_by_rep[rep]:
                        for p in pos:
                            sp = s_row[p]
                            for n in neg:
                                sn = s_row[n]
                                tot_w += float(sp > sn) + 0.5 * (sp == sn)
                                tot_pairs += 1
                    pw_vals.append(tot_w / tot_pairs)
            ge5_means[arm] = round(mean(ge5_vals), 4)
            pw_means[arm] = round(mean(pw_vals), 4)

    summary = {}
    for arm in ARMS:
        ap_v, loc_v = ap_series[arm], loc_series[arm]
        d_ap = 100.0 * (ap_v - ap_series["b7"])
        d_loc = 100.0 * (loc_v - loc_series["lgb_ref"])
        entry = {
            "pooled_ap_pct": round(100.0 * float(ap_v[0]), 2),
            "ap_vs_b7_pp": round(float(d_ap[0]), 2),
            "local_auroc": round(float(loc_v[0]), 4),
            "local_ge5_auroc": ge5_means[arm],
            "local_pair_weighted_auroc": pw_means[arm],
            "local_vs_ref_pp": round(float(d_loc[0]), 2),
        }
        if with_intervals:
            entry["ap_vs_b7_ci95_pp"] = [round(x, 2) for x in quantile(d_ap[1:])[0]]
            entry["local_auroc_ci95"] = [round(x, 4) for x in quantile(loc_v[1:])[0]]
            entry["local_vs_ref_ci95_pp"] = [round(x, 2) for x in quantile(d_loc[1:])[0]]
            entry["local_vs_ref_bonf5_pp"] = [round(x, 2) for x in quantile(d_loc[1:], alpha=0.05 / 5)[0]]
        summary[arm] = entry
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--point-only", action="store_true", help="Skip bootstrap intervals.")
    parser.add_argument("--draws", type=int, default=BOOT_DRAWS, help="Bootstrap draws (default: 20000).")
    args = parser.parse_args()
    print(json.dumps(replay_table_s5(not args.point_only, args.draws), indent=2))


if __name__ == "__main__":
    main()

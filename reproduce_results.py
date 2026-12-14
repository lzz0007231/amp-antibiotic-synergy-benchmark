"""Recompute main results and paired bootstrap intervals from frozen predictions."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
from statistics import mean, median, quantiles

DATA = Path(__file__).resolve().parent / "data"
MODELS = {"B7": ("B7",), "LightGBM": ("42", "64", "428", "723", "1024")}
REPEATS = MODELS["LightGBM"]
BOOT_SEED = 20261127
BOOT_DRAWS = 20000


def read(name):
    return read_csv(DATA / name)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def average_precision(ids, y, scores):
    positives = sum(y[i] for i in ids)
    hits = count = 0
    ap = 0.0
    ranked = sorted(ids, key=scores.__getitem__, reverse=True)
    for _, ties in groupby(ranked, key=scores.__getitem__):
        group = list(ties)
        added = sum(y[i] for i in group)
        hits += added
        count += len(group)
        ap += added / positives * hits / count
    return ap


def background_groups(records, folds):
    groups = defaultdict(list)
    for i, row in records.items():
        groups[folds[i], row["drug_id"], row["species_id"]].append(i)
    return groups


def local_support(records, y, folds):
    groups = background_groups(records, folds)
    coverage = {kind: {"backgrounds": 0, "records": 0} for kind in
                ("eligible", "single_record", "single_class", "single_peptide")}
    strata = []
    for ids in groups.values():
        pos, neg = [i for i in ids if y[i]], [i for i in ids if not y[i]]
        if len(ids) == 1:
            kind = "single_record"
        elif not pos or not neg:
            kind = "single_class"
        elif len({records[i]["chemical_peptide_id"] for i in ids}) < 2:
            kind = "single_peptide"
        else:
            kind = "eligible"
            strata.append((pos, neg))
        coverage[kind]["backgrounds"] += 1
        coverage[kind]["records"] += len(ids)
    coverage["fraction"] = coverage["eligible"]["records"] / len(records)
    return strata, coverage


def local_pairs(records, y, folds):
    return iter(local_support(records, y, folds)[0])


def local_auc(scores, strata):
    return mean(mean(float(scores[p] > scores[n]) + 0.5 * (scores[p] == scores[n])
                     for p in pos for n in neg) for pos, neg in strata)


def candidate_set_sizes(records, strata):
    backgrounds, sizes = set(), []
    for pos, neg in strata:
        rows = [records[i] for i in pos + neg]
        backgrounds.add((rows[0]["drug_id"], rows[0]["species_id"]))
        n_peptides = len({row["chemical_peptide_id"] for row in rows})
        if n_peptides != len(rows):
            raise ValueError("Candidate-set sizes require unique curated triplets.")
        sizes.append(n_peptides)
    q1, _, q3 = quantiles(sizes, n=4, method="inclusive")
    n_two = sizes.count(2)
    return {"unique_backgrounds": len(backgrounds), "fold_backgrounds": len(sizes),
            "min": min(sizes), "q1": q1, "median": median(sizes), "q3": q3, "max": max(sizes),
            "two_peptide_backgrounds": n_two, "two_peptide_fraction": n_two / len(sizes)}


def load_predictions():
    folds, support, scores = defaultdict(dict), defaultdict(dict), defaultdict(dict)
    components = {}
    for row in read("predictions.csv"):
        i, repeat, arm, seed = (row[key] for key in ("sample_id", "repeat", "arm", "model_seed"))
        folds[repeat, arm][i] = int(row["fold"])
        support[repeat, arm][i] = int(row["same_background_train_n"])
        scores[repeat, arm, seed][i] = float(row["score"])
        components[i] = row["component"]
    return folds, support, scores, components


def weighted_ap(y, scores, weights, np):
    order = np.argsort(-scores, kind="stable")
    s = scores[order]
    ends = np.flatnonzero(np.r_[s[1:] != s[:-1], True])
    w = weights[:, order]
    hits = np.cumsum(w * y[order], axis=1)[:, ends]
    n = np.cumsum(w, axis=1)[:, ends]
    increments = np.diff(hits, axis=1, prepend=0)
    numerator = (increments * hits / np.maximum(n, 1)).sum(axis=1)
    positives = hits[:, -1]
    valid = (positives > 0) & (positives < n[:, -1])
    return np.divide(numerator, positives, out=np.full(len(w), np.nan), where=valid)


def bootstrap_counts(ids, components, draws, seed=BOOT_SEED, multinomial=True):
    import numpy as np

    keys, cluster = np.unique([components[i] for i in ids], return_inverse=True)
    n = len(keys)
    rng = np.random.default_rng(seed)
    if multinomial:
        samples = rng.multinomial(n, np.full(n, 1 / n), size=draws)
    else:
        samples = [np.bincount(row, minlength=n) for row in rng.integers(n, size=(draws, n))]
    return cluster, np.vstack([np.ones(n, dtype=np.int32), samples]).astype(np.int32)


def ap_draws(labels, scores, codes, counts):
    import numpy as np

    # Batch to avoid a draws-by-records allocation for every score vector.
    return np.mean([np.concatenate([
        weighted_ap(labels, score, counts[start:start + 256, codes], np)
        for start in range(0, len(counts), 256)
    ]) for score in scores], axis=0)


def local_draws(strata, scores, codes, counts):
    import numpy as np

    total = np.zeros(len(counts))
    eligible = np.zeros(len(counts), dtype=int)
    for pos, neg in strata:
        p, n = np.asarray(pos), np.asarray(neg)
        win = ((scores[:, p, None] > scores[:, None, n]) +
               0.5 * (scores[:, p, None] == scores[:, None, n])).mean(axis=0)
        w = counts[:, codes[p], None] * counts[:, None, codes[n]]
        denom = w.sum(axis=(1, 2))
        eligible += denom > 0
        total += (w * win).sum(axis=(1, 2)) / np.maximum(denom, 1)
    return np.divide(total, eligible, out=np.full(len(counts), np.nan), where=eligible > 0)


def quantile(values, alpha=0.05):
    import numpy as np

    valid = values[np.isfinite(values)]
    return (np.quantile(valid, [alpha / 2, 1 - alpha / 2]).tolist() if len(valid) else None,
            int(len(valid)))


def intervals(records, y, components, scores, subsets, folds, draws):
    import numpy as np

    ids = sorted(records)
    # Reuse the same draws across arms, metrics, subsets and repeats.
    cluster, counts = bootstrap_counts(ids, components, draws)
    result = {}
    for name, by_repeat in subsets.items():
        series = defaultdict(list)
        for repeat, members in by_repeat.items():
            mask = np.array([i in members for i in ids])
            selected = [i for i, keep in zip(ids, mask) if keep]
            index = {i: k for k, i in enumerate(selected)}
            labels = np.array([y[i] for i in selected], dtype=np.int8)
            for arm in ("F", "J"):
                pairs = [(list(map(index.__getitem__, p)), list(map(index.__getitem__, n)))
                         for p, n in local_pairs({i: records[i] for i in selected}, y, folds[repeat, arm])]
                for model, seeds in MODELS.items():
                    matrix = np.array([[scores[repeat, arm, seed][i] for i in selected] for seed in seeds])
                    series[model, arm, "ap"].append(ap_draws(labels, matrix, cluster[mask], counts))
                    series[model, arm, "local_auroc"].append(local_draws(pairs, matrix, cluster[mask], counts))
        result[name] = {}
        for model in MODELS:
            result[name][model] = {}
            for metric in ("ap", "local_auroc"):
                f, j = (np.mean(series[model, arm, metric], axis=0) for arm in ("F", "J"))
                paired = 100 * (j - f)
                ci, valid = quantile(paired[1:])
                node = {"ci_95_pp": ci, "valid_draws": valid}
                if metric == "local_auroc":
                    node.update(F_auroc=float(f[0]), J_auroc=float(j[0]), delta_pp=float(paired[0]),
                                F_ci_95=quantile(f[1:])[0], J_ci_95=quantile(j[1:])[0])
                    result[name][model][metric] = node
                else:
                    result[name][model].update(node)
    return {"components": counts.shape[1], "seed": BOOT_SEED, "requested_draws": draws, "intervals": result}


def source_counts():
    panel = read("candidate_source_folds.csv")
    pmid_folds = defaultdict(set)
    for row in panel:
        for pmid in row["candidate_pmids"].split("|"):
            pmid_folds[pmid].add(row["original_family_fold"])
    shared = sum(any(pmid_folds[pmid] - {row["original_family_fold"]}
                     for pmid in row["candidate_pmids"].split("|")) for row in panel)

    pairs = read("primary_report_pairs.csv")
    counts = Counter(row["status"] for row in pairs)
    return {
        "original_family_split": {"mapped_records": len(panel), "records_sharing_candidate_pmid": shared},
        "sampled_pairs": len(pairs),
        "sampled_pair_status": {"citation_only": 0, **dict(sorted(counts.items()))},
        "confirmed_primary_reports": len({row["pmid"] for row in pairs if row["status"] == "confirmed"}),
    }


def aggregate_contrast(draws, metric, reference, arm, n_draws, alpha):
    import numpy as np

    ref, candidate = (draws[f"{metric}_{key}"] for key in (reference, arm))
    if any(a.shape != (n_draws + 1,) or not np.isfinite(a).all() for a in (ref, candidate)):
        raise ValueError(f"Invalid aggregate draw vector for {metric}: {reference}, {arm}")
    delta = (candidate - ref) * 100
    return {
        "reference": float(ref[0]),
        "candidate": float(candidate[0]),
        "delta_pp": float(delta[0]),
        "ci_95_pp": np.quantile(delta[1:], [0.025, 0.975]).tolist(),
        "adjusted_interval_pp": np.quantile(delta[1:], [alpha / 2, 1 - alpha / 2]).tolist(),
    }


def scalar_draws(regime, n_draws):
    """Resample the original family or joint registry without calling model code."""
    import numpy as np

    with np.load(DATA / "scalar_oof.npz", allow_pickle=False) as frozen:
        ids = frozen[f"{regime}_ids"].tolist()
        y = frozen[f"{regime}_y"]
        groups = dict(zip(ids, frozen[f"{regime}_groups"]))
        family = regime == "family80"
        seed = np.random.SeedSequence(42, spawn_key=(80, 3)) if family else 20261124
        codes, counts = bootstrap_counts(ids, groups, n_draws, seed=seed, multinomial=False)
        positions = dict(zip(ids, range(len(ids))))
        records = {
            i: dict(zip(("chemical_peptide_id", "drug_id", "species_id"), keys))
            for i, keys in zip(ids, frozen[f"{regime}_entities"])
        }
        labels = dict(zip(ids, y))
        results = defaultdict(list)
        for repeat in (("family80",) if family else REPEATS):
            folds = dict(zip(ids, frozen[f"{repeat}_fold"]))
            pairs = [(list(map(positions.__getitem__, p)), list(map(positions.__getitem__, n)))
                     for p, n in local_pairs(records, labels, folds)]
            prefix = f"{repeat}_score_"
            for key in frozen.files:
                if not key.startswith(prefix):
                    continue
                scores = frozen[key]
                arm = key.removeprefix(prefix)
                if not family:
                    results[f"pooled_AP_{arm}"].append(ap_draws(y, scores, codes, counts))
                results[f"within_background_AUC_{arm}"].append(local_draws(pairs, scores, codes, counts))
    pooled = {key: np.mean(values, axis=0) for key, values in results.items()}
    if not all(np.isfinite(value).all() for value in pooled.values()):
        raise ValueError(f"{regime} has non-estimable bootstrap draws")
    return pooled


def summarize_scalar(replayed, sizes):
    families = {
        "family80": ("within_background_AUC",),
        "balanced_dual": ("pooled_AP", "within_background_AUC"),
    }
    comparisons = sum(map(len, families.values())) * 4
    rows = []
    for regime, metrics in families.items():
        draws, n_draws = replayed[regime], sizes[regime]
        for metric in metrics:
            for tree in ("lgb", "xgb"):
                for size in ("two", "six"):
                    reference, arm = f"{tree}_base", f"{tree}_{size}"
                    rows.append({"regime": regime, "metric": metric, "reference_arm": reference,
                                 "arm": arm, "draws": n_draws,
                                 **aggregate_contrast(draws, metric, reference, arm, n_draws,
                                                      0.05 / comparisons)})
    joint = replayed["balanced_dual"]
    ap_b7 = {arm: aggregate_contrast(joint, "pooled_AP", "b7", arm, sizes["balanced_dual"], 0.05)
             for arm in ("lgb_base", "xgb_base", "lgb_two", "xgb_two")}
    direct = ap_b7["lgb_base"].copy()
    del direct["adjusted_interval_pp"]
    return {
        "balanced_joint_lightgbm_vs_b7_ap": direct,
        "balanced_joint_ap_vs_b7": ap_b7,
        "balanced_joint_base_local_auroc": {
            arm: quantile(joint[f"within_background_AUC_{arm}"][1:])[0]
            for arm in ("lgb_base", "xgb_base")
        },
        "balanced_joint_six_vs_two_local": {
            tree: aggregate_contrast(joint, "within_background_AUC", f"{tree}_two",
                                     f"{tree}_six", sizes["balanced_dual"], 0.05)
            for tree in ("lgb", "xgb")
        },
        "external_mic_comparisons": rows,
        "adjusted_intervals_excluding_zero": sum(
            lo > 0 or hi < 0 for lo, hi in (r["adjusted_interval_pp"] for r in rows)
        ),
        "comparison_count": comparisons,
    }


def table_s4_fici_sensitivity(records, y, folds, scores):
    """Replay Table S4 fixed-prediction FICI threshold sensitivity subsets."""
    prov_path = DATA / "curated_corpus_provenance.csv"
    if not prov_path.exists():
        return None
    flags = {
        row["sample_id"]: (
            row["fici_error_spans_0p5"].strip().lower() == "true",
            row["fici_exact_0p5"].strip().lower() == "true",
            row["activity_endpoints"].strip() != '["MIC"]',
        )
        for row in read_csv(prov_path)
        if row["sample_id"] in records
    }
    subset_defs = {
        "original_fici_le_0p5": [i for i in records],
        "excl_error_spans_0p5": [i for i in records if not flags[i][0]],
        "excl_exact_0p5": [i for i in records if not flags[i][1]],
        "excl_non_pure_mic": [i for i in records if not flags[i][2]],
    }
    out = {}
    for name, ids in subset_defs.items():
        sub_records = {i: records[i] for i in ids}
        sub_y = {i: y[i] for i in ids}
        sub_strata = {rep: local_support(sub_records, sub_y, folds[rep, "J"])[0] for rep in REPEATS}
        distinct_bgs = [
            len({(sub_records[p[0]]["drug_id"], sub_records[p[0]]["species_id"]) for p, _ in sub_strata[rep]})
            for rep in REPEATS
        ]
        elig_strata = [len(sub_strata[rep]) for rep in REPEATS]
        out[name] = {
            "remaining_triplets": len(ids),
            "positive_rate_pct": 100.0 * sum(sub_y.values()) / len(ids),
            "distinct_backgrounds_min_max": [min(distinct_bgs), max(distinct_bgs)],
            "eligible_strata_min_max": [min(elig_strata), max(elig_strata)],
            "b7_ap_pct": 100.0 * mean(average_precision(ids, sub_y, scores[rep, "J", "B7"]) for rep in REPEATS),
            "lightgbm_ap_pct": 100.0 * mean(
                average_precision(ids, sub_y, scores[rep, "J", seed])
                for rep in REPEATS for seed in MODELS["LightGBM"]
            ),
            "lightgbm_local_auroc": mean(
                local_auc(scores[rep, "J", seed], sub_strata[rep])
                for rep in REPEATS for seed in MODELS["LightGBM"]
            ),
        }
    return out


def reproduce(with_intervals, draws=BOOT_DRAWS, export=None):
    records = {row["sample_id"]: row for row in read("records.csv")}
    y = {i: int(row["label"]) for i, row in records.items()}
    folds, support, scores, components = load_predictions()
    subsets = {
        "all": {repeat: records.keys() for repeat in REPEATS},
        "seen_seen": {repeat: {i for i in records if support[repeat, "F"][i] and support[repeat, "J"][i]}
                      for repeat in REPEATS},
    }
    estimates = {}
    for subset, by_repeat in subsets.items():
        estimates[subset] = {}
        for model, seeds in MODELS.items():
            f, j = (mean(average_precision(sorted(ids), y, scores[repeat, arm, seed])
                         for repeat, ids in by_repeat.items() for seed in seeds) for arm in ("F", "J"))
            estimates[subset][model] = {"F_ap": f, "J_ap": j, "delta_pp": 100 * (j - f)}
    strata = {}
    coverage = {}
    for subset, by_repeat in subsets.items():
        coverage[subset] = {}
        for repeat, ids in by_repeat.items():
            panel = {i: records[i] for i in sorted(ids)}
            coverage[subset][repeat] = {}
            for arm in ("F", "J"):
                pairs, coverage[subset][repeat][arm] = local_support(panel, y, folds[repeat, arm])
                if subset == "all" and arm == "J":
                    strata[repeat] = pairs
    partitions = {row["partition"]: int(row["records"]) for row in read("partition_counts.csv")}
    result = {
        "benchmark": {"records": sum(partitions.values()), "partitions": partitions},
        "panel": {"records": len(y), "positive_records": sum(y.values())},
        "matched_records_by_repeat": {repeat: len(ids) for repeat, ids in subsets["seen_seen"].items()},
        "joint_local_auroc": {
            model: mean(local_auc(scores[repeat, "J", seed], strata[repeat])
                        for repeat in REPEATS for seed in seeds)
            for model, seeds in MODELS.items()
        },
        "analysis_A_local_coverage": coverage,
        "table_s3_candidate_set_sizes": {
            repeat: candidate_set_sizes(records, strata[repeat]) for repeat in REPEATS
        },
        "table_s4_fici_sensitivity": table_s4_fici_sensitivity(records, y, folds, scores),
        "analysis_A_ap": estimates,
        "provenance": source_counts(),
    }
    if with_intervals:
        import numpy as np

        sizes = dict.fromkeys(("family80", "balanced_dual"), draws)
        replayed = {regime: scalar_draws(regime, draws) for regime in sizes}
        result["analysis_A_bootstrap"] = intervals(records, y, components, scores, subsets, folds, draws)
        result["scalar_bootstrap"] = summarize_scalar(replayed, sizes)
        if export is not None:
            np.savez_compressed(export, **replayed["balanced_dual"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--point-only", action="store_true", help="Skip intervals; NumPy not required.")
    parser.add_argument("--draws", type=int, default=BOOT_DRAWS, help="Bootstrap draws per analysis.")
    parser.add_argument("--export-joint-draws", type=Path, help="Optional Fig. 4 draw archive output.")
    args = parser.parse_args()
    if args.draws < 1 or (args.point_only and args.export_joint_draws):
        parser.error("Supply a positive draw count and only export when bootstrapping.")
    print(json.dumps(reproduce(not args.point_only, args.draws, args.export_joint_draws), indent=2))

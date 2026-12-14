"""Sequence-family clustering, bipartite family-PMID grouping, and balanced group K-fold."""

from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

REPEAT_SEEDS = (42, 64, 428, 723, 1024)


def build_family80_components(
    sequences: dict[str, str],
    identity_threshold: float = 0.80,
    coverage_threshold: float = 0.80,
) -> dict[str, str]:
    """Cluster base peptide sequences into single-linkage global-alignment families.

    Uses Biopython's PairwiseAligner (match +2, mismatch -1, open -3, extend -0.5,
    including terminal gaps) and connects two sequences when global identity over
    all alignment columns and bidirectional aligned-residue coverage are both
    >= threshold.
    """
    from Bio.Align import PairwiseAligner

    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -3.0
    aligner.extend_gap_score = -0.5

    seq_ids = sorted(sequences)
    parent = {sid: sid for sid in seq_ids}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, id_a in enumerate(seq_ids):
        seq_a = sequences[id_a]
        len_a = len(seq_a)
        for id_b in seq_ids[i + 1 :]:
            seq_b = sequences[id_b]
            len_b = len(seq_b)
            if min(len_a, len_b) / max(len_a, len_b) < coverage_threshold:
                continue
            aln = aligner.align(seq_a, seq_b)[0]
            blocks_a, blocks_b = aln.aligned
            aligned_res = sum(int(e - s) for s, e in blocks_a)
            if aligned_res / len_a < coverage_threshold or aligned_res / len_b < coverage_threshold:
                continue
            matches = sum(
                1
                for (sa, ea), (sb, eb) in zip(blocks_a, blocks_b)
                for ca, cb in zip(seq_a[sa:ea], seq_b[sb:eb])
                if ca == cb
            )
            total_cols = len_a + len_b - aligned_res
            if total_cols > 0 and matches / total_cols >= identity_threshold:
                ra, rb = find(id_a), find(id_b)
                if ra != rb:
                    parent[rb] = ra

    clusters: dict[str, list[str]] = defaultdict(list)
    for sid in seq_ids:
        clusters[find(sid)].append(sid)
    ordered = sorted(clusters.values(), key=lambda members: (-len(members), min(members)))
    return {
        sid: f"fam80_{idx:03d}"
        for idx, members in enumerate(ordered, start=1)
        for sid in members
    }


def build_joint_components(
    family_ids: pd.Series,
    candidate_pmids: pd.Series,
) -> pd.Series:
    """Build connected components of the bipartite family80-candidate_PMID graph."""
    groups: dict[tuple[str, str], tuple[str, str]] = {}

    def root(key: tuple[str, str]) -> tuple[str, str]:
        groups.setdefault(key, key)
        while groups[key] != key:
            groups[key] = groups[groups[key]]
            key = groups[key]
        return key

    for sid, fam in family_ids.items():
        fam_node = ("family", str(fam))
        root(fam_node)
        pmids = candidate_pmids.loc[sid]
        if isinstance(pmids, str):
            pmid_iter = [p for p in pmids.split("|") if p]
        else:
            pmid_iter = sorted(pmids)
        for pmid in pmid_iter:
            groups[root(("pubmed", str(pmid)))] = root(fam_node)

    members: dict[tuple[str, str], list[str]] = defaultdict(list)
    for sid, fam in family_ids.items():
        members[root(("family", str(fam)))].append(sid)

    ordered = sorted(members.values(), key=lambda sids: (-len(sids), min(sids)))
    assignments: dict[str, str] = {}
    for idx, sids in enumerate(ordered, start=1):
        comp = f"cc_{idx:03d}"
        for sid in sids:
            assignments[sid] = comp
    return pd.Series(assignments, name="component").loc[family_ids.index]


def balanced_group_kfold(
    groups: pd.Series,
    labels: pd.Series,
    n_splits: int = 5,
    rng: np.random.Generator | int = 42,
) -> pd.Series:
    """Assign intact groups to folds while balancing fold size and positive counts."""
    if not isinstance(rng, np.random.Generator):
        rng = np.random.default_rng(rng)

    counts = pd.DataFrame({"n": 1, "p": labels, "group": groups}).groupby("group").sum()
    values = counts.to_numpy(dtype=float)
    targets = values.sum(axis=0) / n_splits
    normalized = values / targets
    n = len(counts)
    totals = np.zeros((n_splits, 2))
    dest = np.empty(n, dtype=int)

    order = np.argsort(-normalized.max(axis=1) * rng.uniform(0.65, 1.35, n))
    for i in order:
        cost = 2.0 * (totals - 1.0) @ normalized[i]
        k = int(np.argmin(cost + rng.uniform(0.0, 1e-8, n_splits)))
        totals[k] += normalized[i]
        dest[i] = k

    pairs = np.array(list(combinations(range(n), 2)))
    for _ in range(150):
        i, j = pairs.T
        movement = normalized[j] - normalized[i]
        swap_cost = 2.0 * np.sum(movement * (totals[dest[i]] - totals[dest[j]] + movement), axis=1)
        swap_cost[dest[i] == dest[j]] = np.inf

        gain = 2.0 * np.sum((totals - totals[dest, None, :]) * normalized[:, None, :], axis=2)
        gain += 2.0 * (normalized ** 2).sum(axis=1)[:, None]
        gain[np.arange(n), dest] = np.inf
        gain[np.bincount(dest, minlength=n_splits)[dest] < 2] = np.inf

        best = int(np.argmin(swap_cost))
        a, b = np.unravel_index(gain.argmin(), gain.shape)
        if min(swap_cost[best], gain[a, b]) > -1e-10:
            break
        if gain[a, b] < swap_cost[best]:
            totals[dest[a]] -= normalized[a]
            totals[b] += normalized[a]
            dest[a] = b
        else:
            a, b = pairs[best]
            shift = normalized[b] - normalized[a]
            totals[dest[a]] += shift
            totals[dest[b]] -= shift
            dest[a], dest[b] = dest[b], dest[a]

    return groups.map(dict(zip(counts.index, dest))).rename("fold")


def verify_locked_splits(data_dir: Path) -> None:
    """Verify component construction and zero cross-fold leakage on locked splits."""
    folds = pd.read_csv(data_dir / "folds.csv")
    sources = pd.read_csv(data_dir / "candidate_source_folds.csv").set_index("sample_id")
    j_first = folds.query("arm == 'J' and repeat == 42").set_index("sample_id").loc[sources.index]

    reconstructed = build_joint_components(j_first["family80_id"], sources["candidate_pmids"])
    assert reconstructed.equals(j_first["component"]), "Reconstructed components differ from folds.csv"

    links = sources["candidate_pmids"].str.split("|").map(frozenset)
    for arm in ("F", "J"):
        for rep, grp in folds.query("arm == @arm").groupby("repeat"):
            g = grp.set_index("sample_id").loc[sources.index]
            for k in range(5):
                held = g["fold"].eq(k)
                fam_overlap = set(g.loc[held, "family80_id"]) & set(g.loc[~held, "family80_id"])
                assert not fam_overlap, f"Family overlap in arm={arm}, repeat={rep}, fold={k}"
                if arm == "J":
                    pmid_overlap = set().union(*links.loc[held]) & set().union(*links.loc[~held])
                    assert not pmid_overlap, f"PMID overlap in arm=J, repeat={rep}, fold={k}"
    print(
        f"Verified locked splits: {len(sources)} records, "
        f"{reconstructed.nunique()} joint components, "
        "0 family overlap (F & J), 0 mapped candidate-PMID overlap (J) across all 5x5 folds."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--verify", action="store_true", help="Verify locked splits in data/.")
    args = parser.parse_args()
    if args.verify:
        verify_locked_splits(args.data_dir)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

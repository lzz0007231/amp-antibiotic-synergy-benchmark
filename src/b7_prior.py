"""Deterministic peptide-free background prevalence prior (B7)."""

from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-6


class B7Prior:
    """Smoothed antibiotic-species synergy prevalence prior.

    Uses only (`drug_id`, `species_id`) and training-fold binary labels.
    Within any held-out fold, all peptides sharing the same antibiotic-species
    background receive identical scores (within-background AUROC = 0.5000).
    """

    def __init__(self, beta_a: float = 0.5, beta_b: float = 0.5,
                 marginal_lambda: float = 10.0, pair_lambda: float = 10.0):
        self.beta_a = beta_a
        self.beta_b = beta_b
        self.marginal_lambda = marginal_lambda
        self.pair_lambda = pair_lambda
        self.p0: float | None = None
        self.drugs: dict[str, tuple[int, int]] = {}
        self.species: dict[str, tuple[int, int]] = {}
        self.pairs: dict[tuple[str, str], tuple[int, int]] = {}

    def fit(self, conditions: pd.DataFrame, labels: pd.Series | np.ndarray) -> "B7Prior":
        y = np.asarray(labels, dtype=int)
        if list(conditions.columns) != ["drug_id", "species_id"]:
            raise ValueError("B7Prior expects columns ['drug_id', 'species_id']")
        if len(conditions) != len(y) or not np.isin(y, [0, 1]).all():
            raise ValueError("Labels must be binary and aligned with conditions")

        frame = conditions.copy()
        frame["_y"] = y
        n = len(y)
        s = int(y.sum())
        self.p0 = (s + self.beta_a) / (n + self.beta_a + self.beta_b)

        self.drugs = {
            str(k): (len(g), int(g["_y"].sum()))
            for k, g in frame.groupby("drug_id", sort=False)
        }
        self.species = {
            str(k): (len(g), int(g["_y"].sum()))
            for k, g in frame.groupby("species_id", sort=False)
        }
        self.pairs = {
            (str(d), str(sp)): (len(g), int(g["_y"].sum()))
            for (d, sp), g in frame.groupby(["drug_id", "species_id"], sort=False)
        }
        return self

    def predict_proba(self, conditions: pd.DataFrame, clip_eps: float = EPS) -> np.ndarray:
        if self.p0 is None:
            raise RuntimeError("B7Prior must be fitted before predict_proba")
        if list(conditions.columns) != ["drug_id", "species_id"]:
            raise ValueError("B7Prior expects columns ['drug_id', 'species_id']")

        lam_m = self.marginal_lambda
        lam_p = self.pair_lambda
        out = np.empty(len(conditions), dtype=np.float64)
        for idx, (drug, sp) in enumerate(conditions.itertuples(index=False, name=None)):
            d = self.drugs.get(str(drug))
            b = self.species.get(str(sp))
            pd_ = (d[1] + lam_m * self.p0) / (d[0] + lam_m) if d else None
            pb = (b[1] + lam_m * self.p0) / (b[0] + lam_m) if b else None
            pair = self.pairs.get((str(drug), str(sp)))
            if pair is not None:
                p = (pair[1] + lam_p * (pd_ + pb) / 2.0) / (pair[0] + lam_p)
            elif d is not None and b is not None:
                p = (pd_ + pb) / 2.0
            else:
                p = pd_ if d is not None else (pb if b is not None else self.p0)
            out[idx] = p
        return np.clip(out, clip_eps, 1.0 - clip_eps) if clip_eps > 0 else out

"""End-to-end training and out-of-fold prediction on the locked benchmark splits.

Reproduces the manuscript's locked BG-Prior (`b7`), LightGBM (`lgb`), and
XGBoost (`xgb`) models on the 1,756-record joint-isolation (`J`) or
family-only (`F`) protocols, using the exact 1,095-column feature table
(1,047 drug/species + 48 peptide columns) and group-isolated inner-fold
BG-Prior log-odds offsets.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from src.b7_prior import B7Prior
from src.featurization import FoldFeatureBuilder, build_feature_table
from src.splitting import REPEAT_SEEDS, balanced_group_kfold

LGB_PARAMS = {
    "num_leaves": 8,
    "min_child_samples": 15,
    "n_estimators": 300,
    "max_depth": 3,
    "learning_rate": 0.03,
    "reg_lambda": 10,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "boost_from_average": False,
    "n_jobs": 2,
    "verbosity": -1,
    "deterministic": True,
    "force_col_wise": True,
}

XGB_PARAMS = {
    "objective": "binary:logistic",
    "tree_method": "hist",
    "max_depth": 3,
    "eta": 0.03,
    "min_child_weight": 5,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 10.0,
    "reg_alpha": 0.0,
    "max_bin": 64,
    "nthread": 2,
    "base_score": 0.5,
    "eval_metric": "logloss",
    "verbosity": 0,
}


def generate_nested_splits(
    panel: pd.DataFrame,
    group_col: str,
    repeat_seed: int,
) -> tuple[pd.Series, dict[int, pd.Series]]:
    """Reproduce the exact seeded outer + inner balanced 5-fold group splits."""
    rng = np.random.default_rng(repeat_seed)
    outer = balanced_group_kfold(panel[group_col], panel["label"], n_splits=5, rng=rng)
    inner: dict[int, pd.Series] = {}
    for k in range(5):
        tr = panel.loc[outer.ne(k)]
        inner[k] = balanced_group_kfold(tr[group_col], tr["label"], n_splits=5, rng=rng)
    return outer, inner


def compute_inner_b7_offsets(
    train_df: pd.DataFrame,
    inner_folds: pd.Series,
) -> np.ndarray:
    """Cross-fit B7 log-odds offsets inside the locked group-isolated inner folds."""
    offsets = np.full(len(train_df), np.nan, dtype=np.float32)
    bg = ["drug_id", "species_id"]
    assignments = inner_folds.loc[train_df.index]
    for inner_k in sorted(assignments.unique()):
        held = assignments.eq(inner_k).to_numpy()
        prior = B7Prior().fit(train_df.loc[~held, bg], train_df.loc[~held, "label"])
        offsets[held] = logit(prior.predict_proba(train_df.loc[held, bg]))
    if not np.isfinite(offsets).all():
        raise RuntimeError("Non-finite inner B7 offsets encountered")
    return offsets


def run_benchmark(
    data_dir: Path,
    arm: str,
    model_name: str,
    repeats: list[int],
    model_seed: int,
    out_csv: Path,
) -> None:
    inp = pd.read_csv(data_dir / "benchmark_inputs.csv").set_index("sample_id").sort_index()
    folds_df = pd.read_csv(data_dir / "folds.csv")
    arm_folds = folds_df.loc[folds_df["arm"].eq(arm) & folds_df["repeat"].isin(repeats)].copy()
    group_col = "component" if arm == "J" else "family80_id"

    builder = None
    if model_name in {"lgb", "xgb"}:
        feat_df = build_feature_table(inp)
        builder = FoldFeatureBuilder(feat_df)

    bg = ["drug_id", "species_id"]
    rows = []
    for rep in repeats:
        rep_tbl = arm_folds.loc[arm_folds["repeat"].eq(rep)].set_index("sample_id").loc[inp.index]
        panel = inp.join(rep_tbl[["fold", "family80_id", "component"]])
        outer_check, inner_map = generate_nested_splits(panel, group_col=group_col, repeat_seed=rep)
        if not np.array_equal(outer_check.to_numpy(), panel["fold"].to_numpy()):
            raise RuntimeError(f"Outer fold mismatch for arm={arm}, repeat={rep}")

        for k in range(5):
            held = panel["fold"].eq(k)
            tr = panel.loc[~held]
            te = panel.loc[held]

            outer_prior = B7Prior().fit(tr[bg], tr["label"])
            held_offset = logit(outer_prior.predict_proba(te[bg])).astype(np.float32)

            if model_name == "b7":
                preds = expit(held_offset)
            else:
                train_offset = compute_inner_b7_offsets(tr, inner_map[k])
                x_tr, x_te = builder.transform_fold(tr.index, te.index)
                y_tr = tr["label"].to_numpy(dtype=np.int32)
                if model_name == "lgb":
                    from lightgbm import LGBMClassifier
                    clf = LGBMClassifier(**(LGB_PARAMS | {"random_state": model_seed}))
                    clf.fit(x_tr, y_tr, init_score=train_offset)
                    raw = clf.booster_.predict(x_te, raw_score=True, num_threads=2)
                    preds = expit(raw + held_offset)
                elif model_name == "xgb":
                    import xgboost as xgb
                    dtr = xgb.DMatrix(x_tr, label=y_tr, base_margin=train_offset, nthread=2)
                    dte = xgb.DMatrix(x_te, base_margin=held_offset, nthread=2)
                    booster = xgb.train(XGB_PARAMS | {"seed": model_seed}, dtr, num_boost_round=300)
                    preds = booster.predict(dte)
                else:
                    raise ValueError(f"Unsupported model: {model_name}")

            for sid, score in zip(te.index, preds):
                rows.append({"sample_id": sid, "repeat": rep, "fold": k, "score": float(score)})
        print(f"Completed arm={arm}, repeat={rep}, model={model_name}", flush=True)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Saved {len(rows)} out-of-fold predictions to {out_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--arm", choices=("J", "F"), default="J")
    parser.add_argument("--model", choices=("b7", "lgb", "xgb"), default="lgb")
    parser.add_argument("--repeats", default=",".join(map(str, REPEAT_SEEDS)),
                        help="Comma-separated locked repeat seeds (default: all 5).")
    parser.add_argument("--seed", type=int, default=42, help="Model random seed.")
    parser.add_argument("--out", type=Path, required=True, help="Output OOF score CSV.")
    args = parser.parse_args()
    repeats = [int(x) for x in args.repeats.split(",") if x.strip()]
    run_benchmark(args.data_dir, args.arm, args.model, repeats, args.seed, args.out)


if __name__ == "__main__":
    main()

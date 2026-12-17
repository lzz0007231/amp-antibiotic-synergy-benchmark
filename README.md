# AMP–Antibiotic Synergy Benchmark

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25175111.svg)](https://doi.org/10.5281/zenodo.25175111)

A benchmark for antimicrobial peptide–antibiotic synergy prediction with within-background ranking evaluation and primary-study overlap auditing.

## Quick Start

Run these commands from the repository root.

```text
python -I -B reproduce_results.py
python -I -B replay_table_s5.py
python -I -B replay_ap_sensitivity.py
python -I -B replay_table_s8.py
python audit_predictions.py data/predictions.csv --arm J --model-seed 42
```

The four replay commands read the bundled `data/` files and print JSON to
standard output. Each accepts `--point-only` to skip bootstrap intervals.
The full replay uses Python 3.13.5 and NumPy 2.4.4. Only
`reproduce_results.py --point-only` can run with the standard library alone.

The [Zenodo v1.0.0 archive](https://doi.org/10.5281/zenodo.25175111) contains
the fixed predictions used throughout. The GitHub `main` branch adds
`replay_ap_sensitivity.py` and `replay_table_s8.py` for Tables S4, S7 and S8.
These scripts use the unchanged v1.0.0 inputs without refitting models.

Table S3 can also be replayed with `python -I -B reproduce_results.py --point-only`.
The `table_s3_candidate_set_sizes` output uses the same eligible fold-specific
strata as the joint-panel local AUROC. It deduplicates drug/species pairs within
each repeat, counts distinct chemical peptides per stratum, and reports inclusive
linearly interpolated quartiles and the share of strata with exactly two peptides.

## Evaluating Your Own Model

1. Load `data/benchmark_inputs.csv` (one row per `sample_id`, 1,756 records) for
   peptide sequences, modification annotations, antibiotic names/SMILES (with
   `drug_structure_missing`), bacterial species, and the binary synergy `label`.
2. Join `data/folds.csv` on `sample_id` and select `arm == "J"` (joint
   family-and-candidate-PMID isolation; or `"F"` for family-only isolation).
   **Always filter to one `(arm, repeat)` slice before splitting by `fold`**
   (each `sample_id` appears once per repeat across the five locked repeats
   `42`, `64`, `428`, `723`, `1024`):

```python
for rep in (42, 64, 428, 723, 1024):
    sub = folds[(folds["arm"] == "J") & (folds["repeat"] == rep)].set_index("sample_id")
    for k in range(5):
        te_ids = sub.index[sub["fold"] == k]
        tr_ids = sub.index[sub["fold"] != k]
        assert set(tr_ids).isdisjoint(te_ids)
```

   Note: `model_seed=B7` in `data/predictions.csv` and `audit_predictions.py`
   corresponds to **BG-Prior** in the manuscript.
3. Save a CSV with columns `sample_id,repeat,fold,score` (one finite score per
   record in each repeat) and run:

```text
python audit_predictions.py scores.csv --arm J
```

By default `audit_predictions.py` requires all five locked repeats (`--allow-partial-repeats`
permits a subset during development). It checks record and fold alignment against
the locked registry, compares your scores against the archived fold-fitted B7
prior, and reports pooled AP, the paired AP difference vs. B7 with its nominal
95% whole-component interval, fold-specific within-background macro AUROC, and
repeat-level background counts and record coverage.

| Input | Role |
| --- | --- |
| `curated_corpus_provenance.csv` | Complete 2,718-record curated corpus provenance table across all four partitions (`mapped_dev_1756`, `unmapped_dev_146`, `prior_test_408`, `prior_val_408`), including `raw_record_ids`, `raw_fici_values`, `source_identifiers`, `source_reference_confidence`, `activity_endpoints`, `strain_annotations`, modification/stereochemistry provenance, linked exclusion counts, and exact Table S4 subset flags (`fici_error_spans_0p5`, `fici_exact_0p5`). |
| `source_pmid_consensus.csv` | Two-source PMID consensus decision table for all 399 distinct `source_identifiers` across the 1,902 development records, comparing the archived DBAASP tabular article index vs. DBAASP v4 peptide-card JSONs (`378 both_archives_agree`, `6 single_archive_only`, `15 unmapped_in_both`), enabling independent reconstruction of the 1,756 mapped records and 96 connected components. |
| `benchmark_inputs.csv` | Curated model inputs and binary synergy `label` (`1` = synergy) for all 1,756 mapped development triplets: peptide sequence (`sequence`, `sequence_case_raw`), modification annotations (`n_terminal`, `c_terminal`, `other_modifications`, `stereochemistry_status`), antibiotic (`drug_id`, `drug_name`, `drug_class`, `drug_smiles`, `drug_structure_missing`), and species (`species_id`, `species_name`, `gram`). |
| `folds.csv` | Locked split assignments (`sample_id`, `arm`, `repeat`, `fold`, `family80_id`, `component`) for both repeated protocols (`J` and `F`, five repeats each). |
| `records.csv` | Compact ID-and-label table (`sample_id`, `chemical_peptide_id`, `drug_id`, `species_id`, `label`) used by `reproduce_results.py` and `audit_predictions.py`. |
| `predictions.csv` | Archived matched split-protocol comparison (Table 2) out-of-fold scores. `F` holds out peptide families; `J` holds out families and mapped candidate PMIDs jointly. Numeric `model_seed` values are LightGBM runs; `B7` is the peptide-free baseline. `same_background_train_n` is the training support for the exact drug/species pair. `component` is the bootstrap group. |
| `candidate_source_folds.csv` | Mapped candidate PMIDs (pipe-separated) and original family-only held-out fold for the development panel. This original split is distinct from the repeated `F` protocol in Table 2. |
| `primary_report_pairs.csv` | The 50 sampled cross-fold pairs (fixed seed `20261126`, NumPy `default_rng`, ordered by `sample_id`, fold allocation 9/9/6/10/16 across folds 0--4) and their recorded adjudications, with the archived table/figure locators where available. |
| `partition_counts.csv` | Row counts grouped from the fixed family80 partition file. Contains counts only, not archived record IDs or labels. |
| `scalar_oof.npz` | Coded record keys, labels, entity keys, groups, fold IDs and fixed baseline/tree scores for Tables 4, S2 and S8. |
| `table_s5_controls_oof.npz` | Fixed out-of-fold predictions on the 1,756-record joint-isolation (`J`) splits for all five post-hoc LightGBM controls in Table S5 (replayed via `replay_table_s5.py`). |
| `metric_draws_balanced_dual_20000.npz` | Optional 20,000-draw whole-component vector cache for figure rendering (reproducible via `reproduce_results.py --export-joint-draws`; not required for default replay). |

The code recomputes pooled AP, joint-panel within-background B7 and LightGBM
AUROC, paired whole-component AP and local-AUROC intervals for the matched
split-protocol comparison on the full and matched panels (Table 2), original
family-split candidate-PMID overlap, and the count of archived primary-report
adjudications. The Table 2 comparison and the CLI use 20,000 shared multinomial
whole-component draws (seed `20261127`).

The `scalar_bootstrap` branch recomputes Table 4 and all 12 Table S2
contrasts from fixed row-level scores, using 20,000 whole-cluster draws
and the original integer-draw streams (joint: seed `20261124`; family80:
`SeedSequence(42, spawn_key=(80, 3))`). The LightGBM-vs-B7 interval is a
model contrast under joint isolation, not the Table 2 `J`-minus-`F`
protocol contrast.

## Reproducing Manuscript Results

Use the full commands above to verify the reported metrics in this table.

| Manuscript result | Inputs under `data/` | JSON output and level of verification |
| --- | --- | --- |
| Abstract & §2.1: 2,718 curated records; 1,902 development; 1,756 mapped | `partition_counts.csv`, `records.csv` | `benchmark`, `panel`. Archived partition counts for the first two; direct row count for the mapped panel. |
| Abstract & Table 4: BG-Prior (`B7`) AP 57.34%, local AUROC 0.5000; LightGBM AP 57.33% | `records.csv`, `predictions.csv` | `analysis_A_ap.all.*.J_ap`, `joint_local_auroc`. Recomputed from fixed row-level predictions. |
| §3.1 & Table 4: LightGBM vs BG-Prior (`B7`) AP difference -0.01 pp, 95% CI [-7.60, +7.72] | `scalar_oof.npz` | `scalar_bootstrap.balanced_joint_lightgbm_vs_b7_ap`. Point contrast and paired interval recomputed from fixed row-level predictions. |
| Abstract & §3.2: 836/1,756 (47.6%) share a candidate PMID | `candidate_source_folds.csv` | `provenance.original_family_split`. Cross-fold overlap counted from the fixed mapping, not a remapping of sources. |
| Abstract & §3.2: 42 confirmed, 0 citation-only, 8 indeterminate among 50 pairs; 12 studies | `primary_report_pairs.csv` | `provenance`. Tallies archived decisions, not independent inspection of the full texts. |
| Table 4 & Table S2: joint local AUROC 0.5310 to 0.5682 and 0.5421 to 0.5686; 0 of 12 adjusted intervals exclude zero | `scalar_oof.npz` | `scalar_bootstrap.external_mic_comparisons` and `adjusted_intervals_excluding_zero`; intervals are recomputed from fixed row-level predictions without rerunning MIC model inference. |
| Table 2: matched LightGBM `J` minus `F` AP -9.44 pp, 95% CI [-12.96, -4.39]; local AUROC change -4.11 pp, 95% CI [-11.17, +0.36] | `records.csv`, `predictions.csv` | `analysis_A_ap.seen_seen`, `analysis_A_bootstrap.intervals.seen_seen`, `analysis_A_local_coverage.seen_seen`. Point estimates, paired resampling and coverage from fixed row-level predictions. |
| Table S3: sizes of eligible candidate sets under joint isolation | `records.csv`, `predictions.csv` (J arm) | `table_s3_candidate_set_sizes`. Counts, quartiles and two-peptide shares computed from fixed folds and coded triplets. |
| Table S4: FICI threshold and endpoint sensitivity | `records.csv`, `predictions.csv`, `curated_corpus_provenance.csv` | `reproduce_results.py` reports `table_s4_fici_sensitivity`. |
| Table S4: positive rates, mean fold AP, differences in pooled AP changes and zero training support under both protocols | `records.csv`, `predictions.csv` | `replay_ap_sensitivity.py` reports `table_s4_protocols` for the full, matched and zero-support panels. |
| Table S7: matched AP after omitting each joint component | `records.csv`, `predictions.csv` | `replay_ap_sensitivity.py` reports `table_s7` with all 96 omissions, the range across 88 contributing components and the ID of the largest component. |
| Table S8: positive-negative pairs and four AUROC estimates on the same eligible records | `scalar_oof.npz` | `replay_table_s8.py` reports `table_s8_pairs` by repeat and `table_s8_auroc` by model. |

For Tables S4 and S7, changes are joint minus family-only AP in percentage
points (`delta_pp`). `LightGBM_minus_B7` subtracts the BG-Prior change from
the LightGBM change before rounding. The S4 comparison uses 20,000 shared
whole-component draws for the full and matched panels (`--draws`) and 2,000
for the zero-support panel (`--zero-draws`), with seed `20261127`. S7 removes
records from the evaluation set only. Its ranges describe variation across
omissions.

For Table S8, `pooled` includes all eligible positive-negative pairs,
`within_fold` requires a shared test fold, and `local_pair` also requires
the same antibiotic and species. `local_macro` weights eligible fold-specific
backgrounds equally. The nominal 95% intervals for `pooled_minus_pair_pp`
use 20,000 shared whole-component draws (seed `20261124`). Each draw
retains only strata with both classes for all four estimates. Intervals
are reported for BG-Prior (`b7`), LightGBM (`lgb_base`) and XGBoost
(`xgb_base`). The `lgb_two` and `xgb_two` rows give point estimates for
the models with two predicted MIC summaries.

## Reference Implementation (`src/`)

In addition to fixed-prediction replay (`reproduce_results.py`), `src/` provides a standalone implementation for end-to-end training and auditing on the joint-isolation panel (`data/benchmark_inputs.csv` + `data/folds.csv`):

- `src/b7_prior.py`: Deterministic BG-Prior (`B7`) implementation (reproduces archived fold-fitted BG-Prior scores to machine precision).
- `src/splitting.py`: Connected-component joint family--PMID grouping and fold-isolation verification (`python -m src.splitting --verify`).
- `src/featurization.py`: 1,095-feature featurizer matching the manuscript's tree pipeline: 1,047 drug/species features (RDKit Morgan fingerprints, 12 descriptors with native missingness, and metadata) plus 48 peptide features (17 structured chemical-modification descriptors + 31 Biopython physicochemical and AA-composition descriptors).
- `src/train_evaluate.py`: End-to-end training and out-of-fold evaluation for BG-Prior, LightGBM, and XGBoost on the `J` or `F` folds using group-isolated inner-fold BG-Prior offsets (reproduces archived LightGBM `J / repeat=42 / seed=42` predictions under the dependency versions in `requirements.txt`).

## Reproducibility and Limitations

| Layer | Status in this package | Entry point / files |
| --- | --- | --- |
| Primary joint-panel metrics, paired 20,000-draw CIs, Tables 2, 4, S2, S3 candidate sets and S4 label/endpoint sensitivity | Fixed-prediction replay | `python -I -B reproduce_results.py` |
| Table S4 protocol comparisons and Table S7 component omissions | Fixed-prediction replay | `python -I -B replay_ap_sensitivity.py` |
| Table S8 pair counts, AUROCs and paired intervals | Fixed-prediction replay | `python -I -B replay_table_s8.py` |
| Table S5 post-hoc LightGBM controls (no-offset, initial, LambdaRank, ESM-2 PCA-16 / direct) | Exact fixed-prediction replay via single CLI command | `python -I -B replay_table_s5.py`, `data/table_s5_controls_oof.npz` |
| Fig. S1 leave-one-unit-out sensitivity & Table S3 mixed-strata decomposition | Directly computable from bundled fixed predictions & provenance inputs (no separate CLI subcommand) | `data/scalar_oof.npz`, `data/predictions.csv`, `data/candidate_source_folds.csv` |
| BG-Prior (`B7`), 96-component isolation check, and exact LightGBM/XGBoost training on `J`/`F` folds | End-to-end executable from curated inputs | `src/`, `data/benchmark_inputs.csv`, `data/folds.csv`, `audit_predictions.py` |
| Two-source PMID consensus & Table S6 dataset/endpoint breakdown (2,718 corpus -> 1,902 dev -> 1,756 mapped -> 96 components) | Directly verifiable from bundled provenance tables | `data/curated_corpus_provenance.csv`, `data/source_pmid_consensus.csv` |
| Upstream raw DBAASP 5,617-observation dump, 16-cell initial ablation training, and exploratory external MIC models | Archived auxiliary analyses (not bundled) | Cited DBAASP v3 source; archived summary outputs only |

Source records originate from archived DBAASP entries and curated mappings; please cite Pirtskhalava et al., *DBAASP v3*, doi:10.1093/nar/gkaa991, and respect DBAASP Terms & Conditions (see `LICENSE`). Code in this package is released under the MIT License (`LICENSE`).

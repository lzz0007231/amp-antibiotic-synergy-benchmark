"""Exact standalone peptide, antibiotic, and species featurization from benchmark_inputs.csv.

Reproduces the manuscript's 1,047 common background/drug columns (block B) plus
48 peptide columns (17 structured JSON chemical modification descriptors + 31
sequence physicochemical and amino-acid composition descriptors), matching
`data/processed/final_feature_schema.json` and the fold-safe tree preprocessor.
"""

from __future__ import annotations

import json
import math
from typing import Iterable

import numpy as np
import pandas as pd
from Bio.SeqUtils.ProtParam import ProteinAnalysis
from sklearn.preprocessing import OneHotEncoder

AMINO_ACIDS = tuple("ACDEFGHIKLMNPQRSTVWY")
HYDROPHOBIC = set("AILMFWVY")

EISENBERG_SCALE = {
    "A": 0.62, "C": 0.29, "D": -0.90, "E": -0.74, "F": 1.19,
    "G": 0.48, "H": -0.40, "I": 1.38, "K": -1.50, "L": 1.06,
    "M": 0.64, "N": -0.78, "P": 0.12, "Q": -0.85, "R": -2.53,
    "S": -0.18, "T": -0.05, "V": 1.08, "W": 0.81, "Y": 0.26,
}

# Exact 17 chemical-modification columns (manuscript Methods §2.4)
CHEM_COLUMNS = (
    "chem_lowercase_marker_count",
    "chem_stereochemistry_unrecorded_not_verified_all_l",
    "chem_other_modification_state",
    "chem_other_modifications_known_absent",
    "chem_n_terminal_state",
    "chem_n_terminal_category",
    "chem_n_terminal_unknown",
    "chem_c_terminal_state",
    "chem_c_terminal_category",
    "chem_c_terminal_unknown",
    "chem_residue_modification_count",
    "chem_recorded_bond_count",
    "chem_unresolved_or_nonresidue_position_count",
    "chem_has_unresolved_positions",
    "chem_bond_type_unresolved_count",
    "chem_recorded_disulfide_count",
    "chem_no_bond_recorded_not_confirmed_absent",
)

# Exact 31 sequence physicochemical & AA-composition columns
SEQ_COLUMNS = (
    "seq_length",
    "seq_reference_molecular_weight_da",
    "seq_reference_net_charge_ph7",
    "seq_reference_net_charge_ph7_4",
    "seq_reference_isoelectric_point",
    "seq_gravy_kyte_doolittle",
    "seq_aromatic_fraction",
    "seq_hydrophobic_fraction",
    "seq_reference_linear_unmodified_assumption",
    "seq_assumed_geometry_hmoment_100",
    "seq_assumed_geometry_hmoment_180",
    *(f"seq_aa_fraction_{aa}" for aa in AMINO_ACIDS),
)

PEPTIDE_48_COLUMNS = CHEM_COLUMNS + SEQ_COLUMNS

DRUG_DESC_COLUMNS = (
    "drug_molecular_weight_da",
    "drug_exact_mass_da",
    "drug_logp",
    "drug_tpsa",
    "drug_hbond_donors",
    "drug_hbond_acceptors",
    "drug_rotatable_bonds",
    "drug_ring_count",
    "drug_aromatic_ring_count",
    "drug_formal_charge",
    "drug_fraction_csp3",
    "drug_heavy_atoms",
)

DRUG_MORGAN_COLUMNS = tuple(f"drug_morgan_{i:04d}" for i in range(1024))

BACTERIA_COLUMNS = (
    "bacteria_gram",
    "bacteria_gram_missing",
    "bacteria_gram_evidence_status",
    "bacteria_species",
    "bacteria_genus",
)

# Exact categorical columns in white["B"] + desc (13 columns)
CATEGORICAL_COLUMNS = (
    "drug_id",
    "species_id",
    "drug_class",
    "drug_structure_status",
    "bacteria_gram",
    "bacteria_gram_evidence_status",
    "bacteria_species",
    "bacteria_genus",
    "chem_other_modification_state",
    "chem_n_terminal_state",
    "chem_n_terminal_category",
    "chem_c_terminal_state",
    "chem_c_terminal_category",
)


def _hydrophobic_moment(seq: str, angle_deg: float) -> float:
    if not seq:
        return 0.0
    rad = math.radians(angle_deg)
    sin_sum = sum(EISENBERG_SCALE.get(aa, 0.0) * math.sin(i * rad) for i, aa in enumerate(seq))
    cos_sum = sum(EISENBERG_SCALE.get(aa, 0.0) * math.cos(i * rad) for i, aa in enumerate(seq))
    return math.hypot(sin_sum, cos_sum) / len(seq)


def _parse_json_obj(val) -> dict:
    if pd.isna(val):
        return {}
    s = str(val).strip()
    if not s:
        return {}
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def _parse_terminal(val) -> tuple[str, str, int]:
    """Parse structured N/C-terminal JSON annotation into (state, category, unknown_flag)."""
    obj = _parse_json_obj(val)
    state = str(obj.get("state") or "NOT_REPORTED")
    if state == "EXPLICIT_ANNOTATION":
        ann = obj.get("annotation") or {}
        cat = str(ann.get("name") or ann.get("description") or "EXPLICIT_ANNOTATION")
        return state, cat, 0
    return "NOT_REPORTED", "NOT_REPORTED", 1


def _parse_other_modifications(val, seq_len: int) -> dict:
    """Parse structured `other_modifications` JSON into exact modification & bond counters."""
    obj = _parse_json_obj(val)
    res_mods = obj.get("residue_modifications") or []
    bonds_dict = obj.get("bonds") or {}
    intra = bonds_dict.get("intrachainBonds") or []
    inter = bonds_dict.get("interchainBonds") or []
    coord = bonds_dict.get("coordinationBonds") or []
    all_bonds = list(intra) + list(inter) + list(coord)

    res_mod_count = len(res_mods)
    bond_count = len(all_bonds)
    has_any = (res_mod_count > 0) or (bond_count > 0)

    unresolved_pos = 0
    for rm in res_mods:
        pos = rm.get("position")
        if not isinstance(pos, int) or pos < 1 or pos > seq_len:
            unresolved_pos += 1

    bond_type_unresolved = 0
    disulfide_count = 0
    for b in all_bonds:
        btype = b.get("type")
        if isinstance(btype, dict) and (btype.get("name") or btype.get("description")):
            tname = str(btype.get("name") or "").upper()
            tdesc = str(btype.get("description") or "").lower()
            if tname == "DSB" or "disulfide" in tdesc:
                disulfide_count += 1
        else:
            bond_type_unresolved += 1

        # Coordination bonds or bonds with missing/non-positive positions count as unresolved/non-residue positions
        if "position1" in b and "position2" in b:
            p1, p2 = b.get("position1"), b.get("position2")
            if not (isinstance(p1, int) and 1 <= p1 <= seq_len and isinstance(p2, int) and 1 <= p2 <= seq_len):
                unresolved_pos += 1
        else:
            unresolved_pos += 1

    return {
        "chem_other_modification_state": "RECORDED_MODIFICATIONS" if res_mod_count > 0 else "NONE_RECORDED_NOT_CONFIRMED_ABSENT",
        "chem_other_modifications_known_absent": 0,
        "chem_residue_modification_count": res_mod_count,
        "chem_recorded_bond_count": bond_count,
        "chem_unresolved_or_nonresidue_position_count": unresolved_pos,
        "chem_has_unresolved_positions": int(unresolved_pos > 0),
        "chem_bond_type_unresolved_count": bond_type_unresolved,
        "chem_recorded_disulfide_count": disulfide_count,
        "chem_no_bond_recorded_not_confirmed_absent": int(bond_count == 0),
    }


def compute_peptide_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the exact 48 peptide columns (17 chemical modification + 31 sequence/physchem)."""
    rows = []
    for rec in df.itertuples(index=False):
        seq = str(rec.sequence or "").strip().upper()
        raw_seq = str(rec.sequence_case_raw or "")
        n = max(len(seq), 1)
        pa = ProteinAnalysis(seq)

        n_state, n_cat, n_unk = _parse_terminal(rec.n_terminal)
        c_state, c_cat, c_unk = _parse_terminal(rec.c_terminal)
        other = _parse_other_modifications(rec.other_modifications, len(seq))

        row = {
            "chem_lowercase_marker_count": sum(ch.islower() for ch in raw_seq),
            "chem_stereochemistry_unrecorded_not_verified_all_l": 1,
            "chem_other_modification_state": other["chem_other_modification_state"],
            "chem_other_modifications_known_absent": other["chem_other_modifications_known_absent"],
            "chem_n_terminal_state": n_state,
            "chem_n_terminal_category": n_cat,
            "chem_n_terminal_unknown": n_unk,
            "chem_c_terminal_state": c_state,
            "chem_c_terminal_category": c_cat,
            "chem_c_terminal_unknown": c_unk,
            "chem_residue_modification_count": other["chem_residue_modification_count"],
            "chem_recorded_bond_count": other["chem_recorded_bond_count"],
            "chem_unresolved_or_nonresidue_position_count": other["chem_unresolved_or_nonresidue_position_count"],
            "chem_has_unresolved_positions": other["chem_has_unresolved_positions"],
            "chem_bond_type_unresolved_count": other["chem_bond_type_unresolved_count"],
            "chem_recorded_disulfide_count": other["chem_recorded_disulfide_count"],
            "chem_no_bond_recorded_not_confirmed_absent": other["chem_no_bond_recorded_not_confirmed_absent"],
            "seq_length": len(seq),
            "seq_reference_molecular_weight_da": pa.molecular_weight(),
            "seq_reference_net_charge_ph7": pa.charge_at_pH(7.0),
            "seq_reference_net_charge_ph7_4": pa.charge_at_pH(7.4),
            "seq_reference_isoelectric_point": pa.isoelectric_point(),
            "seq_gravy_kyte_doolittle": pa.gravy(),
            "seq_aromatic_fraction": pa.aromaticity(),
            "seq_hydrophobic_fraction": sum(aa in HYDROPHOBIC for aa in seq) / n,
            "seq_reference_linear_unmodified_assumption": 1,
            "seq_assumed_geometry_hmoment_100": _hydrophobic_moment(seq, 100.0),
            "seq_assumed_geometry_hmoment_180": _hydrophobic_moment(seq, 180.0),
        }
        for aa in AMINO_ACIDS:
            row[f"seq_aa_fraction_{aa}"] = seq.count(aa) / n
        rows.append(row)
    return pd.DataFrame(rows, index=df.index)[list(PEPTIDE_48_COLUMNS)]


def compute_drug_and_bacteria_features(df: pd.DataFrame, radius: int = 2, n_bits: int = 1024) -> pd.DataFrame:
    """Compute the exact 1,047 common (block B) drug + bacteria columns.

    Rows with `drug_structure_missing == 1` retain native NaN values for all
    1,036 structure-derived columns (12 RDKit descriptors + 1,024 Morgan bits)
    while preserving explicit missingness flags and status strings.
    """
    from rdkit import Chem, DataStructs
    from rdkit.Chem import Descriptors, rdFingerprintGenerator

    gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=radius, fpSize=n_bits, includeChirality=False
    )
    struct_cols = list(DRUG_DESC_COLUMNS) + list(DRUG_MORGAN_COLUMNS)

    unique_drugs = df[["drug_id", "drug_smiles", "drug_structure_missing"]].drop_duplicates("drug_id")
    cache: dict[str, np.ndarray] = {}
    for rec in unique_drugs.itertuples(index=False):
        missing = int(rec.drug_structure_missing) == 1 or pd.isna(rec.drug_smiles) or not str(rec.drug_smiles).strip()
        vec = np.full(len(struct_cols), np.nan, dtype=np.float64)
        if not missing:
            mol = Chem.MolFromSmiles(str(rec.drug_smiles))
            if mol is not None:
                vec[:12] = [
                    Descriptors.MolWt(mol),
                    Descriptors.ExactMolWt(mol),
                    Descriptors.MolLogP(mol),
                    Descriptors.TPSA(mol),
                    Descriptors.NumHDonors(mol),
                    Descriptors.NumHAcceptors(mol),
                    Descriptors.NumRotatableBonds(mol),
                    Descriptors.RingCount(mol),
                    Descriptors.NumAromaticRings(mol),
                    Chem.GetFormalCharge(mol),
                    Descriptors.FractionCSP3(mol),
                    mol.GetNumHeavyAtoms(),
                ]
                fp = gen.GetFingerprint(mol)
                arr = np.zeros(n_bits, dtype=np.float64)
                DataStructs.ConvertToNumpyArray(fp, arr)
                vec[12:] = arr
        cache[str(rec.drug_id)] = vec

    struct_mat = np.vstack([cache[str(d)] for d in df["drug_id"]])
    struct_df = pd.DataFrame(struct_mat, index=df.index, columns=struct_cols)

    missing_int = df["drug_structure_missing"].astype(int)
    gram_raw = df["gram"].fillna("UNKNOWN").astype(str).replace({"unknown": "UNKNOWN", "": "UNKNOWN"})
    gram_missing = gram_raw.eq("UNKNOWN").astype(int)
    species_str = df["species_name"].fillna("UNKNOWN").astype(str)
    genus_str = species_str.str.split().str[0].fillna("UNKNOWN")

    meta_b = pd.DataFrame(
        {
            "drug_id": df["drug_id"].astype(str),
            "species_id": df["species_id"].astype(str),
            "drug_class": df["drug_class"].fillna("UNKNOWN").astype(str),
            "drug_structure_missing": missing_int,
            "drug_structure_status": np.where(missing_int.eq(1), "NO_RELIABLE_SOURCE_SMILES", "VALID_SOURCE_SMILES"),
            "drug_fingerprint_missing": missing_int,
        },
        index=df.index,
    )
    bact_df = pd.DataFrame(
        {
            "bacteria_gram": gram_raw,
            "bacteria_gram_missing": gram_missing,
            "bacteria_gram_evidence_status": "R2_SOURCE_ANNOTATION_NOT_INDEPENDENT_TAXONOMIC_CONFIRMATION",
            "bacteria_species": species_str,
            "bacteria_genus": genus_str,
        },
        index=df.index,
    )
    # Exact white["B"] order: 6 meta + 1024 morgan + 12 desc + 5 bacteria = 1047 columns
    return pd.concat(
        [
            meta_b,
            struct_df[list(DRUG_MORGAN_COLUMNS)],
            struct_df[list(DRUG_DESC_COLUMNS)],
            bact_df,
        ],
        axis=1,
    )


def build_feature_table(df: pd.DataFrame) -> pd.DataFrame:
    """Build the full 1,095-column raw feature table (1,047 B + 48 peptide columns)."""
    b_df = compute_drug_and_bacteria_features(df)
    pep_df = compute_peptide_features(df)
    return pd.concat([b_df, pep_df], axis=1)


class FoldFeatureBuilder:
    """Exact fold-safe tree preprocessor matching the manuscript's locked pipeline."""

    def __init__(self, feature_df: pd.DataFrame, cat_cols: Iterable[str] = CATEGORICAL_COLUMNS):
        self.feature_df = feature_df
        cat_set = set(cat_cols)
        self.cat_cols = [c for c in feature_df.columns if c in cat_set]
        self.num_cols = [c for c in feature_df.columns if c not in cat_set]

    def transform_fold(self, train_ids: pd.Index, test_ids: pd.Index) -> tuple[np.ndarray, np.ndarray]:
        enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
        tr_cat = self.feature_df.loc[train_ids, self.cat_cols].astype("string").fillna("UNKNOWN")
        te_cat = self.feature_df.loc[test_ids, self.cat_cols].astype("string").fillna("UNKNOWN")
        enc.fit(tr_cat)
        x_tr = np.column_stack(
            [
                self.feature_df.loc[train_ids, self.num_cols].to_numpy(dtype=np.float32, copy=True),
                enc.transform(tr_cat),
            ]
        )
        x_te = np.column_stack(
            [
                self.feature_df.loc[test_ids, self.num_cols].to_numpy(dtype=np.float32, copy=True),
                enc.transform(te_cat),
            ]
        )
        return x_tr, x_te

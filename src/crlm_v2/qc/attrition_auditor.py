"""Post-M2 real survival, 7-set fold accounting, and attrition diagnostics.

Generates the four mandatory real post-gate tables (Part 02 §2.4 item 3):
1. `cell_fate_ledger.csv` — exact mutually exclusive barcode conservation per physical library
   (`n_fates_sum == n_raw_barcodes`, asserted for every row).
2. `lesion_bag_survival.csv` — per (library_uid, lineage) real pure/ambig counts, `u`, and status.
3. `donor_pair_quartet_counts.csv` — real post-gate 7-set counts (`D_tum, P_tum, P_norm,
   C_norm, D_NC, D_NL, Q`) per protocol, fold, split side (train/test/val/full), and lineage,
   strictly computed from ELIGIBLE (`N_pure >= 50`) M2 bags (NEVER borrowing author labels!).
4. `gate_exclusion_diagnostic.csv` — per-library exclusion rates and all-pair doublet veto counts
   (strictly blind to GSE164522 author celltype annotations).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from crlm_v2.qc.library_qc import (
    QC_FATE_EXTREME_STRESS,
    QC_FATE_HIGH_MT,
    QC_FATE_LOW_GATE_COV,
    QC_FATE_LOW_GENES,
    QC_FATE_MAD_OUTLIER,
    QC_FATE_SCRUBLET_DOUBLET,
)
from crlm_v2.qc.lineage_gate_m2 import (
    CANONICAL_LINEAGES,
    GATE_FATE_DOUBLET_VETO,
    GATE_FATE_EXCL_EPI,
    GATE_FATE_EXCL_MAST,
    GATE_FATE_EXCL_NEU,
    GATE_FATE_EXCL_NEU_HLA,
    GATE_FATE_EXCL_STRENDO,
    GATE_FATE_LOW_SIGNAL,
    GATE_FATE_UNMEASURABLE,
    M2GateResult,
)
from crlm_v2.splits.donor_splitter import PT18_DONOR_UID


ALL_LEDGER_FATE_KEYS: tuple[tuple[str, str], ...] = (
    ("n_abstain_gate_axis_low_cov", QC_FATE_LOW_GATE_COV),
    ("n_qc_low_genes", QC_FATE_LOW_GENES),
    ("n_qc_mad_outlier", QC_FATE_MAD_OUTLIER),
    ("n_qc_extreme_stress", QC_FATE_EXTREME_STRESS),
    ("n_qc_high_mt", QC_FATE_HIGH_MT),
    ("n_qc_scrublet_doublet", QC_FATE_SCRUBLET_DOUBLET),
    ("n_gate_abstain_unmeasurable", GATE_FATE_UNMEASURABLE),
    ("n_gate_low_signal_unassigned", GATE_FATE_LOW_SIGNAL),
    ("n_gate_doublet_veto", GATE_FATE_DOUBLET_VETO),
    ("n_gate_excluded_epi", GATE_FATE_EXCL_EPI),
    ("n_gate_excluded_strendo", GATE_FATE_EXCL_STRENDO),
    ("n_gate_excluded_mast", GATE_FATE_EXCL_MAST),
    ("n_gate_excluded_neu", GATE_FATE_EXCL_NEU),
    ("n_gate_excluded_neu_hla_low", GATE_FATE_EXCL_NEU_HLA),
    ("n_gate_ambiguous_T_NK", "ambiguous_T_NK"),
    ("n_gate_pure_T_NK", "pure_T_NK"),
    ("n_gate_ambiguous_Myeloid", "ambiguous_Myeloid"),
    ("n_gate_pure_Myeloid", "pure_Myeloid"),
    ("n_gate_ambiguous_B_Plasma", "ambiguous_B_Plasma"),
    ("n_gate_pure_B_Plasma", "pure_B_Plasma"),
)

_KNOWN_FATE_SET = frozenset(fkey for _, fkey in ALL_LEDGER_FATE_KEYS)


def build_cell_fate_ledger(gate_results: Sequence[M2GateResult]) -> pd.DataFrame:
    """Build per-library barcode-conserving cell fate ledger."""
    rows: list[dict[str, Any]] = []
    for res in sorted(gate_results, key=lambda r: (r.cohort_id, r.donor_uid, r.tissue_type, r.library_uid)):
        unknown_fates = set(res.fate_counts.keys()) - _KNOWN_FATE_SET
        if unknown_fates:
            raise ValueError(
                f"Unrecognized cell fate keys in {res.library_uid}: {sorted(unknown_fates)}"
            )
        row: dict[str, Any] = {
            "cohort_id": res.cohort_id,
            "donor_uid": res.donor_uid,
            "tissue_type": res.tissue_type,
            "lesion_uid": res.lesion_uid,
            "library_uid": res.library_uid,
            "gate_axis_cov": round(float(res.gate_axis_cov), 6),
            "n_raw_barcodes": int(res.n_raw_barcodes),
            "n_qc_pass": int(res.n_qc_pass),
        }
        fates_sum = 0
        for col_name, fate_key in ALL_LEDGER_FATE_KEYS:
            c = int(res.fate_counts.get(fate_key, 0))
            row[col_name] = c
            fates_sum += c

        exact_ok = fates_sum == int(res.n_raw_barcodes)
        assert exact_ok, (
            f"Barcode conservation failed in ledger for {res.library_uid}: "
            f"sum(fates)={fates_sum} != n_raw_barcodes={res.n_raw_barcodes}"
        )
        row["n_fates_sum"] = fates_sum
        row["barcode_conservation_exact"] = exact_ok
        rows.append(row)

    return pd.DataFrame(rows)


def build_lesion_bag_survival(gate_results: Sequence[M2GateResult]) -> pd.DataFrame:
    """Build per-(library_uid, lineage) bag survival table."""
    rows: list[dict[str, Any]] = []
    for res in sorted(gate_results, key=lambda r: (r.cohort_id, r.donor_uid, r.tissue_type, r.library_uid)):
        for lineage in CANONICAL_LINEAGES:
            bs = res.bag_summaries[lineage]
            rows.append(
                {
                    "cohort_id": bs.cohort_id,
                    "donor_uid": bs.donor_uid,
                    "tissue_type": bs.tissue_type,
                    "lesion_uid": bs.lesion_uid,
                    "library_uid": bs.library_uid,
                    "lineage": bs.lineage,
                    "gate_axis_cov": round(float(bs.gate_axis_cov), 6),
                    "n_raw_barcodes": int(bs.n_raw_barcodes),
                    "n_qc_pass": int(bs.n_qc_pass),
                    "n_cand_pool": int(bs.n_cand_pool),
                    "n_pure_cells": int(bs.n_pure_cells),
                    "n_ambig_cells": int(bs.n_ambig_cells),
                    "ambiguity_rate_u": bs.ambiguity_rate_u,
                    "bag_status": bs.bag_status,
                    "is_eligible": bool(bs.is_eligible),
                    "median_n_genes_pure": bs.median_n_genes_pure,
                    "median_pct_stress_pure": bs.median_pct_stress_pure,
                    "scrublet_status": bs.scrublet_status,
                }
            )
    return pd.DataFrame(rows)


def compute_seven_set_counts(
    survival_df: pd.DataFrame,
    *,
    donor_uids: Sequence[str],
    lineage: str,
) -> dict[str, Any]:
    """Compute exact post-gate 7-set counts strictly from ELIGIBLE bags for one (donor subset, lineage)."""
    donor_set = set(donor_uids)
    sub = survival_df[
        (survival_df["lineage"] == lineage)
        & (survival_df["donor_uid"].isin(donor_set))
        & (survival_df["is_eligible"])
    ]

    by_donor_tissue: dict[str, set[str]] = {}
    donor_cohort: dict[str, str] = {}
    bag_counts = {"PT": 0, "LM": 0, "NC": 0, "NL": 0}
    for row in sub.itertuples(index=False):
        d = str(row.donor_uid)
        t = str(row.tissue_type)
        c = str(row.cohort_id)
        by_donor_tissue.setdefault(d, set()).add(t)
        donor_cohort[d] = c
        if t in bag_counts:
            bag_counts[t] += 1

    d_pt = {d for d, ts in by_donor_tissue.items() if "PT" in ts}
    d_lm = {d for d, ts in by_donor_tissue.items() if "LM" in ts}
    d_tum = d_pt | d_lm
    p_tum = d_pt & d_lm
    d_nc = {d for d, ts in by_donor_tissue.items() if "NC" in ts}
    d_nl = {d for d, ts in by_donor_tissue.items() if "NL" in ts}
    p_norm = d_nc & d_nl
    q_set = p_tum & p_norm

    cohorts_with_nc = {donor_cohort[d] for d in d_nc}
    cohorts_with_nl = {donor_cohort[d] for d in d_nl}
    c_norm = cohorts_with_nc & cohorts_with_nl

    return {
        "n_donors_in_split": len(donor_set),
        "n_bags_PT": bag_counts["PT"],
        "n_bags_LM": bag_counts["LM"],
        "n_bags_NC": bag_counts["NC"],
        "n_bags_NL": bag_counts["NL"],
        "n_bags_total": sum(bag_counts.values()),
        "n_D_PT": len(d_pt),
        "n_D_LM": len(d_lm),
        "n_D_tum": len(d_tum),
        "n_P_tum": len(p_tum),
        "n_P_norm": len(p_norm),
        "n_C_norm": len(c_norm),
        "n_D_NC": len(d_nc),
        "n_D_NL": len(d_nl),
        "n_Q": len(q_set),
        "dual_class_tum_ok": bool(bag_counts["PT"] >= 1 and bag_counts["LM"] >= 1),
        "pt18_present_in_split": PT18_DONOR_UID in donor_set,
        "pt18_is_eligible_quartet": PT18_DONOR_UID in q_set,
    }


def build_donor_pair_quartet_counts(
    survival_df: pd.DataFrame,
    donor_splits: Mapping[str, Any],
) -> pd.DataFrame:
    """Compute real post-gate 7-set counts per cohort, protocol, outer fold, and inner fold."""
    rows: list[dict[str, Any]] = []
    donor_summary = donor_splits["donor_summary"]
    all_donors = sorted(donor_summary.keys())
    donors_245 = sorted(d for d, info in donor_summary.items() if info["cohort_id"] == "GSE245552")
    donors_164 = sorted(d for d, info in donor_summary.items() if info["cohort_id"] == "GSE164522")

    def _add_rows(
        protocol: str,
        outer_fold: str,
        inner_fold: str,
        partition: str,
        donors: Sequence[str],
    ) -> None:
        for lineage in CANONICAL_LINEAGES:
            counts = compute_seven_set_counts(survival_df, donor_uids=donors, lineage=lineage)
            rows.append(
                {
                    "protocol": protocol,
                    "outer_fold": outer_fold,
                    "inner_fold": inner_fold,
                    "partition": partition,
                    "lineage": lineage,
                    **counts,
                }
            )

    # Full-cohort summaries
    _add_rows("ALL_DEV", "full", "none", "all", all_donors)
    _add_rows("GSE245552_ONLY", "full", "none", "all", donors_245)
    _add_rows("GSE164522_ONLY", "full", "none", "all", donors_164)

    protocols = donor_splits["protocols"]

    # 5-fold protocols: JointDev_5Fold and Dev245_5Fold
    for proto_name in ("JointDev_5Fold", "Dev245_5Fold"):
        proto = protocols[proto_name]
        for ofold in proto["outer_folds"]:
            of_id = f"outer_{ofold['outer_fold']}"
            _add_rows(proto_name, of_id, "none", "train", ofold["train_donors"])
            _add_rows(proto_name, of_id, "none", "test", ofold["test_donors"])
            for ifold in ofold["inner_folds"]:
                if_id = f"inner_{ifold['inner_fold']}"
                _add_rows(proto_name, of_id, if_id, "inner_train", ifold["train_donors"])
                _add_rows(proto_name, of_id, if_id, "inner_val", ifold["val_donors"])

    # LOCO protocols
    for proto_name in ("LOCO_245_to_164", "LOCO_164_to_245"):
        proto = protocols[proto_name]
        _add_rows(proto_name, "loco", "none", "train", proto["train_donors"])
        _add_rows(proto_name, "loco", "none", "test", proto["test_donors"])
        for ifold in proto["inner_folds"]:
            if_id = f"inner_{ifold['inner_fold']}"
            _add_rows(proto_name, "loco", if_id, "inner_train", ifold["train_donors"])
            _add_rows(proto_name, "loco", if_id, "inner_val", ifold["val_donors"])

    return pd.DataFrame(rows)


def build_gate_exclusion_diagnostic(gate_results: Sequence[M2GateResult]) -> pd.DataFrame:
    """Build per-library exclusion-rate and doublet-veto diagnostic table (author-label blind)."""
    all_veto_pairs = sorted(
        {pair for res in gate_results for pair in res.veto_pair_counts.keys()}
    )
    rows: list[dict[str, Any]] = []
    for res in sorted(gate_results, key=lambda r: (r.cohort_id, r.donor_uid, r.tissue_type, r.library_uid)):
        n_raw = max(1, int(res.n_raw_barcodes))
        n_pass = max(1, int(res.n_qc_pass))
        fc = res.fate_counts

        n_pure_tnk = fc.get("pure_T_NK", 0)
        n_pure_mye = fc.get("pure_Myeloid", 0)
        n_pure_b = fc.get("pure_B_Plasma", 0)
        n_pure_tot = n_pure_tnk + n_pure_mye + n_pure_b
        n_ambig_tot = (
            fc.get("ambiguous_T_NK", 0)
            + fc.get("ambiguous_Myeloid", 0)
            + fc.get("ambiguous_B_Plasma", 0)
        )

        row: dict[str, Any] = {
            "cohort_id": res.cohort_id,
            "donor_uid": res.donor_uid,
            "tissue_type": res.tissue_type,
            "lesion_uid": res.lesion_uid,
            "library_uid": res.library_uid,
            "n_raw_barcodes": int(res.n_raw_barcodes),
            "n_qc_pass": int(res.n_qc_pass),
            "pct_qc_pass_of_raw": round(100.0 * res.n_qc_pass / n_raw, 4),
            "pct_qc_low_genes": round(100.0 * fc.get(QC_FATE_LOW_GENES, 0) / n_raw, 4),
            "pct_qc_mad_outlier": round(100.0 * fc.get(QC_FATE_MAD_OUTLIER, 0) / n_raw, 4),
            "pct_qc_extreme_stress": round(100.0 * fc.get(QC_FATE_EXTREME_STRESS, 0) / n_raw, 4),
            "pct_qc_scrublet_doublet": round(100.0 * fc.get(QC_FATE_SCRUBLET_DOUBLET, 0) / n_raw, 4),
            "pct_gate_low_signal_of_qcpass": round(100.0 * fc.get(GATE_FATE_LOW_SIGNAL, 0) / n_pass, 4),
            "pct_gate_doublet_veto_of_qcpass": round(100.0 * fc.get(GATE_FATE_DOUBLET_VETO, 0) / n_pass, 4),
            "pct_gate_excl_epi_of_qcpass": round(100.0 * fc.get(GATE_FATE_EXCL_EPI, 0) / n_pass, 4),
            "pct_gate_excl_strendo_of_qcpass": round(100.0 * fc.get(GATE_FATE_EXCL_STRENDO, 0) / n_pass, 4),
            "pct_gate_excl_mast_of_qcpass": round(100.0 * fc.get(GATE_FATE_EXCL_MAST, 0) / n_pass, 4),
            "pct_gate_excl_neu_of_qcpass": round(100.0 * fc.get(GATE_FATE_EXCL_NEU, 0) / n_pass, 4),
            "pct_gate_excl_neu_hla_low_of_qcpass": round(100.0 * fc.get(GATE_FATE_EXCL_NEU_HLA, 0) / n_pass, 4),
            "pct_gate_ambig_of_qcpass": round(100.0 * n_ambig_tot / n_pass, 4),
            "pct_gate_pure_total_of_qcpass": round(100.0 * n_pure_tot / n_pass, 4),
            "pct_gate_pure_T_NK_of_qcpass": round(100.0 * n_pure_tnk / n_pass, 4),
            "pct_gate_pure_Myeloid_of_qcpass": round(100.0 * n_pure_mye / n_pass, 4),
            "pct_gate_pure_B_Plasma_of_qcpass": round(100.0 * n_pure_b / n_pass, 4),
        }
        for pair in all_veto_pairs:
            row[f"n_veto_{pair}"] = int(res.veto_pair_counts.get(pair, 0))
        rows.append(row)
    return pd.DataFrame(rows)


def write_m2_attrition_tables(
    gate_results: Sequence[M2GateResult],
    donor_splits: Mapping[str, Any],
    output_dir: str | Path = "artifacts/m2",
) -> dict[str, Path]:
    """Generate and persist all four mandatory M2 attrition & survival CSV tables."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    ledger_df = build_cell_fate_ledger(gate_results)
    survival_df = build_lesion_bag_survival(gate_results)
    counts_df = build_donor_pair_quartet_counts(survival_df, donor_splits)
    diag_df = build_gate_exclusion_diagnostic(gate_results)

    paths = {
        "cell_fate_ledger": out / "cell_fate_ledger.csv",
        "lesion_bag_survival": out / "lesion_bag_survival.csv",
        "donor_pair_quartet_counts": out / "donor_pair_quartet_counts.csv",
        "gate_exclusion_diagnostic": out / "gate_exclusion_diagnostic.csv",
    }
    ledger_df.to_csv(paths["cell_fate_ledger"], index=False)
    survival_df.to_csv(paths["lesion_bag_survival"], index=False)
    counts_df.to_csv(paths["donor_pair_quartet_counts"], index=False)
    diag_df.to_csv(paths["gate_exclusion_diagnostic"], index=False)
    return paths

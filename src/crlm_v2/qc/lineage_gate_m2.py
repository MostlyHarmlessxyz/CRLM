"""M2 four-step three-valued major-lineage gate on static frozen G_gate.

Exact implementation of V2.7 Master Spec §1.2 item 2 & Part 02 §2.4 driven directly by
`configs/frozen_lineage_gate.yaml` and `configs/gate_axis_g_gate.txt`:
- Dedicated gate normalization: `log1p_cp10k` computed strictly over the single-library
  measured subset `G_gate cap {g: m_g(b) = 1}` (100% independent of any other donor/fold).
- Independent NK entry branch: `S_T_NK = nanmax(S_T, S_NK)`.
- Step 1: max observed score across C_7 < 0.50 => `low_signal_unassigned`.
- Step 2: >= 2 non-NaN compartments among `{TNK_veto, Mye, B, Epi, StrEndo}` >= 1.00
          => `doublet_veto` (all 10 pairs, explicitly catching `NK-B`, `NK-Mye`, etc.).
- Step 3: argmax in `{Epi, StrEndo, Mast, Neu}` (tie-break `Epi > StrEndo > Mast > Neu > T_NK > Mye > B`),
          OR `kleene_and(Geq(S_Neu, 1.00), Lt(S_{HLA-DRA,CD74}, 0.50)) == TRUE`
          (returns UNKNOWN and does NOT fire if `{HLA-DRA, CD74}` has <2 measured genes!)
          => excluded.
- Step 4: target lineage `l = k*(c) in {T_NK, Mye, B}` uniquely enters candidate pool
          `P_{b,l}^{cand}`; margin `S_l - S_(2) >= 0.25` (with `S_(2)=0.0` if all other
          classes are NaN) => pure bag `B_{b,l}`, else `ambiguous_<canonical>`.
- Empty candidate pool `|P_{b,l}^{cand}| == 0` => `u_{b,l} = NaN` and `ABSTAIN_LOW_CELL_COUNT`.
- Pure bag `|B_{b,l}| < 50` => `ABSTAIN_LOW_CELL_COUNT`; unmeasurable target lineage
  `isnan(S_l)` => `ABSTAIN_GATE_UNMEASURABLE`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp
import yaml

from crlm_v2.io.hgnc_aligner import AlignedLibraryData
from crlm_v2.io.library_mask import LibraryMask
from crlm_v2.io.readers import _guarded_open_file
from crlm_v2.qc.kleene_predicates import (
    KleeneTruth,
    MarkerScoreResult,
    evaluate_predicate_spec,
    kleene_all_vec,
    kleene_geq,
    score_marker_set,
)
from crlm_v2.qc.library_qc import (
    LIB_STATUS_LOW_GATE_COV,
    QC_FATE_LOW_GATE_COV,
    QC_FATE_PASS,
    LibraryQCResult,
)


CANONICAL_LINEAGES: tuple[str, ...] = ("T_NK", "Myeloid", "B_Plasma")

BAG_STATUS_ELIGIBLE = "ELIGIBLE"
BAG_STATUS_LOW_CELL_COUNT = "ABSTAIN_LOW_CELL_COUNT"
BAG_STATUS_GATE_UNMEASURABLE = "ABSTAIN_GATE_UNMEASURABLE"
BAG_STATUS_LOW_GATE_COV = "ABSTAIN_GATE_AXIS_LOW_COV"

# Canonical gate fate strings (mutually exclusive for QC-passing cells)
GATE_FATE_UNMEASURABLE = "gate_abstain_unmeasurable"
GATE_FATE_LOW_SIGNAL = "low_signal_unassigned"
GATE_FATE_DOUBLET_VETO = "doublet_veto"
GATE_FATE_EXCL_EPI = "excluded_epi"
GATE_FATE_EXCL_STRENDO = "excluded_strendo"
GATE_FATE_EXCL_MAST = "excluded_mast"
GATE_FATE_EXCL_NEU = "excluded_neu"
GATE_FATE_EXCL_NEU_HLA = "excluded_neu_hla_low"


@dataclass
class LineageBagSummary:
    library_uid: str
    cohort_id: str
    donor_uid: str
    tissue_type: str
    lesion_uid: str
    lineage: str  # canonical: T_NK | Myeloid | B_Plasma
    gate_axis_cov: float
    n_raw_barcodes: int
    n_qc_pass: int
    n_cand_pool: int
    n_pure_cells: int
    n_ambig_cells: int
    ambiguity_rate_u: float  # NaN when n_cand_pool == 0 or unmeasurable
    bag_status: str  # ELIGIBLE | ABSTAIN_LOW_CELL_COUNT | ABSTAIN_GATE_UNMEASURABLE | ABSTAIN_GATE_AXIS_LOW_COV
    is_eligible: bool
    pure_cell_indices: np.ndarray  # row indices directly into aligned_lib.matrix / aligned_lib.barcodes
    pure_raw_cell_indices: np.ndarray  # row indices into full raw library barcodes (length n_pure_cells)
    pure_barcodes: np.ndarray
    median_n_genes_pure: float
    median_pct_stress_pure: float
    scrublet_status: str


@dataclass
class M2GateResult:
    library_uid: str
    cohort_id: str
    donor_uid: str
    tissue_type: str
    lesion_uid: str
    gate_axis_cov: float
    n_raw_barcodes: int
    n_qc_pass: int
    final_cell_fates: np.ndarray  # length n_raw_barcodes; exact partition of ALL raw barcodes
    qc_pass_gate_df: pd.DataFrame  # per QC-passing cell scores, winner, margin, final fate
    bag_summaries: dict[str, LineageBagSummary]  # keyed by canonical lineage name
    lineage_measurable: dict[str, bool]
    veto_pair_counts: dict[str, int] = field(default_factory=dict)
    fate_counts: dict[str, int] = field(default_factory=dict)


def load_frozen_lineage_gate_config(
    path: str | Path = "configs/frozen_lineage_gate.yaml",
    *,
    stage: str = "M1_M2",
) -> dict[str, Any]:
    cfg_path = Path(path)
    with _guarded_open_file(cfg_path, mode="rb", stage=stage) as fh:
        return yaml.safe_load(fh.read().decode("utf-8"))


def load_gate_axis_genes(
    path: str | Path = "configs/gate_axis_g_gate.txt",
    *,
    stage: str = "M1_M2",
) -> list[str]:
    axis_path = Path(path)
    with _guarded_open_file(axis_path, mode="rb", stage=stage) as fh:
        raw_text = fh.read().decode("utf-8")
    genes = [
        line.strip()
        for line in raw_text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not genes:
        raise ValueError(f"Gate axis file {axis_path} contains zero genes")
    return list(dict.fromkeys(genes))


def compute_gate_normalized_matrix(
    aligned_lib: AlignedLibraryData,
    mask: LibraryMask,
    gate_axis_genes: Sequence[str],
    *,
    cell_indices: Optional[np.ndarray] = None,
    scale_factor: float = 10000.0,
) -> tuple[sp.csr_matrix, dict[str, int], set[str], float]:
    """Compute gate-dedicated `log1p_cp10k` strictly on `G_gate cap {g: m_g(b)=1}`.

    Works identically on `raw_counts` and `linear_cp10k` (`GSE164522` via expm1),
    because re-normalizing linear values to `scale_factor` over `G_gate_obs` cancels
    any prior library-wide scaling factor exactly.
    """
    unique_gate = list(dict.fromkeys(str(g) for g in gate_axis_genes))
    if not unique_gate:
        raise ValueError("gate_axis_genes must be non-empty")

    gate_measured_set = {g for g in unique_gate if mask.is_measured(g)}
    cov = float(len(gate_measured_set)) / float(len(unique_gate))

    lib_genes = aligned_lib.genes.astype(str)
    lib_gene_to_idx = {g: i for i, g in enumerate(lib_genes)}
    ordered_present_genes = [g for g in unique_gate if g in gate_measured_set and g in lib_gene_to_idx]
    col_idx = np.asarray([lib_gene_to_idx[g] for g in ordered_present_genes], dtype=np.int64)

    gene_to_local_idx = {g: i for i, g in enumerate(ordered_present_genes)}
    base_mat = aligned_lib.matrix if cell_indices is None else aligned_lib.matrix[cell_indices, :]
    if col_idx.size == 0 or base_mat.shape[0] == 0:
        empty = sp.csr_matrix((base_mat.shape[0], len(ordered_present_genes)), dtype=np.float64)
        return empty, gene_to_local_idx, gate_measured_set, cov

    sub = base_mat[:, col_idx].astype(np.float64, copy=True).tocsr()
    sub.eliminate_zeros()

    row_sums = np.asarray(sub.sum(axis=1), dtype=np.float64).ravel()
    inv_scale = np.zeros_like(row_sums)
    pos = row_sums > 0
    inv_scale[pos] = scale_factor / row_sums[pos]

    # Multiply each CSR row by inv_scale[row] and apply log1p to nonzero entries in-place
    row_nnz = np.diff(sub.indptr)
    if sub.nnz > 0:
        row_factors = np.repeat(inv_scale, row_nnz)
        sub.data *= row_factors
        np.log1p(sub.data, out=sub.data)

    return sub, gene_to_local_idx, gate_measured_set, cov


def _nanmax_pair(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Elementwise nanmax of two float64 arrays returning NaN iff both inputs are NaN."""
    a_nan = np.isnan(a)
    b_nan = np.isnan(b)
    out = np.full(a.shape, np.nan, dtype=np.float64)
    both_ok = (~a_nan) & (~b_nan)
    only_a = (~a_nan) & b_nan
    only_b = a_nan & (~b_nan)
    out[both_ok] = np.maximum(a[both_ok], b[both_ok])
    out[only_a] = a[only_a]
    out[only_b] = b[only_b]
    return out


def _build_empty_bag_summary(
    *,
    aligned_lib: AlignedLibraryData,
    qc_result: LibraryQCResult,
    lineage: str,
    gate_cov: float,
    bag_status: str,
) -> LineageBagSummary:
    return LineageBagSummary(
        library_uid=aligned_lib.library_uid,
        cohort_id=aligned_lib.cohort_id,
        donor_uid=aligned_lib.donor_uid,
        tissue_type=aligned_lib.tissue_type,
        lesion_uid=aligned_lib.lesion_uid,
        lineage=lineage,
        gate_axis_cov=gate_cov,
        n_raw_barcodes=qc_result.n_raw_barcodes,
        n_qc_pass=qc_result.n_qc_pass,
        n_cand_pool=0,
        n_pure_cells=0,
        n_ambig_cells=0,
        ambiguity_rate_u=float("nan"),
        bag_status=bag_status,
        is_eligible=False,
        pure_cell_indices=np.zeros(0, dtype=np.int64),
        pure_raw_cell_indices=np.zeros(0, dtype=np.int64),
        pure_barcodes=np.zeros(0, dtype=object),
        median_n_genes_pure=float("nan"),
        median_pct_stress_pure=float("nan"),
        scrublet_status=qc_result.scrublet_status,
    )


def run_m2_lineage_gate(
    aligned_lib: AlignedLibraryData,
    mask: LibraryMask,
    qc_result: LibraryQCResult,
    *,
    gate_axis_genes: Sequence[str],
    gate_cfg: Mapping[str, Any],
    matrix_is_qc_pass_subset: bool = False,
) -> M2GateResult:
    """Apply the frozen four-step three-valued M2 major-lineage gate to one library.

    If `matrix_is_qc_pass_subset=True`, `aligned_lib.matrix` and `aligned_lib.barcodes`
    contain only the `n_qc_pass` rows (as reloaded from compact M1 bundles), while
    `qc_result` carries full raw barcode metrics and fates for exact barcode conservation.
    """
    n_raw = int(qc_result.n_raw_barcodes)
    norm_cfg = gate_cfg["normalization"]
    min_cov = float(norm_cfg.get("min_gate_axis_coverage", 0.80))
    scale_factor = float(norm_cfg.get("scale_factor", 10000.0))

    canonical_map: Mapping[str, str] = gate_cfg["canonical_lineage_map"]
    tie_break_order: list[str] = list(gate_cfg["tie_break_order"])
    exclusion_set = set(gate_cfg["exclusion_classes"])
    target_short_set = set(gate_cfg["target_lineages"])

    steps_cfg = gate_cfg["steps"]
    low_sig_thr = float(steps_cfg["step1_low_signal"]["threshold"])
    veto_compartments: list[str] = list(steps_cfg["step2_doublet_veto"]["compartments"])
    veto_thr = float(steps_cfg["step2_doublet_veto"]["threshold"])
    veto_min_comp = int(steps_cfg["step2_doublet_veto"]["min_compartments_geq_threshold"])
    neu_rule_preds = list(steps_cfg["step3_exclusion_routing"]["additional_neu_rule"]["predicates"])
    min_margin = float(steps_cfg["step4_purity_margin"]["min_margin"])
    min_pure_cells = int(steps_cfg["step4_purity_margin"]["min_pure_bag_cells"])

    # Check whole-library gate-axis coverage abstention
    gate_measured_count = sum(1 for g in set(gate_axis_genes) if mask.is_measured(g))
    gate_cov = float(gate_measured_count) / float(len(set(gate_axis_genes)))

    if qc_result.library_status == LIB_STATUS_LOW_GATE_COV or gate_cov < min_cov:
        final_fates = np.full(n_raw, QC_FATE_LOW_GATE_COV, dtype=object)
        bags = {
            lin: _build_empty_bag_summary(
                aligned_lib=aligned_lib,
                qc_result=qc_result,
                lineage=lin,
                gate_cov=gate_cov,
                bag_status=BAG_STATUS_LOW_GATE_COV,
            )
            for lin in CANONICAL_LINEAGES
        }
        return M2GateResult(
            library_uid=aligned_lib.library_uid,
            cohort_id=aligned_lib.cohort_id,
            donor_uid=aligned_lib.donor_uid,
            tissue_type=aligned_lib.tissue_type,
            lesion_uid=aligned_lib.lesion_uid,
            gate_axis_cov=gate_cov,
            n_raw_barcodes=n_raw,
            n_qc_pass=0,
            final_cell_fates=final_fates,
            qc_pass_gate_df=pd.DataFrame(
                columns=[
                    "barcode",
                    "qc_pass_cell_idx",
                    "raw_cell_idx",
                    "S_T",
                    "S_NK",
                    "S_T_NK",
                    "S_TNK_veto",
                    "S_Mye",
                    "S_B",
                    "S_Mast",
                    "S_Neu",
                    "S_Neu_hla",
                    "S_Epi",
                    "S_StrEndo",
                    "winner_class",
                    "top_score",
                    "second_score",
                    "margin",
                    "final_fate",
                ]
            ),
            bag_summaries=bags,
            lineage_measurable={lin: False for lin in CANONICAL_LINEAGES},
            veto_pair_counts={},
            fate_counts={QC_FATE_LOW_GATE_COV: n_raw},
        )

    qc_pass_idx = np.flatnonzero(qc_result.qc_pass_mask)
    n_pass = int(qc_pass_idx.size)

    if matrix_is_qc_pass_subset:
        if aligned_lib.n_cells != n_pass:
            raise ValueError(
                f"matrix_is_qc_pass_subset=True but aligned_lib.n_cells ({aligned_lib.n_cells}) "
                f"!= n_qc_pass ({n_pass}) for {aligned_lib.library_uid}"
            )
        qc_pass_barcodes = aligned_lib.barcodes.astype(str)
        slice_idx = None
    else:
        if aligned_lib.n_cells != n_raw:
            raise ValueError(
                f"aligned_lib.n_cells ({aligned_lib.n_cells}) != qc_result.n_raw_barcodes ({n_raw}) "
                f"for {aligned_lib.library_uid}"
            )
        qc_pass_barcodes = aligned_lib.barcodes[qc_pass_idx].astype(str)
        slice_idx = qc_pass_idx

    # Compute gate-dedicated log1p_cp10k strictly over G_gate cap {m_g(b)=1}
    X_gate, gate_gene_to_idx, gate_measured_set, gate_cov = compute_gate_normalized_matrix(
        aligned_lib,
        mask,
        gate_axis_genes,
        cell_indices=slice_idx,
        scale_factor=scale_factor,
    )

    # Score all raw marker sets strictly within measured gate-axis genes
    marker_results: dict[str, MarkerScoreResult] = {}
    for ms_name, ms_spec in gate_cfg["marker_sets"].items():
        marker_results[ms_name] = score_marker_set(
            matrix=X_gate,
            gene_to_idx=gate_gene_to_idx,
            measured_genes=gate_measured_set,
            markers=ms_spec["markers"],
            name=ms_name,
            k_min=ms_spec.get("k_min"),
        )

    # Composite branches: S_T_NK = nanmax(S_T, S_NK) and S_TNK_veto = nanmax(S_T, S_NK_veto)
    branch_scores: dict[str, np.ndarray] = {}
    branch_measurable: dict[str, bool] = {}
    for ms_name, mres in marker_results.items():
        branch_scores[ms_name] = mres.scores
        branch_measurable[ms_name] = mres.measurable

    for comp_name, comp_spec in gate_cfg["composite_branches"].items():
        inp_a, inp_b = comp_spec["inputs"]
        branch_scores[comp_name] = _nanmax_pair(branch_scores[inp_a], branch_scores[inp_b])
        branch_measurable[comp_name] = bool(branch_measurable[inp_a] or branch_measurable[inp_b])

    lineage_measurable: dict[str, bool] = {
        canonical_map[short]: bool(branch_measurable[short]) for short in ("T_NK", "Mye", "B")
    }

    # Build 7-class matrix ordered strictly by tie_break_order:
    # ["Epi", "StrEndo", "Mast", "Neu", "T_NK", "Mye", "B"]
    # Because numpy argmax picks the FIRST index on ties, ordering rows by tie_break_order
    # implements the exact spec tie-break order deterministically!
    c7_stack = np.vstack([branch_scores[cls_name] for cls_name in tie_break_order])  # (7, n_pass)
    c7_obs_mask = np.asarray([branch_measurable[cls_name] for cls_name in tie_break_order], dtype=bool)
    n_obs_classes = int(np.sum(c7_obs_mask))

    gate_fates = np.empty(n_pass, dtype=object)
    winner_class = np.full(n_pass, "", dtype=object)
    top_score = np.full(n_pass, np.nan, dtype=np.float64)
    second_score = np.full(n_pass, np.nan, dtype=np.float64)
    margin_vals = np.full(n_pass, np.nan, dtype=np.float64)
    veto_pair_counts: dict[str, int] = {}

    if n_pass > 0:
        if n_obs_classes == 0:
            gate_fates[:] = GATE_FATE_UNMEASURABLE
        else:
            # Replace NaN with -inf ONLY for max/argmax over OBSERVED classes
            # (NEVER used in `< threshold` Kleene predicates!)
            c7_for_max = np.where(np.isnan(c7_stack), -np.inf, c7_stack)
            best_pos = np.argmax(c7_for_max, axis=0)
            best_vals = c7_for_max[best_pos, np.arange(n_pass)]
            top_score = best_vals.copy()

            # Compute second-best among remaining observed classes (0.0 if only 1 class is observed)
            if n_obs_classes >= 2:
                masked_for_second = c7_for_max.copy()
                masked_for_second[best_pos, np.arange(n_pass)] = -np.inf
                sec_vals = np.max(masked_for_second, axis=0)
                sec_vals = np.where(np.isneginf(sec_vals), 0.0, sec_vals)
            else:
                sec_vals = np.zeros(n_pass, dtype=np.float64)
            second_score = sec_vals
            margin_vals = best_vals - sec_vals

            # Step 1: low_signal_unassigned (< 0.50)
            is_low_sig = best_vals < low_sig_thr

            # Step 2: all-pair doublet veto on 5 major compartments (using Kleene Geq >= 1.00)
            veto_flags = np.vstack(
                [
                    kleene_geq(
                        branch_scores[comp],
                        veto_thr,
                        measurable=branch_measurable[comp],
                    )
                    == int(KleeneTruth.TRUE)
                    for comp in veto_compartments
                ]
            )  # (5, n_pass)
            n_veto_hi = np.sum(veto_flags, axis=0)
            is_doublet_veto = (~is_low_sig) & (n_veto_hi >= veto_min_comp)

            # Record diagnostic breakdown of doublet veto pairs
            for idx_a in range(len(veto_compartments)):
                for idx_b in range(idx_a + 1, len(veto_compartments)):
                    pair_key = f"{veto_compartments[idx_a]}__{veto_compartments[idx_b]}"
                    pair_n = int(
                        np.sum(is_doublet_veto & veto_flags[idx_a] & veto_flags[idx_b])
                    )
                    veto_pair_counts[pair_key] = pair_n

            # Step 3: extra 3-valued neutrophil exclusion rule
            # kleene_and(Geq(Neu, 1.00), Lt(Neu_hla_exclusion, 0.50)) == TRUE
            # When Neu_hla_exclusion ({HLA-DRA, CD74}) has <2 measured genes, Lt -> UNKNOWN,
            # so kleene_all_vec returns UNKNOWN (or FALSE) and NEVER triggers!
            neu_pred_vecs = [evaluate_predicate_spec(p, marker_results) for p in neu_rule_preds]
            neu_extra_truth = kleene_all_vec(neu_pred_vecs, n_cells=n_pass)
            neu_extra_triggers = neu_extra_truth == int(KleeneTruth.TRUE)

            # Route every QC-passing cell through exact 4-step cascade
            excl_fate_map = {
                "Epi": GATE_FATE_EXCL_EPI,
                "StrEndo": GATE_FATE_EXCL_STRENDO,
                "Mast": GATE_FATE_EXCL_MAST,
                "Neu": GATE_FATE_EXCL_NEU,
            }

            for i in range(n_pass):
                cls_win = tie_break_order[int(best_pos[i])]
                winner_class[i] = cls_win
                if is_low_sig[i]:
                    gate_fates[i] = GATE_FATE_LOW_SIGNAL
                elif is_doublet_veto[i]:
                    gate_fates[i] = GATE_FATE_DOUBLET_VETO
                elif cls_win in exclusion_set:
                    gate_fates[i] = excl_fate_map[cls_win]
                elif neu_extra_triggers[i]:
                    gate_fates[i] = GATE_FATE_EXCL_NEU_HLA
                else:
                    assert cls_win in target_short_set
                    canon = canonical_map[cls_win]
                    if margin_vals[i] >= min_margin:
                        gate_fates[i] = f"pure_{canon}"
                    else:
                        gate_fates[i] = f"ambiguous_{canon}"

    # Merge QC fates + M2 gate fates into one complete mutually exclusive array over ALL raw barcodes
    final_cell_fates = qc_result.qc_fates.copy()
    final_cell_fates[qc_pass_idx] = gate_fates

    # Build per-QC-pass diagnostic table (includes both qc_pass_cell_idx and raw_cell_idx)
    qc_pass_df_data: dict[str, Any] = {
        "barcode": qc_pass_barcodes,
        "qc_pass_cell_idx": np.arange(n_pass, dtype=np.int64),
        "raw_cell_idx": qc_pass_idx.astype(np.int64),
        "S_T": branch_scores["T"],
        "S_NK": branch_scores["NK"],
        "S_T_NK": branch_scores["T_NK"],
        "S_TNK_veto": branch_scores["TNK_veto"],
        "S_Mye": branch_scores["Mye"],
        "S_B": branch_scores["B"],
        "S_Mast": branch_scores["Mast"],
        "S_Neu": branch_scores["Neu"],
        "S_Neu_hla": branch_scores["Neu_hla_exclusion"],
        "S_Epi": branch_scores["Epi"],
        "S_StrEndo": branch_scores["StrEndo"],
        "winner_class": winner_class,
        "top_score": top_score,
        "second_score": second_score,
        "margin": margin_vals,
        "final_fate": gate_fates,
    }
    qc_pass_gate_df = pd.DataFrame(qc_pass_df_data)

    # Summarize all 3 canonical target lineages
    n_genes_all = qc_result.cell_metrics["n_genes_nuclear"].to_numpy(dtype=np.float64)
    pct_stress_all = qc_result.cell_metrics["pct_stress"].to_numpy(dtype=np.float64)
    bag_summaries: dict[str, LineageBagSummary] = {}

    for short_lin, canon_lin in (("T_NK", "T_NK"), ("Mye", "Myeloid"), ("B", "B_Plasma")):
        if not lineage_measurable[canon_lin]:
            bag_summaries[canon_lin] = _build_empty_bag_summary(
                aligned_lib=aligned_lib,
                qc_result=qc_result,
                lineage=canon_lin,
                gate_cov=gate_cov,
                bag_status=BAG_STATUS_GATE_UNMEASURABLE,
            )
            continue

        pure_label = f"pure_{canon_lin}"
        ambig_label = f"ambiguous_{canon_lin}"
        pure_local = np.flatnonzero(gate_fates == pure_label)
        ambig_local = np.flatnonzero(gate_fates == ambig_label)
        n_pure = int(pure_local.size)
        n_ambig = int(ambig_local.size)
        n_cand = n_pure + n_ambig

        # Empty candidate pool -> u = NaN and triggers ABSTAIN_LOW_CELL_COUNT
        u_val = float("nan") if n_cand == 0 else float(n_ambig) / float(n_cand)
        is_elig = n_pure >= min_pure_cells
        bag_status = BAG_STATUS_ELIGIBLE if is_elig else BAG_STATUS_LOW_CELL_COUNT
        pure_raw_idx = qc_pass_idx[pure_local]
        pure_matrix_idx = pure_local.astype(np.int64) if matrix_is_qc_pass_subset else pure_raw_idx.astype(np.int64)
        pure_bcs = qc_pass_barcodes[pure_local]
        assert np.array_equal(aligned_lib.barcodes[pure_matrix_idx].astype(str), pure_bcs), (
            f"pure_cell_indices barcode mismatch in {aligned_lib.library_uid} ({canon_lin})"
        )
        med_ng = float(np.median(n_genes_all[pure_raw_idx])) if n_pure > 0 else float("nan")
        med_st = float(np.median(pct_stress_all[pure_raw_idx])) if n_pure > 0 else float("nan")

        bag_summaries[canon_lin] = LineageBagSummary(
            library_uid=aligned_lib.library_uid,
            cohort_id=aligned_lib.cohort_id,
            donor_uid=aligned_lib.donor_uid,
            tissue_type=aligned_lib.tissue_type,
            lesion_uid=aligned_lib.lesion_uid,
            lineage=canon_lin,
            gate_axis_cov=gate_cov,
            n_raw_barcodes=n_raw,
            n_qc_pass=n_pass,
            n_cand_pool=n_cand,
            n_pure_cells=n_pure,
            n_ambig_cells=n_ambig,
            ambiguity_rate_u=u_val,
            bag_status=bag_status,
            is_eligible=is_elig,
            pure_cell_indices=pure_matrix_idx,
            pure_raw_cell_indices=pure_raw_idx.astype(np.int64),
            pure_barcodes=pure_bcs,
            median_n_genes_pure=med_ng,
            median_pct_stress_pure=med_st,
            scrublet_status=qc_result.scrublet_status,
        )

    # Exact barcode conservation check over ALL raw barcodes
    unique_fates, counts = np.unique(final_cell_fates.astype(str), return_counts=True)
    fate_counts = {str(k): int(v) for k, v in zip(unique_fates, counts)}
    assert QC_FATE_PASS not in fate_counts, "Unrouted qc_pass cells remain after M2 gate!"
    assert sum(fate_counts.values()) == n_raw, (
        f"M2 barcode conservation violated for {aligned_lib.library_uid}: "
        f"sum(fates)={sum(fate_counts.values())} != n_raw={n_raw}"
    )

    return M2GateResult(
        library_uid=aligned_lib.library_uid,
        cohort_id=aligned_lib.cohort_id,
        donor_uid=aligned_lib.donor_uid,
        tissue_type=aligned_lib.tissue_type,
        lesion_uid=aligned_lib.lesion_uid,
        gate_axis_cov=gate_cov,
        n_raw_barcodes=n_raw,
        n_qc_pass=n_pass,
        final_cell_fates=final_cell_fates,
        qc_pass_gate_df=qc_pass_gate_df,
        bag_summaries=bag_summaries,
        lineage_measurable=lineage_measurable,
        veto_pair_counts=veto_pair_counts,
        fate_counts=fate_counts,
    )

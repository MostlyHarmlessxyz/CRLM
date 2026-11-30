"""Test 5 (M1-M2): Kleene three-valued logic, M2 four-step lineage gate, and M3 subpop negative-marker missingness.

Covers V2.7 Master Spec Test 5 (`test_m2_and_subpop_three_valued_gate_logic`) & Part 02 §3:
1. Strong Kleene truth tables (`TRUE / FALSE / UNKNOWN`): `NaN` / unmeasurable markers ALWAYS
   evaluate `< thr` and `>= thr` to `UNKNOWN` (NEVER `TRUE`), `TRUE AND UNKNOWN = UNKNOWN`,
   `FALSE AND UNKNOWN = FALSE`.
2. Missing matrix columns (`g in measured_genes` but `g not in gene_to_idx`) MUST NOT synthesize
   `0.0` to falsely satisfy negative `< threshold` predicates (e.g., `NK_CD3neg`).
3. M2 four-step gate on frozen `configs/frozen_lineage_gate.yaml`:
   - Pure NK cell (`S_T == 0` or `S_T == NaN`, high `S_NK`) enters `pure_T_NK` via independent NK branch.
   - All-pair doublet veto catches `NK-B`, `NK-Mye`, `T-B`, `Mye-Epi`, etc. (`doublet_veto`).
   - Step 3 extra Neutrophil rule `Geq(Neu, 1.00) AND Lt({HLA-DRA, CD74}, 0.50)` fires when both
     `HLA-DRA` and `CD74` are measured & low, but returns `UNKNOWN` and does NOT fire when `CD74`
     is unmeasured (`|M_obs| = 1 < 2`).
   - Exact tie-break priority `Epi > StrEndo > Mast > Neu > T_NK > Mye > B`.
   - Margin `< 0.25` routes to `ambiguous_<lineage>`; empty candidate pool sets `u = NaN` and
     triggers `ABSTAIN_LOW_CELL_COUNT`; unmeasurable target lineage triggers `ABSTAIN_GATE_UNMEASURABLE`;
     `< 80%` gate-axis coverage triggers `ABSTAIN_GATE_AXIS_LOW_COV`.
   - `matrix_is_qc_pass_subset=True` returns compact QC-pass matrix row indices in `pure_cell_indices`
     (strictly matching `aligned_subset.barcodes[bs.pure_cell_indices] == bs.pure_barcodes`) and
     raw row indices in `pure_raw_cell_indices`.
   - Exact barcode conservation `sum(fates) == n_raw_barcodes`.
4. M3 subpopulation negative-marker missingness on frozen `configs/frozen_subpop_gates.yaml`:
   - Mandatory Case A (`NK_CD3neg`): NK markers `{KLRD1, KLRF1, NCAM1, GNLY}` all measured & high,
     but exclusion markers `{CD3D, CD3E, TRAC}` have 0 or 1 gene measured -> `Lt` returns `UNKNOWN`,
     `NK_CD3neg` marked `SUBPOP_UNMEASURABLE` with 0 assigned cells (NEVER misclassified negative!).
   - Mandatory Case B (`CD4_Conv`): `{CD4, CD40LG, IL7R}` and `T_pan` all measured & high,
     but exclusion markers `{FOXP3, IL2RA}` (or `{CD8A, CD8B}`) have `< 2` genes measured -> `Lt`
     returns `UNKNOWN`, `CD4_Conv` marked `SUBPOP_UNMEASURABLE` with 0 assigned cells!
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.sparse as sp
import yaml

from crlm_v2.io.hgnc_aligner import AlignedLibraryData
from crlm_v2.io.library_mask import LibraryMask, compute_library_mask
from crlm_v2.qc.kleene_predicates import (
    SUBPOP_MEASURABLE,
    SUBPOP_UNMEASURABLE,
    KleeneTruth,
    evaluate_subpop_gates_kleene,
    kleene_and,
    kleene_and_vec,
    kleene_geq,
    kleene_lt,
    kleene_not,
    kleene_or,
    score_marker_set,
)
from crlm_v2.qc.library_qc import LibraryQCConfig, run_library_qc
from crlm_v2.qc.lineage_gate_m2 import (
    BAG_STATUS_ELIGIBLE,
    BAG_STATUS_GATE_UNMEASURABLE,
    BAG_STATUS_LOW_CELL_COUNT,
    BAG_STATUS_LOW_GATE_COV,
    GATE_FATE_DOUBLET_VETO,
    GATE_FATE_EXCL_EPI,
    GATE_FATE_EXCL_NEU_HLA,
    GATE_FATE_LOW_SIGNAL,
    load_frozen_lineage_gate_config,
    run_m2_lineage_gate,
)


def _all_m2_markers(gate_cfg: dict) -> list[str]:
    return sorted({g for ms in gate_cfg["marker_sets"].values() for g in ms["markers"]})


def _make_aligned_lib(
    genes: list[str],
    dense_counts: np.ndarray,
    *,
    library_uid: str = "SYNTH::LIB1",
    has_raw_features: bool = True,
) -> AlignedLibraryData:
    sorted_idx = np.argsort(genes)
    sorted_genes = np.asarray([genes[i] for i in sorted_idx], dtype=object)
    mat = sp.csr_matrix(dense_counts[:, sorted_idx].astype(np.int32))
    barcodes = np.asarray([f"CELL_{i:03d}" for i in range(dense_counts.shape[0])], dtype=object)
    return AlignedLibraryData(
        cohort_id="SYNTH",
        donor_uid="SYNTH::D1",
        tissue_type="PT",
        lesion_uid="SYNTH::D1::PT::L1",
        library_uid=library_uid,
        barcodes=barcodes,
        genes=sorted_genes,
        matrix=mat,
        value_scale="raw_counts",
        has_raw_library_features=has_raw_features,
        source_format="10x_mtx",
    )


def test_kleene_truth_tables_and_nan_never_satisfies_lt() -> None:
    """Verify exact strong Kleene K3 tables, NaN -> UNKNOWN, and missing matrix column protection."""
    T, F, U = KleeneTruth.TRUE, KleeneTruth.FALSE, KleeneTruth.UNKNOWN

    assert kleene_and(T, T) == T
    assert kleene_and(T, F) == F and kleene_and(F, T) == F
    assert kleene_and(F, F) == F
    assert kleene_and(T, U) == U and kleene_and(U, T) == U
    assert kleene_and(F, U) == F and kleene_and(U, F) == F
    assert kleene_and(U, U) == U

    assert kleene_or(T, U) == T and kleene_or(U, T) == T
    assert kleene_or(F, U) == U and kleene_or(U, F) == U
    assert kleene_or(F, F) == F and kleene_or(U, U) == U
    assert kleene_not(T) == F and kleene_not(F) == T and kleene_not(U) == U

    nan_scores = np.array([np.nan, 0.10, 0.80], dtype=np.float64)
    lt_res = kleene_lt(nan_scores, 0.25)
    geq_res = kleene_geq(nan_scores, 0.50)
    assert lt_res.tolist() == [int(U), int(T), int(F)]
    assert geq_res.tolist() == [int(U), int(F), int(T)]
    conj = kleene_and_vec(np.array([int(T), int(T), int(F)], dtype=np.int8), lt_res)
    assert conj.tolist() == [int(U), int(T), int(F)]

    # Marker set with |M_obs| < min(2, |M|) returns measurable=False and all-NaN
    x = np.array([[5.0, 5.0], [0.0, 0.0]], dtype=np.float64)
    res_1_of_3 = score_marker_set(
        x,
        {"CD3D": 0, "CD3E": 1},
        measured_genes={"CD3D"},
        markers=["CD3D", "CD3E", "TRAC"],
        name="CD3_core",
    )
    assert res_1_of_3.measurable is False
    assert np.all(np.isnan(res_1_of_3.scores))
    assert kleene_lt(res_1_of_3.scores, 0.25, measurable=res_1_of_3.measurable).tolist() == [int(U), int(U)]

    # Regression (P1 #7): markers in measured_genes mask BUT absent from matrix gene_to_idx MUST NOT
    # synthesize 0.0 scores and falsely pass `< 0.25`!
    res_absent_cols = score_marker_set(
        x,
        {"KLRD1": 0, "KLRF1": 1},  # CD3D/CD3E/TRAC missing from matrix columns!
        measured_genes={"KLRD1", "KLRF1", "CD3D", "CD3E", "TRAC"},
        markers=["CD3D", "CD3E", "TRAC"],
        name="CD3_core",
    )
    assert res_absent_cols.measurable is False
    assert np.all(np.isnan(res_absent_cols.scores))
    assert kleene_lt(res_absent_cols.scores, 0.25, measurable=res_absent_cols.measurable).tolist() == [int(U), int(U)]


def test_m2_and_subpop_three_valued_gate_logic(repo_root: Path) -> None:
    """End-to-end verification of frozen M2 four-step gate, subset indexing, and M3 negative-marker missingness."""
    gate_cfg = load_frozen_lineage_gate_config(repo_root / "configs" / "frozen_lineage_gate.yaml")
    with open(repo_root / "configs" / "frozen_subpop_gates.yaml", "r", encoding="utf-8") as fh:
        subpop_cfg = yaml.safe_load(fh)

    m2_markers = _all_m2_markers(gate_cfg)
    bg_genes = [f"BG_{i:03d}" for i in range(1, 270)]
    all_genes = sorted(set(m2_markers + bg_genes))
    g2i = {g: i for i, g in enumerate(all_genes)}

    # 65 raw cells:
    # - Cells 0..2: 3 low-gene QC-fail cells (only 10 genes -> fail n_genes_nuclear >= 250, so QC-pass
    #   indices shift by 3 relative to raw indices — directly testing matrix_is_qc_pass_subset=True!)
    # - Cells 3..54: 52 pure NK cells (CD3/T markers = 0, high NK markers -> independent NK entry branch!)
    # - Cell 55: NK-B doublet -> Step 2 doublet_veto
    # - Cell 56: NK-Mye doublet -> Step 2 doublet_veto
    # - Cell 57: low-signal cell -> Step 1 low_signal_unassigned
    # - Cell 58: exact Epi vs Mye tie -> Step 3 tie-break Epi > Mye -> excluded_epi
    # - Cell 59: Neu-HLA-low cell -> Step 3 excluded_neu_hla_low (but pure_Myeloid when CD74 unmeasured!)
    # - Cell 60: ambiguous Myeloid -> margin < 0.25 -> ambiguous_Myeloid
    # - Cells 61..64: 4 pure Myeloid cells (< 50 -> ABSTAIN_LOW_CELL_COUNT, u = 1/5 = 0.20)
    # - 0 B_Plasma candidate cells -> empty pool u = NaN and ABSTAIN_LOW_CELL_COUNT
    n_raw = 65
    offset = 3
    counts = np.zeros((n_raw, len(all_genes)), dtype=np.int32)
    # First 3 cells fail n_genes_nuclear >= 250 (only 10 bg genes)
    for c in range(offset):
        for g in bg_genes[:10]:
            counts[c, g2i[g]] = 1
    # Remaining 62 cells pass n_genes_nuclear >= 250
    for c in range(offset, n_raw):
        for g in bg_genes[:260]:
            counts[c, g2i[g]] = 1

    nk_markers = gate_cfg["marker_sets"]["NK"]["markers"]
    nk_veto_markers = gate_cfg["marker_sets"]["NK_veto"]["markers"]
    b_markers = gate_cfg["marker_sets"]["B"]["markers"]
    mye_markers = gate_cfg["marker_sets"]["Mye"]["markers"]
    epi_markers = gate_cfg["marker_sets"]["Epi"]["markers"]
    neu_markers = gate_cfg["marker_sets"]["Neu"]["markers"]
    t_markers = gate_cfg["marker_sets"]["T"]["markers"]

    for c in range(offset, offset + 52):
        for g in nk_markers:
            counts[c, g2i[g]] = 15

    for g in nk_veto_markers + b_markers:
        counts[offset + 52, g2i[g]] = 15

    for g in nk_veto_markers + mye_markers:
        counts[offset + 53, g2i[g]] = 15

    # offset + 54: low-signal (0 markers)

    # offset + 55: exact Epi == Mye tie (< 1.00 so no doublet veto)
    for g in bg_genes[:260]:
        counts[offset + 55, g2i[g]] = 30
    for g in epi_markers + mye_markers:
        counts[offset + 55, g2i[g]] = 1

    # offset + 56: Neu-HLA-low (S_Mye > S_Neu >= 1.00 with margin >= 0.25, HLA-DRA = CD74 = 0)
    for g in mye_markers:
        if g != "HLA-DRA":
            counts[offset + 56, g2i[g]] = 60
    for g in neu_markers:
        counts[offset + 56, g2i[g]] = 3

    # offset + 57: ambiguous Myeloid (margin < 0.25, both < 1.00)
    for g in bg_genes[:260]:
        counts[offset + 57, g2i[g]] = 30
    for g in mye_markers:
        counts[offset + 57, g2i[g]] = 1
    for g in t_markers[:4]:
        counts[offset + 57, g2i[g]] = 1

    # offset + 58..61: 4 pure Myeloid cells
    for c in range(offset + 58, offset + 62):
        for g in mye_markers:
            counts[c, g2i[g]] = 15

    aligned = _make_aligned_lib(all_genes, counts)
    mask = compute_library_mask(aligned)
    qc_cfg = LibraryQCConfig(
        min_gate_axis_coverage=0.80,
        min_genes_nuclear=250,
        within_library_mad_max=100.0,
        stress_pct_floor=99.0,
        stress_pct_hard_max=99.0,
        apply_mt_filter=False,
        scrublet_enabled=False,
    )
    qc_res = run_library_qc(aligned, mask, gate_axis_genes=all_genes, config=qc_cfg)
    assert qc_res.n_raw_barcodes == n_raw
    assert qc_res.n_qc_pass == n_raw - offset

    m2 = run_m2_lineage_gate(aligned, mask, qc_res, gate_axis_genes=all_genes, gate_cfg=gate_cfg)
    assert sum(m2.fate_counts.values()) == n_raw

    # Check every synthetic cell's exact fate
    assert all(f == "qc_low_genes" for f in m2.final_cell_fates[:offset])
    assert all(f == "pure_T_NK" for f in m2.final_cell_fates[offset : offset + 52])
    assert m2.final_cell_fates[offset + 52] == GATE_FATE_DOUBLET_VETO
    assert m2.final_cell_fates[offset + 53] == GATE_FATE_DOUBLET_VETO
    assert m2.final_cell_fates[offset + 54] == GATE_FATE_LOW_SIGNAL
    assert m2.final_cell_fates[offset + 55] == GATE_FATE_EXCL_EPI
    assert m2.final_cell_fates[offset + 56] == GATE_FATE_EXCL_NEU_HLA
    assert m2.final_cell_fates[offset + 57] == "ambiguous_Myeloid"
    assert all(f == "pure_Myeloid" for f in m2.final_cell_fates[offset + 58 : offset + 62])

    # Check bag summaries including empty candidate pool u = NaN
    assert m2.bag_summaries["T_NK"].bag_status == BAG_STATUS_ELIGIBLE
    assert m2.bag_summaries["T_NK"].n_pure_cells == 52
    assert m2.bag_summaries["T_NK"].ambiguity_rate_u == 0.0
    assert np.array_equal(
        aligned.barcodes[m2.bag_summaries["T_NK"].pure_cell_indices].astype(str),
        m2.bag_summaries["T_NK"].pure_barcodes,
    )

    assert m2.bag_summaries["Myeloid"].bag_status == BAG_STATUS_LOW_CELL_COUNT
    assert m2.bag_summaries["Myeloid"].n_pure_cells == 4
    assert m2.bag_summaries["Myeloid"].n_ambig_cells == 1
    assert np.isclose(m2.bag_summaries["Myeloid"].ambiguity_rate_u, 0.20)

    assert m2.bag_summaries["B_Plasma"].n_cand_pool == 0
    assert np.isnan(m2.bag_summaries["B_Plasma"].ambiguity_rate_u)
    assert m2.bag_summaries["B_Plasma"].bag_status == BAG_STATUS_LOW_CELL_COUNT

    # Regression (P1 #4): matrix_is_qc_pass_subset=True MUST index compact QC-pass matrix accurately!
    qc_pass_idx = np.flatnonzero(qc_res.qc_pass_mask)
    aligned_subset = AlignedLibraryData(
        cohort_id=aligned.cohort_id,
        donor_uid=aligned.donor_uid,
        tissue_type=aligned.tissue_type,
        lesion_uid=aligned.lesion_uid,
        library_uid=aligned.library_uid,
        barcodes=aligned.barcodes[qc_pass_idx].copy(),
        genes=aligned.genes.copy(),
        matrix=aligned.matrix[qc_pass_idx, :].tocsr(),
        value_scale=aligned.value_scale,
        has_raw_library_features=aligned.has_raw_library_features,
        source_format=aligned.source_format,
    )
    m2_sub = run_m2_lineage_gate(
        aligned_subset,
        mask,
        qc_res,
        gate_axis_genes=all_genes,
        gate_cfg=gate_cfg,
        matrix_is_qc_pass_subset=True,
    )
    assert np.array_equal(m2_sub.final_cell_fates, m2.final_cell_fates)
    for lin in ("T_NK", "Myeloid", "B_Plasma"):
        bs_sub = m2_sub.bag_summaries[lin]
        bs_full = m2.bag_summaries[lin]
        assert np.array_equal(bs_sub.pure_barcodes, bs_full.pure_barcodes)
        assert np.array_equal(bs_sub.pure_raw_cell_indices, bs_full.pure_raw_cell_indices)
        if bs_sub.n_pure_cells > 0:
            assert int(bs_sub.pure_cell_indices.max()) < aligned_subset.n_cells
            assert np.array_equal(
                aligned_subset.barcodes[bs_sub.pure_cell_indices].astype(str),
                bs_sub.pure_barcodes,
            )
            # Compact matrix row index differs from raw index by offset (=3)
            assert np.array_equal(bs_sub.pure_cell_indices + offset, bs_sub.pure_raw_cell_indices)

    # Verify Step 3 Neu-HLA-low rule does NOT fire when CD74 is UNMEASURED
    mask_no_cd74 = LibraryMask(
        library_uid=mask.library_uid,
        mask_mode=mask.mask_mode,
        measured_genes=mask.measured_genes - {"CD74"},
        unknown_zero_genes=frozenset({"CD74"}),
        n_header_genes=mask.n_header_genes,
        n_measured_genes=mask.n_measured_genes - 1,
        n_unknown_zero_masked=1,
        mask_sha256="test_no_cd74",
    )
    m2_no_cd74 = run_m2_lineage_gate(aligned, mask_no_cd74, qc_res, gate_axis_genes=all_genes, gate_cfg=gate_cfg)
    assert m2_no_cd74.final_cell_fates[offset + 56] == "pure_Myeloid"

    # Verify independent NK entry works when ALL T markers are unmeasured
    mask_no_T = LibraryMask(
        library_uid=mask.library_uid,
        mask_mode=mask.mask_mode,
        measured_genes=mask.measured_genes - set(t_markers),
        unknown_zero_genes=frozenset(t_markers),
        n_header_genes=mask.n_header_genes,
        n_measured_genes=mask.n_measured_genes - len(t_markers),
        n_unknown_zero_masked=len(t_markers),
        mask_sha256="test_no_T",
    )
    m2_no_T = run_m2_lineage_gate(aligned, mask_no_T, qc_res, gate_axis_genes=all_genes, gate_cfg=gate_cfg)
    assert all(f == "pure_T_NK" for f in m2_no_T.final_cell_fates[offset : offset + 52])

    # Verify unmeasurable target lineage -> ABSTAIN_GATE_UNMEASURABLE
    mask_no_B = LibraryMask(
        library_uid=mask.library_uid,
        mask_mode=mask.mask_mode,
        measured_genes=mask.measured_genes - set(b_markers[1:]),
        unknown_zero_genes=frozenset(b_markers[1:]),
        n_header_genes=mask.n_header_genes,
        n_measured_genes=mask.n_measured_genes - (len(b_markers) - 1),
        n_unknown_zero_masked=len(b_markers) - 1,
        mask_sha256="test_no_B",
    )
    m2_no_B = run_m2_lineage_gate(aligned, mask_no_B, qc_res, gate_axis_genes=all_genes, gate_cfg=gate_cfg)
    assert m2_no_B.bag_summaries["B_Plasma"].bag_status == BAG_STATUS_GATE_UNMEASURABLE
    assert np.isnan(m2_no_B.bag_summaries["B_Plasma"].ambiguity_rate_u)

    # Verify low gate-axis coverage (< 0.80) -> ABSTAIN_GATE_AXIS_LOW_COV + canonical empty gate_df schema
    extended_axis = all_genes + [f"UNMEASURED_AXIS_{i:03d}" for i in range(200)]
    qc_low_cov = run_library_qc(aligned, mask, gate_axis_genes=extended_axis, config=qc_cfg)
    m2_low_cov = run_m2_lineage_gate(aligned, mask, qc_low_cov, gate_axis_genes=extended_axis, gate_cfg=gate_cfg)
    assert qc_low_cov.library_status == BAG_STATUS_LOW_GATE_COV
    assert "barcode" in m2_low_cov.qc_pass_gate_df.columns and "qc_pass_cell_idx" in m2_low_cov.qc_pass_gate_df.columns
    for lin in ("T_NK", "Myeloid", "B_Plasma"):
        assert m2_low_cov.bag_summaries[lin].bag_status == BAG_STATUS_LOW_GATE_COV

    # Regression (Round-2 P1): 0 QC-pass survivors in a fully measured library MUST preserve
    # marker measurability and emit ABSTAIN_LOW_CELL_COUNT (u=NaN), NEVER ABSTAIN_GATE_UNMEASURABLE,
    # in BOTH full-matrix and compact QC-pass subset modes!
    counts_all_fail = np.zeros((2, len(all_genes)), dtype=np.int32)
    counts_all_fail[:, :5] = 1  # only 5 expressed genes -> both fail min_genes_nuclear >= 250
    al_zero_pass = _make_aligned_lib(all_genes, counts_all_fail, library_uid="SYNTH::ALL_QC_FAIL")
    mk_zero_pass = compute_library_mask(al_zero_pass)
    qc_zero_pass = run_library_qc(al_zero_pass, mk_zero_pass, gate_axis_genes=all_genes, config=qc_cfg)
    assert qc_zero_pass.n_qc_pass == 0
    m2_zp_full = run_m2_lineage_gate(
        al_zero_pass, mk_zero_pass, qc_zero_pass, gate_axis_genes=all_genes, gate_cfg=gate_cfg
    )
    al_zero_sub = AlignedLibraryData(
        cohort_id=al_zero_pass.cohort_id,
        donor_uid=al_zero_pass.donor_uid,
        tissue_type=al_zero_pass.tissue_type,
        lesion_uid=al_zero_pass.lesion_uid,
        library_uid=al_zero_pass.library_uid,
        barcodes=np.zeros(0, dtype=object),
        genes=al_zero_pass.genes.copy(),
        matrix=sp.csr_matrix((0, len(all_genes)), dtype=np.int32),
        value_scale="raw_counts",
        has_raw_library_features=True,
        source_format="10x_mtx",
    )
    m2_zp_sub = run_m2_lineage_gate(
        al_zero_sub,
        mk_zero_pass,
        qc_zero_pass,
        gate_axis_genes=all_genes,
        gate_cfg=gate_cfg,
        matrix_is_qc_pass_subset=True,
    )
    for m2_zp in (m2_zp_full, m2_zp_sub):
        assert sum(m2_zp.fate_counts.values()) == 2
        for lin in ("T_NK", "Myeloid", "B_Plasma"):
            assert m2_zp.lineage_measurable[lin] is True
            bs = m2_zp.bag_summaries[lin]
            assert bs.bag_status == BAG_STATUS_LOW_CELL_COUNT
            assert np.isnan(bs.ambiguity_rate_u)
            assert bs.n_cand_pool == 0 and bs.n_pure_cells == 0

    # =========================================================================
    # M3 SUBPOPULATION THREE-VALUED NEGATIVE-MARKER MISSINGNESS TESTS (Part 03 §2)
    # =========================================================================
    tnk_genes = sorted(
        {g for ms in subpop_cfg["lineages"]["T_NK"]["marker_sets"].values() for g in ms["markers"]}
    )
    tnk_g2i = {g: i for i, g in enumerate(tnk_genes)}
    X_tnk = np.zeros((4, len(tnk_genes)), dtype=np.float64)
    for g in ["KLRD1", "KLRF1", "NCAM1", "GNLY"]:
        X_tnk[0, tnk_g2i[g]] = 2.5
    for g in ["CD3D", "CD3E", "CD3G", "TRAC", "CD2"]:
        X_tnk[1, tnk_g2i[g]] = 2.0
        X_tnk[2, tnk_g2i[g]] = 2.0
        X_tnk[3, tnk_g2i[g]] = 2.0
    for g in ["CD4", "CD40LG", "IL7R"]:
        X_tnk[1, tnk_g2i[g]] = 2.5
        X_tnk[3, tnk_g2i[g]] = 0.4
    for g in ["CD8A", "CD8B"]:
        X_tnk[2, tnk_g2i[g]] = 2.5
    for g in ["FOXP3", "IL2RA", "CTLA4"]:
        X_tnk[3, tnk_g2i[g]] = 2.5

    sp_full = evaluate_subpop_gates_kleene(X_tnk, tnk_g2i, set(tnk_genes), "T_NK", subpop_cfg)
    for sp_name in ("All_T_NK", "CD8_T", "CD4_Conv", "Treg_FOXP3", "NK_CD3neg"):
        assert sp_full.subpop_status[sp_name] == SUBPOP_MEASURABLE
    assert sp_full.disjoint_labels.tolist() == ["NK_CD3neg", "CD4_Conv", "CD8_T", "Treg_FOXP3"]

    # Mandatory Case A: NK_CD3neg with unmeasured CD3 exclusion markers (0 or 1 measured)
    for drop_cd3 in ({"CD3D", "CD3E", "TRAC"}, {"CD3E", "TRAC"}):
        meas_A = set(tnk_genes) - drop_cd3
        res_A = evaluate_subpop_gates_kleene(X_tnk, tnk_g2i, meas_A, "T_NK", subpop_cfg)
        assert res_A.marker_results["NK_core"].measurable is True
        assert res_A.marker_results["CD3_core"].measurable is False
        assert np.all(res_A.precondition_truth["NK_CD3neg"] == int(KleeneTruth.UNKNOWN))
        assert res_A.subpop_status["NK_CD3neg"] == SUBPOP_UNMEASURABLE
        assert int(res_A.subpop_masks["NK_CD3neg"].sum()) == 0

    # Regression (P1 #7): CD3 markers in measured_genes mask BUT absent from X_tnk matrix columns -> SUBPOP_UNMEASURABLE!
    no_cd3_cols = [g for g in tnk_genes if g not in {"CD3D", "CD3E", "TRAC"}]
    no_cd3_idx = [tnk_g2i[g] for g in no_cd3_cols]
    X_no_cd3 = X_tnk[:, no_cd3_idx]
    g2i_no_cd3 = {g: i for i, g in enumerate(no_cd3_cols)}
    res_no_cd3_cols = evaluate_subpop_gates_kleene(X_no_cd3, g2i_no_cd3, set(tnk_genes), "T_NK", subpop_cfg)
    assert res_no_cd3_cols.marker_results["CD3_core"].measurable is False
    assert np.all(res_no_cd3_cols.precondition_truth["NK_CD3neg"] == int(KleeneTruth.UNKNOWN))
    assert res_no_cd3_cols.subpop_status["NK_CD3neg"] == SUBPOP_UNMEASURABLE
    assert int(res_no_cd3_cols.subpop_masks["NK_CD3neg"].sum()) == 0

    # Mandatory Case B1: CD4_Conv with unmeasured FOXP3/IL2RA exclusion markers (0 or 1 measured)
    for drop_treg in ({"FOXP3", "IL2RA"}, {"IL2RA"}):
        meas_B1 = set(tnk_genes) - drop_treg
        res_B1 = evaluate_subpop_gates_kleene(X_tnk, tnk_g2i, meas_B1, "T_NK", subpop_cfg)
        assert res_B1.marker_results["CD4_conv"].measurable is True
        assert res_B1.marker_results["Treg_core"].measurable is False
        assert res_B1.precondition_truth["CD4_Conv"][1] == int(KleeneTruth.UNKNOWN)
        assert res_B1.subpop_status["CD4_Conv"] == SUBPOP_UNMEASURABLE
        assert int(res_B1.subpop_masks["CD4_Conv"].sum()) == 0

    # Mandatory Case B2: CD4_Conv with unmeasured CD8A/CD8B exclusion markers (1 of 2 measured)
    meas_B2 = set(tnk_genes) - {"CD8B"}
    res_B2 = evaluate_subpop_gates_kleene(X_tnk, tnk_g2i, meas_B2, "T_NK", subpop_cfg)
    assert res_B2.marker_results["CD8"].measurable is False
    assert res_B2.precondition_truth["CD4_Conv"][1] == int(KleeneTruth.UNKNOWN)
    assert res_B2.subpop_status["CD4_Conv"] == SUBPOP_UNMEASURABLE
    assert int(res_B2.subpop_masks["CD4_Conv"].sum()) == 0

"""Test 4 (M1-M2): Single-library independent m_g(b) masking, union zero-pad invariance,
scale-preserving HGNC alignment, reader integrity, symmetric nuclear QC, and sandbox guards.

Covers V2.7 Master Spec Test 4 (`test_bd_unknown_zero_masked_and_single_library_invariance`):
1. Union zero-padded merged matrices without raw per-library features MUST mask all-zero
   genes in library `b` to `m_g(b) = 0` (`UNKNOWN_ZERO_MASKED_OUT`), preventing zero-padded
   missing genes from entering marker denominators or shifting confirmatory scores.
2. Library `b` processed alone vs sliced from a merged matrix containing arbitrary extra
   libraries/patients yields BIT-FOR-BIT IDENTICAL masks, gate-normalized matrices, marker
   scores, M2 cell fates, and bag summaries.
3. HGNC alignment sums integer counts in int64 (preventing int32 wraparound), rejects NaN/Inf
   explicitly, converts continuous `ln(1+CP10k)` (`GSE164522`) via `expm1`, validates sum
   ~10,000, sums duplicates linearly, and NEVER fabricates integer UMI counts via `round(expm1)`.
4. All 4 physical readers (10x MTX, 10x/Xenium H5, pooled CSV/TXT.gz + meta, backed H5AD)
   preserve exact cell barcodes, enforce injective dot-vs-hyphen matching, reject zero
   Gene-Expression control-only files, and default pooled reader to `has_raw_library_features=False`.
5. Symmetric nuclear QC preserves truthful physical masks (`m_g(b)=1` for NC/NL extra+MT genes),
   enforces hard stress cap even for `<3` cells, rejects `apply_mt_filter=True` on 0 MT genes,
   forbids Scrublet / fake log_UMI on continuous libraries, and enforces OS sandbox on M1/M2 scripts.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from crlm_v2.infra.sandbox_runner import SandboxIsolationError
from crlm_v2.io.hgnc_aligner import HGNCAligner, align_library_to_hgnc
from crlm_v2.io.library_mask import (
    MASK_MODE_CONSERVATIVE_NONZERO,
    MASK_MODE_RAW_FEATURES,
    compute_exploratory_header_mask,
    compute_library_mask,
)
from crlm_v2.io.readers import (
    RawLibraryData,
    read_10x_h5_library,
    read_10x_mtx_library,
    read_h5ad_backed_libraries,
    read_pooled_delimited_libraries,
)
from crlm_v2.qc.library_qc import (
    LibraryQCConfig,
    QC_FATE_EXTREME_STRESS,
    load_gse245552_shared_nuclear_genes,
    run_library_qc,
)
from crlm_v2.qc.lineage_gate_m2 import (
    compute_gate_normalized_matrix,
    load_frozen_lineage_gate_config,
    run_m2_lineage_gate,
)


def _mini_hgnc_aligner(genes: list[str], extra_prev: dict[str, str] | None = None) -> HGNCAligner:
    rows = [{"approved_symbol": g, "ensembl_gene_id": None, "prev_symbol": "", "alias_symbol": ""} for g in sorted(set(genes))]
    if extra_prev:
        by_sym = {r["approved_symbol"]: r for r in rows}
        for old_sym, canon in extra_prev.items():
            if canon not in by_sym:
                by_sym[canon] = {"approved_symbol": canon, "ensembl_gene_id": None, "prev_symbol": old_sym, "alias_symbol": ""}
                rows.append(by_sym[canon])
            else:
                cur = by_sym[canon]["prev_symbol"]
                by_sym[canon]["prev_symbol"] = f"{cur}|{old_sym}" if cur else old_sym
    return HGNCAligner.from_dataframe(pd.DataFrame(rows))


def test_bd_unknown_zero_masked_and_single_library_invariance(
    tmp_path: Path,
    repo_root: Path,
    make_synthetic_union_zeropad_merged,
) -> None:
    """Union zero-padded all-zero genes are masked m_g(b)=0, giving exact single-library invariance."""
    gate_cfg = load_frozen_lineage_gate_config(repo_root / "configs" / "frozen_lineage_gate.yaml")

    t_genes = ["CD3D", "CD3E", "CD3G", "TRAC", "CD2"]
    mye_native = ["LYZ", "CSF1R", "C1QA", "C1QB"]
    mye_missing_in_A = ["AIF1", "HLA-DRA", "CD68", "FCER1A"]  # present ONLY in LibB -> zero-padded in LibA!
    b_genes = ["CD79A", "MS4A1", "CD19", "MZB1", "JCHAIN", "TNFRSF17"]
    hk_genes = [f"HKG{i:03d}" for i in range(1, 301)]

    zero_in_A = ["UNMEASURED_ZERO_G1"]
    genes_A = t_genes + mye_native + b_genes + hk_genes + zero_in_A
    extra_B_only = [f"PATIENTB_ONLY_{i:02d}" for i in range(1, 41)]
    genes_B = genes_A + mye_missing_in_A + extra_B_only

    n_cells_A = 60
    bc_A = [f"BC_A_{i:03d}" for i in range(n_cells_A)]
    mat_A = np.zeros((n_cells_A, len(genes_A)), dtype=np.int64)
    g2i_A = {g: i for i, g in enumerate(genes_A)}

    for c in range(n_cells_A):
        for g in hk_genes[:270]:
            mat_A[c, g2i_A[g]] = 2
        if c < 30:
            for g in t_genes:
                mat_A[c, g2i_A[g]] = 40
        else:
            for g in mye_native:
                mat_A[c, g2i_A[g]] = 30
    mat_A[0, g2i_A["CD79A"]] = 1
    mat_A[0, g2i_A["MS4A1"]] = 1

    n_cells_B = 20
    bc_B = [f"BC_B_{i:03d}" for i in range(n_cells_B)]
    mat_B = np.full((n_cells_B, len(genes_B)), 5, dtype=np.int64)

    expr_alone, meta_alone = make_synthetic_union_zeropad_merged(
        tmp_path / "alone",
        {"LIB_A": (genes_A, bc_A, mat_A)},
        donor_map={"LIB_A": "D_A"},
        tissue_map={"LIB_A": "PT"},
    )
    expr_merged, meta_merged = make_synthetic_union_zeropad_merged(
        tmp_path / "merged",
        {
            "LIB_A": (genes_A, bc_A, mat_A),
            "LIB_B": (genes_B, bc_B, mat_B),
        },
        donor_map={"LIB_A": "D_A", "LIB_B": "D_B"},
        tissue_map={"LIB_A": "PT", "LIB_B": "LM"},
    )

    def _load_and_gate_lib_A(expr_p: Path, meta_p: Path):
        meta_df = pd.read_csv(meta_p, sep="\t").rename(columns={"cell_id": "barcode"})
        meta_df["cohort_id"] = "SYNTH_BD"
        meta_df["lesion_uid"] = meta_df["donor_uid"] + "::" + meta_df["tissue_type"] + "::L1"
        # Default has_raw_library_features MUST be False (conservative unknown-zero masking)
        libs = read_pooled_delimited_libraries(
            expr_p,
            meta_df,
            value_scale="raw_counts",
            orientation="genes_by_cells",
            sep="\t",
        )
        assert libs["LIB_A"].has_raw_library_features is False
        aligner = _mini_hgnc_aligner(genes_B)
        aligned_A = align_library_to_hgnc(libs["LIB_A"], aligner)
        mask_A = compute_library_mask(aligned_A)
        gate_axis = sorted(set(genes_A) | set(mye_missing_in_A))
        qc_cfg = LibraryQCConfig(
            min_gate_axis_coverage=0.80,
            min_genes_nuclear=250,
            within_library_mad_max=4.0,
            apply_mt_filter=False,
            scrublet_enabled=False,
        )
        qc_A = run_library_qc(aligned_A, mask_A, gate_axis_genes=gate_axis, config=qc_cfg)
        m2_A = run_m2_lineage_gate(aligned_A, mask_A, qc_A, gate_axis_genes=gate_axis, gate_cfg=gate_cfg)
        x_gate_A, _, _, _ = compute_gate_normalized_matrix(aligned_A, mask_A, gate_axis)
        return aligned_A, mask_A, qc_A, m2_A, x_gate_A, gate_axis

    aligned_alone, mask_alone, qc_alone, m2_alone, xgate_alone, gate_axis = _load_and_gate_lib_A(
        expr_alone, meta_alone
    )
    aligned_merged, mask_merged, qc_merged, m2_merged, xgate_merged, _ = _load_and_gate_lib_A(
        expr_merged, meta_merged
    )

    assert mask_merged.mask_mode == MASK_MODE_CONSERVATIVE_NONZERO
    for g in mye_missing_in_A + extra_B_only + zero_in_A:
        assert not mask_merged.is_measured(g), f"Zero-padded/all-zero gene {g} MUST have m_g=0"
        assert g in mask_merged.unknown_zero_genes

    assert mask_alone.measured_genes == mask_merged.measured_genes
    assert mask_alone.mask_sha256 == mask_merged.mask_sha256
    assert np.array_equal(xgate_alone.toarray(), xgate_merged.toarray())
    assert np.array_equal(m2_alone.final_cell_fates, m2_merged.final_cell_fates)
    for col in ("S_T", "S_NK", "S_T_NK", "S_Mye", "S_B", "top_score", "margin"):
        a_vals = m2_alone.qc_pass_gate_df[col].to_numpy(dtype=np.float64)
        b_vals = m2_merged.qc_pass_gate_df[col].to_numpy(dtype=np.float64)
        assert np.array_equal(a_vals, b_vals, equal_nan=True), f"Drift in {col} when batching with LibB!"
    for lin in ("T_NK", "Myeloid", "B_Plasma"):
        assert m2_alone.bag_summaries[lin].n_pure_cells == m2_merged.bag_summaries[lin].n_pure_cells
        assert m2_alone.bag_summaries[lin].bag_status == m2_merged.bag_summaries[lin].bag_status

    naive_mask = compute_exploratory_header_mask(aligned_merged)
    m2_naive = run_m2_lineage_gate(aligned_merged, naive_mask, qc_merged, gate_axis_genes=gate_axis, gate_cfg=gate_cfg)
    s_mye_conservative = m2_merged.qc_pass_gate_df["S_Mye"].to_numpy()[30:]
    s_mye_naive = m2_naive.qc_pass_gate_df["S_Mye"].to_numpy()[30:]
    assert np.allclose(s_mye_naive, 0.5 * s_mye_conservative, rtol=1e-6)


def test_hgnc_duplicate_merging_overflow_nan_and_continuous_expm1(
    tmp_path: Path,
    make_synthetic_10x_mtx_dir,
    make_synthetic_dense_log1p_csv_gz,
) -> None:
    """Verify exact int64 duplicate merging without overflow, NaN rejection, and expm1 linear sums."""
    aligner = _mini_hgnc_aligner(
        ["GENE_A", "GENE_B", "GENE_C"],
        extra_prev={"OLD_A": "GENE_A"},
    )

    # 1) Raw integer counts including int32 overflow edge case (1.5e9 + 1.5e9 = 3.0e9 in int64, NEVER wrap!)
    raw_big = RawLibraryData(
        cohort_id="SYNTH",
        donor_uid="SYNTH::D1",
        tissue_type="PT",
        lesion_uid="SYNTH::D1::PT::L1",
        library_uid="SYNTH::L_BIG",
        barcodes=np.asarray(["C1", "C2"], dtype=object),
        gene_ids=np.asarray(["OLD_A", "GENE_A", "GENE_B", "GENE_C"], dtype=object),
        gene_symbols=np.asarray(["OLD_A", "GENE_A", "GENE_B", "GENE_C"], dtype=object),
        matrix=sp.csr_matrix(np.array([[1_500_000_000, 1_500_000_000, 10, 0], [5, 11, 2, 4]], dtype=np.int32)),
        value_scale="raw_counts",
        has_raw_library_features=True,
        source_format="10x_mtx",
    )
    aligned_big = align_library_to_hgnc(raw_big, aligner)
    assert aligned_big.value_scale == "raw_counts"
    assert aligned_big.matrix.dtype == np.int64
    assert int(aligned_big.matrix[0, 0]) == 3_000_000_000
    assert int(aligned_big.matrix[1, 0]) == 16

    # Regular-scale integer counts downcast safely to int32
    mtx_dir = make_synthetic_10x_mtx_dir(
        tmp_path / "mtx_dup",
        genes=["OLD_A", "GENE_A", "GENE_B", "GENE_C"],
        barcodes=["C1", "C2"],
        counts_cells_by_genes=np.array([[3, 7, 10, 0], [5, 11, 2, 4]], dtype=np.int32),
    )
    raw_mtx = read_10x_mtx_library(
        mtx_dir,
        cohort_id="SYNTH",
        donor_uid="SYNTH::D1",
        tissue_type="PT",
        lesion_uid="SYNTH::D1::PT::L1",
        library_uid="SYNTH::L1",
    )
    aligned_mtx = align_library_to_hgnc(raw_mtx, aligner)
    assert aligned_mtx.matrix.dtype == np.int32
    np.testing.assert_array_equal(aligned_mtx.matrix.toarray(), np.array([[10, 10, 0], [16, 2, 4]]))

    # 2) Continuous ln(1+CP10k) (GSE164522 scale): expm1 -> verify ~10,000 -> linear sum (NO round!)
    lin_true = np.array(
        [
            [1234.56, 2345.44, 4420.00, 2000.00],
            [0.35, 0.40, 6999.25, 3000.00],
        ],
        dtype=np.float64,
    )
    expr_p, meta_p = make_synthetic_dense_log1p_csv_gz(
        tmp_path / "cont_dup",
        genes=["OLD_A", "GENE_A", "GENE_B", "GENE_C"],
        barcodes=["BC1.1", "BC2.1"],
        log1p_cp10k_cells_by_genes=np.log1p(lin_true),
        meta_rows=[
            {
                "barcode": "BC1-1",
                "cohort_id": "GSE164522",
                "donor_uid": "GSE164522::p1",
                "tissue_type": "PT",
                "lesion_uid": "GSE164522::p1::PT::pt",
                "library_uid": "GSE164522::p1::pt",
            },
            {
                "barcode": "BC2-1",
                "cohort_id": "GSE164522",
                "donor_uid": "GSE164522::p1",
                "tissue_type": "PT",
                "lesion_uid": "GSE164522::p1::PT::pt",
                "library_uid": "GSE164522::p1::pt",
            },
        ],
    )
    raw_cont = read_pooled_delimited_libraries(
        expr_p, pd.read_csv(meta_p), value_scale="log1p_cp10k", has_raw_library_features=True
    )["GSE164522::p1::pt"]
    aligned_cont = align_library_to_hgnc(raw_cont, aligner, verify_cp10k_sum=True)

    assert aligned_cont.value_scale == "linear_cp10k"
    assert aligned_cont.matrix.dtype == np.float64
    expected_lin = np.array(
        [
            [1234.56 + 2345.44, 4420.00, 2000.00],
            [0.35 + 0.40, 6999.25, 3000.00],
        ],
        dtype=np.float64,
    )
    np.testing.assert_allclose(aligned_cont.matrix.toarray(), expected_lin, rtol=1e-5, atol=1e-4)
    assert aligned_cont.matrix[1, 0] > 0.70

    # 3) Non-finite (NaN / Inf) continuous cell MUST be rejected explicitly before expm1/CP10k check!
    nan_mat = np.log1p(lin_true).copy()
    nan_mat[0, 2] = np.nan
    raw_nan = RawLibraryData(
        cohort_id="GSE164522",
        donor_uid="GSE164522::p1",
        tissue_type="PT",
        lesion_uid="GSE164522::p1::PT::pt",
        library_uid="GSE164522::p1::pt_nan",
        barcodes=np.asarray(["BC1-1", "BC2-1"], dtype=object),
        gene_ids=np.asarray(["OLD_A", "GENE_A", "GENE_B", "GENE_C"], dtype=object),
        gene_symbols=np.asarray(["OLD_A", "GENE_A", "GENE_B", "GENE_C"], dtype=object),
        matrix=sp.csr_matrix(nan_mat),
        value_scale="log1p_cp10k",
        has_raw_library_features=True,
        source_format="pooled_csv",
    )
    with pytest.raises(ValueError, match="Non-finite"):
        align_library_to_hgnc(raw_nan, aligner, verify_cp10k_sum=True)

    # 4) Mis-scaled continuous matrix MUST fail verification!
    bad_expr_p, bad_meta_p = make_synthetic_dense_log1p_csv_gz(
        tmp_path / "cont_bad",
        genes=["OLD_A", "GENE_A", "GENE_B", "GENE_C"],
        barcodes=["BC1-1", "BC2-1"],
        log1p_cp10k_cells_by_genes=np.log1p(lin_true * 0.05),
        meta_rows=[
            {
                "barcode": "BC1-1",
                "cohort_id": "GSE164522",
                "donor_uid": "GSE164522::p1",
                "tissue_type": "PT",
                "lesion_uid": "GSE164522::p1::PT::pt",
                "library_uid": "GSE164522::p1::pt",
            },
            {
                "barcode": "BC2-1",
                "cohort_id": "GSE164522",
                "donor_uid": "GSE164522::p1",
                "tissue_type": "PT",
                "lesion_uid": "GSE164522::p1::PT::pt",
                "library_uid": "GSE164522::p1::pt",
            },
        ],
    )
    raw_bad = read_pooled_delimited_libraries(
        bad_expr_p, pd.read_csv(bad_meta_p), value_scale="log1p_cp10k", has_raw_library_features=True
    )["GSE164522::p1::pt"]
    with pytest.raises(ValueError, match="expm1 linear sums deviate"):
        align_library_to_hgnc(raw_bad, aligner, verify_cp10k_sum=True)


def test_all_four_physical_readers_barcode_integrity_and_qc_guards(
    tmp_path: Path,
    repo_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    make_synthetic_10x_mtx_dir,
    make_synthetic_h5_matrix,
    make_synthetic_dense_log1p_csv_gz,
    make_synthetic_h5ad,
) -> None:
    """Verify 4 readers (exact H5AD barcodes, injective CSV matching, control-only rejection), QC edge guards, and sandbox guard."""
    genes = [f"G{i:03d}" for i in range(1, 265)]
    barcodes = [f"CELL_{i:02d}" for i in range(6)]
    counts = np.ones((6, len(genes)), dtype=np.int32) * 3
    counts[0, 0] = 17

    # 1. 10x MTX (with GEO prefix) + control-only rejection
    mtx_dir = make_synthetic_10x_mtx_dir(
        tmp_path / "mtx", genes=genes, barcodes=barcodes, counts_cells_by_genes=counts, prefix="GSM001_Pt01_T1_"
    )
    lib_mtx = read_10x_mtx_library(
        mtx_dir,
        cohort_id="C1",
        donor_uid="C1::D1",
        tissue_type="PT",
        lesion_uid="C1::D1::PT::L1",
        library_uid="C1::L1",
    )
    assert lib_mtx.source_format == "10x_mtx"
    assert lib_mtx.barcodes.tolist() == barcodes
    assert int(lib_mtx.matrix[0, 0]) == 17

    mtx_ctrl_only = make_synthetic_10x_mtx_dir(
        tmp_path / "mtx_ctrl",
        genes=genes[:3],
        barcodes=barcodes[:2],
        counts_cells_by_genes=counts[:2, :3],
        feature_type="Antibody Capture",
    )
    with pytest.raises(ValueError, match="0 'Gene Expression' features"):
        read_10x_mtx_library(
            mtx_ctrl_only,
            cohort_id="C1",
            donor_uid="C1::D1",
            tissue_type="PT",
            lesion_uid="C1::D1::PT::L1",
            library_uid="C1::L_CTRL",
        )

    # 2. 10x / Xenium H5 (filters out Antibody Capture; rejects control-only)
    h5_genes = genes + ["ABSEQ_CD3"]
    h5_counts = np.hstack([counts, np.ones((6, 1), dtype=np.int32) * 99])
    h5_ftypes = ["Gene Expression"] * len(genes) + ["Antibody Capture"]
    h5_path = make_synthetic_h5_matrix(
        tmp_path / "sample.h5",
        genes=h5_genes,
        barcodes=barcodes,
        counts_cells_by_genes=h5_counts,
        feature_types=h5_ftypes,
    )
    lib_h5 = read_10x_h5_library(
        h5_path,
        cohort_id="C2",
        donor_uid="C2::D1",
        tissue_type="LM",
        lesion_uid="C2::D1::LM::L1",
        library_uid="C2::L1",
    )
    assert lib_h5.source_format == "10x_h5"
    assert lib_h5.matrix.shape == (6, len(genes))
    assert lib_h5.barcodes.tolist() == barcodes
    assert "ABSEQ_CD3" not in set(lib_h5.gene_symbols.tolist())

    h5_ctrl = make_synthetic_h5_matrix(
        tmp_path / "ctrl_only.h5",
        genes=["AB1", "AB2"],
        barcodes=["B1", "B2"],
        counts_cells_by_genes=np.ones((2, 2), dtype=np.int32),
        feature_types=["Antibody Capture", "Antibody Capture"],
    )
    with pytest.raises(ValueError, match="0 'Gene Expression' features"):
        read_10x_h5_library(
            h5_ctrl,
            cohort_id="C2",
            donor_uid="C2::D1",
            tissue_type="LM",
            lesion_uid="C2::D1::LM::L1",
            library_uid="C2::L_CTRL",
        )

    # 3. Backed H5AD MUST preserve exact original obs_names barcodes (NOT integer _orig_pos!)
    obs_df = pd.DataFrame(
        {
            "donor": ["D1", "D1", "D1", "D2", "D2", "D2"],
            "tissue": ["LV", "LV", "LV", "CL", "CL", "CL"],
            "lib": ["L_D1", "L_D1", "L_D1", "L_D2", "L_D2", "L_D2"],
            "stim": ["unstimulated", "unstimulated", "stimulated", "unstimulated", "unstimulated", "unstimulated"],
        },
        index=barcodes,
    )
    h5ad_path = make_synthetic_h5ad(tmp_path / "atlas.h5ad", genes=genes, obs_df=obs_df, counts_cells_by_genes=counts)
    h5ad_libs = list(
        read_h5ad_backed_libraries(
            h5ad_path,
            cohort_id="E-MTAB-11536",
            donor_col="donor",
            tissue_col="tissue",
            library_col="lib",
            obs_filter=lambda df: df["stim"] == "unstimulated",
        )
    )
    assert len(h5ad_libs) == 2
    assert h5ad_libs[0].barcodes.tolist() == ["CELL_00", "CELL_01"]
    assert h5ad_libs[1].barcodes.tolist() == ["CELL_03", "CELL_04", "CELL_05"]

    # 4. Pooled CSV barcode dot-vs-hyphen collision MUST raise ValueError (no duplicate cell assignment!)
    lin_2 = np.ones((2, 4), dtype=np.float64) * 2500.0
    col_expr, col_meta = make_synthetic_dense_log1p_csv_gz(
        tmp_path / "collision",
        genes=["G1", "G2", "G3", "G4"],
        barcodes=["BC1.1", "BC2.1"],
        log1p_cp10k_cells_by_genes=np.log1p(lin_2),
        meta_rows=[
            {
                "barcode": "BC1.1",
                "cohort_id": "SYNTH",
                "donor_uid": "SYNTH::D1",
                "tissue_type": "PT",
                "lesion_uid": "SYNTH::D1::PT::L1",
                "library_uid": "SYNTH::L1",
            },
            {
                "barcode": "BC1-1",  # collides with BC1.1 under dot->hyphen normalization!
                "cohort_id": "SYNTH",
                "donor_uid": "SYNTH::D2",
                "tissue_type": "LM",
                "lesion_uid": "SYNTH::D2::LM::L1",
                "library_uid": "SYNTH::L2",
            },
        ],
    )
    with pytest.raises(ValueError, match="Ambiguous non-injective barcode collision"):
        read_pooled_delimited_libraries(col_expr, pd.read_csv(col_meta), value_scale="log1p_cp10k")

    # 5. Pooled continuous CSV.gz + anti-Scrublet / no-fake-logUMI + <3-cell stress hard cap + 0-MT error
    lin_10k = counts.astype(np.float64)
    lin_10k = lin_10k / lin_10k.sum(axis=1, keepdims=True) * 10000.0
    csv_p, meta_p = make_synthetic_dense_log1p_csv_gz(
        tmp_path / "dense_164",
        genes=genes,
        barcodes=barcodes,
        log1p_cp10k_cells_by_genes=np.log1p(lin_10k),
        meta_rows=[
            {
                "barcode": bc,
                "cohort_id": "GSE164522",
                "donor_uid": "GSE164522::p08",
                "tissue_type": "PT",
                "lesion_uid": "GSE164522::p08::PT::pt",
                "library_uid": "GSE164522::p08::pt",
            }
            for bc in barcodes
        ],
    )
    raw_164 = read_pooled_delimited_libraries(
        csv_p, pd.read_csv(meta_p), value_scale="log1p_cp10k", has_raw_library_features=True
    )["GSE164522::p08::pt"]
    aligned_164 = align_library_to_hgnc(raw_164, _mini_hgnc_aligner(genes), verify_cp10k_sum=True)
    mask_164 = compute_library_mask(aligned_164)
    assert mask_164.mask_mode == MASK_MODE_RAW_FEATURES

    with pytest.raises(ValueError, match="Scrublet cannot be enabled"):
        run_library_qc(aligned_164, mask_164, gate_axis_genes=genes, config=LibraryQCConfig(scrublet_enabled=True))

    with pytest.raises(ValueError, match="0 measured MT- genes"):
        run_library_qc(
            aligned_164,
            mask_164,
            gate_axis_genes=genes,
            config=LibraryQCConfig(scrublet_enabled=False, apply_mt_filter=True),
        )

    qc_164 = run_library_qc(
        aligned_164,
        mask_164,
        gate_axis_genes=genes,
        config=LibraryQCConfig(scrublet_enabled=False, min_genes_nuclear=250),
    )
    assert qc_164.n_qc_pass == 6
    assert qc_164.scrublet_status == "disabled_continuous_cohort"
    assert qc_164.cell_metrics["total_counts_nuclear"].isna().all()
    assert qc_164.cell_metrics["scrublet_score"].isna().all()

    # Stress hard cap MUST still filter an 80%-stress cell even when < 3 alive cells remain!
    stress_genes = genes[:255] + ["HSPA1A", "HSPA1B"]
    stress_mat = np.ones((2, len(stress_genes)), dtype=np.int32)
    stress_mat[0, -2:] = 600  # >80% stress transcripts!
    raw_st = RawLibraryData(
        cohort_id="SYNTH",
        donor_uid="SYNTH::D1",
        tissue_type="PT",
        lesion_uid="SYNTH::D1::PT::L1",
        library_uid="SYNTH::L_STRESS",
        barcodes=np.asarray(["S0", "S1"], dtype=object),
        gene_ids=np.asarray(stress_genes, dtype=object),
        gene_symbols=np.asarray(stress_genes, dtype=object),
        matrix=sp.csr_matrix(stress_mat),
        value_scale="raw_counts",
        has_raw_library_features=True,
        source_format="10x_mtx",
    )
    al_st = align_library_to_hgnc(raw_st, _mini_hgnc_aligner(stress_genes))
    mk_st = compute_library_mask(al_st)
    qc_st = run_library_qc(
        al_st, mk_st, gate_axis_genes=stress_genes, config=LibraryQCConfig(scrublet_enabled=False, min_genes_nuclear=250)
    )
    assert qc_st.qc_fates.tolist() == [QC_FATE_EXTREME_STRESS, "qc_pass"]

    # 6. Physical mask preservation with symmetric_nuclear_genes (GSE245552 NC/NL contract) + static 29,497 panel check
    static_245 = load_gse245552_shared_nuclear_genes()
    assert len(static_245) == 29497
    assert "ALDH2" not in static_245
    assert not any(g.startswith("MT-") for g in static_245)

    # Simulate a normal library with 260 shared nuclear genes + ALDH2 + MT-CO1 physically measured
    shared_nuc = set(genes[:260])
    norm_genes = genes[:260] + ["ALDH2", "MT-CO1"]
    norm_counts = np.ones((4, len(norm_genes)), dtype=np.int32) * 5
    raw_norm = RawLibraryData(
        cohort_id="GSE245552",
        donor_uid="GSE245552::Pt18",
        tissue_type="NC",
        lesion_uid="GSE245552::Pt18::NC::Z1",
        library_uid="GSE245552::SYNTH_Z1",
        barcodes=np.asarray([f"N{i}" for i in range(4)], dtype=object),
        gene_ids=np.asarray(norm_genes, dtype=object),
        gene_symbols=np.asarray(norm_genes, dtype=object),
        matrix=sp.csr_matrix(norm_counts),
        value_scale="raw_counts",
        has_raw_library_features=True,
        source_format="10x_mtx",
    )
    al_norm = align_library_to_hgnc(raw_norm, _mini_hgnc_aligner(norm_genes))
    mk_norm = compute_library_mask(al_norm)
    assert mk_norm.is_measured("ALDH2") and mk_norm.is_measured("MT-CO1")  # Truthful physical mask!
    qc_norm = run_library_qc(
        al_norm,
        mk_norm,
        gate_axis_genes=genes[:260],
        config=LibraryQCConfig(scrublet_enabled=False, apply_mt_filter=False, min_genes_nuclear=250),
        symmetric_nuclear_genes=shared_nuc,
    )
    assert qc_norm.n_nuclear_genes_used == 260  # QC denominator strictly excludes ALDH2 & MT-CO1!
    assert (qc_norm.cell_metrics["total_counts_nuclear"] == 260 * 5).all()

    # 7. OS sandbox entry guard on M1 & M2 production scripts MUST refuse unsandboxed execution
    monkeypatch.delenv("CRLM_SANDBOX_ACTIVE", raising=False)
    for script_name in ("m1_build_splits_and_qc.py", "m2_build_lineage_bags_and_audit.py"):
        spec = importlib.util.spec_from_file_location(script_name[:-3], repo_root / "scripts" / script_name)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        with pytest.raises(SandboxIsolationError):
            mod.require_active_os_sandbox(repo_root)

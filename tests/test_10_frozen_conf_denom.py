"""Test 10 (M3/M5): Frozen G_conf_denom eliminates cross-source 1000 vs 1500 denominator reversal.

Covers V2.7 Master Specification §0.2, §2.1, Test 10
(`test_frozen_m5_denom_eliminates_cross_source_1000_vs_1500_reversal`):
1. Cross-source 1000 vs 1500 library-denominator reversal counterexample:
   - Source 1 has genuinely positive LM > PT program shifts (mu_1 > 0).
   - Source 2 has identical 200-gene `hk200` counts (sum = 630) in PT and LM, while the
     30-gene program `P_p` is truly downregulated from 9 counts/gene in PT (L_conf = 900,
     CP10k = 100.0) to 7 counts/gene in LM (L_conf = 840, CP10k = 83.3333...).
   - Non-panel library counts inflate PT total library count to 1500 vs LM total 1000.
   - Naive single-library denominator produces a spurious POSITIVE shift (+0.1518 > 0),
     falsely mimicking dual-source positive concordance!
   - Frozen `G_conf_denom^(p) = hk200 U P_p` eliminates the reversal, detects the exact
     negative shift `-0.18034` (within `1e-4`, exact `-0.1803433`), and flags discordant
     `Level-4f [CROSS_SOURCE_DISCORDANT_OR_ONE_NONPOSITIVE]`.
2. Continuous `log1p_cp10k` `expm1` scale-cancellation invariance:
   - Applying arbitrary distinct per-cell prior scaling factors S_c in [500, 50000] and
     storing `log1p(1e4 * c / S_c)` recovers the EXACT same frozen score (`< 1e-12`).
3. Incomplete panel & BD unknown-zero masking guard:
   - Any missing `hk200` or `P_p` gene (including `unknown_zero` genes masked out by
     `compute_mask_from_matrix(..., has_raw_library_features=False)`) returns `NaN` with
     `CONFIRMATORY_SCORE_NE_INCOMPLETE_PANEL`.
   - Subpop `< 20` cells -> `CONFIRMATORY_SCORE_NE_LOW_SUBPOP`; unmeasurable subpop ->
     `SUBPOP_UNMEASURABLE`; zero denominator `L_c == 0` -> `CONFIRMATORY_SCORE_NE_ZERO_DENOM`.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
import scipy.sparse as sp

from crlm_v2.biology.reference_panel_hk import (
    CONF_SCORE_NE_INCOMPLETE_PANEL,
    CONF_SCORE_NE_LOW_SUBPOP,
    CONF_SCORE_NE_UNMEASURABLE_SUBPOP,
    CONF_SCORE_NE_ZERO_DENOM,
    CONF_SCORE_OK,
    adjudicate_dual_source_sign_level,
    aggregate_confirmatory_scores_by_patient,
    score_confirmatory_program_lesion,
    score_program_naive_single_lib_denom_diagnostic_only,
)
from crlm_v2.biology.subpop_spec import SUBPOP_MEASURABLE, SUBPOP_UNMEASURABLE
from crlm_v2.infra.determinism import make_numpy_rng
from crlm_v2.io.library_mask import compute_mask_from_matrix


def _build_1000_vs_1500_source2_matrices(
    n_cells: int = 25,
) -> tuple[list[str], list[str], dict[str, float], sp.csr_matrix, sp.csr_matrix]:
    """Construct exact integer-count PT (lib total=1500) and LM (lib total=1000) matrices.

    - 200 hk200 genes: 30 genes @ 4 counts + 170 genes @ 3 counts => H = 630 (identical in PT & LM).
    - 30 program genes (uniform L1 weights 1/30):
        PT: 9 counts/gene (sum=270) => L_conf_PT = 900 => CP10k = 100.0
        LM: 7 counts/gene (sum=210) => L_conf_LM = 840 => CP10k = 83.333333...
        Exact frozen delta = ln(1 + 83.333333...) - ln(1 + 100) = -0.1803433168...
    - 10 non-panel background genes:
        PT: 60 counts/gene (sum=600) => L_lib_PT = 900 + 600 = 1500
        LM: 16 counts/gene (sum=160) => L_lib_LM = 840 + 160 = 1000
        Naive single-lib delta = ln(1 + 70) - ln(1 + 60) = +0.15180614... (SPURIOUS REVERSAL!)
    """
    hk_genes = [f"HK_{i:03d}" for i in range(1, 201)]
    prog_genes = [f"PROG_{i:02d}" for i in range(1, 31)]
    bg_genes = [f"BG_NONPANEL_{i:02d}" for i in range(1, 11)]
    all_genes = hk_genes + prog_genes + bg_genes
    prog_weights = {g: 1.0 / float(len(prog_genes)) for g in prog_genes}

    pt_row = np.zeros(len(all_genes), dtype=np.float64)
    lm_row = np.zeros(len(all_genes), dtype=np.float64)

    # Identical housekeeping counts summing to 630 in both PT and LM
    pt_row[:30] = 4.0
    pt_row[30:200] = 3.0
    lm_row[:30] = 4.0
    lm_row[30:200] = 3.0

    # True program downregulation: 9 in PT -> 7 in LM
    pt_row[200:230] = 9.0
    lm_row[200:230] = 7.0

    # Extra non-panel background counts causing 1500 (PT) vs 1000 (LM) library total shift
    pt_row[230:240] = 60.0
    lm_row[230:240] = 16.0

    assert int(round(pt_row.sum())) == 1500
    assert int(round(lm_row.sum())) == 1000
    assert int(round(pt_row[:230].sum())) == 900
    assert int(round(lm_row[:230].sum())) == 840

    mat_pt = sp.csr_matrix(np.tile(pt_row, (n_cells, 1)))
    mat_lm = sp.csr_matrix(np.tile(lm_row, (n_cells, 1)))
    return all_genes, hk_genes, prog_weights, mat_pt, mat_lm


def test_frozen_m5_denom_eliminates_cross_source_1000_vs_1500_reversal() -> None:
    """Canonical Test 10: frozen G_conf_denom eliminates 1000 vs 1500 reversal, recovers -0.18034, flags Level-4f."""
    n_cells = 25
    all_genes, hk_genes, prog_weights, mat_pt, mat_lm = _build_1000_vs_1500_source2_matrices(n_cells=n_cells)
    measured_all = frozenset(all_genes)
    idx_all = np.arange(n_cells, dtype=np.int64)

    # Source 1 (synthetic paired source A): 3 genuinely positive paired CRLM donors (dir = +1)
    source1_deltas = [0.42, 0.35, 0.51]

    # Source 2 (synthetic paired source B): 1500 (PT) vs 1000 (LM) library-denominator trap
    naive_pt = score_program_naive_single_lib_denom_diagnostic_only(
        matrix=mat_pt,
        genes=all_genes,
        measured_genes=measured_all,
        value_scale="raw_counts",
        subpop_cell_indices=idx_all,
        program_weights=prog_weights,
    )
    naive_lm = score_program_naive_single_lib_denom_diagnostic_only(
        matrix=mat_lm,
        genes=all_genes,
        measured_genes=measured_all,
        value_scale="raw_counts",
        subpop_cell_indices=idx_all,
        program_weights=prog_weights,
    )
    naive_delta = naive_lm - naive_pt
    # Naive single-library denominator reverses the true negative sign to a spurious POSITIVE shift!
    assert naive_delta > 0.15
    naive_level = adjudicate_dual_source_sign_level(
        source1_deltas,
        [naive_delta, naive_delta, naive_delta],
        f1_holm_p=0.02,
        n_quartet_ext=0,
    )
    assert naive_level.startswith("Level-2a"), f"Expected naive reversal to falsely look dual-positive, got {naive_level}"

    # Canonical frozen G_conf_denom^(p) = hk200 U P_p
    lesion_scores_s2 = []
    for pid in ("SYNTH_SRC_B::P1", "SYNTH_SRC_B::P2", "SYNTH_SRC_B::P3"):
        sc_pt = score_confirmatory_program_lesion(
            matrix=mat_pt,
            genes=all_genes,
            measured_genes=measured_all,
            value_scale="raw_counts",
            subpop_cell_indices=idx_all,
            n_lineage_cells=n_cells,
            program_weights=prog_weights,
            hk_reference_genes=hk_genes,
            subpop_status=SUBPOP_MEASURABLE,
            library_uid=f"{pid}::PT",
            cohort_id="SYNTH_SRC_B",
            donor_uid=pid,
            tissue_type="PT",
            lesion_uid=f"{pid}::PT::L1",
            lineage="T_NK",
            subpop_enum="CD8_T",
            program_id="T_NK_P01",
        )
        sc_lm = score_confirmatory_program_lesion(
            matrix=mat_lm,
            genes=all_genes,
            measured_genes=measured_all,
            value_scale="raw_counts",
            subpop_cell_indices=idx_all,
            n_lineage_cells=n_cells,
            program_weights=prog_weights,
            hk_reference_genes=hk_genes,
            subpop_status=SUBPOP_MEASURABLE,
            library_uid=f"{pid}::LM",
            cohort_id="SYNTH_SRC_B",
            donor_uid=pid,
            tissue_type="LM",
            lesion_uid=f"{pid}::LM::L1",
            lineage="T_NK",
            subpop_enum="CD8_T",
            program_id="T_NK_P01",
        )
        assert sc_pt.status == CONF_SCORE_OK
        assert sc_lm.status == CONF_SCORE_OK
        assert sc_pt.n_denom_genes == 230
        assert sc_lm.n_denom_genes == 230
        lesion_scores_s2.extend([sc_pt, sc_lm])

    agg_s2 = aggregate_confirmatory_scores_by_patient(lesion_scores_s2, direction=1)
    s2_frozen_deltas = list(agg_s2["tumor_pair_dt"].values())
    assert len(s2_frozen_deltas) == 3

    expected_exact = math.log1p(1e4 * 7.0 / 840.0) - math.log1p(1e4 * 9.0 / 900.0)
    for delta in s2_frozen_deltas:
        assert abs(delta - expected_exact) < 1e-12
        assert abs(delta - (-0.18034)) < 1e-4

    # Frozen evidence adjudication MUST flag Level-4f discordant cross-source signs!
    frozen_level = adjudicate_dual_source_sign_level(
        source1_deltas,
        s2_frozen_deltas,
        f1_holm_p=0.02,
        n_quartet_ext=0,
    )
    assert frozen_level == "Level-4f [CROSS_SOURCE_DISCORDANT_OR_ONE_NONPOSITIVE]"

    # Continuous log1p_cp10k (GSE164522-style) exact expm1 scale-cancellation invariance
    rng = make_numpy_rng("test10_scale_cancel", "source2")
    pt_scales = rng.uniform(500.0, 50000.0, size=(n_cells, 1))
    lm_scales = rng.uniform(500.0, 50000.0, size=(n_cells, 1))
    mat_pt_log = sp.csr_matrix(np.log1p(1e4 * mat_pt.toarray() / pt_scales))
    mat_lm_log = sp.csr_matrix(np.log1p(1e4 * mat_lm.toarray() / lm_scales))

    sc_pt_cont = score_confirmatory_program_lesion(
        matrix=mat_pt_log,
        genes=all_genes,
        measured_genes=measured_all,
        value_scale="log1p_cp10k",
        subpop_cell_indices=idx_all,
        n_lineage_cells=n_cells,
        program_weights=prog_weights,
        hk_reference_genes=hk_genes,
    )
    sc_lm_cont = score_confirmatory_program_lesion(
        matrix=mat_lm_log,
        genes=all_genes,
        measured_genes=measured_all,
        value_scale="log1p_cp10k",
        subpop_cell_indices=idx_all,
        n_lineage_cells=n_cells,
        program_weights=prog_weights,
        hk_reference_genes=hk_genes,
    )
    assert sc_pt_cont.status == CONF_SCORE_OK
    assert sc_lm_cont.status == CONF_SCORE_OK
    cont_delta = sc_lm_cont.score - sc_pt_cont.score
    assert abs(cont_delta - expected_exact) < 1e-12
    assert abs(cont_delta - (-0.18034)) < 1e-4


def test_confirmatory_scorer_blocks_incomplete_panel_unknown_zero_and_edge_cases() -> None:
    """Verify missing denominator gene, BD unknown-zero, <20 cells, unmeasurable subpop, and zero L_c guards."""
    n_cells = 25
    all_genes, hk_genes, prog_weights, mat_pt, _mat_lm = _build_1000_vs_1500_source2_matrices(n_cells=n_cells)
    measured_all = frozenset(all_genes)
    idx_all = np.arange(n_cells, dtype=np.int64)

    # 1. Missing 1 hk200 reference gene -> CONFIRMATORY_SCORE_NE_INCOMPLETE_PANEL
    res_miss_hk = score_confirmatory_program_lesion(
        matrix=mat_pt,
        genes=all_genes,
        measured_genes=measured_all - {"HK_042"},
        value_scale="raw_counts",
        subpop_cell_indices=idx_all,
        n_lineage_cells=n_cells,
        program_weights=prog_weights,
        hk_reference_genes=hk_genes,
    )
    assert res_miss_hk.status == CONF_SCORE_NE_INCOMPLETE_PANEL
    assert math.isnan(res_miss_hk.score)
    assert res_miss_hk.missing_denom_genes == ("HK_042",)

    # 2. Missing 1 program gene -> CONFIRMATORY_SCORE_NE_INCOMPLETE_PANEL
    res_miss_prog = score_confirmatory_program_lesion(
        matrix=mat_pt,
        genes=all_genes,
        measured_genes=measured_all - {"PROG_15"},
        value_scale="raw_counts",
        subpop_cell_indices=idx_all,
        n_lineage_cells=n_cells,
        program_weights=prog_weights,
        hk_reference_genes=hk_genes,
    )
    assert res_miss_prog.status == CONF_SCORE_NE_INCOMPLETE_PANEL
    assert math.isnan(res_miss_prog.score)
    assert res_miss_prog.missing_denom_genes == ("PROG_15",)

    # 3. BD-style union zero-padded matrix (has_raw_library_features=False):
    #    1 hk200 gene is all-zero -> LibraryMask sets m_g = 0 -> CONFIRMATORY_SCORE_NE_INCOMPLETE_PANEL
    arr_bd = mat_pt.toarray()
    arr_bd[:, 10] = 0.0  # HK_011 all-zero in this merged library
    mat_bd = sp.csr_matrix(arr_bd)
    bd_mask = compute_mask_from_matrix(
        library_uid="BD::LIB1",
        genes=all_genes,
        matrix=mat_bd,
        has_raw_library_features=False,
    )
    assert "HK_011" in bd_mask.unknown_zero_genes
    assert not bd_mask.is_measured("HK_011")
    res_bd = score_confirmatory_program_lesion(
        matrix=mat_bd,
        genes=all_genes,
        measured_genes=bd_mask.measured_genes,
        value_scale="raw_counts",
        subpop_cell_indices=idx_all,
        n_lineage_cells=n_cells,
        program_weights=prog_weights,
        hk_reference_genes=hk_genes,
    )
    assert res_bd.status == CONF_SCORE_NE_INCOMPLETE_PANEL
    assert math.isnan(res_bd.score)
    assert res_bd.missing_denom_genes == ("HK_011",)

    # 4. Fewer than 20 cells in target subpop -> CONFIRMATORY_SCORE_NE_LOW_SUBPOP
    res_low = score_confirmatory_program_lesion(
        matrix=mat_pt,
        genes=all_genes,
        measured_genes=measured_all,
        value_scale="raw_counts",
        subpop_cell_indices=np.arange(19, dtype=np.int64),
        n_lineage_cells=n_cells,
        program_weights=prog_weights,
        hk_reference_genes=hk_genes,
    )
    assert res_low.status == CONF_SCORE_NE_LOW_SUBPOP
    assert math.isnan(res_low.score)

    # 5. Unmeasurable subpopulation -> SUBPOP_UNMEASURABLE
    res_unm = score_confirmatory_program_lesion(
        matrix=mat_pt,
        genes=all_genes,
        measured_genes=measured_all,
        value_scale="raw_counts",
        subpop_cell_indices=idx_all,
        n_lineage_cells=n_cells,
        program_weights=prog_weights,
        hk_reference_genes=hk_genes,
        subpop_status=SUBPOP_UNMEASURABLE,
    )
    assert res_unm.status == CONF_SCORE_NE_UNMEASURABLE_SUBPOP
    assert math.isnan(res_unm.score)

    # 6a. Zero denominator L_c == 0 dropping valid cells below 20 -> CONFIRMATORY_SCORE_NE_ZERO_DENOM
    arr_z = mat_pt.toarray()
    arr_z[:10, :230] = 0.0  # 10 of 25 cells have L_c == 0 -> only 15 valid < 20
    res_zero = score_confirmatory_program_lesion(
        matrix=sp.csr_matrix(arr_z),
        genes=all_genes,
        measured_genes=measured_all,
        value_scale="raw_counts",
        subpop_cell_indices=idx_all,
        n_lineage_cells=n_cells,
        program_weights=prog_weights,
        hk_reference_genes=hk_genes,
    )
    assert res_zero.status == CONF_SCORE_NE_ZERO_DENOM
    assert res_zero.n_zero_denom_cells == 10
    assert res_zero.n_valid_denom_cells == 15
    assert math.isnan(res_zero.score)

    # 6b. Strict EVERY-cell L_c > 0 rule: 21 gated cells with 1 zero-denom cell (20 positive remaining)
    #     MUST STILL return CONFIRMATORY_SCORE_NE_ZERO_DENOM (never silently drop zero-denom cells!)
    arr_z21 = mat_pt.toarray()[:21].copy()
    arr_z21[0, :230] = 0.0
    res_zero_21 = score_confirmatory_program_lesion(
        matrix=sp.csr_matrix(arr_z21),
        genes=all_genes,
        measured_genes=measured_all,
        value_scale="raw_counts",
        subpop_cell_indices=np.arange(21, dtype=np.int64),
        n_lineage_cells=21,
        program_weights=prog_weights,
        hk_reference_genes=hk_genes,
    )
    assert res_zero_21.status == CONF_SCORE_NE_ZERO_DENOM
    assert res_zero_21.n_zero_denom_cells == 1
    assert res_zero_21.n_valid_denom_cells == 20
    assert math.isnan(res_zero_21.score)

    # 7. Adjudication F2 gate: explicit bool (including np.bool_) vs None handling
    pos_s1 = [0.4, 0.5, 0.6]
    pos_s2 = [0.3, 0.4, 0.5]
    assert (
        adjudicate_dual_source_sign_level(pos_s1, pos_s2, f1_holm_p=0.01, n_quartet_ext=3, f2_passed=True)
        == "Level-1 [DUAL_SOURCE_CONVERGENT_AND_BG_PASSED]"
    )
    assert (
        adjudicate_dual_source_sign_level(pos_s1, pos_s2, f1_holm_p=0.01, n_quartet_ext=3, f2_passed=np.bool_(True))
        == "Level-1 [DUAL_SOURCE_CONVERGENT_AND_BG_PASSED]"
    )
    assert (
        adjudicate_dual_source_sign_level(pos_s1, pos_s2, f1_holm_p=0.01, n_quartet_ext=3, f2_passed=False)
        == "Level-4d [F2_BG_CRITERION_NOT_MET]"
    )
    assert (
        adjudicate_dual_source_sign_level(pos_s1, pos_s2, f1_holm_p=0.01, n_quartet_ext=3, f2_passed=np.bool_(False))
        == "Level-4d [F2_BG_CRITERION_NOT_MET]"
    )
    assert (
        adjudicate_dual_source_sign_level(pos_s1, pos_s2, f1_holm_p=0.01, n_quartet_ext=3, f2_passed=None)
        == "Level-2a [DUAL_POSITIVE_HOLM_PASS_F2_NE]"
    )
    with pytest.raises(TypeError, match="f2_passed must be bool"):
        adjudicate_dual_source_sign_level(
            pos_s1, pos_s2, f1_holm_p=0.01, n_quartet_ext=3, f2_passed=float("nan")  # type: ignore[arg-type]
        )

    # 8. Full-precision JSON round-trip of 30-gene L1 weights passes strict scorer without tolerance failure
    rt_weights = json.loads(json.dumps(prog_weights))
    assert abs(sum(rt_weights.values()) - 1.0) < 1e-14
    res_rt = score_confirmatory_program_lesion(
        matrix=mat_pt,
        genes=all_genes,
        measured_genes=measured_all,
        value_scale="raw_counts",
        subpop_cell_indices=idx_all,
        n_lineage_cells=n_cells,
        program_weights=rt_weights,
        hk_reference_genes=hk_genes,
    )
    assert res_rt.status == CONF_SCORE_OK

    # 9. Invalid non-L1 program weights raise ValueError
    with pytest.raises(ValueError, match="L1-normalized"):
        score_confirmatory_program_lesion(
            matrix=mat_pt,
            genes=all_genes,
            measured_genes=measured_all,
            value_scale="raw_counts",
            subpop_cell_indices=idx_all,
            n_lineage_cells=n_cells,
            program_weights={"PROG_01": 0.5, "PROG_02": 0.2},
            hk_reference_genes=hk_genes,
        )

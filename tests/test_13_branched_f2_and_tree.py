"""Test 13 (M5_FREEZE): Branched F1/F2 Waterfall, Full-M_cand Placeholder Holm, Neutral Labels, Ground-Truth Evidence Tree, Replicate-Lesion Aggregation, and Independent Frozen Denominators.

Covers V2.7 Master Specification §0.2, §2.1, §2.2, Part 05, Audit Findings `P0-09`, `P1-10`, `P1-17`, `P1-18`, `P1-26`, `P2-02` & Test 13
(`test_branched_f2_waterfall_and_unique_single_hit_evidence_tree`):
1. Physical fork after Step 4:
   - Branch A (F1) separates `n_pair` into `n_tie` (`|Delta| < 1e-12`) and `m_nontie` (`|Delta| >= 1e-12`).
   - Branch B (F2) forks directly from Step 4 and RETAINS 100% of F1-tied quartets (`n_Q_ext == step4_quartets`),
     proving ties stay in F2 and can determine estimability (`n_Q = 3` vs `2`) and F2 pass/fail.
2. Exact closed-tail one-sided sign-flip test + `(1/32, 1.0, 1.0)` placeholder Holm preserving `M_cand = 3`:
   - `m = 5` all-positive pairs yield exact `p_1s = 1/32 = 0.03125` (closed upper tail includes `T(eps) == T_obs`).
   - With 2 non-estimable (`m = 0`) candidates kept as `p = 1.0` placeholders inside `M_cand = 3`,
     Holm adjusted p-values are `[3/32 = 0.09375, 1.0, 1.0]` (`>= 0.05` -> NOT significant ->
     `Level-2b [DUAL_POSITIVE_NOT_SIGNIFICANT]`), blocking false significance from denominator shrinkage!
3. M0 `level1_structurally_reachable` ceiling enforced DURING adjudication (`P0-09`):
   - Dual-positive, Holm-significant (`p < 0.05`), `F2_PASS` candidate with `level1_structurally_reachable=False`
     is strictly capped at `Level-2a` (`leaf_id == "4b"`), NEVER emitting `Level-1`.
4. Explicit input-derived ground-truth table + exhaustive 3,000-point grid (`P1-26`, `#110`):
   - Computes the exact expected `(branch_hit_id, leaf_id, base_level)` directly from raw input predicates
     (zero self-referential `if res.branch_hit_id == ...` rubber-stamping!), catching ANY cross-branch or
     within-branch label swap across all 11 canonical leaves.
5. Replicate-library collapsing within `lesion_uid` (`P1-10`), independent `g_conf_denom`/`g_sens_denom`
   resolution (`P1-17`), patient-level `Delta_State`/`Delta_Prop` + F2 subclause exports (`P1-18`),
   and header-preserving empty DataFrames (`P2-02`).
"""

from __future__ import annotations

import itertools
import math
from typing import Sequence, Tuple

import numpy as np
import pytest
import scipy.sparse as sp

from crlm_v2.biology.reference_panel_hk import CONF_SCORE_OK, ConfirmatoryLesionScore
from crlm_v2.biology.subpop_spec import evaluate_bag_subpopulations, load_frozen_subpop_gates_config
from crlm_v2.encoders.fold_pca import BagExpressionInput
from crlm_v2.evaluation.branched_waterfall import (
    WATERFALL_FLAT_COLUMNS,
    build_branched_waterfall_from_donor_deltas,
    build_branched_waterfall_from_lesions,
    waterfall_results_to_dataframe,
)
from crlm_v2.evaluation.confirmatory_scorer import (
    PANEL_MODE_PRIMARY_HK200,
    PATIENT_STATE_PROP_COLUMNS,
    aggregate_confirmatory_scores_lesion_equal,
    build_external_subpop_decomposition_table,
    build_patient_level_state_prop_contrasts_table,
    score_frozen_candidate_on_external_bags,
)
from crlm_v2.evaluation.evidence_tree import (
    ADJUDICATION_TABLE_COLUMNS,
    ALL_CANONICAL_BASE_EVIDENCE_LEVELS,
    EVIDENCE_LEVEL_1,
    EVIDENCE_LEVEL_2A,
    EVIDENCE_LEVEL_2B,
    EVIDENCE_LEVEL_2C,
    EVIDENCE_LEVEL_4A,
    EVIDENCE_LEVEL_4B,
    EVIDENCE_LEVEL_4C,
    EVIDENCE_LEVEL_4D,
    EVIDENCE_LEVEL_4E,
    EVIDENCE_LEVEL_4F,
    EVIDENCE_LEVEL_4G,
    KNOWN_225857_LIT_DIR_SUFFIX,
    adjudicate_candidate_evidence_tree,
    adjudicate_candidate_family,
    adjudications_to_dataframe,
)
from crlm_v2.evaluation.stats_f1_f2 import (
    F2_FAIL_REASON_BG_CRITERION,
    F2_FAIL_REASON_NE_LT3,
    F2_FAIL_REASON_TUMOR_NONPOS,
    F2_STATUS_FAIL,
    F2_STATUS_NE,
    F2_STATUS_PASS,
    evaluate_f2_quartets,
    exact_binomial_sign_test_one_sided,
    exact_sign_flip_test,
    holm_bonferroni_full_family,
)
from crlm_v2.qc.lineage_gate_m2 import load_gate_axis_genes


def _reference_expected_tree_outcome(
    *,
    s1: Sequence[float],
    s2: Sequence[float],
    p_holm: float,
    nq: int,
    f2_status: str,
    f2_nonpos: bool,
    lvl1_ok: bool,
) -> Tuple[int, str, str]:
    """Independent specification oracle mapping raw input conditions -> exact literal `(branch_id, leaf_id, base_level)`."""
    n1, n2 = len(s1), len(s2)
    m1 = sum(1 for x in s1 if abs(x) >= 1e-12)
    m2 = sum(1 for x in s2 if abs(x) >= 1e-12)
    mu1 = float(sum(s1) / n1) if n1 > 0 else float("nan")
    mu2 = float(sum(s2) / n2) if n2 > 0 else float("nan")

    eff_f2 = F2_STATUS_NE if (not lvl1_ok and f2_status == F2_STATUS_PASS) else f2_status

    if nq >= 3 and eff_f2 == F2_STATUS_FAIL:
        return (
            (1, "1a", "Level-4c [F2_FAIL_TUMOR_DIRECTION_NONPOSITIVE_IN_Q]")
            if f2_nonpos
            else (1, "1b", "Level-4d [F2_BG_CRITERION_NOT_MET]")
        )
    if n1 == 0 and n2 == 0:
        return (2, "2", "Level-4a [EXTERNAL_NO_ELIGIBLE_PAIRS]")
    if (m1 + m2) == 0:
        return (3, "3", "Level-4b [EXTERNAL_ALL_TIES_ZERO_SHIFT]")
    if n1 >= 1 and n2 >= 1:
        if mu1 > 0.0 and mu2 > 0.0:
            if lvl1_ok and p_holm < 0.05 and nq >= 3 and eff_f2 == F2_STATUS_PASS:
                return (4, "4a", "Level-1 [DUAL_SOURCE_CONVERGENT_AND_BG_PASSED]")
            if p_holm < 0.05:
                return (4, "4b", "Level-2a [DUAL_POSITIVE_HOLM_PASS_F2_NE]")
            return (4, "4c", "Level-2b [DUAL_POSITIVE_NOT_SIGNIFICANT]")
        if mu1 <= 0.0 and mu2 <= 0.0:
            return (4, "4d", "Level-4e [DUAL_SOURCE_REVERSED_OR_NONPOSITIVE]")
        return (4, "4e", "Level-4f [CROSS_SOURCE_DISCORDANT_OR_ONE_NONPOSITIVE]")
    mu_only = mu1 if n1 >= 1 else mu2
    return (
        (5, "5a", "Level-2c [SINGLE_SOURCE_POSITIVE_ONLY]")
        if mu_only > 0.0
        else (5, "5b", "Level-4g [SINGLE_SOURCE_REVERSED_OR_NONPOSITIVE]")
    )


def test_branched_f2_waterfall_and_unique_single_hit_evidence_tree() -> None:
    """Canonical Test 13: ties retained in F2, (1/32,1,1) placeholder Holm, M0 Level-1 ceiling, and exact ground-truth tree."""
    # ------------------------------------------------------------------
    # 1. Branched F1 vs F2 Waterfall: ties removed from F1 m_nontie, 100% RETAINED in F2!
    # ------------------------------------------------------------------
    tumor_dt = {"D1": 1.0, "D2": 1.0, "D3": 0.0, "D4": 0.5}
    normal_dn = {"D1": 0.1, "D2": -0.1, "D3": 0.2}
    wf = build_branched_waterfall_from_donor_deltas(
        tumor_pair_dt=tumor_dt,
        normal_pair_dn=normal_dn,
        candidate_id="CAND_1",
        program_id="Myeloid_P01",
        lineage="Myeloid",
        subpop_enum="All_Myeloid",
        cohort_scope="EXT_E1_POOLED",
    )
    assert wf.step4_tumor_pairs == 4
    assert wf.step4_quartets == 3
    assert wf.branch_a_n_pair == 4
    assert wf.branch_a_n_tie == 1
    assert wf.branch_a_m_nontie == 3
    assert wf.branch_a_n_concordant == 3
    assert abs(wf.branch_a_mu_all_pairs - (2.5 / 4.0)) < 1e-12
    assert wf.branch_b_n_q_ext == 3
    assert wf.branch_b_n_ties_retained_in_f2 == 1
    assert wf.branch_b_quartet_donors == ("D1", "D2", "D3")
    assert wf.branch_b_q_dt == (1.0, 1.0, 0.0)
    assert wf.branch_b_q_dn == (0.1, -0.1, 0.2)

    f2_with_tie = evaluate_f2_quartets(wf.branch_b_q_dt, wf.branch_b_q_dn)
    assert f2_with_tie.n_quartet == 3
    assert f2_with_tie.n_ties_retained == 1
    assert f2_with_tie.f2_status == F2_STATUS_PASS
    assert f2_with_tie.f2_passed is True
    assert f2_with_tie.n_dt_gt_abs_dn == 2  # D1 & D2 pass (2/3 > 50%), D3 (0 > 0.2) fails
    assert abs(f2_with_tie.bg_ratio - (0.4 / 2.0)) < 1e-12

    # ------------------------------------------------------------------
    # 2. Exact (1/32, 1.0, 1.0) placeholder Holm preserving M_cand = 3 denominator (3/32 >= 0.05)
    # ------------------------------------------------------------------
    f1_5pos = exact_sign_flip_test([0.4, 0.5, 0.6, 0.7, 0.8])
    assert f1_5pos.m_nontie == 5
    assert abs(f1_5pos.p_one_sided - (1.0 / 32.0)) < 1e-15
    assert abs(f1_5pos.p_binomial_one_sided - (1.0 / 32.0)) < 1e-15

    f1_m0_empty = exact_sign_flip_test([])
    f1_m0_ties = exact_sign_flip_test([0.0, 0.0, 0.0])
    assert f1_m0_empty.p_one_sided == 1.0 and f1_m0_empty.placeholder_p_used is True
    assert f1_m0_ties.p_one_sided == 1.0 and f1_m0_ties.placeholder_p_used is True

    holm_3 = holm_bonferroni_full_family([f1_5pos.p_one_sided, f1_m0_empty.p_one_sided, f1_m0_ties.p_one_sided])
    assert abs(holm_3[0] - (3.0 / 32.0)) < 1e-15
    assert holm_3[0] >= 0.05
    assert holm_3[1] == 1.0
    assert holm_3[2] == 1.0

    # End-to-end 3-candidate family adjudication proving placeholder M_cand=3 blocks false Level-1
    # AND preserves F2 subclause diagnostics + scientific_boundary_note (`P1-18`)!
    family_adj = adjudicate_candidate_family(
        [
            {
                "candidate_id": "CAND_1",
                "program_id": "Myeloid_P01",
                "lineage": "Myeloid",
                "subpop_enum": "All_Myeloid",
                "is_lineage_all": True,
                "delta_prop_identically_zero": True,
                "scientific_boundary_note": "All_Myeloid Delta_Prop == 0 boundary note",
                "source1_deltas": [0.4, 0.5],
                "source2_deltas": [0.6, 0.7, 0.8],
                "q_dt": [0.6, 0.7, 0.8],
                "q_dn": [0.05, -0.05, 0.05],
                "known_225857_lit_dir": True,
                "aux_support": "Dev_M3_Bound;GSE178318:n=6",
            },
            {
                "candidate_id": "CAND_2",
                "source1_deltas": [],
                "source2_deltas": [],
                "q_dt": [],
                "q_dn": [],
                "known_225857_lit_dir": False,
                "aux_support": "Dev_M3_Bound",
            },
            {
                "candidate_id": "CAND_3",
                "source1_deltas": [0.0, 0.0],
                "source2_deltas": [0.0],
                "q_dt": [],
                "q_dn": [],
                "known_225857_lit_dir": False,
                "aux_support": "Dev_M3_Bound",
            },
        ]
    )
    assert len(family_adj) == 3
    assert abs(family_adj[0].f1_holm_p - (3.0 / 32.0)) < 1e-15
    assert family_adj[0].f2_status == F2_STATUS_PASS
    assert family_adj[0].base_level == EVIDENCE_LEVEL_2B
    assert family_adj[0].evidence_level == f"{EVIDENCE_LEVEL_2B} {KNOWN_225857_LIT_DIR_SUFFIX}"
    assert "DUAL_POSITIVE_NOT_SIGNIFICANT" in family_adj[0].evidence_level
    assert "underpowered" not in family_adj[0].evidence_level.lower()
    assert family_adj[0].scientific_boundary_note == "All_Myeloid Delta_Prop == 0 boundary note"
    assert abs(family_adj[0].f2_sum_dt - 2.1) < 1e-12
    assert abs(family_adj[0].f2_median_dt - 0.7) < 1e-12
    assert family_adj[0].f2_n_dt_gt_abs_dn == 3
    assert family_adj[1].evidence_level == EVIDENCE_LEVEL_4A
    assert family_adj[2].evidence_level == EVIDENCE_LEVEL_4B

    # ------------------------------------------------------------------
    # 3. M0 `level1_structurally_reachable=False` MUST cap dual-positive Holm-sig F2_PASS at Level-2a (`P0-09`)!
    # ------------------------------------------------------------------
    # 6 all-positive pairs -> p_1s = 1/64 = 0.015625 < 0.05, 3 passing quartets -> Level-1 when reachable,
    # strictly capped at Level-2a ("4b") when level1_structurally_reachable=False!
    adj_reach = adjudicate_candidate_family(
        [
            {
                "candidate_id": "CAND_LVL1",
                "source1_deltas": [1.0, 1.1, 1.2],
                "source2_deltas": [0.9, 1.3, 1.4],
                "q_dt": [1.0, 1.2, 1.4],
                "q_dn": [0.05, -0.05, 0.02],
            }
        ],
        level1_structurally_reachable=True,
    )[0]
    assert adj_reach.base_level == EVIDENCE_LEVEL_1 and adj_reach.leaf_id == "4a"

    adj_all_tied_source = adjudicate_candidate_family([{
        "candidate_id": "CAND_TIED_SOURCE",
        "source1_deltas": [1.7763568394002505e-15],
        "source2_deltas": [1.0] * 5,
        "q_dt": [1.0] * 3,
        "q_dn": [0.1] * 3,
    }])[0]
    assert adj_all_tied_source.f1_holm_p == 1.0 / 32.0
    assert adj_all_tied_source.base_level == EVIDENCE_LEVEL_4F

    adj_capped = adjudicate_candidate_family(
        [
            {
                "candidate_id": "CAND_LVL1",
                "source1_deltas": [1.0, 1.1, 1.2],
                "source2_deltas": [0.9, 1.3, 1.4],
                "q_dt": [1.0, 1.2, 1.4],
                "q_dn": [0.05, -0.05, 0.02],
            }
        ],
        level1_structurally_reachable=False,
    )[0]
    assert adj_capped.base_level == EVIDENCE_LEVEL_2A
    assert adj_capped.leaf_id == "4b"
    assert adj_capped.level1_structurally_reachable is False
    assert adj_capped.f2_status == F2_STATUS_NE
    assert "M0_GATE_LEVEL1_STRUCTURALLY_UNREACHABLE" in adj_capped.f2_fail_reason

    # ------------------------------------------------------------------
    # 4. Explicit 12-case Hand-Derived Canonical Truth Table (`P1-13`, `#110` — hardcoded spec literals!)
    # ------------------------------------------------------------------
    hand_derived_cases = [
        # (s1, s2, p_holm, nq, f2_st, f2_nonpos, lvl1_ok, exp_branch, exp_leaf, exp_literal_level)
        ([0.0, 0.0], [0.0, 0.0, 0.0], 1.0, 3, F2_STATUS_FAIL, True, True, 1, "1a", "Level-4c [F2_FAIL_TUMOR_DIRECTION_NONPOSITIVE_IN_Q]"),
        ([1.0, 1.0], [1.0, 1.0, 1.0], 0.01, 3, F2_STATUS_FAIL, False, True, 1, "1b", "Level-4d [F2_BG_CRITERION_NOT_MET]"),
        ([], [], 1.0, 0, F2_STATUS_NE, False, True, 2, "2", "Level-4a [EXTERNAL_NO_ELIGIBLE_PAIRS]"),
        ([0.0], [0.0, 0.0], 1.0, 2, F2_STATUS_NE, False, True, 3, "3", "Level-4b [EXTERNAL_ALL_TIES_ZERO_SHIFT]"),
        ([0.8, 0.9], [1.0, 1.1, 1.2], 0.01, 3, F2_STATUS_PASS, False, True, 4, "4a", "Level-1 [DUAL_SOURCE_CONVERGENT_AND_BG_PASSED]"),
        ([0.8, 0.9], [1.0, 1.1, 1.2], 0.01, 2, F2_STATUS_NE, False, True, 4, "4b", "Level-2a [DUAL_POSITIVE_HOLM_PASS_F2_NE]"),
        ([0.8, 0.9], [1.0, 1.1, 1.2], 0.01, 4, F2_STATUS_PASS, False, False, 4, "4b", "Level-2a [DUAL_POSITIVE_HOLM_PASS_F2_NE]"),
        ([0.8, 0.9], [1.0, 1.1, 1.2], 0.05, 4, F2_STATUS_PASS, False, True, 4, "4c", "Level-2b [DUAL_POSITIVE_NOT_SIGNIFICANT]"),
        ([-0.5, -0.2], [0.0, 0.0], 1.0, 0, F2_STATUS_NE, False, True, 4, "4d", "Level-4e [DUAL_SOURCE_REVERSED_OR_NONPOSITIVE]"),
        ([0.8, 0.9], [-0.4, -0.3], 0.50, 0, F2_STATUS_NE, False, True, 4, "4e", "Level-4f [CROSS_SOURCE_DISCORDANT_OR_ONE_NONPOSITIVE]"),
        ([0.7, 0.8], [], 0.25, 0, F2_STATUS_NE, False, True, 5, "5a", "Level-2c [SINGLE_SOURCE_POSITIVE_ONLY]"),
        ([], [-0.6, -0.4], 1.0, 0, F2_STATUS_NE, False, True, 5, "5b", "Level-4g [SINGLE_SOURCE_REVERSED_OR_NONPOSITIVE]"),
    ]
    for s1, s2, p_h, nq, f2_st, f2_np, l1_ok, exp_b, exp_leaf, exp_lvl in hand_derived_cases:
        got = adjudicate_candidate_evidence_tree(
            source1_deltas=s1,
            source2_deltas=s2,
            f1_holm_p=p_h,
            n_quartet_ext=nq,
            f2_status=f2_st,
            f2_tumor_nonpositive=f2_np,
            level1_structurally_reachable=l1_ok,
        )
        assert (got.branch_hit_id, got.leaf_id, got.base_level) == (exp_b, exp_leaf, exp_lvl)
        assert got.to_dict()["base_level"] == exp_lvl
        assert got.to_dict()["evidence_level"] == exp_lvl
        assert str(adjudications_to_dataframe([got]).iloc[0]["evidence_level"]) == exp_lvl
        assert got.hits_count == 1

    # ------------------------------------------------------------------
    # 5. Exhaustive 3,000-point Boundary Grid verified against input-derived literal oracle (`P1-13`, `P1-26`)
    # ------------------------------------------------------------------
    source_profiles = {
        "empty": [],
        "all_zero": [0.0, 0.0],
        "pos": [0.5, 0.3],
        "zero_mean_nontie": [0.5, -0.5],
        "neg": [-0.4, -0.2],
    }
    f1_p_grid = [0.001, 0.049999999, 0.05, 0.25, 1.0]
    f2_grid = [
        (0, F2_STATUS_NE, False),
        (2, F2_STATUS_NE, False),
        (3, F2_STATUS_PASS, False),
        (3, F2_STATUS_FAIL, True),
        (3, F2_STATUS_FAIL, False),
        (5, F2_STATUS_PASS, False),
    ]
    lit_grid = [False, True]
    lvl1_grid = [True, False]

    observed_base_levels: set[str] = set()
    observed_leaves: set[str] = set()
    n_grid_checked = 0

    for (_k1, s1), (_k2, s2), p_holm, (nq, f2_st, f2_nonpos), lit_flag, lvl1_ok in itertools.product(
        source_profiles.items(),
        source_profiles.items(),
        f1_p_grid,
        f2_grid,
        lit_grid,
        lvl1_grid,
    ):
        res = adjudicate_candidate_evidence_tree(
            source1_deltas=s1,
            source2_deltas=s2,
            f1_holm_p=p_holm,
            n_quartet_ext=nq,
            f2_status=f2_st,
            f2_tumor_nonpositive=f2_nonpos,
            known_225857_lit_dir=lit_flag,
            level1_structurally_reachable=lvl1_ok,
        )
        exp_branch, exp_leaf, exp_base = _reference_expected_tree_outcome(
            s1=s1,
            s2=s2,
            p_holm=p_holm,
            nq=nq,
            f2_status=f2_st,
            f2_nonpos=f2_nonpos,
            lvl1_ok=lvl1_ok,
        )
        n_grid_checked += 1
        assert res.hits_count == 1
        assert (res.branch_hit_id, res.leaf_id, res.base_level) == (exp_branch, exp_leaf, exp_base)
        if not lvl1_ok:
            assert res.base_level != "Level-1 [DUAL_SOURCE_CONVERGENT_AND_BG_PASSED]"
        if lit_flag:
            assert res.evidence_level == f"{exp_base} [KNOWN_225857_LIT_DIR]"
        else:
            assert res.evidence_level == exp_base
            assert "[KNOWN_225857_LIT_DIR]" not in res.evidence_level

        observed_base_levels.add(res.base_level)
        observed_leaves.add(res.leaf_id)

    expected_literal_base_levels = {
        "Level-1 [DUAL_SOURCE_CONVERGENT_AND_BG_PASSED]",
        "Level-2a [DUAL_POSITIVE_HOLM_PASS_F2_NE]",
        "Level-2b [DUAL_POSITIVE_NOT_SIGNIFICANT]",
        "Level-2c [SINGLE_SOURCE_POSITIVE_ONLY]",
        "Level-4a [EXTERNAL_NO_ELIGIBLE_PAIRS]",
        "Level-4b [EXTERNAL_ALL_TIES_ZERO_SHIFT]",
        "Level-4c [F2_FAIL_TUMOR_DIRECTION_NONPOSITIVE_IN_Q]",
        "Level-4d [F2_BG_CRITERION_NOT_MET]",
        "Level-4e [DUAL_SOURCE_REVERSED_OR_NONPOSITIVE]",
        "Level-4f [CROSS_SOURCE_DISCORDANT_OR_ONE_NONPOSITIVE]",
        "Level-4g [SINGLE_SOURCE_REVERSED_OR_NONPOSITIVE]",
    }
    assert n_grid_checked == 5 * 5 * 5 * 6 * 2 * 2
    assert observed_base_levels == expected_literal_base_levels
    assert ALL_CANONICAL_BASE_EVIDENCE_LEVELS == expected_literal_base_levels
    assert len(observed_leaves) == 11


def test_f1_closed_tail_tie_inclusion_and_mc_fallback_determinism() -> None:
    """Verify exact closed-tail inclusion of equal T(eps) == T_obs, large-scale CP10k precision, & MC determinism."""
    res_tie = exact_sign_flip_test([1.0, 1.0, -1.0])
    assert abs(res_tie.p_one_sided - 0.5) < 1e-15
    assert abs(res_tie.p_two_sided - 1.0) < 1e-15
    assert abs(res_tie.p_binomial_one_sided - exact_binomial_sign_test_one_sided(2, 3)) < 1e-15
    assert abs(res_tie.p_binomial_one_sided - 0.5) < 1e-15

    # Shared P0 regression: large-magnitude CP10k contrast vector (~10^3-10^4) AND mixed `[5834.0, 6.4144e-12]`
    # dynamic-range vector (`#136`) — exact dyadic integer arithmetic prevents BOTH rounding loss & tolerance inflation!
    res_cp10k = exact_sign_flip_test([1190.476190476191, 2083.333333333333, 5833.333333333333])
    assert abs(res_cp10k.p_one_sided - 0.125) < 1e-15
    assert abs(res_cp10k.p_two_sided - 0.25) < 1e-15

    res_mixed_scale = exact_sign_flip_test([1190.0, 2083.0, 3000.0, 5834.0, 6.4144e-12])
    assert abs(res_mixed_scale.p_one_sided - 0.03125) < 1e-15
    assert abs(res_mixed_scale.p_two_sided - 0.0625) < 1e-15

    res_m1 = exact_sign_flip_test([0.5])
    assert abs(res_m1.p_one_sided - 0.5) < 1e-15
    assert abs(res_m1.p_two_sided - 1.0) < 1e-15

    deltas_22 = [0.2 + 0.05 * i for i in range(22)]
    mc1 = exact_sign_flip_test(deltas_22, mc_reps=2000, seed_tokens=("unit_test_22",))
    mc2 = exact_sign_flip_test(deltas_22, mc_reps=2000, seed_tokens=("unit_test_22",))
    assert mc1.method == "MONTE_CARLO_SIGN_FLIP"
    assert mc1.p_one_sided == mc2.p_one_sided
    assert mc1.p_two_sided == mc2.p_two_sided
    assert mc1.p_one_sided < 0.01


def test_f2_multiplicative_boundary_conditions_and_empty_table_headers() -> None:
    """Verify every individual clause of F2 + failed_subclauses + header-preserving empty DataFrames (`P2-02`)."""
    r_ne = evaluate_f2_quartets([1.0, 1.0], [0.0, 0.0])
    assert r_ne.f2_status == F2_STATUS_NE and r_ne.f2_passed is None and r_ne.f2_fail_reason == F2_FAIL_REASON_NE_LT3

    r_half = evaluate_f2_quartets([2.0, 2.0, 0.2, 0.2], [0.1, 0.1, 0.5, 0.5])
    assert r_half.sum_dt > 0 and r_half.median_dt > 0 and r_half.bg_ratio < 0.50
    assert r_half.n_dt_gt_abs_dn == 2 and r_half.f2_status == F2_STATUS_FAIL
    assert r_half.f2_fail_reason == F2_FAIL_REASON_BG_CRITERION
    assert "FRAC_DT_GT_ABS_DN_LE_50PCT" in r_half.failed_subclauses

    r_eq50 = evaluate_f2_quartets([1.0, 1.0, 1.0], [0.5, 0.5, 0.5])
    assert r_eq50.f2_status == F2_STATUS_FAIL and r_eq50.f2_fail_reason == F2_FAIL_REASON_BG_CRITERION
    assert "SUM_ABS_DN_GE_50PCT_SUM_DT" in r_eq50.failed_subclauses

    r_med0 = evaluate_f2_quartets([5.0, 0.0, -0.1], [0.0, 0.0, 0.0])
    assert r_med0.sum_dt > 0 and r_med0.median_dt <= 0.0
    assert r_med0.f2_status == F2_STATUS_FAIL and r_med0.f2_tumor_nonpositive is True
    assert r_med0.f2_fail_reason == F2_FAIL_REASON_TUMOR_NONPOS
    assert "MEDIAN_DT_NONPOSITIVE" in r_med0.failed_subclauses

    # Empty waterfall & adjudication frames MUST retain full named column headers (`P2-02`)!
    empty_wf_df = waterfall_results_to_dataframe([])
    assert len(empty_wf_df) == 0
    assert list(empty_wf_df.columns) == list(WATERFALL_FLAT_COLUMNS)

    empty_adj_df = adjudications_to_dataframe([])
    assert len(empty_adj_df) == 0
    assert list(empty_adj_df.columns) == list(ADJUDICATION_TABLE_COLUMNS)


def test_replicate_library_lesion_equal_aggregation_and_distinct_lesion_waterfall() -> None:
    """Verify replicate libraries within `lesion_uid` collapse BEFORE `(donor, tissue)` mean & waterfall counts (`P1-10`)."""
    def _mk_ls(lib_uid: str, tissue: str, lesion_uid: str, score: float) -> ConfirmatoryLesionScore:
        return ConfirmatoryLesionScore(
            library_uid=lib_uid,
            cohort_id="GSE315534",
            donor_uid="GSE315534::P1",
            tissue_type=tissue,
            lesion_uid=lesion_uid,
            lineage="Myeloid",
            subpop_enum="All_Myeloid",
            program_id="Myeloid_P01",
            status=CONF_SCORE_OK,
            score=score,
            n_lineage_cells=80,
            n_subpop_cells=80,
            n_valid_denom_cells=80,
            n_zero_denom_cells=0,
            subpop_prop=1.0,
            n_denom_genes=230,
        )

    def _mk_bag(lib_uid: str, tissue: str, lesion_uid: str) -> BagExpressionInput:
        return BagExpressionInput(
            cohort_id="GSE315534",
            donor_uid="GSE315534::P1",
            tissue_type=tissue,
            lesion_uid=lesion_uid,
            library_uid=lib_uid,
            lineage="Myeloid",
            barcodes=np.asarray([f"{lib_uid}_c{i}" for i in range(60)], dtype=object),
            genes=np.asarray(["G1", "G2"], dtype=object),
            matrix=sp.csr_matrix(np.ones((60, 2), dtype=np.float64)),
            value_scale="raw_counts",
            measured_genes=frozenset({"G1", "G2"}),
            is_eligible=True,
            bag_status="ELIGIBLE",
            mask_sha256="c" * 64,
        )

    # PT: 1 lesion (score 2.0)
    # LM: lesion L1 has TWO technical replicate libraries (12.0, 12.0), lesion L2 has ONE library (6.0).
    # True equal-lesion LM mean = (12.0 + 6.0)/2 = 9.0 -> D_T = 9.0 - 2.0 = 7.0!
    # Buggy library-weighted LM mean would be (12 + 12 + 6)/3 = 10.0 -> D_T = 8.0!
    scores = [
        _mk_ls("lib_pt", "PT", "PT_L1", 2.0),
        _mk_ls("lib_lm_1a", "LM", "LM_L1", 12.0),
        _mk_ls("lib_lm_1b", "LM", "LM_L1", 12.0),
        _mk_ls("lib_lm_2", "LM", "LM_L2", 6.0),
    ]
    bags = [
        _mk_bag("lib_pt", "PT", "PT_L1"),
        _mk_bag("lib_lm_1a", "LM", "LM_L1"),
        _mk_bag("lib_lm_1b", "LM", "LM_L1"),
        _mk_bag("lib_lm_2", "LM", "LM_L2"),
    ]
    agg = aggregate_confirmatory_scores_lesion_equal(scores, direction=1)
    assert agg["n_distinct_lesions_ok"] == 3
    assert abs(agg["donor_tissue_mean"][("GSE315534::P1", "LM")] - 9.0) < 1e-12
    assert abs(agg["tumor_pair_dt"]["GSE315534::P1"] - 7.0) < 1e-12

    wf = build_branched_waterfall_from_lesions(
        candidate_id="CAND_1",
        program_id="Myeloid_P01",
        lineage="Myeloid",
        subpop_enum="All_Myeloid",
        direction=1,
        cohort_scope="GSE315534",
        clinical_counts={"donors": 1, "tumor_pairs": 1, "quartets": 0, "donor_tissues": 2},
        traceable_counts={"donors": 1, "tumor_pairs": 1, "quartets": 0, "donor_tissues": 2},
        lineage_bags=bags,
        lesion_scores=scores,
    )
    assert wf.step3_pure_ge50_lesions == 3  # 3 distinct lesions, NOT 4 libraries!
    assert wf.step4_subpop_ge20_full_denom_lesions == 3
    assert abs(wf.branch_a_mu_all_pairs - 7.0) < 1e-12


def test_external_confirmatory_scorer_independent_denominators_and_patient_contrasts(repo_root) -> None:
    """Verify independent `g_conf_denom`/`g_sens_denom` resolution (`P1-17`), `All_<Lineage>` decomposition, & patient-level contrasts (`P1-18`)."""
    gate_axis = load_gate_axis_genes(repo_root / "configs" / "gate_axis_g_gate.txt", stage="M5_FREEZE")
    subpop_cfg = load_frozen_subpop_gates_config(repo_root / "configs" / "frozen_subpop_gates.yaml", stage="M5_FREEZE")

    # 1. Regression proof for P1-17: serialized candidate with ONLY `g_conf_denom` ("H1","P1") and `g_sens_denom` ("H1","H2","P1")
    # when caller supplies `hk200_genes=["H1"]` ONLY — sensitivity MUST still use ("H1","H2") and NEVER collapse to ("H1")!
    mye_markers = sorted(
        {
            g
            for ms in subpop_cfg["lineages"]["Myeloid"]["marker_sets"].values()
            for g in ms["markers"]
        }
    )
    hk_genes = [g for g in gate_axis if g not in mye_markers][:250]
    h1, h2 = hk_genes[0], hk_genes[1]
    prog_genes = [g for g in gate_axis if g not in mye_markers and g not in hk_genes][:30]
    all_genes = mye_markers + hk_genes + prog_genes
    g2i = {g: i for i, g in enumerate(all_genes)}

    def _make_bag(donor: str, tissue: str, prog_val: float, h2_val: float = 3.0, mac_cells: int = 30) -> BagExpressionInput:
        n_c = 60
        mat = np.zeros((n_c, len(all_genes)), dtype=np.float64)
        for g in hk_genes:
            mat[:, g2i[g]] = 3.0
        mat[:, g2i[h2]] = h2_val
        for g in prog_genes:
            mat[:, g2i[g]] = prog_val
        for g in ("C1QA", "C1QB", "C1QC", "CD68", "MRC1", "MSR1"):
            mat[:mac_cells, g2i[g]] = 20.0
        for g in ("FCN1", "S100A8", "S100A9", "S100A12", "VCAN"):
            mat[mac_cells:, g2i[g]] = 20.0
        return BagExpressionInput(
            cohort_id="GSE315534",
            donor_uid=donor,
            tissue_type=tissue,
            lesion_uid=f"{donor}::{tissue}::L1",
            library_uid=f"{donor}::{tissue}",
            lineage="Myeloid",
            barcodes=np.asarray([f"{donor}_{tissue}_C{i}" for i in range(n_c)], dtype=object),
            genes=np.asarray(all_genes, dtype=object),
            matrix=sp.csr_matrix(mat),
            value_scale="raw_counts",
            measured_genes=frozenset(all_genes),
            is_eligible=True,
            bag_status="ELIGIBLE",
            mask_sha256="a" * 64,
        )

    # Set H2=40.0 on LM so hk200=[H1] vs hk400=[H1,H2] produce strictly distinct LM sensitivity scores!
    bags = [_make_bag("D1", "PT", 4.0, h2_val=3.0, mac_cells=25), _make_bag("D1", "LM", 12.0, h2_val=40.0, mac_cells=40)]
    evals = {b.bag_key: evaluate_bag_subpopulations(b, all_genes, subpop_cfg) for b in bags}

    cand_serialized_denom_only = {
        "candidate_id": "CAND_DENOM",
        "program_id": "Myeloid_P01",
        "lineage": "Myeloid",
        "subpop_enum": "All_Myeloid",
        "direction": 1,
        "top_gene_weights": {g: 1.0 / 30.0 for g in prog_genes},
        "g_conf_denom": [h1, *prog_genes],
        "g_sens_denom": [h1, h2, *prog_genes],
        "known_225857_lit_dir": False,
    }
    bundle_p1_17 = score_frozen_candidate_on_external_bags(
        candidate=cand_serialized_denom_only,
        lineage_bags=bags,
        subpop_evals_by_bag_key=evals,
        hk200_genes=[h1],  # hk400_genes intentionally omitted!
    )
    assert bundle_p1_17.primary_lesion_scores[1].n_denom_genes == 31
    assert bundle_p1_17.sensitivity_lesion_scores[1].n_denom_genes == 32
    assert bundle_p1_17.primary_lesion_scores[1].score != bundle_p1_17.sensitivity_lesion_scores[1].score

    # Conflicting caller panel MUST raise ValueError!
    with pytest.raises(ValueError, match="conflicts with frozen g_sens_denom"):
        score_frozen_candidate_on_external_bags(
            candidate=cand_serialized_denom_only,
            lineage_bags=bags,
            subpop_evals_by_bag_key=evals,
            hk200_genes=[h1],
            hk400_genes=[h1],  # missing H2!
        )

    # 2. Full 200/250 panel + All_Myeloid decomposition + patient-keyed Delta_State / Delta_Prop table (`P1-18`)
    hk200 = hk_genes[:200]
    hk400 = hk_genes[:250]
    cand = {
        "candidate_id": "CAND_1",
        "program_id": "Myeloid_P01",
        "lineage": "Myeloid",
        "subpop_enum": "All_Myeloid",
        "direction": 1,
        "top_gene_weights": {g: 1.0 / 30.0 for g in prog_genes},
        "hk200_genes": hk200,
        "hk400_genes": hk400,
        "known_225857_lit_dir": False,
    }
    bundle = score_frozen_candidate_on_external_bags(
        candidate=cand,
        lineage_bags=bags,
        subpop_evals_by_bag_key=evals,
    )
    assert bundle.is_lineage_all is True
    assert bundle.delta_prop_identically_zero is True
    assert "Delta_Prop == 0" in bundle.scientific_boundary_note
    assert bundle.primary_patient_agg["tumor_pair_dt"]["D1"] > 0.0

    decomp = build_external_subpop_decomposition_table(
        candidates=[cand],
        lineage_bags_by_lineage={"Myeloid": bags},
        subpop_evals_by_bag_key=evals,
        panel_mode=PANEL_MODE_PRIMARY_HK200,
        subpop_cfg=subpop_cfg,
    )
    all_row = decomp[decomp["subpop_enum"] == "All_Myeloid"].iloc[0]
    assert bool(all_row["delta_prop_identically_zero"]) is True
    assert float(all_row["mean_delta_prop_LM_minus_PT"]) == 0.0
    assert set(decomp["subpop_enum"].tolist()) == {"All_Myeloid", "Macrophage_Core", "Monocyte_Core", "cDC_Core"}

    pt_table = build_patient_level_state_prop_contrasts_table(
        candidates=[cand],
        lineage_bags_by_lineage={"Myeloid": bags},
        subpop_evals_by_bag_key=evals,
    )
    assert list(pt_table.columns) == [c for c, _ in PATIENT_STATE_PROP_COLUMNS]
    pt_all = pt_table[(pt_table["subpop_enum"] == "All_Myeloid") & (pt_table["panel_mode"] == PANEL_MODE_PRIMARY_HK200)].iloc[0]
    assert pt_all["donor_uid"] == "D1"
    assert abs(float(pt_all["signed_D_T"]) - bundle.primary_patient_agg["tumor_pair_dt"]["D1"]) < 1e-12
    assert float(pt_all["delta_prop_LM_minus_PT"]) == 0.0
    pt_mac = pt_table[(pt_table["subpop_enum"] == "Macrophage_Core") & (pt_table["panel_mode"] == PANEL_MODE_PRIMARY_HK200)].iloc[0]
    # Macrophage proportion increased from 25/60 to 40/60 -> Delta_Prop = +0.25!
    assert abs(float(pt_mac["delta_prop_LM_minus_PT"]) - ((40.0 - 25.0) / 60.0)) < 1e-12

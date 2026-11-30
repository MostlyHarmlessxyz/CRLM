"""Test 12 (M3): NMF sigma_f expression unscaling, gate-gene disjointness, scope fallback, hk200 hard stop, and strict L-R denom.

Covers V2.7 Master Specification §2.1, §3.1, Part 03, Part 06 §2.2, and Test 12
(`test_nmf_expr_unscaling_subpop_disjoint_and_lr_denom`):
1. Exact `v=(1, 1), sigma_1=(1, 10), sigma_2=(10, 1)` NMF unscaling counterexample:
   - Naive scaled-space cosine is `0.2 / 1.01 ~= 0.19802`.
   - Unscaling via `unscale_nmf_factor_to_expr(h_scaled, sigma_f)` recovers exact cosine `1.000` (`> 0.999999`),
     and `align_and_synthesize_cross_fold_programs` matches all 5 folds cleanly!
2. Gate-gene exclusion & canonical `SubpopulationSpec` invariants:
   - `discover_consensus_nmf_programs_for_lineage` & `sample_fold_cells_balanced` strictly exclude
     all lineage gate-exclusion genes (`Part 03 §2.2`), `MT-*`, `RPS*/RPL*`, `HBA*/HBB*`, and V(D)J
     variable segments so discovered `P_p` is 100% disjoint from gate genes.
   - `configs/frozen_subpop_gates.yaml` matches canonical enum names, ranks `1..5`, three-valued
     `UNKNOWN`/`SUBPOP_UNMEASURABLE`, and `>= 0.20` sibling margin (`subpop_ambiguous`).
3. Scope Binding Closure Rules (Branches A / B / C1 / C2 + `Z_Q == +inf` tie-break + `Z_Q(0,0)==0.0`):
   - Branch A (`V_r = empty`) discards cleanly.
   - Branch B (`|V_r| == 1`) binds unique scope & sets direction.
   - Branch C1 (`|Q_cap| >= 5`): `All_<Lineage>` preference within `0.15` when `max Z_Q < +inf`,
     and total-order `(Z_Q, mean_u, -priority_rank)` breaking multiple `+inf` ties uniquely.
   - Branch C2 (`|Q_cap| < 5`): NEVER compares `Z_Q` across different patient sets; selects minimum
     static `priority_rank(G)` from `V_r`.
4. `hk200` step-down & `< 200` candidate hard stop `REFERENCE_PANEL_INSUFFICIENT_CANDIDATES`:
   - 199 eligible candidates (plus barred gate/program/RPS/HSP genes) -> `REFERENCE_PANEL_INSUFFICIENT_CANDIDATES`
     with empty panels (zero padding/shrinking!).
   - 250 eligible candidates at `10%` -> `OK_HK200_PARTIAL_SENSITIVITY` (200 / 250).
   - `>= 400` eligible at `25%` -> stops at `0.25`, returns `OK_HK200_AND_HK400` sorted ascending by `Instab(g)`.
5. Strict-Denom L-R Scorer (`score_lr_axis_strict_denom`):
   - Complete frozen denominator `G_lr_denom(a) = hk200 U L U R` computes exact linear CP10k geometric mean.
   - Missing ANY 1 `hk200` reference gene returns `NaN` + `LR_SCORE_NE_INCOMPLETE_DENOM` with
     `used_single_lib_fallback=False` (eliminating `100 -> 50` single-library fallback artifact!).
6. Companion checks: deterministic M4 NES linkage, Dev 5-gate rehearsal tie retention in F2, and
   M3 startup sandbox guard with ZERO eager file reads before `assert_stage_sandbox_active("M3")`.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import numpy as np
import pandas as pd
import scipy.sparse as sp

from crlm_v2.biology.dev_attrition_rehearsal import (
    CANONICAL_JOINTDEV_OUTER_FOLDS,
    NES_STATUS_MISSING_OR_INCOMPLETE,
    NES_STATUS_OK,
    check_known_225857_lit_dir,
    compute_program_attribution_nes,
    rank_lineage_candidates_preview,
    rehearse_dev_five_gate_attrition,
)
from crlm_v2.biology.program_discovery_nmf import (
    DiscoveredStableProgram,
    FoldNMFConsensusResult,
    SCOPE_STATUS_BOUND,
    SCOPE_STATUS_DISCARDED,
    ScopeBindingResult,
    ScopeDevEvaluation,
    align_and_synthesize_cross_fold_programs,
    bind_unique_scope_for_program,
    compute_z_q,
    cosine_similarity,
    deterministic_cosine_kmedoids,
    discover_consensus_nmf_programs_for_lineage,
    evaluate_program_scope_on_dev,
    run_within_fold_consensus_nmf,
    sample_fold_cells_balanced,
    unscale_nmf_factor_to_expr,
)
from crlm_v2.biology.reference_panel_hk import (
    CONF_SCORE_OK,
    ConfirmatoryLesionScore,
    HK_DIAGNOSTIC_ROLE,
    HK_STATUS_INSUFFICIENT,
    HK_STATUS_OK_400,
    HK_STATUS_OK_PARTIAL_SENS,
    LR_SCORE_NE_INCOMPLETE_DENOM,
    LR_SCORE_NE_LOW_SUBPOP,
    LR_SCORE_NE_ZERO_DENOM,
    LR_SCORE_OK,
    LibraryExpressionMatrix,
    aggregate_confirmatory_scores_by_patient,
    build_hk_reference_panels,
    score_confirmatory_program_lesion,
    score_lr_axis_strict_denom,
    select_hk_panels_from_gene_stats,
)
from crlm_v2.biology.subpop_spec import (
    CANONICAL_SUBPOP_ENUMS,
    FROZEN_SUBPOP_PRIORITY_RANKS,
    SUBPOP_AMBIGUOUS,
    SUBPOP_MEASURABLE,
    SUBPOP_UNMEASURABLE,
    build_subpop_specs,
    evaluate_bag_subpopulations,
    get_gate_exclusion_genes,
    get_subpop_scientific_boundary_note,
    load_frozen_subpop_gates_config,
)
from crlm_v2.encoders.fold_pca import BagExpressionInput, is_excluded_train_axis_gene
from crlm_v2.infra.determinism import SEED32_MAX, derive_seed32, make_numpy_rng


def _make_scope_eval(
    *,
    program_id: str,
    lineage: str,
    subpop_enum: str,
    priority_rank: int,
    quartet_dt: dict[str, float],
    quartet_dn: dict[str, float],
    dev_mean_raw: float = 0.5,
    is_valid: bool = True,
) -> ScopeDevEvaluation:
    q_donors = tuple(sorted(quartet_dt.keys()))
    u_vec = [quartet_dt[d] - abs(quartet_dn[d]) for d in q_donors]
    sum_dt = float(sum(quartet_dt.values()))
    sum_abs_dn = float(sum(abs(v) for v in quartet_dn.values()))
    return ScopeDevEvaluation(
        program_id=program_id,
        lineage=lineage,
        subpop_enum=subpop_enum,
        priority_rank=priority_rank,
        is_valid=is_valid,
        fail_reasons=() if is_valid else ("SYNTH_FAIL",),
        direction=(1 if dev_mean_raw > 0 else -1) if is_valid else None,
        dev_paired_mean_raw=dev_mean_raw,
        mean_245_raw=dev_mean_raw,
        mean_164_raw=dev_mean_raw,
        n_pairs_245=5,
        n_pairs_164=len(q_donors),
        n_pairs_total=5 + len(q_donors),
        n_nontie_pairs=5 + len(q_donors),
        nontie_concordance=0.90,
        quartet_donors=q_donors,
        n_quartet_total=len(q_donors),
        n_quartet_164=len(q_donors),
        quartet_dt_by_donor=dict(quartet_dt),
        quartet_dn_by_donor=dict(quartet_dn),
        sum_dt_q=sum_dt,
        sum_abs_dn_q=sum_abs_dn,
        bg_ratio_q=(sum_abs_dn / sum_dt) if sum_dt > 0 else float("nan"),
        z_q_own=compute_z_q(u_vec) if len(u_vec) >= 2 else float("nan"),
        rho_depth=0.05,
        rho_ribo=0.02,
        rho_hsp=-0.03,
    )


def test_nmf_expr_unscaling_subpop_disjoint_and_lr_denom(repo_root: Path) -> None:
    """Canonical Test 12: sigma_f unscaling (0.198 -> 1.000), gate disjointness, <5 cap fallback, hk200 stop, L-R NE."""
    # =========================================================================
    # 1. Exact v=(1,1), sigma_1=(1,10), sigma_2=(10,1) sigma_f unscaling counterexample
    # =========================================================================
    v_true = np.array([1.0, 1.0], dtype=np.float64)
    sigma_1 = np.array([1.0, 10.0], dtype=np.float64)
    sigma_2 = np.array([10.0, 1.0], dtype=np.float64)

    # In scaled space X_f^{scaled} = X_f diag(sigma_f^{-1}), factor loadings scale by 1 / sigma_f
    h1_scaled = v_true / sigma_1  # (1.0, 0.1)
    h2_scaled = v_true / sigma_2  # (0.1, 1.0)
    cos_scaled_naive = cosine_similarity(h1_scaled, h2_scaled)
    assert abs(cos_scaled_naive - (0.2 / 1.01)) < 1e-12
    assert abs(cos_scaled_naive - 0.19801980198019803) < 1e-12

    # Unscale back to original log1p_cp10k expression coordinates BEFORE cross-fold alignment
    w1_expr = unscale_nmf_factor_to_expr(h1_scaled, sigma_1, l1_normalize=True)
    w2_expr = unscale_nmf_factor_to_expr(h2_scaled, sigma_2, l1_normalize=True)
    assert np.allclose(w1_expr, np.array([0.5, 0.5]), atol=1e-12)
    assert np.allclose(w2_expr, np.array([0.5, 0.5]), atol=1e-12)
    cos_unscaled = cosine_similarity(w1_expr, w2_expr)
    assert cos_unscaled > 0.999999
    assert abs(cos_unscaled - 1.0) < 1e-12

    # Verify 5-fold Hungarian synthesis with heterogeneous fold sigmas matches 5/5 folds cleanly
    gate_genes_small = [f"G_{i:02d}" for i in range(1, 36)]
    sigmas_5 = [
        np.concatenate([[1.0, 10.0], np.ones(33)]),
        np.concatenate([[10.0, 1.0], np.ones(33)]),
        np.concatenate([[2.0, 5.0], np.ones(33)]),
        np.concatenate([[8.0, 0.5], np.ones(33)]),
        np.concatenate([[0.5, 4.0], np.ones(33)]),
    ]
    v_full = np.zeros(35, dtype=np.float64)
    v_full[:30] = np.linspace(3.0, 1.0, 30)
    fold_results_5 = []
    for fid, sig in enumerate(sigmas_5):
        h_sc = v_full / sig
        w_ex = unscale_nmf_factor_to_expr(h_sc, sig, l1_normalize=True)
        fold_results_5.append(
            FoldNMFConsensusResult(
                lineage="T_NK",
                fold_id=fid,
                n_sampled_cells=100,
                n_donors_in_fold=20,
                hvg_genes=tuple(gate_genes_small),
                sigma_f=sig,
                n_raw_components=20,
                n_after_outlier_filter=20,
                n_clusters_retained=1,
                cluster_silhouettes=(0.95,),
                scaled_consensus_factors=h_sc[np.newaxis, :],
                expr_unscaled_weights_hvg=w_ex[np.newaxis, :],
                expr_unscaled_weights_gate=w_ex[np.newaxis, :],
            )
        )
    progs_5 = align_and_synthesize_cross_fold_programs(
        fold_results_5,
        gate_genes_small,
        lineage="T_NK",
        min_cross_fold_cosine=0.75,
        top_n_genes=30,
    )
    assert len(progs_5) == 1
    assert progs_5[0].min_cross_fold_cosine > 0.999999
    assert len(progs_5[0].top_genes) == 30
    assert abs(sum(progs_5[0].top_gene_weights.values()) - 1.0) < 1e-12

    # P1-8: End-to-end production NMF (`run_within_fold_consensus_nmf` -> `align_and_synthesize_cross_fold_programs`)
    #       under deliberately flipped per-gene sigma_f across Fold 0 vs Folds 1..4!
    #       Target Program A (genes 0..29, uniform 2.0) is identical in original log1p_cp10k across all 5 folds,
    #       while nuisance Factor B inflates sigma_f on genes 15..29 in Fold 0 vs genes 0..14 in Folds 1..4.
    #       Production unscaled matching recovers Program A across 5/5 folds (cos > 0.90), while omitting
    #       `* sigma_f` (matching raw scaled factors) collapses cosine below 0.75 and fails to match Program A!
    e2e_genes = [f"E2E_{i:02d}" for i in range(1, 41)]
    e2e_fold_results: list[FoldNMFConsensusResult] = []
    e2e_raw_scaled_results: list[FoldNMFConsensusResult] = []
    for fid in range(5):
        rng_f = make_numpy_rng("test12_p18_sigma_flip", "T_NK", fid)
        x_fold = np.zeros((160, 40), dtype=np.float64)
        # Program A (shared 30-gene biological factor across all 5 folds, uniform amplitude 2.0)
        x_fold[:80, :30] = 2.0 + rng_f.uniform(0.0, 0.05, size=(80, 30))
        # Factor B flips which half of Program A has ~8x larger sigma_f (anchored by genes 30..34)
        if fid == 0:
            x_fold[80:120, 15:35] = 20.0 + rng_f.uniform(0.0, 0.1, size=(40, 20))
        else:
            x_fold[80:120, :15] = 20.0 + rng_f.uniform(0.0, 0.1, size=(40, 15))
            x_fold[80:120, 30:35] = 20.0 + rng_f.uniform(0.0, 0.1, size=(40, 5))
        # Factor C (anchored by genes 35..39)
        x_fold[120:160, 35:40] = 5.0 + rng_f.uniform(0.0, 0.05, size=(40, 5))

        fr = run_within_fold_consensus_nmf(
            x_fold,
            e2e_genes,
            e2e_genes,
            lineage="T_NK",
            fold_id=fid,
            n_donors_in_fold=10,
            n_components=3,
            n_restarts=8,
            max_iter=400,
            min_within_fold_silhouette=0.70,
        )
        if fid == 0:
            fold_kwargs = dict(
                lineage="T_NK", fold_id=fid, n_donors_in_fold=10,
                n_components=3, n_restarts=8, max_iter=400,
            )
            serial = run_within_fold_consensus_nmf(sp.csr_matrix(x_fold), e2e_genes, e2e_genes, **fold_kwargs)
            parallel = run_within_fold_consensus_nmf(
                sp.csr_matrix(x_fold), e2e_genes, e2e_genes, n_workers=2, **fold_kwargs,
            )
            assert parallel.cluster_silhouettes == serial.cluster_silhouettes
            for attr in ("sigma_f", "scaled_consensus_factors", "expr_unscaled_weights_gate"):
                assert getattr(parallel, attr).tobytes() == getattr(serial, attr).tobytes()
        e2e_fold_results.append(fr)
        # Construct an ablated copy using L1-normalized RAW scaled consensus factors (NO `* sigma_f`!)
        raw_norm = fr.scaled_consensus_factors / np.maximum(
            np.sum(fr.scaled_consensus_factors, axis=1, keepdims=True), 1e-12
        )
        e2e_raw_scaled_results.append(
            FoldNMFConsensusResult(
                lineage=fr.lineage,
                fold_id=fr.fold_id,
                n_sampled_cells=fr.n_sampled_cells,
                n_donors_in_fold=fr.n_donors_in_fold,
                hvg_genes=fr.hvg_genes,
                sigma_f=fr.sigma_f,
                n_raw_components=fr.n_raw_components,
                n_after_outlier_filter=fr.n_after_outlier_filter,
                n_clusters_retained=fr.n_clusters_retained,
                cluster_silhouettes=fr.cluster_silhouettes,
                scaled_consensus_factors=fr.scaled_consensus_factors,
                expr_unscaled_weights_hvg=raw_norm,
                expr_unscaled_weights_gate=raw_norm,
            )
        )

    progs_unscaled = align_and_synthesize_cross_fold_programs(
        e2e_fold_results,
        e2e_genes,
        lineage="T_NK",
        min_cross_fold_cosine=0.75,
        top_n_genes=30,
    )
    progs_raw_no_unscale = align_and_synthesize_cross_fold_programs(
        e2e_raw_scaled_results,
        e2e_genes,
        lineage="T_NK",
        min_cross_fold_cosine=0.75,
        top_n_genes=30,
    )
    target_prog_a = set(e2e_genes[:30])
    matched_a_unscaled = [p for p in progs_unscaled if set(p.top_genes) == target_prog_a]
    matched_a_raw = [p for p in progs_raw_no_unscale if set(p.top_genes) == target_prog_a]
    assert len(matched_a_unscaled) == 1, f"Expected production sigma_f unscaling to recover Program A, got {progs_unscaled}"
    assert matched_a_unscaled[0].min_cross_fold_cosine > 0.90
    assert len(matched_a_raw) == 0, "Omitting * sigma_f must FAIL to match flipped-sigma Program A across folds!"

    # P1-2: Strict 5-fold enforcement (<5 folds or expected_n_folds != 5 raises ValueError) & <30 core genes dropped
    with pytest.raises(ValueError, match="exact 5"):
        align_and_synthesize_cross_fold_programs(
            fold_results_5[:4],
            gate_genes_small,
            lineage="T_NK",
            min_cross_fold_cosine=0.75,
            top_n_genes=30,
        )
    with pytest.raises(ValueError, match="expected_n_folds == 5"):
        align_and_synthesize_cross_fold_programs(
            fold_results_5[:4],
            gate_genes_small,
            lineage="T_NK",
            expected_n_folds=4,
            min_cross_fold_cosine=0.75,
            top_n_genes=30,
        )
    v_sparse20 = np.zeros(35, dtype=np.float64)
    v_sparse20[:20] = 1.0 / 20.0
    sparse20_folds = [
        FoldNMFConsensusResult(
            lineage="T_NK",
            fold_id=fid,
            n_sampled_cells=100,
            n_donors_in_fold=20,
            hvg_genes=tuple(gate_genes_small),
            sigma_f=np.ones(35, dtype=np.float64),
            n_raw_components=20,
            n_after_outlier_filter=20,
            n_clusters_retained=1,
            cluster_silhouettes=(0.95,),
            scaled_consensus_factors=v_sparse20[np.newaxis, :],
            expr_unscaled_weights_hvg=v_sparse20[np.newaxis, :],
            expr_unscaled_weights_gate=v_sparse20[np.newaxis, :],
        )
        for fid in range(5)
    ]
    assert (
        align_and_synthesize_cross_fold_programs(
            sparse20_folds,
            gate_genes_small,
            lineage="T_NK",
            min_cross_fold_cosine=0.75,
            top_n_genes=30,
        )
        == []
    )

    # =========================================================================
    # 2. P_p strictly excludes ALL lineage gate-exclusion genes & frozen subpop enum checks
    # =========================================================================
    subpop_cfg = load_frozen_subpop_gates_config(
        repo_root / "configs" / "frozen_subpop_gates.yaml",
        stage="M3",
        repo_root=repo_root,
    )
    specs = build_subpop_specs(subpop_cfg)
    for lin, expected_enums in CANONICAL_SUBPOP_ENUMS.items():
        assert specs[lin].subpop_enums == expected_enums
        assert dict(specs[lin].priority_ranks) == dict(FROZEN_SUBPOP_PRIORITY_RANKS[lin])
        assert "Delta_Prop == 0" in get_subpop_scientific_boundary_note(lin, expected_enums[0])

    # Synthetic 5-fold bags containing strong lineage gate genes + MT/RPS/HBA/VDJ + 40 real program genes
    tnk_gate_excl = sorted(get_gate_exclusion_genes("T_NK", subpop_cfg))
    banned_extra = ["MT-CO1", "RPS6", "RPL13", "HBA1", "HBB", "IGHV1-2", "TRBV7-2"]
    signal_genes = [f"SIG_{i:02d}" for i in range(1, 41)]
    synth_gate_axis = sorted(set(tnk_gate_excl + banned_extra + signal_genes))
    g2i_s = {g: i for i, g in enumerate(synth_gate_axis)}
    rng_s = make_numpy_rng("test12_synth_nmf", "T_NK")

    synth_bags: list[BagExpressionInput] = []
    donors_10 = [f"SYN::D{i:02d}" for i in range(1, 11)]
    for d in donors_10:
        for tissue in ("PT", "LM"):
            n_c = 60
            counts = np.zeros((n_c, len(synth_gate_axis)), dtype=np.float64)
            # Make gate-exclusion and barred genes HUGE variance to prove they are strictly excluded!
            for g in tnk_gate_excl + banned_extra:
                counts[:, g2i_s[g]] = rng_s.integers(0, 50, size=n_c)
            # Two clean non-overlapping biological programs in signal_genes
            for c in range(n_c):
                if c < 30:
                    for g in signal_genes[:20]:
                        counts[c, g2i_s[g]] = 15.0 + float(rng_s.integers(0, 4))
                    for g in signal_genes[20:]:
                        counts[c, g2i_s[g]] = 1.0
                else:
                    for g in signal_genes[:20]:
                        counts[c, g2i_s[g]] = 1.0
                    for g in signal_genes[20:]:
                        counts[c, g2i_s[g]] = 15.0 + float(rng_s.integers(0, 4))
            synth_bags.append(
                BagExpressionInput(
                    cohort_id="SYN",
                    donor_uid=d,
                    tissue_type=tissue,
                    lesion_uid=f"{d}::{tissue}::L1",
                    library_uid=f"{d}::{tissue}",
                    lineage="T_NK",
                    barcodes=np.asarray([f"{d}_{tissue}_{c:03d}" for c in range(n_c)], dtype=object),
                    genes=np.asarray(synth_gate_axis, dtype=object),
                    matrix=sp.csr_matrix(counts),
                    value_scale="raw_counts",
                    measured_genes=frozenset(synth_gate_axis),
                    is_eligible=True,
                )
            )

    outer_folds_5 = [
        {
            "outer_fold": f,
            "train_donors": [d for i, d in enumerate(donors_10) if i // 2 != f],
            "test_donors": [d for i, d in enumerate(donors_10) if i // 2 == f],
        }
        for f in range(5)
    ]

    # Verify sample_fold_cells_balanced excludes ALL gate and barred genes
    X_cand, cand_genes, _cell_donors = sample_fold_cells_balanced(
        [b for b in synth_bags if b.donor_uid in set(outer_folds_5[0]["train_donors"])],
        synth_gate_axis,
        lineage="T_NK",
        fold_id=0,
        subpop_cfg=subpop_cfg,
    )
    assert X_cand.shape[0] > 0
    assert set(cand_genes).isdisjoint(set(tnk_gate_excl))
    assert not any(is_excluded_train_axis_gene(g) for g in cand_genes)
    assert set(cand_genes) == set(signal_genes)

    # Full 5-fold discovery using derive_seed32("nmf_run") & derive_seed32("kmedoids")
    discovered_a, _ = discover_consensus_nmf_programs_for_lineage(
        synth_bags,
        outer_folds_5,
        synth_gate_axis,
        lineage="T_NK",
        subpop_cfg=subpop_cfg,
        n_hvg=40,
        n_components=2,
        n_restarts=6,
        max_iter=300,
        min_within_fold_silhouette=0.70,
        min_cross_fold_cosine=0.75,
        top_n_genes=30,
    )
    discovered_b, _ = discover_consensus_nmf_programs_for_lineage(
        synth_bags,
        outer_folds_5,
        synth_gate_axis,
        lineage="T_NK",
        subpop_cfg=subpop_cfg,
        n_hvg=40,
        n_components=2,
        n_restarts=6,
        max_iter=300,
        min_within_fold_silhouette=0.70,
        min_cross_fold_cosine=0.75,
        top_n_genes=30,
    )
    assert len(discovered_a) >= 1
    assert [p.top_genes for p in discovered_a] == [p.top_genes for p in discovered_b]
    for prog in discovered_a:
        assert set(prog.top_genes).isdisjoint(set(tnk_gate_excl))
        assert not any(is_excluded_train_axis_gene(g) for g in prog.top_genes)
        assert abs(sum(prog.top_gene_weights.values()) - 1.0) < 1e-12

    # P1-1: Verify <50-cell pure bags (`is_eligible=False`) ARE pooled into NMF discovery (Part 03 §3.1)
    low_count_bag = BagExpressionInput(
        cohort_id="SYN",
        donor_uid=donors_10[0],
        tissue_type="NC",
        lesion_uid=f"{donors_10[0]}::NC::L1",
        library_uid=f"{donors_10[0]}::NC",
        lineage="T_NK",
        barcodes=np.asarray([f"LC_{c:02d}" for c in range(25)], dtype=object),
        genes=np.asarray(synth_gate_axis, dtype=object),
        matrix=sp.csr_matrix(np.ones((25, len(synth_gate_axis)), dtype=np.float64)),
        value_scale="raw_counts",
        measured_genes=frozenset(synth_gate_axis),
        is_eligible=False,  # <50 cells, yet pure lineage cells MUST be pooled into NMF!
    )
    _, f_res_with_low = discover_consensus_nmf_programs_for_lineage(
        [*synth_bags, low_count_bag],
        outer_folds_5,
        synth_gate_axis,
        lineage="T_NK",
        subpop_cfg=subpop_cfg,
        n_hvg=40,
        n_components=2,
        n_restarts=2,
        max_iter=100,
        min_within_fold_silhouette=0.70,
        min_cross_fold_cosine=0.75,
        top_n_genes=30,
    )
    # donors_10[0] is in train_donors for folds 1..4 -> those folds MUST gain +25 sampled cells!
    assert f_res_with_low[1].n_sampled_cells == (8 * 2 * 60 + 25)

    # P0-3: Tight outlier cosine filter rejecting all noisy components MUST NOT reinstate rejected outliers
    rng_noise = make_numpy_rng("test12_p03_outlier", "T_NK")
    x_noisy = rng_noise.uniform(0.1, 5.0, size=(60, 40))
    fr_outlier_drop = run_within_fold_consensus_nmf(
        x_noisy,
        signal_genes,
        signal_genes,
        lineage="T_NK",
        fold_id=0,
        n_donors_in_fold=5,
        n_components=4,
        n_restarts=4,
        max_iter=100,
        outlier_cosine_dist_max=1e-6,
    )
    assert fr_outlier_drop.n_after_outlier_filter < max(2, 4)
    assert fr_outlier_drop.n_clusters_retained == 0
    assert fr_outlier_drop.expr_unscaled_weights_gate.shape[0] == 0

    # Verify subpop sibling margin >= 0.20 routes narrow margin to subpop_ambiguous
    mye_markers = sorted(
        {g for ms in subpop_cfg["lineages"]["Myeloid"]["marker_sets"].values() for g in ms["markers"]}
    )
    mye_bg = [f"BG_{i:02d}" for i in range(1, 21)]
    mye_all = mye_markers + mye_bg
    mye_g2i = {g: i for i, g in enumerate(mye_all)}
    mye_counts = np.ones((3, len(mye_all)), dtype=np.float64)
    # Cell 0: clear Macrophage (lead >> 0.20)
    for g in subpop_cfg["lineages"]["Myeloid"]["marker_sets"]["Macrophage"]["markers"]:
        mye_counts[0, mye_g2i[g]] = 40.0
    # Cell 1: Macrophage and Monocyte nearly tied (margin < 0.20 -> subpop_ambiguous)
    for g in subpop_cfg["lineages"]["Myeloid"]["marker_sets"]["Macrophage"]["markers"]:
        mye_counts[1, mye_g2i[g]] = 20.0
    for g in subpop_cfg["lineages"]["Myeloid"]["marker_sets"]["Monocyte"]["markers"]:
        mye_counts[1, mye_g2i[g]] = 19.0
    # Cell 2: clear Monocyte
    for g in subpop_cfg["lineages"]["Myeloid"]["marker_sets"]["Monocyte"]["markers"]:
        mye_counts[2, mye_g2i[g]] = 40.0

    mye_bag = BagExpressionInput(
        cohort_id="SYN",
        donor_uid="SYN::D1",
        tissue_type="PT",
        lesion_uid="SYN::D1::PT::L1",
        library_uid="SYN::D1::PT",
        lineage="Myeloid",
        barcodes=np.asarray(["C0", "C1", "C2"], dtype=object),
        genes=np.asarray(mye_all, dtype=object),
        matrix=sp.csr_matrix(mye_counts),
        value_scale="raw_counts",
        measured_genes=frozenset(mye_all),
        is_eligible=True,
    )
    ev_mye = evaluate_bag_subpopulations(mye_bag, mye_all, subpop_cfg)
    assert ev_mye.gate_result.disjoint_labels.tolist() == ["Macrophage_Core", SUBPOP_AMBIGUOUS, "Monocyte_Core"]
    assert ev_mye.n_subpop_ambiguous == 1
    assert ev_mye.subpop_proportions["All_Myeloid"] == 1.0

    # =========================================================================
    # 3. Scope Binding Closure Rules (A / B / C1 / C2 + Z_Q = +inf tie-break + Z_Q(0,0)=0.0)
    # =========================================================================
    assert compute_z_q([0.0, 0.0, 0.0, 0.0, 0.0]) == 0.0
    assert compute_z_q([2.0, 2.0, 2.0, 2.0, 2.0]) == math.inf
    assert compute_z_q([-2.0, -2.0, -2.0, -2.0, -2.0]) == -math.inf

    # Branch A: empty V_r -> discarded cleanly
    bind_a = bind_unique_scope_for_program(
        program_id="T_NK_P01",
        lineage="T_NK",
        scope_evaluations={
            "All_T_NK": _make_scope_eval(
                program_id="T_NK_P01",
                lineage="T_NK",
                subpop_enum="All_T_NK",
                priority_rank=1,
                quartet_dt={"D1": 0.1},
                quartet_dn={"D1": 0.2},
                is_valid=False,
            )
        },
    )
    assert bind_a.status == SCOPE_STATUS_DISCARDED
    assert bind_a.branch == "A_NO_VALID_SCOPE"
    assert bind_a.bound_scope is None

    # Branch B: unique valid scope -> bind directly
    q5 = {f"Q{i}": 1.0 + 0.1 * i for i in range(1, 6)}
    n5 = {f"Q{i}": 0.1 for i in range(1, 6)}
    bind_b = bind_unique_scope_for_program(
        program_id="T_NK_P01",
        lineage="T_NK",
        scope_evaluations={
            "CD8_T": _make_scope_eval(
                program_id="T_NK_P01",
                lineage="T_NK",
                subpop_enum="CD8_T",
                priority_rank=2,
                quartet_dt=q5,
                quartet_dn=n5,
                dev_mean_raw=-0.8,
                is_valid=True,
            ),
            "CD4_Conv": _make_scope_eval(
                program_id="T_NK_P01",
                lineage="T_NK",
                subpop_enum="CD4_Conv",
                priority_rank=3,
                quartet_dt=q5,
                quartet_dn=n5,
                is_valid=False,
            ),
        },
    )
    assert bind_b.status == SCOPE_STATUS_BOUND
    assert bind_b.branch == "B_UNIQUE_VALID"
    assert bind_b.bound_scope == "CD8_T"
    assert bind_b.direction == -1

    # Branch C2: |Q_cap| = 4 < 5 -> MUST NOT compare Z_Q across different patient sets;
    # MUST pick minimum static priority_rank (CD8_T rank=2 beats CD4_Conv rank=3 despite CD4_Conv higher own Z_Q!)
    dt_cd8 = {"Q1": 1.0, "Q2": 1.5, "Q3": 0.6, "Q4": 1.8, "Q5": 0.7, "Q6": 1.9}  # lower own Z_Q
    dn_cd8 = {k: 0.1 for k in dt_cd8}
    dt_cd4 = {"Q1": 2.0, "Q2": 2.0, "Q3": 2.0, "Q4": 2.0, "Q7": 2.0, "Q8": 2.0}  # Z_Q = +inf on its own set!
    dn_cd4 = {k: 0.0 for k in dt_cd4}
    # Intersection Q_cap = {Q1, Q2, Q3, Q4} -> size 4 < 5!
    bind_c2 = bind_unique_scope_for_program(
        program_id="T_NK_P02",
        lineage="T_NK",
        scope_evaluations={
            "CD8_T": _make_scope_eval(
                program_id="T_NK_P02",
                lineage="T_NK",
                subpop_enum="CD8_T",
                priority_rank=2,
                quartet_dt=dt_cd8,
                quartet_dn=dn_cd8,
            ),
            "CD4_Conv": _make_scope_eval(
                program_id="T_NK_P02",
                lineage="T_NK",
                subpop_enum="CD4_Conv",
                priority_rank=3,
                quartet_dt=dt_cd4,
                quartet_dn=dn_cd4,
            ),
        },
    )
    assert bind_c2.status == SCOPE_STATUS_BOUND
    assert bind_c2.branch == "C2_STATIC_PRIORITY_FALLBACK"
    assert bind_c2.n_shared_quartets == 4
    assert bind_c2.bound_scope == "CD8_T"
    assert bind_c2.bound_priority_rank == 2

    # Branch C1 with multiple Z_Q == +inf ties:
    # (a) When All_T_NK has Z_Q = +inf and mean_u = 1.0, while Treg_FOXP3 has Z_Q = +inf and mean_u = 2.0:
    #     max Z_Q is NOT < +inf, so All_T_NK preference does NOT fire and higher mean_u (Treg_FOXP3) wins!
    inf_all_dt = {f"Q{i}": 1.0 for i in range(1, 6)}
    inf_treg_dt = {f"Q{i}": 2.0 for i in range(1, 6)}
    zero_dn = {f"Q{i}": 0.0 for i in range(1, 6)}
    bind_inf_mean = bind_unique_scope_for_program(
        program_id="T_NK_P03",
        lineage="T_NK",
        scope_evaluations={
            "All_T_NK": _make_scope_eval(
                program_id="T_NK_P03",
                lineage="T_NK",
                subpop_enum="All_T_NK",
                priority_rank=1,
                quartet_dt=inf_all_dt,
                quartet_dn=zero_dn,
            ),
            "Treg_FOXP3": _make_scope_eval(
                program_id="T_NK_P03",
                lineage="T_NK",
                subpop_enum="Treg_FOXP3",
                priority_rank=4,
                quartet_dt=inf_treg_dt,
                quartet_dn=zero_dn,
            ),
        },
    )
    assert bind_inf_mean.branch == "C1_TOTAL_ORDER"
    assert bind_inf_mean.bound_scope == "Treg_FOXP3"
    assert math.isinf(bind_inf_mean.z_q_on_shared["Treg_FOXP3"])

    # (b) When BOTH Z_Q == +inf AND mean_u tie identically, static -priority_rank breaks the tie!
    bind_inf_rank = bind_unique_scope_for_program(
        program_id="T_NK_P04",
        lineage="T_NK",
        scope_evaluations={
            "CD4_Conv": _make_scope_eval(
                program_id="T_NK_P04",
                lineage="T_NK",
                subpop_enum="CD4_Conv",
                priority_rank=3,
                quartet_dt=inf_treg_dt,
                quartet_dn=zero_dn,
            ),
            "Treg_FOXP3": _make_scope_eval(
                program_id="T_NK_P04",
                lineage="T_NK",
                subpop_enum="Treg_FOXP3",
                priority_rank=4,
                quartet_dt=inf_treg_dt,
                quartet_dn=zero_dn,
            ),
        },
    )
    assert bind_inf_rank.branch == "C1_TOTAL_ORDER"
    assert bind_inf_rank.bound_scope == "CD4_Conv"

    # (c1) Finite max Z_Q with All_T_NK within 0.15 margin -> prefers All_T_NK
    all_fin_dt = {"Q1": 1.0, "Q2": 1.2, "Q3": 1.4, "Q4": 1.6, "Q5": 1.8}  # Z_Q ~= 4.427
    cd8_within_dt = {"Q1": 1.01, "Q2": 1.21, "Q3": 1.40, "Q4": 1.60, "Q5": 1.80}  # Z_Q ~= 4.484 (diff ~ 0.057 <= 0.15)
    bind_all_pref = bind_unique_scope_for_program(
        program_id="T_NK_P05",
        lineage="T_NK",
        scope_evaluations={
            "All_T_NK": _make_scope_eval(
                program_id="T_NK_P05",
                lineage="T_NK",
                subpop_enum="All_T_NK",
                priority_rank=1,
                quartet_dt=all_fin_dt,
                quartet_dn=zero_dn,
            ),
            "CD8_T": _make_scope_eval(
                program_id="T_NK_P05",
                lineage="T_NK",
                subpop_enum="CD8_T",
                priority_rank=2,
                quartet_dt=cd8_within_dt,
                quartet_dn=zero_dn,
            ),
        },
    )
    assert bind_all_pref.branch == "C1_ALL_LINEAGE_PREFERRED"
    assert bind_all_pref.bound_scope == "All_T_NK"
    assert (bind_all_pref.z_q_on_shared["CD8_T"] - bind_all_pref.z_q_on_shared["All_T_NK"]) < 0.15

    # (c2) Finite max Z_Q with CD8_T leading All_T_NK by > 0.15 -> selects CD8_T via C1_TOTAL_ORDER
    cd8_lead_dt = {"Q1": 1.02, "Q2": 1.21, "Q3": 1.40, "Q4": 1.60, "Q5": 1.79}  # Z_Q ~= 4.609 (diff ~ 0.182 > 0.15)
    bind_cd8_win = bind_unique_scope_for_program(
        program_id="T_NK_P06",
        lineage="T_NK",
        scope_evaluations={
            "All_T_NK": _make_scope_eval(
                program_id="T_NK_P06",
                lineage="T_NK",
                subpop_enum="All_T_NK",
                priority_rank=1,
                quartet_dt=all_fin_dt,
                quartet_dn=zero_dn,
            ),
            "CD8_T": _make_scope_eval(
                program_id="T_NK_P06",
                lineage="T_NK",
                subpop_enum="CD8_T",
                priority_rank=2,
                quartet_dt=cd8_lead_dt,
                quartet_dn=zero_dn,
            ),
        },
    )
    assert bind_cd8_win.branch == "C1_TOTAL_ORDER"
    assert bind_cd8_win.bound_scope == "CD8_T"
    assert (bind_cd8_win.z_q_on_shared["CD8_T"] - bind_cd8_win.z_q_on_shared["All_T_NK"]) > 0.15

    # (d) P1-3: All valid scopes tied at Z_Q == -inf (max_z < +inf) -> still prefers All_T_NK!
    neg_inf_dt = {f"Q{i}": 0.1 for i in range(1, 6)}
    neg_inf_dn = {f"Q{i}": 0.5 for i in range(1, 6)}  # u = 0.1 - 0.5 = -0.4 constant -> Z_Q = -inf
    bind_neg_inf = bind_unique_scope_for_program(
        program_id="T_NK_P07",
        lineage="T_NK",
        scope_evaluations={
            "All_T_NK": _make_scope_eval(
                program_id="T_NK_P07",
                lineage="T_NK",
                subpop_enum="All_T_NK",
                priority_rank=1,
                quartet_dt=neg_inf_dt,
                quartet_dn=neg_inf_dn,
            ),
            "CD8_T": _make_scope_eval(
                program_id="T_NK_P07",
                lineage="T_NK",
                subpop_enum="CD8_T",
                priority_rank=2,
                quartet_dt=neg_inf_dt,
                quartet_dn=neg_inf_dn,
            ),
        },
    )
    assert bind_neg_inf.branch == "C1_ALL_LINEAGE_PREFERRED"
    assert bind_neg_inf.bound_scope == "All_T_NK"
    assert bind_neg_inf.z_q_on_shared["All_T_NK"] == -math.inf

    # =========================================================================
    # 4. hk200 <200 candidate hard stop REFERENCE_PANEL_INSUFFICIENT_CANDIDATES & step-down
    # =========================================================================
    # 199 valid candidates + 30 barred genes (gate/program/RPS/HSP) -> MUST still stop with <200!
    rows_insuff = [
        {
            "gene": f"HK_CAND_{i:03d}",
            "library_detection_rate": 1.0,
            "mean_sc_detection_rate": 0.40,
            "delta_T_abs": 0.01 * (i % 10),
            "delta_N_abs": 0.01,
            "signed_delta_T_mean": 0.0,
            "signed_delta_N_mean": 0.0,
        }
        for i in range(1, 200)
    ]
    for barred in ("CD3D", "RPS12", "RPL5", "HSPA1A", "DNAJB1", "PROG_EXCL_1"):
        rows_insuff.append(
            {
                "gene": barred,
                "library_detection_rate": 1.0,
                "mean_sc_detection_rate": 0.90,
                "delta_T_abs": 0.0,
                "delta_N_abs": 0.0,
                "signed_delta_T_mean": 0.0,
                "signed_delta_N_mean": 0.0,
            }
        )
    hk_insuff = select_hk_panels_from_gene_stats(
        pd.DataFrame(rows_insuff),
        excluded_program_genes=frozenset({"PROG_EXCL_1"}),
    )
    assert hk_insuff.status == HK_STATUS_INSUFFICIENT
    assert hk_insuff.hk200_genes == ()
    assert hk_insuff.hk400_genes == ()
    assert hk_insuff.n_pool_at_selected_step == 199
    assert hk_insuff.diagnostic_role == HK_DIAGNOSTIC_ROLE

    # P1-4: Non-HSP stress gene `FOS` MUST NOT be excluded from hk200 (only HSP*/DNAJ* + RPS/RPL + gate + program)
    rows_with_fos = list(rows_insuff) + [
        {
            "gene": "FOS",
            "library_detection_rate": 1.0,
            "mean_sc_detection_rate": 0.45,
            "delta_T_abs": 0.005,
            "delta_N_abs": 0.005,
            "signed_delta_T_mean": 0.0,
            "signed_delta_N_mean": 0.0,
        }
    ]
    hk_fos = select_hk_panels_from_gene_stats(
        pd.DataFrame(rows_with_fos),
        excluded_program_genes=frozenset({"PROG_EXCL_1"}),
    )
    assert hk_fos.status == HK_STATUS_OK_PARTIAL_SENS
    assert len(hk_fos.hk200_genes) == 200
    assert "FOS" in hk_fos.hk200_genes
    assert "HSPA1A" not in hk_fos.hk200_genes

    # P1-4: build_hk_reference_panels enforces expected_library_uids & require_full_dev_manifest
    dummy_lib = LibraryExpressionMatrix(
        cohort_id="GSE245552",
        donor_uid="GSE245552::P1",
        tissue_type="PT",
        lesion_uid="GSE245552::P1::PT::L1",
        library_uid="GSE245552::P1::PT",
        genes=np.asarray(["G1", "G2"], dtype=object),
        matrix=sp.csr_matrix(np.ones((5, 2), dtype=np.float64)),
        value_scale="raw_counts",
        measured_genes=frozenset({"G1", "G2"}),
    )
    with pytest.raises(ValueError, match="manifest mismatch"):
        build_hk_reference_panels(
            [dummy_lib],
            ["G1", "G2"],
            expected_library_uids=["GSE245552::P1::PT", "GSE245552::P1::LM"],
        )
    with pytest.raises(ValueError, match="exact 81 libraries"):
        build_hk_reference_panels(
            [dummy_lib],
            ["G1", "G2"],
            require_full_dev_manifest=True,
        )

    # Partial sensitivity at 10%: 250 surviving -> hk200=200, hk400_sens=250
    rows_250 = [
        {
            "gene": f"HK_P_{i:03d}",
            "library_detection_rate": 1.0,
            "mean_sc_detection_rate": 0.12,
            "delta_T_abs": float(i) * 1e-4,
            "delta_N_abs": float(i) * 1e-4,
            "signed_delta_T_mean": 0.0,
            "signed_delta_N_mean": 0.0,
        }
        for i in range(1, 251)
    ]
    hk_part = select_hk_panels_from_gene_stats(pd.DataFrame(rows_250))
    assert hk_part.status == HK_STATUS_OK_PARTIAL_SENS
    assert hk_part.selected_step == 0.10
    assert len(hk_part.hk200_genes) == 200
    assert len(hk_part.hk400_genes) == 250
    assert hk_part.hk200_genes[0] == "HK_P_001"

    # Step-down stops at 25% when 35% has 300 (<400) and 25% has 420 (>=400)
    rows_step = []
    for i in range(1, 421):
        rows_step.append(
            {
                "gene": f"HK_S_{i:03d}",
                "library_detection_rate": 1.0,
                "mean_sc_detection_rate": 0.40 if i <= 300 else 0.28,
                "delta_T_abs": float(421 - i) * 1e-3,
                "delta_N_abs": 0.001,
                "signed_delta_T_mean": 0.0,
                "signed_delta_N_mean": 0.0,
            }
        )
    hk_400 = select_hk_panels_from_gene_stats(pd.DataFrame(rows_step))
    assert hk_400.status == HK_STATUS_OK_400
    assert hk_400.selected_step == 0.25
    assert hk_400.step_pool_sizes["ge_35pct"] == 300
    assert hk_400.step_pool_sizes["ge_25pct"] == 420
    assert len(hk_400.hk200_genes) == 200
    assert len(hk_400.hk400_genes) == 400
    # Lowest instability gene (HK_S_420) ranked first!
    assert hk_400.hk200_genes[0] == "HK_S_420"

    # =========================================================================
    # 5. Strict-Denom L-R Scorer: missing ref gene -> NE (NaN) with ZERO single-library fallback!
    # =========================================================================
    hk200_lr = [f"HK_{i:03d}" for i in range(1, 201)]
    lig = ["LIG_A", "LIG_B"]
    rec = ["REC_A"]
    non_panel = ["EXTRA_1", "EXTRA_2"]
    lr_genes = hk200_lr + lig + rec + non_panel
    n_send, n_recv = 12, 12
    n_tot = n_send + n_recv
    lr_mat = np.zeros((n_tot, len(lr_genes)), dtype=np.float64)
    # Every cell has hk200 summing to 980 (200 * 4.9 -> use integers: 180*5 + 20*4 = 980)
    lr_mat[:, :180] = 5.0
    lr_mat[:, 180:200] = 4.0
    # Sender cells (0..11): LIG_A=10, LIG_B=10, REC_A=0 => L_denom = 980 + 20 = 1000 => CP10k = 100.0
    lr_mat[:n_send, 200] = 10.0
    lr_mat[:n_send, 201] = 10.0
    # Receiver cells (12..23): LIG_A=0, LIG_B=0, REC_A=20 => wait: make REC_A=10, LIG_A=10? Better: REC_A=10, hk=990:
    lr_mat[n_send:, 0] = 15.0  # hk sum for receiver = 990, REC_A = 10 => L_denom = 1000 => CP10k = 100.0
    lr_mat[n_send:, 202] = 10.0
    # Huge non-panel extra counts = 1000 (so a buggy fallback to single-lib G_gate would double denom to 2000 -> 50.0!)
    lr_mat[:, 203] = 500.0
    lr_mat[:, 204] = 500.0

    send_idx = np.arange(0, n_send, dtype=np.int64)
    recv_idx = np.arange(n_send, n_tot, dtype=np.int64)

    lr_ok = score_lr_axis_strict_denom(
        matrix=sp.csr_matrix(lr_mat),
        genes=lr_genes,
        measured_genes=frozenset(lr_genes),
        value_scale="raw_counts",
        sender_cell_indices=send_idx,
        receiver_cell_indices=recv_idx,
        ligand_genes=lig,
        receptor_genes=rec,
        hk_reference_genes=hk200_lr,
        axis_id="A1",
    )
    assert lr_ok.status == LR_SCORE_OK
    assert lr_ok.used_single_lib_fallback is False
    assert abs(lr_ok.score - 100.0) < 1e-12

    # Heteromeric complex min(L_A, L_B) check: drop LIG_B to 2.5 counts (CP10k=25.0) while LIG_A stays 10 (100.0)
    # -> sqrt(min(100, 25) * 100) = sqrt(2500) = 50.0 (adjust hk0 by +7.5 so L_denom stays exact 1000)
    lr_mat_complex = lr_mat.copy()
    lr_mat_complex[:n_send, 0] += 7.5
    lr_mat_complex[:n_send, 201] = 2.5
    lr_complex = score_lr_axis_strict_denom(
        matrix=sp.csr_matrix(lr_mat_complex),
        genes=lr_genes,
        measured_genes=frozenset(lr_genes),
        value_scale="raw_counts",
        sender_cell_indices=send_idx,
        receiver_cell_indices=recv_idx,
        ligand_genes=lig,
        receptor_genes=rec,
        hk_reference_genes=hk200_lr,
        axis_id="A1_complex",
    )
    assert lr_complex.status == LR_SCORE_OK
    assert abs(lr_complex.ligand_min_mean_cp10k - 25.0) < 1e-12
    assert abs(lr_complex.score - 50.0) < 1e-12

    # Continuous log1p_cp10k L-R exact expm1 scale-cancellation check
    rng_lr = make_numpy_rng("test12_lr_scale", "A1")
    lr_scales = rng_lr.uniform(500.0, 20000.0, size=(n_tot, 1))
    lr_mat_log = sp.csr_matrix(np.log1p(1e4 * lr_mat / lr_scales))
    lr_cont = score_lr_axis_strict_denom(
        matrix=lr_mat_log,
        genes=lr_genes,
        measured_genes=frozenset(lr_genes),
        value_scale="log1p_cp10k",
        sender_cell_indices=send_idx,
        receiver_cell_indices=recv_idx,
        ligand_genes=lig,
        receptor_genes=rec,
        hk_reference_genes=hk200_lr,
        axis_id="A1_cont",
    )
    assert lr_cont.status == LR_SCORE_OK
    assert abs(lr_cont.score - 100.0) < 1e-12

    # Drop 1 hk200 reference gene -> MUST return NaN + LR_SCORE_NE_INCOMPLETE_DENOM (NEVER fallback to 50.0!)
    lr_miss_hk = score_lr_axis_strict_denom(
        matrix=sp.csr_matrix(lr_mat),
        genes=lr_genes,
        measured_genes=frozenset(lr_genes) - {"HK_100"},
        value_scale="raw_counts",
        sender_cell_indices=send_idx,
        receiver_cell_indices=recv_idx,
        ligand_genes=lig,
        receptor_genes=rec,
        hk_reference_genes=hk200_lr,
        axis_id="A1",
    )
    assert lr_miss_hk.status == LR_SCORE_NE_INCOMPLETE_DENOM
    assert math.isnan(lr_miss_hk.score)
    assert lr_miss_hk.used_single_lib_fallback is False
    assert lr_miss_hk.missing_denom_genes == ("HK_100",)

    # Drop 1 ligand complex subunit -> MUST return NaN + LR_SCORE_NE_INCOMPLETE_DENOM
    lr_miss_lig = score_lr_axis_strict_denom(
        matrix=sp.csr_matrix(lr_mat),
        genes=lr_genes,
        measured_genes=frozenset(lr_genes) - {"LIG_B"},
        value_scale="raw_counts",
        sender_cell_indices=send_idx,
        receiver_cell_indices=recv_idx,
        ligand_genes=lig,
        receptor_genes=rec,
        hk_reference_genes=hk200_lr,
        axis_id="A1",
    )
    assert lr_miss_lig.status == LR_SCORE_NE_INCOMPLETE_DENOM
    assert math.isnan(lr_miss_lig.score)

    # Fewer than 10 cells on one side -> LR_SCORE_NE_LOW_SUBPOP
    lr_low_n = score_lr_axis_strict_denom(
        matrix=sp.csr_matrix(lr_mat),
        genes=lr_genes,
        measured_genes=frozenset(lr_genes),
        value_scale="raw_counts",
        sender_cell_indices=np.arange(0, 9, dtype=np.int64),
        receiver_cell_indices=recv_idx,
        ligand_genes=lig,
        receptor_genes=rec,
        hk_reference_genes=hk200_lr,
        axis_id="A1",
    )
    assert lr_low_n.status == LR_SCORE_NE_LOW_SUBPOP
    assert math.isnan(lr_low_n.score)

    # P0-1: Strict EVERY-cell L_c > 0 on L-R: 11 sender cells with 1 zero-denom cell (10 positive remaining)
    #       MUST STILL return LR_SCORE_NE_ZERO_DENOM (never silently drop zero-denom cells!)
    lr_mat_z11 = lr_mat.copy()
    lr_mat_z11[0, :203] = 0.0  # cell 0 has L_c == 0 on hk200 U L U R
    lr_zero_11 = score_lr_axis_strict_denom(
        matrix=sp.csr_matrix(lr_mat_z11),
        genes=lr_genes,
        measured_genes=frozenset(lr_genes),
        value_scale="raw_counts",
        sender_cell_indices=np.arange(0, 11, dtype=np.int64),
        receiver_cell_indices=recv_idx,
        ligand_genes=lig,
        receptor_genes=rec,
        hk_reference_genes=hk200_lr,
        axis_id="A1_zero11",
    )
    assert lr_zero_11.status == LR_SCORE_NE_ZERO_DENOM
    assert lr_zero_11.n_sender_cells == 11
    assert lr_zero_11.n_receiver_cells == n_recv
    assert math.isnan(lr_zero_11.score)


def test_m3_kmedoids_nes_rehearsal_and_sandbox_zero_eager_reads(repo_root: Path) -> None:
    """Verify deterministic cosine K-Medoids, M4 NES linkage, Dev rehearsal F2 tie retention, and zero eager reads."""
    # 1. Deterministic cosine K-Medoids reproduces bit-identically with derive_seed32("kmedoids", ...)
    seed32 = derive_seed32("kmedoids", "T_NK", 0)
    assert 0 <= seed32 <= SEED32_MAX
    vecs = np.vstack(
        [
            np.tile([1.0, 0.0, 0.0], (6, 1)),
            np.tile([0.0, 1.0, 0.0], (6, 1)),
            np.tile([0.0, 0.0, 1.0], (6, 1)),
        ]
    )
    D = np.clip(1.0 - vecs @ vecs.T, 0.0, 2.0)
    np.fill_diagonal(D, 0.0)
    m1, l1, c1 = deterministic_cosine_kmedoids(D, n_clusters=3, random_state=seed32)
    m2, l2, c2 = deterministic_cosine_kmedoids(D, n_clusters=3, random_state=seed32)
    assert np.array_equal(m1, m2)
    assert np.array_equal(l1, l2)
    assert c1 == c2 == 0.0

    # 2. M4 model-attribution NES linkage is deterministic, directional, & strictly filtered (P0-5)
    ranked = [f"G_{i:03d}" for i in range(1, 201)]
    attr_df = pd.concat(
        [
            pd.DataFrame(
                {
                    "protocol": "JointDev_5Fold",
                    "outer_fold": ofold,
                    "lineage": "Myeloid",
                    "representation": "PCA-32",
                    "model_name": "PairedBgMIL",
                    "gene": ranked,
                    "diff_attr_LM_minus_PT": np.linspace(2.0, -2.0, len(ranked)),
                }
            )
            for ofold in CANONICAL_JOINTDEV_OUTER_FOLDS
        ],
        ignore_index=True,
    )
    nes_top_a = compute_program_attribution_nes(
        program_id="Myeloid_P01",
        lineage="Myeloid",
        program_genes=ranked[:15],
        gene_attributions_df=attr_df,
        n_perm=200,
    )
    nes_top_b = compute_program_attribution_nes(
        program_id="Myeloid_P01",
        lineage="Myeloid",
        program_genes=ranked[:15],
        gene_attributions_df=attr_df,
        n_perm=200,
    )
    nes_bot = compute_program_attribution_nes(
        program_id="Myeloid_P02",
        lineage="Myeloid",
        program_genes=ranked[-15:],
        gene_attributions_df=attr_df,
        n_perm=200,
    )
    assert nes_top_a.status == NES_STATUS_OK
    assert nes_top_a.n_outer_folds_observed == 5
    assert nes_top_a.nes == nes_top_b.nes
    assert nes_top_a.nes > 1.5
    assert nes_bot.nes < -1.5

    # P0-5: Wrong protocol/model or incomplete (<5) folds MUST return NaN (NEVER mix arms or return 0.0!)
    wrong_proto_df = attr_df.copy()
    wrong_proto_df["protocol"] = "Dev245_5Fold"
    wrong_proto_df["model_name"] = "MeanPool-Linear"
    nes_wrong = compute_program_attribution_nes(
        program_id="Myeloid_P01",
        lineage="Myeloid",
        program_genes=ranked[:15],
        gene_attributions_df=wrong_proto_df,
        n_perm=50,
    )
    assert nes_wrong.status == NES_STATUS_MISSING_OR_INCOMPLETE
    assert math.isnan(nes_wrong.abs_nes)
    with pytest.raises(ValueError, match="Missing, incomplete, or unexpected"):
        compute_program_attribution_nes(
            program_id="Myeloid_P01",
            lineage="Myeloid",
            program_genes=ranked[:15],
            gene_attributions_df=wrong_proto_df,
            strict_missing_raise=True,
            n_perm=50,
        )

    incomplete_4fold_df = attr_df[attr_df["outer_fold"] != "outer_4"].copy()
    nes_incomp = compute_program_attribution_nes(
        program_id="Myeloid_P01",
        lineage="Myeloid",
        program_genes=ranked[:15],
        gene_attributions_df=incomplete_4fold_df,
        n_perm=50,
    )
    assert nes_incomp.status == NES_STATUS_MISSING_OR_INCOMPLETE
    assert nes_incomp.n_outer_folds_observed == 4
    assert math.isnan(nes_incomp.abs_nes)

    # R2 P0-2a: Unexpected 6th fold (`outer_5`) MUST be rejected (both default NaN and strict_missing_raise=True)!
    extra_6fold_df = pd.concat(
        [
            attr_df,
            pd.DataFrame(
                {
                    "protocol": "JointDev_5Fold",
                    "outer_fold": "outer_5",
                    "lineage": "Myeloid",
                    "representation": "PCA-32",
                    "model_name": "PairedBgMIL",
                    "gene": ranked,
                    "diff_attr_LM_minus_PT": np.linspace(-20.0, 20.0, len(ranked)),
                }
            ),
        ],
        ignore_index=True,
    )
    nes_extra6 = compute_program_attribution_nes(
        program_id="Myeloid_P01",
        lineage="Myeloid",
        program_genes=ranked[:15],
        gene_attributions_df=extra_6fold_df,
        n_perm=50,
    )
    assert nes_extra6.status == NES_STATUS_MISSING_OR_INCOMPLETE
    assert math.isnan(nes_extra6.abs_nes)
    with pytest.raises(ValueError, match="unexpected_folds=\\['outer_5'\\]"):
        compute_program_attribution_nes(
            program_id="Myeloid_P01",
            lineage="Myeloid",
            program_genes=ranked[:15],
            gene_attributions_df=extra_6fold_df,
            strict_missing_raise=True,
            n_perm=50,
        )

    # R2 P0-2b: All-NaN `outer_4` scores MUST be rejected as incomplete (<5 finite folds)!
    nan_fold4_df = attr_df.copy()
    nan_fold4_df.loc[nan_fold4_df["outer_fold"] == "outer_4", "diff_attr_LM_minus_PT"] = np.nan
    nes_nan_f4 = compute_program_attribution_nes(
        program_id="Myeloid_P01",
        lineage="Myeloid",
        program_genes=ranked[:15],
        gene_attributions_df=nan_fold4_df,
        n_perm=50,
    )
    assert nes_nan_f4.status == NES_STATUS_MISSING_OR_INCOMPLETE
    assert nes_nan_f4.n_outer_folds_observed == 4
    assert math.isnan(nes_nan_f4.abs_nes)
    with pytest.raises(ValueError, match="missing_folds=\\['outer_4'\\]"):
        compute_program_attribution_nes(
            program_id="Myeloid_P01",
            lineage="Myeloid",
            program_genes=ranked[:15],
            gene_attributions_df=nan_fold4_df,
            strict_missing_raise=True,
            n_perm=50,
        )
    with pytest.raises(ValueError, match="expected_outer_folds must be non-empty"):
        compute_program_attribution_nes(
            program_id="Myeloid_P01",
            lineage="Myeloid",
            program_genes=ranked[:15],
            gene_attributions_df=attr_df,
            expected_outer_folds=(),
            n_perm=50,
        )

    # Known GSE225857 literature direction check
    lit_spp1, _ = check_known_225857_lit_dir(lineage="Myeloid", top_genes=["SPP1", "G_001"], direction=-1)
    lit_cxcl13, _ = check_known_225857_lit_dir(lineage="T_NK", top_genes=["CXCL13", "G_001"], direction=1)
    lit_other, _ = check_known_225857_lit_dir(lineage="B_Plasma", top_genes=["G_001", "G_002"], direction=1)
    assert lit_spp1 is True
    assert lit_cxcl13 is True
    assert lit_other is False

    # 3. Dev 5-gate rehearsal: F1/F2 tie retention, full Master §2.2 F2 criteria, donor-tissue unit vs libraries,
    #    and baseline per-cell L_c > 0 check (P1-5)
    donor_splits = {
        "donor_summary": {
            "GSE164522::Q1": {
                "cohort_id": "GSE164522",
                "has_PT": True,
                "has_LM": True,
                "has_NC": True,
                "has_NL": True,
                "is_tumor_pair": True,
                "is_quartet": True,
                "n_libraries": 6,  # multi-lesion donor: 4 donor-tissues, 6 libraries!
            },
            "GSE164522::Q2": {
                "cohort_id": "GSE164522",
                "has_PT": True,
                "has_LM": True,
                "has_NC": True,
                "has_NL": True,
                "is_tumor_pair": True,
                "is_quartet": True,
                "n_libraries": 4,
            },
            "GSE164522::Q3": {
                "cohort_id": "GSE164522",
                "has_PT": True,
                "has_LM": True,
                "has_NC": True,
                "has_NL": True,
                "is_tumor_pair": True,
                "is_quartet": True,
                "n_libraries": 4,
            },
        }
    }
    # 3 quartets with D_T = [0.0, 0.0, 1.0], D_N = [0.0, 0.0, 0.0]:
    # sum(D_T) = 1.0 > 0, sum(|D_N|) = 0 < 0.5*sum(D_T), BUT median(D_T) == 0.0 AND only 1/3 <= 50% have D_T > |D_N|!
    # MUST fail F2 (`level5b_f2_dev_pass == False`) while retaining all 3 quartets (including ties) in Branch 5B!
    lesions_fail_f2 = [
        # Q1: exact tie (D_T = 0.0, D_N = 0.0)
        ConfirmatoryLesionScore("Q1::PT", "GSE164522", "GSE164522::Q1", "PT", "L1", "T_NK", "All_T_NK", "T_NK_P01", CONF_SCORE_OK, 2.0, 60, 60, 60, 0, 1.0, 230),
        ConfirmatoryLesionScore("Q1::LM", "GSE164522", "GSE164522::Q1", "LM", "L2", "T_NK", "All_T_NK", "T_NK_P01", CONF_SCORE_OK, 2.0, 60, 60, 60, 0, 1.0, 230),
        ConfirmatoryLesionScore("Q1::NC", "GSE164522", "GSE164522::Q1", "NC", "L3", "T_NK", "All_T_NK", "T_NK_P01", CONF_SCORE_OK, 1.0, 60, 60, 60, 0, 1.0, 230),
        ConfirmatoryLesionScore("Q1::NL", "GSE164522", "GSE164522::Q1", "NL", "L4", "T_NK", "All_T_NK", "T_NK_P01", CONF_SCORE_OK, 1.0, 60, 60, 60, 0, 1.0, 230),
        # Q2: exact tie (D_T = 0.0, D_N = 0.0)
        ConfirmatoryLesionScore("Q2::PT", "GSE164522", "GSE164522::Q2", "PT", "L5", "T_NK", "All_T_NK", "T_NK_P01", CONF_SCORE_OK, 2.0, 60, 60, 60, 0, 1.0, 230),
        ConfirmatoryLesionScore("Q2::LM", "GSE164522", "GSE164522::Q2", "LM", "L6", "T_NK", "All_T_NK", "T_NK_P01", CONF_SCORE_OK, 2.0, 60, 60, 60, 0, 1.0, 230),
        ConfirmatoryLesionScore("Q2::NC", "GSE164522", "GSE164522::Q2", "NC", "L7", "T_NK", "All_T_NK", "T_NK_P01", CONF_SCORE_OK, 1.0, 60, 60, 60, 0, 1.0, 230),
        ConfirmatoryLesionScore("Q2::NL", "GSE164522", "GSE164522::Q2", "NL", "L8", "T_NK", "All_T_NK", "T_NK_P01", CONF_SCORE_OK, 1.0, 60, 60, 60, 0, 1.0, 230),
        # Q3: positive (D_T = +1.0, D_N = 0.0)
        ConfirmatoryLesionScore("Q3::PT", "GSE164522", "GSE164522::Q3", "PT", "L9", "T_NK", "All_T_NK", "T_NK_P01", CONF_SCORE_OK, 1.0, 60, 60, 60, 0, 1.0, 230),
        ConfirmatoryLesionScore("Q3::LM", "GSE164522", "GSE164522::Q3", "LM", "L10", "T_NK", "All_T_NK", "T_NK_P01", CONF_SCORE_OK, 2.0, 60, 60, 60, 0, 1.0, 230),
        ConfirmatoryLesionScore("Q3::NC", "GSE164522", "GSE164522::Q3", "NC", "L11", "T_NK", "All_T_NK", "T_NK_P01", CONF_SCORE_OK, 1.0, 60, 60, 60, 0, 1.0, 230),
        ConfirmatoryLesionScore("Q3::NL", "GSE164522", "GSE164522::Q3", "NL", "L12", "T_NK", "All_T_NK", "T_NK_P01", CONF_SCORE_OK, 1.0, 60, 60, 60, 0, 1.0, 230),
    ]
    prog_stub = DiscoveredStableProgram(
        program_id="T_NK_P01",
        lineage="T_NK",
        ref_fold_factor_idx=0,
        matched_fold_indices={0: 0},
        cross_fold_cosines={},
        min_cross_fold_cosine=0.95,
        top_genes=("G_001",),
        top_gene_weights={"G_001": 1.0},
        full_gate_weights=np.array([1.0]),
    )
    ev_stub = _make_scope_eval(
        program_id="T_NK_P01",
        lineage="T_NK",
        subpop_enum="All_T_NK",
        priority_rank=1,
        quartet_dt={"GSE164522::Q1": 0.0, "GSE164522::Q2": 0.0, "GSE164522::Q3": 1.0},
        quartet_dn={"GSE164522::Q1": 0.0, "GSE164522::Q2": 0.0, "GSE164522::Q3": 0.0},
    )
    ev_stub.lesion_scores = tuple(lesions_fail_f2)
    bind_stub = ScopeBindingResult(
        program_id="T_NK_P01",
        lineage="T_NK",
        status=SCOPE_STATUS_BOUND,
        branch="B_UNIQUE_VALID",
        bound_scope="All_T_NK",
        direction=1,
        valid_scopes=("All_T_NK",),
        shared_quartet_donors=("GSE164522::Q1", "GSE164522::Q2", "GSE164522::Q3"),
        n_shared_quartets=3,
        z_q_on_shared={},
        mean_u_on_shared={},
        bound_priority_rank=1,
    )
    # Include 1 eligible T_NK bag with 25 cells where cell 0 has L_c == 0 on HK_001 to verify baseline L_c check!
    subpop_cfg_local = load_frozen_subpop_gates_config(
        repo_root / "configs" / "frozen_subpop_gates.yaml",
        stage="M3",
        repo_root=repo_root,
    )
    zero_base_genes = ["HK_001", "CD3D", "CD3E", "CD3G", "TRAC", "CD2"]
    zero_base_mat = np.ones((25, len(zero_base_genes)), dtype=np.float64) * 5.0
    zero_base_mat[0, 0] = 0.0  # cell 0 has L_c == 0 on HK_001!
    zero_base_bag = BagExpressionInput(
        cohort_id="GSE164522",
        donor_uid="GSE164522::Q1",
        tissue_type="PT",
        lesion_uid="GSE164522::Q1::PT::L1",
        library_uid="GSE164522::Q1::PT",
        lineage="T_NK",
        barcodes=np.asarray([f"ZB_{i}" for i in range(25)], dtype=object),
        genes=np.asarray(zero_base_genes, dtype=object),
        matrix=sp.csr_matrix(zero_base_mat),
        value_scale="raw_counts",
        measured_genes=frozenset(zero_base_genes),
        is_eligible=True,
    )
    zero_base_ev = evaluate_bag_subpopulations(zero_base_bag, zero_base_genes, subpop_cfg_local)

    rehearsal_inputs = dict(
        donor_splits=donor_splits,
        lineage_bags_by_lineage={"T_NK": [zero_base_bag], "Myeloid": [], "B_Plasma": []},
        subpop_evals_by_bag_key={zero_base_bag.bag_key: zero_base_ev},
        hk_reference_genes=["HK_001"],
        hk_panel_status=HK_STATUS_OK_400,
        bound_programs=[(prog_stub, bind_stub, ev_stub)],
        subpop_cfg=subpop_cfg_local,
    )
    reh_df = rehearse_dev_five_gate_attrition(**rehearsal_inputs)
    reh_parallel = rehearse_dev_five_gate_attrition(**rehearsal_inputs, n_workers=2)
    pd.testing.assert_frame_equal(reh_df, reh_parallel, check_exact=True)
    bp_all = reh_df[(reh_df["entry_type"] == "BOUND_PROGRAM") & (reh_df["cohort_scope"] == "ALL_DEV")].iloc[0]
    assert int(bp_all["level1_clinical_donor_tissues"]) == 12
    assert int(bp_all["level1_clinical_lesions"]) == 14
    assert int(bp_all["level4_subpop_ge20_full_denom_donor_tissues"]) == 12
    assert abs(float(bp_all["empirical_tissue_survival_rate"]) - 1.0) < 1e-12
    assert abs(float(bp_all["empirical_lesion_survival_rate"]) - (12.0 / 14.0)) < 1e-12
    assert int(bp_all["level5a_f1_n_pair"]) == 3
    assert int(bp_all["level5a_f1_n_tie"]) == 2
    assert int(bp_all["level5a_f1_n_nontie_m"]) == 1
    assert int(bp_all["level5b_f2_n_quartet"]) == 3  # ties retained in F2!
    assert float(bp_all["level5b_f2_median_D_T"]) == 0.0
    assert abs(float(bp_all["level5b_f2_frac_dt_gt_abs_dn"]) - (1.0 / 3.0)) < 1e-12
    assert bool(bp_all["level5b_f2_dev_pass"]) is False  # rejected by median > 0 and majority > 50% gates!

    # Baseline All_T_NK MUST catch the single cell with L_c == 0 on HK_001!
    base_all_tnk = reh_df[
        (reh_df["entry_type"] == "SUBPOP_BASELINE")
        & (reh_df["cohort_scope"] == "ALL_DEV")
        & (reh_df["subpop_enum"] == "All_T_NK")
    ].iloc[0]
    assert int(base_all_tnk["level4_lesions_zero_denom"]) == 1
    assert int(base_all_tnk["level4_subpop_ge20_full_denom_lesions"]) == 0

    attr_tnk_df = attr_df.copy()
    attr_tnk_df["lineage"] = "T_NK"
    nes_tnk_ok = compute_program_attribution_nes(
        program_id="T_NK_P01",
        lineage="T_NK",
        program_genes=ranked[:15],
        gene_attributions_df=attr_tnk_df,
        n_perm=100,
    )
    nes_tnk_wrong_pid = compute_program_attribution_nes(
        program_id="T_NK_P99",
        lineage="T_NK",
        program_genes=ranked[:15],
        gene_attributions_df=attr_tnk_df,
        n_perm=50,
    )
    nes_tnk_wrong_nan = compute_program_attribution_nes(
        program_id="T_NK_P01",
        lineage="T_NK",
        program_genes=ranked[:15],
        gene_attributions_df=wrong_proto_df,
        n_perm=50,
    )
    rank_prev = rank_lineage_candidates_preview(
        lineage="T_NK",
        bound_entries=[(prog_stub, bind_stub, ev_stub, nes_tnk_ok)],
    )
    assert rank_prev["recommended_program_id"] == "T_NK_P01"
    assert rank_prev["ranking_mode"] == "ABS_NES_ONLY_SHARED_LT5"

    # R2 P1-1: rank_lineage_candidates_preview MUST reject mismatched lineage OR mismatched program_id!
    with pytest.raises(ValueError, match="identity mismatch"):
        rank_lineage_candidates_preview(
            lineage="T_NK",
            bound_entries=[(prog_stub, bind_stub, ev_stub, nes_top_a)],
        )
    with pytest.raises(ValueError, match="identity mismatch"):
        rank_lineage_candidates_preview(
            lineage="T_NK",
            bound_entries=[(prog_stub, bind_stub, ev_stub, nes_tnk_wrong_pid)],
        )

    # P0-5: rank_lineage_candidates_preview MUST raise ValueError when given invalid/NaN NES!
    with pytest.raises(ValueError, match="non-finite"):
        rank_lineage_candidates_preview(
            lineage="T_NK",
            bound_entries=[(prog_stub, bind_stub, ev_stub, nes_tnk_wrong_nan)],
        )

    # Cross-stage surgical #2: Lesion-first replicate collapse before equal-weight lesion averaging!
    # Donor D1 has 1 PT lesion (score 1.0) and 2 distinct LM lesions:
    #   - LM_L1 has TWO technical replicate libraries (libA=10.0, libB=10.0 -> collapsed lesion mean 10.0)
    #   - LM_L2 has ONE library (libC=4.0 -> lesion mean 4.0)
    # Equal-weight lesion average for (D1, LM) MUST be (10.0 + 4.0)/2 = 7.0 (D_T = 6.0),
    # NOT naive library-weighted (10 + 10 + 4)/3 = 8.0 (D_T = 7.0)!
    rep_lesions_shared = [
        ConfirmatoryLesionScore("D1::PT::lib1", "GSE164522", "GSE164522::D1", "PT", "D1::PT::L1", "T_NK", "All_T_NK", "P1", CONF_SCORE_OK, 1.0, 60, 60, 60, 0, 1.0, 230),
        ConfirmatoryLesionScore("D1::LM::libA", "GSE164522", "GSE164522::D1", "LM", "D1::LM::L1", "T_NK", "All_T_NK", "P1", CONF_SCORE_OK, 10.0, 60, 60, 60, 0, 1.0, 230),
        ConfirmatoryLesionScore("D1::LM::libB", "GSE164522", "GSE164522::D1", "LM", "D1::LM::L1", "T_NK", "All_T_NK", "P1", CONF_SCORE_OK, 10.0, 60, 60, 60, 0, 1.0, 230),
        ConfirmatoryLesionScore("D1::LM::libC", "GSE164522", "GSE164522::D1", "LM", "D1::LM::L2", "T_NK", "All_T_NK", "P1", CONF_SCORE_OK, 4.0, 60, 60, 60, 0, 1.0, 230),
    ]
    agg_rep = aggregate_confirmatory_scores_by_patient(rep_lesions_shared, direction=1)
    assert abs(agg_rep["donor_tissue_mean"][("GSE164522::D1", "LM")] - 7.0) < 1e-12
    assert abs(agg_rep["tumor_pair_dt"]["GSE164522::D1"] - 6.0) < 1e-12
    # Falsification proof: when all 3 LM libraries represent 3 DISTINCT lesions, mean becomes 8.0 (D_T = 7.0)!
    rep_lesions_distinct = [
        rep_lesions_shared[0],
        rep_lesions_shared[1],
        ConfirmatoryLesionScore("D1::LM::libB", "GSE164522", "GSE164522::D1", "LM", "D1::LM::L3", "T_NK", "All_T_NK", "P1", CONF_SCORE_OK, 10.0, 60, 60, 60, 0, 1.0, 230),
        rep_lesions_shared[3],
    ]
    agg_dist = aggregate_confirmatory_scores_by_patient(rep_lesions_distinct, direction=1)
    assert abs(agg_dist["donor_tissue_mean"][("GSE164522::D1", "LM")] - 8.0) < 1e-12
    assert abs(agg_dist["tumor_pair_dt"]["GSE164522::D1"] - 7.0) < 1e-12

    # P0-6: Missing ribo/HSP confounder genes in evaluate_program_scope_on_dev MUST yield NaN & fail scope!
    conf_hk = [f"CHK_{i:02d}" for i in range(1, 11)]
    conf_prog = [f"CPG_{i:02d}" for i in range(1, 6)]
    conf_genes = conf_hk + conf_prog
    conf_prog_obj = DiscoveredStableProgram(
        program_id="T_NK_CONF",
        lineage="T_NK",
        ref_fold_factor_idx=0,
        matched_fold_indices={0: 0},
        cross_fold_cosines={},
        min_cross_fold_cosine=0.95,
        top_genes=tuple(conf_prog),
        top_gene_weights={g: 1.0 / len(conf_prog) for g in conf_prog},
        full_gate_weights=np.zeros(len(conf_genes), dtype=np.float64),
    )
    conf_bags: list[BagExpressionInput] = []
    conf_evals = {}
    for idx_d, cohort in [(1, "GSE245552"), (1, "GSE164522"), (2, "GSE164522"), (3, "GSE164522"), (4, "GSE164522"), (5, "GSE164522")]:
        d_uid = f"{cohort}::CD{idx_d}"
        ts = ["PT", "LM"] if cohort == "GSE245552" else ["PT", "LM", "NC", "NL"]
        for t in ts:
            arr_c = np.full((55, len(conf_genes)), 5.0, dtype=np.float64)
            arr_c[:, len(conf_hk):] = 20.0 if t == "LM" else 4.0
            b_c = BagExpressionInput(
                cohort_id=cohort,
                donor_uid=d_uid,
                tissue_type=t,
                lesion_uid=f"{d_uid}::{t}::L1",
                library_uid=f"{d_uid}::{t}",
                lineage="T_NK",
                barcodes=np.asarray([f"{d_uid}_{t}_{c}" for c in range(55)], dtype=object),
                genes=np.asarray(conf_genes, dtype=object),
                matrix=sp.csr_matrix(arr_c),
                value_scale="raw_counts",
                measured_genes=frozenset(conf_genes),
                is_eligible=True,
            )
            conf_bags.append(b_c)
            conf_evals[b_c.bag_key] = evaluate_bag_subpopulations(b_c, conf_genes, subpop_cfg_local)
    scope_missing_conf = evaluate_program_scope_on_dev(
        program=conf_prog_obj,
        subpop_enum="All_T_NK",
        lineage_bags=conf_bags,
        subpop_evals_by_bag_key=conf_evals,
        hk_reference_genes=conf_hk,
        gate_axis_genes=conf_genes,
        subpop_cfg=subpop_cfg_local,
    )
    assert scope_missing_conf.is_valid is False
    assert math.isnan(scope_missing_conf.rho_ribo)
    assert math.isnan(scope_missing_conf.rho_hsp)
    assert "TECH_CONFOUNDER_UNMEASURABLE_OR_UNDEFINED" in scope_missing_conf.fail_reasons

    # 4. Zero eager module-level file reads & sandbox startup guard on scripts/m3_discover_programs_and_rehearse.py
    probe_py = f"""
import builtins, json, os, sys
from pathlib import Path
repo = Path({str(repo_root)!r}).resolve()
sys.path.insert(0, str(repo))
sys.path.insert(0, str(repo / "src"))

opened_project_files = []
_orig_open = builtins.open
def _tracked_open(file, *args, **kwargs):
    try:
        p = Path(os.fspath(file)).resolve()
        rel = p.relative_to(repo).as_posix()
        if rel.startswith(("configs/", "artifacts/", "data/")):
            opened_project_files.append(rel)
    except Exception:
        pass
    return _orig_open(file, *args, **kwargs)

builtins.open = _tracked_open
import scripts.m3_discover_programs_and_rehearse as m3_script
from crlm_v2.infra.sandbox_runner import SandboxIsolationError

opened_on_import = list(opened_project_files)
raised_sandbox = False
try:
    m3_script.run_m3_pipeline(repo)
except SandboxIsolationError:
    raised_sandbox = True

print(json.dumps({{
    "opened_on_import": opened_on_import,
    "opened_after_failed_run": list(opened_project_files),
    "raised_sandbox": raised_sandbox,
}}))
"""
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "PYTHONHASHSEED": "0",
    }
    proc = subprocess.run(
        [sys.executable, "-c", probe_py],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Zero-eager-read probe failed: {proc.stderr}"
    probe_out = json.loads(proc.stdout.strip())
    assert probe_out["raised_sandbox"] is True
    assert probe_out["opened_on_import"] == []
    assert probe_out["opened_after_failed_run"] == []


def test_m3_pipeline_end_to_end_synthetic_sandbox_and_provenance(
    repo_root: Path, tmp_path: Path, monkeypatch
) -> None:
    """End-to-end synthetic CPU run of `scripts/m3_discover_programs_and_rehearse.py` verifying DAG integrity."""
    import importlib.util
    import shutil
    from crlm_v2.infra.provenance import verify_v2_integrity
    from crlm_v2.io.library_mask import compute_mask_from_matrix

    spec = importlib.util.spec_from_file_location(
        "m3_discover_programs_and_rehearse",
        repo_root / "scripts" / "m3_discover_programs_and_rehearse.py",
    )
    assert spec is not None and spec.loader is not None
    m3_script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m3_script)

    # Set up isolated fake repo in tmp_path (NO vault_external, NO .git!)
    (tmp_path / "configs").mkdir(parents=True)
    for cfg_name in ("frozen_subpop_gates.yaml", "static_exposure_ledger.json"):
        shutil.copy2(repo_root / "configs" / cfg_name, tmp_path / "configs" / cfg_name)

    subpop_cfg = load_frozen_subpop_gates_config(
        tmp_path / "configs" / "frozen_subpop_gates.yaml",
        stage="M3",
        repo_root=tmp_path,
    )

    # Compact gene universe: all M3 gate markers + 240 HK genes + 36 signal genes + 4 ribo/HSP confounder genes
    all_markers = sorted(
        {
            g
            for lcfg in subpop_cfg["lineages"].values()
            for ms in lcfg["marker_sets"].values()
            for g in ms["markers"]
        }
        | {
            g
            for lcfg in subpop_cfg["lineages"].values()
            for g in lcfg["gate_exclusion_genes"]
        }
    )
    hk_genes = [f"SYN_HK_{i:03d}" for i in range(1, 241)]
    sig_genes = [f"SYN_SIG_{i:02d}" for i in range(1, 37)]
    mt_depth_genes = ["MT-CO1", "MT-CO2", "MT-CO3", "MT-ND1", "MT-ND2", "MT-ND3"]
    tech_genes = mt_depth_genes + ["RPS6", "RPL13", "HSPA1A", "HSP90AA1"]
    gate_axis = sorted(set(all_markers + hk_genes + sig_genes + tech_genes))
    (tmp_path / "configs" / "gate_axis_g_gate.txt").write_text(
        "\n".join(gate_axis) + "\n", encoding="utf-8"
    )
    g2i = {g: i for i, g in enumerate(gate_axis)}
    rng = make_numpy_rng("test12_e2e_m3_synth", "all")

    # 10 synthetic donors: 5 GSE245552 (PT/LM) + 5 GSE164522 (PT/LM/NC/NL quartets)
    donors_245 = [f"GSE245552::Pt{i:02d}" for i in range(1, 6)]
    donors_164 = [f"GSE164522::patient{i:02d}" for i in range(1, 6)]
    all_donors = donors_245 + donors_164

    donor_summary = {}
    qc_summary_rows = []
    bag_index_rows = []
    (tmp_path / "artifacts" / "m1" / "libraries").mkdir(parents=True)
    (tmp_path / "artifacts" / "m2" / "bags").mkdir(parents=True)
    (tmp_path / "artifacts" / "m4" / "tier1").mkdir(parents=True)
    (tmp_path / "artifacts" / "m4" / "tier2").mkdir(parents=True)

    for d_idx, d in enumerate(all_donors):
        cohort = d.split("::", 1)[0]
        tissues = ["PT", "LM", "NC", "NL"] if cohort == "GSE164522" else ["PT", "LM"]
        donor_summary[d] = {
            "cohort_id": cohort,
            "has_PT": "PT" in tissues,
            "has_LM": "LM" in tissues,
            "has_NC": "NC" in tissues,
            "has_NL": "NL" in tissues,
            "is_tumor_pair": True,
            "is_quartet": len(tissues) == 4,
            "n_libraries": len(tissues),
            "library_uids": [f"{d}::{t}" for t in tissues],
        }
        for t_idx, tissue in enumerate(tissues):
            slug = f"{d.replace('::', '__')}__{tissue}"
            lib_uid = f"{d}::{tissue}"
            lesion_uid = f"{d}::{tissue}::L1"
            bundle_dir = tmp_path / "artifacts" / "m1" / "libraries" / slug
            bundle_dir.mkdir(parents=True, exist_ok=True)

            # 180 QC-pass cells: 60 T_NK, 60 Myeloid, 60 B_Plasma
            n_cells = 180
            counts = np.zeros((n_cells, len(gate_axis)), dtype=np.float32)
            # Constant HK expression across all cells & tissues
            for g in hk_genes:
                counts[:, g2i[g]] = 4.0
            # Independent donor/tissue-varying detected-gene depth, ribo & HSP confounders (|rho| < 0.50)
            n_mt_on = 1 + ((d_idx * 2 + (1 if tissue in ("PT", "NL") else 0)) % len(mt_depth_genes))
            for g_mt in mt_depth_genes[:n_mt_on]:
                counts[:, g2i[g_mt]] = 10.0
            ribo_lvl = float(2 + 4 * ((d_idx * 3 + t_idx) % 5))
            hsp_lvl = float(2 + 4 * ((d_idx * 5 + 4 - t_idx) % 5))
            counts[:, g2i["RPS6"]] = ribo_lvl
            counts[:, g2i["RPL13"]] = ribo_lvl
            counts[:, g2i["HSPA1A"]] = hsp_lvl
            counts[:, g2i["HSP90AA1"]] = hsp_lvl
            # Signal genes: upregulated in LM vs PT, flat in NC vs NL
            lm_boost = 18.0 if tissue == "LM" else (3.0 if tissue == "PT" else 3.0)
            for c in range(n_cells):
                if c % 2 == 0:
                    for g in sig_genes[:18]:
                        counts[c, g2i[g]] = lm_boost + float(rng.integers(0, 3))
                    for g in sig_genes[18:]:
                        counts[c, g2i[g]] = 1.0
                else:
                    for g in sig_genes[:18]:
                        counts[c, g2i[g]] = 1.0
                    for g in sig_genes[18:]:
                        counts[c, g2i[g]] = 10.0 + float(rng.integers(0, 3))

            # Assign lineage markers cleanly (including CD8_T + CD4_Conv so All_T_NK decomposition is rich!)
            for g in subpop_cfg["lineages"]["T_NK"]["marker_sets"]["T_pan"]["markers"]:
                counts[:60, g2i[g]] = 20.0
            for g in subpop_cfg["lineages"]["T_NK"]["marker_sets"]["CD8"]["markers"]:
                counts[:35, g2i[g]] = 20.0
            for g in subpop_cfg["lineages"]["T_NK"]["marker_sets"]["CD4_conv"]["markers"]:
                counts[35:60, g2i[g]] = 20.0
            for g in ["LYZ", "CSF1R", "C1QA", "C1QB", "C1QC", "CD68", "MRC1", "MSR1"]:
                counts[60:120, g2i[g]] = 20.0
            for g in ["CD79A", "CD79B", "MS4A1", "CD19", "BANK1"]:
                counts[120:180, g2i[g]] = 20.0

            mat = sp.csr_matrix(counts)
            bcs = [f"{slug}_C{i:03d}" for i in range(n_cells)]
            mask = compute_mask_from_matrix(
                library_uid=lib_uid,
                genes=gate_axis,
                matrix=mat,
                has_raw_library_features=True,
            )
            meta_p = bundle_dir / "library_meta.json"
            mat_p = bundle_dir / "qc_pass_matrix.npz"
            meta_p.write_text(
                json.dumps(
                    {
                        "cohort_id": cohort,
                        "donor_uid": d,
                        "tissue_type": tissue,
                        "lesion_uid": lesion_uid,
                        "library_uid": lib_uid,
                        "value_scale": "raw_counts",
                        "genes": gate_axis,
                        "qc_pass_barcodes": bcs,
                        "mask": mask.to_dict(),
                    }
                ),
                encoding="utf-8",
            )
            sp.save_npz(mat_p, mat)

            fates = (["pure_T_NK"] * 60) + (["pure_Myeloid"] * 60) + (["pure_B_Plasma"] * 60)
            fates_p = tmp_path / "artifacts" / "m2" / "bags" / f"{slug}_gate_fates.parquet"
            pd.DataFrame(
                {
                    "barcode": bcs,
                    "qc_pass_cell_idx": np.arange(n_cells, dtype=np.int64),
                    "final_fate": fates,
                }
            ).to_parquet(fates_p, index=False)

            qc_summary_rows.append(
                {
                    "cohort_id": cohort,
                    "donor_uid": d,
                    "tissue_type": tissue,
                    "library_uid": lib_uid,
                    "library_slug": slug,
                    "bundle_rel_dir": f"artifacts/m1/libraries/{slug}",
                }
            )
            for lin in ("T_NK", "Myeloid", "B_Plasma"):
                bag_index_rows.append(
                    {
                        "cohort_id": cohort,
                        "donor_uid": d,
                        "tissue_type": tissue,
                        "lesion_uid": lesion_uid,
                        "library_uid": lib_uid,
                        "library_slug": slug,
                        "lineage": lin,
                        "value_scale": "raw_counts",
                        "n_pure_cells": 60,
                        "bag_status": "ELIGIBLE",
                        "is_eligible": True,
                        "m1_meta_rel_path": f"artifacts/m1/libraries/{slug}/library_meta.json",
                        "m1_matrix_rel_path": f"artifacts/m1/libraries/{slug}/qc_pass_matrix.npz",
                        "m2_gate_fates_rel_path": f"artifacts/m2/bags/{slug}_gate_fates.parquet",
                        "mask_sha256": mask.mask_sha256,
                    }
                )

    outer_folds = [
        {
            "outer_fold": f,
            "train_donors": [d for i, d in enumerate(all_donors) if (i % 5) != f],
            "test_donors": [d for i, d in enumerate(all_donors) if (i % 5) == f],
        }
        for f in range(5)
    ]
    (tmp_path / "artifacts" / "m1" / "donor_splits.json").write_text(
        json.dumps(
            {
                "cohorts": ["GSE245552", "GSE164522"],
                "donor_summary": donor_summary,
                "protocols": {"JointDev_5Fold": {"outer_folds": outer_folds}},
            }
        ),
        encoding="utf-8",
    )
    pd.DataFrame(qc_summary_rows).to_csv(tmp_path / "artifacts" / "m1" / "library_qc_summary.csv", index=False)
    pd.DataFrame(bag_index_rows).to_parquet(tmp_path / "artifacts" / "m2" / "lineage_bags_index.parquet", index=False)

    # Synthetic locked M4 Tier-1 attributions (all 5 canonical outer folds)
    attr_rows = []
    for lin in ("T_NK", "Myeloid", "B_Plasma"):
        for ofold in CANONICAL_JOINTDEV_OUTER_FOLDS:
            for idx_g, g in enumerate(sig_genes + hk_genes[:64]):
                attr_rows.append(
                    {
                        "protocol": "JointDev_5Fold",
                        "outer_fold": ofold,
                        "lineage": lin,
                        "representation": "PCA-32",
                        "model_name": "PairedBgMIL",
                        "gene": g,
                        "mean_gene_weight": 0.05 if idx_g < 18 else 0.001,
                        "mean_attr_LM": 0.2 if idx_g < 18 else 0.0,
                        "mean_attr_PT": 0.0,
                        "diff_attr_LM_minus_PT": 0.2 if idx_g < 18 else -0.01,
                    }
                )
    pd.DataFrame(attr_rows).to_parquet(
        tmp_path / "artifacts" / "m4" / "tier1" / "tier1_gene_attributions.parquet", index=False
    )

    # Activate sandbox env for tmp_path
    monkeypatch.setenv("CRLM_SANDBOX_ACTIVE", "1")
    monkeypatch.setenv("CRLM_SANDBOX_STAGE", "M3")
    monkeypatch.setenv("CRLM_SANDBOX_MODE", "permission_fallback")
    monkeypatch.setenv("CRLM_REPO_ROOT", str(tmp_path))

    non_canon_out = tmp_path / "artifacts" / "m3_test_out"

    # P0-4a: Non-canonical overrides WITHOUT allow_non_canonical_test_overrides MUST fail!
    with pytest.raises(ValueError, match="allow_non_canonical_test_overrides"):
        m3_script.run_m3_pipeline(
            tmp_path,
            n_hvg=36,
            output_dir=non_canon_out,
        )

    # P0-4b: Non-canonical overrides targeting canonical artifacts/m3/ MUST fail!
    with pytest.raises(ValueError, match="Refusing to write non-canonical M3 run"):
        m3_script.run_m3_pipeline(
            tmp_path,
            n_hvg=36,
            allow_non_canonical_test_overrides=True,
        )

    # P0-4c: Stub Tier-2 summary `{"status": "SYNTH_READY"}` MUST fail strict M4 prerequisite validation!
    (tmp_path / "artifacts" / "m4" / "tier2" / "tier2_summary_report.json").write_text(
        json.dumps({"schema_version": "2.7.0", "status": "SYNTH_READY"}) + "\n", encoding="utf-8"
    )
    with pytest.raises((FileNotFoundError, ValueError)):
        m3_script.run_m3_pipeline(
            tmp_path,
            require_m4_tier2=True,
            require_full_dev_manifest=False,
            n_hvg=36,
            n_components=2,
            n_restarts=5,
            max_iter=200,
            hk_primary_size=200,
            hk_sensitivity_size=240,
            n_perm_nes=100,
            output_dir=non_canon_out,
            allow_non_canonical_test_overrides=True,
        )

    # R2 P0-1a: Incomplete 1-row `outer_0`-only predictions MUST fail strict M4 outer-fold coverage lock!
    one_row_preds = pd.DataFrame(
        [{"protocol": "JointDev_5Fold", "outer_fold": "outer_0", "lineage": "T_NK", "y_true": 1, "y_prob": 0.9}]
    )
    one_row_preds.to_parquet(tmp_path / "artifacts" / "m4" / "tier1" / "tier1_outer_predictions.parquet", index=False)
    one_row_preds.to_parquet(tmp_path / "artifacts" / "m4" / "tier2" / "tier2_outer_predictions.parquet", index=False)
    (tmp_path / "artifacts" / "m4" / "tier1" / "tier1_summary_report.json").write_text(
        json.dumps(
            {
                "schema_version": "2.7.0",
                "n_outer_prediction_rows": 1,
                "macro_avg_3lineages": [{"model_name": "PairedBgMIL", "macro_auroc": 0.85}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (tmp_path / "artifacts" / "m4" / "tier2" / "tier2_summary_report.json").write_text(
        json.dumps(
            {
                "schema_version": "2.7.0",
                "colab_gpu_parity": {"overall_pass": True, "max_cpu_gpu_abs_diff": 1e-5},
                "n_tier2_prediction_rows": 1,
                "n_combined_prediction_rows": 2,
                "table_t1_macro_avg": [{"lineage": "MACRO_AVG_3LINEAGES", "model_name": "PairedBgMIL"}],
                "table_t2_macro_avg": [{"lineage": "MACRO_AVG_3LINEAGES", "model_name": "SingleCell-MLP"}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="outer predictions"):
        m3_script.run_m3_pipeline(
            tmp_path,
            require_m4_tier2=True,
            require_full_dev_manifest=False,
            n_hvg=36,
            n_components=2,
            n_restarts=5,
            max_iter=200,
            hk_primary_size=200,
            hk_sensitivity_size=240,
            n_perm_nes=100,
            output_dir=non_canon_out,
            allow_non_canonical_test_overrides=True,
        )

    # Write realistic complete M4 Tier-1 & Tier-2 prerequisite artifacts covering all 4 protocols x 3 lineages x all folds
    pred_rows_t1 = []
    pred_rows_t2 = []
    for proto, folds in (
        ("JointDev_5Fold", CANONICAL_JOINTDEV_OUTER_FOLDS),
        ("Dev245_5Fold", CANONICAL_JOINTDEV_OUTER_FOLDS),
        ("LOCO_245_to_164", ("loco",)),
        ("LOCO_164_to_245", ("loco",)),
    ):
        for lin in ("T_NK", "Myeloid", "B_Plasma"):
            for ofold in folds:
                pred_rows_t1.append(
                    {"protocol": proto, "outer_fold": ofold, "lineage": lin, "model_name": "PairedBgMIL", "y_true": 1, "y_prob": 0.9}
                )
                pred_rows_t2.append(
                    {"protocol": proto, "outer_fold": ofold, "lineage": lin, "model_name": "SingleCell-MLP", "y_true": 1, "y_prob": 0.85}
                )
    t1_preds_df = pd.DataFrame(pred_rows_t1)
    t2_preds_df = pd.DataFrame(pred_rows_t2)
    t1_preds_df.to_parquet(tmp_path / "artifacts" / "m4" / "tier1" / "tier1_outer_predictions.parquet", index=False)
    t2_preds_df.to_parquet(tmp_path / "artifacts" / "m4" / "tier2" / "tier2_outer_predictions.parquet", index=False)
    (tmp_path / "artifacts" / "m4" / "tier1" / "tier1_summary_report.json").write_text(
        json.dumps(
            {
                "schema_version": "2.7.0",
                "n_outer_prediction_rows": len(t1_preds_df),
                "macro_avg_3lineages": [{"model_name": "PairedBgMIL", "macro_auroc": 0.85}],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # R2 P0-1b: Bogus `n_combined_prediction_rows = 777` MUST fail exact len(tier1)+len(tier2) check!
    (tmp_path / "artifacts" / "m4" / "tier2" / "tier2_summary_report.json").write_text(
        json.dumps(
            {
                "schema_version": "2.7.0",
                "colab_gpu_parity": {"overall_pass": True, "max_cpu_gpu_abs_diff": 1e-5},
                "n_tier2_prediction_rows": len(t2_preds_df),
                "n_combined_prediction_rows": 777,
                "table_t1_macro_avg": [{"lineage": "MACRO_AVG_3LINEAGES", "model_name": "PairedBgMIL"}],
                "table_t2_macro_avg": [{"lineage": "MACRO_AVG_3LINEAGES", "model_name": "SingleCell-MLP"}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="n_combined_prediction_rows mismatch"):
        m3_script.run_m3_pipeline(
            tmp_path,
            require_m4_tier2=True,
            require_full_dev_manifest=False,
            n_hvg=36,
            n_components=2,
            n_restarts=5,
            max_iter=200,
            hk_primary_size=200,
            hk_sensitivity_size=240,
            n_perm_nes=100,
            output_dir=non_canon_out,
            allow_non_canonical_test_overrides=True,
        )

    # Restore exact combined prediction count
    (tmp_path / "artifacts" / "m4" / "tier2" / "tier2_summary_report.json").write_text(
        json.dumps(
            {
                "schema_version": "2.7.0",
                "colab_gpu_parity": {"overall_pass": True, "max_cpu_gpu_abs_diff": 1e-5},
                "n_tier2_prediction_rows": len(t2_preds_df),
                "n_combined_prediction_rows": len(t1_preds_df) + len(t2_preds_df),
                "table_t1_macro_avg": [{"lineage": "MACRO_AVG_3LINEAGES", "model_name": "PairedBgMIL"}],
                "table_t2_macro_avg": [{"lineage": "MACRO_AVG_3LINEAGES", "model_name": "SingleCell-MLP"}],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # R2 P0-1c: Incomplete or extra-fold `tier1_gene_attributions.parquet` in ANY group MUST fail M4 prerequisite lock!
    incomp_attr = [r for r in attr_rows if r["outer_fold"] != "outer_4"]
    pd.DataFrame(incomp_attr).to_parquet(
        tmp_path / "artifacts" / "m4" / "tier1" / "tier1_gene_attributions.parquet", index=False
    )
    with pytest.raises(ValueError, match="Tier-1 gene attributions invalid/incomplete"):
        m3_script.run_m3_pipeline(
            tmp_path,
            require_m4_tier2=True,
            require_full_dev_manifest=False,
            n_hvg=36,
            n_components=2,
            n_restarts=5,
            max_iter=200,
            hk_primary_size=200,
            hk_sensitivity_size=240,
            n_perm_nes=100,
            output_dir=non_canon_out,
            allow_non_canonical_test_overrides=True,
        )

    # Extra `outer_5` in a non-canonical model group (`MeanPool-Linear`) or missing fold in `Dev245_5Fold` MUST also fail!
    noncanon_extra_attr = list(attr_rows) + [
        {
            "protocol": "JointDev_5Fold",
            "outer_fold": "outer_5",
            "lineage": "T_NK",
            "representation": "PCA-32",
            "model_name": "MeanPool-Linear",
            "gene": sig_genes[0],
            "mean_gene_weight": 0.01,
            "mean_attr_LM": 0.1,
            "mean_attr_PT": 0.0,
            "diff_attr_LM_minus_PT": 0.1,
        }
    ]
    pd.DataFrame(noncanon_extra_attr).to_parquet(
        tmp_path / "artifacts" / "m4" / "tier1" / "tier1_gene_attributions.parquet", index=False
    )
    with pytest.raises(ValueError, match="MeanPool-Linear"):
        m3_script.run_m3_pipeline(
            tmp_path,
            require_m4_tier2=True,
            require_full_dev_manifest=False,
            n_hvg=36,
            n_components=2,
            n_restarts=5,
            max_iter=200,
            hk_primary_size=200,
            hk_sensitivity_size=240,
            n_perm_nes=100,
            output_dir=non_canon_out,
            allow_non_canonical_test_overrides=True,
        )

    noncanon_dev245_nan = list(attr_rows) + [
        {
            "protocol": "Dev245_5Fold",
            "outer_fold": ofold,
            "lineage": "T_NK",
            "representation": "PCA-32",
            "model_name": "PairedBgMIL",
            "gene": sig_genes[0],
            "mean_gene_weight": 0.01,
            "mean_attr_LM": 0.1,
            "mean_attr_PT": 0.0,
            "diff_attr_LM_minus_PT": float("nan") if ofold == "outer_4" else 0.1,
        }
        for ofold in CANONICAL_JOINTDEV_OUTER_FOLDS
    ]
    pd.DataFrame(noncanon_dev245_nan).to_parquet(
        tmp_path / "artifacts" / "m4" / "tier1" / "tier1_gene_attributions.parquet", index=False
    )
    with pytest.raises(ValueError, match="Dev245_5Fold"):
        m3_script.run_m3_pipeline(
            tmp_path,
            require_m4_tier2=True,
            require_full_dev_manifest=False,
            n_hvg=36,
            n_components=2,
            n_restarts=5,
            max_iter=200,
            hk_primary_size=200,
            hk_sensitivity_size=240,
            n_perm_nes=100,
            output_dir=non_canon_out,
            allow_non_canonical_test_overrides=True,
        )
    # Restore complete 5-fold Tier-1 gene attributions
    pd.DataFrame(attr_rows).to_parquet(
        tmp_path / "artifacts" / "m4" / "tier1" / "tier1_gene_attributions.parquet", index=False
    )

    # Cross-stage surgical #1: Writer-shaped 11-column `tier2_gene_attributions.parquet` validation & loading!
    t2_attr_rows = []
    for ofold in CANONICAL_JOINTDEV_OUTER_FOLDS:
        for tis in ("PT", "LM"):
            for idx_g, g in enumerate(sig_genes[:10]):
                t2_attr_rows.append(
                    {
                        "protocol": "JointDev_5Fold",
                        "outer_fold": ofold,
                        "lineage": "T_NK",
                        "representation": "PCA-32",
                        "model_name": "PairedMLP",
                        "bag_key": f"GSE245552::Pt01::{tis}::T_NK::{ofold}",
                        "donor_uid": "GSE245552::Pt01",
                        "tissue_type": tis,
                        "gene": g,
                        "operator_gene_weight": 0.05,
                        "gene_attribution": 0.30 if tis == "LM" else 0.05,
                    }
                )
        # Also include a PanImmune row to verify PanImmune lineage is accepted in Tier-2 gene attributions!
        t2_attr_rows.append(
            {
                "protocol": "JointDev_5Fold",
                "outer_fold": ofold,
                "lineage": "PanImmune",
                "representation": "PCA-32",
                "model_name": "PairedBgMIL-PanImmune",
                "bag_key": f"GSE245552::Pt01::LM::PanImmune::{ofold}",
                "donor_uid": "GSE245552::Pt01",
                "tissue_type": "LM",
                "gene": sig_genes[0],
                "operator_gene_weight": 0.04,
                "gene_attribution": 0.20,
            }
        )
    t2_attr_p = tmp_path / "artifacts" / "m4" / "tier2" / "tier2_gene_attributions.parquet"

    # (a) Missing writer column (`bag_key` omitted) MUST raise ValueError
    pd.DataFrame(t2_attr_rows).drop(columns=["bag_key"]).to_parquet(t2_attr_p, index=False)
    with pytest.raises(ValueError, match="missing required writer columns"):
        m3_script.run_m3_pipeline(
            tmp_path,
            require_m4_tier2=True,
            require_full_dev_manifest=False,
            n_hvg=36,
            n_components=2,
            n_restarts=5,
            max_iter=200,
            hk_primary_size=200,
            hk_sensitivity_size=240,
            n_perm_nes=100,
            output_dir=non_canon_out,
            allow_non_canonical_test_overrides=True,
        )

    # (b) Bogus `outer_5` in `tier2_gene_attributions.parquet` MUST raise ValueError
    bad_t2_attr = list(t2_attr_rows) + [{**t2_attr_rows[0], "outer_fold": "outer_5"}]
    pd.DataFrame(bad_t2_attr).to_parquet(t2_attr_p, index=False)
    with pytest.raises(ValueError, match="invalid outer_fold"):
        m3_script.run_m3_pipeline(
            tmp_path,
            require_m4_tier2=True,
            require_full_dev_manifest=False,
            n_hvg=36,
            n_components=2,
            n_restarts=5,
            max_iter=200,
            hk_primary_size=200,
            hk_sensitivity_size=240,
            n_perm_nes=100,
            output_dir=non_canon_out,
            allow_non_canonical_test_overrides=True,
        )

    # Write valid writer-shaped `tier2_gene_attributions.parquet` and bind exact `n_tier2_gene_attribution_rows`
    pd.DataFrame(t2_attr_rows).to_parquet(t2_attr_p, index=False)
    (tmp_path / "artifacts" / "m4" / "tier2" / "tier2_summary_report.json").write_text(
        json.dumps(
            {
                "schema_version": "2.7.0",
                "colab_gpu_parity": {"overall_pass": True, "max_cpu_gpu_abs_diff": 1e-5},
                "n_tier2_prediction_rows": len(t2_preds_df),
                "n_tier2_gene_attribution_rows": len(t2_attr_rows),
                "n_combined_prediction_rows": len(t1_preds_df) + len(t2_preds_df),
                "table_t1_macro_avg": [{"lineage": "MACRO_AVG_3LINEAGES", "model_name": "PairedBgMIL"}],
                "table_t2_macro_avg": [{"lineage": "MACRO_AVG_3LINEAGES", "model_name": "SingleCell-MLP"}],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # P1-7: Verify pre-load external cohort guard blocks poisoned lineage_bags_index.parquet BEFORE opening bundles!
    poison_idx = pd.DataFrame(bag_index_rows + [{**bag_index_rows[0], "cohort_id": "EXTERNAL_BAD"}])
    poison_idx.to_parquet(tmp_path / "artifacts" / "m2" / "lineage_bags_index.parquet", index=False)
    with pytest.raises(RuntimeError, match="ANTI-LEAKAGE BLOCK"):
        m3_script.run_m3_pipeline(
            tmp_path,
            require_m4_tier2=True,
            require_full_dev_manifest=False,
            n_hvg=36,
            n_components=2,
            n_restarts=5,
            max_iter=200,
            hk_primary_size=200,
            hk_sensitivity_size=240,
            n_perm_nes=100,
            output_dir=non_canon_out,
            allow_non_canonical_test_overrides=True,
        )
    # Restore clean Dev-only manifest
    pd.DataFrame(bag_index_rows).to_parquet(tmp_path / "artifacts" / "m2" / "lineage_bags_index.parquet", index=False)

    # Execute full valid synthetic M3 pipeline into non-canonical output directory
    summary = m3_script.run_m3_pipeline(
        tmp_path,
        require_m4_tier2=True,
        require_full_dev_manifest=False,
        n_hvg=36,
        n_components=2,
        n_restarts=5,
        max_iter=200,
        hk_primary_size=200,
        hk_sensitivity_size=240,
        n_perm_nes=100,
        register_provenance=True,
        output_dir=non_canon_out,
        allow_non_canonical_test_overrides=True,
    )
    assert summary["compute_device"] == "cpu_only"
    assert summary["attribution_source"] == "tier1+tier2"
    assert summary["hk_panel_status"] in {HK_STATUS_OK_400, HK_STATUS_OK_PARTIAL_SENS}
    assert summary["n_hk200_genes"] == 200
    assert sum(summary["n_stable_programs_by_lineage"].values()) >= 1
    assert not (tmp_path / "artifacts" / "m3").exists(), "Canonical artifacts/m3/ must remain untouched!"
    assert (non_canon_out / "dev_full_gate_attrition_audit.csv").is_file()
    assert (non_canon_out / "hk_panel_stability_diagnostic.csv").is_file()
    assert (non_canon_out / "m3_subpop_decomposition_audit.csv").is_file()

    # P1-6: Verify fold HVGs + sigma_f persisted AND JSON weights preserve full IEEE float64 precision!
    for lin in ("T_NK", "Myeloid", "B_Plasma"):
        f_diags = summary["fold_nmf_diagnostics"][lin]
        assert len(f_diags) == 5
        for fd in f_diags:
            assert len(fd["hvg_genes"]) == fd["n_hvg"]
            assert len(fd["sigma_f"]) == fd["n_hvg"]
            assert all(x >= 1e-4 for x in fd["sigma_f"])

    prog_json = json.loads((non_canon_out / "m3_discovered_programs.json").read_text(encoding="utf-8"))
    hk_json = json.loads((non_canon_out / "hk_reference_panels.json").read_text(encoding="utf-8"))
    assert prog_json["n_bound_programs_total"] >= 1
    decomp_df = pd.read_csv(non_canon_out / "m3_subpop_decomposition_audit.csv")
    assert len(decomp_df) > 0
    assert "mean_delta_prop_LM_minus_PT" in decomp_df.columns
    assert "mean_signed_D_T_within_subpop" in decomp_df.columns
    first_stab = prog_json["stable_programs_summary"][0]
    assert abs(sum(first_stab["top_gene_weights"].values()) - 1.0) < 1e-14

    # Round-tripped JSON top_gene_weights pass score_confirmatory_program_lesion directly without error!
    one_bundle = tmp_path / "artifacts" / "m1" / "libraries" / qc_summary_rows[0]["library_slug"]
    one_meta = json.loads((one_bundle / "library_meta.json").read_text(encoding="utf-8"))
    one_mat = sp.load_npz(one_bundle / "qc_pass_matrix.npz").tocsr()
    rt_sc = score_confirmatory_program_lesion(
        matrix=one_mat,
        genes=one_meta["genes"],
        measured_genes=frozenset(one_meta["mask"]["measured_genes"]),
        value_scale=one_meta["value_scale"],
        subpop_cell_indices=np.arange(25, dtype=np.int64),
        n_lineage_cells=60,
        program_weights=first_stab["top_gene_weights"],
        hk_reference_genes=hk_json["hk200_genes"],
    )
    assert rt_sc.status == CONF_SCORE_OK

    # Verify cryptographic ProvenanceDAG integrity over non_canon_out -> 9 nodes, 0 orphans, 0 hash mismatches!
    rep = verify_v2_integrity(
        tmp_path,
        allowed_stages=["M3"],
        firewall_stage="M3",
        scan_dirs=[non_canon_out],
    )
    assert rep.ok is True, f"M3 provenance integrity issues: {rep.issues}"
    assert rep.verified_nodes == 9


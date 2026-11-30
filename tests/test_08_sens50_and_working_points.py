"""Test 8 (M4_TIER0_TIER1): Hard Sens_LM >= 0.50 feasibility filter, normal lesion hinge >= 0.9741, and OOF 75%-sens working point."""

from __future__ import annotations

import math
from typing import List

import numpy as np
import pytest
import scipy.sparse as sp
import torch

from crlm_v2.encoders.fold_pca import BagExpressionInput
from crlm_v2.infra.determinism import make_numpy_rng
from crlm_v2.models.fit_operator import (
    BagMeta,
    GridCandidateEval,
    HyperparamGamma,
    compute_lesion_weights,
    compute_oof_matched_sensitivity_threshold,
    compute_paired_bg_mil_losses,
    evaluate_oof_metrics_for_gamma,
    fit,
    fit_regularized_platt,
    select_hyperparameter_from_oof,
)


def _make_synthetic_dataset_for_wp(n_donors: int = 10) -> List[BagExpressionInput]:
    rng = make_numpy_rng("test_08_wp_v1")
    genes = [f"GENE{i:03d}" for i in range(60)]
    genes_arr = np.asarray(genes, dtype=object)
    measured = frozenset(genes)
    bags: List[BagExpressionInput] = []
    for d in range(n_donors):
        donor = f"SYNTH::D{d:02d}"
        for tissue in ("PT", "LM", "NC", "NL"):
            mat = rng.poisson(lam=3.0, size=(16, len(genes))).astype(np.int32)
            if tissue == "LM":
                mat[:, :12] += rng.poisson(lam=7.0, size=(16, 12)).astype(np.int32)
            elif tissue == "PT":
                mat[:, 12:24] += rng.poisson(lam=4.0, size=(16, 12)).astype(np.int32)
            bcs = np.asarray([f"{donor}_{tissue}_{i}" for i in range(16)], dtype=object)
            bags.append(
                BagExpressionInput(
                    cohort_id="SYNTH",
                    donor_uid=donor,
                    tissue_type=tissue,
                    lesion_uid=f"{donor}::{tissue}::L1",
                    library_uid=f"{donor}::{tissue}::LIB1",
                    lineage="Myeloid",
                    barcodes=bcs,
                    genes=genes_arr.copy(),
                    matrix=sp.csr_matrix(mat),
                    value_scale="raw_counts",
                    measured_genes=measured,
                    is_eligible=True,
                )
            )
    return bags


def test_hard_sens50_feasibility_lesion_hinge_and_matched_sens_threshold() -> None:
    """Canonical Test 8: Sens>=0.50 rejects all-negative models, normal hinge >= 0.9741, exact tie-break & OOF sens75 threshold."""
    # ------------------------------------------------------------------
    # 1. Hard Sens_LM_oof(s >= 0) >= 0.50 feasibility filter rejects all-negative models
    # ------------------------------------------------------------------
    metas = [
        BagMeta("D1::PT", "C1", "D1", "PT", "D1::PT::1", "L1", "Myeloid"),
        BagMeta("D1::LM", "C1", "D1", "LM", "D1::LM::1", "L2", "Myeloid"),
        BagMeta("D1::NC", "C1", "D1", "NC", "D1::NC::1", "L3", "Myeloid"),
        BagMeta("D1::NL", "C1", "D1", "NL", "D1::NL::1", "L4", "Myeloid"),
        BagMeta("D2::PT", "C1", "D2", "PT", "D2::PT::1", "L5", "Myeloid"),
        BagMeta("D2::LM", "C1", "D2", "LM", "D2::LM::1", "L6", "Myeloid"),
        BagMeta("D3::PT", "C1", "D3", "PT", "D3::PT::1", "L7", "Myeloid"),
        BagMeta("D3::LM", "C1", "D3", "LM", "D3::LM::1", "L8", "Myeloid"),
        BagMeta("D4::PT", "C1", "D4", "PT", "D4::PT::1", "L9", "Myeloid"),
        BagMeta("D4::LM", "C1", "D4", "LM", "D4::LM::1", "L10", "Myeloid"),
    ]
    g_allneg = HyperparamGamma(0.25, 0.50, 0.50, 0.25, 1e-2)
    g_feas = HyperparamGamma(0.50, 0.25, 0.25, 0.0, 1e-3)

    # All-negative model: every bag has s < 0 (Sens_LM = 0.0, PosRate_norm = 0.0)
    # Give it artificially tiny J by constructing a candidate directly AND via evaluate_oof_metrics_for_gamma
    scores_allneg = np.asarray([-2.0, -0.05, -2.0, -2.0, -2.0, -0.05, -2.0, -0.05, -2.0, -0.05], dtype=np.float64)
    # Feasible model: 3/4 LM >= 0 (Sens_LM = 0.75), but slightly higher J due to normal false positive
    scores_feas = np.asarray([-0.8, 0.5, 0.2, 0.2, -0.8, 0.4, -0.8, 0.3, -0.8, -0.2], dtype=np.float64)

    eval_allneg = evaluate_oof_metrics_for_gamma(g_allneg, scores_allneg, metas)
    eval_feas = evaluate_oof_metrics_for_gamma(g_feas, scores_feas, metas)
    assert eval_allneg.sens_lm_oof == 0.0 and eval_allneg.feasible_sens50 is False
    assert abs(eval_feas.sens_lm_oof - 0.75) < 1e-12 and eval_feas.feasible_sens50 is True

    # Even if an infeasible all-negative candidate had strictly smaller J, the hard filter MUST reject it!
    artificially_lower_j_infeas = GridCandidateEval(
        gamma=g_allneg,
        sens_lm_oof=0.0,
        pos_rate_norm_oof=0.0,
        l_cls_oof=0.10,
        l_pair_oof=0.05,
        l_bg_shift_oof=0.0,
        j_score=0.1125,  # strictly lower than eval_feas.j_score!
        feasible_sens50=False,
    )
    assert artificially_lower_j_infeas.j_score < eval_feas.j_score
    chosen, used_fb = select_hyperparameter_from_oof([artificially_lower_j_infeas, eval_feas])
    assert used_fb is False
    assert chosen.gamma == g_feas

    # Exact deterministic tie-break `(-lambda_l2, lambda_excess, lambda_hinge, lambda_shift, lambda_pair)` within 1e-9
    g_t1 = HyperparamGamma(0.50, 0.50, 0.50, 0.25, 1e-3)
    g_t2 = HyperparamGamma(0.50, 0.25, 0.25, 0.0, 1e-2)  # wins on -lambda_l2 (-0.01 < -0.001)
    g_t3 = HyperparamGamma(0.25, 0.25, 0.25, 0.0, 1e-2)  # beats g_t2 on lambda_pair (0.25 < 0.50)
    tie_cands = [
        GridCandidateEval(g_t1, 0.75, 0.0, 0.5, 0.2, 0.1, 0.575, True),
        GridCandidateEval(g_t2, 0.75, 0.0, 0.5, 0.2, 0.1, 0.575 + 5e-10, True),
        GridCandidateEval(g_t3, 0.75, 0.0, 0.5, 0.2, 0.1, 0.575 + 9e-10, True),
    ]
    chosen_tie, fb_tie = select_hyperparameter_from_oof(tie_cands)
    assert fb_tie is False
    assert chosen_tie.gamma == g_t3

    # Fallback when ALL candidates have Sens_LM < 0.50: selects max-sensitivity subset and flags fallback=True
    low_a = GridCandidateEval(g_t1, 0.25, 0.0, 0.5, 0.2, 0.1, 0.40, False)
    low_b = GridCandidateEval(g_t2, 0.40, 0.0, 0.6, 0.2, 0.1, 0.65, False)
    chosen_fb, fb_flag = select_hyperparameter_from_oof([low_a, low_b])
    assert fb_flag is True
    assert chosen_fb.gamma == g_t2

    # ------------------------------------------------------------------
    # 2. Normal lesion hinge softplus(s + 0.5) >= 0.9741 for positive-predicted normal lesions
    # ------------------------------------------------------------------
    expected_at_zero = math.log1p(math.exp(0.5))  # 0.9740769841801067 -> rounds to 0.9741
    assert round(expected_at_zero, 4) == 0.9741

    # Single-organ NC only (weight 1.0) at s = 0.0 and s = 0.001
    nc_only_metas = [
        BagMeta("D1::PT", "C1", "D1", "PT", "D1::PT::1", "L1", "Myeloid"),
        BagMeta("D1::LM", "C1", "D1", "LM", "D1::LM::1", "L2", "Myeloid"),
        BagMeta("D1::NC", "C1", "D1", "NC", "D1::NC::1", "L3", "Myeloid"),
    ]
    _, diag_nc0 = compute_paired_bg_mil_losses(
        torch.tensor([-1.0, 1.0, 0.0], dtype=torch.float64),
        nc_only_metas,
        gamma=HyperparamGamma(0.0, 0.0, 1.0, 0.0, 0.0),
        use_entropy=False,
    )
    assert abs(diag_nc0["L_bg_hinge"] - expected_at_zero) < 1e-12

    _, diag_nc_pos = compute_paired_bg_mil_losses(
        torch.tensor([-1.0, 1.0, 0.001], dtype=torch.float64),
        nc_only_metas,
        gamma=HyperparamGamma(0.0, 0.0, 1.0, 0.0, 0.0),
        use_entropy=False,
    )
    assert diag_nc_pos["L_bg_hinge"] >= 0.9741

    # Dual-organ NC + NL (0.5 / 0.5 weights) both predicted positive (s = 0.01, s = 0.50)
    dual_norm_metas = nc_only_metas + [BagMeta("D1::NL", "C1", "D1", "NL", "D1::NL::1", "L4", "Myeloid")]
    _, diag_dual = compute_paired_bg_mil_losses(
        torch.tensor([-1.0, 1.0, 0.01, 0.50], dtype=torch.float64),
        dual_norm_metas,
        gamma=HyperparamGamma(0.0, 0.0, 1.0, 0.0, 0.0),
        use_entropy=False,
    )
    expected_dual = 0.5 * (math.log1p(math.exp(0.51)) + math.log1p(math.exp(1.00)))
    assert abs(diag_dual["L_bg_hinge"] - expected_dual) < 1e-12
    assert diag_dual["L_bg_hinge"] >= 0.9741

    # ------------------------------------------------------------------
    # 3. Shared weighted Platt (regular + sd < 1e-8 fallback) & OOF 75%-sens threshold
    # ------------------------------------------------------------------
    platt_const = fit_regularized_platt(
        scores=np.array([0.5, 0.5, 0.5, 0.5]),
        y_true=np.array([0.0, 1.0, 0.0, 1.0]),
        weights=np.array([0.25, 0.25, 0.25, 0.25]),
    )
    assert platt_const.used_degenerate_sd_fallback is True
    assert platt_const.a == 0.0 and abs(platt_const.c - 0.0) < 1e-12
    assert abs(platt_const.predict_proba(0.5) - 0.5) < 1e-12

    # Exact maximum threshold achieving weighted OOF LM sensitivity >= 0.75
    s_wp = np.array([-1.0, -0.5, -0.2, -0.1, 0.1, 0.4, 0.6, 0.9])
    y_wp = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    w_wp = np.full(8, 0.125)
    tau_75, achieved = compute_oof_matched_sensitivity_threshold(s_wp, y_wp, w_wp, target_sens=0.75)
    assert abs(tau_75 - 0.4) < 1e-12
    assert abs(achieved - 0.75) < 1e-12
    # Any strictly higher threshold drops LM sensitivity below 0.75
    lm_s = s_wp[y_wp == 1.0]
    assert float(np.mean(lm_s >= tau_75 + 1e-6)) < 0.75

    # End-to-end fit(T) exports BOTH tau_raw_0 == 0.0 AND tau_raw_sens75 and uses them in predict_bag()!
    synth_bags = _make_synthetic_dataset_for_wp(n_donors=10)
    pred = fit(
        synth_bags,
        model_name="PairedBgMIL",
        representation="PCA-32",
        gamma_grid=[HyperparamGamma(0.25, 0.25, 0.25, 0.0, 1e-3)],
        n_hvg=40,
        n_components=8,
        n_steps=30,
    )
    assert pred.is_evaluable
    assert pred.tau_raw_0 == 0.0
    assert np.isfinite(pred.tau_raw_sens75)
    assert pred.oof_achieved_sens75 >= 0.75 - 1e-12

    out_bag = pred.predict_bag(synth_bags[0], compute_gene_attribution=True)
    assert not out_bag.is_abstained
    assert out_bag.y_hat_0 == (1 if out_bag.s_bar >= 0.0 else 0)
    assert out_bag.y_hat_sens75 == (1 if out_bag.s_bar >= pred.tau_raw_sens75 else 0)
    assert 0.0 < out_bag.p_T < 1.0

    # P1 #1 regression: donor-organ normal positivity thresholds donor-organ mean score directly
    # (NOT averaging per-lesion binary calls!). Example: donor D1 has 2 NL lesions with s_bar=[-0.3, +0.1]
    # -> mean = -0.1 < 0.0 -> donor-organ call = 0 (NOT 0.5!).
    import importlib.util
    from pathlib import Path
    import pandas as pd

    t1_spec = importlib.util.spec_from_file_location(
        "m4_tier1_metrics_test08", Path(__file__).resolve().parents[1] / "scripts" / "m4_tier1_core_models.py"
    )
    assert t1_spec is not None and t1_spec.loader is not None
    t1_mod = importlib.util.module_from_spec(t1_spec)
    t1_spec.loader.exec_module(t1_mod)

    df_do = pd.DataFrame(
        [
            # Two tumor bags + 2 normal donor-organs (D1 NL has two lesions straddling 0 with negative mean -0.1)
            {"bag_key": "B1", "cohort_id": "C", "donor_uid": "D1", "tissue_type": "PT", "lesion_uid": "L1", "library_uid": "LIB1", "lineage": "Myeloid", "is_m2_eligible": True, "is_abstained": False, "s_bar": -1.0, "p_T": 0.2, "y_hat_0": 0, "y_hat_sens75": 0, "tau_raw_0": 0.0, "tau_raw_sens75": -0.2, "inference_ms": 1.0},
            {"bag_key": "B2", "cohort_id": "C", "donor_uid": "D1", "tissue_type": "LM", "lesion_uid": "L2", "library_uid": "LIB2", "lineage": "Myeloid", "is_m2_eligible": True, "is_abstained": False, "s_bar": 1.0, "p_T": 0.8, "y_hat_0": 1, "y_hat_sens75": 1, "tau_raw_0": 0.0, "tau_raw_sens75": -0.2, "inference_ms": 1.0},
            {"bag_key": "B3", "cohort_id": "C", "donor_uid": "D1", "tissue_type": "NL", "lesion_uid": "L3", "library_uid": "LIB3", "lineage": "Myeloid", "is_m2_eligible": True, "is_abstained": False, "s_bar": -0.3, "p_T": 0.4, "y_hat_0": 0, "y_hat_sens75": 0, "tau_raw_0": 0.0, "tau_raw_sens75": -0.2, "inference_ms": 1.0},
            {"bag_key": "B4", "cohort_id": "C", "donor_uid": "D1", "tissue_type": "NL", "lesion_uid": "L4", "library_uid": "LIB4", "lineage": "Myeloid", "is_m2_eligible": True, "is_abstained": False, "s_bar": 0.1, "p_T": 0.52, "y_hat_0": 1, "y_hat_sens75": 1, "tau_raw_0": 0.0, "tau_raw_sens75": -0.2, "inference_ms": 1.0},
            {"bag_key": "B5", "cohort_id": "C", "donor_uid": "D2", "tissue_type": "NC", "lesion_uid": "L5", "library_uid": "LIB5", "lineage": "Myeloid", "is_m2_eligible": True, "is_abstained": False, "s_bar": 0.5, "p_T": 0.6, "y_hat_0": 1, "y_hat_sens75": 1, "tau_raw_0": 0.0, "tau_raw_sens75": -0.2, "inference_ms": 1.0},
            {"bag_key": "B6", "cohort_id": "C", "donor_uid": "D3", "tissue_type": "NC", "lesion_uid": "L6", "library_uid": "LIB6", "lineage": "Myeloid", "is_m2_eligible": False, "is_abstained": True, "s_bar": float("nan"), "p_T": float("nan"), "y_hat_0": -1, "y_hat_sens75": -1, "tau_raw_0": 0.0, "tau_raw_sens75": -0.2, "inference_ms": 0.0},
        ]
    )
    m_do = t1_mod.compute_eight_dimension_metrics(
        df_do, total_fit_seconds=1.0, trainable_params_per_member=10, n_boot=500, boot_seed_tokens=("test08",)
    )
    # Donor-organs: (D1, NL) mean=-0.1 (< 0.0, >= -0.2) and (D2, NC) mean=+0.5 (>= 0.0, >= -0.2)
    assert abs(m_do["norm_donor_organ_pos_rate_at_0"] - 0.5) < 1e-12
    assert abs(m_do["norm_donor_organ_pos_rate_at_sens75"] - 1.0) < 1e-12
    # End-to-end coverage = 5/6 (exposes ineligible B6), conditional coverage = 5/5 = 1.0
    assert abs(m_do["coverage_rate"] - (5.0 / 6.0)) < 1e-12
    assert abs(m_do["coverage_rate_given_eligible"] - 1.0) < 1e-12
    assert np.isfinite(m_do["pair_mean_D_T"]) and np.isfinite(m_do["weighted_ece"])
    # Exact Clopper-Pearson 95% binomial CI & 0/N one-sided 95% upper bound (P1 #4)
    lo0, hi0, ub0 = t1_mod._clopper_pearson_ci(0, 10)
    assert lo0 == 0.0 and abs(ub0 - (1.0 - 0.05 ** (1.0 / 10.0))) < 1e-12 and hi0 > ub0
    assert 0.0 <= m_do["norm_donor_organ_pos_rate_at_0_ci_lo"] <= 0.5 <= m_do["norm_donor_organ_pos_rate_at_0_ci_hi"] <= 1.0
    assert np.isfinite(m_do["pair_nontie_concordance_ci_lo"]) and np.isfinite(m_do["pair_nontie_concordance_ci_hi"])
    # Verify donor-cluster bootstrap CIs on multi-donor tumor dataset
    df_boot = pd.DataFrame(
        [
            {"bag_key": f"T{i}_{tt}", "cohort_id": "C", "donor_uid": f"D{i}", "tissue_type": tt, "lesion_uid": f"L{i}_{tt}", "library_uid": f"LIB{i}_{tt}", "lineage": "Myeloid", "is_m2_eligible": True, "is_abstained": False, "s_bar": (0.8 if tt == "LM" else -0.6) + 0.1 * (i % 3), "p_T": 0.75 if tt == "LM" else 0.25, "y_hat_0": 1 if tt == "LM" else 0, "y_hat_sens75": 1 if tt == "LM" else 0, "tau_raw_0": 0.0, "tau_raw_sens75": 0.0, "inference_ms": 1.0}
            for i in range(8)
            for tt in ("PT", "LM")
        ]
    )
    m_boot = t1_mod.compute_eight_dimension_metrics(
        df_boot, total_fit_seconds=1.0, trainable_params_per_member=10, n_boot=1000, boot_seed_tokens=("test08_boot",)
    )
    assert 0.0 <= m_boot["weighted_auroc_ci_lo"] <= m_boot["weighted_auroc"] <= m_boot["weighted_auroc_ci_hi"] <= 1.0
    assert 0.0 <= m_boot["weighted_ap_ci_lo"] <= m_boot["weighted_ap"] <= m_boot["weighted_ap_ci_hi"] <= 1.0
    assert 0.0 <= m_boot["weighted_brier_ci_lo"] <= m_boot["weighted_brier"] <= m_boot["weighted_brier_ci_hi"] <= 1.0

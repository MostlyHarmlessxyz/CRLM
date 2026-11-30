"""Test 11 (M4_TIER2): MixMIL exact upstream parity (<1e-12) & zero-var fallback, multi-lesion Task B common-lesion rule, scMILD routing, and crlm-v2 predict CLI."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import List

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.io as sio
import scipy.sparse as sp
import torch

from crlm_v2.cli.predict_cli import (
    load_predictor_bundle,
    save_predictor_bundle,
)
from crlm_v2.encoders.fold_pca import BagExpressionInput
from crlm_v2.infra.cli import main as crlm_cli_main
from crlm_v2.infra.determinism import (
    make_numpy_rng,
    scan_source_tree_for_determinism_violations,
)
from crlm_v2.infra.firewall import scan_codebase_for_leakage_violations
from crlm_v2.io.library_mask import MASK_MODE_CONSERVATIVE_NONZERO
from crlm_v2.models.classical_ml import CLASSICAL_MODEL_NAMES, fit_classical_predictor
from crlm_v2.models.fit_operator import HyperparamGamma, fit
from crlm_v2.models.hacta_wrapper import HierarchicalMILNet, fit_hacta_predictor
from crlm_v2.models.mixmil_wrapper import (
    DeterministicMixMILModule,
    _build_packed_scatter_index,
    compute_mixmil_bag_random_effect,
    compute_upstream_compatible_scaling,
    evaluate_paired_task_b_common_lesions,
    fit_mixmil_predictor,
    import_official_upstream_mixmil,
)
from crlm_v2.models.scmild_wrapper import (
    SCMILD_CONTINUOUS_MODEL,
    SCMILD_RAW_COUNT_MODEL,
    ScMILDNet,
    enforce_scmild_table_routing,
    fit_scmild_predictor,
)
from crlm_v2.models.scpanel_wrapper import fit_scpanel_predictor
from crlm_v2.models.shortcut_controls import (
    SHORTCUT_CONTROL_NAMES,
    assign_three_valued_subpop_labels,
    build_shortcut_feature_tables_from_m1_m2,
    fit_shortcut_control,
    load_frozen_subpop_config,
)


def _make_synthetic_dev_bags(
    *,
    n_donors: int = 10,
    cells_per_bag: int = 35,
    n_genes: int = 90,
    value_scale: str = "raw_counts",
    cohort_id: str = "SYNTH_DEV",
) -> List[BagExpressionInput]:
    """Build deterministic multi-donor paired PT/LM (+ normal for first 4 donors) bags with true signal."""
    rng = make_numpy_rng("test11_synth_bags", value_scale, cohort_id, n_donors)
    genes = [f"SYNTHG{i:03d}" for i in range(n_genes)]
    genes_arr = np.asarray(genes, dtype=object)
    measured = frozenset(genes)
    bags: List[BagExpressionInput] = []

    for d_i in range(n_donors):
        donor = f"{cohort_id}::D{d_i:02d}"
        tissues = ["PT", "LM", "NC", "NL"] if d_i < 4 else ["PT", "LM"]
        for t in tissues:
            # Inject strong reproducible signal on first 12 genes for LM vs PT
            base = rng.gamma(shape=1.5, scale=2.0, size=(cells_per_bag, n_genes))
            if t == "LM":
                base[:, :12] += 4.0
            elif t == "PT":
                base[:, 12:24] += 3.0
            elif t == "NL":
                base[:, 24:30] += 1.5
            else:
                base[:, 30:36] += 1.5

            if value_scale == "raw_counts":
                mat_np = rng.poisson(lam=np.clip(base, 0.1, 40.0)).astype(np.int32)
                mat_sp = sp.csr_matrix(mat_np)
            else:
                # Exact linear_cp10k summing to 10000 per cell
                row_s = np.maximum(base.sum(axis=1, keepdims=True), 1e-8)
                mat_sp = sp.csr_matrix((base / row_s) * 10000.0, dtype=np.float64)

            bcs = np.asarray([f"{donor}_{t}_c{c}" for c in range(cells_per_bag)], dtype=object)
            bags.append(
                BagExpressionInput(
                    cohort_id=cohort_id,
                    donor_uid=donor,
                    tissue_type=t,
                    lesion_uid=f"{donor}::{t}::L1",
                    library_uid=f"{donor}::{t}::LIB1",
                    lineage="Myeloid",
                    barcodes=bcs,
                    genes=genes_arr.copy(),
                    matrix=mat_sp,
                    value_scale=value_scale,
                    measured_genes=measured,
                    is_eligible=True,
                )
            )
    return bags


def test_mixmil_pos_var_exact_parity_and_zero_var_fallback() -> None:
    """Canonical Test 11:
    (a) Positive-variance parity < 1e-12 against official upstream `mixmil.model.MixMIL.predict()`,
    (b) Finite zero-variance safe fallback returning `z_bag(b) = 0.0` (no NaN/Inf) where upstream fails,
    (c) Multi-lesion Task B common-lesion intersection on multi-lesion patients (`Pt08`/`patient09`-like).
    """
    UpstreamMixMIL = import_official_upstream_mixmil()
    rng = make_numpy_rng("test11_mixmil_exact_parity_v1")

    q_dim = 12
    n_train_bags = 8
    n_test_bags = 5
    cells_fixed = 19

    # Deterministic parameter vectors in float64
    qu_mu = rng.standard_normal(q_dim).astype(np.float64)
    qz_mu = rng.standard_normal(q_dim).astype(np.float64)
    beta_0 = -0.3725

    # Instantiate official upstream MixMIL(Q, K=1, P=1) and set exact double-precision parameters
    upstream = UpstreamMixMIL(Q=q_dim, K=1, P=1, likelihood="binomial", n_trials=1, mean_field=True).double()
    with torch.no_grad():
        upstream.alpha.copy_(torch.tensor([[beta_0]], dtype=torch.float64))
        full_mu = np.concatenate([qu_mu, qz_mu])[None, :]  # shape (P=1, 2*Q)
        upstream.posterior.mu.copy_(torch.from_numpy(full_mu))

    # ------------------------------------------------------------------
    # (a1) Positive-variance parity on fixed-length 3D tensor (pure upstream tensor path!)
    # ------------------------------------------------------------------
    x_train_3d = rng.standard_normal((n_train_bags, cells_fixed, q_dim)).astype(np.float64)
    x_test_3d = rng.standard_normal((n_test_bags, cells_fixed, q_dim)).astype(np.float64)

    # Self-scaled batch prediction on training bags (exact ddof=1 sample std)
    up_train_z = upstream.predict(torch.from_numpy(x_train_3d)).squeeze(-1).numpy()
    local_train = compute_mixmil_bag_random_effect(
        x_train_3d, qu_mu=qu_mu, qz_mu=qz_mu, beta_0=beta_0
    )
    assert local_train.used_zero_var_fallback is False
    assert local_train.sigma_r_tr > 0.0
    max_diff_train = float(np.max(np.abs(local_train.z_bag - up_train_z)))
    assert max_diff_train < 1e-12, f"Upstream MixMIL train batch parity violated: max_abs_diff={max_diff_train}"

    # Held-out test bags scored strictly with training fold scaling (single-library invariant!)
    mu_r_tr, sig_r_tr, mean_u_tr, std_u_tr = compute_upstream_compatible_scaling(
        x_train_3d, qu_mu=qu_mu, qz_mu=qz_mu
    )
    scaling_t = (
        torch.tensor([[mean_u_tr]], dtype=torch.float64),
        torch.tensor([[std_u_tr]], dtype=torch.float64),
    )
    up_test_z = upstream.predict(torch.from_numpy(x_test_3d), scaling=scaling_t).squeeze(-1).numpy()
    local_test = compute_mixmil_bag_random_effect(
        x_test_3d,
        qu_mu=qu_mu,
        qz_mu=qz_mu,
        beta_0=beta_0,
        mu_r_tr=mu_r_tr,
        sigma_r_tr=sig_r_tr,
    )
    assert local_test.used_zero_var_fallback is False
    max_diff_test = float(np.max(np.abs(local_test.z_bag - up_test_z)))
    assert max_diff_test < 1e-12, f"Upstream MixMIL test scaling parity violated: max_abs_diff={max_diff_test}"

    # Verify full logit s_mixmil(b) = beta_0 + z_bag(b)
    assert float(np.max(np.abs(local_test.logits - (beta_0 + up_test_z)))) < 1e-12

    # ------------------------------------------------------------------
    # (a2) Positive-variance parity on variable-length bags (list of tensors)
    # ------------------------------------------------------------------
    var_bags = [
        rng.standard_normal((11 + 7 * i, q_dim)).astype(np.float64)
        for i in range(6)
    ]
    up_var_z = upstream.predict([torch.from_numpy(b) for b in var_bags]).squeeze(-1).numpy()
    local_var = compute_mixmil_bag_random_effect(var_bags, qu_mu=qu_mu, qz_mu=qz_mu, beta_0=beta_0)
    assert float(np.max(np.abs(local_var.z_bag - up_var_z))) < 1e-12

    # ------------------------------------------------------------------
    # (b) Finite zero-variance (sigma_{r,tr} == 0) safe fallback: z_bag == 0.0, zero NaN/Inf
    # ------------------------------------------------------------------
    single_bag = rng.standard_normal((15, q_dim)).astype(np.float64)
    identical_bags = np.stack([single_bag.copy() for _ in range(5)], axis=0)  # all bags produce identical r_b -> sigma == 0!

    # Prove upstream MixMIL divides by zero (produces NaN) when sigma_{r,tr} == 0
    up_zero_var = upstream.predict(torch.from_numpy(identical_bags)).squeeze(-1).numpy()
    assert bool(np.all(np.isnan(up_zero_var))), "Expected upstream MixMIL to yield NaN on finite zero-variance bags"

    # Our wrapper MUST intercept sigma_{r,tr} == 0 cleanly and return z_bag == 0.0 and finite logit == beta_0!
    local_zero_var = compute_mixmil_bag_random_effect(
        identical_bags, qu_mu=qu_mu, qz_mu=qz_mu, beta_0=beta_0
    )
    assert local_zero_var.used_zero_var_fallback is True
    assert local_zero_var.sigma_r_tr == 0.0
    assert np.all(np.isfinite(local_zero_var.z_bag))
    assert np.all(local_zero_var.z_bag == 0.0)
    assert np.allclose(local_zero_var.logits, beta_0, atol=0.0)

    # Also test single-bag training fallback (n_bags == 1 -> ddof=1 undefined -> safe 0.0)
    local_single = compute_mixmil_bag_random_effect(
        [single_bag], qu_mu=qu_mu, qz_mu=qz_mu, beta_0=beta_0
    )
    assert local_single.used_zero_var_fallback is True
    assert local_single.z_bag[0] == 0.0 and local_single.logits[0] == beta_0

    # (b2) P0 #1 regressions: small positive SD (~0.00158114) on 5x64 bags (<1e-12),
    #      3 identical 64-cell bags with r_b=0.1 (where naive float64 std=1.70e-17) -> safe 0.0 on held-out r_b=0.2,
    #      and packed training forward preserving genuine small positive SD (~1e-7)!
    qu_s = np.zeros(q_dim, dtype=np.float64)
    qu_s[0] = 0.5
    qz_s = np.zeros(q_dim, dtype=np.float64)
    qz_s[0] = 1.0
    small_sd_bags = []
    for bi in range(5):
        arr_b = rng.standard_normal((64, q_dim)).astype(np.float64)
        arr_b[:, 0] = 0.100 + 0.001 * bi
        small_sd_bags.append(arr_b)
    up_small = UpstreamMixMIL(Q=q_dim, K=1, P=1, likelihood="binomial", n_trials=1, mean_field=True).double()
    with torch.no_grad():
        up_small.alpha.zero_()
        up_small.posterior.mu.copy_(torch.from_numpy(np.concatenate([qu_s, qz_s])[None, :]))
    up_small_z = up_small.predict(torch.from_numpy(np.stack(small_sd_bags, axis=0))).squeeze(-1).numpy()
    loc_small = compute_mixmil_bag_random_effect(small_sd_bags, qu_mu=qu_s, qz_mu=qz_s)
    assert loc_small.used_zero_var_fallback is False
    assert float(np.max(np.abs(loc_small.z_bag - up_small_z))) < 1e-12

    # P0 #1 Round-3 regressions: common offset=10.0 AND tiny positive SD ~1e-7 MUST both achieve < 1e-12 vs upstream
    # on BOTH calling conventions (3D tensor vs 3D array AND list-of-tensors vs list-of-arrays -> literal 0.000e+00)!
    for base_off, step_sz in ((10.0, 0.001), (0.1, 1e-7)):
        off_bags = []
        for bi in range(5):
            arr_b = rng.standard_normal((64, q_dim)).astype(np.float64)
            arr_b[:, 0] = base_off + step_sz * bi
            off_bags.append(arr_b)
        arr_3d = np.stack(off_bags, axis=0)
        up_3d_z = up_small.predict(torch.from_numpy(arr_3d)).squeeze(-1).numpy()
        loc_3d = compute_mixmil_bag_random_effect(arr_3d, qu_mu=qu_s, qz_mu=qz_s)
        assert loc_3d.used_zero_var_fallback is False
        max_3d_err = float(np.max(np.abs(loc_3d.z_bag - up_3d_z)))
        assert max_3d_err < 1e-12, f"MixMIL 3D parity failed for off={base_off}, step={step_sz}: {max_3d_err}"

        up_ls_z = up_small.predict([torch.from_numpy(b) for b in off_bags]).squeeze(-1).numpy()
        loc_ls = compute_mixmil_bag_random_effect(off_bags, qu_mu=qu_s, qz_mu=qz_s)
        assert loc_ls.used_zero_var_fallback is False
        max_ls_err = float(np.max(np.abs(loc_ls.z_bag - up_ls_z)))
        assert max_ls_err < 1e-12, f"MixMIL list parity failed for off={base_off}, step={step_sz}: {max_ls_err}"

    ident_01 = [np.full((64, q_dim), 0.1, dtype=np.float64) for _ in range(3)]
    mu_01, sig_01, _, _ = compute_upstream_compatible_scaling(ident_01, qu_mu=qu_s, qz_mu=qz_s)
    assert sig_01 == 0.0
    ho_02 = compute_mixmil_bag_random_effect(
        [np.full((64, q_dim), 0.2, dtype=np.float64)],
        qu_mu=qu_s,
        qz_mu=qz_s,
        mu_r_tr=mu_01,
        sigma_r_tr=sig_01,
    )
    assert ho_02.used_zero_var_fallback is True and float(ho_02.z_bag[0]) == 0.0

    mod_pk = DeterministicMixMILModule(in_dim=q_dim, seed_tokens=("tiny_pos_sd",))
    with torch.no_grad():
        mod_pk.q_mu.zero_()
        mod_pk.q_mu[q_dim] = 1.0
        mod_pk.beta_0.zero_()
    x_pk = torch.from_numpy(np.vstack([np.full((4, q_dim), 1e-7 * i, dtype=np.float32) for i in range(4)]))
    pidx_pk = _build_packed_scatter_index([(0, 4), (4, 8), (8, 12), (12, 16)], torch.device("cpu"))
    out_pk = mod_pk.forward_mc_packed(x_pk, pidx_pk, n_samples=1, eps_noise=None).squeeze(-1).detach().numpy()
    assert float(np.max(np.abs(out_pk))) > 0.1, "Packed forward must NOT suppress genuine positive SD ~1e-7"

    # ------------------------------------------------------------------
    # (c) Multi-lesion Task B common-lesion intersection (Pt08 / patient09-like!)
    # ------------------------------------------------------------------
    # Pt08 has 2 PT (PT1, PT2) + 2 LM (LM1, LM2).
    # Method B abstains on Pt08::LM2! Notice Method A scores LM2 very high (+10.0) and LM1 lower (+0.2) than PT (+0.5):
    # - Naive Method A D_T(Pt08) would average (0.2 + 10.0)/2 - 0.5 = +4.6 (WIN!),
    # - Strict common-lesion intersection drops LM2 from BOTH A and B -> A D_T(Pt08) = 0.2 - 0.5 = -0.3 (LOSS)!
    # patient09 has 1 PT + 2 LM; BOTH methods non-abstained on all 3 -> keeps all 3 lesions!
    # Pt_drop has 1 PT + 1 LM where Method B abstains on LM1 -> patient dropped completely from paired comparison!
    preds_a = pd.DataFrame(
        [
            {"donor_uid": "GSE245552::Pt08", "tissue_type": "PT", "lesion_uid": "Pt08::PT1", "is_abstained": False, "s_bar": 0.4},
            {"donor_uid": "GSE245552::Pt08", "tissue_type": "PT", "lesion_uid": "Pt08::PT2", "is_abstained": False, "s_bar": 0.6},
            {"donor_uid": "GSE245552::Pt08", "tissue_type": "LM", "lesion_uid": "Pt08::LM1", "is_abstained": False, "s_bar": 0.2},
            {"donor_uid": "GSE245552::Pt08", "tissue_type": "LM", "lesion_uid": "Pt08::LM2", "is_abstained": False, "s_bar": 10.0},
            {"donor_uid": "GSE164522::patient09", "tissue_type": "PT", "lesion_uid": "p09::PT1", "is_abstained": False, "s_bar": -1.0},
            {"donor_uid": "GSE164522::patient09", "tissue_type": "LM", "lesion_uid": "p09::LM1", "is_abstained": False, "s_bar": 1.0},
            {"donor_uid": "GSE164522::patient09", "tissue_type": "LM", "lesion_uid": "p09::LM2", "is_abstained": False, "s_bar": 2.0},
            {"donor_uid": "GSE245552::Pt_drop", "tissue_type": "PT", "lesion_uid": "Pt_drop::PT1", "is_abstained": False, "s_bar": 0.0},
            {"donor_uid": "GSE245552::Pt_drop", "tissue_type": "LM", "lesion_uid": "Pt_drop::LM1", "is_abstained": False, "s_bar": 3.0},
            # Normal tissues must be ignored by Task B tumor paired rule
            {"donor_uid": "GSE164522::patient09", "tissue_type": "NL", "lesion_uid": "p09::NL1", "is_abstained": False, "s_bar": 5.0},
        ]
    )
    preds_b = pd.DataFrame(
        [
            {"donor_uid": "GSE245552::Pt08", "tissue_type": "PT", "lesion_uid": "Pt08::PT1", "is_abstained": False, "s_bar": 0.1},
            {"donor_uid": "GSE245552::Pt08", "tissue_type": "PT", "lesion_uid": "Pt08::PT2", "is_abstained": False, "s_bar": 0.3},
            {"donor_uid": "GSE245552::Pt08", "tissue_type": "LM", "lesion_uid": "Pt08::LM1", "is_abstained": False, "s_bar": 0.8},
            {"donor_uid": "GSE245552::Pt08", "tissue_type": "LM", "lesion_uid": "Pt08::LM2", "is_abstained": True, "s_bar": float("nan")},
            {"donor_uid": "GSE164522::patient09", "tissue_type": "PT", "lesion_uid": "p09::PT1", "is_abstained": False, "s_bar": -0.5},
            {"donor_uid": "GSE164522::patient09", "tissue_type": "LM", "lesion_uid": "p09::LM1", "is_abstained": False, "s_bar": 0.5},
            {"donor_uid": "GSE164522::patient09", "tissue_type": "LM", "lesion_uid": "p09::LM2", "is_abstained": False, "s_bar": 1.5},
            {"donor_uid": "GSE245552::Pt_drop", "tissue_type": "PT", "lesion_uid": "Pt_drop::PT1", "is_abstained": False, "s_bar": 0.0},
            {"donor_uid": "GSE245552::Pt_drop", "tissue_type": "LM", "lesion_uid": "Pt_drop::LM1", "is_abstained": True, "s_bar": float("nan")},
        ]
    )

    tb = evaluate_paired_task_b_common_lesions(preds_a, preds_b)
    assert tb.n_common_donors == 2
    assert tb.n_common_pt_lesions == 3  # Pt08 (PT1, PT2) + p09 (PT1)
    assert tb.n_common_lm_lesions == 3  # Pt08 (LM1 ONLY!) + p09 (LM1, LM2)

    by_d = {r["donor_uid"]: r for r in tb.per_donor_records}
    assert set(by_d.keys()) == {"GSE245552::Pt08", "GSE164522::patient09"}

    pt08 = by_d["GSE245552::Pt08"]
    assert pt08["common_pt_lesions"] == ["Pt08::PT1", "Pt08::PT2"]
    assert pt08["common_lm_lesions"] == ["Pt08::LM1"]
    assert pt08["s_bar_PT_a"] == pytest.approx(0.5)
    assert pt08["s_bar_LM_a"] == pytest.approx(0.2)
    assert pt08["D_T_a"] == pytest.approx(-0.3)
    assert pt08["outcome_a"] == "loss"
    assert pt08["s_bar_PT_b"] == pytest.approx(0.2)
    assert pt08["s_bar_LM_b"] == pytest.approx(0.8)
    assert pt08["D_T_b"] == pytest.approx(0.6)
    assert pt08["outcome_b"] == "win"

    p09 = by_d["GSE164522::patient09"]
    assert p09["common_lm_lesions"] == ["p09::LM1", "p09::LM2"]
    assert p09["D_T_a"] == pytest.approx(2.5)
    assert p09["D_T_b"] == pytest.approx(1.5)

    assert tb.method_a_wins == 1 and tb.method_a_losses == 1 and tb.method_a_ties == 0
    assert tb.method_b_wins == 2 and tb.method_b_losses == 0 and tb.method_b_ties == 0
    assert tb.method_a_half_win_concordance == pytest.approx(0.5)
    assert tb.method_b_half_win_concordance == pytest.approx(1.0)
    assert tb.delta_half_win_concordance_a_minus_b == pytest.approx(-0.5)


def test_scmild_two_table_routing_and_continuous_adapter_guard(repo_root: Path) -> None:
    """Verify Table T1 (`AENB-scMILD` ONLY) vs Table T2 (`Continuous-scMILD-Adapter` ONLY), subpop stability, and global RNG isolation."""
    # Direct routing guard checks (including mandatory protocol & strict LOCO exclusion!)
    assert enforce_scmild_table_routing(
        protocol="Dev245_5Fold", model_name=SCMILD_RAW_COUNT_MODEL, value_scales=["raw_counts"]
    ) == SCMILD_RAW_COUNT_MODEL
    assert enforce_scmild_table_routing(
        protocol="JointDev_5Fold", model_name=SCMILD_CONTINUOUS_MODEL, value_scales=["raw_counts", "linear_cp10k"]
    ) == SCMILD_CONTINUOUS_MODEL

    # MUST reject protocol=None, LOCO, continuous data for AENB, and Dev245 for Continuous-Adapter!
    for bad_proto, bad_model, bad_scales in (
        (None, SCMILD_RAW_COUNT_MODEL, ["raw_counts"]),
        (None, SCMILD_CONTINUOUS_MODEL, ["linear_cp10k"]),
        ("JointDev_5Fold", SCMILD_RAW_COUNT_MODEL, ["linear_cp10k"]),
        ("JointDev_5Fold", SCMILD_RAW_COUNT_MODEL, ["raw_counts"]),
        ("LOCO_245_to_164", SCMILD_RAW_COUNT_MODEL, ["raw_counts"]),
        ("LOCO_245_to_164", SCMILD_CONTINUOUS_MODEL, ["raw_counts", "linear_cp10k"]),
        ("LOCO_164_to_245", SCMILD_CONTINUOUS_MODEL, ["raw_counts", "linear_cp10k"]),
        ("Dev245_5Fold", SCMILD_CONTINUOUS_MODEL, ["raw_counts"]),
    ):
        with pytest.raises(ValueError):
            enforce_scmild_table_routing(protocol=bad_proto, model_name=bad_model, value_scales=bad_scales)

    # Global CPU RNG state MUST NOT advance on HierarchicalMILNet or ScMILDNet constructors!
    rng_before = torch.get_rng_state().clone()
    _ = HierarchicalMILNet(in_dim=16, n_clusters=4, variant="HA", seed_tokens=("rng_chk",))
    _ = HierarchicalMILNet(in_dim=16, n_clusters=4, variant="CTA", seed_tokens=("rng_chk",))
    _ = ScMILDNet(n_genes=32, is_zinb=True, seed_tokens=("rng_chk",))
    _ = ScMILDNet(n_genes=32, is_zinb=False, seed_tokens=("rng_chk",))
    assert torch.equal(rng_before, torch.get_rng_state()), "Constructor mutated global CPU Torch RNG state!"

    # End-to-end smoke fit on synthetic raw_counts (T1) vs linear_cp10k (T2) with frozen Kleene subpop stability
    subpop_cfg = load_frozen_subpop_config(repo_root, stage="M4_TIER2")
    raw_bags = _make_synthetic_dev_bags(n_donors=10, cells_per_bag=24, n_genes=60, value_scale="raw_counts")
    cont_bags = _make_synthetic_dev_bags(n_donors=10, cells_per_bag=24, n_genes=60, value_scale="linear_cp10k")

    with pytest.raises(ValueError, match="AENB-scMILD"):
        fit_scmild_predictor(cont_bags, model_name=SCMILD_RAW_COUNT_MODEL, protocol="JointDev_5Fold")

    rng_before_fit = torch.get_rng_state().clone()
    pred_t1 = fit_scmild_predictor(
        raw_bags[:24],
        model_name=SCMILD_RAW_COUNT_MODEL,
        protocol="Dev245_5Fold",
        n_hvg=40,
        ae_epochs=2,
        mil_steps=6,
        joint_steps=6,
        subpop_cfg=subpop_cfg,
    )
    assert torch.equal(rng_before_fit, torch.get_rng_state()), "fit_scmild_predictor mutated global CPU RNG!"
    assert pred_t1.is_evaluable and pred_t1.model_name == SCMILD_RAW_COUNT_MODEL
    res_t1 = pred_t1.predict_bag(raw_bags[24])
    assert not res_t1.is_abstained and np.isfinite(res_t1.s_bar) and 0.0 <= res_t1.p_T <= 1.0
    assert len(pred_t1.last_attr_stability_records) == 1
    stab0 = pred_t1.last_attr_stability_records[0]
    assert "subpop_measurable_count" in stab0 and "top_enriched_subpop_consensus" in stab0

    pred_t2 = fit_scmild_predictor(
        cont_bags[:24],
        model_name=SCMILD_CONTINUOUS_MODEL,
        protocol="JointDev_5Fold",
        n_hvg=40,
        ae_epochs=2,
        mil_steps=6,
        joint_steps=6,
        subpop_cfg=subpop_cfg,
    )
    assert pred_t2.is_evaluable and pred_t2.model_name == SCMILD_CONTINUOUS_MODEL
    assert pred_t2.model_name != SCMILD_RAW_COUNT_MODEL
    res_t2 = pred_t2.predict_bag(cont_bags[24])
    assert not res_t2.is_abstained and np.isfinite(res_t2.s_bar) and 0.0 <= res_t2.p_T <= 1.0


def test_predict_cli_all_four_formats_smoke(repo_root: Path, tmp_path: Path) -> None:
    """Verify `crlm-v2 predict` natively reads 10x MTX, 10x H5, pooled CSV.gz+meta, and backed H5AD."""
    # Build a small synthetic gene universe containing Myeloid markers + gate axis genes so M2 gate passes
    gate_genes = [
        line.strip()
        for line in (repo_root / "configs" / "gate_axis_g_gate.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    mye_markers = ["LYZ", "CSF1R", "C1QA", "C1QB", "AIF1", "HLA-DRA", "CD68", "FCER1A"]
    extra_genes = [g for g in gate_genes[:180] if g not in mye_markers]
    genes = sorted(set(mye_markers + extra_genes))
    n_genes = len(genes)
    mye_idx = [genes.index(g) for g in mye_markers]

    rng = make_numpy_rng("test11_predict_cli_v1")

    def _make_myeloid_count_matrix(n_cells: int, is_lm: bool) -> np.ndarray:
        mat = rng.poisson(lam=1.0, size=(n_cells, n_genes)).astype(np.int32)
        for j in mye_idx:
            mat[:, j] = rng.poisson(lam=35.0, size=n_cells).astype(np.int32) + 10
        if is_lm:
            mat[:, :10] += rng.poisson(lam=12.0, size=(n_cells, 10)).astype(np.int32)
        return mat

    # Fit and save a frozen PCA-32 PairedBgMIL predictor bundle on synthetic Myeloid bags
    train_bags: List[BagExpressionInput] = []
    for d_i in range(6):
        donor = f"CLI_TR::D{d_i}"
        for t in ("PT", "LM"):
            m = _make_myeloid_count_matrix(28, is_lm=(t == "LM"))
            train_bags.append(
                BagExpressionInput(
                    cohort_id="CLI_TR",
                    donor_uid=donor,
                    tissue_type=t,
                    lesion_uid=f"{donor}::{t}::L1",
                    library_uid=f"{donor}::{t}::LIB1",
                    lineage="Myeloid",
                    barcodes=np.asarray([f"{donor}_{t}_{c}" for c in range(28)], dtype=object),
                    genes=np.asarray(genes, dtype=object),
                    matrix=sp.csr_matrix(m),
                    value_scale="raw_counts",
                    measured_genes=frozenset(genes),
                    is_eligible=True,
                )
            )

    predictor = fit(
        train_bags,
        model_name="PairedBgMIL",
        representation="PCA-32",
        gamma_grid=[HyperparamGamma(0.25, 0.25, 0.25, 0.0, 1e-3)],
        n_hvg=64,
        n_components=8,
        n_steps=10,
    )
    assert predictor.is_evaluable
    bundle_dir = tmp_path / "frozen_myeloid_bundle"
    save_predictor_bundle(predictor, bundle_dir, lineage="Myeloid", stage="M4_TIER2", repo_root=repo_root)
    reloaded, _ = load_predictor_bundle(bundle_dir, stage="M4_TIER2", repo_root=repo_root)
    assert reloaded.predictor_sha256() == predictor.predictor_sha256()

    # Construct 4 physical test files (10x MTX, 10x H5, pooled CSV.gz + meta, backed H5AD)
    n_test_cells = 60
    mat_lm = _make_myeloid_count_matrix(n_test_cells, is_lm=True)
    bcs = [f"TESTBC_{i:04d}-1" for i in range(n_test_cells)]

    # Format 1: 10x MTX directory
    mtx_dir = tmp_path / "fmt_10x_mtx"
    mtx_dir.mkdir()
    with gzip.open(mtx_dir / "barcodes.tsv.gz", "wt", encoding="utf-8") as fh:
        fh.write("\n".join(bcs) + "\n")
    with gzip.open(mtx_dir / "features.tsv.gz", "wt", encoding="utf-8") as fh:
        for i, g in enumerate(genes):
            fh.write(f"ENSG{i:011d}\t{g}\tGene Expression\n")
    with gzip.open(mtx_dir / "matrix.mtx.gz", "wb") as fh:
        sio.mmwrite(fh, sp.coo_matrix(mat_lm.T))

    # Format 2: 10x H5 (CellRanger v3)
    h5_path = tmp_path / "fmt_10x.h5"
    mat_csc = sp.csc_matrix(mat_lm.T)
    with h5py.File(h5_path, "w") as f:
        grp = f.create_group("matrix")
        grp.create_dataset("data", data=mat_csc.data)
        grp.create_dataset("indices", data=mat_csc.indices)
        grp.create_dataset("indptr", data=mat_csc.indptr)
        grp.create_dataset("shape", data=np.asarray(mat_csc.shape, dtype=np.int64))
        grp.create_dataset("barcodes", data=np.asarray([b.encode("utf-8") for b in bcs]))
        fgrp = grp.create_group("features")
        fgrp.create_dataset("id", data=np.asarray([f"ENSG{i:011d}".encode("utf-8") for i in range(n_genes)]))
        fgrp.create_dataset("name", data=np.asarray([g.encode("utf-8") for g in genes]))
        fgrp.create_dataset("feature_type", data=np.asarray([b"Gene Expression"] * n_genes))

    # Format 3: Pooled CSV.gz (continuous log1p_cp10k) + metadata CSV
    csv_path = tmp_path / "fmt_pooled.csv.gz"
    meta_path = tmp_path / "fmt_pooled_meta.csv"
    lin_cp10k = (mat_lm.astype(np.float64) / np.maximum(mat_lm.sum(axis=1, keepdims=True), 1.0)) * 10000.0
    log_cp10k = np.log1p(lin_cp10k)
    df_expr = pd.DataFrame(log_cp10k.T, index=genes, columns=bcs)
    df_expr.to_csv(csv_path, compression="gzip")
    pd.DataFrame(
        {
            "barcode": bcs,
            "cohort_id": "POOL_TEST",
            "donor_uid": "POOL_TEST::P1",
            "tissue_type": "LM",
            "lesion_uid": "POOL_TEST::P1::LM::L1",
            "library_uid": "POOL_TEST::P1::LIB1",
        }
    ).to_csv(meta_path, index=False)

    # Format 4: Backed H5AD
    h5ad_path = tmp_path / "fmt_backed.h5ad"
    obs_df = pd.DataFrame(
        {
            "donor_uid": ["H5AD_TEST::P1"] * n_test_cells,
            "tissue_type": ["LM"] * n_test_cells,
            "library_uid": ["H5AD_TEST::P1::LIB1"] * n_test_cells,
            "lesion_uid": ["H5AD_TEST::P1::LM::L1"] * n_test_cells,
        },
        index=pd.Index(bcs, name="barcode"),
    )
    var_df = pd.DataFrame({"gene_symbol": genes}, index=pd.Index(genes))
    ad.AnnData(X=sp.csr_matrix(mat_lm), obs=obs_df, var=var_df).write_h5ad(h5ad_path)

    # Invoke `crlm-v2 predict` via the unified CLI entrypoint for ALL 4 formats!
    # 1. Verify frozen CLI rejects unapproved non-canonical overrides!
    with pytest.raises(ValueError, match="allow-non-canonical-overrides"):
        crlm_cli_main(
            [
                "predict",
                "--input", str(mtx_dir),
                "--format", "10x_mtx",
                "--tissue-type", "LM",
                "--model-bundle", str(bundle_dir),
                "--output-dir", str(tmp_path / "should_fail"),
                "--repo-root", str(repo_root),
                "--skip-hgnc-alignment",
            ]
        )

    common_flags = [
        "--model-bundle", str(bundle_dir),
        "--repo-root", str(repo_root),
        "--allow-non-canonical-overrides",
        "--no-scrublet",
        "--min-gate-axis-coverage", "0.001",
        "--min-genes-nuclear", "10",
        "--min-pure-bag-cells", "20",
        "--skip-hgnc-alignment",
    ]
    cases = [
        ("10x_mtx", ["--input", str(mtx_dir), "--format", "10x_mtx", "--tissue-type", "LM"]),
        ("10x_h5", ["--input", str(h5_path), "--format", "10x_h5", "--tissue-type", "LM"]),
        (
            "pooled_csv",
            [
                "--input", str(csv_path),
                "--format", "pooled_csv",
                "--metadata", str(meta_path),
                "--value-scale", "log1p_cp10k",
                "--has-raw-library-features",
            ],
        ),
        (
            "h5ad",
            [
                "--input", str(h5ad_path),
                "--format", "h5ad",
                "--value-scale", "raw_counts",
                "--gene-symbol-col", "gene_symbol",
            ],
        ),
    ]

    scores_by_fmt = {}
    for label, extra in cases:
        out_sub = tmp_path / f"pred_out_{label}"
        rc = crlm_cli_main(["predict", *extra, "--output-dir", str(out_sub), *common_flags])
        assert rc == 0, f"crlm-v2 predict failed for format={label}"
        payload = json.loads((out_sub / "predictions_summary.json").read_text(encoding="utf-8"))
        assert payload["canonical_preprocessing"] is False
        assert payload["preprocessing_mode"] == "NON_CANONICAL_OVERRIDE"
        assert payload["n_bags_predicted"] == 1
        rec = payload["predictions"][0]
        assert rec["is_abstained"] is False
        assert rec["s_bar"] is not None and 0.0 <= rec["p_T"] <= 1.0
        assert rec["call_at_0"] in {"CRLM-like", "Primary-like"}
        assert rec["call_at_sens75"] in {"CRLM-like", "Primary-like"}
        assert rec["gene_attribution_method"] == "exact_linear_operator_pca"
        if label == "h5ad":
            # Default .h5ad MUST use conservative non-zero mask (never assume union .var is measured!)
            assert rec["mask_mode"] == MASK_MODE_CONSERVATIVE_NONZERO

        # Check exact additive cell contributions & exact gene attributions exported on disk
        cells_df = pd.read_parquet(out_sub / "cell_contributions.parquet")
        genes_df = pd.read_csv(out_sub / "gene_attributions.csv")
        assert len(cells_df) >= 20 and len(genes_df) >= 64
        beta0 = float(rec["mean_beta0"])
        assert abs(float(cells_df["cell_contribution_phi"].sum()) - (float(rec["s_bar"]) - beta0)) < 1e-4
        assert abs(float(genes_df["gene_attribution"].sum()) - (float(rec["s_bar"]) - beta0)) < 1e-4
        scores_by_fmt[label] = float(rec["s_bar"])

    # 10x_mtx, 10x_h5, pooled_csv (same cells renormalized), and h5ad MUST agree tightly!
    assert abs(scores_by_fmt["10x_mtx"] - scores_by_fmt["10x_h5"]) < 1e-6
    assert abs(scores_by_fmt["10x_mtx"] - scores_by_fmt["h5ad"]) < 1e-6
    assert abs(scores_by_fmt["10x_mtx"] - scores_by_fmt["pooled_csv"]) < 1e-4

    # 2. Canonical-defaults (ZERO overrides: HGNC alignment ON, Scrublet ON, G_gate>=0.80, >=250 genes, >=50 pure cells)
    #    + verify default .h5ad conservative mask excludes union-padded all-zero genes!
    n_canon_gate = int(0.84 * len(gate_genes)) + 50
    canon_genes = sorted(set(mye_markers + gate_genes[:n_canon_gate]))
    n_cg = len(canon_genes)
    n_cc = 60
    # Sparse construction: each gene detected in at least 1 cell -> >=252 nuclear genes/cell AND 84% G_gate coverage!
    rows_c: List[int] = []
    cols_c: List[int] = []
    vals_c: List[int] = []
    for g_i in range(n_cg):
        rows_c.append(g_i % n_cc)
        cols_c.append(g_i)
        vals_c.append(2)
    mye_c_idx = [canon_genes.index(g) for g in mye_markers]
    for ci in range(n_cc):
        for gi in mye_c_idx:
            rows_c.append(ci)
            cols_c.append(gi)
            vals_c.append(40)
    canon_mat = sp.csr_matrix((vals_c, (rows_c, cols_c)), shape=(n_cc, n_cg), dtype=np.int32)
    canon_mat.sum_duplicates()

    # Add an extra all-zero union-padded gene to H5AD to verify default conservative masking!
    canon_set = set(canon_genes)
    extra_zero_gene = next(g for g in gate_genes if g not in canon_set)
    pad_genes = [*canon_genes, extra_zero_gene]  # canonical HGNC & in G_gate, all-zero in this library
    pad_mat = sp.hstack([canon_mat, sp.csr_matrix((n_cc, 1), dtype=np.int32)], format="csr")
    canon_h5ad = tmp_path / "canon_backed.h5ad"
    cbcs = [f"CANONBC_{i:04d}-1" for i in range(n_cc)]
    ad.AnnData(
        X=pad_mat,
        obs=pd.DataFrame(
            {
                "donor_uid": ["CANON::P1"] * n_cc,
                "tissue_type": ["LM"] * n_cc,
                "library_uid": ["CANON::P1::LIB1"] * n_cc,
                "lesion_uid": ["CANON::P1::LM::L1"] * n_cc,
            },
            index=pd.Index(cbcs, name="barcode"),
        ),
        var=pd.DataFrame({"gene_symbol": pad_genes}, index=pd.Index(pad_genes)),
    ).write_h5ad(canon_h5ad)

    out_canon = tmp_path / "pred_out_canon_h5ad"
    rc_canon = crlm_cli_main(
        [
            "predict",
            "--input", str(canon_h5ad),
            "--format", "h5ad",
            "--value-scale", "raw_counts",
            "--gene-symbol-col", "gene_symbol",
            "--model-bundle", str(bundle_dir),
            "--output-dir", str(out_canon),
            "--repo-root", str(repo_root),
        ]
    )
    assert rc_canon == 0
    canon_payload = json.loads((out_canon / "predictions_summary.json").read_text(encoding="utf-8"))
    assert canon_payload["canonical_preprocessing"] is True
    assert canon_payload["preprocessing_mode"] == "CANONICAL"
    assert canon_payload["non_canonical_overrides"] == []
    assert canon_payload["n_bags_predicted"] == 1
    assert canon_payload["predictions"][0]["mask_mode"] == MASK_MODE_CONSERVATIVE_NONZERO
    assert canon_payload["predictions"][0]["n_pure_cells"] >= 50


def test_tier2_baselines_inner_fold_isolation_and_ast_hygiene(repo_root: Path) -> None:
    """Smoke-verify all Tier-2 baseline wrappers (Classical, MixMIL, HA/CTA, scPanel, Shortcut Controls) & 0 AST violations."""
    bags = _make_synthetic_dev_bags(n_donors=10, cells_per_bag=24, n_genes=60, value_scale="raw_counts")
    tr_bags = bags[:18]
    te_bags = bags[18:]

    # 1. Classical ML (all 4 models, derive_seed32)
    for mname in CLASSICAL_MODEL_NAMES:
        pred = fit_classical_predictor(tr_bags, model_name=mname, representation="PCA-32", n_hvg=40, n_components=8)
        assert pred.is_evaluable
        res = pred.predict_bags(te_bags)
        assert all((not r.is_abstained) and np.isfinite(r.s_bar) and (0.0 <= r.p_T <= 1.0) for r in res)

    # 2. MixMIL end-to-end training & inference
    pred_mm = fit_mixmil_predictor(
        tr_bags, representation="PCA-32", kl_grid=(0.1,), n_hvg=40, n_components=8, n_steps=15, n_mc_samples=4
    )
    assert pred_mm.is_evaluable
    res_mm = pred_mm.predict_bags(te_bags)
    assert all((not r.is_abstained) and np.isfinite(r.s_bar) for r in res_mm)

    # 3. Hierarchical MIL CTA & HA
    for mname in ("HierarchicalMIL-CTA", "HierarchicalMIL-HA"):
        pred_h = fit_hacta_predictor(
            tr_bags, model_name=mname, representation="PCA-32", n_clusters=4, l2_grid=(1e-3,), n_hvg=40, n_components=8, n_steps=15
        )
        assert pred_h.is_evaluable
        res_h = pred_h.predict_bags(te_bags)
        assert all((not r.is_abstained) and np.isfinite(r.s_bar) for r in res_h)

    # 4. scPanel 100% inner-fold isolated + Jaccard stability ledger
    pred_sp = fit_scpanel_predictor(
        tr_bags, n_screen=30, k_candidates=(5, 10, 15), max_cells_per_bag_train=20
    )
    assert pred_sp.is_evaluable
    assert pred_sp.panel_stability["n_panels"] == 5
    assert 0.0 <= pred_sp.panel_stability["mean_jaccard"] <= 1.0
    res_sp = pred_sp.predict_bags(te_bags)
    assert all((not r.is_abstained) and np.isfinite(r.s_bar) for r in res_sp)

    # 5. All 3 Shortcut Negative Controls + feature purity + 3-valued unmeasured sibling check!
    for cname in SHORTCUT_CONTROL_NAMES:
        pred_sc = fit_shortcut_control(tr_bags, control_name=cname, c_grid=(0.1, 1.0))
        assert pred_sc.is_evaluable
        if cname == "MissingMask-Only":
            assert pred_sc.all_constant_mask_fallback is True
        res_sc = pred_sc.predict_bags(te_bags)
        assert all((not r.is_abstained) and np.isfinite(r.s_bar) for r in res_sc)

    subpop_cfg = load_frozen_subpop_config(repo_root, stage="M4_TIER2")
    # Build a Myeloid bag where cDC_Core markers are unmeasured -> competitive margin MUST be UNKNOWN (all ambiguous!)
    mye_partial_genes = ["C1QA", "C1QB", "APOE", "CD68", "MARCO", "S100A8", "S100A9", "FCN1", "VCAN"]
    mye_partial_bag = BagExpressionInput(
        cohort_id="SYNTH",
        donor_uid="SYNTH::D0",
        tissue_type="LM",
        lesion_uid="SYNTH::D0::LM::L1",
        library_uid="SYNTH::D0::LM::LIB1",
        lineage="Myeloid",
        barcodes=np.asarray([f"C{i}" for i in range(10)], dtype=object),
        genes=np.asarray(mye_partial_genes, dtype=object),
        matrix=sp.csr_matrix(np.full((10, len(mye_partial_genes)), 50, dtype=np.int32)),
        value_scale="raw_counts",
        measured_genes=frozenset(mye_partial_genes),
        is_eligible=True,
    )
    assigned_p, meas_p, _ = assign_three_valued_subpop_labels(mye_partial_bag, subpop_cfg)
    assert all(lbl == "subpop_ambiguous" for lbl in assigned_p)
    assert all(v is False for v in meas_p.values())

    _, _, comp_names, tech_names, _ = build_shortcut_feature_tables_from_m1_m2(
        repo_root, [mye_partial_bag], stage="M4_TIER2"
    )
    assert not any("subpop_meas_" in n for n in comp_names), f"Unexpected mask indicator in Composition-Only: {comp_names}"
    assert not any("stress" in n.lower() for n in tech_names), f"Unexpected stress expression in Technical-Only: {tech_names}"

    # 6. Zero determinism or anti-leakage AST violations across entire src/crlm_v2 & scripts/
    code_roots = [repo_root / "src" / "crlm_v2", repo_root / "scripts"]
    assert scan_source_tree_for_determinism_violations(code_roots) == []
    assert scan_codebase_for_leakage_violations(code_roots) == []


def test_tier2_sandbox_guard_and_parity_harness(repo_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify M4 Tier-2 orchestrator rejects unsandboxed execution, cloud boundary confinement, & real-GPU parity guard."""
    import sys

    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from crlm_v2.infra.sandbox_runner import SandboxIsolationError
    from scripts.m4_tier2_colab_worker import (
        merge_parity_reports,
        run_gpu_baselines_shard,
        run_parity_probe_gpu,
        run_parity_ref_cpu,
    )
    from scripts.m4_tier2_full_baselines import (
        _confine_manifest_file,
        _validate_parity_report_and_extract_sessions,
        assemble_and_register_tier2,
        package_dev_only_colab_bundle,
        run_local_cpu_baselines,
    )

    # 1. Hard startup sandbox guard must fire BEFORE any file I/O when sandbox env is absent
    monkeypatch.delenv("CRLM_SANDBOX_ACTIVE", raising=False)
    monkeypatch.delenv("CRLM_SANDBOX_STAGE", raising=False)
    for fn in (package_dev_only_colab_bundle, run_local_cpu_baselines, assemble_and_register_tier2):
        with pytest.raises(SandboxIsolationError):
            fn(repo_root)

    # 2. Manifest path confinement blocks traversal (`..`)
    with pytest.raises(RuntimeError, match="MANIFEST PATH ESCAPE"):
        _confine_manifest_file(tmp_path, "../escape.json", repo_root=repo_root)

    # 3. Cloud worker enforces /content/crlm_v2 confinement BEFORE creating out_dir when allow_local_test_paths=False
    bad_out = tmp_path / "must_not_be_created"
    with pytest.raises(RuntimeError, match="CLOUD BOUNDARY ABORT"):
        run_gpu_baselines_shard(tmp_path, bad_out, allow_local_test_paths=False)
    assert not bad_out.exists(), "Worker created output_dir before checking cloud path boundary!"

    # 4. Synthetic FP32 parity harness (ref -> probe -> multi-session merge) on CPU with physical bundle & payload binding
    import hashlib
    import tarfile

    work_sub = tmp_path / "colab_sim_root"
    work_sub.mkdir(parents=True, exist_ok=True)
    dummy_f = work_sub / "dummy_cfg.txt"
    dummy_f.write_text("dev_only_payload\n", encoding="utf-8")
    dummy_sha = hashlib.sha256(dummy_f.read_bytes()).hexdigest()
    payload_man_p = work_sub / "artifacts" / "m4" / "tier2" / "colab_bundle_payload_manifest.json"
    payload_man_p.parent.mkdir(parents=True, exist_ok=True)
    payload_man_p.write_text(
        json.dumps(
            {
                "schema_version": "2.7.0",
                "dev_cohorts_verified_only": ["GSE164522", "GSE245552"],
                "n_files": 1,
                "files": [{"path": "dummy_cfg.txt", "size_bytes": dummy_f.stat().st_size, "sha256": dummy_sha}],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    payload_sha = hashlib.sha256(payload_man_p.read_bytes()).hexdigest()
    bundle_tar_p = work_sub / "m4_tier2_dev_bundle.tar"
    with tarfile.open(bundle_tar_p, "w") as tf:
        tf.add(dummy_f, arcname="dummy_cfg.txt")
        tf.add(payload_man_p, arcname="artifacts/m4/tier2/colab_bundle_payload_manifest.json")
    bundle_sha = hashlib.sha256(bundle_tar_p.read_bytes()).hexdigest()

    # Archive-to-extraction mismatch (extracted tree A beside archive B with B's own valid hash) MUST be rejected!
    other_man = work_sub / "other_manifest.json"
    other_man.write_text('{"files": []}\n', encoding="utf-8")
    mismatch_tar_p = work_sub / "mismatch_bundle_b.tar"
    with tarfile.open(mismatch_tar_p, "w") as tf:
        tf.add(dummy_f, arcname="dummy_cfg.txt")
        tf.add(other_man, arcname="artifacts/m4/tier2/colab_bundle_payload_manifest.json")
    mismatch_sha = hashlib.sha256(mismatch_tar_p.read_bytes()).hexdigest()

    ref_npz = work_sub / "parity_ref_cpu.npz"
    rep1_p = work_sub / "parity_s1.json"
    rep2_p = work_sub / "parity_s2.json"
    merged_p = work_sub / "colab_gpu_parity_report.json"

    ref_sum = run_parity_ref_cpu(ref_npz, repo_root=work_sub)
    ref_sha = ref_sum["output_npz_sha256"]
    assert ref_npz.is_file() and len(ref_sum["keys"]) >= 9

    with pytest.raises(RuntimeError, match="ARCHIVE-TO-EXTRACTION MISMATCH"):
        run_parity_probe_gpu(
            ref_npz,
            rep1_p,
            work_root=work_sub,
            bundle_tar=mismatch_tar_p,
            expected_bundle_sha256=mismatch_sha,
            session_name="sim-g4-1",
            device_str="cpu",
            allow_local_test_paths=True,
        )

    # Forbidden output directory under clean work_root MUST be rejected BEFORE mkdir() or reading inputs!
    from crlm_v2.infra.firewall import FirewallViolationError

    forb_out = work_sub / "data" / "raw" / "vault_external" / "bad_rep.json"
    with pytest.raises(FirewallViolationError):
        run_parity_probe_gpu(
            ref_npz, forb_out, work_root=work_sub, bundle_tar=bundle_tar_p, session_name="sim-g4-1", device_str="cpu", allow_local_test_paths=True
        )
    assert not forb_out.parent.exists(), "Parity probe created forbidden vault_external directory before firewall check!"

    # Without allow_local_test_paths, probe rejects paths outside /content/crlm_v2
    with pytest.raises(RuntimeError, match="CLOUD BOUNDARY ABORT"):
        run_parity_probe_gpu(
            ref_npz, rep1_p, work_root=work_sub, session_name="sim-g4-1", device_str="cpu", allow_local_test_paths=False
        )

    # Probe MUST reject a work_root containing `.git` even with allow_local_test_paths=True!
    git_dir = work_sub / ".git"
    git_dir.mkdir()
    try:
        with pytest.raises(RuntimeError, match="ANTI-LEAKAGE ABORT"):
            run_parity_probe_gpu(
                ref_npz, rep1_p, work_root=work_sub, session_name="sim-g4-1", device_str="cpu", allow_local_test_paths=True
            )
    finally:
        git_dir.rmdir()

    # Probe MUST reject partial parity NPZ containing only `mixmil_eval`!
    partial_npz = work_sub / "partial_ref.npz"
    np.savez(partial_npz, mixmil_eval=np.zeros(6, dtype=np.float32))
    with pytest.raises(RuntimeError, match="PARITY REFERENCE KEY MISMATCH"):
        run_parity_probe_gpu(
            partial_npz, rep1_p, work_root=work_sub, session_name="sim-g4-1", device_str="cpu", allow_local_test_paths=True
        )

    r1 = run_parity_probe_gpu(
        ref_npz,
        rep1_p,
        work_root=work_sub,
        bundle_tar=bundle_tar_p,
        session_name="sim-g4-1",
        device_str="cpu",
        allow_local_test_paths=True,
    )
    r2 = run_parity_probe_gpu(
        ref_npz,
        rep2_p,
        work_root=work_sub,
        bundle_tar=bundle_tar_p,
        session_name="sim-g4-2",
        device_str="cpu",
        allow_local_test_paths=True,
    )
    assert r1["overall_pass"] is True and r1["max_cpu_vs_gpu_abs_diff"] < 1e-5
    assert r1["bundle_sha256"] == bundle_sha
    assert r1["payload_manifest_sha256"] == payload_sha
    assert r1["reference_cpu_npz_sha256"] == ref_sha
    assert r1["eval_dropout_disabled_exact"] is True
    assert r1["inference_contract"]["fp32_config"]["cuda_matmul_allow_tf32"] is False
    assert r1["inference_contract"]["fp32_config"]["cudnn_allow_tf32"] is False

    # Merge MUST enforce work_root confinement AND reject forbidden output dirs BEFORE mkdir()!
    with pytest.raises(RuntimeError, match="CLOUD BOUNDARY ABORT"):
        merge_parity_reports([rep1_p], tmp_path / "escaped_merged.json", work_root=work_sub, allow_local_test_paths=True)
    forb_merge = work_sub / ".git" / "bad_merged.json"
    with pytest.raises(FirewallViolationError):
        merge_parity_reports([rep1_p], forb_merge, work_root=work_sub, allow_local_test_paths=True)
    assert not forb_merge.parent.exists(), "merge_parity_reports created forbidden .git directory before firewall check!"

    merged = merge_parity_reports([rep1_p, rep2_p], merged_p, work_root=work_sub, allow_local_test_paths=True)
    assert merged["overall_pass"] is True
    assert merged["n_sessions_verified"] == 2
    assert merged["bundle_sha256"] == bundle_sha
    assert merged["payload_manifest_sha256"] == payload_sha
    assert set(merged["sessions"].keys()) == {"sim-g4-1", "sim-g4-2"}
    assert merged["max_cpu_vs_gpu_abs_diff"] < 1e-5

    # 5. Production assembly validator MUST reject CPU-only parity AND unbound bundle/ref digests!
    with pytest.raises(RuntimeError, match="PRODUCTION PARITY REJECTED"):
        _validate_parity_report_and_extract_sessions(
            merged,
            parity_path=merged_p,
            expected_bundle_sha=bundle_sha,
            expected_payload_sha=payload_sha,
            expected_ref_npz_sha=ref_sha,
            require_real_cuda_gpu=True,
        )
    with pytest.raises(RuntimeError, match="bundle_sha256"):
        _validate_parity_report_and_extract_sessions(
            merged,
            parity_path=merged_p,
            expected_bundle_sha="0" * 64,
            expected_payload_sha=payload_sha,
            expected_ref_npz_sha=ref_sha,
            require_real_cuda_gpu=False,
        )
    # Explicit test-only mode (require_real_cuda_gpu=False) with matching digests accepts it cleanly
    sess_ok = _validate_parity_report_and_extract_sessions(
        merged,
        parity_path=merged_p,
        expected_bundle_sha=bundle_sha,
        expected_payload_sha=payload_sha,
        expected_ref_npz_sha=ref_sha,
        require_real_cuda_gpu=False,
    )
    assert set(sess_ok.keys()) == {"sim-g4-1", "sim-g4-2"}

    # 6. DonorScopedBagStore loads ONLY requested training donors (LOCO cold-cache target-cohort isolation!)
    from scripts.m4_tier2_colab_worker import DonorScopedBagStore

    store = DonorScopedBagStore(repo_root, stage="M4_TIER2")
    pt01_bags = store.load_lineage_bags_for_donors("Myeloid", ["GSE245552::Pt01"])
    assert len(pt01_bags) > 0 and all(b.cohort_id == "GSE245552" for b in pt01_bags)
    assert not any("GSE164522" in k for k in store._lib_payload_cache.keys())


def test_round3_regressions_isolation_identity_and_attributions(
    repo_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Targeted regressions closing Codex R2 P0 #2, #5, #6, #7 and P1 #1, #2, #3."""
    import hashlib
    import sys

    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from crlm_v2.cli.predict_cli import (
        _verify_scgpt_checkpoint_integrity,
        compute_paired_mlp_pca_gene_attribution,
    )
    from crlm_v2.encoders.fold_pca import compute_inner_fold_train_axis
    from crlm_v2.encoders.lazy_mmap_cache import LazyMmapEmbeddingCache, SLICE_COLUMNS
    from crlm_v2.models.scpanel_wrapper import _nested_select_panel_k_strictly_inside_Tk
    from scripts.m4_tier2_colab_worker import _append_pred_and_gene_rows, warm_pan_immune_scgpt_cache
    from scripts.m4_tier2_full_baselines import _compute_metrics_table_for_protocol

    # --- (1) P0 #2: scPanel nested CV must NOT leak nested-validation gene headers or CP10k denominator ---
    from crlm_v2.models import scpanel_wrapper as sp_mod
    from crlm_v2.models.fit_operator import BagMeta

    bags_sp = _make_synthetic_dev_bags(n_donors=6, cells_per_bag=20, n_genes=40, value_scale="raw_counts")
    tk_bags = [b for b in bags_sp if b.tissue_type in {"PT", "LM"}]
    tk_metas = [
        BagMeta(
            bag_key=b.bag_key, cohort_id=b.cohort_id, donor_uid=b.donor_uid,
            tissue_type=b.tissue_type, lesion_uid=b.lesion_uid, library_uid=b.library_uid, lineage=b.lineage,
        )
        for b in tk_bags
    ]
    y_tk = np.asarray([1.0 if b.tissue_type == "LM" else 0.0 for b in tk_bags], dtype=np.float64)

    # Remove SYNTHG000 ONLY from donors assigned to nested fold nf=2 (i % 3 == 2 -> donors 2 and 5)
    uniq_d = sorted({b.donor_uid for b in tk_bags})
    nf2_donors = {d for i, d in enumerate(uniq_d) if i % 3 == 2}
    tk_mut: List[BagExpressionInput] = []
    for b in tk_bags:
        if b.donor_uid in nf2_donors:
            tk_mut.append(
                BagExpressionInput(
                    cohort_id=b.cohort_id, donor_uid=b.donor_uid, tissue_type=b.tissue_type,
                    lesion_uid=b.lesion_uid, library_uid=b.library_uid, lineage=b.lineage,
                    barcodes=b.barcodes, genes=b.genes[1:].copy(), matrix=b.matrix[:, 1:].tocsr(),
                    value_scale=b.value_scale, measured_genes=frozenset(str(g) for g in b.genes[1:]),
                    is_eligible=True,
                )
            )
        else:
            tk_mut.append(b)

    orig_fit_svm = sp_mod._fit_cell_level_svm_on_panel
    captured_orig: List[tuple] = []
    captured_mut: List[tuple] = []

    def _run_with_capture(bags_arg, bucket):
        def _spy(*a, **kw):
            out = orig_fit_svm(*a, **kw)
            # out = (mu_c, sd_c, coef_c, int_c)
            bucket.append((kw.get("seed_tokens"), kw.get("axis_sha"), out[2].copy(), float(out[3])))
            return out

        with monkeypatch.context() as mp_s:
            mp_s.setattr(sp_mod, "_fit_cell_level_svm_on_panel", _spy)
            return _nested_select_panel_k_strictly_inside_Tk(
                tr_all_bags=bags_arg,
                tr_tum_bags=bags_arg,
                tr_metas=tk_metas,
                y_tr=y_tk,
                fold_idx=0,
                n_screen=12,
                k_candidates=(2, 4),
                min_panel_coverage=0.80,
                max_cells_per_bag_train=20,
                seed_tokens=("r3_leak_chk",),
            )

    k1 = _run_with_capture(tk_bags, captured_orig)
    k2 = _run_with_capture(tk_mut, captured_mut)
    assert k1 in {2, 4} and k2 in {2, 4}
    # For nested fold nf=2 (where nf2_donors are in va_sub ONLY!), axis_sha & fitted k=2 SVM coeffs MUST be 0.0-diff identical!
    nf2_orig = [c for c in captured_orig if c[0] and c[0][0] == "nested_k" and c[0][1] == 2 and c[0][2] == 2]
    nf2_mut = [c for c in captured_mut if c[0] and c[0][0] == "nested_k" and c[0][1] == 2 and c[0][2] == 2]
    assert len(nf2_orig) == 1 and len(nf2_mut) == 1
    assert nf2_orig[0][1] == nf2_mut[0][1], f"Validation headers altered nested-train axis_sha!"
    assert np.array_equal(nf2_orig[0][2], nf2_mut[0][2]) and nf2_orig[0][3] == nf2_mut[0][3]

    # --- (2) P1 #2 + P0 #6: ZERO torch.manual_seed calls in HA/CTA & scMILD + exact Teacher-only scMILD readout ---
    bags_small = _make_synthetic_dev_bags(n_donors=8, cells_per_bag=18, n_genes=45, value_scale="raw_counts")
    tr_small = bags_small[:20]  # 6 donors (>= 5 inner folds)
    test_b = bags_small[20]

    def _forbid_global_seed(*_a, **_kw):
        raise AssertionError("Accelerator-wide / global torch.*manual_seed MUST NOT be called!")

    with monkeypatch.context() as mp:
        mp.setattr(torch, "manual_seed", _forbid_global_seed)
        if hasattr(torch, "cuda"):
            mp.setattr(torch.cuda, "manual_seed", _forbid_global_seed)
            mp.setattr(torch.cuda, "manual_seed_all", _forbid_global_seed)

        pred_ha = fit_hacta_predictor(
            tr_small,
            model_name="HierarchicalMIL-HA",
            representation="PCA-32",
            n_clusters=3,
            l2_grid=(1e-3,),
            n_hvg=30,
            n_components=6,
            n_steps=6,
        )
        assert pred_ha.is_evaluable

        pred_sm = fit_scmild_predictor(
            tr_small,
            model_name=SCMILD_RAW_COUNT_MODEL,
            protocol="Dev245_5Fold",
            n_hvg=30,
            ae_epochs=2,
            mil_steps=4,
            joint_steps=4,
        )
        assert pred_sm.is_evaluable

    # Verify scMILD bag score equals EXACT mean of Teacher sample-branch logits (NOT blended with Student!)
    from crlm_v2.models.scmild_wrapper import _extract_bag_hvg_matrices

    res_sm = pred_sm.predict_bag(test_b)
    teacher_logits = []
    for mem in pred_sm.members:
        ok, _, x_std, _, _ = _extract_bag_hvg_matrices(
            test_b,
            train_axis_genes=mem.train_axis_genes,
            hvg_genes=mem.hvg_genes,
            mean=mem.mean,
            std=mem.std,
            need_raw_counts=False,
        )
        assert ok and x_std is not None
        x_t = torch.from_numpy(np.ascontiguousarray(x_std, dtype=np.float32))
        p_idx = (torch.arange(int(x_t.shape[0]), dtype=torch.long), 1, int(x_t.shape[0]))
        with torch.inference_mode():
            z = mem.model.encode(x_t)
            t_logit, _ = mem.model.teacher_forward_packed(z, p_idx)
            teacher_logits.append(float(t_logit[0].item()))
    assert abs(res_sm.s_bar - float(np.mean(teacher_logits))) < 1e-6

    # --- (3) P0 #7: PCA PairedMLP exact active-ReLU local-linear gene attributions (CLI & worker export) ---
    pred_mlp = fit(
        tr_small,
        model_name="PairedMLP",
        representation="PCA-32",
        gamma_grid=[HyperparamGamma(0.25, 0.25, 0.25, 0.0, 1e-3)],
        n_hvg=30,
        n_components=6,
        n_steps=8,
    )
    assert pred_mlp.is_evaluable
    mlp_res = pred_mlp.predict_bag(test_b, compute_gene_attribution=True)
    gw_mlp, ga_mlp = compute_paired_mlp_pca_gene_attribution(pred_mlp, test_b)
    assert len(ga_mlp) > 0 and abs(sum(ga_mlp.values())) > 1e-6
    # Verify exact active-ReLU linear identity: sum(gene_attr) == mean_k((w2*active)@w1 @ mean_x_k)
    expected_linear_parts = []
    for mem in pred_mlp.members:
        tr = mem.pca_encoder.transform_bag(test_b, return_z_observed=True)
        mx = np.mean(np.asarray(tr.embeddings, dtype=np.float64), axis=0)
        w1 = mem.model.fc1.weight.detach().cpu().numpy().astype(np.float64)
        b1 = mem.model.fc1.bias.detach().cpu().numpy().astype(np.float64)
        w2 = mem.model.fc2.weight.detach().cpu().numpy().astype(np.float64).reshape(-1)
        act = ((w1 @ mx + b1) > 0.0).astype(np.float64)
        expected_linear_parts.append(float(mx @ ((w2 * act) @ w1)))
    assert abs(sum(ga_mlp.values()) - float(np.mean(expected_linear_parts))) < 1e-4

    # Verify worker `_append_pred_and_gene_rows` exports non-zero PCA PairedMLP gene rows!
    p_rows: List[dict] = []
    g_rows: List[dict] = []
    _append_pred_and_gene_rows(
        p_rows,
        g_rows,
        protocol="Dev245_5Fold",
        ofold="outer_0",
        lineage="Myeloid",
        representation="PCA-32",
        model_name="PairedMLP",
        te_preds=[mlp_res],
        predictor=pred_mlp,
        te_bags=[test_b],
    )
    assert len(g_rows) == len(ga_mlp) and abs(sum(r["gene_attribution"] for r in g_rows) - sum(ga_mlp.values())) < 1e-6

    # --- (4) P0 #7: Mandatory 4 scGPT identity pins + args.json (`nheads`) mismatch rejection ---
    wman_real = json.loads((repo_root / "artifacts" / "m4" / "scgpt_weights_manifest.json").read_text(encoding="utf-8"))
    real_ckpt = str(wman_real["files"]["best_model.pt"]["sha256"])
    real_vocab = str(wman_real["files"]["vocab.json"]["sha256"])
    real_args = str(wman_real["files"]["args.json"]["sha256"])

    class _StubScGPT:
        def __init__(self, args_sha: str) -> None:
            self.ckpt_sha256 = real_ckpt
            self.vocab_sha256 = real_vocab
            self.args_sha256 = args_sha

        def representation_spec_sha256(self) -> str:
            return "d" * 64

    scgpt_pred_stub = type("_P", (), {"representation": "scGPT-512"})()
    # (a) Tampered args.json (e.g., nheads changed) rejected against locked manifest!
    with pytest.raises(ValueError, match="args.json SHA-256 mismatch"):
        _verify_scgpt_checkpoint_integrity(
            _StubScGPT(args_sha="f" * 64),
            bundles={
                "Myeloid": (
                    scgpt_pred_stub,
                    {
                        "representation": "scGPT-512",
                        "scgpt_ckpt_sha256": real_ckpt,
                        "scgpt_vocab_sha256": real_vocab,
                        "scgpt_args_sha256": "f" * 64,
                        "scgpt_representation_spec_sha256": "d" * 64,
                    },
                )
            },
            repo_root=repo_root,
            stage="M4_TIER2",
        )
    # (b) Unpinned scGPT bundle MUST be rejected even with authentic weights!
    with pytest.raises(ValueError, match="Unpinned scGPT bundle rejected"):
        _verify_scgpt_checkpoint_integrity(
            _StubScGPT(args_sha=real_args),
            bundles={"Myeloid": (scgpt_pred_stub, {"representation": "scGPT-512"})},
            repo_root=repo_root,
            stage="M4_TIER2",
        )
    # (c) Bundle args_sha256 mismatch rejected even when weights match manifest!
    with pytest.raises(ValueError, match="scgpt_args_sha256 mismatch"):
        _verify_scgpt_checkpoint_integrity(
            _StubScGPT(args_sha=real_args),
            bundles={
                "Myeloid": (
                    scgpt_pred_stub,
                    {
                        "representation": "scGPT-512",
                        "scgpt_ckpt_sha256": real_ckpt,
                        "scgpt_vocab_sha256": real_vocab,
                        "scgpt_args_sha256": "e" * 64,
                        "scgpt_representation_spec_sha256": "d" * 64,
                    },
                )
            },
            repo_root=repo_root,
            stage="M4_TIER2",
        )

    # --- (5) P0 #5 + P1 #1: PanImmune cold-cache `tokenize_bag` + zero mixed-cohort mmap reads + pure-store reuse ---
    import os as _os

    class _StubTokenizingEncoder:
        emb_dim = 8
        device = "cpu"

        def representation_spec_sha256(self) -> str:
            return "e" * 64

        def tokenize_bag(self, bag, *, train_axis_genes, train_axis_k_sha):
            seq_g = [np.asarray([1, 2], dtype=np.int64) for _ in range(bag.n_cells)]
            seq_v = [np.asarray([0.0, 1.0], dtype=np.float32) for _ in range(bag.n_cells)]
            keys = [
                hashlib.sha256(f"{bag.library_uid}:{bc}:{train_axis_k_sha}".encode("utf-8")).hexdigest()
                for bc in bag.barcodes
            ]
            return seq_g, seq_v, keys, 8000, 8000, 1.0, True, None

        def encode_sequences(self, seq_g, seq_v):
            return np.full((len(seq_g), self.emb_dim), 0.25, dtype=np.float32)

    stub_enc = _StubTokenizingEncoder()
    ax_g, ax_sha = compute_inner_fold_train_axis(bags_small[:2])
    t1_mixed_cache = LazyMmapEmbeddingCache(tmp_path / "t1_mixed_mmap", stage="M4_TIER2", repo_root=tmp_path)
    t1_pure_cache = LazyMmapEmbeddingCache(tmp_path / "t1_pure_mmap", stage="M4_TIER2", repo_root=tmp_path)
    pan_mixed_out = LazyMmapEmbeddingCache(tmp_path / "pan_from_mixed", stage="M4_TIER2", repo_root=tmp_path)
    pan_pure_out = LazyMmapEmbeddingCache(tmp_path / "pan_from_pure", stage="M4_TIER2", repo_root=tmp_path)

    b_tr = bags_small[0]
    b_cold = bags_small[1]
    b_ho = bags_small[12]

    # (5a) Mixed-cohort Tier-1 store containing held-out donor `b_ho`: `chmod 000` on `embeddings.npy` proves ZERO bytes read!
    t1_m_dir = t1_mixed_cache.store_dir(ax_sha, stub_enc.representation_spec_sha256())
    t1_mixed_cache._atomic_write_npy(
        t1_m_dir / "embeddings.npy",
        np.vstack([np.full((b_tr.n_cells, 8), 0.75, dtype=np.float32), np.full((b_ho.n_cells, 8), -9.99, dtype=np.float32)]),
    )
    t1_mixed_df = pd.DataFrame(
        [
            {
                "bag_key": f"{b_tr.library_uid}::Myeloid", "cohort_id": b_tr.cohort_id, "donor_uid": b_tr.donor_uid,
                "tissue_type": b_tr.tissue_type, "lesion_uid": b_tr.lesion_uid, "library_uid": b_tr.library_uid,
                "lineage": "Myeloid", "bag_expr_sha256": b_tr.content_sha256(), "start_row": 0, "end_row": b_tr.n_cells,
                "n_cells": b_tr.n_cells, "gate_passed": True, "abstain_reason": "", "n_measured_vocab_genes": 8000,
                "n_fold_effective_vocab_genes": 8000, "vocab_cov_fraction": 1.0, "cell_cache_keys_sha256": "1" * 64,
                "device_used": "cpu", "created_utc": "2026-01-01T00:00:00Z",
            },
            {
                "bag_key": f"{b_ho.library_uid}::Myeloid", "cohort_id": b_ho.cohort_id, "donor_uid": b_ho.donor_uid,
                "tissue_type": b_ho.tissue_type, "lesion_uid": b_ho.lesion_uid, "library_uid": b_ho.library_uid,
                "lineage": "Myeloid", "bag_expr_sha256": b_ho.content_sha256(), "start_row": b_tr.n_cells,
                "end_row": b_tr.n_cells + b_ho.n_cells, "n_cells": b_ho.n_cells, "gate_passed": True, "abstain_reason": "",
                "n_measured_vocab_genes": 8000, "n_fold_effective_vocab_genes": 8000, "vocab_cov_fraction": 1.0,
                "cell_cache_keys_sha256": "2" * 64, "device_used": "cpu", "created_utc": "2026-01-01T00:00:00Z",
            },
        ],
        columns=list(SLICE_COLUMNS),
    )
    t1_mixed_cache._atomic_write_parquet(t1_m_dir / "bag_slices.parquet", t1_mixed_df)

    # (5b) Pure training-only Tier-1 store indexing ONLY `b_tr` -> reuses `b_tr.n_cells` cleanly!
    t1_p_dir = t1_pure_cache.store_dir(ax_sha, stub_enc.representation_spec_sha256())
    t1_pure_cache._atomic_write_npy(t1_p_dir / "embeddings.npy", np.full((b_tr.n_cells, 8), 0.75, dtype=np.float32))
    t1_pure_cache._atomic_write_parquet(t1_p_dir / "bag_slices.parquet", t1_mixed_df.iloc[:1].copy())
    t1_pure_sha_before = hashlib.sha256((t1_p_dir / "embeddings.npy").read_bytes()).hexdigest()

    pan_tr = BagExpressionInput(
        cohort_id=b_tr.cohort_id, donor_uid=b_tr.donor_uid, tissue_type=b_tr.tissue_type,
        lesion_uid=b_tr.lesion_uid, library_uid=b_tr.library_uid, lineage="PanImmune",
        barcodes=b_tr.barcodes, genes=b_tr.genes, matrix=b_tr.matrix,
        value_scale=b_tr.value_scale, measured_genes=b_tr.measured_genes, is_eligible=True,
    )
    pan_cold = BagExpressionInput(
        cohort_id=b_cold.cohort_id, donor_uid=b_cold.donor_uid, tissue_type=b_cold.tissue_type,
        lesion_uid=b_cold.lesion_uid, library_uid=b_cold.library_uid, lineage="PanImmune",
        barcodes=b_cold.barcodes, genes=b_cold.genes, matrix=b_cold.matrix,
        value_scale=b_cold.value_scale, measured_genes=b_cold.measured_genes, is_eligible=True,
    )

    _os.chmod(t1_m_dir / "embeddings.npy", 0o000)
    try:
        warm_mixed = warm_pan_immune_scgpt_cache(
            [pan_tr, pan_cold],
            {"Myeloid": [b_tr, b_cold]},
            train_axis_genes=ax_g,
            train_axis_k_sha=ax_sha,
            encoder=stub_enc,
            mmap_cache=pan_mixed_out,
            tier1_mmap_cache=t1_mixed_cache,
        )
    finally:
        _os.chmod(t1_m_dir / "embeddings.npy", 0o644)
    assert warm_mixed["n_reused_cells"] == 0 and warm_mixed["n_encoded_leftover"] == b_tr.n_cells + b_cold.n_cells

    warm_stats = warm_pan_immune_scgpt_cache(
        [pan_tr, pan_cold],
        {"Myeloid": [b_tr, b_cold]},
        train_axis_genes=ax_g,
        train_axis_k_sha=ax_sha,
        encoder=stub_enc,
        mmap_cache=pan_pure_out,
        tier1_mmap_cache=t1_pure_cache,
    )
    assert warm_stats["n_assembled_bags"] == 2
    assert warm_stats["n_reused_cells"] == b_tr.n_cells
    assert warm_stats["n_encoded_leftover"] == b_cold.n_cells
    assert hashlib.sha256((t1_p_dir / "embeddings.npy").read_bytes()).hexdigest() == t1_pure_sha_before
    pan_dir = pan_pure_out.store_dir(ax_sha, stub_enc.representation_spec_sha256())
    pan_df = pd.read_parquet(pan_dir / "bag_slices.parquet")
    assert set(pan_df["donor_uid"].astype(str)) == {b_tr.donor_uid, b_cold.donor_uid}
    assert all(len(str(s)) == 64 for s in pan_df["cell_cache_keys_sha256"])

    # --- (6) P1 #3: Macro coverage denominator computed directly from summed counts (even when B_Plasma abstains!) ---
    mock_rows = []
    for lin, n_el, abst in (("T_NK", 4, False), ("Myeloid", 4, False), ("B_Plasma", 2, True)):
        for i in range(n_el):
            tt = "LM" if i % 2 == 0 else "PT"
            mock_rows.append(
                {
                    "protocol": "Dev245_5Fold",
                    "outer_fold": "outer_0",
                    "lineage": lin,
                    "representation": "PCA-32",
                    "model_name": "ElasticNet",
                    "bag_key": f"L{i}::{lin}",
                    "cohort_id": "GSE245552",
                    "donor_uid": f"D{i // 2}",
                    "tissue_type": tt,
                    "lesion_uid": f"D{i // 2}::{tt}::L{i}",
                    "library_uid": f"LIB{i}",
                    "is_abstained": abst,
                    "s_bar": float("nan") if abst else (1.0 if tt == "LM" else -1.0),
                    "p_T": float("nan") if abst else (0.8 if tt == "LM" else 0.2),
                    "y_hat_0": -1 if abst else (1 if tt == "LM" else 0),
                    "y_hat_sens75": -1 if abst else (1 if tt == "LM" else 0),
                    "tau_raw_0": 0.0,
                    "tau_raw_sens75": 0.0,
                    "inference_ms": 1.0,
                }
            )
    mock_eff = pd.DataFrame(
        [
            {"protocol": "Dev245_5Fold", "lineage": lin, "representation": "PCA-32", "model_name": "ElasticNet", "fit_seconds": 1.0, "trainable_params_per_member": 10}
            for lin in ("T_NK", "Myeloid", "B_Plasma")
        ]
    )
    tbl = _compute_metrics_table_for_protocol(
        pd.DataFrame(mock_rows),
        mock_eff,
        protocol="Dev245_5Fold",
        pascient_status="UNAVAILABLE_AUTHOR_GATED",
        m2_total_counts={("Dev245_5Fold", "T_NK"): 4, ("Dev245_5Fold", "Myeloid"): 4, ("Dev245_5Fold", "B_Plasma"): 4},
        n_boot=0,
    )
    assert "end_to_end_coverage_rate" not in tbl.columns
    macro = tbl[(tbl["lineage"] == "MACRO_AVG_3LINEAGES") & (tbl["model_name"] == "ElasticNet")].iloc[0]
    assert int(macro["n_bags_m2_total"]) == 12
    assert int(macro["n_bags_eligible"]) == 10
    assert int(macro["n_bags_predicted"]) == 8
    assert float(macro["coverage_rate"]) == pytest.approx(8.0 / 12.0)
    # Must equal 8/10 = 0.80 (summed counts!), NOT (1+1+0)/3 = 0.6667!
    assert float(macro["coverage_rate_given_eligible"]) == pytest.approx(8.0 / 10.0)

    # --- (7) P0 #1 Frozen MixMILFoldMember at SD ~ 1.11e-7 vs native 3D upstream MixMIL.predict (< 1e-12) ---
    from crlm_v2.models.mixmil_wrapper import MixMILFoldMember, compute_upstream_compatible_scaling

    UpstreamMixMIL = import_official_upstream_mixmil()
    q_m = 32
    qu_m = np.zeros(q_m, dtype=np.float64)
    qu_m[0] = 0.4
    qz_m = np.zeros(q_m, dtype=np.float64)
    qz_m[0] = 1.0
    rng_m = make_numpy_rng("frozen_mixmil_sd_1e7")
    tr_m_bags = []
    for bi in range(5):
        arr_b = rng_m.standard_normal((32, q_m)).astype(np.float64)
        arr_b[:, 0] = 5.0 + 1.0e-7 * bi
        tr_m_bags.append(arr_b)
    tr_m_3d = np.stack(tr_m_bags, axis=0)
    mu_r, sig_r, mean_u, std_u = compute_upstream_compatible_scaling(tr_m_3d, qu_mu=qu_m, qz_mu=qz_m)
    alpha_b = float(torch.sqrt((torch.from_numpy(qz_m) ** 2).mean(0)).item())
    mem_m = MixMILFoldMember(
        fold_idx=0, representation="PCA-32", kl_weight=0.1,
        train_axis_genes=("G0",), train_axis_sha256="0" * 64, pca_encoder=None,
        feat_mean=np.zeros((1, q_m), dtype=np.float64), feat_factor=np.ones((1, q_m), dtype=np.float64),
        qu_mu=qu_m, qz_mu=qz_m, beta_0=-0.25, alpha_bag=alpha_b,
        mu_r_tr=mu_r, sigma_r_tr=sig_r, n_params=65, mean_u_tr=mean_u, std_u_tr=std_u,
    )
    ho_arr = rng_m.standard_normal((32, q_m)).astype(np.float64)
    ho_arr[:, 0] = 5.0 + 2.5e-7
    up_f = UpstreamMixMIL(Q=q_m, K=1, P=1, likelihood="binomial", n_trials=1, mean_field=True).double()
    with torch.no_grad():
        up_f.alpha.copy_(torch.tensor([[-0.25]], dtype=torch.float64))
        up_f.posterior.mu.copy_(torch.from_numpy(np.concatenate([qu_m, qz_m])[None, :]))
    up_tr_u = up_f._calc_bag_emb_effect_tensor(up_f.qu_mu[:, :, None], (up_f.qz_mu / torch.sqrt((up_f.qz_mu**2).mean(0, keepdim=True)))[:, :, None], torch.from_numpy(tr_m_3d))
    up_scaling = (up_tr_u.mean(0), up_tr_u.std(0))
    up_ho_z = float(up_f.predict(torch.from_numpy(ho_arr[None, :, :]), scaling=up_scaling).item())
    loc_ho = mem_m.predict_bag(b_tr, precomputed_emb=ho_arr)
    assert abs(loc_ho["z_bag"] - up_ho_z) < 1e-12, f"Frozen MixMIL member drifted vs native 3D upstream: {abs(loc_ho['z_bag'] - up_ho_z)}"

    # --- (8) P0 #6 Published AENB-scMILD NB NLL (no zero-inflation pi gate) + P1 H5AD lazy streaming with layers/counts ---
    assert pred_sm.representation == "RawCounts-NB"
    assert not any("dec_pi" in n for n, _ in pred_sm.members[0].model.named_parameters())

    from crlm_v2.cli.predict_cli import iter_raw_libraries_for_predict

    h5_two = tmp_path / "two_libs_with_layer.h5ad"
    x_two = sp.csr_matrix(np.arange(1, 41, dtype=np.int32).reshape(8, 5))
    l_two = sp.csr_matrix(np.arange(101, 141, dtype=np.int32).reshape(8, 5))
    ad.AnnData(
        X=x_two,
        layers={"counts": l_two},
        obs=pd.DataFrame(
            {
                "donor_uid": ["P1"] * 4 + ["P2"] * 4,
                "tissue_type": ["LM"] * 4 + ["PT"] * 4,
                "library_uid": ["LIB_A"] * 4 + ["LIB_B"] * 4,
                "lesion_uid": ["LES_A"] * 4 + ["LES_B"] * 4,
            },
            index=pd.Index([f"BC{i}" for i in range(8)], name="barcode"),
        ),
        var=pd.DataFrame({"gene_symbol": [f"G{j}" for j in range(5)]}, index=pd.Index([f"G{j}" for j in range(5)])),
    ).write_h5ad(h5_two)

    orig_ds_getitem = h5py.Dataset.__getitem__
    touched_h5_paths: List[Tuple[str, int]] = []

    def _spy_h5_getitem(self_ds, key):
        out_v = orig_ds_getitem(self_ds, key)
        arr_sz = int(np.asarray(out_v).size) if not isinstance(out_v, (bytes, str)) else 1
        touched_h5_paths.append((str(self_ds.name), arr_sz))
        return out_v

    with monkeypatch.context() as mp_h5:
        mp_h5.setattr(h5py.Dataset, "__getitem__", _spy_h5_getitem)
        gen_x = iter_raw_libraries_for_predict(
            input_path=h5_two, fmt="h5ad", matrix_source="X", gene_symbol_col="gene_symbol", stage="M4_TIER2", repo_root=repo_root
        )
        first_lib_x = next(gen_x)
        assert first_lib_x.matrix.shape == (4, 5)
        assert not any("/layers/counts" in p for p, _ in touched_h5_paths), f"Unrequested layers/counts touched: {touched_h5_paths}"
        gen_x.close()

        touched_h5_paths.clear()
        gen_l = iter_raw_libraries_for_predict(
            input_path=h5_two, fmt="h5ad", matrix_source="layer:counts", gene_symbol_col="gene_symbol", stage="M4_TIER2", repo_root=repo_root
        )
        first_lib_l = next(gen_l)
        assert first_lib_l.matrix.shape == (4, 5)
        data_reads = [sz for p, sz in touched_h5_paths if p == "/layers/counts/data"]
        assert sum(data_reads) == 20 and data_reads == [20], (
            f"Expected single-library 20-nnz contiguous read from /layers/counts/data, got {data_reads}"
        )
        gen_l.close()

    # --- (9) P0 #5 deferred held-out matrix SHA + P1 #8 unexpected extra outer fold rejection ---
    from scripts.m4_tier2_colab_worker import _verify_extracted_bundle_identity
    from scripts.m4_tier2_full_baselines import _validate_tier2_completeness

    loco_root = tmp_path / "loco_defer_root"
    held_mat = loco_root / "artifacts" / "m1" / "libraries" / "GSE164522_PT01" / "qc_pass_matrix.npz"
    held_mat.parent.mkdir(parents=True, exist_ok=True)
    held_mat.write_bytes(b"fake_npz_payload")
    held_sha = hashlib.sha256(b"fake_npz_payload").hexdigest()
    cfg_f = loco_root / "configs" / "dummy.yaml"
    cfg_f.parent.mkdir(parents=True, exist_ok=True)
    cfg_f.write_bytes(b"k: 1\n")
    cfg_sha = hashlib.sha256(b"k: 1\n").hexdigest()
    pman_loco = loco_root / "artifacts" / "m4" / "tier2" / "colab_bundle_payload_manifest.json"
    pman_loco.parent.mkdir(parents=True, exist_ok=True)
    pman_loco.write_text(
        json.dumps(
            {
                "files": [
                    {"path": "configs/dummy.yaml", "size_bytes": 5, "sha256": cfg_sha},
                    {"path": "artifacts/m1/libraries/GSE164522_PT01/qc_pass_matrix.npz", "size_bytes": 16, "sha256": held_sha},
                ]
            }
        )
        + "\n",
        encoding="utf-8",
    )
    import tarfile as _tarfile

    ltar = loco_root / "m4_tier2_dev_bundle.tar"
    with _tarfile.open(ltar, "w") as tf:
        tf.add(cfg_f, arcname="configs/dummy.yaml")
        tf.add(pman_loco, arcname="artifacts/m4/tier2/colab_bundle_payload_manifest.json")

    _os.chmod(held_mat, 0o000)
    try:
        _, _, def_shas = _verify_extracted_bundle_identity(
            loco_root, bundle_tar=ltar, allow_local_test_paths=True, defer_cohort_payload_files=True
        )
        assert def_shas["artifacts/m1/libraries/GSE164522_PT01/qc_pass_matrix.npz"] == held_sha
    finally:
        _os.chmod(held_mat, 0o644)

    # Unexpected extra outer fold MUST be rejected by _validate_tier2_completeness!
    fake_extra_df = pd.DataFrame(
        [
            {
                "protocol": "Dev245_5Fold",
                "outer_fold": "outer_99_bogus",
                "lineage": "Myeloid",
                "representation": "PCA-32",
                "model_name": "ElasticNet",
                "bag_key": "BOGUS::Myeloid",
            }
        ]
    )
    splits_real = json.loads((repo_root / "artifacts" / "m1" / "donor_splits.json").read_text(encoding="utf-8"))
    m2_real = pd.read_parquet(repo_root / "artifacts" / "m2" / "lineage_bags_index.parquet")
    with pytest.raises(RuntimeError, match="UNEXPECTED EXTRA TIER-2 PREDICTION GROUPS"):
        _validate_tier2_completeness(fake_extra_df, splits_real, m2_real)

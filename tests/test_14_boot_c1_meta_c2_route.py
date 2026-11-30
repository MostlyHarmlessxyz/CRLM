"""Test 14 (M5_FREEZE): Weighted Cluster Bootstrap, Clopper-Pearson, C1/C3 Exchangeability Metadata, C2 Routing, Z_Q(0,0)=0, L-R Nomination, Exact Step-Down Holm Power, and Serialized M5->Worker->M6 E2E + Negative Falsification.

Covers V2.7 Master Specification §0.2, §2.1.2, §2.2, §3.1, Part 05, Audit Findings `P0-01`..`P0-13`,
`P1-01`..`P1-26`, `P2-02`, `P2-03`, `P3-01`, `P3-02`, `#110` & Test 14
(`test_weighted_cluster_boot_c1_exchangeability_meta_and_c2_routing`):
1. Weighted whole-donor cluster bootstrap (`B = 10,000`, `make_numpy_rng("cluster_boot", ...)`):
   - Bit-deterministic across repeats; valid 95% CIs across tumor metrics + calibration slope/intercept (`P1-24`),
   - All-positive (`LM`-only) stratum returns `weighted_ap == 1.0` (`P1-25`),
   - Missing `tau_raw_sens75` returns `NaN` (`P1-22`),
   - `MACRO_AVG_3LINEAGES` requires all 3 canonical lineages (`1`-lineage input -> non-estimable `NaN`),
     preserves equal-weight `coverage_end_to_end`, and computes simultaneous paired & normal macro CIs (`P1-21`).
2. Exact two-sided 95% Clopper-Pearson integer intervals & exact `0/N` one-sided 95% upper bound.
3. C1 & C3 source-stratified donor-cluster bootstrap 95% CI + `Chung & Romano (2013)` metadata + Task B common-lesion
   replicate-collapsed comparisons (`P1-10`, `P1-19`).
4. C2 normal-donor routing (`C2-Zero` + `C2-Sens75`, paired donor-organ bootstrap CIs `P1-24`, explicit `E-MTAB-11536`
   `LV`/`CL`/`CA` metadata enforcement & `0`-donor organ row emission `P0-12`, fail-closed `GSE225857` `P0-09`).
5. Exact zero-variance `Z_Q(0, 0) == 0.0`, within-lineage candidate nomination, and deterministic
   `nominate_lr_family_from_dev()` verifying exact retained top-30 order (`P1-26`), axis-eligible Gate 1 (`P1-08`),
   Dev-only cohort guard (`P1-09`), and strict nonzero Gate 3 (`P2-03`).
6. 2D power simulator matching exact binomial `P(n_Q >= 3) = 0.334158` (`~33.42%`) at `N_Q = 5, eta = 0.20` (`P3-02`),
   exact step-down Holm matching M6 (`(1/128, 3/128, 1.0) -> 0.046875`, `M_cand == 0 -> 0.0`, `P0-13`), and
   calibrated lognormal copula effect correlation (`P1-11`).
7. Full serialized M5 -> Colab Worker -> M6 CLI integration + explicit negative falsification suite (`P0-01`..`P0-12`,
   `P1-01`..`P1-26`, `#110`).
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import multiprocessing
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.io as sio
import scipy.sparse as sp
import torch

from crlm_v2.biology.program_discovery_nmf import compute_z_q
from crlm_v2.biology.reference_panel_hk import HK_STATUS_INSUFFICIENT, HK_STATUS_OK_400
from crlm_v2.biology.subpop_spec import (
    BagSubpopEvaluation,
    CANONICAL_LINEAGES,
    LINEAGE_GATE_EXCLUSION_GENES,
    SUBPOP_MEASURABLE,
    SubpopGateResult,
    load_frozen_subpop_gates_config,
)
from crlm_v2.cli.predict_cli import save_predictor_bundle
from crlm_v2.encoders.fold_pca import BagExpressionInput
from crlm_v2.encoders.lazy_mmap_cache import LazyMmapEmbeddingCache
from crlm_v2.encoders.scgpt_deterministic import ScGPTDeterministicEncoder
from crlm_v2.evaluation.method_comparisons import (
    compare_c1_c3_delta_auroc,
    compare_c2_normal_fp_dual_working_points,
    compare_task_b_common_lesions,
)
from crlm_v2.evaluation.metrics_eight_dims import (
    _batch_fit_calibration_slope_intercept,
    _fit_calibration_slope_intercept,
    clopper_pearson_ci,
    compute_eight_dim_metrics,
    compute_macro_average_3lineages,
    donor_cluster_bootstrap_weighted_cis,
    plot_reliability_calibration_curves,
)
from crlm_v2.evaluation.stats_f1_f2 import holm_bonferroni_full_family
from crlm_v2.freeze.candidate_nominator import (
    CandidateNominationInput,
    NOMINATION_STATUS_EMPTY_HK_INSUFFICIENT,
    compute_z_q_from_mean_sd,
    nominate_candidates_from_m3,
    nominate_candidates_from_records,
)
from crlm_v2.freeze.freeze_lock_builder import (
    build_and_verify_freeze_lock,
    verify_m5_power_simulation_report,
    verify_m6_unsealing_bound_inputs,
)
from crlm_v2.freeze.lr_family_nominator import (
    LR_STATUS_EMPTY_NO_CANDIDATES,
    MAX_FROZEN_LR_AXES,
    OmniPathInteraction,
    nominate_lr_family_from_dev,
)
from crlm_v2.freeze.power_simulator_2d import (
    analytical_binomial_quartet_estimability,
    apply_exact_family_holm_batch,
    calibrate_lognormal_latent_rho,
    run_power_simulation_2d,
    simulate_single_power_scenario,
)
from crlm_v2.infra.determinism import make_numpy_rng, scan_source_tree_for_determinism_violations
from crlm_v2.infra.firewall import (
    FirewallViolationError,
    M5_REQUIRED_TEST_IDS,
    scan_codebase_for_leakage_violations,
    validate_freeze_lock,
)
from crlm_v2.infra.sandbox_runner import SandboxIsolationError
from crlm_v2.io.library_mask import (
    MASK_MODE_CONSERVATIVE_NONZERO,
    MASK_MODE_EXPLORATORY_HEADER,
)
from crlm_v2.io.readers import RawLibraryData
from crlm_v2.models.fit_operator import (
    HyperparamGamma,
    MODEL_STATUS_DEGENERATE,
    MODEL_STATUS_OK,
    fit_predictor,
)
from crlm_v2.qc.lineage_gate_m2 import load_frozen_lineage_gate_config, load_gate_axis_genes


def _load_script_module(path: Path, mod_name: str):
    import importlib.util

    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_synthetic_pred_df(
    *,
    score_shift_lm: float,
    score_shift_norm: float,
    tau_sens75: float,
    model_name: str,
    representation: str = "PCA-32",
    lineage: str = "Myeloid",
    protocol: str = "JointDev",
) -> pd.DataFrame:
    """Create multi-source external predictions spanning GSE315534, GSE225857 (incl. s0816), and E-MTAB-11536 (LV/CL/CA + stimulated)."""
    rng = make_numpy_rng("test14_synth_preds", model_name, representation, f"{score_shift_lm:.3f}")
    rows = []

    def _add(
        cohort: str,
        donor: str,
        tissue: str,
        organ: str,
        s_val: float,
        *,
        stim: str = "unstimulated",
        traceable: bool = True,
    ) -> None:
        p_t = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, s_val))))
        rows.append(
            {
                "protocol": protocol,
                "bag_key": f"{cohort}::{donor}::{tissue}::{organ}::{lineage}",
                "cohort_id": cohort,
                "donor_uid": f"{cohort}::{donor}",
                "tissue_type": tissue,
                "organ_code": organ,
                "stimulation_condition": stim,
                "is_traceable_unique": traceable,
                "lesion_uid": f"{cohort}::{donor}::{tissue}::L1",
                "library_uid": f"{cohort}::{donor}::{tissue}::{organ}",
                "lineage": lineage,
                "model_name": model_name,
                "representation": representation,
                "is_m2_eligible": True,
                "is_abstained": False,
                "s_bar": float(s_val),
                "p_T": float(p_t),
                "y_hat_0": 1 if s_val >= 0.0 else 0,
                "y_hat_sens75": 1 if s_val >= tau_sens75 else 0,
                "tau_raw_0": 0.0,
                "tau_raw_sens75": float(tau_sens75),
                "inference_ms": 1.25,
            }
        )

    for idx in range(1, 4):
        d = f"CRLM_{idx}"
        _add("GSE315534", d, "PT", "PT", -0.8 + float(rng.normal(0, 0.25)))
        _add("GSE315534", d, "LM", "LM", score_shift_lm + float(rng.normal(0, 0.25)))
        _add("GSE315534", d, "NC", "NC", score_shift_norm + float(rng.normal(0, 0.1)))

    for d in ("P0107", "P0115", "P0813", "P0920", "P1125", "P1231"):
        _add("GSE225857", d, "PT", "PT", -0.7 + float(rng.normal(0, 0.25)))
        _add("GSE225857", d, "LM", "LM", score_shift_lm + float(rng.normal(0, 0.25)))
        if d != "P0920":
            _add("GSE225857", d, "NC", "NC", score_shift_norm + float(rng.normal(0, 0.1)))
        _add("GSE225857", d, "NL", "NL", score_shift_norm + 0.15 + float(rng.normal(0, 0.1)))
    _add("GSE225857", "s0816", "NL", "NL", 10.0, traceable=False)

    for d in ("D_LV1", "D_LV2", "D_LV3"):
        _add("E-MTAB-11536", d, "NL", "LV", score_shift_norm + 0.1, stim="unstimulated")
    _add("E-MTAB-11536", "A29", "NC", "CL", score_shift_norm - 0.1, stim="unstimulated")
    for d in ("D_CA1", "D_CA2"):
        _add("E-MTAB-11536", d, "NC", "CA", score_shift_norm, stim="unstimulated")
    _add("E-MTAB-11536", "D_STIM", "NL", "LV", 10.0, stim="stimulated")

    return pd.DataFrame(rows)


def _make_synthetic_dev_lr_dataset(
    *,
    n_extra_passing_axes: int = 35,
    include_gate_gene_interaction: bool = True,
) -> tuple[list[BagExpressionInput], dict[str, BagSubpopEvaluation], list[str], list[str], list[OmniPathInteraction]]:
    """Build deterministic synthetic Dev dataset (GSE245552 + GSE164522) for `nominate_lr_family_from_dev()`."""
    hk200 = [f"HK_{i:03d}" for i in range(1, 201)]
    lig_genes = [f"LIG_{i:03d}" for i in range(1, n_extra_passing_axes + 1)]
    rec_genes = [f"REC_{i:03d}" for i in range(1, n_extra_passing_axes + 1)]
    gate_gene_probe = "CD68"
    all_genes = hk200 + lig_genes + rec_genes + [gate_gene_probe]
    g2i = {g: i for i, g in enumerate(all_genes)}
    measured_all = frozenset(all_genes)

    interactions: list[OmniPathInteraction] = [
        OmniPathInteraction(ligand_genes=(lg,), receptor_genes=(rg,))
        for lg, rg in zip(lig_genes, rec_genes)
    ]
    if include_gate_gene_interaction:
        assert gate_gene_probe in LINEAGE_GATE_EXCLUSION_GENES["Myeloid"]
        interactions.append(OmniPathInteraction(ligand_genes=(gate_gene_probe,), receptor_genes=(rec_genes[0],)))

    dev_bags: list[BagExpressionInput] = []
    subpop_evals: dict[str, BagSubpopEvaluation] = {}
    n_cells = 15

    donor_specs = [
        ("GSE245552", f"GSE245552::P{i}", ("PT", "LM"), 0.05 * i) for i in range(1, 4)
    ] + [
        ("GSE164522", f"GSE164522::Q{i}", ("PT", "LM", "NC", "NL"), 0.05 * i) for i in range(1, 7)
    ]

    for cohort_id, donor_uid, tissues, donor_jitter in donor_specs:
        for tissue in tissues:
            mat = np.zeros((n_cells, len(all_genes)), dtype=np.float64)
            mat[:, :200] = 5.0
            for ax_i in range(n_extra_passing_axes):
                base_val = 2.0
                if tissue == "LM":
                    # Strictly decreasing donor jitter amplitude across ax_i so higher ax_i has strictly larger Z_Q & |mu|!
                    val = base_val + 5.0 + 0.25 * ax_i + donor_jitter * (2.0 - 0.03 * ax_i)
                elif tissue == "NL":
                    val = base_val + 0.05
                else:
                    val = base_val
                mat[:, g2i[lig_genes[ax_i]]] = val
                mat[:, g2i[rec_genes[ax_i]]] = val
            mat[:, g2i[gate_gene_probe]] = 15.0 if tissue == "LM" else 2.0

            lib_uid = f"{donor_uid}::{tissue}"
            for lin, all_enum in (("Myeloid", "All_Myeloid"), ("T_NK", "All_T_NK")):
                bag = BagExpressionInput(
                    cohort_id=cohort_id,
                    donor_uid=donor_uid,
                    tissue_type=tissue,
                    lesion_uid=f"{lib_uid}::L1",
                    library_uid=lib_uid,
                    lineage=lin,
                    barcodes=np.asarray([f"{lib_uid}_{lin}_C{c}" for c in range(n_cells)], dtype=object),
                    genes=np.asarray(all_genes, dtype=object),
                    matrix=sp.csr_matrix(mat),
                    value_scale="raw_counts",
                    measured_genes=measured_all,
                    is_eligible=True,
                    bag_status="ELIGIBLE",
                    mask_sha256="b" * 64,
                )
                dev_bags.append(bag)
                mask_all = np.ones(n_cells, dtype=bool)
                gr = SubpopGateResult(
                    lineage=lin,
                    n_cells=n_cells,
                    marker_results={},
                    subpop_status={all_enum: SUBPOP_MEASURABLE},
                    missing_required_sets={all_enum: ()},
                    precondition_truth={},
                    subpop_masks={all_enum: mask_all},
                    disjoint_labels=np.asarray([all_enum] * n_cells, dtype=object),
                )
                subpop_evals[bag.bag_key] = BagSubpopEvaluation(
                    bag_key=bag.bag_key,
                    cohort_id=cohort_id,
                    donor_uid=donor_uid,
                    tissue_type=tissue,
                    lesion_uid=bag.lesion_uid,
                    library_uid=lib_uid,
                    lineage=lin,
                    n_lineage_cells=n_cells,
                    gate_axis_cov=1.0,
                    gate_result=gr,
                    subpop_counts={all_enum: n_cells},
                    subpop_proportions={all_enum: 1.0},
                    subpop_eligible_ge_20={all_enum: False},
                    n_subpop_ambiguous=0,
                )

    return dev_bags, subpop_evals, hk200, all_genes, interactions


def test_weighted_cluster_boot_c1_exchangeability_meta_and_c2_routing(tmp_path: Path, repo_root: Path) -> None:
    """Canonical Test 14: cluster boot, Clopper-Pearson, C1/C3 exchangeability, C2 routing, Z_Q(0,0)=0, L-R order, FREEZE_LOCK."""
    # ------------------------------------------------------------------
    # 1. Weighted donor-cluster bootstrap (B=10,000, deterministic), 8-dim metrics, AP=1 on all-LM, & Macro-3 guards
    # ------------------------------------------------------------------
    df_bg = _make_synthetic_pred_df(
        score_shift_lm=1.4, score_shift_norm=-1.2, tau_sens75=0.8, model_name="PairedBgMIL"
    )
    df_mp = _make_synthetic_pred_df(
        score_shift_lm=0.3, score_shift_norm=0.4, tau_sens75=0.1, model_name="MeanPool-Linear"
    )
    df_ab = _make_synthetic_pred_df(
        score_shift_lm=1.4, score_shift_norm=0.9, tau_sens75=0.7, model_name="Paired-ABMIL"
    )

    tum_bg = df_bg[df_bg["tissue_type"].isin(["PT", "LM"])].copy()
    boot1 = donor_cluster_bootstrap_weighted_cis(tum_bg, n_boot=10000, seed_tokens=("canon14",))
    boot2 = donor_cluster_bootstrap_weighted_cis(tum_bg, n_boot=10000, seed_tokens=("canon14",))
    assert boot1 == boot2
    assert 0.0 <= boot1["weighted_auroc_ci_lo"] <= boot1["weighted_auroc_ci_hi"] <= 1.0
    assert 0.0 <= boot1["weighted_ap_ci_lo"] <= boot1["weighted_ap_ci_hi"] <= 1.0
    # Calibration slope & intercept bootstrap 95% CIs (`P1-24`)
    assert math.isfinite(boot1["cal_slope_ci_lo"]) and math.isfinite(boot1["cal_slope_ci_hi"])
    assert boot1["cal_slope_ci_lo"] <= boot1["cal_slope_ci_hi"]
    assert math.isfinite(boot1["cal_intercept_ci_lo"]) and math.isfinite(boot1["cal_intercept_ci_hi"])

    # Mutation Survivor #9 (`P1-14`): 4-donor heterogeneous tumor fixture MUST exhibit non-zero bootstrap spread
    # (kills any mutation that sets every donor multiplicity to 1 on every draw)!
    rows_4d = []
    for d_idx, (pt_s, lm_s) in enumerate(((-2.0, 2.0), (-1.8, 1.8), (-1.5, 1.5), (2.2, -2.2)), start=1):
        for tis_4d, s_4d in (("PT", pt_s), ("LM", lm_s)):
            p_4d = 1.0 / (1.0 + math.exp(-s_4d))
            rows_4d.append(
                {
                    "protocol": "JointDev",
                    "bag_key": f"C::D{d_idx}::{tis_4d}::L1::Myeloid",
                    "cohort_id": "GSE315534",
                    "donor_uid": f"GSE315534::D{d_idx}",
                    "tissue_type": tis_4d,
                    "organ_code": tis_4d,
                    "lesion_uid": f"GSE315534::D{d_idx}::{tis_4d}::L1",
                    "library_uid": f"GSE315534::D{d_idx}::{tis_4d}",
                    "lineage": "Myeloid",
                    "model_name": "PairedBgMIL",
                    "representation": "PCA-32",
                    "is_m2_eligible": True,
                    "is_abstained": False,
                    "s_bar": s_4d,
                    "p_T": p_4d,
                    "y_hat_0": 1 if s_4d >= 0.0 else 0,
                    "y_hat_sens75": 1 if s_4d >= 0.5 else 0,
                    "tau_raw_0": 0.0,
                    "tau_raw_sens75": 0.5,
                }
            )
    boot_4d = donor_cluster_bootstrap_weighted_cis(pd.DataFrame(rows_4d), n_boot=2000, seed_tokens=("het4d",))
    assert boot_4d["weighted_auroc_ci_hi"] == 1.0
    assert (boot_4d["weighted_auroc_ci_hi"] - boot_4d["weighted_auroc_ci_lo"]) > 0.35

    # `P1-11`: Point vs vectorized bootstrap calibration solver agreement on extreme logits!
    p_ext = np.asarray([1e-4, 2e-4, 0.05, 0.20, 0.99, 0.999], dtype=np.float64)
    y_ext = np.asarray([1, 0, 0, 0, 1, 0], dtype=np.int64)
    w_ext = np.ones(6, dtype=np.float64) / 6.0
    p_clip_ext = np.clip(p_ext, 1e-12, 1.0 - 1e-12)
    logits_ext = np.log(p_clip_ext / (1.0 - p_clip_ext))
    pt_slope, pt_int = _fit_calibration_slope_intercept(p_ext, y_ext, w_ext)
    bs_slope, bs_int = _batch_fit_calibration_slope_intercept(
        w_ext[None, :], logits_ext, y_ext.astype(np.float64), p_clip_ext
    )
    assert abs(float(bs_slope[0]) - pt_slope) < 1e-5
    assert abs(float(bs_int[0]) - pt_int) < 1e-5

    m8 = compute_eight_dim_metrics(
        df_bg[df_bg["is_traceable_unique"]].copy(),
        cohort_id="EXT_E1",
        lineage="Myeloid",
        model_name="PairedBgMIL",
        representation="PCA-32",
        train_seconds=12.5,
        trainable_params=1024,
        peak_cpu_rss_mb=256.0,
        n_boot=1000,
    )
    m8["protocol"] = "JointDev"
    assert m8["weighted_auroc"] > 0.85
    assert math.isfinite(m8["cal_slope_ci_lo"]) and math.isfinite(m8["cal_intercept_ci_lo"])
    assert m8["trainable_params"] == 1024
    assert m8["task_b_n_pair"] == 9
    assert m8["n_quartet"] == 5

    # `P1-09`: Technical replicate library on an existing lesion MUST NOT change lesion-level AUROC, normal FP, or C1 Delta_AUROC!
    df_bg_tr = df_bg[df_bg["is_traceable_unique"]].copy()
    df_mp_tr = df_mp[df_mp["is_traceable_unique"]].copy()
    tum_rep_row = df_bg_tr[df_bg_tr["tissue_type"] == "LM"].iloc[[0]].copy()
    tum_rep_row["library_uid"] = str(tum_rep_row["library_uid"].iloc[0]) + "_TECH_REP2"
    tum_rep_row["bag_key"] = str(tum_rep_row["bag_key"].iloc[0]) + "_TECH_REP2"
    norm_rep_row = df_bg_tr[df_bg_tr["tissue_type"] == "NC"].iloc[[0]].copy()
    norm_rep_row["library_uid"] = str(norm_rep_row["library_uid"].iloc[0]) + "_TECH_REP2"
    norm_rep_row["bag_key"] = str(norm_rep_row["bag_key"].iloc[0]) + "_TECH_REP2"
    df_bg_dup = pd.concat([df_bg_tr, tum_rep_row, norm_rep_row], ignore_index=True)
    m8_dup = compute_eight_dim_metrics(
        df_bg_dup,
        cohort_id="EXT_E1",
        lineage="Myeloid",
        model_name="PairedBgMIL",
        representation="PCA-32",
        n_boot=200,
    )
    assert m8_dup["n_bags_predicted"] == m8["n_bags_predicted"] + 2
    assert abs(float(m8_dup["weighted_auroc"]) - float(m8["weighted_auroc"])) < 1e-12
    assert abs(float(m8_dup["norm_lesion_pos_rate_at_0"]) - float(m8["norm_lesion_pos_rate_at_0"])) < 1e-12

    # Missing tau_raw_sens75 MUST yield NaN, NEVER substituting 0.0 (`P1-22`)!
    df_no_tau = df_bg[df_bg["is_traceable_unique"]].drop(columns=["tau_raw_sens75"]).copy()
    df_no_tau.loc[df_no_tau["tissue_type"].isin(["NC", "NL", "LV", "CL", "CA"]), "s_bar"] = 0.25  # >= 0.0, < 0.8!
    df_no_tau.loc[df_no_tau["tissue_type"].isin(["NC", "NL", "LV", "CL", "CA"]), "y_hat_sens75"] = 0
    m8_no_tau = compute_eight_dim_metrics(
        df_no_tau,
        cohort_id="EXT_E1",
        lineage="Myeloid",
        model_name="PairedBgMIL",
        representation="PCA-32",
        n_boot=200,
    )
    assert m8_no_tau["norm_lesion_pos_rate_at_sens75"] == 0.0
    assert math.isnan(m8_no_tau["norm_donor_organ_pos_rate_at_sens75"])

    # All-positive (`LM`-only) stratum MUST return weighted_ap == 1.0 while weighted_auroc is NaN (`P1-25`)!
    all_lm_df = tum_bg[tum_bg["tissue_type"] == "LM"].copy()
    all_lm_df["p_T"] = 0.2
    m8_all_lm = compute_eight_dim_metrics(
        all_lm_df,
        cohort_id="GSE178318",
        lineage="Myeloid",
        model_name="PairedBgMIL",
        representation="PCA-32",
        n_boot=300,
    )
    assert math.isnan(m8_all_lm["weighted_auroc"])
    assert m8_all_lm["weighted_ap"] == 1.0
    assert m8_all_lm["weighted_ap_ci_lo"] == 1.0 and m8_all_lm["weighted_ap_ci_hi"] == 1.0
    assert abs(m8_all_lm["weighted_brier_ci_lo"] - 0.64) < 1e-12

    # Reliability plot output verification
    rel_png = plot_reliability_calibration_curves(
        df_bg[df_bg["is_traceable_unique"]], tmp_path / "reliability_plot.png", stage="M5_FREEZE", repo_root=tmp_path
    )
    assert rel_png.is_file() and rel_png.stat().st_size > 1000

    # 1-lineage input to compute_macro_average_3lineages MUST be marked non-estimable (NEVER AUROC=1.0, `P1-21`)!
    macro_1lin = compute_macro_average_3lineages([m8], pred_df=df_bg[df_bg["is_traceable_unique"]], n_boot=200)
    assert len(macro_1lin) == 1
    assert bool(macro_1lin.iloc[0]["macro_estimable_all_3_lineages"]) is False
    assert int(macro_1lin.iloc[0]["n_lineages_included"]) == 1
    assert math.isnan(float(macro_1lin.iloc[0]["weighted_auroc"]))
    assert math.isnan(float(macro_1lin.iloc[0]["weighted_auroc_ci_lo"]))

    # Complete 3-lineage macro-average: equal-weight coverage + simultaneous paired & normal CIs (`P1-21`)!
    dfs_3lin: List[pd.DataFrame] = []
    m_rows = []
    covs_3 = []
    for lin_i, (lin, shift) in enumerate((("T_NK", 1.4), ("Myeloid", 1.1), ("B_Plasma", 0.9))):
        df_l = _make_synthetic_pred_df(score_shift_lm=shift, score_shift_norm=-1.0, tau_sens75=0.5, model_name="PairedBgMIL")
        df_l = df_l[df_l["is_traceable_unique"]].copy()
        df_l["lineage"] = lin
        df_l["bag_key"] = df_l["bag_key"] + f"::{lin}"
        df_l["cohort_id"] = "EXT_E1"
        df_l["representation"] = "PCA-32"
        # Vary abstention count slightly across lineages so equal-weight coverage != pooled bag-count ratio!
        if lin_i == 2:
            df_l.iloc[0, df_l.columns.get_loc("is_abstained")] = True
        dfs_3lin.append(df_l)
        mr = compute_eight_dim_metrics(
            df_l,
            cohort_id="EXT_E1",
            lineage=lin,
            model_name="PairedBgMIL",
            representation="PCA-32",
            n_boot=400,
        )
        mr["protocol"] = "JointDev"
        m_rows.append(mr)
        covs_3.append(float(mr["coverage_end_to_end"]))
    df_all3 = pd.concat(dfs_3lin, ignore_index=True)
    macro_df = compute_macro_average_3lineages(m_rows, pred_df=df_all3, n_boot=400)
    assert len(macro_df) == 1
    mrow0 = macro_df.iloc[0]
    assert mrow0["lineage"] == "MACRO_AVG_3LINEAGES"
    assert bool(mrow0["macro_estimable_all_3_lineages"]) is True
    assert int(mrow0["n_lineages_included"]) == 3
    assert abs(float(mrow0["coverage_end_to_end"]) - float(np.mean(covs_3))) < 1e-12
    assert 0.0 <= float(mrow0["weighted_auroc_ci_lo"]) <= float(mrow0["weighted_auroc_ci_hi"]) <= 1.0
    assert math.isfinite(float(mrow0["norm_donor_organ_pos_rate_at_0_ci_lo"]))
    assert math.isfinite(float(mrow0["pair_mean_D_T_ci_lo"]))
    assert math.isnan(float(mrow0["task_b_nontie_cp_1s_ub"]))

    # ------------------------------------------------------------------
    # 2. Exact Clopper-Pearson integer intervals + 0/N one-sided 95% upper bound
    # ------------------------------------------------------------------
    lo0, hi0, ub0 = clopper_pearson_ci(0, 12, alpha=0.05)
    assert lo0 == 0.0
    assert abs(hi0 - (1.0 - (0.025 ** (1.0 / 12.0)))) < 1e-12
    assert abs(ub0 - (1.0 - (0.05 ** (1.0 / 12.0)))) < 1e-12

    independent_normals = df_bg_tr[(df_bg_tr["cohort_id"] == "GSE315534") & (df_bg_tr["tissue_type"] == "NC")].copy()
    independent_normals[["s_bar", "tau_raw_0", "tau_raw_sens75", "y_hat_0"]] = [-1.0, 0.0, 0.0, 0]
    normal_metrics = compute_eight_dim_metrics(
        independent_normals, cohort_id="GSE315534", lineage="Myeloid", model_name="PairedBgMIL",
        representation="PCA-32", n_boot=10_000,
    )
    assert normal_metrics["n_norm_donor_organs"] == 3
    assert normal_metrics["norm_donor_organ_pos_rate_at_0_ci_hi"] == clopper_pearson_ci(0, 3)[1]
    assert normal_metrics["norm_donor_any_pos_rate_at_0_cp_1s_ub"] == clopper_pearson_ci(0, 3)[2]

    # ------------------------------------------------------------------
    # 3. C1/C3 Delta_AUROC + hardcoded literal Chung & Romano (2013) null (Survivor #11) + Task B lesion join (`P1-10`)
    # ------------------------------------------------------------------
    c1 = compare_c1_c3_delta_auroc(
        df_bg_tr,
        df_mp_tr,
        comparison_id="C1",
        method_a_name="PairedBgMIL",
        method_b_name="MeanPool-Linear",
        cohort_scope="EXT_E1",
        lineage="Myeloid",
        n_boot=1000,
        stratify_by_source=True,
    )
    c1_dup = compare_c1_c3_delta_auroc(
        df_bg_dup,
        df_mp_tr,
        comparison_id="C1_DUP",
        method_a_name="PairedBgMIL",
        method_b_name="MeanPool-Linear",
        cohort_scope="EXT_E1",
        lineage="Myeloid",
        n_boot=200,
        stratify_by_source=True,
    )
    assert abs(c1_dup.delta_auroc - c1.delta_auroc) < 1e-12  # Replicate-library invariant (`P1-09`)!
    assert c1.n_common_tumor_donors == 9
    assert c1.source_strata_counts == {"GSE225857": 6, "GSE315534": 3}
    assert c1.delta_auroc > 0.0
    assert c1.boot_ci_lo <= c1.delta_auroc <= c1.boot_ci_hi
    # Hardcoded spec literals — kills Survivor #11 (`EQUAL_AUROC_ONLY`)!
    assert (
        c1.permutation_metadata["null_assumption"]
        == "CONDITIONAL_EXCHANGEABILITY_OF_WITHIN_DONOR_PREDICTION_PAIRS"
    )
    assert "Chung & Romano (2013)" in str(c1.permutation_metadata["citation"])
    assert c1.permutation_metadata["exact_under_general_equal_auroc_null"] is False

    # `P1-10`: Two methods scoring identical lesions through DIFFERENT technical libraries (`bag_key` / `library_uid`)!
    df_mp_diff_lib = df_mp_tr.copy()
    df_mp_diff_lib["library_uid"] = df_mp_diff_lib["library_uid"].astype(str) + "_ALT_CAPTURE"
    df_mp_diff_lib["bag_key"] = df_mp_diff_lib["bag_key"].astype(str) + "_ALT_CAPTURE"
    tb_cmp = compare_task_b_common_lesions(
        df_bg_tr,
        df_mp_diff_lib,
        method_a_name="PairedBgMIL",
        method_b_name="MeanPool-Linear",
        n_boot=500,
        seed_tokens=("EXT_E1", "Myeloid", "C1"),
    )
    assert tb_cmp.n_common_paired_donors == 9
    assert tb_cmp.n_common_lesions_total == 18
    assert tb_cmp.boot_diff_dt_ci_lo <= tb_cmp.mean_diff_dt_a_minus_b <= tb_cmp.boot_diff_dt_ci_hi

    # ------------------------------------------------------------------
    # 4. C2 Normal-Donor Routing (`C2-Zero` + `C2-Sens75`, donor-organ CIs, E-MTAB LV/CL/CA & fail-closed guards)
    # ------------------------------------------------------------------
    traceable_6 = frozenset(f"GSE225857::{d}" for d in ("P0107", "P0115", "P0813", "P0920", "P1125", "P1231"))
    c2_rows = compare_c2_normal_fp_dual_working_points(
        df_bg,
        df_ab,
        tau_sens75_a=0.8,
        tau_sens75_b=0.7,
        model_a_name="PairedBgMIL",
        model_b_name="Paired-ABMIL",
        lineage="Myeloid",
        traceable_225857_donors=traceable_6,
        n_boot=500,
    )
    assert {r.working_point for r in c2_rows} == {"C2-Zero", "C2-Sens75"}
    emtab_zero = {r.organ_stratum: r for r in c2_rows if r.working_point == "C2-Zero" and r.cohort_id == "E-MTAB-11536"}
    assert set(emtab_zero.keys()) == {"LV", "CL", "CA"}
    assert emtab_zero["LV"].n_common_normal_donors == 3
    assert emtab_zero["CL"].n_common_normal_donors == 1
    assert emtab_zero["CA"].n_common_normal_donors == 2

    g225_zero = [r for r in c2_rows if r.working_point == "C2-Zero" and r.cohort_id == "GSE225857" and r.organ_stratum == "NC+NL"][0]
    assert g225_zero.n_common_normal_donors == 6
    assert g225_zero.n_common_normal_donor_organs == 11
    assert math.isfinite(g225_zero.model_a_donor_organ_fp_ci_lo)
    assert math.isfinite(g225_zero.delta_donor_organ_fp_ci_lo)

    # Empty traceable_225857_donors MUST fail closed (0 GSE225857 donors admitted, pooled = 3 + 6 = 9, `P0-09`)!
    c2_empty_tr = compare_c2_normal_fp_dual_working_points(
        df_bg, df_ab, tau_sens75_a=0.8, tau_sens75_b=0.7, traceable_225857_donors=frozenset(), n_boot=100
    )
    assert [r for r in c2_empty_tr if r.cohort_id == "GSE225857" and r.n_common_normal_donors > 0] == []
    pool_empty = [r for r in c2_empty_tr if r.working_point == "C2-Zero" and r.organ_stratum == "EXT_E1_NORMAL_POOLED"][0]
    assert pool_empty.n_common_normal_donors == 9

    # Missing E-MTAB-11536 organ_code MUST raise ValueError (`P0-12`)!
    df_bad_emtab = df_bg.copy()
    df_bad_emtab.loc[df_bad_emtab["cohort_id"] == "E-MTAB-11536", "organ_code"] = "NL"
    with pytest.raises(ValueError, match="organ_code"):
        compare_c2_normal_fp_dual_working_points(df_bad_emtab, df_ab, tau_sens75_a=0.8, tau_sens75_b=0.7, n_boot=100)

    # Dropping CL from E-MTAB-11536 MUST still emit the CL organ row with n_common_normal_donors == 0 (`P0-12`)!
    df_no_cl_a = df_bg[df_bg["organ_code"] != "CL"].copy()
    df_no_cl_b = df_ab[df_ab["organ_code"] != "CL"].copy()
    c2_no_cl = compare_c2_normal_fp_dual_working_points(
        df_no_cl_a, df_no_cl_b, tau_sens75_a=0.8, tau_sens75_b=0.7, traceable_225857_donors=traceable_6, n_boot=100
    )
    cl_zero = [r for r in c2_no_cl if r.working_point == "C2-Zero" and r.cohort_id == "E-MTAB-11536" and r.organ_stratum == "CL"][0]
    assert cl_zero.n_common_normal_donors == 0

    # ------------------------------------------------------------------
    # 5. Exact Z_Q(0, 0) == 0.0 & within-lineage candidate nomination
    # ------------------------------------------------------------------
    assert compute_z_q([0.0, 0.0, 0.0, 0.0, 0.0]) == 0.0
    assert compute_z_q_from_mean_sd(0.0, 0.0) == 0.0
    assert compute_z_q([1.0, 1.0, 1.0, 1.0, 1.0]) == math.inf

    hk200 = [f"HK_{i:03d}" for i in range(1, 201)]
    hk400 = [f"HK_{i:03d}" for i in range(1, 401)]
    empty_nom = nominate_candidates_from_records(
        candidates_by_lineage={},
        hk_panel_status=HK_STATUS_INSUFFICIENT,
        hk200_genes=[],
        hk400_genes=[],
    )
    assert empty_nom.m_cand == 0 and empty_nom.status == NOMINATION_STATUS_EMPTY_HK_INSUFFICIENT

    p1_genes = tuple(["SPP1"] + [f"MYE_G{i:02d}" for i in range(2, 31)])
    p2_genes = tuple(f"MYE_H{i:02d}" for i in range(1, 31))
    q5 = ("Q1", "Q2", "Q3", "Q4", "Q5")
    nom_res = nominate_candidates_from_records(
        candidates_by_lineage={
            "Myeloid": [
                CandidateNominationInput(
                    program_id="Myeloid_P02",
                    lineage="Myeloid",
                    subpop_enum="Macrophage_Core",
                    direction=1,
                    top_genes=p2_genes,
                    top_gene_weights={g: 1.0 / 30.0 for g in p2_genes},
                    model_attr_abs_nes=2.5,
                    quartet_donors=q5,
                    quartet_dt_by_donor={d: 1.0 for d in q5},
                    quartet_dn_by_donor={d: 1.0 for d in q5},
                ),
                CandidateNominationInput(
                    program_id="Myeloid_P01",
                    lineage="Myeloid",
                    subpop_enum="All_Myeloid",
                    direction=1,
                    top_genes=p1_genes,
                    top_gene_weights={g: 1.0 / 30.0 for g in p1_genes},
                    model_attr_abs_nes=1.8,
                    quartet_donors=q5,
                    quartet_dt_by_donor={"Q1": 1.0, "Q2": 1.2, "Q3": 1.1, "Q4": 1.3, "Q5": 0.9},
                    quartet_dn_by_donor={d: 0.1 for d in q5},
                ),
            ]
        },
        hk_panel_status=HK_STATUS_OK_400,
        hk200_genes=hk200,
        hk400_genes=hk400,
        expected_top_n=30,
    )
    assert nom_res.m_cand == 1 and nom_res.candidates[0].program_id == "Myeloid_P01"
    assert nom_res.candidates[0].known_225857_lit_dir is True

    # ------------------------------------------------------------------
    # 6. `nominate_lr_family_from_dev()`: exact top-30 order (`P1-26`), Gate 1 pool (`P1-08`), & Dev purity (`P1-09`)
    # ------------------------------------------------------------------
    lr_empty = nominate_lr_family_from_dev(
        nominated_candidates=[],
        dev_bags=[],
        subpop_evals_by_bag_key={},
        hk200_genes=hk200,
        gate_axis_genes=hk200,
        omnipath_interactions=[],
    )
    assert lr_empty.status == LR_STATUS_EMPTY_NO_CANDIDATES and lr_empty.axes == ()

    dev_bags, sub_evals, lr_hk200, lr_gate_genes, lr_inters = _make_synthetic_dev_lr_dataset(
        n_extra_passing_axes=35,
        include_gate_gene_interaction=True,
    )
    lr_res = nominate_lr_family_from_dev(
        nominated_candidates=["All_Myeloid"],
        dev_bags=dev_bags,
        subpop_evals_by_bag_key=sub_evals,
        hk200_genes=lr_hk200,
        gate_axis_genes=lr_gate_genes,
        omnipath_interactions=lr_inters,
    )
    assert lr_res.n_excluded_gate_gene_tautology >= 1
    assert lr_res.truncated_to_max_30 is True
    assert len(lr_res.axes) == MAX_FROZEN_LR_AXES

    # Verify exact descending `(Z_Q_LR, |mu_dev|, -lex_rank(axis_id))` order on the retained 30 axes (`P1-26`)!
    # In `_make_synthetic_dev_lr_dataset`, each `LIG_k::REC_k` produces 3 identical-expression scope pairs
    # (`All_Myeloid->All_Myeloid`, `All_Myeloid->All_T_NK`, `All_T_NK->All_Myeloid`) tied on `(Z_Q, |mu_dev|)`
    # and broken by ascending `axis_id`, while strictly increasing in `k` (`k=35` down to `k=26` -> 10 * 3 = 30 axes)!
    expected_30_ids = [
        f"{s_sc}__{r_sc}__LIG_{k:03d}__REC_{k:03d}"
        for k in range(35, 25, -1)
        for s_sc, r_sc in (
            ("All_Myeloid", "All_Myeloid"),
            ("All_Myeloid", "All_T_NK"),
            ("All_T_NK", "All_Myeloid"),
        )
    ]
    assert [ax.axis_id for ax in lr_res.axes] == expected_30_ids

    # Mutation Survivor #6 (`P1-14` & `P1-08`): Gate 1 `<10%` detection fixture that PASSES Gates 2, 3, and 4
    # if Gate 1 is removed (`1 / 20 == 5% < 10%` nonzero cells on `LM`, `0%` on `PT/NC/NL`, `100%` `REC_001`,
    # 5 quartets, 100% positive concordance, `D_N == 0`), plus sender-only library non-inflation!
    lig1_idx = lr_gate_genes.index("LIG_001")
    rec1_idx = lr_gate_genes.index("REC_001")
    sparse_bags: list[BagExpressionInput] = []
    sparse_evals: dict[str, BagSubpopEvaluation] = {}
    n20 = 20
    for b in dev_bags:
        mat20 = np.zeros((n20, len(lr_gate_genes)), dtype=np.float64)
        mat20[:, :200] = 5.0
        mat20[:, rec1_idx] = 20.0  # 100% detection of REC_001
        if b.tissue_type == "LM":
            # ONLY 1 of 20 cells (`5% < 10%`) has nonzero LIG_001, yet mean expression > PT (`0.0`) so Gates 2-4 ALL pass!
            mat20[0, lig1_idx] = 500.0
        nb = BagExpressionInput(
            cohort_id=b.cohort_id,
            donor_uid=b.donor_uid,
            tissue_type=b.tissue_type,
            lesion_uid=b.lesion_uid,
            library_uid=b.library_uid,
            lineage=b.lineage,
            barcodes=np.asarray([f"{b.library_uid}_{b.lineage}_C{c}" for c in range(n20)], dtype=object),
            genes=b.genes,
            matrix=sp.csr_matrix(mat20),
            value_scale=b.value_scale,
            measured_genes=b.measured_genes,
            is_eligible=False,  # `P1-12`: 20-cell (<50) measurement-valid bag (`ABSTAIN_LOW_CELL_COUNT`)!
            bag_status="ABSTAIN_LOW_CELL_COUNT",
            mask_sha256=b.mask_sha256,
        )
        sparse_bags.append(nb)
        all_sc = "All_Myeloid" if b.lineage == "Myeloid" else "All_T_NK"
        gr20 = SubpopGateResult(
            lineage=b.lineage,
            n_cells=n20,
            marker_results={},
            subpop_status={all_sc: SUBPOP_MEASURABLE},
            missing_required_sets={all_sc: ()},
            precondition_truth={},
            subpop_masks={all_sc: np.ones(n20, dtype=bool)},
            disjoint_labels=np.asarray([all_sc] * n20, dtype=object),
        )
        sparse_evals[nb.bag_key] = BagSubpopEvaluation(
            bag_key=nb.bag_key,
            cohort_id=nb.cohort_id,
            donor_uid=nb.donor_uid,
            tissue_type=nb.tissue_type,
            lesion_uid=nb.lesion_uid,
            library_uid=nb.library_uid,
            lineage=nb.lineage,
            n_lineage_cells=n20,
            gate_axis_cov=1.0,
            gate_result=gr20,
            subpop_counts={all_sc: n20},
            subpop_proportions={all_sc: 1.0},
            subpop_eligible_ge_20={all_sc: True},
            n_subpop_ambiguous=0,
        )
    # Add a huge 500-cell Myeloid-ONLY library (no T_NK receiver bag -> NOT axis-eligible for Myeloid->T_NK!) with 100% LIG_001
    big_n = 500
    big_mat = np.ones((big_n, len(lr_gate_genes)), dtype=np.float64) * 20.0
    sender_only_bag = BagExpressionInput(
        cohort_id="GSE245552",
        donor_uid="GSE245552::P_SENDER_ONLY",
        tissue_type="LM",
        lesion_uid="GSE245552::P_SENDER_ONLY::LM::L1",
        library_uid="GSE245552::P_SENDER_ONLY::LM",
        lineage="Myeloid",
        barcodes=np.asarray([f"SO_C{i}" for i in range(big_n)], dtype=object),
        genes=np.asarray(lr_gate_genes, dtype=object),
        matrix=sp.csr_matrix(big_mat),
        value_scale="raw_counts",
        measured_genes=frozenset(lr_gate_genes),
        is_eligible=True,
        bag_status="ELIGIBLE",
        mask_sha256="d" * 64,
    )
    sparse_bags.append(sender_only_bag)
    so_gr = SubpopGateResult(
        lineage="Myeloid",
        n_cells=big_n,
        marker_results={},
        subpop_status={"All_Myeloid": SUBPOP_MEASURABLE},
        missing_required_sets={"All_Myeloid": ()},
        precondition_truth={},
        subpop_masks={"All_Myeloid": np.ones(big_n, dtype=bool)},
        disjoint_labels=np.asarray(["All_Myeloid"] * big_n, dtype=object),
    )
    sparse_evals[sender_only_bag.bag_key] = BagSubpopEvaluation(
        bag_key=sender_only_bag.bag_key,
        cohort_id="GSE245552",
        donor_uid="GSE245552::P_SENDER_ONLY",
        tissue_type="LM",
        lesion_uid=sender_only_bag.lesion_uid,
        library_uid=sender_only_bag.library_uid,
        lineage="Myeloid",
        n_lineage_cells=big_n,
        gate_axis_cov=1.0,
        gate_result=so_gr,
        subpop_counts={"All_Myeloid": big_n},
        subpop_proportions={"All_Myeloid": 1.0},
        subpop_eligible_ge_20={"All_Myeloid": True},
        n_subpop_ambiguous=0,
    )
    lr_gate1_check = nominate_lr_family_from_dev(
        nominated_candidates=["All_Myeloid"],
        dev_bags=sparse_bags[:-1],
        subpop_evals_by_bag_key=sparse_evals,
        hk200_genes=lr_hk200,
        gate_axis_genes=lr_gate_genes,
        omnipath_interactions=[OmniPathInteraction(ligand_genes=("LIG_001",), receptor_genes=("REC_001",))],
    )
    assert len(lr_gate1_check.axes) == 0  # Rejected ONLY by Gate 1 (`5% < 10%`); kills Survivor #6!
    cross_lineage = nominate_lr_family_from_dev(
        nominated_candidates=["All_Myeloid", "All_T_NK"],
        dev_bags=sparse_bags,
        subpop_evals_by_bag_key=sparse_evals,
        hk200_genes=lr_hk200,
        gate_axis_genes=lr_gate_genes,
        omnipath_interactions=[OmniPathInteraction(ligand_genes=("LIG_001",), receptor_genes=("REC_001",))],
    )
    assert all(axis.sender_lineage == axis.receiver_lineage == "Myeloid" for axis in cross_lineage.axes)

    # The four technical libraries on LM L1 and single library on LM L2 have
    # equal influence by lesion. Library weighting would reverse the Dev245 mean.
    rep_lr_bags: list[BagExpressionInput] = []
    rep_lr_evals: dict[str, BagSubpopEvaluation] = {}

    def _add_rep_lr_lib(
        cid_r: str,
        du_r: str,
        tis_r: str,
        les_r: str,
        lib_r: str,
        *,
        mode_r: str,
    ) -> None:
        m_r = np.zeros((n20, len(lr_gate_genes)), dtype=np.float64)
        m_r[:, :200] = 10.0  # sum_hk = 2000
        if mode_r == "low_rep":
            m_r[:2, lig1_idx] = 1.0
            m_r[:2, rec1_idx] = 1.0
        elif mode_r == "high_l2":
            m_r[:, lig1_idx] = 16.0
            m_r[:, rec1_idx] = 16.0
        elif mode_r == "q_lm":
            m_r[:, lig1_idx] = 12.0  # score > PT (4.0)
            m_r[:, rec1_idx] = 12.0
        else:
            m_r[:, lig1_idx] = 4.0
            m_r[:, rec1_idx] = 4.0
        for lin_r, sc_r in (("Myeloid", "All_Myeloid"), ("T_NK", "All_T_NK")):
            b_r = BagExpressionInput(
                cohort_id=cid_r,
                donor_uid=du_r,
                tissue_type=tis_r,
                lesion_uid=les_r,
                library_uid=lib_r,
                lineage=lin_r,
                barcodes=np.asarray([f"{lib_r}_{lin_r}_C{c}" for c in range(n20)], dtype=object),
                genes=np.asarray(lr_gate_genes, dtype=object),
                matrix=sp.csr_matrix(m_r),
                value_scale="raw_counts",
                measured_genes=frozenset(lr_gate_genes),
                is_eligible=False,  # 20 cells (<50) -> `ABSTAIN_LOW_CELL_COUNT` (`P1-12`)!
                bag_status="ABSTAIN_LOW_CELL_COUNT",
                mask_sha256="c" * 64,
            )
            rep_lr_bags.append(b_r)
            gr_r = SubpopGateResult(
                lineage=lin_r,
                n_cells=n20,
                marker_results={},
                subpop_status={sc_r: SUBPOP_MEASURABLE},
                missing_required_sets={sc_r: ()},
                precondition_truth={},
                subpop_masks={sc_r: np.ones(n20, dtype=bool)},
                disjoint_labels=np.asarray([sc_r] * n20, dtype=object),
            )
            rep_lr_evals[b_r.bag_key] = BagSubpopEvaluation(
                bag_key=b_r.bag_key,
                cohort_id=cid_r,
                donor_uid=du_r,
                tissue_type=tis_r,
                lesion_uid=les_r,
                library_uid=lib_r,
                lineage=lin_r,
                n_lineage_cells=n20,
                gate_axis_cov=1.0,
                gate_result=gr_r,
                subpop_counts={sc_r: n20},
                subpop_proportions={sc_r: 1.0},
                subpop_eligible_ge_20={sc_r: True},
                n_subpop_ambiguous=0,
            )

    for p_i in range(1, 4):
        du_p = f"GSE245552::PR{p_i}"
        _add_rep_lr_lib("GSE245552", du_p, "PT", f"{du_p}::PT::L1", f"{du_p}::PT_LIB", mode_r="base")
        for r_k in range(1, 5):
            _add_rep_lr_lib("GSE245552", du_p, "LM", f"{du_p}::LM::L1", f"{du_p}::LM_L1_REP{r_k}", mode_r="low_rep")
        _add_rep_lr_lib("GSE245552", du_p, "LM", f"{du_p}::LM::L2", f"{du_p}::LM_L2_LIB", mode_r="high_l2")
    for q_i in range(1, 6):
        du_q = f"GSE164522::QR{q_i}"
        for tis_q in ("PT", "LM", "NC", "NL"):
            _add_rep_lr_lib(
                "GSE164522",
                du_q,
                tis_q,
                f"{du_q}::{tis_q}::L1",
                f"{du_q}::{tis_q}_LIB",
                mode_r="q_lm" if tis_q == "LM" else "base",
            )
    lr_rep_check = nominate_lr_family_from_dev(
        nominated_candidates=["All_Myeloid"],
        dev_bags=rep_lr_bags,
        subpop_evals_by_bag_key=rep_lr_evals,
        hk200_genes=lr_hk200,
        gate_axis_genes=lr_gate_genes,
        omnipath_interactions=[OmniPathInteraction(ligand_genes=("LIG_001",), receptor_genes=("REC_001",))],
    )
    assert len(lr_rep_check.axes) == 3
    expected_dev245 = (0.1 * 10_000 / 2002 + 16 * 10_000 / 2032) / 2 - 4 * 10_000 / 2008
    for axis in lr_rep_check.axes:
        assert axis.mean_245_raw == pytest.approx(expected_dev245, abs=1e-12)

    # Dev cohort purity (`P1-09`) & max_axes ceiling (`<= 30`)
    bad_ext_bag = BagExpressionInput(
        cohort_id="GSE315534",
        donor_uid="GSE315534::P1",
        tissue_type="LM",
        lesion_uid="L1",
        library_uid="LIB1",
        lineage="Myeloid",
        barcodes=dev_bags[0].barcodes,
        genes=dev_bags[0].genes,
        matrix=dev_bags[0].matrix,
        value_scale="raw_counts",
        measured_genes=dev_bags[0].measured_genes,
        is_eligible=True,
        bag_status="ELIGIBLE",
        mask_sha256="e" * 64,
    )
    with pytest.raises(ValueError, match="non-Dev cohort"):
        nominate_lr_family_from_dev(
            nominated_candidates=["All_Myeloid"],
            dev_bags=[bad_ext_bag],
            subpop_evals_by_bag_key={},
            hk200_genes=lr_hk200,
            gate_axis_genes=lr_gate_genes,
            omnipath_interactions=[],
        )
    with pytest.raises(ValueError, match="max_axes"):
        nominate_lr_family_from_dev(
            nominated_candidates=["All_Myeloid"],
            dev_bags=[],
            subpop_evals_by_bag_key={},
            hk200_genes=lr_hk200,
            gate_axis_genes=lr_gate_genes,
            omnipath_interactions=[],
            max_axes=31,
        )

    # ------------------------------------------------------------------
    # 7. Hardened FREEZE_LOCK.json issuer (`P0-01`, `P1-05`): rejects `{}` M3 JSONs, unloadable bundles, & incomplete power grids!
    # ------------------------------------------------------------------
    with pytest.raises(ValueError, match="strictly forbidden on the canonical repository root"):
        build_and_verify_freeze_lock(repo_root, run_live_verify_stage=False, allow_synthetic_test_fixture=True)

    iso = tmp_path / "iso_freeze_repo"
    m5_dir = iso / "artifacts" / "m5"
    m5_dir.mkdir(parents=True)
    (iso / "artifacts" / "m0").mkdir(parents=True)
    (iso / "artifacts" / "m3").mkdir(parents=True)
    (iso / "configs").mkdir(parents=True)
    for rel_g in (
        "configs/gate_axis_g_gate.txt",
        "configs/frozen_lineage_gate.yaml",
        "configs/frozen_subpop_gates.yaml",
        "configs/static_exposure_ledger.json",
        "configs/datasets_v2.yaml",
    ):
        shutil.copyfile(repo_root / rel_g, iso / rel_g)
    (iso / "artifacts" / "m0" / "external_feasibility_gate.json").write_text(
        json.dumps({"gate_decision": {"level1_structurally_reachable": True}}), encoding="utf-8"
    )

    # `P1-05`: Malformed `{}` M3 artifacts MUST raise ValueError (never silently produce `m_cand=0`)!
    (iso / "artifacts" / "m3" / "hk_reference_panels.json").write_text("{}", encoding="utf-8")
    (iso / "artifacts" / "m3" / "m3_discovered_programs.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="hk_reference_panels.json"):
        nominate_candidates_from_m3(iso, stage="M5_FREEZE")

    (m5_dir / "m5_stage_verification.json").write_text(
        json.dumps(
            {
                "stage": "M5_FREEZE",
                "passed": True,
                "required_test_ids": list(M5_REQUIRED_TEST_IDS),
                "total_tests": len(M5_REQUIRED_TEST_IDS),
                "passed_tests": len(M5_REQUIRED_TEST_IDS),
                "failed_tests": 0,
                "error_tests": 0,
                "skipped_tests": 0,
                "pytest_returncode": 0,
                "missing_canonical_tests": [],
                "missing_files": [],
                "placeholder_findings": [],
                "zero_collected_files": [],
            }
        ),
        encoding="utf-8",
    )
    (m5_dir / "nominated_candidates.json").write_text(json.dumps(nom_res.to_dict()), encoding="utf-8")
    (m5_dir / "frozen_lr_family.json").write_text(json.dumps(lr_res.to_dict()), encoding="utf-8")

    # Empty bundles=[] MUST be rejected (`P0-01`)!
    (m5_dir / "deployed_models_manifest.json").write_text(json.dumps({"bundles": []}), encoding="utf-8")
    (m5_dir / "power_simulation_2d.json").write_text(json.dumps({"m_cand_primary": 1, "scenarios": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="bundles"):
        build_and_verify_freeze_lock(iso, run_live_verify_stage=False, allow_synthetic_test_fixture=True)

    # `P0-01`: Unloadable dummy bundle (`b"weights"`) MUST be rejected by `load_predictor_bundle` inside lock builder!
    bdir_bad = m5_dir / "deployed_models" / "JointDev" / "PCA-32" / "PairedBgMIL" / "Myeloid"
    bdir_bad.mkdir(parents=True)
    (bdir_bad / "bundle_manifest.json").write_text(json.dumps({"status": "OK"}), encoding="utf-8")
    (bdir_bad / "member_0_weights.pt").write_bytes(b"weights")
    s_one = simulate_single_power_scenario(
        distribution="bivariate_normal", delta_t=1.0, delta_n_ratio=0.0, rho=0.0, eta=0.10, n_sims=100, m_cand_primary=1
    )
    (m5_dir / "power_simulation_2d.json").write_text(
        json.dumps({"schema_version": "2.7.0", "m_cand_primary": 1, "n_simulations": 100, "scenarios": [s_one.to_dict()]}),
        encoding="utf-8",
    )
    (m5_dir / "deployed_models_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "2.7.0",
                "protocols": ["JointDev"],
                "representations": ["PCA-32"],
                "model_arms": ["PairedBgMIL"],
                "bundles": [
                    {
                        "protocol": "JointDev",
                        "representation": "PCA-32",
                        "model_name": "PairedBgMIL",
                        "lineage": "Myeloid",
                        "status": "OK",
                        "bundle_rel_dir": bdir_bad.relative_to(iso).as_posix(),
                        "bundle_manifest_rel_path": (bdir_bad / "bundle_manifest.json").relative_to(iso).as_posix(),
                        "tau_raw_0": 0.0,
                        "tau_raw_sens75": 0.25,
                    },
                    *[
                        {
                            "protocol": "JointDev",
                            "representation": "PCA-32",
                            "model_name": "PairedBgMIL",
                            "lineage": lin_ab,
                            "status": MODEL_STATUS_DEGENERATE,
                        }
                        for lin_ab in ("T_NK", "B_Plasma")
                    ],
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises((KeyError, ValueError)):
        build_and_verify_freeze_lock(iso, run_live_verify_stage=False, allow_synthetic_test_fixture=True)

    # `P0-01`: Power report missing outcome columns or `n_simulations != 10000` on canonical grid MUST fail!
    bad_power = {"m_cand_primary": 1, "n_simulations": 1, "scenarios": [{"n_sims": 1, "m_cand_primary": 1}]}
    with pytest.raises(ValueError, match="requires n_simulations == 10000"):
        verify_m5_power_simulation_report(bad_power, expected_m_cand=1)
    with pytest.raises(ValueError, match="required calculated power outcome"):
        verify_m5_power_simulation_report(bad_power, expected_m_cand=1, require_full_protocol_grid=False)

    # Fit a genuine loadable `PCA-32` `PairedBgMIL` bundle + `MODEL_NE_DEGENERATE_INNER_OR_OOF` abstentions -> lock succeeds!
    shutil.rmtree(bdir_bad)
    mini_genes = [f"G_{i:03d}" for i in range(40)]
    mini_bags = [
        BagExpressionInput(
            cohort_id="GSE164522",
            donor_uid=f"GSE164522::MD{d_k:02d}",
            tissue_type=tis_k,
            lesion_uid=f"GSE164522::MD{d_k:02d}::{tis_k}::L1",
            library_uid=f"GSE164522::MD{d_k:02d}::{tis_k}",
            lineage="Myeloid",
            barcodes=np.asarray([f"MD{d_k}_{tis_k}_{c}" for c in range(20)], dtype=object),
            genes=np.asarray(mini_genes, dtype=object),
            matrix=sp.csr_matrix(
                np.full((20, 40), 12 if tis_k == "LM" else 2, dtype=np.int32)
            ),
            value_scale="raw_counts",
            measured_genes=frozenset(mini_genes),
            is_eligible=True,
            bag_status="ELIGIBLE",
            mask_sha256="f" * 64,
        )
        for d_k in range(10)
        for tis_k in ("PT", "LM", "NC", "NL")
    ]
    real_mini_pred = fit_predictor(
        mini_bags,
        model_name="PairedBgMIL",
        representation="PCA-32",
        gamma_grid=[HyperparamGamma(0.25, 0.25, 0.25, 0.0, 1e-2)],
        n_hvg=32,
        n_components=4,
        allow_dim_reduction=True,
        n_steps=2,
        proj_dim=4,
        attn_dim=4,
        train_device="cpu",
    )
    bdir_ok = m5_dir / "deployed_models" / "JointDev" / "PCA-32" / "PairedBgMIL" / "Myeloid"
    bman_ok = save_predictor_bundle(real_mini_pred, bdir_ok, lineage="Myeloid", stage="M5_FREEZE", repo_root=iso)
    bundles_fixture = [
        {
            "protocol": "JointDev",
            "representation": "PCA-32",
            "model_name": "PairedBgMIL",
            "deployment_arm_name": "PairedBgMIL",
            "underlying_architecture": "PairedBgMIL",
            "lineage": "Myeloid",
            "status": "OK",
            "bundle_rel_dir": bdir_ok.relative_to(iso).as_posix(),
            "bundle_manifest_rel_path": bman_ok.relative_to(iso).as_posix(),
            "tau_raw_0": float(real_mini_pred.tau_raw_0),
            "tau_raw_sens75": float(real_mini_pred.tau_raw_sens75),
        },
        *[
            {
                "protocol": "JointDev",
                "representation": "PCA-32",
                "model_name": "PairedBgMIL",
                "lineage": lin_ab,
                "status": MODEL_STATUS_DEGENERATE,
            }
            for lin_ab in ("T_NK", "B_Plasma")
        ],
    ]
    (m5_dir / "deployed_models_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "2.7.0",
                "protocols": ["JointDev"],
                "representations": ["PCA-32"],
                "model_arms": ["PairedBgMIL"],
                "bundles": bundles_fixture,
            }
        ),
        encoding="utf-8",
    )

    lock_res = build_and_verify_freeze_lock(iso, run_live_verify_stage=False, allow_synthetic_test_fixture=True)
    assert lock_res.lock_path.is_file()
    validated = validate_freeze_lock(iso)
    verify_m6_unsealing_bound_inputs(iso, validated, stage="M6")

    # Post-freeze tamper on bound M0 gate MUST trigger both validate_freeze_lock and verify_m6_unsealing_bound_inputs (`P1-03`)!
    (iso / "artifacts" / "m0" / "external_feasibility_gate.json").write_text(
        json.dumps({"gate_decision": {"level1_structurally_reachable": False}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="TAMPER DETECTED"):
        verify_m6_unsealing_bound_inputs(iso, validated, stage="M6")
    with pytest.raises(FirewallViolationError, match="SHA-256 mismatch"):
        validate_freeze_lock(iso)


def test_power_simulator_2d_exact_holm_lognormal_copula_and_m0_empty_family() -> None:
    """Verify exact binomial survival, exact step-down Holm (`P0-13`, Survivor #2), `M_cand=0 -> 0.0`, and calibrated lognormal `rho` (`P1-11`)."""
    exact_p = analytical_binomial_quartet_estimability(5, 0.20, min_q=3)
    assert abs(exact_p - 0.33415759257042693) < 1e-12

    # Exact step-down Holm batch MUST match M6 `holm_bonferroni_full_family` on `(1/128, 3/128, 1.0)` (`P0-13`)!
    raw_vec = [1.0 / 128.0, 3.0 / 128.0, 1.0]
    m6_holm = holm_bonferroni_full_family(raw_vec)
    sim_holm = apply_exact_family_holm_batch(np.asarray([raw_vec], dtype=np.float64))[0].tolist()
    assert np.allclose(sim_holm, m6_holm, atol=1e-15)
    assert abs(sim_holm[1] - 0.046875) < 1e-15  # 2 * 3/128 = 0.046875 < 0.05 (NOT 3 * 3/128 = 0.0703125!)

    # Empty biological family `m_cand_primary == 0` MUST report exact `0.0` primary family power (`P0-13`)!
    s_empty = simulate_single_power_scenario(
        distribution="bivariate_normal",
        delta_t=1.5,
        delta_n_ratio=0.0,
        rho=0.0,
        eta=0.10,
        n_sims=300,
        m_cand_primary=0,
    )
    assert s_empty.m_cand_primary == 0
    assert s_empty.p_f1_holm_primary_pass == 0.0
    assert s_empty.p_family_any_level1_primary == 0.0
    assert s_empty.p_joint_level1_primary == 0.0

    # Determinism, exact binomial quartet survival, AND strict step-down Holm > `M*p` first-rank bound (kills Survivor #2!)
    s1 = simulate_single_power_scenario(
        distribution="bivariate_normal", delta_t=1.0, delta_n_ratio=0.0, rho=0.3, eta=0.20, n_sims=2000
    )
    s2 = simulate_single_power_scenario(
        distribution="bivariate_normal", delta_t=1.0, delta_n_ratio=0.0, rho=0.3, eta=0.20, n_sims=2000
    )
    assert s1 == s2
    assert abs(s1.empirical_p_f2_estimable - exact_p) < 0.04

    s_step = simulate_single_power_scenario(
        distribution="bivariate_normal", delta_t=1.2, delta_n_ratio=0.0, rho=0.0, eta=0.0, n_sims=3000
    )
    assert s_step.p_f1_holm_m2_pass > s_step.p_f1_first_rank_bound_m2
    assert s_step.p_f1_holm_m3_pass > s_step.p_f1_first_rank_bound_m3

    # Calibrated Gaussian copula for right-skewed lognormal achieves target effect-scale `rho == 0.3` (`P1-11`)!
    r_lat = calibrate_lognormal_latent_rho(0.3)
    assert r_lat > 0.32  # ~0.327086 > 0.30!
    s_lognorm = simulate_single_power_scenario(
        distribution="right_skewed_lognormal",
        delta_t=1.5,
        delta_n_ratio=0.25,
        rho=0.3,
        eta=0.10,
        n_sims=4000,
    )
    assert abs(s_lognorm.latent_copula_rho - r_lat) < 1e-12
    assert abs(s_lognorm.empirical_effect_corr - 0.3) < 0.025


def test_parallel_power_and_external_bootstrap_preserve_results(repo_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(repo_root))
    from scripts.m6_unseal_and_evaluate_external import _compute_m6_metric_job

    jobs = []
    for arm in ("PairedBgMIL", "MeanPool-Linear"):
        frame = _make_synthetic_pred_df(
            score_shift_lm=1.0, score_shift_norm=-0.4, tau_sens75=-0.1, model_name=arm,
        )
        jobs.append((frame, "JointDev", dict(
            cohort_id="EXT_E1", lineage="Myeloid", model_name=arm, representation="PCA-32",
            n_boot=10_000, stratify_by_source=True, boot_seed_tokens=("JointDev", "EXT_E1"),
        )))
    power_opts = dict(n_sims=10_000, m_cand_primary=0, delta_t_grid=(1.0,),
                      delta_n_ratios=(0.0,), rho_grid=(0.0,), eta_grid=(0.1,))
    serial_power = run_power_simulation_2d(**power_opts)
    serial_metrics = list(map(_compute_m6_metric_job, jobs))
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn")) as pool:
        parallel_power = run_power_simulation_2d(**power_opts, executor=pool)
        parallel_metrics = list(pool.map(_compute_m6_metric_job, jobs))

    assert parallel_power.scenarios == serial_power.scenarios
    assert all(s.p_family_any_level1_primary == 0.0 for s in parallel_power.scenarios)
    assert json.dumps(parallel_metrics, sort_keys=True) == json.dumps(serial_metrics, sort_keys=True)


def test_parallel_deployment_fit_preserves_predictors(
    tmp_path: Path, repo_root: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(repo_root))
    from scripts.m5_freeze_models_and_candidates import _fit_deployed_models_for_m5

    genes = tuple(f"G{i:03d}" for i in range(520))
    rng = make_numpy_rng("m5_parallel_fit_test")
    donors = [f"GSE164522::DT{i}" for i in range(5)]
    bags = []
    for donor in donors:
        for tissue in ("PT", "LM"):
            library = f"{donor}::{tissue}"
            counts = rng.poisson(2, size=(60, len(genes)))
            counts[:, 0] += 12 if tissue == "LM" else 0
            bags.append(BagExpressionInput(
                cohort_id="GSE164522", donor_uid=donor, tissue_type=tissue, lesion_uid=library,
                library_uid=library, lineage="Myeloid",
                barcodes=np.asarray([f"{library}::C{i}" for i in range(len(counts))], dtype=object),
                genes=np.asarray(genes, dtype=object), matrix=sp.csr_matrix(counts), value_scale="raw_counts",
                measured_genes=frozenset(genes), is_eligible=True, bag_status="ELIGIBLE", mask_sha256="1" * 64,
            ))
    kwargs = dict(
        repo_root=tmp_path, all_bags_by_lineage={"Myeloid": bags}, protocol_donor_rosters={"JointDev": donors},
        protocols=("JointDev",), representations=("PCA-32",), n_steps=1, train_device="cpu",
        scgpt_pretrained_dir=None, mmap_cache_dir=None, verify_m4_scgpt_manifest=False, stage="M5_FREEZE",
    )
    manifests = []
    for workers in (1, 2):
        manifest, _, _ = _fit_deployed_models_for_m5(
            out_dir=tmp_path / "artifacts" / f"fits_{workers}", n_workers=workers, **kwargs,
        )
        assert manifest["n_bundles_ok"] == 4
        manifests.append([(r["model_name"], r["status"], r.get("predictor_sha256")) for r in manifest["bundles"]])
    assert manifests[0] == manifests[1]


def test_m6_protocol_shards_reconcile_exact_frozen_coverage(
    tmp_path: Path, repo_root: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(repo_root))
    from scripts.m6_unseal_and_evaluate_external import _verify_scgpt_protocol_shards

    bundle = tmp_path / "dev-bound.tar"
    bundle.write_bytes(b"synthetic M6 bundle")
    bundle_sha = hashlib.sha256(bundle.read_bytes()).hexdigest()
    bundles = []
    shards = []
    for protocol, score in (("JointDev", 0.0), ("Dev245", 0.3)):
        frozen = dict(protocol=protocol, representation="scGPT-512", model_name="PairedBgMIL", lineage="Myeloid")
        bundles.append(frozen)
        parquet, report, parity = (tmp_path / f"{protocol}.{ext}" for ext in ("parquet", "report.json", "parity.json"))
        pd.DataFrame([{**frozen, "bag_key": "E1-bag", "cohort_id": "GSE315534", "s_bar": score}]).to_parquet(parquet)
        parity.write_text(json.dumps(dict(overall_pass=True, device="cuda:0", freeze_lock_sha256="locked", bundle_sha256=bundle_sha)))
        report.write_text(json.dumps(dict(
            protocols=[protocol], device="cuda:0", parity_overall_pass=True, gse335552_excluded=True,
            fp32_config=dict(cuda_matmul_allow_tf32=False, cudnn_allow_tf32=False), freeze_lock_sha256="locked",
            deployed_models_manifest_sha256="models", external_bags_index_sha256="bags", bundle_sha256=bundle_sha,
            parity_report_sha256=hashlib.sha256(parity.read_bytes()).hexdigest(),
            predictions_parquet_sha256=hashlib.sha256(parquet.read_bytes()).hexdigest(),
        )))
        shards.append((parquet, report, parity))
    kwargs = dict(
        frozen_protocols={"JointDev", "Dev245"}, bundle_tar=bundle, ok_bundles=bundles, repo_root=tmp_path,
        expected_lock_sha="locked", expected_dep_man_sha="models", expected_bags_idx_sha="bags",
        bags_by_lineage={"Myeloid": [SimpleNamespace(bag_key="E1-bag")]}, allow_missing_scgpt_for_test=False,
    )
    frame, reports = _verify_scgpt_protocol_shards(shards, **kwargs)
    assert frame["s_bar"].to_numpy(dtype=np.float64).tobytes() == np.asarray([0.0, 0.3]).tobytes()
    assert set(reports) == {"JointDev", "Dev245"}
    with pytest.raises(ValueError, match="Missing scGPT protocol shards"):
        _verify_scgpt_protocol_shards(shards[:1], **kwargs)
    with pytest.raises(ValueError, match="overlapping protocols"):
        _verify_scgpt_protocol_shards([shards[0], shards[0]], **kwargs)


def test_m5_m6_scripts_sandbox_guard_ast_hygiene_and_colab_spatial_exclusion(
    repo_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify M5/M6 modules have 0 bare open(), 0 determinism/leakage AST violations, & sandbox/roster guards (`P0-02`, `P1-03`, `P1-04`, `P1-05`)."""
    owned_files = [
        repo_root / "src" / "crlm_v2" / "freeze" / "__init__.py",
        repo_root / "src" / "crlm_v2" / "freeze" / "candidate_nominator.py",
        repo_root / "src" / "crlm_v2" / "freeze" / "lr_family_nominator.py",
        repo_root / "src" / "crlm_v2" / "freeze" / "power_simulator_2d.py",
        repo_root / "src" / "crlm_v2" / "freeze" / "freeze_lock_builder.py",
        repo_root / "src" / "crlm_v2" / "evaluation" / "__init__.py",
        repo_root / "src" / "crlm_v2" / "evaluation" / "confirmatory_scorer.py",
        repo_root / "src" / "crlm_v2" / "evaluation" / "branched_waterfall.py",
        repo_root / "src" / "crlm_v2" / "evaluation" / "stats_f1_f2.py",
        repo_root / "src" / "crlm_v2" / "evaluation" / "evidence_tree.py",
        repo_root / "src" / "crlm_v2" / "evaluation" / "method_comparisons.py",
        repo_root / "src" / "crlm_v2" / "evaluation" / "metrics_eight_dims.py",
        repo_root / "scripts" / "m5_freeze_models_and_candidates.py",
        repo_root / "scripts" / "m6_unseal_and_evaluate_external.py",
        repo_root / "scripts" / "m6_external_colab_worker.py",
    ]
    for fp in owned_files:
        assert fp.is_file(), f"Missing owned file: {fp}"
        tree = ast.parse(fp.read_text(encoding="utf-8"), filename=str(fp))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id == "open":
                    raise AssertionError(f"Prohibited bare open() in {fp}:{node.lineno}")
                if isinstance(node.func, ast.Attribute) and node.func.attr in {
                    "read_text",
                    "write_text",
                    "read_bytes",
                    "write_bytes",
                }:
                    raise AssertionError(f"Prohibited .{node.func.attr}() in {fp}:{node.lineno}")

    assert scan_source_tree_for_determinism_violations(owned_files) == []
    assert scan_codebase_for_leakage_violations(owned_files) == []

    m5_mod = _load_script_module(repo_root / "scripts" / "m5_freeze_models_and_candidates.py", "_test_m5_script")
    m6_mod = _load_script_module(repo_root / "scripts" / "m6_unseal_and_evaluate_external.py", "_test_m6_script")
    colab_mod = _load_script_module(repo_root / "scripts" / "m6_external_colab_worker.py", "_test_m6_colab_worker")

    # Explicitly clear inherited sandbox env vars (`P0-02`) so this negative check works inside `M5_FREEZE` verify_stage!
    monkeypatch.delenv("CRLM_SANDBOX_ACTIVE", raising=False)
    monkeypatch.delenv("CRLM_SANDBOX_STAGE", raising=False)

    with pytest.raises(SandboxIsolationError):
        m5_mod.run_m5_freeze_pipeline(tmp_path)
    with pytest.raises(SandboxIsolationError):
        m6_mod.evaluate_external_suite(tmp_path, bags_by_lineage={}, subpop_evals_by_bag_key={})

    # Wrong stage env var MUST also raise SandboxIsolationError (and block M6 Colab worker `P0-04`)!
    monkeypatch.setenv("CRLM_SANDBOX_ACTIVE", "1")
    monkeypatch.setenv("CRLM_SANDBOX_STAGE", "M4_TIER0_TIER1")
    with pytest.raises(SandboxIsolationError):
        m5_mod.run_m5_freeze_pipeline(tmp_path)
    with pytest.raises(SandboxIsolationError):
        m6_mod.evaluate_external_suite(tmp_path, bags_by_lineage={}, subpop_evals_by_bag_key={})
    with pytest.raises(RuntimeError, match="CRLM_SANDBOX_STAGE"):
        colab_mod.assert_m6_colab_boundary_and_freeze_lock([], work_root=tmp_path, allow_local_test_paths=True)

    # `P1-04`: Removing a single `(library_uid, "Myeloid")` record MUST fail `_reconcile_frozen_donor_rosters`!
    joint_26 = [f"GSE245552::D_{i:02d}" if i < 16 else f"GSE164522::D_{i:02d}" for i in range(26)]
    dev245_16 = [d for d in joint_26 if d.startswith("GSE245552::")]
    splits_26 = {
        "n_libraries_total": 27,
        "protocols": {
            "JointDev_5Fold": {"donors": joint_26},
            "Dev245_5Fold": {"donors": dev245_16},
        },
        "library_manifest": [{"library_uid": f"LIB_{i:02d}"} for i in range(27)],
    }
    m2_bags_26 = [
        BagExpressionInput(
            cohort_id=d_u.split("::")[0],
            donor_uid=d_u,
            tissue_type="LM",
            lesion_uid=f"{d_u}::LM::L1",
            library_uid=f"LIB_{i:02d}",
            lineage=lin,
            barcodes=np.asarray([f"BC_{i}_{lin}"], dtype=object),
            genes=np.asarray(["G1"], dtype=object),
            matrix=sp.csr_matrix(np.ones((1, 1), dtype=np.int32)),
            value_scale="raw_counts",
            measured_genes=frozenset({"G1"}),
            is_eligible=True,
            bag_status="ELIGIBLE",
            mask_sha256="0" * 64,
        )
        for i, d_u in enumerate([*joint_26, joint_26[0]])
        for lin in CANONICAL_LINEAGES
    ]
    m5_mod._reconcile_frozen_donor_rosters(splits_26, m2_bags_26)
    m2_bags_drop1 = [b for b in m2_bags_26 if not (b.library_uid == "LIB_00" and b.lineage == "Myeloid")]
    with pytest.raises(ValueError, match="LIB_00.*Myeloid"):
        m5_mod._reconcile_frozen_donor_rosters(splits_26, m2_bags_drop1)

    # `P1-05`: Missing empirical lineage stratum in `dev_attrition_rehearsal.csv` MUST fail `_extract_empirical_dev_etas`!
    attrition_csv = tmp_path / "attrition.csv"
    attrition_csv.write_text(
        "cohort_scope,lineage,entry_type,subpop_enum,empirical_tissue_attrition_eta,level1_clinical_donor_tissues\n"
        "ALL_DEV,Myeloid,SUBPOP_BASELINE,All_Myeloid,0.2,10\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing required ALL_DEV stratum"):
        m5_mod._extract_empirical_dev_etas(attrition_csv, stage="M5_FREEZE", repo_root=tmp_path)

    # M6 Colab worker MUST abort if GSE335552 is present OR if FREEZE_LOCK.json is missing!
    monkeypatch.setenv("CRLM_SANDBOX_STAGE", "M6")
    bad_root = tmp_path / "colab_bad_gse335552"
    (bad_root / "data" / "raw" / "vault_external" / "GSE335552").mkdir(parents=True)
    with pytest.raises(RuntimeError, match="GSE335552"):
        colab_mod.assert_m6_colab_boundary_and_freeze_lock([], work_root=bad_root, allow_local_test_paths=True)

    clean_no_lock = tmp_path / "colab_no_lock"
    clean_no_lock.mkdir(parents=True)
    with pytest.raises(FirewallViolationError):
        colab_mod.assert_m6_colab_boundary_and_freeze_lock([], work_root=clean_no_lock, allow_local_test_paths=True)


def test_m5_colab_worker_m6_cli_end_to_end_and_negative_falsification(
    repo_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Full serialized M5 -> `--mode prepare` -> Colab Worker -> M6 `--mode evaluate` E2E + negative falsification (`P0-01`..`P0-10`, `P1-01`..`P1-15`, `P2-01`..`P2-02`, Survivors #3-#5, #8, #10)."""
    m6_mod = _load_script_module(repo_root / "scripts" / "m6_unseal_and_evaluate_external.py", "_e2e_m6_script")
    colab_mod = _load_script_module(repo_root / "scripts" / "m6_external_colab_worker.py", "_e2e_m6_worker")

    iso = tmp_path / "iso_e2e_m5_m6"
    (iso / "configs").mkdir(parents=True)
    (iso / "artifacts" / "m0").mkdir(parents=True)
    (iso / "artifacts" / "m5").mkdir(parents=True)

    for cfg_name in (
        "frozen_lineage_gate.yaml",
        "frozen_subpop_gates.yaml",
        "static_exposure_ledger.json",
        "datasets_v2.yaml",
    ):
        shutil.copyfile(repo_root / "configs" / cfg_name, iso / "configs" / cfg_name)

    full_gate_genes = load_gate_axis_genes(repo_root / "configs" / "gate_axis_g_gate.txt", stage="M5_FREEZE")
    lineage_cfg = load_frozen_lineage_gate_config(iso / "configs" / "frozen_lineage_gate.yaml", stage="M5_FREEZE")
    subpop_cfg = load_frozen_subpop_gates_config(iso / "configs" / "frozen_subpop_gates.yaml", stage="M5_FREEZE")

    # Build a compact ~300-gene canonical G_gate + canonical HGNC alignment table (`P1-15`)
    marker_genes: set[str] = set()
    for ms_obj in lineage_cfg.get("marker_sets", {}).values():
        marker_genes.update(ms_obj.get("markers", []))
    for ms_grp in subpop_cfg.get("lineages", {}).values():
        for ms in ms_grp.get("marker_sets", {}).values():
            marker_genes.update(ms.get("markers", []))
    marker_list = sorted(g for g in marker_genes if g in set(full_gate_genes))
    extra_pool = [g for g in full_gate_genes if g not in marker_genes][:260]
    hk200 = extra_pool[:200]
    hk400 = extra_pool[:220]
    prog_genes = extra_pool[220:250]
    lig_g, rec_g = extra_pool[250], extra_pool[251]
    compact_gate_axis = sorted(set(marker_list + extra_pool[:255]))
    (iso / "configs" / "gate_axis_g_gate.txt").write_text("\n".join(compact_gate_axis) + "\n", encoding="utf-8")
    pd.DataFrame({"approved_symbol": [*compact_gate_axis, "MT-CO1"]}).to_parquet(
        iso / "configs" / "hgnc_canonical_v2026.parquet", index=False
    )

    # Write realistic M0 gate (`P1..P3` CRLM, `P4..P6` non-met CRC, 3 traceable quartets `s0107, s0115, s0813` -> Level-1,
    # `s0920` lacking CNL (`NC`) to test `P0-05`, and `s0816` untraceable with clinical organs to test `P1-06`!)
    m0_payload = {
        "gate_decision": {
            "level1_structurally_reachable": True,
            "verified_ceilings": {
                "gse315534_n_pair_max": 3,
                "gse315534_n_quartet_max": 0,
                "gse225857_n_pair_max": 4,
                "gse225857_n_quartet_max": 3,
            },
        },
        "public_download_availability": {
            "GSE315534": {
                "crlm_patients": ["P1", "P2", "P3"],
                "non_metastatic_crc_patients": ["P4", "P5", "P6"],
                "patients": {
                    **{f"P{i}": {"tissues": {"PT": {"gsm": f"GSM_P{i}_PT"}, "LM": {"gsm": f"GSM_P{i}_LM"}, "NC": {"gsm": f"GSM_P{i}_NC"}}} for i in range(1, 4)},
                    **{f"P{i}": {"tissues": {"PT": {"gsm": f"GSM_P{i}_PT"}}} for i in range(4, 7)},
                },
            }
        },
        "gse225857_identity_audit": {
            "summary": {"total_clinical_patients_in_table_s2_s4": 5},
            "code_classifications": {
                "s0107": {
                    "classification": "TRACEABLE_UNIQUE",
                    "clinical_patient_id": "P0107",
                    "has_pt_lm_immune_organs": True,
                    "has_four_tissue_immune_organs": True,
                    "eligible_pt_lm_pair": True,
                    "eligible_four_tissue_quartet": True,
                    "geo_immune_organs": {"CCL": 1, "LCL": 1, "CNL": 1, "LNL": 1},
                    "verification_checks": {"clinical_table_s2_s4_present": True},
                },
                "s0115": {
                    "classification": "TRACEABLE_UNIQUE",
                    "clinical_patient_id": "P0115",
                    "has_pt_lm_immune_organs": True,
                    "has_four_tissue_immune_organs": True,
                    "eligible_pt_lm_pair": True,
                    "eligible_four_tissue_quartet": True,
                    "geo_immune_organs": {"CCL": 1, "LCL": 1, "CNL": 1, "LNL": 1},
                    "verification_checks": {"clinical_table_s2_s4_present": True},
                },
                "s0813": {
                    "classification": "TRACEABLE_UNIQUE",
                    "clinical_patient_id": "P0813",
                    "has_pt_lm_immune_organs": True,
                    "has_four_tissue_immune_organs": True,
                    "eligible_pt_lm_pair": True,
                    "eligible_four_tissue_quartet": True,
                    "geo_immune_organs": {"CCL": 1, "LCL": 1, "CNL": 1, "LNL": 1},
                    "verification_checks": {"clinical_table_s2_s4_present": True},
                },
                "s0920": {
                    "classification": "TRACEABLE_UNIQUE",
                    "clinical_patient_id": "P0920",
                    "has_pt_lm_immune_organs": True,
                    "has_four_tissue_immune_organs": False,
                    "eligible_pt_lm_pair": True,
                    "eligible_four_tissue_quartet": False,
                    "geo_immune_organs": {"CCL": 1, "LCL": 1, "LNL": 1},  # NO CNL (`NC`) verified!
                    "verification_checks": {"clinical_table_s2_s4_present": True},
                },
                "s0816": {
                    "classification": "UNTRACEABLE_CODE_ONLY",
                    "clinical_patient_id": None,
                    "has_pt_lm_immune_organs": True,
                    "has_four_tissue_immune_organs": True,
                    "eligible_pt_lm_pair": False,
                    "eligible_four_tissue_quartet": False,
                    "geo_immune_organs": {"CCL": 1, "LCL": 1, "CNL": 1, "LNL": 1},
                    "verification_checks": {"clinical_table_s2_s4_present": False},
                },
            },
        },
    }
    (iso / "artifacts" / "m0" / "external_feasibility_gate.json").write_text(
        json.dumps(m0_payload, indent=2), encoding="utf-8"
    )

    # Verify `P1-06` & `P0-05` directly on `_parse_m0_external_governance`:
    # Changing one clinical patient (`s1231_sim`) from TRACEABLE_UNIQUE to AMBIGUOUS while keeping `clinical_table_s2_s4_present=True`
    # and `has_pt_lm_immune_organs=True, has_four_tissue_immune_organs=True` MUST leave Step 1 clinical ceiling unchanged!
    m0_probe_106 = json.loads(json.dumps(m0_payload))
    m0_probe_106["gse225857_identity_audit"]["code_classifications"]["s1231"] = {
        "classification": "AMBIGUOUS",
        "clinical_patient_id": "P1231",
        "has_pt_lm_immune_organs": True,
        "has_four_tissue_immune_organs": True,
        "eligible_pt_lm_pair": False,
        "eligible_four_tissue_quartet": False,
        "geo_immune_organs": {"CCL": 1, "LCL": 1, "CNL": 1, "LNL": 1},
        "verification_checks": {"clinical_table_s2_s4_present": True},
    }
    gov_check = m6_mod._parse_m0_external_governance(m0_probe_106)
    assert (gov_check["clin_225"]["tumor_pairs"], gov_check["clin_225"]["quartets"]) == (5, 4)
    assert (gov_check["traceable_225"]["tumor_pairs"], gov_check["traceable_225"]["quartets"]) == (4, 3)

    # Save genuine tiny ScGPTWholeHumanModel checkpoint (`args.json`, `vocab.json`, `best_model.pt`)
    scgpt_dir = iso / "artifacts" / "v2_cache" / "pretrained" / "scgpt_human"
    scgpt_dir.mkdir(parents=True)
    synth_enc = ScGPTDeterministicEncoder.build_synthetic_for_testing(
        compact_gate_axis, d_model=16, nhead=4, nlayers=1, min_vocab_genes=20, max_gene_tokens=127
    )
    (scgpt_dir / "args.json").write_text(
        json.dumps(
            {
                "embsize": 16,
                "nheads": 4,
                "d_hid": 16,
                "nlayers": 1,
                "dropout": 0.25,
                "pad_token": "<pad>",
                "pad_value": -2.0,
                "n_bins": 51,
                "max_seq_len": 128,
            }
        ),
        encoding="utf-8",
    )
    (scgpt_dir / "vocab.json").write_text(json.dumps(synth_enc.vocab), encoding="utf-8")
    torch.save({k: v.detach().cpu() for k, v in synth_enc.model.state_dict().items()}, scgpt_dir / "best_model.pt")
    reloaded_enc = ScGPTDeterministicEncoder.from_pretrained_dir(
        scgpt_dir, device="cpu", stage="M5_FREEZE", repo_root=iso, min_vocab_genes=20
    )

    # Build synthetic Dev Myeloid bags (10 donors across 5 inner folds) & fit real PCA-32 and scGPT-512 PredictorT bundles!
    g2i = {g: i for i, g in enumerate(compact_gate_axis)}
    dev_train_bags: List[BagExpressionInput] = []
    for d_i in range(10):
        d_uid = f"GSE164522::DEV_{d_i:02d}"
        for tis in ("PT", "LM", "NC", "NL"):
            mat = np.ones((24, len(compact_gate_axis)), dtype=np.int32) * 2
            for pg in prog_genes:
                mat[:, g2i[pg]] = 16 if tis == "LM" else 2
            mat[:, g2i[lig_g]] = 16 if tis == "LM" else 2
            mat[:, g2i[rec_g]] = 16 if tis == "LM" else 2
            dev_train_bags.append(
                BagExpressionInput(
                    cohort_id="GSE164522",
                    donor_uid=d_uid,
                    tissue_type=tis,
                    lesion_uid=f"{d_uid}::{tis}::L1",
                    library_uid=f"{d_uid}::{tis}",
                    lineage="Myeloid",
                    barcodes=np.asarray([f"{d_uid}_{tis}_c{c}" for c in range(24)], dtype=object),
                    genes=np.asarray(compact_gate_axis, dtype=object),
                    matrix=sp.csr_matrix(mat),
                    value_scale="raw_counts",
                    measured_genes=frozenset(compact_gate_axis),
                    is_eligible=True,
                    bag_status="ELIGIBLE",
                    mask_sha256="1" * 64,
                )
            )

    m5_dir = iso / "artifacts" / "m5"
    dev_mmap = LazyMmapEmbeddingCache(
        iso / "artifacts" / "v2_cache" / "mmap_embeddings", stage="M5_FREEZE", repo_root=iso
    )
    bundles_manifest: List[Dict[str, Any]] = []
    fast_gamma_bg = [HyperparamGamma(0.25, 0.25, 0.25, 0.0, 1e-2)]
    fast_gamma_ab = [HyperparamGamma(0.25, 0.0, 0.0, 0.0, 1e-2)]
    fast_gamma_mp = [HyperparamGamma(0.0, 0.0, 0.0, 0.0, 1e-2)]

    for rep in ("PCA-32", "scGPT-512"):
        for arm, arch, g_grid in (
            ("PairedBgMIL", "PairedBgMIL", fast_gamma_bg),
            ("Paired-ABMIL", "Paired-ABMIL", fast_gamma_ab),
            ("Paired-ABMIL-MatchedBgAblation", "Paired-ABMIL", fast_gamma_ab),
            ("MeanPool-Linear", "MeanPool-Linear", fast_gamma_mp),
        ):
            pred = fit_predictor(
                dev_train_bags,
                model_name=arch,
                representation=rep,
                gamma_grid=g_grid,
                scgpt_encoder=reloaded_enc if rep == "scGPT-512" else None,
                mmap_cache=dev_mmap if rep == "scGPT-512" else None,
                n_hvg=min(120, len(compact_gate_axis)),
                n_components=8,
                allow_dim_reduction=True,
                n_steps=12,
                proj_dim=8,
                attn_dim=8,
                train_device="cpu",
            )
            assert pred.status == MODEL_STATUS_OK
            bdir = m5_dir / "deployed_models" / "JointDev" / rep / arm / "Myeloid"
            bman = save_predictor_bundle(
                pred,
                bdir,
                lineage="Myeloid",
                stage="M5_FREEZE",
                repo_root=iso,
                scgpt_encoder=reloaded_enc if rep == "scGPT-512" else None,
            )
            # Persist standalone `deployment_arm_name` (`P2-01`) matching `m5_freeze_models_and_candidates.py`!
            bman_obj = json.loads(bman.read_text(encoding="utf-8"))
            bman_obj["deployment_arm_name"] = arm
            bman_obj["underlying_architecture"] = arch
            bman.write_text(json.dumps(bman_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")

            bundles_manifest.append(
                {
                    "protocol": "JointDev",
                    "representation": rep,
                    "model_name": arm,
                    "deployment_arm_name": arm,
                    "underlying_architecture": arch,
                    "lineage": "Myeloid",
                    "status": "OK",
                    "bundle_rel_dir": bdir.relative_to(iso).as_posix(),
                    "bundle_manifest_rel_path": bman.relative_to(iso).as_posix(),
                    "tau_raw_0": float(pred.tau_raw_0),
                    "tau_raw_sens75": float(pred.tau_raw_sens75),
                    "trainable_params_per_member": int(pred.trainable_params_per_member),
                    "fit_wall_seconds": 0.25,
                    "peak_cpu_rss_mib": 128.0,
                }
            )
            for abst_lin in ("T_NK", "B_Plasma"):
                bundles_manifest.append(
                    {
                        "protocol": "JointDev",
                        "representation": rep,
                        "model_name": arm,
                        "lineage": abst_lin,
                        "status": "ABSTAIN_INSUFFICIENT_DUAL_CLASS_TRAIN",
                    }
                )

    # Nominate 1 candidate & 1 non-empty serialized FrozenLRAxis (`P0-04`) + save M5 deliverables + issue FREEZE_LOCK.json!
    q5 = ("Q1", "Q2", "Q3", "Q4", "Q5")
    nom_e2e = nominate_candidates_from_records(
        candidates_by_lineage={
            "Myeloid": [
                CandidateNominationInput(
                    program_id="Myeloid_P01",
                    lineage="Myeloid",
                    subpop_enum="All_Myeloid",
                    direction=1,
                    top_genes=tuple(prog_genes),
                    top_gene_weights={g: 1.0 / 30.0 for g in prog_genes},
                    model_attr_abs_nes=2.2,
                    quartet_donors=q5,
                    quartet_dt_by_donor={d: 1.2 + 0.05 * i for i, d in enumerate(q5)},
                    quartet_dn_by_donor={d: 0.05 for d in q5},
                )
            ]
        },
        hk_panel_status=HK_STATUS_OK_400,
        hk200_genes=hk200,
        hk400_genes=hk400,
    )
    dev_subpops = {}
    for b in dev_train_bags:
        gr = SubpopGateResult(
            lineage="Myeloid",
            n_cells=b.n_cells,
            marker_results={},
            subpop_status={"All_Myeloid": SUBPOP_MEASURABLE},
            missing_required_sets={"All_Myeloid": ()},
            precondition_truth={},
            subpop_masks={"All_Myeloid": np.ones(b.n_cells, dtype=bool)},
            disjoint_labels=np.asarray(["All_Myeloid"] * b.n_cells, dtype=object),
        )
        dev_subpops[b.bag_key] = BagSubpopEvaluation(
            bag_key=b.bag_key,
            cohort_id=b.cohort_id,
            donor_uid=b.donor_uid,
            tissue_type=b.tissue_type,
            lesion_uid=b.lesion_uid,
            library_uid=b.library_uid,
            lineage="Myeloid",
            n_lineage_cells=b.n_cells,
            gate_axis_cov=1.0,
            gate_result=gr,
            subpop_counts={"All_Myeloid": b.n_cells},
            subpop_proportions={"All_Myeloid": 1.0},
            subpop_eligible_ge_20={"All_Myeloid": True},
            n_subpop_ambiguous=0,
        )
    dev_245_bags: List[BagExpressionInput] = []
    for i in range(1, 4):
        du = f"GSE245552::D245_{i}"
        for tis in ("PT", "LM"):
            mat = np.ones((24, len(compact_gate_axis)), dtype=np.int32) * 2
            mat[:, g2i[lig_g]] = 16 if tis == "LM" else 2
            mat[:, g2i[rec_g]] = 16 if tis == "LM" else 2
            b2 = BagExpressionInput(
                cohort_id="GSE245552",
                donor_uid=du,
                tissue_type=tis,
                lesion_uid=f"{du}::{tis}::L1",
                library_uid=f"{du}::{tis}",
                lineage="Myeloid",
                barcodes=np.asarray([f"{du}_{tis}_c{c}" for c in range(24)], dtype=object),
                genes=np.asarray(compact_gate_axis, dtype=object),
                matrix=sp.csr_matrix(mat),
                value_scale="raw_counts",
                measured_genes=frozenset(compact_gate_axis),
                is_eligible=True,
                bag_status="ELIGIBLE",
                mask_sha256="2" * 64,
            )
            dev_245_bags.append(b2)
            dev_subpops[b2.bag_key] = BagSubpopEvaluation(
                bag_key=b2.bag_key,
                cohort_id=b2.cohort_id,
                donor_uid=b2.donor_uid,
                tissue_type=b2.tissue_type,
                lesion_uid=b2.lesion_uid,
                library_uid=b2.library_uid,
                lineage="Myeloid",
                n_lineage_cells=b2.n_cells,
                gate_axis_cov=1.0,
                gate_result=dev_subpops[dev_train_bags[0].bag_key].gate_result,
                subpop_counts={"All_Myeloid": b2.n_cells},
                subpop_proportions={"All_Myeloid": 1.0},
                subpop_eligible_ge_20={"All_Myeloid": True},
                n_subpop_ambiguous=0,
            )

    lr_e2e = nominate_lr_family_from_dev(
        nominated_candidates=nom_e2e.candidates,
        dev_bags=[*dev_train_bags, *dev_245_bags],
        subpop_evals_by_bag_key=dev_subpops,
        hk200_genes=hk200,
        gate_axis_genes=compact_gate_axis,
        omnipath_interactions=[OmniPathInteraction(ligand_genes=(lig_g,), receptor_genes=(rec_g,))],
    )
    assert len(lr_e2e.axes) == 1

    (m5_dir / "m5_stage_verification.json").write_text(
        json.dumps(
            {
                "stage": "M5_FREEZE",
                "passed": True,
                "required_test_ids": list(M5_REQUIRED_TEST_IDS),
                "total_tests": len(M5_REQUIRED_TEST_IDS),
                "passed_tests": len(M5_REQUIRED_TEST_IDS),
                "failed_tests": 0,
                "error_tests": 0,
                "skipped_tests": 0,
                "pytest_returncode": 0,
                "missing_canonical_tests": [],
                "missing_files": [],
                "placeholder_findings": [],
                "zero_collected_files": [],
            }
        ),
        encoding="utf-8",
    )
    (m5_dir / "nominated_candidates.json").write_text(json.dumps(nom_e2e.to_dict()), encoding="utf-8")
    (m5_dir / "frozen_lr_family.json").write_text(json.dumps(lr_e2e.to_dict()), encoding="utf-8")
    (m5_dir / "deployed_models_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "2.7.0",
                "protocols": ["JointDev"],
                "representations": ["PCA-32", "scGPT-512"],
                "model_arms": [
                    "PairedBgMIL",
                    "Paired-ABMIL",
                    "Paired-ABMIL-MatchedBgAblation",
                    "MeanPool-Linear",
                ],
                "bundles": bundles_manifest,
            }
        ),
        encoding="utf-8",
    )
    pw_rep = run_power_simulation_2d(n_sims=40, m_cand_primary=1)
    (m5_dir / "power_simulation_2d.json").write_text(json.dumps(pw_rep.to_dict()), encoding="utf-8")
    lock_res = build_and_verify_freeze_lock(iso, run_live_verify_stage=False, allow_synthetic_test_fixture=True)
    assert lock_res.lock_path.is_file()

    # ------------------------------------------------------------------
    # Write genuine on-disk synthetic raw external datasets across all 6 cohorts for `--mode prepare` (`P0-08`, `P1-14`)!
    # ------------------------------------------------------------------
    raw_genes = [*compact_gate_axis, "MT-CO1"]
    rg2i = {g: i for i, g in enumerate(raw_genes)}
    hk_indices = [rg2i[g] for g in hk200]
    non_mye_indices = [
        rg2i[ex_g]
        for nm_key in ("T", "NK", "NK_veto", "B", "Mast", "Neu", "Epi", "StrEndo")
        for ex_g in lineage_cfg["marker_sets"][nm_key]["markers"]
        if ex_g in rg2i
    ]
    pos_mye_indices = [
        rg2i[pos_g]
        for pos_g in ("LYZ", "CSF1R", "C1QA", "C1QB", "AIF1", "HLA-DRA", "CD68", "FCER1A", "C1QC", "MRC1", "MSR1")
        if pos_g in rg2i
    ]
    prog_indices = [rg2i[pg] for pg in prog_genes]

    def _build_cell_matrix(*, lm_high: bool, lr_mode: str = "normal") -> np.ndarray:
        """Build 61 cells (60 QC-pass Myeloid + 1 high-MT cell) with controlled `prog_genes` and `(lig_g, rec_g)`."""
        n_c = 61
        mat = np.ones((n_c, len(raw_genes)), dtype=np.int32) * 2
        mat[:, hk_indices] = 10  # sum_hk = 2000 for crisp log1p CP10k scaling
        mat[:, non_mye_indices] = 0
        mat[:, pos_mye_indices] = 20
        mat[:, prog_indices] = 20 if lm_high else 2
        if lr_mode == "rep_low":
            mat[:, rg2i[lig_g]] = 0
            mat[:, rg2i[rec_g]] = 0
            mat[:6, rg2i[lig_g]] = 1
            mat[:6, rg2i[rec_g]] = 1
        elif lr_mode == "rep_high":
            mat[:, rg2i[lig_g]] = 40
            mat[:, rg2i[rec_g]] = 40
        elif lr_mode == "lm_mod":
            mat[:, rg2i[lig_g]] = 12  # score ~ 4.100 (> 3.922)
            mat[:, rg2i[rec_g]] = 12
        else:
            mat[:, rg2i[lig_g]] = 10  # PT / NC / NL baseline (~3.922, D_N == 0!)
            mat[:, rg2i[rec_g]] = 10
        mat[60, -1] = 2000  # Cell #60 >20% MT -> filtered by symmetric 20% MT QC, leaving 60 pure Myeloid cells!
        return mat

    def _write_10x_mtx_dir(dst_dir: Path, barcodes: List[str], mat_cells_by_genes: np.ndarray) -> None:
        dst_dir.mkdir(parents=True, exist_ok=True)
        (dst_dir / "barcodes.tsv").write_text("\n".join(barcodes) + "\n", encoding="utf-8")
        (dst_dir / "features.tsv").write_text(
            "\n".join(f"{g}\t{g}\tGene Expression" for g in raw_genes) + "\n",
            encoding="utf-8",
        )
        sio.mmwrite(str(dst_dir / "matrix.mtx"), sp.coo_matrix(mat_cells_by_genes.T, dtype=np.int32))

    raw_ext_root = iso / "synthetic_raw_ext"
    raw_ext_root.mkdir(parents=True)
    ing_entries: List[Dict[str, Any]] = []

    # 1) GSE315534 (`10x_mtx`): P1..P3 CRLM (with P1 having 4 low-LR replicate libs on LM::L1 + 1 high-LR lib on LM::L2
    #    to kill Survivor #8!) + P4 non-metastatic PT + unverified P99 (`P0-05`)!
    for p_id in ("P1", "P2", "P3"):
        for tis in ("PT", "NC"):
            lib_u = f"GSE315534::{p_id}::{tis}"
            d_mtx = raw_ext_root / "GSE315534" / f"{p_id}_{tis}"
            bcs = [f"{lib_u}_BC{i:03d}" for i in range(61)]
            _write_10x_mtx_dir(d_mtx, bcs, _build_cell_matrix(lm_high=False, lr_mode="base"))
            ing_entries.append(
                {
                    "cohort_id": "GSE315534",
                    "format": "10x_mtx",
                    "path": d_mtx.relative_to(iso).as_posix(),
                    "donor_uid": p_id,
                    "tissue_type": tis,
                    "lesion_uid": f"GSE315534::{p_id}::{tis}::L1",
                    "library_uid": lib_u,
                    "has_raw_library_features": True,
                }
            )
        if p_id == "P1":
            # Equal lesion weights make P1's LM–PT contrast positive. Equal
            # library weights make it negative because LM L1 has four libraries.
            for rep_k in range(1, 5):
                lib_u = f"GSE315534::P1::LM_L1_REP{rep_k}"
                d_mtx = raw_ext_root / "GSE315534" / f"P1_LM_L1_REP{rep_k}"
                bcs = [f"{lib_u}_BC{i:03d}" for i in range(61)]
                _write_10x_mtx_dir(d_mtx, bcs, _build_cell_matrix(lm_high=True, lr_mode="rep_low"))
                ing_entries.append(
                    {
                        "cohort_id": "GSE315534",
                        "format": "10x_mtx",
                        "path": d_mtx.relative_to(iso).as_posix(),
                        "donor_uid": "P1",
                        "tissue_type": "LM",
                        "lesion_uid": "GSE315534::P1::LM::L1",
                        "library_uid": lib_u,
                        "has_raw_library_features": True,
                    }
                )
            lib_l2 = "GSE315534::P1::LM_L2"
            d_l2 = raw_ext_root / "GSE315534" / "P1_LM_L2"
            _write_10x_mtx_dir(d_l2, [f"{lib_l2}_BC{i:03d}" for i in range(61)], _build_cell_matrix(lm_high=True, lr_mode="rep_high"))
            ing_entries.append(
                {
                    "cohort_id": "GSE315534",
                    "format": "10x_mtx",
                    "path": d_l2.relative_to(iso).as_posix(),
                    "donor_uid": "P1",
                    "tissue_type": "LM",
                    "lesion_uid": "GSE315534::P1::LM::L2",
                    "library_uid": lib_l2,
                    "has_raw_library_features": True,
                }
            )
        else:
            lib_lm = f"GSE315534::{p_id}::LM"
            d_lm = raw_ext_root / "GSE315534" / f"{p_id}_LM"
            _write_10x_mtx_dir(d_lm, [f"{lib_lm}_BC{i:03d}" for i in range(61)], _build_cell_matrix(lm_high=True, lr_mode="lm_mod"))
            ing_entries.append(
                {
                    "cohort_id": "GSE315534",
                    "format": "10x_mtx",
                    "path": d_lm.relative_to(iso).as_posix(),
                    "donor_uid": p_id,
                    "tissue_type": "LM",
                    "lesion_uid": f"GSE315534::{p_id}::LM::L1",
                    "library_uid": lib_lm,
                    "has_raw_library_features": True,
                }
            )
    for extra_p in ("P4", "P99"):  # P4 = M0 non-met CRC PT; P99 = unverified patient (`P0-05`: MUST be untraceable!)
        lib_ep = f"GSE315534::{extra_p}::PT"
        d_ep = raw_ext_root / "GSE315534" / f"{extra_p}_PT"
        _write_10x_mtx_dir(d_ep, [f"{lib_ep}_BC{i:03d}" for i in range(61)], _build_cell_matrix(lm_high=False, lr_mode="base"))
        ing_entries.append(
            {
                "cohort_id": "GSE315534",
                "format": "10x_mtx",
                "path": d_ep.relative_to(iso).as_posix(),
                "donor_uid": extra_p,
                "tissue_type": "PT",
                "lesion_uid": f"GSE315534::{extra_p}::PT::L1",
                "library_uid": lib_ep,
                "has_raw_library_features": True,
            }
        )

    # 2) GSE225857 (`pooled_delimited`): 3 traceable quartets (`s0107`, `P0115`, `s0813`), `s0920` with unverified `NC` (`P0-05`), & `s0816` (`NL`)
    g225_dir = raw_ext_root / "GSE225857"
    g225_dir.mkdir(parents=True)
    g225_meta_rows = []
    g225_mats = []
    g225_bcs_all: List[str] = []
    for d225 in ("s0107", "P0115", "s0813"):
        for tis in ("PT", "LM", "NC", "NL"):
            lu = f"GSE225857::{d225}::{tis}"
            bcs = [f"{lu}_BC{i:03d}" for i in range(61)]
            g225_bcs_all.extend(bcs)
            g225_mats.append(_build_cell_matrix(lm_high=(tis == "LM"), lr_mode="lm_mod" if tis == "LM" else "base"))
            for bc in bcs:
                g225_meta_rows.append(
                    {"barcode": bc, "cohort_id": "GSE225857", "donor_uid": d225, "tissue_type": tis, "lesion_uid": f"{lu}::L1", "library_uid": lu}
                )
    # `s0920` `NC` is NOT in M0 `geo_immune_organs` (`CCL, LCL, LNL` only) -> MUST be rejected from primary quartets (`P0-05`)!
    for d_unv, tis_unv, lm_h in (("s0920", "NC", False), ("s0816", "NL", True)):
        lu = f"GSE225857::{d_unv}::{tis_unv}"
        bcs = [f"{lu}_BC{i:03d}" for i in range(61)]
        g225_bcs_all.extend(bcs)
        g225_mats.append(_build_cell_matrix(lm_high=lm_h, lr_mode="base"))
        for bc in bcs:
            g225_meta_rows.append(
                {"barcode": bc, "cohort_id": "GSE225857", "donor_uid": d_unv, "tissue_type": tis_unv, "lesion_uid": f"{lu}::L1", "library_uid": lu}
            )
    g225_expr_p = g225_dir / "pooled_expr.csv"
    g225_meta_p = g225_dir / "cell_metadata.csv"
    pd.DataFrame(np.vstack(g225_mats).T, index=raw_genes, columns=g225_bcs_all).to_csv(g225_expr_p)
    pd.DataFrame(g225_meta_rows).to_csv(g225_meta_p, index=False)
    ing_entries.append(
        {
            "cohort_id": "GSE225857",
            "format": "pooled_delimited",
            "expr_path": g225_expr_p.relative_to(iso).as_posix(),
            "cell_metadata_path": g225_meta_p.relative_to(iso).as_posix(),
            "value_scale": "raw_counts",
            "has_raw_library_features": False,
            "orientation": "genes_by_cells",
        }
    )

    # 3) E-MTAB-11536 (`h5ad_backed` with `layers["CountAdded"]` + BOTH `unstimulated` & `stimulated` cells in `stimulation` col — `P0-07`!)
    em_dir = raw_ext_root / "EMTAB11536"
    em_dir.mkdir(parents=True)
    em_lv_mat = _build_cell_matrix(lm_high=False, lr_mode="base")
    em_ca_mat = _build_cell_matrix(lm_high=False, lr_mode="base")
    em_stim_mat = _build_cell_matrix(lm_high=True, lr_mode="rep_high")  # Stimulated cells MUST be filtered out!
    em_all_mat = sp.csr_matrix(np.vstack([em_lv_mat, em_ca_mat, em_stim_mat]), dtype=np.int32)
    em_bcs = (
        [f"EM_LV1_BC{i:03d}" for i in range(61)]
        + [f"EM_CA1_BC{i:03d}" for i in range(61)]
        + [f"EM_STIM_BC{i:03d}" for i in range(61)]
    )
    em_obs = pd.DataFrame(
        {
            "donor_id": ["EM_LV1"] * 61 + ["EM_CA1"] * 61 + ["EM_STIM1"] * 61,
            "tissue": ["NL"] * 61 + ["NC"] * 61 + ["NL"] * 61,
            "library_id": ["EM_LIB_LV1"] * 61 + ["EM_LIB_CA1"] * 61 + ["EM_LIB_STIM"] * 61,
            "stimulation": ["unstimulated"] * 122 + ["stimulated"] * 61,
        },
        index=pd.Index(em_bcs, dtype=object),
    )
    em_adata = ad.AnnData(
        X=em_all_mat.copy(),
        obs=em_obs,
        var=pd.DataFrame(index=pd.Index(raw_genes, dtype=object)),
        layers={"CountAdded": em_all_mat.copy()},
    )
    em_h5ad_p = em_dir / "emtab11536.h5ad"
    em_adata.write_h5ad(em_h5ad_p)
    ing_entries.append(
        {
            "cohort_id": "E-MTAB-11536",
            "format": "h5ad_backed",
            "path": em_h5ad_p.relative_to(iso).as_posix(),
            "donor_col": "donor_id",
            "tissue_col": "tissue",
            "library_col": "library_id",
            "stimulation_col": "stimulation",
            "organ_by_library": {"EM_LIB_LV1": "LV", "EM_LIB_CA1": "CA"},
        }
    )

    # 4) GSE178318 (`10x_mtx_merged` across 6 paired PT-LM donors = 3 untreated + 3 chemo — `P0-08` & `P1-07`!)
    g178_dir = raw_ext_root / "GSE178318_merged"
    g178_mats = []
    g178_bcs: List[str] = []
    g178_meta_rows = []
    for tg_label, d_prefix in (("untreated", "U"), ("chemo", "C")):
        for d_idx in range(1, 4):
            d_u = f"GSE178318::{d_prefix}{d_idx}"
            for tis in ("PT", "LM"):
                lu = f"{d_u}::{tis}"
                bcs = [f"{lu}_BC{i:03d}" for i in range(61)]
                g178_bcs.extend(bcs)
                g178_mats.append(_build_cell_matrix(lm_high=(tis == "LM"), lr_mode="lm_mod" if tis == "LM" else "base"))
                for bc in bcs:
                    g178_meta_rows.append(
                        {
                            "barcode": bc,
                            "cohort_id": "GSE178318",
                            "donor_uid": d_u,
                            "tissue_type": tis,
                            "lesion_uid": f"{lu}::L1",
                            "library_uid": lu,
                            "treatment_group": tg_label,
                        }
                    )
    _write_10x_mtx_dir(g178_dir, g178_bcs, np.vstack(g178_mats))
    g178_meta_csv = g178_dir / "gse178318_cell_metadata.csv"
    pd.DataFrame(g178_meta_rows).to_csv(g178_meta_csv, index=False)
    ing_entries.append(
        {
            "cohort_id": "GSE178318",
            "format": "10x_mtx_merged",
            "path": g178_dir.relative_to(iso).as_posix(),
            "cell_metadata_path": g178_meta_csv.relative_to(iso).as_posix(),
            "has_raw_library_features": True,
        }
    )

    # 5) GSE203608 (`annotated_expression_with_v1_meta`: 4 MSS pairs `49, 149, MSS3, MSS4` + 1 `Organoid` cell filtered out — `P1-08`!)
    g203_dir = raw_ext_root / "GSE203608"
    g203_dir.mkdir(parents=True)
    g203_mats = []
    g203_bcs: List[str] = []
    g203_meta_rows = []
    for d203 in ("GSE203608::49", "GSE203608::149", "GSE203608::MSS3", "GSE203608::MSS4"):
        for tis, stype in (("PT", "Tumor"), ("LM", "LiverMet")):
            lu = f"{d203}::{stype}"
            bcs = [f"{lu}_BC{i:03d}" for i in range(61)]
            g203_bcs.extend(bcs)
            g203_mats.append(_build_cell_matrix(lm_high=(tis == "LM"), lr_mode="lm_mod" if tis == "LM" else "base"))
            for bc in bcs:
                g203_meta_rows.append(
                    {
                        "barcode": bc,
                        "cohort_id": "GSE203608",
                        "donor_uid": d203,
                        "tissue_type": tis,
                        "lesion_uid": f"{lu}::L1",
                        "library_uid": lu,
                        "annotation_version": "v1_126014_rows",
                        "sample_type": stype,
                        "is_mss_pair": True,
                    }
                )
    # Add 1 Organoid row that `prepare` MUST filter out via `GSE203608_ALLOWED_SAMPLE_TYPES`!
    g203_bcs.append("GSE203608_ORG_BC000")
    g203_mats.append(_build_cell_matrix(lm_high=True, lr_mode="base")[:1])
    g203_meta_rows.append(
        {
            "barcode": "GSE203608_ORG_BC000",
            "cohort_id": "GSE203608",
            "donor_uid": "GSE203608::ORG1",
            "tissue_type": "LM",
            "lesion_uid": "GSE203608::ORG1::LM::L1",
            "library_uid": "GSE203608::ORG1::Organoid",
            "annotation_version": "v1_126014_rows",
            "sample_type": "Organoid",
            "is_mss_pair": False,
        }
    )
    g203_expr_p = g203_dir / "gse203608_expr.csv"
    g203_meta_p = g203_dir / "gse203608_v1_meta.csv"
    pd.DataFrame(np.vstack(g203_mats).T, index=raw_genes, columns=g203_bcs).to_csv(g203_expr_p)
    pd.DataFrame(g203_meta_rows).to_csv(g203_meta_p, index=False)
    ing_entries.append(
        {
            "cohort_id": "GSE203608",
            "format": "annotated_expression_with_v1_meta",
            "expr_path": g203_expr_p.relative_to(iso).as_posix(),
            "cell_metadata_path": g203_meta_p.relative_to(iso).as_posix(),
            "value_scale": "raw_counts",
            "has_raw_library_features": False,
            "orientation": "genes_by_cells",
        }
    )

    # 6) GSE298084 (`10x_mtx`): paired peritumoral colon (`NC`, low) & liver (`NL`, high -> `liver - colon > 0` kills Survivor #10!)
    for tis in ("NC", "NL"):
        lu = f"GSE298084::PT_DONOR1::{tis}"
        d_298 = raw_ext_root / "GSE298084" / f"PT_DONOR1_{tis}"
        _write_10x_mtx_dir(d_298, [f"{lu}_BC{i:03d}" for i in range(61)], _build_cell_matrix(lm_high=(tis == "NL"), lr_mode="base"))
        ing_entries.append(
            {
                "cohort_id": "GSE298084",
                "format": "10x_mtx",
                "path": d_298.relative_to(iso).as_posix(),
                "donor_uid": "GSE298084::PT_DONOR1",
                "tissue_type": tis,
                "lesion_uid": f"{lu}::L1",
                "library_uid": lu,
                "has_raw_library_features": True,
                "metadata": {"organ_code": tis},
            }
        )

    # Activate M6 sandbox environment on `iso` (no `.git`, no `vault_external`)
    monkeypatch.setenv("CRLM_SANDBOX_ACTIVE", "1")
    monkeypatch.setenv("CRLM_SANDBOX_STAGE", "M6")

    # Negative ingestion checks BEFORE canonical prepare:
    # - `P0-03`: Pooled metadata containing `GSE335552` MUST raise RuntimeError BEFORE opening `nonexistent_expr.csv`!
    bad_335_meta = raw_ext_root / "bad_335_meta.csv"
    pd.DataFrame(
        [{"barcode": "BC1", "cohort_id": "GSE335552", "donor_uid": "M1", "tissue_type": "LM", "lesion_uid": "L1", "library_uid": "LIB1"}]
    ).to_csv(bad_335_meta, index=False)
    bad_335_ing = raw_ext_root / "bad_335_ing.json"
    bad_335_ing.write_text(
        json.dumps(
            {
                "libraries": [
                    {
                        "cohort_id": "GSE225857",
                        "format": "pooled_delimited",
                        "expr_path": "synthetic_raw_ext/DOES_NOT_EXIST_EXPR.csv",
                        "cell_metadata_path": bad_335_meta.relative_to(iso).as_posix(),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="GSE335552"):
        m6_mod.prepare_m6_external_package(iso, ingestion_manifest_json=bad_335_ing, allow_non_canonical_test_overrides=True)

    # - `P0-07`: E-MTAB-11536 without `stimulation_col` MUST raise ValueError!
    bad_em_ing = raw_ext_root / "bad_em_ing.json"
    bad_em_ing.write_text(
        json.dumps(
            {
                "libraries": [
                    {
                        "cohort_id": "E-MTAB-11536",
                        "format": "h5ad_backed",
                        "path": em_h5ad_p.relative_to(iso).as_posix(),
                        "donor_col": "donor_id",
                        "tissue_col": "tissue",
                        "library_col": "library_id",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="stimulation_col"):
        m6_mod.prepare_m6_external_package(iso, ingestion_manifest_json=bad_em_ing, allow_non_canonical_test_overrides=True)

    # - `P0-10`: Canonical prepare with empty `{"libraries": []}` MUST raise ValueError!
    empty_ing = raw_ext_root / "empty_ing.json"
    empty_ing.write_text(json.dumps({"libraries": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="all 6 external cohorts"):
        m6_mod.prepare_m6_external_package(iso, ingestion_manifest_json=empty_ing)

    # - `P1-02` & `P1-15`: Canonical prepare with `--no-register-provenance` or `use_hgnc_aligner: false` MUST fail!
    ing_json = raw_ext_root / "m6_ingestion_manifest.json"
    ing_json.write_text(json.dumps({"use_hgnc_aligner": True, "libraries": ing_entries}, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="ProvenanceDAG"):
        m6_mod.main(["--mode", "prepare", "--repo-root", str(iso), "--ingestion-manifest-json", str(ing_json), "--no-register-provenance"])

    # - `P0-02`: Exporting bags or archive outside `artifacts/m6_unsealed_staging/` (e.g. top-level `v2_cache/` or `artifacts/m4/`) MUST fail!
    with pytest.raises(ValueError, match="STAGE ISOLATION BLOCK"):
        m6_mod.export_m6_external_bags_for_colab(iso, {"Myeloid": [], "T_NK": [], "B_Plasma": []}, iso / "v2_cache" / "leak")
    with pytest.raises(ValueError, match="requires recorded preparation inputs"):
        m6_mod.export_m6_external_bags_for_colab(iso, {})
    with pytest.raises(ValueError, match="STAGE ISOLATION BLOCK"):
        m6_mod.export_m6_external_bags_for_colab(
            iso,
            {"Myeloid": [], "T_NK": [], "B_Plasma": []},
            iso / "artifacts" / "m6_unsealed_staging" / "ok_sub",
            build_colab_archive=True,
            archive_path=iso / "artifacts" / "m4" / "leak.tar",
            allow_non_canonical_test_overrides=True,
            register_provenance=False,
        )

    # Generate CPU parity ref inside `artifacts/m6_unsealed_staging/` -> run CANONICAL `--mode prepare` (`P0-08`, `P1-02`, `P1-14`, `P1-15`)!
    staging_dir = iso / "artifacts" / "m6_unsealed_staging"
    ref_npz = staging_dir / "cpu_parity_ref.npz"
    colab_mod.main(
        [
            "parity-ref-cpu",
            "--output-npz",
            str(ref_npz),
            "--repo-root",
            str(iso),
            "--scgpt-pretrained-dir",
            str(scgpt_dir),
            "--min-vocab-genes",
            "20",
        ]
    )
    assert ref_npz.is_file()

    with pytest.raises(ValueError, match="GSE203608 v1 metadata must cover"):
        m6_mod.prepare_m6_external_package(iso, ingestion_manifest_json=ing_json, parity_ref_npz=ref_npz)
    monkeypatch.setattr(m6_mod, "GSE203608_V1_CELLS", len(g203_meta_rows))
    monkeypatch.setattr(m6_mod, "GSE203608_V1_IN_VIVO_CELLS", len(g203_meta_rows) - 1)

    rc_prep = m6_mod.main(
        [
            "--mode",
            "prepare",
            "--repo-root",
            str(iso),
            "--ingestion-manifest-json",
            str(ing_json),
            "--parity-ref-npz",
            str(ref_npz),
        ]
    )
    assert rc_prep == 0

    prim_idx = staging_dir / "primary" / "m6_external_bags_index.parquet"
    exp225_idx = staging_dir / "exploratory_225857_union_header" / "m6_external_bags_index.parquet"
    tar_path = staging_dir / "m6_external_bundle.tar"
    assert prim_idx.is_file() and exp225_idx.is_file() and tar_path.is_file()
    tar_sha = hashlib.sha256(tar_path.read_bytes()).hexdigest()

    # Verify `ProvenanceDAG` recorded raw-to-bag edges (`P1-02`), E-MTAB stimulated cells were filtered (`P0-07`),
    # and GSE203608 Organoid cells were filtered (`P1-08`)!
    dag_after_prep = json.loads((iso / "artifacts" / "provenance_dag.json").read_text(encoding="utf-8"))
    prim_idx_rel = prim_idx.relative_to(iso).as_posix()
    assert prim_idx_rel in dag_after_prep["nodes"]
    assert len(dag_after_prep["nodes"][prim_idx_rel]["inputs"]) >= 6
    prim_idx_df = pd.read_parquet(prim_idx)
    assert "EM_LIB_STIM" not in set(prim_idx_df["library_uid"].astype(str).tolist())
    assert "GSE203608::ORG1::Organoid" not in set(prim_idx_df["library_uid"].astype(str).tolist())

    # Production GPU requirement (`P0-04`): `--device cpu` WITHOUT `--allow-local-test-paths` MUST fail!
    parity_rep = staging_dir / "gpu_parity_report.json"
    monkeypatch.setattr(colab_mod, "COLAB_CONFINED_ROOT", iso)
    with pytest.raises(RuntimeError, match="CUDA GPU"):
        colab_mod.main(
            [
                "parity-probe-gpu",
                "--ref-npz",
                str(ref_npz),
                "--report-out",
                str(parity_rep),
                "--work-root",
                str(iso),
                "--scgpt-pretrained-dir",
                str(scgpt_dir),
                "--bundle-tar",
                str(tar_path),
                "--expected-bundle-sha256",
                tar_sha,
                "--device",
                "cpu",
                "--min-vocab-genes",
                "20",
            ]
        )

    # Run `parity-probe-gpu` & `encode-and-infer` directly on the `--mode prepare` archive (`P0-08` layout discovery!)
    colab_mod.main(
        [
            "parity-probe-gpu",
            "--ref-npz",
            str(ref_npz),
            "--report-out",
            str(parity_rep),
            "--work-root",
            str(iso),
            "--scgpt-pretrained-dir",
            str(scgpt_dir),
            "--bundle-tar",
            str(tar_path),
            "--expected-bundle-sha256",
            tar_sha,
            "--device",
            "cpu",
            "--min-vocab-genes",
            "20",
            "--allow-local-test-paths",
        ]
    )
    p_obj = json.loads(parity_rep.read_text(encoding="utf-8"))
    assert p_obj["overall_pass"] is True
    assert int(p_obj["n_deployed_scgpt_bundles_tested"]) == 4

    worker_out = staging_dir / "worker_out"
    colab_mod.main(
        [
            "encode-and-infer",
            "--work-root",
            str(iso),
            "--external-bags-index",
            str(prim_idx),
            "--scgpt-pretrained-dir",
            str(scgpt_dir),
            "--parity-report-json",
            str(parity_rep),
            "--output-dir",
            str(worker_out),
            "--protocols",
            "JointDev",
            "--device",
            "cpu",
            "--bundle-tar",
            str(tar_path),
            "--expected-bundle-sha256",
            tar_sha,
            "--min-vocab-genes",
            "20",
            "--allow-local-test-paths",
        ]
    )
    scgpt_pq = worker_out / "m6_scgpt_external_predictions.parquet"
    scgpt_rep = worker_out / "m6_scgpt_colab_worker_report.json"
    assert scgpt_pq.is_file() and scgpt_rep.is_file()
    scgpt_rep_obj = json.loads(scgpt_rep.read_text(encoding="utf-8"))
    parity_sha = hashlib.sha256(parity_rep.read_bytes()).hexdigest()
    # Direct worker report identity assertions — kills Survivor #5 on worker side immediately!
    assert scgpt_rep_obj["bundle_sha256"] == tar_sha
    assert scgpt_rep_obj["parity_report_sha256"] == parity_sha
    scgpt_out_df = pd.read_parquet(scgpt_pq)
    assert "Paired-ABMIL-MatchedBgAblation" in set(scgpt_out_df["model_name"].astype(str).tolist())  # `P2-01`!

    # Write checked-in style `gse245552_clinical_samples.json` WITHOUT age/sex first (`P1-07` non-assessable check),
    # plus `clin_245_with_demo.json` WITH age/sex for `--gse245552-clinical-json` CLI test!
    (iso / "src" / "crlm_v2" / "splits").mkdir(parents=True)
    (iso / "src" / "crlm_v2" / "splits" / "gse245552_clinical_samples.json").write_text(
        json.dumps({"samples": [{"donor": "Pt01", "tissue": "PT"}]}),
        encoding="utf-8",
    )
    clin_245_demo_json = staging_dir / "gse245552_clinical_with_demo.json"
    clin_245_demo_json.write_text(
        json.dumps({"samples": [{"donor": "P245_1", "age": 62, "sex": "M", "primary_site": "sigmoid"}]}),
        encoding="utf-8",
    )
    clin_178_json = staging_dir / "gse178318_clinical.json"
    clin_178_json.write_text(
        json.dumps(
            [
                {"donor_uid": "GSE178318::U1", "treatment_group": "untreated", "age": 62, "sex": "M", "primary_site": "sigmoid"},
                {"donor_uid": "GSE178318::U2", "treatment_group": "untreated", "age": 55, "sex": "F", "primary_site": "cecum"},
                {"donor_uid": "GSE178318::U3", "treatment_group": "untreated", "age": 70, "sex": "M", "primary_site": "rectum"},
                {"donor_uid": "GSE178318::C1", "treatment_group": "chemo", "age": 58, "sex": "F", "primary_site": "colon"},
                {"donor_uid": "GSE178318::C2", "treatment_group": "chemo", "age": 64, "sex": "M", "primary_site": "colon"},
                {"donor_uid": "GSE178318::C3", "treatment_group": "chemo", "age": 51, "sex": "F", "primary_site": "rectum"},
            ]
        ),
        encoding="utf-8",
    )

    # Verify non-assessable overlap audit when GSE245552 source has 0 age/sex records (`P1-07`)!
    na_audit = m6_mod.audit_gse178318_vs_gse245552_clinical_overlap(
        [{"donor_uid": "GSE245552::Pt01", "age": "", "sex": ""}],
        json.loads(clin_178_json.read_text(encoding="utf-8")),
    )
    assert na_audit["overlap_assessable"] is False
    assert na_audit["overlap_status"] == "NON_ASSESSABLE_INSUFFICIENT_COMPARABLE_DEMOGRAPHICS"
    assert na_audit["n_potential_age_sex_matches"] is None

    # Run M6 CLI (`--mode evaluate`) end-to-end!
    out_m6 = iso / "artifacts" / "m6_test_run"
    rc = m6_mod.main(
        [
            "--mode",
            "evaluate",
            "--repo-root",
            str(iso),
            "--external-bags-index",
            str(prim_idx),
            "--exploratory-225857-bags-index",
            str(exp225_idx),
            "--scgpt-predictions-parquet",
            str(scgpt_pq),
            "--scgpt-worker-report-json",
            str(scgpt_rep),
            "--scgpt-bundle-tar",
            str(tar_path),
            "--scgpt-parity-report-json",
            str(parity_rep),
            "--gse178318-clinical-json",
            str(clin_178_json),
            "--gse245552-clinical-json",
            str(clin_245_demo_json),
            "--output-dir",
            str(out_m6),
            "--n-boot",
            "200",
            "--allow-non-canonical-test-overrides",
        ]
    )
    assert rc == 0

    # Verify M6 summary handoff (`P0-09`)!
    nodes = json.loads((iso / "artifacts/provenance_dag.json").read_text(encoding="utf-8"))["nodes"]
    for path in (scgpt_pq, scgpt_rep, parity_rep, ref_npz):
        assert nodes[path.relative_to(iso).as_posix()]["stage"] == "M6"
    sum_obj = json.loads((out_m6 / "m6_summary_report.json").read_text(encoding="utf-8"))
    assert (
        sum_obj["primary_external_bags_index_rel_path"]
        == "artifacts/m6_unsealed_staging/primary/m6_external_bags_index.parquet"
    )
    assert sum_obj["primary_external_bags_index_sha256"] == hashlib.sha256(prim_idx.read_bytes()).hexdigest()

    # Verify external L-R lesion-first replicate averaging (`P0-04`, Survivor #8: 6 pairs, positive aligned mean, 100% concordance)!
    lr_ext_df = pd.read_csv(out_m6 / "m6_frozen_lr_external_scores.csv")
    assert len(lr_ext_df) == 1
    assert int(lr_ext_df.iloc[0]["n_ext_e1_tumor_pairs"]) == 6
    assert int(lr_ext_df.iloc[0]["n_ext_e1_quartets"]) == 3  # `s0920` unverified NC excluded (`P0-05`)!
    baseline = 10 * 10_000 / 2020
    p1_shift = (0.1 * 10_000 / 2002 + 40 * 10_000 / 2080) / 2 - baseline
    other_shift = 12 * 10_000 / 2024 - baseline
    assert float(lr_ext_df.iloc[0]["ext_mean_dt_aligned"]) == pytest.approx((p1_shift + 5 * other_shift) / 6)
    assert float(lr_ext_df.iloc[0]["ext_nontie_concordance"]) == 1.0

    # Exact SINGLE expected evidence level literal (`P1-14`: 6 all-pos pairs -> p=1/64<0.05 & 3 passing quartets -> Level-1)!
    adj_obj = json.loads((out_m6 / "m6_candidate_evidence_adjudication.json").read_text(encoding="utf-8"))
    assert adj_obj["m_cand"] == 1
    assert (
        adj_obj["primary_hk200_adjudications"][0]["base_level"]
        == "Level-1 [DUAL_SOURCE_CONVERGENT_AND_BG_PASSED]"
    )

    m8_df = pd.read_csv(out_m6 / "m6_eight_dim_metrics.csv")
    assert "EXT_E1" in set(m8_df["cohort_id"].tolist())
    mye_rows = m8_df[(m8_df["lineage"] == "Myeloid") & (m8_df["cohort_id"] == "EXT_E1")]
    assert len(mye_rows) == 8  # 4 arms x 2 representations (`PCA-32` & `scGPT-512`)
    assert (mye_rows["trainable_params"] > 0).all()

    tb_df = pd.read_csv(out_m6 / "m6_task_b_common_lesion_comparisons.csv")
    assert len(tb_df) > 0 and any(str(cid).startswith("TaskB_C1_") for cid in tb_df["comparison_id"])
    assert any(str(cid).startswith("TaskB_C3_") for cid in tb_df["comparison_id"])

    pt_c_df = pd.read_csv(out_m6 / "m6_patient_level_state_prop_contrasts.csv")
    pt_donors = set(pt_c_df["donor_uid"].tolist())
    assert len(pt_c_df) > 0 and "GSE225857::P0107" in pt_donors
    assert "GSE225857::s0816" not in pt_donors
    assert "GSE315534::P99" not in pt_donors  # Unverified P99 excluded (`P0-05`)!

    nonmet_df = pd.read_csv(out_m6 / "m6_gse315534_nonmet_pt_specificity.csv")
    assert len(nonmet_df) == 8 and (nonmet_df["n_nonmet_pt_bags"] == 1).all()

    code225_df = pd.read_csv(out_m6 / "m6_gse225857_code_level_descriptive.csv")
    row_816 = code225_df[code225_df["sample_code"] == "s0816"].iloc[0]
    assert bool(row_816["included_in_primary"]) is False and int(row_816["n_bags_observed"]) == 3

    uh_df = pd.read_csv(out_m6 / "m6_gse225857_union_header_sensitivity.csv")
    assert len(uh_df) == 1 and uh_df.iloc[0]["mask_policy"] == MASK_MODE_EXPLORATORY_HEADER
    assert int(uh_df.iloc[0]["n_quartets_225857"]) == 3

    c2_df = pd.read_csv(out_m6 / "m6_c2_normal_fp_comparisons.csv")
    emtab_c2 = c2_df[c2_df["cohort_id"] == "E-MTAB-11536"]
    assert len(emtab_c2) > 0 and set(emtab_c2["organ_stratum"].tolist()) == {"LV", "CL", "CA"}
    cl_c2 = emtab_c2[emtab_c2["organ_stratum"] == "CL"]
    assert len(cl_c2) > 0 and (cl_c2["n_common_normal_donors"] == 0).all()

    g178_obj = json.loads((out_m6 / "m6_gse178318_stratified_and_overlap_audit.json").read_text(encoding="utf-8"))
    strata_178 = {r["treatment_stratum"] for r in g178_obj["stratified_metrics"]}
    assert {"3_untreated", "3_chemo", "6_pooled", "overlap_excluded"}.issubset(strata_178)
    assert g178_obj["clinical_overlap_audit_vs_gse245552"]["overlap_assessable"] is True
    assert len(g178_obj["clinical_overlap_audit_vs_gse245552"]["matched_gse178318_donor_uids"]) == 1

    # GSE203608 (`P1-08` & `P1-14`): non-empty checks + `with_donor49` (4), `without_donor49` (3, retaining 149!), `mss_pairs_only` (4)!
    g203_df = pd.read_csv(out_m6 / "m6_gse203608_donor49_sensitivity.csv")
    w_with49 = g203_df[(g203_df["donor49_sensitivity"] == "with_donor49") & (g203_df["lineage"] == "Myeloid")]
    w_no49 = g203_df[(g203_df["donor49_sensitivity"] == "without_donor49") & (g203_df["lineage"] == "Myeloid")]
    w_mss = g203_df[(g203_df["donor49_sensitivity"] == "mss_pairs_only") & (g203_df["lineage"] == "Myeloid")]
    assert len(w_with49) == 8 and (w_with49["task_b_n_pair"] == 4).all()
    assert len(w_no49) == 8 and (w_no49["task_b_n_pair"] == 3).all()
    assert len(w_mss) == 8 and (w_mss["task_b_n_pair"] == 4).all()

    # GSE298084 reports the signed liver-minus-colon contrast for each deployment.
    g298_df = pd.read_csv(out_m6 / "m6_gse298084_peritumoral_exploratory.csv")
    g298_mye = g298_df[g298_df["lineage"] == "Myeloid"]
    assert len(g298_mye) == 8
    assert (g298_mye["n_evaluable_pairs"] == 1).all()
    predictions = pd.read_parquet(out_m6 / "m6_external_predictions.parquet")
    peritumoral = predictions[
        (predictions["cohort_id"] == "GSE298084") & (predictions["lineage"] == "Myeloid")
        & ~predictions["is_abstained"]
    ]
    deployment = ["protocol", "model_name", "representation"]
    expected = peritumoral.pivot(index=deployment, columns="tissue_type", values="s_bar")
    delta = expected["NL"] - expected["NC"]
    assert (delta.abs() >= 1e-12).all()
    output = g298_mye.set_index(deployment).loc[delta.index]
    np.testing.assert_allclose(output["mean_liver_minus_colon_s_bar"], delta, rtol=0.0, atol=1e-12)
    assert (output["wins_liver_gt_colon"] == (delta > 0).astype(int)).all()
    assert (output["losses_liver_lt_colon"] == (delta < 0).astype(int)).all()

    c1c3_obj = json.loads((out_m6 / "m6_c1_c3_comparisons.json").read_text(encoding="utf-8"))
    c1c3_ids = {str(r["comparison_id"]) for r in c1c3_obj["comparisons"]}
    assert any(cid.startswith("C1_") for cid in c1c3_ids) and any(cid.startswith("C3_") for cid in c1c3_ids)

    # ------------------------------------------------------------------
    # Explicit Negative Falsification Suite (`#110`, Survivors #3, #4, #5, `P0-02`..`P0-10`, `P1-01`, `P1-02`, `P1-07`)
    # ------------------------------------------------------------------
    # (a) Survivor #3: Wrong `--expected-bundle-sha256` MUST fail worker `encode-and-infer` & `parity-probe-gpu`!
    with pytest.raises(RuntimeError, match="SHA-256"):
        colab_mod.main(
            [
                "encode-and-infer",
                "--work-root",
                str(iso),
                "--external-bags-index",
                str(prim_idx),
                "--scgpt-pretrained-dir",
                str(scgpt_dir),
                "--parity-report-json",
                str(parity_rep),
                "--output-dir",
                str(staging_dir / "bad_exp_sha"),
                "--protocols",
                "JointDev",
                "--device",
                "cpu",
                "--bundle-tar",
                str(tar_path),
                "--expected-bundle-sha256",
                "a" * 64,
                "--min-vocab-genes",
                "20",
                "--allow-local-test-paths",
            ]
        )

    # (b) Survivor #4: Tampering `bundle_sha256` OR `payload_manifest_sha256` in `gpu_parity_report.json` MUST fail worker!
    for bad_key, bad_val in (("bundle_sha256", "b" * 64), ("payload_manifest_sha256", "c" * 64)):
        bad_par_p = staging_dir / f"bad_par_{bad_key}.json"
        bad_par_obj = dict(p_obj)
        bad_par_obj[bad_key] = bad_val
        bad_par_p.write_text(json.dumps(bad_par_obj), encoding="utf-8")
        with pytest.raises(RuntimeError, match=bad_key):
            colab_mod.main(
                [
                    "encode-and-infer",
                    "--work-root",
                    str(iso),
                    "--external-bags-index",
                    str(prim_idx),
                    "--scgpt-pretrained-dir",
                    str(scgpt_dir),
                    "--parity-report-json",
                    str(bad_par_p),
                    "--output-dir",
                    str(staging_dir / f"out_{bad_key}"),
                    "--protocols",
                    "JointDev",
                    "--device",
                    "cpu",
                    "--bundle-tar",
                    str(tar_path),
                    "--expected-bundle-sha256",
                    tar_sha,
                    "--min-vocab-genes",
                    "20",
                    "--allow-local-test-paths",
                ]
            )

    # (c) `P0-04`: Unlisted `--external-bags-index` (absent from verified tar) MUST fail worker!
    unlisted_idx = staging_dir / "primary" / "unlisted_copy_index.parquet"
    shutil.copyfile(prim_idx, unlisted_idx)
    with pytest.raises(RuntimeError, match="UNVERIFIED INDEX ABORT"):
        colab_mod.main(
            [
                "encode-and-infer",
                "--work-root",
                str(iso),
                "--external-bags-index",
                str(unlisted_idx),
                "--scgpt-pretrained-dir",
                str(scgpt_dir),
                "--parity-report-json",
                str(parity_rep),
                "--output-dir",
                str(staging_dir / "out_unlisted"),
                "--protocols",
                "JointDev",
                "--device",
                "cpu",
                "--bundle-tar",
                str(tar_path),
                "--expected-bundle-sha256",
                tar_sha,
                "--min-vocab-genes",
                "20",
                "--allow-local-test-paths",
            ]
        )

    # (d) Survivor #5 & `P0-04`: Zeroed `bundle_sha256` OR `parity_report_sha256` in worker report MUST fail local import!
    for z_key in ("bundle_sha256", "parity_report_sha256"):
        z_rep_p = staging_dir / f"zero_{z_key}_report.json"
        z_rep_obj = dict(scgpt_rep_obj)
        z_rep_obj[z_key] = "0" * 64
        z_rep_p.write_text(json.dumps(z_rep_obj), encoding="utf-8")
        with pytest.raises(ValueError, match=z_key):
            m6_mod.main(
                [
                    "--mode",
                    "evaluate",
                    "--repo-root",
                    str(iso),
                    "--external-bags-index",
                    str(prim_idx),
                    "--exploratory-225857-bags-index",
                    str(exp225_idx),
                    "--scgpt-predictions-parquet",
                    str(scgpt_pq),
                    "--scgpt-worker-report-json",
                    str(z_rep_p),
                    "--scgpt-bundle-tar",
                    str(tar_path),
                    "--scgpt-parity-report-json",
                    str(parity_rep),
                    "--gse178318-clinical-json",
                    str(clin_178_json),
                    "--output-dir",
                    str(iso / "artifacts" / f"m6_bad_{z_key}"),
                    "--n-boot",
                    "50",
                    "--allow-non-canonical-test-overrides",
                ]
            )

    # (e) Passing union-header GSE225857 index as PRIMARY `--external-bags-index` MUST fail (`P0-06`)!
    with pytest.raises(ValueError, match="PRIMARY MASK POLICY VIOLATION"):
        m6_mod.main(
            [
                "--mode",
                "evaluate",
                "--repo-root",
                str(iso),
                "--external-bags-index",
                str(exp225_idx),
                "--output-dir",
                str(iso / "artifacts" / "m6_bad_mask"),
                "--n-boot",
                "50",
                "--allow-non-canonical-test-overrides",
                "--allow-missing-scgpt-for-test",
            ]
        )
    # Empty sensitivity index when GSE225857 primary data is present MUST ALSO fail (`P0-06`)!
    empty_sens_idx = m6_mod.export_m6_external_bags_for_colab(
        iso,
        {"Myeloid": [], "T_NK": [], "B_Plasma": []},
        staging_dir / "empty_sens_225",
        default_mask_mode=MASK_MODE_EXPLORATORY_HEADER,
        build_colab_archive=False,
        register_provenance=False,
        allow_non_canonical_test_overrides=True,
    )
    assert list(pd.read_parquet(empty_sens_idx).columns) == list(m6_mod.EXPORTED_BAGS_INDEX_COLUMNS)  # `P2-02`!
    with pytest.raises(ValueError, match="exploratory union-header index mismatch"):
        m6_mod.main(
            [
                "--mode",
                "evaluate",
                "--repo-root",
                str(iso),
                "--external-bags-index",
                str(prim_idx),
                "--exploratory-225857-bags-index",
                str(empty_sens_idx),
                "--scgpt-predictions-parquet",
                str(scgpt_pq),
                "--scgpt-worker-report-json",
                str(scgpt_rep),
                "--gse178318-clinical-json",
                str(clin_178_json),
                "--output-dir",
                str(iso / "artifacts" / "m6_bad_empty_sens"),
                "--n-boot",
                "50",
                "--allow-non-canonical-test-overrides",
            ]
        )

    # (f) Injecting a `GSE335552` row into precomputed scGPT predictions OR tampering in-memory `s_bar=825` MUST fail (`P0-04`, `P0-06`)!
    prim_bags_loaded, prim_subpops_loaded, prim_sidecars_loaded, _ = m6_mod.load_exported_m6_external_bags(
        iso,
        prim_idx,
        gate_axis_genes=compact_gate_axis,
        subpop_cfg=subpop_cfg,
        allow_non_canonical_test_overrides=True,
    )
    bad_scgpt_df = pd.read_parquet(scgpt_pq)
    gse335_row = bad_scgpt_df.iloc[[0]].copy()
    gse335_row["cohort_id"] = "GSE335552"
    gse335_row["bag_key"] = "GSE335552::M131::LM::L1::LIB::Myeloid"
    with pytest.raises(RuntimeError, match="GSE335552"):
        m6_mod.evaluate_external_suite(
            iso,
            bags_by_lineage=prim_bags_loaded,
            subpop_evals_by_bag_key=prim_subpops_loaded,
            bag_sidecar_metadata=prim_sidecars_loaded,
            precomputed_scgpt_predictions=pd.concat([bad_scgpt_df, gse335_row], ignore_index=True),
            scgpt_worker_report=scgpt_rep_obj,
            scgpt_parquet_path=scgpt_pq,
            output_dir=iso / "artifacts" / "m6_bad_335",
            n_boot=50,
            register_provenance=False,
            allow_non_canonical_test_overrides=True,
        )

    inmem_tampered = bad_scgpt_df.copy()
    inmem_tampered.loc[0, "s_bar"] = 825.0
    with pytest.raises(ValueError, match="TAMPERED IN-MEMORY M6 scGPT FRAME"):
        m6_mod.evaluate_external_suite(
            iso,
            bags_by_lineage=prim_bags_loaded,
            subpop_evals_by_bag_key=prim_subpops_loaded,
            bag_sidecar_metadata=prim_sidecars_loaded,
            precomputed_scgpt_predictions=inmem_tampered,
            scgpt_worker_report=scgpt_rep_obj,
            scgpt_parquet_path=scgpt_pq,
            output_dir=iso / "artifacts" / "m6_bad_inmem",
            n_boot=50,
            register_provenance=False,
            allow_non_canonical_test_overrides=True,
        )

    # (g) Tampering 1 byte of worker Parquet on disk MUST fail SHA-256 verification (`P0-08`)!
    tampered_pq = staging_dir / "tampered_scgpt.parquet"
    bad_scgpt_df2 = bad_scgpt_df.copy()
    bad_scgpt_df2.loc[0, "s_bar"] = float(bad_scgpt_df2.loc[0, "s_bar"]) + 1.0
    bad_scgpt_df2.to_parquet(tampered_pq, index=False)
    with pytest.raises(ValueError, match="TAMPERED M6 scGPT SHARD"):
        m6_mod.main(
            [
                "--mode",
                "evaluate",
                "--repo-root",
                str(iso),
                "--external-bags-index",
                str(prim_idx),
                "--exploratory-225857-bags-index",
                str(exp225_idx),
                "--scgpt-predictions-parquet",
                str(tampered_pq),
                "--scgpt-worker-report-json",
                str(scgpt_rep),
                "--output-dir",
                str(iso / "artifacts" / "m6_bad_sha"),
                "--n-boot",
                "50",
                "--allow-non-canonical-test-overrides",
            ]
        )

    # (h) Escaping `meta_rel_path` (`../outside.json` OR sibling staging dir) inside bag index MUST raise ValueError (`P0-02`, `P1-01`)!
    esc_idx_df = pd.read_parquet(prim_idx)
    esc_idx_df.loc[0, "meta_rel_path"] = "../outside.json"
    esc_idx_p = staging_dir / "primary" / "escaping_index.parquet"
    esc_idx_df.to_parquet(esc_idx_p, index=False)
    with pytest.raises(ValueError, match="Escaping or absolute"):
        m6_mod.load_exported_m6_external_bags(
            iso,
            esc_idx_p,
            gate_axis_genes=compact_gate_axis,
            subpop_cfg=subpop_cfg,
            allow_non_canonical_test_overrides=True,
        )

    # (i) `P1-01` & `P0-10`: Passing `--allow-non-canonical-test-overrides` into canonical `artifacts/m6` OR canonical empty bags MUST fail!
    with pytest.raises(ValueError, match="canonical"):
        m6_mod.main(
            [
                "--mode",
                "evaluate",
                "--repo-root",
                str(iso),
                "--external-bags-index",
                str(prim_idx),
                "--allow-non-canonical-test-overrides",
            ]
        )
    with pytest.raises(ValueError, match="zero external bags"):
        m6_mod.evaluate_external_suite(
            iso,
            bags_by_lineage={"Myeloid": [], "T_NK": [], "B_Plasma": []},
            subpop_evals_by_bag_key={},
            primary_bags_index_path=prim_idx,
            extra_provenance_inputs=[prim_idx],
        )


#!/usr/bin/env python3
"""M4 Tier-1: Core 3 Models + Matched-Hyperparameter Background Ablation across All Dev & LOCO Protocols.

Implements V2.7 Master Specification §1.3 (items 1, 3, 4, 5), §2.2 item 4, and Part 04 §4 item 2:
- Hard startup guard: `assert_stage_sandbox_active("M4_TIER0_TIER1")` BEFORE reading any file.
- Strict Tier-0 release gate admission: verifies `tier0_resource_pilot.json` (`tier0_gate_passed == True`,
  `scgpt_sample_min_2000_cells`, `mil_train_min_200_steps`, `stage_tests_1_to_9_and_16_passed`, live JUnit check),
  `scgpt_weights_manifest.json` (`parity_pass == True`, exact `0.0` same-backend invariants), AND verifies
  loaded `scgpt_human` checkpoint file SHA-256 digests match the manifest before encoding.
- Strict LOCO & outer-fold donor isolation: loads ONLY `task["train_donors"]` BEFORE `fit(...)`, and loads
  `task["test_donors"]` ONLY post-fit during evaluation (so unreadable target-cohort files never block LOCO `fit()`).
- Runs ALL 4 protocols x 3 lineages x 2 representations (`PCA-32`, `scGPT-512`) x 4 model arms:
    1. `MeanPool-Linear`
    2. `Paired-ABMIL` (standalone inner-OOF grid selection)
    3. `PairedBgMIL` (full 32-grid 7-set zero-safe background constraints)
    4. `Paired-ABMIL-MatchedBgAblation` (exact Master Spec §1.3 item 5 matched-hyperparameter ablation holding
       fixed `PairedBgMIL`'s inner-OOF-selected `(lambda_pair*, lambda_l2*)` with background weights set to 0!)
- Evaluates BOTH end-to-end coverage (`n_predicted / n_m2_total`, explicitly exposing upstream low-cell abstentions)
  and conditional coverage (`n_predicted / n_m2_eligible`), exact donor-organ mean thresholding, all 8 V2.7 evaluation
  dimensions (`pair_mean_D_T`, `quartet_mean_D_T_minus_D_N`, `weighted_ece`, `n_lineages_with_quartet`), per-bag cell
  and gene attribution conservation residuals (`mean_beta0` exported for BOTH `PCA-32` and `scGPT-512`), a weighted
  reliability calibration figure, and complete ProvenanceDAG registration including all consumed mmap store files.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import gc
import hashlib
import json
import math
import multiprocessing
import os
import resource
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

_REPO_ROOT_DEFAULT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT_DEFAULT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT_DEFAULT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import torch
import yaml
from scipy.optimize import minimize
from scipy.stats import beta as beta_dist
from sklearn.metrics import average_precision_score, roc_auc_score

from crlm_v2.encoders.fold_pca import (
    BagExpressionInput,
    compute_inner_fold_train_axis,
    load_lineage_bags_from_m1_m2,
)
from crlm_v2.encoders.lazy_mmap_cache import LazyMmapEmbeddingCache
from crlm_v2.encoders.scgpt_deterministic import ScGPTDeterministicEncoder
from crlm_v2.infra.determinism import configure_deterministic_fp32, make_numpy_rng
from crlm_v2.infra.firewall import guarded_open, validate_path_access
from crlm_v2.infra.provenance import ProvenanceDAG
from crlm_v2.infra.sandbox_runner import assert_stage_sandbox_active
from crlm_v2.models.fit_operator import (
    BagMeta,
    BagPredictionResult,
    HyperparamGamma,
    PredictorT,
    compute_lesion_weights,
    fit,
)
from crlm_v2.models.paired_bg_mil import CORE_TIER1_MODEL_NAMES


STAGE_NAME = "M4_TIER0_TIER1"
PRODUCER_NAME = "scripts/m4_tier1_core_models.py"
CANONICAL_LINEAGES: Tuple[str, ...] = ("T_NK", "Myeloid", "B_Plasma")
TIER1_PROTOCOLS: Tuple[str, ...] = (
    "JointDev_5Fold",
    "Dev245_5Fold",
    "LOCO_245_to_164",
    "LOCO_164_to_245",
)
TIER1_REPRESENTATIONS: Tuple[str, ...] = ("PCA-32", "scGPT-512")
MATCHED_BG_ABLATION_NAME: str = "Paired-ABMIL-MatchedBgAblation"
TIER1_ALL_MODELS: Tuple[str, ...] = (*CORE_TIER1_MODEL_NAMES, MATCHED_BG_ABLATION_NAME)


def _cur_cpu_rss_mib() -> float:
    return round(float(psutil.Process(os.getpid()).memory_info().rss) / (1024.0 * 1024.0), 2)


def _peak_cpu_rss_mib() -> float:
    ru_max = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    cur_rss = float(psutil.Process(os.getpid()).memory_info().rss) / (1024.0 * 1024.0)
    return round(max(ru_max, cur_rss), 2)


def _peak_accel_mib(device_str: str) -> Optional[float]:
    if device_str.startswith("cuda") and torch.cuda.is_available():
        return round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)
    if device_str.startswith("xpu") and hasattr(torch, "xpu") and torch.xpu.is_available():
        return round(float(torch.xpu.max_memory_allocated()) / (1024.0 * 1024.0), 2)
    return None


def _reset_accel_peak_stats(device_str: str) -> None:
    if device_str.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    elif device_str.startswith("xpu") and hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.reset_peak_memory_stats()


def _sha256_guarded(path: Path, *, repo_root: Path) -> str:
    h = hashlib.sha256()
    with guarded_open(path, "rb", stage=STAGE_NAME, repo_root=repo_root, compute_sha256=True) as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _verify_junit_stage_tests(repo_root: Path, *, stage: str = STAGE_NAME) -> Dict[str, Any]:
    """Independently verify `artifacts/audit_logs/junit_stage_<stage>.xml` covers required tests with 0 fail/skip."""
    root = repo_root.resolve()
    dag_cfg_path = root / "configs" / "stage_test_dag.yaml"
    junit_path = root / "artifacts" / "audit_logs" / f"junit_stage_{stage}.xml"

    with guarded_open(dag_cfg_path, "rb", stage=stage, repo_root=root, compute_sha256=True) as fh:
        dag_cfg = yaml.safe_load(fh.read().decode("utf-8"))
    req_ids = [int(tid) for tid in dag_cfg["stages"][stage]["required_tests"]]
    required_canon_names = [str(dag_cfg["tests"][tid]["canonical_name"]) for tid in req_ids]

    if not junit_path.is_file():
        return {"passed": False, "reason": "missing_junit_xml", "missing_canonical_tests": required_canon_names}

    with guarded_open(junit_path, "rb", stage=stage, repo_root=root, compute_sha256=True) as fh:
        tree_root = ET.fromstring(fh.read())

    cases = list(tree_root.iter("testcase"))
    passed_names: set[str] = set()
    n_fail = n_err = n_skip = 0
    for tc in cases:
        if tc.find("failure") is not None:
            n_fail += 1
        elif tc.find("error") is not None:
            n_err += 1
        elif tc.find("skipped") is not None:
            n_skip += 1
        else:
            passed_names.add(str(tc.attrib.get("name", "")))

    missing = [cn for cn in required_canon_names if cn not in passed_names]
    ok = (len(cases) >= len(required_canon_names)) and (n_fail == 0) and (n_err == 0) and (n_skip == 0) and (not missing)
    return {
        "passed": ok,
        "total_cases": len(cases),
        "failures": n_fail,
        "errors": n_err,
        "skipped": n_skip,
        "missing_canonical_tests": missing,
    }


def _weighted_binary_metrics(
    y: np.ndarray,
    y_hat: np.ndarray,
    w: np.ndarray,
) -> Dict[str, float]:
    """Compute lesion-weighted Sensitivity, Specificity, Balanced Accuracy, F1, and MCC."""
    w_sum = float(np.sum(w))
    if w_sum <= 0.0:
        return {k: float("nan") for k in ("sens", "spec", "bal_acc", "f1", "mcc")}
    wn = w / w_sum
    tp = float(np.sum(wn[(y == 1) & (y_hat == 1)]))
    fn = float(np.sum(wn[(y == 1) & (y_hat == 0)]))
    tn = float(np.sum(wn[(y == 0) & (y_hat == 0)]))
    fp = float(np.sum(wn[(y == 0) & (y_hat == 1)]))

    sens = tp / (tp + fn) if (tp + fn) > 0.0 else float("nan")
    spec = tn / (tn + fp) if (tn + fp) > 0.0 else float("nan")
    bal_acc = 0.5 * (sens + spec) if (np.isfinite(sens) and np.isfinite(spec)) else float("nan")
    f1_den = 2.0 * tp + fp + fn
    f1 = (2.0 * tp / f1_den) if f1_den > 0.0 else 0.0
    mcc_den = math.sqrt(max(0.0, (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = ((tp * tn - fp * fn) / mcc_den) if mcc_den > 0.0 else 0.0
    return {
        "sens": sens,
        "spec": spec,
        "bal_acc": bal_acc,
        "f1": f1,
        "mcc": mcc,
    }


def _weighted_ece(p: np.ndarray, y: np.ndarray, w: np.ndarray, n_bins: int = 10) -> float:
    """Compute 10-bin lesion-weighted Expected Calibration Error (ECE)."""
    w_sum = float(np.sum(w))
    if w_sum <= 0.0 or len(p) == 0:
        return float("nan")
    wn = w / w_sum
    p_clip = np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0)
    y_f = np.asarray(y, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b_i in range(n_bins):
        lo, hi = edges[b_i], edges[b_i + 1]
        if b_i == n_bins - 1:
            mask = (p_clip >= lo) & (p_clip <= hi)
        else:
            mask = (p_clip >= lo) & (p_clip < hi)
        wb = float(np.sum(wn[mask]))
        if wb > 0.0:
            conf = float(np.sum(wn[mask] * p_clip[mask])) / wb
            acc = float(np.sum(wn[mask] * y_f[mask])) / wb
            ece += wb * abs(acc - conf)
    return float(ece)


def _fit_calibration_slope_intercept(
    p: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
) -> Tuple[float, float]:
    """Weighted logistic calibration slope & intercept on logit(p)."""
    p_clip = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    logits = np.log(p_clip / (1.0 - p_clip))
    y_f = np.asarray(y, dtype=np.float64)
    w_f = np.asarray(w, dtype=np.float64)
    if np.sum(w_f) <= 0.0 or np.std(logits) < 1e-8 or len(np.unique(y_f)) < 2:
        return float("nan"), float("nan")
    w_n = w_f / np.sum(w_f)

    def _obj(params: np.ndarray) -> Tuple[float, np.ndarray]:
        a, c = float(params[0]), float(params[1])
        z = a * logits + c
        loss = float(np.sum(w_n * (np.logaddexp(0.0, z) - y_f * z)) + 1e-5 * ((a - 1.0) ** 2 + c ** 2))
        q = 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))
        diff = w_n * (q - y_f)
        ga = float(np.sum(diff * logits) + 2e-5 * (a - 1.0))
        gc = float(np.sum(diff) + 2e-5 * c)
        return loss, np.asarray([ga, gc], dtype=np.float64)

    res = minimize(
        _obj,
        x0=np.asarray([1.0, 0.0], dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        bounds=[(-20.0, 20.0), (-20.0, 20.0)],
    )
    return float(res.x[0]), float(res.x[1])


def _clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float, float]:
    """Exact two-sided (1-alpha) Clopper-Pearson binomial CI + exact one-sided (1-alpha) upper bound."""
    if n <= 0:
        return float("nan"), float("nan"), float("nan")
    lo = 0.0 if k <= 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k >= n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    ub_1s = 1.0 if k >= n else float(beta_dist.ppf(1.0 - alpha, k + 1, n - k))
    return lo, hi, ub_1s


WEIGHTED_BOOT_METRIC_KEYS: Tuple[str, ...] = (
    "weighted_auroc",
    "weighted_ap",
    "weighted_pos_rate",
    "weighted_brier",
    "weighted_ece",
    "weighted_sens_at_0",
    "weighted_spec_at_0",
    "weighted_bal_acc_at_0",
    "weighted_f1_at_0",
    "weighted_mcc_at_0",
    "weighted_sens_at_sens75",
    "weighted_spec_at_sens75",
    "weighted_bal_acc_at_sens75",
    "weighted_f1_at_sens75",
    "weighted_mcc_at_sens75",
)


def _empty_weighted_boot_cis() -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k in WEIGHTED_BOOT_METRIC_KEYS:
        out[f"{k}_ci_lo"] = float("nan")
        out[f"{k}_ci_hi"] = float("nan")
    return out


def _prepare_lineage_tumor_boot_arrays(
    tum_df: pd.DataFrame,
    donors_universe: Sequence[str],
) -> Optional[Dict[str, Any]]:
    """Precompute donor-indexed sufficient statistics on one lineage's predicted tumor bags."""
    if len(tum_df) == 0:
        return None
    n_u = len(donors_universe)
    u_map = {str(d): i for i, d in enumerate(donors_universe)}

    metas = [
        BagMeta(
            str(r.bag_key), str(r.cohort_id), str(r.donor_uid),
            str(r.tissue_type), str(r.lesion_uid), str(r.library_uid), str(r.lineage),
        )
        for r in tum_df.itertuples(index=False)
    ]
    w_raw = compute_lesion_weights(metas)
    w_sum = float(np.sum(w_raw))
    if w_sum <= 0.0:
        return None
    w_norm = w_raw / w_sum

    y_f = (tum_df["tissue_type"] == "LM").astype(np.float64).to_numpy()
    s_f = tum_df["s_bar"].to_numpy(dtype=np.float64)
    p_f = np.clip(tum_df["p_T"].to_numpy(dtype=np.float64), 0.0, 1.0)
    yh0 = tum_df["y_hat_0"].astype(np.int64).to_numpy()
    yh75 = tum_df["y_hat_sens75"].astype(np.int64).to_numpy()
    d_idx = np.asarray([u_map[str(d)] for d in tum_df["donor_uid"].astype(str)], dtype=np.int64)

    d2w = np.zeros((n_u, len(y_f)), dtype=np.float64)
    for j in range(len(y_f)):
        d2w[d_idx[j], j] = w_norm[j]

    uniq_desc = np.unique(s_f)[::-1]
    n_k = len(uniq_desc)
    score_to_k = {float(v): k for k, v in enumerate(uniq_desc)}
    m_pos = np.zeros((len(y_f), n_k), dtype=np.float64)
    m_neg = np.zeros((len(y_f), n_k), dtype=np.float64)
    for j in range(len(y_f)):
        k = score_to_k[float(s_f[j])]
        if y_f[j] >= 0.5:
            m_pos[j, k] = 1.0
        else:
            m_neg[j, k] = 1.0

    edges = np.linspace(0.0, 1.0, 11)
    bin_w = np.zeros((len(y_f), 10), dtype=np.float64)
    bin_p = np.zeros((len(y_f), 10), dtype=np.float64)
    bin_y = np.zeros((len(y_f), 10), dtype=np.float64)
    for bi in range(10):
        lo, hi = edges[bi], edges[bi + 1]
        mask = (p_f >= lo) & (p_f <= hi if bi == 9 else p_f < hi)
        bin_w[mask, bi] = 1.0
        bin_p[mask, bi] = p_f[mask]
        bin_y[mask, bi] = y_f[mask]

    def _conf_vecs(yh: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return (
            d2w @ ((y_f == 1.0) & (yh == 1)).astype(np.float64),
            d2w @ ((y_f == 1.0) & (yh == 0)).astype(np.float64),
            d2w @ ((y_f == 0.0) & (yh == 0)).astype(np.float64),
            d2w @ ((y_f == 0.0) & (yh == 1)).astype(np.float64),
        )

    return {
        "d_mass": d2w.sum(axis=1),  # (U,)
        "d_brier": d2w @ ((p_f - y_f) ** 2),  # (U,)
        "d_pos_wt": d2w @ y_f,  # (U,)
        "d_pos_k": d2w @ m_pos,  # (U, K)
        "d_neg_k": d2w @ m_neg,  # (U, K)
        "d_bin_w": d2w @ bin_w,  # (U, 10)
        "d_bin_p": d2w @ bin_p,  # (U, 10)
        "d_bin_y": d2w @ bin_y,  # (U, 10)
        "conf0": _conf_vecs(yh0),
        "conf75": _conf_vecs(yh75),
    }


def _eval_chunk_on_prepared_tumor(counts: np.ndarray, prep: Mapping[str, Any]) -> Dict[str, np.ndarray]:
    """Evaluate all weighted tumor metrics on a `(B_chunk, U)` donor-multiplicity matrix (NaN where undefined)."""
    bsz = counts.shape[0]
    out = {k: np.full(bsz, np.nan, dtype=np.float64) for k in WEIGHTED_BOOT_METRIC_KEYS}

    mass = counts @ prep["d_mass"]  # (B,)
    ok_mass = mass > 1e-15
    if not np.any(ok_mass):
        return out
    inv_m = np.where(ok_mass, 1.0 / np.maximum(mass, 1e-30), 0.0)

    # Brier, weighted pos rate, and weighted ECE are defined whenever ok_mass holds (EVEN if single-class!)
    out["weighted_brier"][ok_mass] = ((counts @ prep["d_brier"]) * inv_m)[ok_mass]
    out["weighted_pos_rate"][ok_mass] = ((counts @ prep["d_pos_wt"]) * inv_m)[ok_mass]

    bw = (counts @ prep["d_bin_w"]) * inv_m[:, None]
    bp = (counts @ prep["d_bin_p"]) * inv_m[:, None]
    by = (counts @ prep["d_bin_y"]) * inv_m[:, None]
    ece_vec = np.sum(np.abs(by - bp), axis=1)  # sum_b wb * |acc_b - conf_b| == sum_b |by - bp|!
    out["weighted_ece"][ok_mass] = ece_vec[ok_mass]

    # AUROC & AP (require dual class in resampled set)
    pos_k = (counts @ prep["d_pos_k"]) * inv_m[:, None]
    neg_k = (counts @ prep["d_neg_k"]) * inv_m[:, None]
    tot_pos = np.sum(pos_k, axis=1)
    tot_neg = np.sum(neg_k, axis=1)
    dual = ok_mass & (tot_pos > 1e-15) & (tot_neg > 1e-15)
    if np.any(dual):
        pk = pos_k[dual]
        nk = neg_k[dual]
        tp_t = tot_pos[dual]
        tn_t = tot_neg[dual]
        cum_neg = np.cumsum(nk, axis=1)
        concordant = np.sum(pk * ((tn_t[:, None] - cum_neg) + 0.5 * nk), axis=1)
        out["weighted_auroc"][dual] = concordant / (tp_t * tn_t)

        cum_pos = np.cumsum(pk, axis=1)
        cum_tot = cum_pos + cum_neg
        prec = np.divide(cum_pos, cum_tot, out=np.zeros_like(cum_pos), where=cum_tot > 0.0)
        out["weighted_ap"][dual] = np.sum(pk * prec, axis=1) / tp_t

    # Working-point binary metrics (@0 and @sens75) matching `_weighted_binary_metrics`
    for suffix, key_c in (("at_0", "conf0"), ("at_sens75", "conf75")):
        d_tp, d_fn, d_tn, d_fp = prep[key_c]
        tp = (counts @ d_tp) * inv_m
        fn = (counts @ d_fn) * inv_m
        tn = (counts @ d_tn) * inv_m
        fp = (counts @ d_fp) * inv_m

        has_p = ok_mass & ((tp + fn) > 1e-15)
        has_n = ok_mass & ((tn + fp) > 1e-15)
        has_both = has_p & has_n

        if np.any(has_p):
            out[f"weighted_sens_{suffix}"][has_p] = tp[has_p] / (tp[has_p] + fn[has_p])
        if np.any(has_n):
            out[f"weighted_spec_{suffix}"][has_n] = tn[has_n] / (tn[has_n] + fp[has_n])
        if np.any(has_both):
            out[f"weighted_bal_acc_{suffix}"][has_both] = 0.5 * (
                out[f"weighted_sens_{suffix}"][has_both] + out[f"weighted_spec_{suffix}"][has_both]
            )
        f1_den = 2.0 * tp + fp + fn
        out[f"weighted_f1_{suffix}"][ok_mass] = np.where(
            f1_den[ok_mass] > 1e-15,
            2.0 * tp[ok_mass] / np.maximum(f1_den[ok_mass], 1e-30),
            0.0,
        )
        mcc_den = np.sqrt(np.maximum(0.0, (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
        out[f"weighted_mcc_{suffix}"][ok_mass] = np.where(
            mcc_den[ok_mass] > 1e-15,
            (tp[ok_mass] * tn[ok_mass] - fp[ok_mass] * fn[ok_mass]) / np.maximum(mcc_den[ok_mass], 1e-30),
            0.0,
        )
    return out


def _donor_cluster_bootstrap_weighted_cis(
    tum_df: pd.DataFrame,
    *,
    n_boot: int = 10000,
    seed_tokens: Tuple[object, ...] = (),
) -> Dict[str, float]:
    """Deterministic B=10,000 whole-donor cluster bootstrap 95% CIs for all weighted tumor metrics."""
    out = _empty_weighted_boot_cis()
    if n_boot <= 0 or len(tum_df) == 0:
        return out
    donors = sorted(tum_df["donor_uid"].astype(str).unique().tolist())
    n_d = len(donors)
    if n_d < 2:
        return out
    prep = _prepare_lineage_tumor_boot_arrays(tum_df, donors)
    if prep is None:
        return out

    rng = make_numpy_rng("boot_ci", *seed_tokens)
    accum: Dict[str, List[np.ndarray]] = {k: [] for k in WEIGHTED_BOOT_METRIC_KEYS}
    d_arange = np.arange(n_d, dtype=np.int64)
    chunk_sz = 2000
    done = 0
    while done < n_boot:
        cur = min(chunk_sz, n_boot - done)
        done += cur
        draws = rng.integers(0, n_d, size=(cur, n_d))
        counts = (draws[:, :, None] == d_arange[None, None, :]).sum(axis=1).astype(np.float64)
        chunk_vals = _eval_chunk_on_prepared_tumor(counts, prep)
        for k, arr in chunk_vals.items():
            fin = arr[np.isfinite(arr)]
            if fin.size > 0:
                accum[k].append(fin)

    for k in WEIGHTED_BOOT_METRIC_KEYS:
        if accum[k]:
            all_v = np.concatenate(accum[k])
            out[f"{k}_ci_lo"] = float(np.percentile(all_v, 2.5))
            out[f"{k}_ci_hi"] = float(np.percentile(all_v, 97.5))
    return out


def _donor_cluster_bootstrap_normal_organ_cis(
    do_donors: Sequence[str],
    pos_0: np.ndarray,
    pos_75: np.ndarray,
    *,
    n_boot: int = 10000,
    seed_tokens: Tuple[object, ...] = (),
) -> Dict[str, float]:
    """Whole-donor cluster bootstrap 95% CIs for donor-organ normal rates (handling dual-organ repeat donors)."""
    res = {
        "norm_donor_organ_pos_rate_at_0_ci_lo": float("nan"),
        "norm_donor_organ_pos_rate_at_0_ci_hi": float("nan"),
        "norm_donor_organ_pos_rate_at_sens75_ci_lo": float("nan"),
        "norm_donor_organ_pos_rate_at_sens75_ci_hi": float("nan"),
    }
    if n_boot <= 0 or len(do_donors) == 0:
        return res
    uniq_d = sorted(set(str(d) for d in do_donors))
    n_d = len(uniq_d)
    if n_d < 2:
        return res
    d_map = {d: i for i, d in enumerate(uniq_d)}
    d_n_org = np.zeros(n_d, dtype=np.float64)
    d_p0 = np.zeros(n_d, dtype=np.float64)
    d_p75 = np.zeros(n_d, dtype=np.float64)
    for d_str, v0, v75 in zip(do_donors, pos_0, pos_75):
        i = d_map[str(d_str)]
        d_n_org[i] += 1.0
        d_p0[i] += float(v0)
        d_p75[i] += float(v75)

    rng = make_numpy_rng("boot_ci", "norm_do", *seed_tokens)
    r0_list: List[np.ndarray] = []
    r75_list: List[np.ndarray] = []
    d_arange = np.arange(n_d, dtype=np.int64)
    chunk_sz = 2000
    done = 0
    while done < n_boot:
        cur = min(chunk_sz, n_boot - done)
        done += cur
        draws = rng.integers(0, n_d, size=(cur, n_d))
        counts = (draws[:, :, None] == d_arange[None, None, :]).sum(axis=1).astype(np.float64)
        denom = counts @ d_n_org
        ok = denom > 0.0
        if np.any(ok):
            r0_list.append((counts[ok] @ d_p0) / denom[ok])
            r75_list.append((counts[ok] @ d_p75) / denom[ok])
    if r0_list:
        v0_all = np.concatenate(r0_list)
        res["norm_donor_organ_pos_rate_at_0_ci_lo"] = float(np.percentile(v0_all, 2.5))
        res["norm_donor_organ_pos_rate_at_0_ci_hi"] = float(np.percentile(v0_all, 97.5))
    if r75_list:
        v75_all = np.concatenate(r75_list)
        res["norm_donor_organ_pos_rate_at_sens75_ci_lo"] = float(np.percentile(v75_all, 2.5))
        res["norm_donor_organ_pos_rate_at_sens75_ci_hi"] = float(np.percentile(v75_all, 97.5))
    return res


def compute_eight_dimension_metrics(
    df_sub: pd.DataFrame,
    *,
    total_fit_seconds: float,
    trainable_params_per_member: int,
    n_boot: int = 10000,
    boot_seed_tokens: Tuple[object, ...] = (),
) -> Dict[str, Any]:
    """Compute all 8 V2.7 evaluation dimensions + exact donor-cluster bootstrap & Clopper-Pearson 95% CIs."""
    n_m2_total = int(len(df_sub))
    if "is_m2_eligible" in df_sub.columns:
        n_elig = int(df_sub["is_m2_eligible"].astype(bool).sum())
    else:
        n_elig = n_m2_total
    pred_df = df_sub[~df_sub["is_abstained"].astype(bool)].copy()
    n_pred = int(len(pred_df))
    cov_end_to_end = float(n_pred) / float(n_m2_total) if n_m2_total > 0 else 0.0
    cov_given_elig = float(n_pred) / float(n_elig) if n_elig > 0 else 0.0

    metas = [
        BagMeta(
            bag_key=str(r.bag_key),
            cohort_id=str(r.cohort_id),
            donor_uid=str(r.donor_uid),
            tissue_type=str(r.tissue_type),
            lesion_uid=str(r.lesion_uid),
            library_uid=str(r.library_uid),
            lineage=str(r.lineage),
        )
        for r in pred_df.itertuples(index=False)
    ]
    w_all = compute_lesion_weights(metas)
    pred_df["lesion_weight"] = w_all

    tum_df = pred_df[pred_df["tissue_type"].isin(["PT", "LM"])].copy()
    norm_df = pred_df[pred_df["tissue_type"].isin(["NC", "NL"])].copy()

    # Dimensions 1, 2, 4, 5: Tumor lesion-weighted metrics
    auroc = float("nan")
    ap = float("nan")
    wt_pos_rate = float("nan")
    brier = float("nan")
    ece = float("nan")
    cal_slope = float("nan")
    cal_intercept = float("nan")
    m0 = {k: float("nan") for k in ("sens", "spec", "bal_acc", "f1", "mcc")}
    m75 = {k: float("nan") for k in ("sens", "spec", "bal_acc", "f1", "mcc")}
    boot_cis = _empty_weighted_boot_cis()

    if len(tum_df) > 0:
        y = (tum_df["tissue_type"] == "LM").astype(np.int64).to_numpy()
        s = tum_df["s_bar"].to_numpy(dtype=np.float64)
        p = tum_df["p_T"].to_numpy(dtype=np.float64)
        w = tum_df["lesion_weight"].to_numpy(dtype=np.float64)
        yh0 = tum_df["y_hat_0"].astype(np.int64).to_numpy()
        yh75 = tum_df["y_hat_sens75"].astype(np.int64).to_numpy()

        w_sum = float(np.sum(w))
        if w_sum > 0.0:
            wn = w / w_sum
            wt_pos_rate = float(np.sum(wn * y))
            brier = float(np.sum(wn * ((p - y) ** 2)))
            ece = _weighted_ece(p, y, wn, n_bins=10)
            if len(np.unique(y)) == 2:
                auroc = float(roc_auc_score(y, s, sample_weight=wn))
                ap = float(average_precision_score(y, s, sample_weight=wn))
                cal_slope, cal_intercept = _fit_calibration_slope_intercept(p, y, wn)
            m0 = _weighted_binary_metrics(y, yh0, wn)
            m75 = _weighted_binary_metrics(y, yh75, wn)
            # Run whole-donor cluster bootstrap unconditionally whenever w_sum > 0 (and n_d >= 2),
            # so single-class cohorts still get exact Brier/ECE/pos_rate & defined working-point CIs!
            boot_cis = _donor_cluster_bootstrap_weighted_cis(
                tum_df,
                n_boot=n_boot,
                seed_tokens=boot_seed_tokens,
            )

    # Dimension 3: Task B patient-level paired LM - PT concordance & mean D_T
    donor_tissue_mean: Dict[Tuple[str, str], float] = {}
    for (d, t), grp in pred_df.groupby(["donor_uid", "tissue_type"], sort=True):
        donor_tissue_mean[(str(d), str(t))] = float(grp["s_bar"].mean())

    donors_all = sorted(pred_df["donor_uid"].astype(str).unique().tolist())
    wins = ties = losses = 0
    dt_vals: List[float] = []
    q_dt: List[float] = []
    q_dn: List[float] = []

    for d in donors_all:
        has_pt = (d, "PT") in donor_tissue_mean
        has_lm = (d, "LM") in donor_tissue_mean
        has_nc = (d, "NC") in donor_tissue_mean
        has_nl = (d, "NL") in donor_tissue_mean
        if has_pt and has_lm:
            dt_i = donor_tissue_mean[(d, "LM")] - donor_tissue_mean[(d, "PT")]
            dt_vals.append(dt_i)
            if abs(dt_i) < 1e-12:
                ties += 1
            elif dt_i > 0.0:
                wins += 1
            else:
                losses += 1
        if has_pt and has_lm and has_nc and has_nl:
            q_dt.append(donor_tissue_mean[(d, "LM")] - donor_tissue_mean[(d, "PT")])
            q_dn.append(donor_tissue_mean[(d, "NL")] - donor_tissue_mean[(d, "NC")])

    n_pair = wins + ties + losses
    m_nontie = wins + losses
    half_win_conc = float(wins + 0.5 * ties) / float(n_pair) if n_pair > 0 else float("nan")
    nontie_conc = float(wins) / float(m_nontie) if m_nontie > 0 else float("nan")
    pair_cp_lo, pair_cp_hi, pair_cp_ub = _clopper_pearson_ci(wins, m_nontie)
    pair_mean_dt = float(np.mean(dt_vals)) if dt_vals else float("nan")

    # Dimension 6: Normal lesion, donor-organ (cluster bootstrap CI), AND independent per-donor (Clopper-Pearson CI)
    norm_lesion_pos_0 = float("nan")
    norm_lesion_pos_75 = float("nan")
    norm_do_pos_0 = float("nan")
    norm_do_pos_75 = float("nan")
    norm_do_pos_cnt_0 = 0
    norm_do_pos_cnt_75 = 0
    norm_do_0_lo = norm_do_0_hi = float("nan")
    norm_do_75_lo = norm_do_75_hi = float("nan")

    n_norm_donors = 0
    norm_donor_any_cnt_0 = 0
    norm_donor_any_cnt_75 = 0
    norm_donor_any_rate_0 = float("nan")
    norm_donor_any_rate_75 = float("nan")
    norm_donor_any_0_lo = norm_donor_any_0_hi = norm_donor_any_0_ub = float("nan")
    norm_donor_any_75_lo = norm_donor_any_75_hi = norm_donor_any_75_ub = float("nan")

    norm_auroc = float("nan")
    n_norm_lesions = int(len(norm_df))
    n_norm_donor_organs = 0

    if n_norm_lesions > 0:
        norm_lesion_pos_0 = float(norm_df["y_hat_0"].astype(np.float64).mean())
        norm_lesion_pos_75 = float(norm_df["y_hat_sens75"].astype(np.float64).mean())

        # Threshold EACH donor-organ mean score directly against its outer-fold working points!
        do_grp = norm_df.groupby(["donor_uid", "tissue_type"], sort=True)
        n_norm_donor_organs = int(do_grp.ngroups)
        do_keys = list(do_grp.groups.keys())
        do_donors = [str(k[0]) for k in do_keys]
        do_t = np.asarray([k[1] for k in do_keys], dtype=object)
        do_s = do_grp["s_bar"].mean().to_numpy(dtype=np.float64)
        do_tau0 = do_grp["tau_raw_0"].mean().to_numpy(dtype=np.float64)
        do_tau75 = do_grp["tau_raw_sens75"].mean().to_numpy(dtype=np.float64)

        pos_0_vec = (do_s >= do_tau0).astype(np.float64)
        pos_75_vec = (do_s >= do_tau75).astype(np.float64)
        norm_do_pos_cnt_0 = int(np.sum(pos_0_vec))
        norm_do_pos_cnt_75 = int(np.sum(pos_75_vec))
        norm_do_pos_0 = float(norm_do_pos_cnt_0) / float(n_norm_donor_organs)
        norm_do_pos_75 = float(norm_do_pos_cnt_75) / float(n_norm_donor_organs)

        # Whole-donor cluster bootstrap CI for donor-organ rate (NEVER treating repeat-donor organs as independent!)
        norm_do_boot = _donor_cluster_bootstrap_normal_organ_cis(
            do_donors,
            pos_0_vec,
            pos_75_vec,
            n_boot=n_boot,
            seed_tokens=boot_seed_tokens,
        )
        norm_do_0_lo = norm_do_boot["norm_donor_organ_pos_rate_at_0_ci_lo"]
        norm_do_0_hi = norm_do_boot["norm_donor_organ_pos_rate_at_0_ci_hi"]
        norm_do_75_lo = norm_do_boot["norm_donor_organ_pos_rate_at_sens75_ci_lo"]
        norm_do_75_hi = norm_do_boot["norm_donor_organ_pos_rate_at_sens75_ci_hi"]

        # Exact independent per-donor normal positivity (1 Bernoulli trial per unique normal donor!)
        donor_any_0: Dict[str, int] = {}
        donor_any_75: Dict[str, int] = {}
        for d_str, v0, v75 in zip(do_donors, pos_0_vec, pos_75_vec):
            donor_any_0[d_str] = max(donor_any_0.get(d_str, 0), int(v0 >= 0.5))
            donor_any_75[d_str] = max(donor_any_75.get(d_str, 0), int(v75 >= 0.5))
        n_norm_donors = len(donor_any_0)
        norm_donor_any_cnt_0 = int(sum(donor_any_0.values()))
        norm_donor_any_cnt_75 = int(sum(donor_any_75.values()))
        norm_donor_any_rate_0 = float(norm_donor_any_cnt_0) / float(n_norm_donors)
        norm_donor_any_rate_75 = float(norm_donor_any_cnt_75) / float(n_norm_donors)
        norm_donor_any_0_lo, norm_donor_any_0_hi, norm_donor_any_0_ub = _clopper_pearson_ci(
            norm_donor_any_cnt_0, n_norm_donors
        )
        norm_donor_any_75_lo, norm_donor_any_75_hi, norm_donor_any_75_ub = _clopper_pearson_ci(
            norm_donor_any_cnt_75, n_norm_donors
        )

        y_norm = (do_t == "NL").astype(np.int64)
        if len(np.unique(y_norm)) == 2:
            norm_auroc = float(roc_auc_score(y_norm, do_s))

    n_quartet = len(q_dt)
    sum_dt = float(np.sum(q_dt)) if n_quartet > 0 else float("nan")
    sum_dn = float(np.sum(q_dn)) if n_quartet > 0 else float("nan")
    sum_abs_dn = float(np.sum(np.abs(q_dn))) if n_quartet > 0 else float("nan")
    q_mean_diff = float(np.mean(np.asarray(q_dt) - np.asarray(q_dn))) if n_quartet > 0 else float("nan")
    if n_quartet > 0 and abs(sum_dt) > 1e-12:
        q_signed_ratio = sum_dn / sum_dt
        q_abs_ratio = sum_abs_dn / abs(sum_dt)
    else:
        q_signed_ratio = float("nan")
        q_abs_ratio = float("nan")

    mean_inf_ms = float(pred_df["inference_ms"].mean()) if len(pred_df) > 0 else float("nan")

    return {
        "n_bags_m2_total": n_m2_total,
        "n_bags_eligible": n_elig,
        "n_bags_predicted": n_pred,
        "coverage_rate": cov_end_to_end,
        "coverage_rate_given_eligible": cov_given_elig,
        "n_tumor_bags": int(len(tum_df)),
        "n_normal_bags": n_norm_lesions,
        "n_normal_donor_organs": n_norm_donor_organs,
        "n_normal_donors": n_norm_donors,
        "weighted_auroc": auroc,
        "weighted_auroc_ci_lo": boot_cis["weighted_auroc_ci_lo"],
        "weighted_auroc_ci_hi": boot_cis["weighted_auroc_ci_hi"],
        "weighted_ap": ap,
        "weighted_ap_ci_lo": boot_cis["weighted_ap_ci_lo"],
        "weighted_ap_ci_hi": boot_cis["weighted_ap_ci_hi"],
        "weighted_pos_rate": wt_pos_rate,
        "weighted_pos_rate_ci_lo": boot_cis["weighted_pos_rate_ci_lo"],
        "weighted_pos_rate_ci_hi": boot_cis["weighted_pos_rate_ci_hi"],
        "n_pair": n_pair,
        "pair_wins": wins,
        "pair_ties": ties,
        "pair_losses": losses,
        "pair_half_win_concordance": half_win_conc,
        "pair_nontie_concordance": nontie_conc,
        "pair_nontie_concordance_ci_lo": pair_cp_lo,
        "pair_nontie_concordance_ci_hi": pair_cp_hi,
        "pair_nontie_concordance_ub95_1s": pair_cp_ub,
        "pair_mean_D_T": pair_mean_dt,
        "weighted_sens_at_0": m0["sens"],
        "weighted_sens_at_0_ci_lo": boot_cis["weighted_sens_at_0_ci_lo"],
        "weighted_sens_at_0_ci_hi": boot_cis["weighted_sens_at_0_ci_hi"],
        "weighted_spec_at_0": m0["spec"],
        "weighted_spec_at_0_ci_lo": boot_cis["weighted_spec_at_0_ci_lo"],
        "weighted_spec_at_0_ci_hi": boot_cis["weighted_spec_at_0_ci_hi"],
        "weighted_bal_acc_at_0": m0["bal_acc"],
        "weighted_bal_acc_at_0_ci_lo": boot_cis["weighted_bal_acc_at_0_ci_lo"],
        "weighted_bal_acc_at_0_ci_hi": boot_cis["weighted_bal_acc_at_0_ci_hi"],
        "weighted_f1_at_0": m0["f1"],
        "weighted_f1_at_0_ci_lo": boot_cis["weighted_f1_at_0_ci_lo"],
        "weighted_f1_at_0_ci_hi": boot_cis["weighted_f1_at_0_ci_hi"],
        "weighted_mcc_at_0": m0["mcc"],
        "weighted_mcc_at_0_ci_lo": boot_cis["weighted_mcc_at_0_ci_lo"],
        "weighted_mcc_at_0_ci_hi": boot_cis["weighted_mcc_at_0_ci_hi"],
        "weighted_sens_at_sens75": m75["sens"],
        "weighted_sens_at_sens75_ci_lo": boot_cis["weighted_sens_at_sens75_ci_lo"],
        "weighted_sens_at_sens75_ci_hi": boot_cis["weighted_sens_at_sens75_ci_hi"],
        "weighted_spec_at_sens75": m75["spec"],
        "weighted_spec_at_sens75_ci_lo": boot_cis["weighted_spec_at_sens75_ci_lo"],
        "weighted_spec_at_sens75_ci_hi": boot_cis["weighted_spec_at_sens75_ci_hi"],
        "weighted_bal_acc_at_sens75": m75["bal_acc"],
        "weighted_bal_acc_at_sens75_ci_lo": boot_cis["weighted_bal_acc_at_sens75_ci_lo"],
        "weighted_bal_acc_at_sens75_ci_hi": boot_cis["weighted_bal_acc_at_sens75_ci_hi"],
        "weighted_f1_at_sens75": m75["f1"],
        "weighted_f1_at_sens75_ci_lo": boot_cis["weighted_f1_at_sens75_ci_lo"],
        "weighted_f1_at_sens75_ci_hi": boot_cis["weighted_f1_at_sens75_ci_hi"],
        "weighted_mcc_at_sens75": m75["mcc"],
        "weighted_mcc_at_sens75_ci_lo": boot_cis["weighted_mcc_at_sens75_ci_lo"],
        "weighted_mcc_at_sens75_ci_hi": boot_cis["weighted_mcc_at_sens75_ci_hi"],
        "weighted_brier": brier,
        "weighted_brier_ci_lo": boot_cis["weighted_brier_ci_lo"],
        "weighted_brier_ci_hi": boot_cis["weighted_brier_ci_hi"],
        "weighted_ece": ece,
        "weighted_ece_ci_lo": boot_cis["weighted_ece_ci_lo"],
        "weighted_ece_ci_hi": boot_cis["weighted_ece_ci_hi"],
        "calib_slope": cal_slope,
        "calib_intercept": cal_intercept,
        "norm_lesion_pos_rate_at_0": norm_lesion_pos_0,
        "norm_donor_organ_pos_count_at_0": norm_do_pos_cnt_0,
        "norm_donor_organ_pos_rate_at_0": norm_do_pos_0,
        "norm_donor_organ_pos_rate_at_0_ci_lo": norm_do_0_lo,
        "norm_donor_organ_pos_rate_at_0_ci_hi": norm_do_0_hi,
        "norm_donor_any_pos_count_at_0": norm_donor_any_cnt_0,
        "norm_donor_any_pos_rate_at_0": norm_donor_any_rate_0,
        "norm_donor_any_pos_rate_at_0_ci_lo": norm_donor_any_0_lo,
        "norm_donor_any_pos_rate_at_0_ci_hi": norm_donor_any_0_hi,
        "norm_donor_any_pos_rate_at_0_ub95_1s": norm_donor_any_0_ub,
        "norm_lesion_pos_rate_at_sens75": norm_lesion_pos_75,
        "norm_donor_organ_pos_count_at_sens75": norm_do_pos_cnt_75,
        "norm_donor_organ_pos_rate_at_sens75": norm_do_pos_75,
        "norm_donor_organ_pos_rate_at_sens75_ci_lo": norm_do_75_lo,
        "norm_donor_organ_pos_rate_at_sens75_ci_hi": norm_do_75_hi,
        "norm_donor_any_pos_count_at_sens75": norm_donor_any_cnt_75,
        "norm_donor_any_pos_rate_at_sens75": norm_donor_any_rate_75,
        "norm_donor_any_pos_rate_at_sens75_ci_lo": norm_donor_any_75_lo,
        "norm_donor_any_pos_rate_at_sens75_ci_hi": norm_donor_any_75_hi,
        "norm_donor_any_pos_rate_at_sens75_ub95_1s": norm_donor_any_75_ub,
        "normal_auroc_nl_vs_nc": norm_auroc,
        "n_quartet": n_quartet,
        "quartet_mean_D_T": float(np.mean(q_dt)) if n_quartet > 0 else float("nan"),
        "quartet_mean_D_N": float(np.mean(q_dn)) if n_quartet > 0 else float("nan"),
        "quartet_mean_D_T_minus_D_N": q_mean_diff,
        "quartet_signed_bg_ratio": q_signed_ratio,
        "quartet_abs_bg_ratio": q_abs_ratio,
        "n_lineages_averaged": 1,
        "n_lineages_with_quartet": 1 if n_quartet > 0 else 0,
        "total_fit_seconds": round(float(total_fit_seconds), 4),
        "mean_inference_ms_per_bag": round(mean_inf_ms, 4) if np.isfinite(mean_inf_ms) else float("nan"),
        "trainable_params_per_member": int(trainable_params_per_member),
    }


def _compute_macro_3lineage_bootstrap_cis(
    sub_pcm_df: pd.DataFrame,
    lineages: Sequence[str],
    *,
    n_boot: int = 10000,
    seed_tokens: Tuple[object, ...] = (),
) -> Dict[str, float]:
    """Simultaneous whole-donor cluster bootstrap across all 3 lineages for `MACRO_AVG_3LINEAGES`.

    Resamples the union of unique donors once per replicate and computes the 3-lineage macro mean
    inside each replicate BEFORE taking [2.5, 97.5] percentiles (never averaging per-lineage CI endpoints!).
    """
    macro_ci_keys = (
        *WEIGHTED_BOOT_METRIC_KEYS,
        "pair_nontie_concordance",
        "norm_donor_organ_pos_rate_at_0",
        "norm_donor_organ_pos_rate_at_sens75",
        "norm_donor_any_pos_rate_at_0",
        "norm_donor_any_pos_rate_at_sens75",
    )
    out: Dict[str, float] = {}
    for k in macro_ci_keys:
        out[f"{k}_ci_lo"] = float("nan")
        out[f"{k}_ci_hi"] = float("nan")
    if n_boot <= 0 or len(sub_pcm_df) == 0:
        return out

    non_abs = sub_pcm_df[~sub_pcm_df["is_abstained"].astype(bool)]
    if len(non_abs) == 0:
        return out
    donors_u = sorted(non_abs["donor_uid"].astype(str).unique().tolist())
    n_u = len(donors_u)
    if n_u < 2:
        return out
    u_map = {d: i for i, d in enumerate(donors_u)}

    tum_preps: Dict[str, Optional[Dict[str, Any]]] = {}
    pair_preps: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    norm_do_preps: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    norm_any_preps: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    for lin in lineages:
        lin_df = non_abs[non_abs["lineage"] == lin]
        tum_lin = lin_df[lin_df["tissue_type"].isin(["PT", "LM"])].copy()
        tum_preps[lin] = _prepare_lineage_tumor_boot_arrays(tum_lin, donors_u) if len(tum_lin) > 0 else None

        # Paired non-tie sufficient stats on `donors_u`
        d_nontie = np.zeros(n_u, dtype=np.float64)
        d_win = np.zeros(n_u, dtype=np.float64)
        if len(tum_lin) > 0:
            dtm: Dict[Tuple[str, str], float] = {}
            for (d_val, t_val), grp in tum_lin.groupby(["donor_uid", "tissue_type"], sort=True):
                dtm[(str(d_val), str(t_val))] = float(grp["s_bar"].mean())
            for d_str, u_idx in u_map.items():
                if (d_str, "PT") in dtm and (d_str, "LM") in dtm:
                    dt_i = dtm[(d_str, "LM")] - dtm[(d_str, "PT")]
                    if abs(dt_i) >= 1e-12:
                        d_nontie[u_idx] = 1.0
                        d_win[u_idx] = 1.0 if dt_i > 0.0 else 0.0
        pair_preps[lin] = (d_nontie, d_win)

        # Normal donor-organ & per-donor any-organ sufficient stats on `donors_u`
        d_n_org = np.zeros(n_u, dtype=np.float64)
        d_p0 = np.zeros(n_u, dtype=np.float64)
        d_p75 = np.zeros(n_u, dtype=np.float64)
        d_has_norm = np.zeros(n_u, dtype=np.float64)
        d_any0 = np.zeros(n_u, dtype=np.float64)
        d_any75 = np.zeros(n_u, dtype=np.float64)
        norm_lin = lin_df[lin_df["tissue_type"].isin(["NC", "NL"])]
        if len(norm_lin) > 0:
            do_grp = norm_lin.groupby(["donor_uid", "tissue_type"], sort=True)
            do_keys = list(do_grp.groups.keys())
            do_s = do_grp["s_bar"].mean().to_numpy(dtype=np.float64)
            do_tau0 = do_grp["tau_raw_0"].mean().to_numpy(dtype=np.float64)
            do_tau75 = do_grp["tau_raw_sens75"].mean().to_numpy(dtype=np.float64)
            p0_v = (do_s >= do_tau0).astype(np.float64)
            p75_v = (do_s >= do_tau75).astype(np.float64)
            for (d_val, _), v0, v75 in zip(do_keys, p0_v, p75_v):
                ui = u_map[str(d_val)]
                d_n_org[ui] += 1.0
                d_p0[ui] += float(v0)
                d_p75[ui] += float(v75)
                d_has_norm[ui] = 1.0
                if v0 >= 0.5:
                    d_any0[ui] = 1.0
                if v75 >= 0.5:
                    d_any75[ui] = 1.0
        norm_do_preps[lin] = (d_n_org, d_p0, d_p75)
        norm_any_preps[lin] = (d_has_norm, d_any0, d_any75)

    def _macro_mean_across_lineages(per_lin_arrays: List[np.ndarray]) -> np.ndarray:
        stacked = np.stack(per_lin_arrays, axis=0)  # (L, cur)
        fin = np.isfinite(stacked)
        cnt = fin.sum(axis=0)
        tot = np.where(fin, stacked, 0.0).sum(axis=0)
        return np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)

    rng = make_numpy_rng("boot_ci", "macro_3lin", *seed_tokens)
    accum: Dict[str, List[np.ndarray]] = {k: [] for k in macro_ci_keys}
    u_arange = np.arange(n_u, dtype=np.int64)
    chunk_sz = 2000
    done = 0
    while done < n_boot:
        cur = min(chunk_sz, n_boot - done)
        done += cur
        draws = rng.integers(0, n_u, size=(cur, n_u))
        counts = (draws[:, :, None] == u_arange[None, None, :]).sum(axis=1).astype(np.float64)

        lin_tum_evals: Dict[str, Dict[str, np.ndarray]] = {}
        for lin in lineages:
            prep = tum_preps[lin]
            if prep is not None:
                lin_tum_evals[lin] = _eval_chunk_on_prepared_tumor(counts, prep)
            else:
                lin_tum_evals[lin] = {k: np.full(cur, np.nan, dtype=np.float64) for k in WEIGHTED_BOOT_METRIC_KEYS}

        for k in WEIGHTED_BOOT_METRIC_KEYS:
            m_vec = _macro_mean_across_lineages([lin_tum_evals[lin][k] for lin in lineages])
            fin_v = m_vec[np.isfinite(m_vec)]
            if fin_v.size > 0:
                accum[k].append(fin_v)

        # Paired non-tie concordance macro
        pair_vecs: List[np.ndarray] = []
        for lin in lineages:
            d_nt, d_w = pair_preps[lin]
            den = counts @ d_nt
            v = np.full(cur, np.nan, dtype=np.float64)
            ok = den > 0.0
            if np.any(ok):
                v[ok] = (counts[ok] @ d_w) / den[ok]
            pair_vecs.append(v)
        mp_vec = _macro_mean_across_lineages(pair_vecs)
        if np.any(np.isfinite(mp_vec)):
            accum["pair_nontie_concordance"].append(mp_vec[np.isfinite(mp_vec)])

        # Normal donor-organ & per-donor any-organ macro
        do0_vecs, do75_vecs, any0_vecs, any75_vecs = [], [], [], []
        for lin in lineages:
            d_no, d_p0, d_p75 = norm_do_preps[lin]
            den_o = counts @ d_no
            vo0 = np.full(cur, np.nan, dtype=np.float64)
            vo75 = np.full(cur, np.nan, dtype=np.float64)
            oko = den_o > 0.0
            if np.any(oko):
                vo0[oko] = (counts[oko] @ d_p0) / den_o[oko]
                vo75[oko] = (counts[oko] @ d_p75) / den_o[oko]
            do0_vecs.append(vo0)
            do75_vecs.append(vo75)

            d_hn, d_a0, d_a75 = norm_any_preps[lin]
            den_a = counts @ d_hn
            va0 = np.full(cur, np.nan, dtype=np.float64)
            va75 = np.full(cur, np.nan, dtype=np.float64)
            oka = den_a > 0.0
            if np.any(oka):
                va0[oka] = (counts[oka] @ d_a0) / den_a[oka]
                va75[oka] = (counts[oka] @ d_a75) / den_a[oka]
            any0_vecs.append(va0)
            any75_vecs.append(va75)

        for mkey, vlist in (
            ("norm_donor_organ_pos_rate_at_0", do0_vecs),
            ("norm_donor_organ_pos_rate_at_sens75", do75_vecs),
            ("norm_donor_any_pos_rate_at_0", any0_vecs),
            ("norm_donor_any_pos_rate_at_sens75", any75_vecs),
        ):
            mv = _macro_mean_across_lineages(vlist)
            if np.any(np.isfinite(mv)):
                accum[mkey].append(mv[np.isfinite(mv)])

    for k in macro_ci_keys:
        if accum[k]:
            all_v = np.concatenate(accum[k])
            out[f"{k}_ci_lo"] = float(np.percentile(all_v, 2.5))
            out[f"{k}_ci_hi"] = float(np.percentile(all_v, 97.5))
    return out


def build_metrics_summary_table(
    preds_df: pd.DataFrame,
    *,
    protocols: Sequence[str] = TIER1_PROTOCOLS,
    lineages: Sequence[str] = CANONICAL_LINEAGES,
    representations: Sequence[str] = TIER1_REPRESENTATIONS,
    models: Sequence[str] = TIER1_ALL_MODELS,
    fit_time_accum: Optional[Mapping[Tuple[str, str, str, str], float]] = None,
    params_by_combo: Optional[Mapping[Tuple[str, str, str, str], int]] = None,
    n_boot: int = 10000,
) -> pd.DataFrame:
    """Build per-lineage + `MACRO_AVG_3LINEAGES` summary table with simultaneous whole-donor macro bootstrap CIs."""
    sum_cols = {
        "n_bags_m2_total",
        "n_bags_eligible",
        "n_bags_predicted",
        "n_tumor_bags",
        "n_normal_bags",
        "n_normal_donor_organs",
        "n_normal_donors",
        "norm_donor_organ_pos_count_at_0",
        "norm_donor_organ_pos_count_at_sens75",
        "norm_donor_any_pos_count_at_0",
        "norm_donor_any_pos_count_at_sens75",
        "n_pair",
        "pair_wins",
        "pair_ties",
        "pair_losses",
        "n_quartet",
        "n_lineages_averaged",
        "n_lineages_with_quartet",
        "total_fit_seconds",
    }
    metric_rows: List[Dict[str, Any]] = []
    for protocol in protocols:
        for rep in representations:
            for mname in models:
                sub_pcm = preds_df[
                    (preds_df["protocol"] == protocol)
                    & (preds_df["representation"] == rep)
                    & (preds_df["model_name"] == mname)
                ]
                per_lin_metrics: List[Dict[str, Any]] = []
                for lin in lineages:
                    sub = sub_pcm[sub_pcm["lineage"] == lin]
                    tot_sec = float(fit_time_accum.get((protocol, lin, rep, mname), 0.0)) if fit_time_accum else 0.0
                    n_par = int(params_by_combo.get((protocol, lin, rep, mname), 0)) if params_by_combo else 0
                    m_dict = compute_eight_dimension_metrics(
                        sub,
                        total_fit_seconds=tot_sec,
                        trainable_params_per_member=n_par,
                        n_boot=n_boot,
                        boot_seed_tokens=(protocol, lin, rep, mname),
                    )
                    row_out = {
                        "protocol": protocol,
                        "lineage": lin,
                        "representation": rep,
                        "model_name": mname,
                        **m_dict,
                    }
                    metric_rows.append(row_out)
                    per_lin_metrics.append(row_out)

                macro_boot_cis = _compute_macro_3lineage_bootstrap_cis(
                    sub_pcm,
                    lineages,
                    n_boot=n_boot,
                    seed_tokens=(protocol, rep, mname),
                )
                macro_row: Dict[str, Any] = {
                    "protocol": protocol,
                    "lineage": "MACRO_AVG_3LINEAGES",
                    "representation": rep,
                    "model_name": mname,
                }
                for key in per_lin_metrics[0].keys():
                    if key in {"protocol", "lineage", "representation", "model_name"}:
                        continue
                    # NEVER average per-lineage CI endpoints or one-sided binomial upper bounds!
                    if key.endswith(("_ci_lo", "_ci_hi")):
                        macro_row[key] = float(macro_boot_cis.get(key, float("nan")))
                        continue
                    if key.endswith(("_ub95_1s", "_onesided_95_ub")):
                        macro_row[key] = float("nan")
                        continue
                    vals = [r[key] for r in per_lin_metrics]
                    if key in sum_cols:
                        macro_row[key] = float(np.nansum(vals)) if key == "total_fit_seconds" else int(np.nansum(vals))
                    elif key == "trainable_params_per_member":
                        macro_row[key] = int(vals[0])
                    else:
                        finite_vals = [float(v) for v in vals if v is not None and np.isfinite(float(v))]
                        macro_row[key] = float(np.mean(finite_vals)) if finite_vals else float("nan")
                metric_rows.append(macro_row)
    return pd.DataFrame(metric_rows)


def _plot_tier1_reliability(preds_df: pd.DataFrame, out_path: Path, *, repo_root: Path) -> None:
    """Save lesion-weighted reliability calibration plot for JointDev_5Fold (PCA-32 & scGPT-512)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    edges = np.linspace(0.0, 1.0, 11)
    colors = {
        "MeanPool-Linear": "#636EFA",
        "Paired-ABMIL": "#EF553B",
        "PairedBgMIL": "#00CC96",
        MATCHED_BG_ABLATION_NAME: "#AB63FA",
    }
    for ax, rep in zip(axes, TIER1_REPRESENTATIONS):
        ax.plot([0.0, 1.0], [0.0, 1.0], "--", color="gray", linewidth=1.0, label="Perfect")
        sub_rep = preds_df[
            (preds_df["protocol"] == "JointDev_5Fold")
            & (preds_df["representation"] == rep)
            & (~preds_df["is_abstained"].astype(bool))
            & (preds_df["tissue_type"].isin(["PT", "LM"]))
        ]
        for mname in TIER1_ALL_MODELS:
            sub_m = sub_rep[sub_rep["model_name"] == mname]
            if len(sub_m) == 0:
                continue
            metas = [
                BagMeta(
                    str(r.bag_key), str(r.cohort_id), str(r.donor_uid),
                    str(r.tissue_type), str(r.lesion_uid), str(r.library_uid), str(r.lineage),
                )
                for r in sub_m.itertuples(index=False)
            ]
            w = compute_lesion_weights(metas)
            p = np.clip(sub_m["p_T"].to_numpy(dtype=np.float64), 0.0, 1.0)
            y = (sub_m["tissue_type"] == "LM").astype(np.float64).to_numpy()
            wn = w / max(float(np.sum(w)), 1e-12)
            ece = _weighted_ece(p, y, wn, n_bins=10)
            xs, ys = [], []
            for bi in range(10):
                lo, hi = edges[bi], edges[bi + 1]
                mask = (p >= lo) & (p <= hi if bi == 9 else p < hi)
                wb = float(np.sum(wn[mask]))
                if wb > 0.0:
                    xs.append(float(np.sum(wn[mask] * p[mask])) / wb)
                    ys.append(float(np.sum(wn[mask] * y[mask])) / wb)
            if xs:
                ax.plot(xs, ys, marker="o", linewidth=1.6, color=colors.get(mname, "#333"), label=f"{mname} (ECE={ece:.3f})")
        ax.set_title(f"JointDev_5Fold | {rep}")
        ax.set_xlabel("Weighted Mean Predicted P(LM)")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc="upper left")
    axes[0].set_ylabel("Weighted Observed LM Fraction")
    fig.suptitle("M4 Tier-1 Lesion-Weighted Reliability Calibration", fontsize=12)
    fig.tight_layout()
    resolved = validate_path_access(out_path, stage=STAGE_NAME, mode="wb", repo_root=repo_root)
    fig.savefig(resolved, dpi=150)
    plt.close(fig)


def _protocol_outer_tasks(splits: Mapping[str, Any], protocol: str) -> List[Dict[str, Any]]:
    proto = splits["protocols"][protocol]
    if protocol in {"JointDev_5Fold", "Dev245_5Fold"}:
        tasks = []
        for entry in proto["outer_folds"]:
            tasks.append(
                {
                    "outer_fold": f"outer_{int(entry['outer_fold'])}",
                    "train_donors": list(entry["train_donors"]),
                    "test_donors": list(entry["test_donors"]),
                    "inner_splits": [(f["train_donors"], f["val_donors"]) for f in entry["inner_folds"]],
                }
            )
        return tasks
    return [
        {
            "outer_fold": "loco",
            "train_donors": list(proto["train_donors"]),
            "test_donors": list(proto["test_donors"]),
            "inner_splits": [(f["train_donors"], f["val_donors"]) for f in proto["inner_folds"]],
        }
    ]


def _resolve_train_device(device_pref: str, model_name: str) -> str:
    if model_name == "MeanPool-Linear":
        return "cpu"
    if device_pref.startswith("cuda") and torch.cuda.is_available():
        return "cuda:0"
    if device_pref.startswith("xpu") and hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu:0"
    if device_pref == "auto":
        if torch.cuda.is_available():
            return "cuda:0"
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return "xpu:0"
    return "cpu"


_WORKER_SCGPT_CACHE: Dict[Tuple[str, str, int], ScGPTDeterministicEncoder] = {}
_WORKER_PCA_CACHE: Dict[Tuple[str, ...], Any] = {}


def _phase_a_fit_worker(job: Mapping[str, Any]) -> Dict[str, Any]:
    """Isolated `spawn` worker running ONE Phase-A `fit()` with exact per-fit memory tracking & 0.0 drift."""
    torch.set_num_threads(max(1, int(job.get("torch_threads", 1))))
    configure_deterministic_fp32()

    tr_dev = str(job["tr_dev"])
    if tr_dev.startswith("cuda") and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")

    rep = str(job["rep"])
    repo_root_w = Path(str(job["repo_root_str"])).resolve()
    scgpt_enc_w: Optional[ScGPTDeterministicEncoder] = None
    mmap_cache_w: Optional[LazyMmapEmbeddingCache] = None

    if rep.startswith("scGPT"):
        pdir_str = job.get("pretrained_dir_str")
        bsize = int(job.get("batch_size", 32))
        if pdir_str is not None:
            ckey = (str(pdir_str), str(repo_root_w), bsize)
            scgpt_enc_w = _WORKER_SCGPT_CACHE.get(ckey)
            if scgpt_enc_w is None:
                scgpt_enc_w = ScGPTDeterministicEncoder.from_pretrained_dir(
                    Path(str(pdir_str)),
                    device="cpu",
                    stage=STAGE_NAME,
                    repo_root=repo_root_w,
                    batch_size=bsize,
                )
                _WORKER_SCGPT_CACHE[ckey] = scgpt_enc_w
        else:
            scgpt_enc_w = job.get("inline_scgpt_enc")

        mdir_str = job.get("mmap_cache_dir_str")
        if mdir_str is not None:
            mmap_cache_w = LazyMmapEmbeddingCache(
                Path(str(mdir_str)),
                stage=STAGE_NAME,
                repo_root=repo_root_w,
            )

    _reset_accel_peak_stats(tr_dev)
    rss_before = _cur_cpu_rss_mib()
    t_fit0 = time.perf_counter()
    predictor = fit(
        job["tr_elig_bags"],
        model_name=str(job["fit_model_name"]),
        representation=rep,
        inner_splits=job["inner_splits"],
        gamma_grid=job.get("gamma_grid"),
        scgpt_encoder=scgpt_enc_w,
        mmap_cache=mmap_cache_w,
        pca_fold_cache=_WORKER_PCA_CACHE if rep.startswith("PCA") else None,
        n_steps=int(job["n_steps"]),
        train_device=tr_dev,
    )
    fit_sec = time.perf_counter() - t_fit0
    rss_after = _cur_cpu_rss_mib()
    rss_delta = round(rss_after - rss_before, 2)
    proc_peak_rss = _peak_cpu_rss_mib()
    fit_peak_xpu = _peak_accel_mib(tr_dev) if tr_dev.startswith("xpu") else None
    fit_peak_cuda = _peak_accel_mib(tr_dev) if tr_dev.startswith("cuda") else None

    return {
        "lin": str(job["lin"]),
        "rep": rep,
        "ofold": str(job["ofold"]),
        "slot_name": str(job["slot_name"]),
        "predictor": predictor,
        "fit_sec": fit_sec,
        "tr_dev": tr_dev,
        "rss_after": rss_after,
        "rss_delta": rss_delta,
        "proc_peak_rss": proc_peak_rss,
        "fit_peak_xpu": fit_peak_xpu,
        "fit_peak_cuda": fit_peak_cuda,
    }


def _execute_tier1_protocols(
    root: Path,
    *,
    splits: Mapping[str, Any],
    protocols: Sequence[str],
    lineages: Sequence[str],
    representations: Sequence[str],
    models: Sequence[str],
    scgpt_enc: Optional[ScGPTDeterministicEncoder],
    mmap_cache: Optional[LazyMmapEmbeddingCache],
    n_steps: int,
    device_pref: str,
    all_input_paths: set[Path],
    fit_only: bool = False,
    on_phase_a_complete: Optional[Any] = None,
    n_workers: int = 1,
) -> Dict[str, Any]:
    """Production donor-scoped protocol runner: Phase A fits ALL (lineage, rep, fold) of a protocol strictly from train_donors BEFORE Phase B loads any test_donors!"""
    if int(n_workers) < 1:
        raise ValueError(f"n_workers must be >= 1, got {n_workers}")
    # Strict donor-scoped bag cache: ONLY loads files for explicitly requested donors (ZERO eager target reads!)
    donor_bag_cache: Dict[Tuple[str, str], List[BagExpressionInput]] = {}

    def _load_donor_subset(lin: str, donor_uids: Sequence[str]) -> List[BagExpressionInput]:
        missing_donors = sorted(d for d in set(donor_uids) if (lin, d) not in donor_bag_cache)
        if missing_donors:
            loaded_bags, acc = load_lineage_bags_from_m1_m2(
                root,
                lineage=lin,
                donor_uids=missing_donors,
                eligible_only=False,
                stage=STAGE_NAME,
            )
            all_input_paths.update(acc)
            for d in missing_donors:
                donor_bag_cache[(lin, d)] = []
            for b in loaded_bags:
                donor_bag_cache[(lin, b.donor_uid)].append(b)
        out: List[BagExpressionInput] = []
        for d in sorted(set(donor_uids)):
            out.extend(donor_bag_cache.get((lin, d), []))
        return sorted(out, key=lambda b: (b.cohort_id, b.donor_uid, b.tissue_type, b.lesion_uid, b.bag_key))

    pred_rows: List[Dict[str, Any]] = []
    efficiency_rows: List[Dict[str, Any]] = []
    gene_attr_rows: List[Dict[str, Any]] = []
    bag_gene_attr_rows: List[Dict[str, Any]] = []
    cell_contrib_rows: List[Dict[str, Any]] = []
    fit_only_records: List[Dict[str, Any]] = []

    fit_time_accum: Dict[Tuple[str, str, str, str], float] = {}
    params_by_combo: Dict[Tuple[str, str, str, str], int] = {}
    pca_fold_cache: Dict[Tuple[str, ...], Any] = {}

    run_matched_ablation = (MATCHED_BG_ABLATION_NAME in models) and ("PairedBgMIL" in models)
    base_models = [m for m in models if m != MATCHED_BG_ABLATION_NAME]

    for protocol in protocols:
        outer_tasks = _protocol_outer_tasks(splits, protocol)
        for lin in lineages:
            for rep in representations:
                for mname in models:
                    fit_time_accum[(protocol, lin, rep, mname)] = 0.0

        # ======================================================================
        # PHASE A (STRICTLY TRAIN-ONLY ACROSS ALL LINEAGES, REPS, AND FOLDS!)
        # For LOCO protocols, 100% of ALL fits across ALL lineages & reps MUST
        # complete BEFORE Phase B touches a single held-out target-cohort file!
        # ======================================================================
        protocol_fitted: Dict[
            Tuple[str, str, str],
            Dict[str, Tuple[PredictorT, float, str, float, float, float, Optional[float], Optional[float]]],
        ] = {}
        phase_a_fit_count = 0

        if int(n_workers) == 1:
            for lin in lineages:
                for rep in representations:
                    combo_t0 = time.perf_counter()
                    for task in outer_tasks:
                        ofold = task["outer_fold"]
                        tr_donors = list(task["train_donors"])
                        te_donors = list(task["test_donors"])
                        assert not (set(tr_donors) & set(te_donors)), f"Donor overlap in {protocol} {ofold}!"

                        tr_all_bags = _load_donor_subset(lin, tr_donors)
                        tr_elig_bags = [b for b in tr_all_bags if b.is_eligible]

                        fitted_predictors: Dict[
                            str, Tuple[PredictorT, float, str, float, float, float, Optional[float], Optional[float]]
                        ] = {}
                        for mname in base_models:
                            tr_dev = _resolve_train_device(device_pref, mname)
                            _reset_accel_peak_stats(tr_dev)
                            rss_before = _cur_cpu_rss_mib()
                            t_fit0 = time.perf_counter()
                            predictor = fit(
                                tr_elig_bags,
                                model_name=mname,
                                representation=rep,
                                inner_splits=task["inner_splits"],
                                scgpt_encoder=scgpt_enc if rep.startswith("scGPT") else None,
                                mmap_cache=mmap_cache if rep.startswith("scGPT") else None,
                                pca_fold_cache=pca_fold_cache if rep.startswith("PCA") else None,
                                n_steps=n_steps,
                                train_device=tr_dev,
                            )
                            fit_sec = time.perf_counter() - t_fit0
                            rss_after = _cur_cpu_rss_mib()
                            rss_delta = round(rss_after - rss_before, 2)
                            proc_peak_rss = _peak_cpu_rss_mib()
                            fit_peak_xpu = _peak_accel_mib(tr_dev) if tr_dev.startswith("xpu") else None
                            fit_peak_cuda = _peak_accel_mib(tr_dev) if tr_dev.startswith("cuda") else None
                            fitted_predictors[mname] = (
                                predictor,
                                fit_sec,
                                tr_dev,
                                rss_after,
                                rss_delta,
                                proc_peak_rss,
                                fit_peak_xpu,
                                fit_peak_cuda,
                            )
                            fit_time_accum[(protocol, lin, rep, mname)] += fit_sec
                            params_by_combo[(protocol, lin, rep, mname)] = predictor.trainable_params_per_member
                            phase_a_fit_count += 1

                        # Master Spec §1.3 item 5: Matched-hyperparameter background ablation holding
                        # fixed PairedBgMIL's inner-OOF-selected (lambda_pair*, lambda_l2*) with bg weights=0!
                        if run_matched_ablation and "PairedBgMIL" in fitted_predictors:
                            bg_pred = fitted_predictors["PairedBgMIL"][0]
                            if bg_pred.is_evaluable and bg_pred.gamma_star is not None:
                                matched_gamma = HyperparamGamma(
                                    lambda_pair=bg_pred.gamma_star.lambda_pair,
                                    lambda_shift=0.0,
                                    lambda_hinge=0.0,
                                    lambda_excess=0.0,
                                    lambda_l2=bg_pred.gamma_star.lambda_l2,
                                )
                                tr_dev_abl = _resolve_train_device(device_pref, "Paired-ABMIL")
                                _reset_accel_peak_stats(tr_dev_abl)
                                rss_before = _cur_cpu_rss_mib()
                                t_fit0 = time.perf_counter()
                                abl_pred = fit(
                                    tr_elig_bags,
                                    model_name="Paired-ABMIL",
                                    representation=rep,
                                    inner_splits=task["inner_splits"],
                                    gamma_grid=[matched_gamma],
                                    scgpt_encoder=scgpt_enc if rep.startswith("scGPT") else None,
                                    mmap_cache=mmap_cache if rep.startswith("scGPT") else None,
                                    pca_fold_cache=pca_fold_cache if rep.startswith("PCA") else None,
                                    n_steps=n_steps,
                                    train_device=tr_dev_abl,
                                )
                                fit_sec = time.perf_counter() - t_fit0
                                rss_after = _cur_cpu_rss_mib()
                                rss_delta = round(rss_after - rss_before, 2)
                                proc_peak_rss = _peak_cpu_rss_mib()
                                abl_peak_xpu = _peak_accel_mib(tr_dev_abl) if tr_dev_abl.startswith("xpu") else None
                                abl_peak_cuda = _peak_accel_mib(tr_dev_abl) if tr_dev_abl.startswith("cuda") else None
                                fitted_predictors[MATCHED_BG_ABLATION_NAME] = (
                                    abl_pred,
                                    fit_sec,
                                    tr_dev_abl,
                                    rss_after,
                                    rss_delta,
                                    proc_peak_rss,
                                    abl_peak_xpu,
                                    abl_peak_cuda,
                                )
                                fit_time_accum[(protocol, lin, rep, MATCHED_BG_ABLATION_NAME)] += fit_sec
                                params_by_combo[(protocol, lin, rep, MATCHED_BG_ABLATION_NAME)] = (
                                    abl_pred.trainable_params_per_member
                                )
                                phase_a_fit_count += 1

                        if fit_only:
                            for mname, (
                                predictor,
                                fit_sec,
                                tr_dev,
                                rss_after,
                                rss_delta,
                                _,
                                fit_peak_xpu,
                                fit_peak_cuda,
                            ) in fitted_predictors.items():
                                fit_only_records.append(
                                    {
                                        "protocol": protocol,
                                        "outer_fold": ofold,
                                        "lineage": lin,
                                        "representation": rep,
                                        "model_name": mname,
                                        "status": predictor.status,
                                        "gamma_star_tag": predictor.gamma_star.tag() if predictor.gamma_star else "",
                                        "fit_seconds": round(fit_sec, 4),
                                        "cur_cpu_rss_mib": rss_after,
                                        "fit_rss_delta_mib": rss_delta,
                                        "peak_xpu_alloc_mib": fit_peak_xpu,
                                        "peak_cuda_alloc_mib": fit_peak_cuda,
                                    }
                                )
                        else:
                            protocol_fitted[(lin, rep, ofold)] = fitted_predictors

                    combo_sec = time.perf_counter() - combo_t0
                    print(
                        f"[M4-Tier1] {protocol:15s} | {lin:8s} | {rep:9s} | PhaseA_fits={len(models)*len(outer_tasks)} | "
                        f"elapsed={combo_sec:6.1f}s | cur_RSS={_cur_cpu_rss_mib():.0f} MiB",
                        flush=True,
                    )
        else:
            # Parallel Phase-A execution across `n_workers` isolated `spawn` processes!
            # Strictly loads ONLY `train_donors` (ZERO `test_donors` touched before `on_phase_a_complete`!).
            phase_a_t0 = time.perf_counter()
            pretrained_candidate = root / "artifacts" / "v2_cache" / "pretrained" / "scgpt_human"
            has_pretrained_on_disk = (pretrained_candidate / "best_model.pt").is_file()
            pretrained_dir_str = str(pretrained_candidate) if has_pretrained_on_disk else None
            mmap_dir_str = str(mmap_cache.cache_root) if mmap_cache is not None else None
            bsize_val = int(scgpt_enc.batch_size) if scgpt_enc is not None else 32
            parent_torch_threads = int(torch.get_num_threads())

            # Step A1: Load train-only bags & pre-warm scGPT mmap cache sequentially in parent process
            train_bags_by_key: Dict[Tuple[str, str], List[BagExpressionInput]] = {}
            inner_by_ofold: Dict[str, Any] = {}
            for task in outer_tasks:
                ofold = task["outer_fold"]
                tr_donors = list(task["train_donors"])
                te_donors = list(task["test_donors"])
                assert not (set(tr_donors) & set(te_donors)), f"Donor overlap in {protocol} {ofold}!"
                inner_by_ofold[ofold] = task["inner_splits"]
                for lin in lineages:
                    tr_all = _load_donor_subset(lin, tr_donors)
                    tr_elig = [b for b in tr_all if b.is_eligible]
                    train_bags_by_key[(lin, ofold)] = tr_elig

            if any(r.startswith("scGPT") for r in representations) and mmap_cache is not None and scgpt_enc is not None:
                for lin in lineages:
                    for task in outer_tasks:
                        ofold = task["outer_fold"]
                        tr_elig = train_bags_by_key[(lin, ofold)]
                        if not tr_elig:
                            continue
                        for tr_in_d, _va_in_d in task["inner_splits"]:
                            tr_in_set = set(tr_in_d)
                            tr_in_bags = [b for b in tr_elig if b.donor_uid in tr_in_set]
                            if not tr_in_bags:
                                continue
                            ax_genes, ax_sha = compute_inner_fold_train_axis(tr_in_bags)
                            mmap_cache.get_or_encode_scgpt_bags(
                                tr_elig,
                                encoder=scgpt_enc,
                                train_axis_genes=ax_genes,
                                train_axis_k_sha=ax_sha,
                            )

            # Ensure spawned child processes resolve `crlm_v2` and `scripts.m4_tier1_core_models`
            prev_pypath = os.environ.get("PYTHONPATH")
            req_paths = [str(_REPO_ROOT_DEFAULT), str(_REPO_ROOT_DEFAULT / "src")]
            merged_pypath = os.pathsep.join(
                req_paths + ([prev_pypath] if prev_pypath else [])
            )
            os.environ["PYTHONPATH"] = merged_pypath
            from scripts.m4_tier1_core_models import _phase_a_fit_worker as _spawn_worker_fn

            def _model_lpt_priority(m: str) -> int:
                if m == "PairedBgMIL":
                    return 0
                if m == "Paired-ABMIL":
                    return 1
                return 2

            raw_results: Dict[
                Tuple[str, str, str, str],
                Tuple[PredictorT, float, str, float, float, float, Optional[float], Optional[float]],
            ] = {}
            mp_ctx = multiprocessing.get_context("spawn")
            try:
                with concurrent.futures.ProcessPoolExecutor(
                    max_workers=int(n_workers), mp_context=mp_ctx
                ) as pool:
                    wave1_jobs: List[Dict[str, Any]] = []
                    for mname in sorted(base_models, key=_model_lpt_priority):
                        for lin in lineages:
                            for rep in representations:
                                for task in outer_tasks:
                                    ofold = task["outer_fold"]
                                    tr_dev_j = _resolve_train_device(device_pref, mname)
                                    wave1_jobs.append(
                                        {
                                            "repo_root_str": str(root),
                                            "lin": lin,
                                            "rep": rep,
                                            "ofold": ofold,
                                            "fit_model_name": mname,
                                            "slot_name": mname,
                                            "tr_elig_bags": train_bags_by_key[(lin, ofold)],
                                            "inner_splits": inner_by_ofold[ofold],
                                            "gamma_grid": None,
                                            "n_steps": int(n_steps),
                                            "tr_dev": tr_dev_j,
                                            "pretrained_dir_str": pretrained_dir_str if rep.startswith("scGPT") else None,
                                            "inline_scgpt_enc": (
                                                scgpt_enc
                                                if (rep.startswith("scGPT") and pretrained_dir_str is None)
                                                else None
                                            ),
                                            "mmap_cache_dir_str": mmap_dir_str if rep.startswith("scGPT") else None,
                                            "batch_size": bsize_val,
                                            "torch_threads": parent_torch_threads if tr_dev_j == "cpu" else 1,
                                        }
                                    )

                    futs1 = [pool.submit(_spawn_worker_fn, j) for j in wave1_jobs]
                    done1 = 0
                    for fut in concurrent.futures.as_completed(futs1):
                        res = fut.result()
                        done1 += 1
                        raw_results[(res["lin"], res["rep"], res["ofold"], res["slot_name"])] = (
                            res["predictor"],
                            res["fit_sec"],
                            res["tr_dev"],
                            res["rss_after"],
                            res["rss_delta"],
                            res["proc_peak_rss"],
                            res["fit_peak_xpu"],
                            res["fit_peak_cuda"],
                        )
                        if done1 % max(1, min(10, len(wave1_jobs))) == 0 or done1 == len(wave1_jobs):
                            print(
                                f"  [PhaseA-W1 {protocol}] {done1}/{len(wave1_jobs)} fits done "
                                f"({time.perf_counter() - phase_a_t0:.1f}s)",
                                flush=True,
                            )

                    if run_matched_ablation:
                        wave2_jobs: List[Dict[str, Any]] = []
                        for lin in lineages:
                            for rep in representations:
                                for task in outer_tasks:
                                    ofold = task["outer_fold"]
                                    bg_entry = raw_results.get((lin, rep, ofold, "PairedBgMIL"))
                                    if bg_entry is None:
                                        continue
                                    bg_pred = bg_entry[0]
                                    if bg_pred.is_evaluable and bg_pred.gamma_star is not None:
                                        matched_gamma = HyperparamGamma(
                                            lambda_pair=bg_pred.gamma_star.lambda_pair,
                                            lambda_shift=0.0,
                                            lambda_hinge=0.0,
                                            lambda_excess=0.0,
                                            lambda_l2=bg_pred.gamma_star.lambda_l2,
                                        )
                                        tr_dev_abl_j = _resolve_train_device(device_pref, "Paired-ABMIL")
                                        wave2_jobs.append(
                                            {
                                                "repo_root_str": str(root),
                                                "lin": lin,
                                                "rep": rep,
                                                "ofold": ofold,
                                                "fit_model_name": "Paired-ABMIL",
                                                "slot_name": MATCHED_BG_ABLATION_NAME,
                                                "tr_elig_bags": train_bags_by_key[(lin, ofold)],
                                                "inner_splits": inner_by_ofold[ofold],
                                                "gamma_grid": [matched_gamma],
                                                "n_steps": int(n_steps),
                                                "tr_dev": tr_dev_abl_j,
                                                "pretrained_dir_str": pretrained_dir_str if rep.startswith("scGPT") else None,
                                                "inline_scgpt_enc": (
                                                    scgpt_enc
                                                    if (rep.startswith("scGPT") and pretrained_dir_str is None)
                                                    else None
                                                ),
                                                "mmap_cache_dir_str": mmap_dir_str if rep.startswith("scGPT") else None,
                                                "batch_size": bsize_val,
                                                "torch_threads": parent_torch_threads if tr_dev_abl_j == "cpu" else 1,
                                            }
                                        )
                        if wave2_jobs:
                            futs2 = [pool.submit(_spawn_worker_fn, j) for j in wave2_jobs]
                            for fut in concurrent.futures.as_completed(futs2):
                                res = fut.result()
                                raw_results[(res["lin"], res["rep"], res["ofold"], res["slot_name"])] = (
                                    res["predictor"],
                                    res["fit_sec"],
                                    res["tr_dev"],
                                    res["rss_after"],
                                    res["rss_delta"],
                                    res["proc_peak_rss"],
                                    res["fit_peak_xpu"],
                                    res["fit_peak_cuda"],
                                )
            finally:
                if prev_pypath is None:
                    os.environ.pop("PYTHONPATH", None)
                else:
                    os.environ["PYTHONPATH"] = prev_pypath

            # Reassemble in exact canonical `(lin, rep, task, mname)` order!
            ordered_slots = list(base_models) + ([MATCHED_BG_ABLATION_NAME] if run_matched_ablation else [])
            for lin in lineages:
                for rep in representations:
                    for task in outer_tasks:
                        ofold = task["outer_fold"]
                        fitted_predictors = {}
                        for slot in ordered_slots:
                            entry = raw_results.get((lin, rep, ofold, slot))
                            if entry is None:
                                continue
                            fitted_predictors[slot] = entry
                            fit_time_accum[(protocol, lin, rep, slot)] += entry[1]
                            params_by_combo[(protocol, lin, rep, slot)] = entry[0].trainable_params_per_member
                            phase_a_fit_count += 1
                        if fit_only:
                            for mname, (
                                predictor,
                                fit_sec,
                                tr_dev,
                                rss_after,
                                rss_delta,
                                _,
                                fit_peak_xpu,
                                fit_peak_cuda,
                            ) in fitted_predictors.items():
                                fit_only_records.append(
                                    {
                                        "protocol": protocol,
                                        "outer_fold": ofold,
                                        "lineage": lin,
                                        "representation": rep,
                                        "model_name": mname,
                                        "status": predictor.status,
                                        "gamma_star_tag": predictor.gamma_star.tag() if predictor.gamma_star else "",
                                        "fit_seconds": round(fit_sec, 4),
                                        "cur_cpu_rss_mib": rss_after,
                                        "fit_rss_delta_mib": rss_delta,
                                        "peak_xpu_alloc_mib": fit_peak_xpu,
                                        "peak_cuda_alloc_mib": fit_peak_cuda,
                                    }
                                )
                        else:
                            protocol_fitted[(lin, rep, ofold)] = fitted_predictors
            print(
                f"[M4-Tier1] {protocol:15s} | PARALLEL PhaseA (n_workers={n_workers}) | "
                f"fits={phase_a_fit_count} | wall={time.perf_counter() - phase_a_t0:6.1f}s | "
                f"cur_RSS={_cur_cpu_rss_mib():.0f} MiB",
                flush=True,
            )

        if on_phase_a_complete is not None:
            on_phase_a_complete(protocol, phase_a_fit_count, sorted(p.as_posix() for p in all_input_paths))

        if fit_only:
            continue

        # ======================================================================
        # PHASE B (POST-FIT EVALUATION ONLY — AFTER ALL PHASE A FITS COMPLETE!)
        # ======================================================================
        for lin in lineages:
            for rep in representations:
                for task in outer_tasks:
                    ofold = task["outer_fold"]
                    te_donors = list(task["test_donors"])
                    te_all_bags = _load_donor_subset(lin, te_donors)
                    fitted_predictors = protocol_fitted.pop((lin, rep, ofold), {})

                    for mname, (
                        predictor,
                        fit_sec,
                        tr_dev,
                        rss_after,
                        rss_delta,
                        proc_peak_rss,
                        fit_peak_xpu,
                        fit_peak_cuda,
                    ) in fitted_predictors.items():
                        compute_gene_attr = rep.startswith("PCA")
                        te_preds = predictor.predict_bags(
                            te_all_bags,
                            scgpt_encoder=scgpt_enc if rep.startswith("scGPT") else None,
                            mmap_cache=mmap_cache if rep.startswith("scGPT") else None,
                            compute_gene_attribution=compute_gene_attr,
                        )

                        fold_gene_weight_accum: Dict[str, List[float]] = {}
                        fold_gene_attr_lm_accum: Dict[str, List[float]] = {}
                        fold_gene_attr_pt_accum: Dict[str, List[float]] = {}

                        for bag, p_res in zip(te_all_bags, te_preds):
                            y_true = 1 if p_res.tissue_type == "LM" else (0 if p_res.tissue_type == "PT" else -1)
                            beta0_val = float(p_res.mean_beta0) if p_res.mean_beta0 is not None else float("nan")
                            cell_sum = float("nan")
                            cell_res = float("nan")
                            if (not p_res.is_abstained) and p_res.cell_contributions is not None and np.isfinite(beta0_val):
                                cell_sum = float(np.sum(p_res.cell_contributions.astype(np.float64)))
                                cell_res = abs(cell_sum - (float(p_res.s_bar) - beta0_val))
                            gene_sum = float("nan")
                            gene_res = float("nan")
                            if (not p_res.is_abstained) and p_res.gene_attributions is not None and np.isfinite(beta0_val):
                                gene_sum = float(sum(p_res.gene_attributions.values()))
                                gene_res = abs(gene_sum - (float(p_res.s_bar) - beta0_val))

                            pred_rows.append(
                                {
                                    "protocol": protocol,
                                    "outer_fold": ofold,
                                    "lineage": lin,
                                    "representation": rep,
                                    "model_name": mname,
                                    "bag_key": p_res.bag_key,
                                    "cohort_id": p_res.cohort_id,
                                    "donor_uid": p_res.donor_uid,
                                    "tissue_type": p_res.tissue_type,
                                    "lesion_uid": p_res.lesion_uid,
                                    "library_uid": p_res.library_uid,
                                    "y_true": y_true,
                                    "is_m2_eligible": bool(bag.is_eligible),
                                    "is_abstained": bool(p_res.is_abstained),
                                    "abstain_reason": p_res.abstain_reason or "",
                                    "s_bar": float(p_res.s_bar),
                                    "p_T": float(p_res.p_T),
                                    "y_hat_0": -1 if p_res.y_hat_0 is None else int(p_res.y_hat_0),
                                    "y_hat_sens75": -1 if p_res.y_hat_sens75 is None else int(p_res.y_hat_sens75),
                                    "tau_raw_0": float(predictor.tau_raw_0),
                                    "tau_raw_sens75": float(predictor.tau_raw_sens75),
                                    "platt_a": float(predictor.platt.a) if predictor.platt else float("nan"),
                                    "platt_c": float(predictor.platt.c) if predictor.platt else float("nan"),
                                    "gamma_star_tag": predictor.gamma_star.tag() if predictor.gamma_star else "",
                                    "mean_beta0": beta0_val,
                                    "cell_contrib_sum": cell_sum,
                                    "cell_contrib_sum_residual": cell_res,
                                    "gene_attr_sum": gene_sum,
                                    "gene_attr_sum_residual": gene_res,
                                    "inference_ms": float(p_res.inference_ms),
                                }
                            )

                            if compute_gene_attr and not p_res.is_abstained and p_res.gene_weights and p_res.gene_attributions:
                                for g, gw in p_res.gene_weights.items():
                                    fold_gene_weight_accum.setdefault(g, []).append(float(gw))
                                if p_res.tissue_type == "LM":
                                    for g, ga in p_res.gene_attributions.items():
                                        fold_gene_attr_lm_accum.setdefault(g, []).append(float(ga))
                                elif p_res.tissue_type == "PT":
                                    for g, ga in p_res.gene_attributions.items():
                                        fold_gene_attr_pt_accum.setdefault(g, []).append(float(ga))
                                if protocol == "JointDev_5Fold" and mname == "PairedBgMIL":
                                    for g in sorted(p_res.gene_attributions.keys()):
                                        bag_gene_attr_rows.append(
                                            {
                                                "protocol": protocol,
                                                "outer_fold": ofold,
                                                "lineage": lin,
                                                "representation": rep,
                                                "model_name": mname,
                                                "bag_key": p_res.bag_key,
                                                "donor_uid": p_res.donor_uid,
                                                "tissue_type": p_res.tissue_type,
                                                "gene": g,
                                                "gene_weight": float(p_res.gene_weights.get(g, 0.0)),
                                                "gene_attribution": float(p_res.gene_attributions[g]),
                                            }
                                        )

                            if (
                                protocol == "JointDev_5Fold"
                                and mname == "PairedBgMIL"
                                and not p_res.is_abstained
                                and p_res.cell_contributions is not None
                                and p_res.mean_attention_weights is not None
                            ):
                                for bc, a_c, phi_c in zip(
                                    bag.barcodes, p_res.mean_attention_weights, p_res.cell_contributions
                                ):
                                    cell_contrib_rows.append(
                                        {
                                            "protocol": protocol,
                                            "outer_fold": ofold,
                                            "lineage": lin,
                                            "representation": rep,
                                            "model_name": mname,
                                            "bag_key": p_res.bag_key,
                                            "donor_uid": p_res.donor_uid,
                                            "tissue_type": p_res.tissue_type,
                                            "barcode": str(bc),
                                            "mean_attention": float(a_c),
                                            "cell_contribution_phi": float(phi_c),
                                        }
                                    )

                        if compute_gene_attr and fold_gene_weight_accum:
                            for g in sorted(fold_gene_weight_accum.keys()):
                                mw = float(np.mean(fold_gene_weight_accum[g]))
                                lm_a = float(np.mean(fold_gene_attr_lm_accum[g])) if g in fold_gene_attr_lm_accum else 0.0
                                pt_a = float(np.mean(fold_gene_attr_pt_accum[g])) if g in fold_gene_attr_pt_accum else 0.0
                                gene_attr_rows.append(
                                    {
                                        "protocol": protocol,
                                        "outer_fold": ofold,
                                        "lineage": lin,
                                        "representation": rep,
                                        "model_name": mname,
                                        "gene": g,
                                        "mean_gene_weight": mw,
                                        "mean_attr_LM": lm_a,
                                        "mean_attr_PT": pt_a,
                                        "diff_attr_LM_minus_PT": lm_a - pt_a,
                                    }
                                )

                        pred_ms = [p.inference_ms for p in te_preds if not p.is_abstained]
                        efficiency_rows.append(
                            {
                                "protocol": protocol,
                                "outer_fold": ofold,
                                "lineage": lin,
                                "representation": rep,
                                "model_name": mname,
                                "train_device_used": tr_dev,
                                "status": predictor.status,
                                "fit_seconds": round(fit_sec, 4),
                                "mean_inference_ms": round(float(np.mean(pred_ms)), 4) if pred_ms else float("nan"),
                                "trainable_params_per_member": int(predictor.trainable_params_per_member),
                                "cur_cpu_rss_mib": rss_after,
                                "fit_rss_delta_mib": rss_delta,
                                "process_peak_cpu_rss_mib": proc_peak_rss,
                                "peak_xpu_alloc_mib": fit_peak_xpu,
                                "peak_cuda_alloc_mib": fit_peak_cuda,
                                "gamma_star_tag": predictor.gamma_star.tag() if predictor.gamma_star else "",
                                "platt_a": float(predictor.platt.a) if predictor.platt else float("nan"),
                                "platt_c": float(predictor.platt.c) if predictor.platt else float("nan"),
                                "tau_raw_sens75": float(predictor.tau_raw_sens75),
                                "oof_achieved_sens75": float(predictor.oof_achieved_sens75),
                                "sens50_feasibility_fallback": bool(predictor.sens50_feasibility_fallback),
                                "n_grid_points": len(predictor.grid_evaluations),
                            }
                        )

                    fitted_predictors.clear()
                    gc.collect()

    return {
        "fit_only": fit_only,
        "fit_only_records": fit_only_records,
        "pred_rows": pred_rows,
        "efficiency_rows": efficiency_rows,
        "gene_attr_rows": gene_attr_rows,
        "bag_gene_attr_rows": bag_gene_attr_rows,
        "cell_contrib_rows": cell_contrib_rows,
        "fit_time_accum": fit_time_accum,
        "params_by_combo": params_by_combo,
        "run_matched_ablation": run_matched_ablation,
        "accessed_input_paths": sorted(p.as_posix() for p in all_input_paths),
    }


def _is_real_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _validate_tier0_release_gate(repo_root: Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Verify full Tier-0 release gate (booleans AND underlying numeric measurements, live JUnit 1..9 & 16, weights parity)."""
    root = repo_root.resolve()
    pilot_path = root / "artifacts" / "m4" / "tier0_resource_pilot.json"
    weights_manifest_path = root / "artifacts" / "m4" / "scgpt_weights_manifest.json"
    with guarded_open(pilot_path, "rb", stage=STAGE_NAME, repo_root=root, compute_sha256=True) as fh:
        pilot_data = json.loads(fh.read().decode("utf-8"))
    checks = pilot_data.get("gate_checks", {})
    req_gate_keys = (
        "sandbox_active_bwrap_or_fallback",
        "scgpt_strict_load_and_parity_pass",
        "scgpt_mmap_cross_backend_parity_pass",
        "real_cell_eval_perm_invariant",
        "scgpt_sample_min_2000_cells",
        "mil_train_min_200_steps",
        "stage_tests_1_to_9_and_16_passed",
        "mmap_warm_cache_100pct_hit",
        "all_pca32_core3_evaluable",
        "all_scgpt512_core3_evaluable",
        "peak_cpu_rss_under_16gib",
    )
    failed_gates = [k for k in req_gate_keys if checks.get(k) is not True]
    if pilot_data.get("tier0_gate_passed") is not True or failed_gates:
        raise RuntimeError(
            f"Refusing to run M4 Tier-1 before full Tier-0 release gate passes: failed={failed_gates}"
        )

    bench_2k = pilot_data.get("scgpt_2000_cell_benchmark", {})
    n_pilot_cells = int(bench_2k.get("n_cells", 0)) if _is_real_num(bench_2k.get("n_cells")) else 0
    n_pilot_steps = int(pilot_data.get("n_steps", 0)) if _is_real_num(pilot_data.get("n_steps")) else 0
    if n_pilot_cells < 2000 or n_pilot_steps < 200:
        raise RuntimeError(
            f"Tier-0 pilot below minimum thresholds: n_cells={n_pilot_cells} (<2000) or n_steps={n_pilot_steps} (<200)"
        )

    # Numeric check: real-cell permutation invariance == 0.0 & mmap cross-backend parity < 1e-5
    real_perm_diff = bench_2k.get("real_64cell_perm_max_abs_diff")
    if not _is_real_num(real_perm_diff) or float(real_perm_diff) != 0.0:
        raise RuntimeError(
            f"Tier-0 real-cell permutation invariance failed numerically: real_64cell_perm_max_abs_diff={real_perm_diff}"
        )
    mmap_parity_diff = pilot_data.get("mmap_cross_backend_parity_max_abs_diff")
    if not _is_real_num(mmap_parity_diff) or float(mmap_parity_diff) < 0.0 or float(mmap_parity_diff) >= 1e-5:
        raise RuntimeError(
            f"Tier-0 mmap cross-backend parity failed numerically: mmap_cross_backend_parity_max_abs_diff={mmap_parity_diff}"
        )

    # Numeric check: peak CPU RSS < 16 GiB (16,384 MiB)
    res_sum = pilot_data.get("resource_summary")
    peak_rss = pilot_data.get("peak_cpu_rss_mib")
    if peak_rss is None and isinstance(res_sum, Mapping):
        peak_rss = res_sum.get("peak_cpu_rss_mib")
    if not _is_real_num(peak_rss) or float(peak_rss) < 0.0 or float(peak_rss) >= 16384.0:
        raise RuntimeError(
            f"Tier-0 peak CPU RSS gate failed numerically: peak_cpu_rss_mib={peak_rss} (must be < 16384.0 MiB)"
        )
    if isinstance(res_sum, Mapping) and "peak_cpu_rss_mib" in res_sum and res_sum["peak_cpu_rss_mib"] is not None:
        res_rss = res_sum["peak_cpu_rss_mib"]
        if not _is_real_num(res_rss) or float(res_rss) < 0.0 or float(res_rss) >= 16384.0:
            raise RuntimeError(
                f"Tier-0 resource_summary peak CPU RSS failed numerically: peak_cpu_rss_mib={res_rss}"
            )

    # Numeric check: 100% warm mmap cache hit rate (== 1.0)
    mmap_info = pilot_data.get("scgpt_fold1_mmap_cache")
    if not isinstance(mmap_info, Mapping):
        raise RuntimeError(f"Tier-0 scgpt_fold1_mmap_cache missing or invalid: {mmap_info}")
    warm_hit_rate = mmap_info.get("warm_hit_rate")
    if not _is_real_num(warm_hit_rate) or float(warm_hit_rate) != 1.0:
        raise RuntimeError(
            f"Tier-0 warm mmap cache hit rate failed numerically: warm_hit_rate={warm_hit_rate} (must be 1.0)"
        )
    if mmap_info.get("n_bags") is not None or mmap_info.get("warm_hits") is not None:
        n_bags_m = mmap_info.get("n_bags")
        w_hits_m = mmap_info.get("warm_hits")
        if not (_is_real_num(n_bags_m) and _is_real_num(w_hits_m) and int(n_bags_m) > 0 and int(w_hits_m) == int(n_bags_m)):
            raise RuntimeError(
                f"Tier-0 warm mmap cache counts inconsistent: warm_hits={w_hits_m}, n_bags={n_bags_m}"
            )
    if "all_bags_passed_vocab_gate" in mmap_info and mmap_info.get("all_bags_passed_vocab_gate") is not True:
        raise RuntimeError("Tier-0 scgpt_fold1_mmap_cache reports all_bags_passed_vocab_gate != True")

    for grp_key in ("pca32_core3_models", "scgpt512_core3_models"):
        m_grp = pilot_data.get(grp_key)
        if isinstance(m_grp, Mapping) and m_grp:
            bad_m = [mk for mk, mv in m_grp.items() if not isinstance(mv, Mapping) or mv.get("status") != "OK"]
            if bad_m:
                raise RuntimeError(f"Tier-0 {grp_key} non-OK model statuses: {bad_m}")

    live_junit = _verify_junit_stage_tests(root, stage=STAGE_NAME)
    if not live_junit["passed"]:
        raise RuntimeError(f"Refusing M4 Tier-1: live stage test JUnit gate failed: {live_junit}")

    with guarded_open(weights_manifest_path, "rb", stage=STAGE_NAME, repo_root=root, compute_sha256=True) as fh:
        weights_manifest = json.loads(fh.read().decode("utf-8"))
    hp = weights_manifest.get("hardware_parity", {})
    if not isinstance(hp, Mapping) or hp.get("parity_pass") is not True:
        raise RuntimeError(f"scGPT weights manifest parity_pass failed: {hp}")

    for cpu_k in ("cpu_repeat_max_abs_diff", "cpu_cell_perm_max_abs_diff", "cpu_bs16_vs_bs4_max_abs_diff"):
        v = hp.get(cpu_k)
        if not _is_real_num(v) or float(v) != 0.0:
            raise RuntimeError(f"scGPT weights manifest CPU parity failed numerically on {cpu_k}={v}")

    # Any present accelerator repeat/perm diff MUST be exact 0.0, even if primary_device == 'cpu'!
    for acc_zero_k in (
        "accel_repeat_max_abs_diff",
        "accel_perm_max_abs_diff",
        "xpu_repeat_max_abs_diff",
        "cuda_repeat_max_abs_diff",
    ):
        v = hp.get(acc_zero_k)
        if v is not None and (not _is_real_num(v) or float(v) != 0.0):
            raise RuntimeError(f"scGPT weights manifest accelerator invariance failed on {acc_zero_k}={v}")

    for cross_k in (
        "cpu_vs_accel_fp32_max_abs_diff",
        "cpu_vs_xpu_fp32_max_abs_diff",
        "cpu_vs_cuda_fp32_max_abs_diff",
    ):
        v = hp.get(cross_k)
        if v is not None and (not _is_real_num(v) or float(v) < 0.0 or float(v) >= 1e-5):
            raise RuntimeError(f"scGPT weights manifest cross-backend parity failed on {cross_k}={v}")

    # Whenever an accelerator is declared, all 3 numeric accelerator measurements MUST be present and valid!
    primary_dev = str(hp.get("primary_device", "cpu"))
    declared_accel = (
        (primary_dev != "cpu")
        or (hp.get("xpu_available") is True)
        or (hp.get("cuda_available") is True)
    )
    if declared_accel:
        acc_rep = hp.get("accel_repeat_max_abs_diff")
        acc_perm = hp.get("accel_perm_max_abs_diff")
        cross_diff = hp.get("cpu_vs_accel_fp32_max_abs_diff")
        if (
            not (_is_real_num(acc_rep) and float(acc_rep) == 0.0)
            or not (_is_real_num(acc_perm) and float(acc_perm) == 0.0)
            or not (_is_real_num(cross_diff) and 0.0 <= float(cross_diff) < 1e-5)
        ):
            raise RuntimeError(
                f"scGPT weights manifest missing or invalid required accelerator parity measurements: {hp}"
            )
    return pilot_data, weights_manifest


def run_tier1_core_models(
    repo_root: Path,
    *,
    protocols: Sequence[str] = TIER1_PROTOCOLS,
    lineages: Sequence[str] = CANONICAL_LINEAGES,
    representations: Sequence[str] = TIER1_REPRESENTATIONS,
    models: Sequence[str] = TIER1_ALL_MODELS,
    batch_size: int = 32,
    n_steps: int = 200,
    device_pref: str = "cpu",
    n_workers: int = 1,
) -> Dict[str, Any]:
    t_start = time.perf_counter()
    root = repo_root.resolve()

    # Mandatory hard OS-level sandbox entry guard BEFORE any file read!
    sb_info = assert_stage_sandbox_active(STAGE_NAME, repo_root=root)
    configure_deterministic_fp32()
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")

    pilot_path = root / "artifacts" / "m4" / "tier0_resource_pilot.json"
    weights_manifest_path = root / "artifacts" / "m4" / "scgpt_weights_manifest.json"
    splits_path = root / "artifacts" / "m1" / "donor_splits.json"
    all_input_paths: set[Path] = {
        splits_path,
        pilot_path,
        weights_manifest_path,
        root / "configs" / "stage_test_dag.yaml",
    }

    _, weights_manifest = _validate_tier0_release_gate(root)

    with guarded_open(splits_path, "rb", stage=STAGE_NAME, repo_root=root, compute_sha256=True) as fh:
        splits = json.loads(fh.read().decode("utf-8"))

    # Verify scGPT pretrained checkpoint file SHA-256 digests against accepted manifest BEFORE loading!
    need_scgpt = any(r.startswith("scGPT") for r in representations)
    scgpt_enc: Optional[ScGPTDeterministicEncoder] = None
    mmap_cache: Optional[LazyMmapEmbeddingCache] = None
    if need_scgpt:
        pretrained_dir = root / "artifacts" / "v2_cache" / "pretrained" / "scgpt_human"
        for fname in ("args.json", "vocab.json", "best_model.pt"):
            fpath = pretrained_dir / fname
            actual_sha = _sha256_guarded(fpath, repo_root=root)
            all_input_paths.add(fpath)
            expected_sha = str(weights_manifest["files"][fname]["sha256"])
            if actual_sha != expected_sha:
                raise RuntimeError(
                    f"scGPT checkpoint digest mismatch for {fname}: got {actual_sha}, expected {expected_sha}"
                )
        enc_dev = "cuda:0" if (device_pref.startswith("cuda") and torch.cuda.is_available()) else "cpu"
        scgpt_enc = ScGPTDeterministicEncoder.from_pretrained_dir(
            pretrained_dir, device=enc_dev, stage=STAGE_NAME, repo_root=root, batch_size=batch_size
        )
        mmap_cache = LazyMmapEmbeddingCache(
            root / "artifacts" / "v2_cache" / "mmap_embeddings",
            stage=STAGE_NAME,
            repo_root=root,
        )

    exec_out = _execute_tier1_protocols(
        root,
        splits=splits,
        protocols=protocols,
        lineages=lineages,
        representations=representations,
        models=models,
        scgpt_enc=scgpt_enc,
        mmap_cache=mmap_cache,
        n_steps=n_steps,
        device_pref=device_pref,
        all_input_paths=all_input_paths,
        fit_only=False,
        n_workers=n_workers,
    )
    pred_rows = exec_out["pred_rows"]
    efficiency_rows = exec_out["efficiency_rows"]
    gene_attr_rows = exec_out["gene_attr_rows"]
    bag_gene_attr_rows = exec_out["bag_gene_attr_rows"]
    cell_contrib_rows = exec_out["cell_contrib_rows"]
    fit_time_accum = exec_out["fit_time_accum"]
    params_by_combo = exec_out["params_by_combo"]
    run_matched_ablation = exec_out["run_matched_ablation"]

    # Assemble DataFrames & compute 8-dimension metrics + 3-lineage equal-weight macro averages
    preds_df = pd.DataFrame(pred_rows)
    eff_df = pd.DataFrame(efficiency_rows)
    gene_attr_df = pd.DataFrame(gene_attr_rows)
    bag_gene_attr_df = pd.DataFrame(bag_gene_attr_rows)
    cell_contrib_df = pd.DataFrame(cell_contrib_rows)

    metrics_df = build_metrics_summary_table(
        preds_df,
        protocols=protocols,
        lineages=lineages,
        representations=representations,
        models=models,
        fit_time_accum=fit_time_accum,
        params_by_combo=params_by_combo,
        n_boot=10000,
    )

    # Save ALL Tier-1 outputs under artifacts/m4/tier1/ via firewall-validated paths
    out_dir = root / "artifacts" / "m4" / "tier1"
    out_dir.mkdir(parents=True, exist_ok=True)

    preds_path = out_dir / "tier1_outer_predictions.parquet"
    metrics_path = out_dir / "tier1_metrics_summary.csv"
    eff_path = out_dir / "tier1_runtime_efficiency_ledger.csv"
    gene_attr_path = out_dir / "tier1_gene_attributions.parquet"
    bag_gene_attr_path = out_dir / "tier1_jointdev_bag_gene_attributions.parquet"
    cell_contrib_path = out_dir / "tier1_cell_contributions.parquet"
    reliability_plot_path = out_dir / "tier1_reliability_calibration.png"
    summary_json_path = out_dir / "tier1_summary_report.json"

    for p_out, df_out, fmt in (
        (preds_path, preds_df, "parquet"),
        (metrics_path, metrics_df, "csv"),
        (eff_path, eff_df, "csv"),
        (gene_attr_path, gene_attr_df, "parquet"),
        (bag_gene_attr_path, bag_gene_attr_df, "parquet"),
        (cell_contrib_path, cell_contrib_df, "parquet"),
    ):
        resolved = validate_path_access(p_out, stage=STAGE_NAME, mode="wb", repo_root=root)
        if fmt == "parquet":
            df_out.to_parquet(resolved, index=False)
        else:
            df_out.to_csv(resolved, index=False)

    _plot_tier1_reliability(preds_df, reliability_plot_path, repo_root=root)

    # Include ALL consumed mmap store files (embeddings.npy, bag_slices.parquet, manifest.json) in DAG inputs!
    if mmap_cache is not None:
        all_input_paths.update(mmap_cache.accessed_store_paths)

    def _clean_json(obj: Any) -> Any:
        if isinstance(obj, float):
            return None if (math.isnan(obj) or math.isinf(obj)) else round(obj, 6)
        if isinstance(obj, dict):
            return {k: _clean_json(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_clean_json(v) for v in obj]
        return obj

    pred_non_abs = preds_df[~preds_df["is_abstained"].astype(bool)]
    elig_mask = preds_df["is_m2_eligible"].astype(bool)
    max_cell_res = float(pred_non_abs["cell_contrib_sum_residual"].max()) if len(pred_non_abs) else 0.0
    pca_non_abs = pred_non_abs[pred_non_abs["representation"].str.startswith("PCA")]
    max_gene_res = float(pca_non_abs["gene_attr_sum_residual"].max()) if len(pca_non_abs) else 0.0

    # Matched-hyperparameter background ablation summary (PairedBgMIL minus Paired-ABMIL-MatchedBgAblation)
    macro_df = metrics_df[metrics_df["lineage"] == "MACRO_AVG_3LINEAGES"]
    matched_deltas: List[Dict[str, Any]] = []
    if run_matched_ablation:
        for protocol in protocols:
            for rep in representations:
                bg_r = macro_df[
                    (macro_df["protocol"] == protocol)
                    & (macro_df["representation"] == rep)
                    & (macro_df["model_name"] == "PairedBgMIL")
                ]
                ab_r = macro_df[
                    (macro_df["protocol"] == protocol)
                    & (macro_df["representation"] == rep)
                    & (macro_df["model_name"] == MATCHED_BG_ABLATION_NAME)
                ]
                if len(bg_r) == 1 and len(ab_r) == 1:
                    b0, a0 = bg_r.iloc[0], ab_r.iloc[0]
                    matched_deltas.append(
                        {
                            "protocol": protocol,
                            "representation": rep,
                            "delta_weighted_auroc": float(b0["weighted_auroc"] - a0["weighted_auroc"]),
                            "delta_pair_concordance": float(
                                b0["pair_half_win_concordance"] - a0["pair_half_win_concordance"]
                            ),
                            "delta_norm_lesion_pos_at_0": float(
                                b0["norm_lesion_pos_rate_at_0"] - a0["norm_lesion_pos_rate_at_0"]
                            ),
                            "delta_norm_lesion_pos_at_sens75": float(
                                b0["norm_lesion_pos_rate_at_sens75"] - a0["norm_lesion_pos_rate_at_sens75"]
                            ),
                            "bg_norm_pos_at_0": float(b0["norm_lesion_pos_rate_at_0"]),
                            "matched_ablation_norm_pos_at_0": float(a0["norm_lesion_pos_rate_at_0"]),
                        }
                    )

    xpu_peaks = [float(v) for v in eff_df["peak_xpu_alloc_mib"].dropna().tolist()] if "peak_xpu_alloc_mib" in eff_df else []
    cuda_peaks = [float(v) for v in eff_df["peak_cuda_alloc_mib"].dropna().tolist()] if "peak_cuda_alloc_mib" in eff_df else []
    if device_pref in {"auto", "xpu", "xpu:0"}:
        cur_xpu = _peak_accel_mib("xpu:0")
        if cur_xpu is not None:
            xpu_peaks.append(cur_xpu)
    if device_pref == "auto" or device_pref.startswith("cuda"):
        cur_cuda = _peak_accel_mib("cuda:0")
        if cur_cuda is not None:
            cuda_peaks.append(cur_cuda)

    summary_payload = _clean_json(
        {
            "schema_version": "2.7.0",
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "sandbox_info": sb_info,
            "device_pref": device_pref,
            "protocols": list(protocols),
            "lineages": list(lineages),
            "representations": list(representations),
            "models": list(models),
            "n_steps": int(n_steps),
            "n_workers": int(n_workers),
            "total_wall_seconds": round(time.perf_counter() - t_start, 2),
            "peak_cpu_rss_mib": _peak_cpu_rss_mib(),
            "peak_xpu_alloc_mib": max(xpu_peaks) if xpu_peaks else None,
            "peak_cuda_alloc_mib": max(cuda_peaks) if cuda_peaks else None,
            "mmap_cache_stats": dict(mmap_cache.stats) if mmap_cache is not None else {},
            "n_outer_prediction_rows": int(len(preds_df)),
            "n_outer_prediction_eligible_rows": int(elig_mask.sum()),
            "n_outer_prediction_non_abstained_rows": int(len(pred_non_abs)),
            "overall_end_to_end_coverage_rate": float(len(pred_non_abs)) / float(len(preds_df)) if len(preds_df) else 0.0,
            "overall_coverage_given_eligible": (
                float((~preds_df.loc[elig_mask, "is_abstained"].astype(bool)).mean()) if int(elig_mask.sum()) else 0.0
            ),
            "n_gene_attribution_rows": int(len(gene_attr_df)),
            "n_cell_contribution_rows": int(len(cell_contrib_df)),
            "max_cell_contrib_sum_residual": max_cell_res,
            "max_pca_gene_attr_sum_residual": max_gene_res,
            "matched_bg_ablation_delta": matched_deltas,
            "macro_avg_3lineages": macro_df.to_dict(orient="records"),
            "per_lineage_metrics": metrics_df[metrics_df["lineage"] != "MACRO_AVG_3LINEAGES"].to_dict(orient="records"),
        }
    )

    with guarded_open(summary_json_path, "w", stage=STAGE_NAME, repo_root=root, encoding="utf-8") as fh:
        json.dump(summary_payload, fh, indent=2, sort_keys=True)
        fh.write("\n")

    # Register EVERY Tier-1 output in provenance_dag.json with complete end-to-end inputs (incl. mmap stores!)
    sorted_inputs = sorted(all_input_paths, key=lambda p: p.as_posix())
    dag = ProvenanceDAG(root)
    dag.record_artifact(
        preds_path,
        stage=STAGE_NAME,
        producer=PRODUCER_NAME,
        inputs=sorted_inputs,
        metadata={"n_rows": int(len(preds_df)), "protocols": list(protocols), "models": list(models)},
    )
    dag.record_artifact(
        eff_path,
        stage=STAGE_NAME,
        producer=PRODUCER_NAME,
        inputs=sorted_inputs,
        metadata={"n_rows": int(len(eff_df))},
    )
    dag.record_artifact(
        gene_attr_path,
        stage=STAGE_NAME,
        producer=PRODUCER_NAME,
        inputs=sorted_inputs,
        metadata={"n_rows": int(len(gene_attr_df))},
    )
    dag.record_artifact(
        bag_gene_attr_path,
        stage=STAGE_NAME,
        producer=PRODUCER_NAME,
        inputs=sorted_inputs,
        metadata={"n_rows": int(len(bag_gene_attr_df)), "scope": "JointDev_5Fold PairedBgMIL PCA-32 per-bag exact gene attributions"},
    )
    dag.record_artifact(
        cell_contrib_path,
        stage=STAGE_NAME,
        producer=PRODUCER_NAME,
        inputs=sorted_inputs,
        metadata={"n_rows": int(len(cell_contrib_df))},
    )
    dag.record_artifact(
        reliability_plot_path,
        stage=STAGE_NAME,
        producer=PRODUCER_NAME,
        inputs=[preds_path, *sorted_inputs],
        metadata={"description": "Lesion-weighted JointDev_5Fold reliability calibration curves"},
    )
    dag.record_artifact(
        metrics_path,
        stage=STAGE_NAME,
        producer=PRODUCER_NAME,
        inputs=[preds_path, eff_path, *sorted_inputs],
        metadata={"n_rows": int(len(metrics_df))},
    )
    dag.record_artifact(
        summary_json_path,
        stage=STAGE_NAME,
        producer=PRODUCER_NAME,
        inputs=[
            preds_path,
            metrics_path,
            eff_path,
            gene_attr_path,
            bag_gene_attr_path,
            cell_contrib_path,
            reliability_plot_path,
            pilot_path,
            weights_manifest_path,
        ],
        metadata={
            "overall_end_to_end_coverage_rate": summary_payload["overall_end_to_end_coverage_rate"],
            "overall_coverage_given_eligible": summary_payload["overall_coverage_given_eligible"],
        },
    )
    dag.save()

    print(
        f"\n[M4-Tier1] COMPLETE in {summary_payload['total_wall_seconds']}s | "
        f"rows={len(preds_df)} | e2e_cov={summary_payload['overall_end_to_end_coverage_rate']:.4f} | "
        f"elig_cov={summary_payload['overall_coverage_given_eligible']:.4f} | "
        f"max_cell_res={max_cell_res:.2e} | max_gene_res={max_gene_res:.2e} | "
        f"peak_RSS={summary_payload['peak_cpu_rss_mib']} MiB"
    )
    return summary_payload


def main() -> int:
    parser = argparse.ArgumentParser(description="M4 Tier-1: Core 3 models + Matched Bg Ablation across Dev & LOCO.")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--n-steps", type=int, default=200)
    parser.add_argument("--n-workers", type=int, default=1)
    parser.add_argument("--device", type=str, default="cpu", choices=("cpu", "cuda:0", "auto"))
    args = parser.parse_args()
    run_tier1_core_models(
        args.repo_root,
        batch_size=args.batch_size,
        n_steps=args.n_steps,
        device_pref=args.device,
        n_workers=args.n_workers,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

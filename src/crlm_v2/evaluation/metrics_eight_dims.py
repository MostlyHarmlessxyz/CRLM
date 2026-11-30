"""M6 Complete 8-Dimension Evaluation Suite, Reliability Calibration Plots, Clopper-Pearson & Cluster Bootstrap CIs.

Implements V2.7 Master Specification §2.2 item 4 & Part 05 §3:
1. Lesion-weighted AUROC + whole-donor cluster bootstrap 95% CI (`make_numpy_rng("cluster_boot", ...)`).
2. Standard step lesion-weighted Average Precision (AP) + weighted positive proportion using the
   EXACT same hierarchical lesion weights `w_{i,t,l}` (computed whenever positive weight exists,
   including all-LM strata where AP == 1.0!).
3. Task B patient-level paired `(wins, ties, losses)` resolving replicate libraries within `lesion_uid`
   first, half-win concordance, non-tie concordance + exact Clopper-Pearson 95% CI (+ 1-sided 95% UB).
4. Binary metrics at raw zero (`tau_raw_0 = 0.0`) AND frozen Dev OOF 75%-sens (`tau_raw_sens75`, NEVER
   substituting `0.0` when `tau_raw_sens75` is unavailable!) + cluster bootstrap 95% CIs.
5. Calibration on `p_T(x)`: lesion-weighted Brier Score, 10-bin ECE, weighted logistic calibration slope
   & intercept (+ whole-donor cluster bootstrap 95% CIs!), AND automated Reliability Calibration Plot PNG
   matched to the exact primary population, weights, protocol, and lineage.
6. Normal specificity & organ background: lesion-level normal FP, `donor x organ` normal FP (cluster
   bootstrap CI), independent per-donor `k/N` normal FP (exact Clopper-Pearson CI + 1-sided 95% UB),
   Normal AUROC (`NL` vs `NC` or `LV` vs `CL`), signed/absolute quartet background ratios.
7. Efficiency ledger (`train_seconds`, `inference_ms_per_sample`, `trainable_params`, `peak_cpu_rss_mb`,
   `peak_accel_vram_mb`).
8. Coverage (`cov_end_to_end`, `cov_given_eligible`) + strict 3-lineage equal-weight macro-average
   requiring ALL 3 canonical lineages (`T_NK`, `Myeloid`, `B_Plasma`) for every macro estimand and
   simultaneous whole-donor bootstrap draw (including paired & normal metrics!).
- ZERO bare `open()`; validates every write destination via `validate_path_access` BEFORE `mkdir()`.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import beta as beta_dist
from sklearn.metrics import average_precision_score, roc_auc_score

from crlm_v2.biology.subpop_spec import CANONICAL_LINEAGES
from crlm_v2.infra.determinism import make_numpy_rng
from crlm_v2.infra.firewall import validate_path_access
from crlm_v2.models.fit_operator import BagMeta, compute_lesion_weights


WEIGHTED_BOOT_METRIC_KEYS: Tuple[str, ...] = (
    "weighted_auroc",
    "weighted_ap",
    "weighted_pos_rate",
    "weighted_brier",
    "weighted_ece",
    "cal_slope",
    "cal_intercept",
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

MACRO_EXTRA_SIMULTANEOUS_KEYS: Tuple[str, ...] = (
    "task_b_half_win_concordance",
    "task_b_nontie_concordance",
    "pair_mean_D_T",
    "norm_donor_organ_pos_rate_at_0",
    "norm_donor_any_pos_rate_at_0",
    "norm_donor_organ_pos_rate_at_sens75",
    "norm_donor_any_pos_rate_at_sens75",
)


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float, float]:
    """Exact two-sided `(1 - alpha)` Clopper-Pearson binomial CI + exact one-sided `(1 - alpha)` upper bound."""
    n_i = int(n)
    k_i = int(k)
    if n_i <= 0:
        return float("nan"), float("nan"), float("nan")
    if k_i < 0 or k_i > n_i:
        raise ValueError(f"Invalid binomial count k={k_i} for n={n_i}")
    lo = 0.0 if k_i == 0 else float(beta_dist.ppf(alpha / 2.0, k_i, n_i - k_i + 1))
    hi = 1.0 if k_i == n_i else float(beta_dist.ppf(1.0 - alpha / 2.0, k_i + 1, n_i - k_i))
    ub_1s = 1.0 if k_i == n_i else float(beta_dist.ppf(1.0 - alpha, k_i + 1, n_i - k_i))
    return lo, hi, ub_1s


def _has_valid_sens75(df: pd.DataFrame) -> bool:
    """Verify explicit finite frozen `tau_raw_sens75` is available (NEVER substitute `0.0` when absent!)."""
    if "tau_raw_sens75" in df.columns:
        vals = pd.to_numeric(df["tau_raw_sens75"], errors="coerce").to_numpy(dtype=np.float64)
        return bool(vals.size > 0 and np.all(np.isfinite(vals)))
    if "y_hat_sens75" in df.columns:
        vals = pd.to_numeric(df["y_hat_sens75"], errors="coerce").to_numpy(dtype=np.float64)
        return bool(vals.size > 0 and np.all(np.isfinite(vals)))
    return False


def _weighted_binary_metrics(y: np.ndarray, y_hat: np.ndarray, w: np.ndarray) -> Dict[str, float]:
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
    bal_acc = 0.5 * (sens + spec) if (math.isfinite(sens) and math.isfinite(spec)) else float("nan")
    f1_den = 2.0 * tp + fp + fn
    f1 = (2.0 * tp / f1_den) if f1_den > 0.0 else 0.0
    mcc_den = math.sqrt(max(0.0, (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = ((tp * tn - fp * fn) / mcc_den) if mcc_den > 0.0 else 0.0
    return {"sens": sens, "spec": spec, "bal_acc": bal_acc, "f1": f1, "mcc": mcc}


def _weighted_ece(p: np.ndarray, y: np.ndarray, w: np.ndarray, n_bins: int = 10) -> float:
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
        mask = (p_clip >= lo) & (p_clip <= hi if b_i == n_bins - 1 else p_clip < hi)
        wb = float(np.sum(wn[mask]))
        if wb > 0.0:
            conf = float(np.sum(wn[mask] * p_clip[mask])) / wb
            acc = float(np.sum(wn[mask] * y_f[mask])) / wb
            ece += wb * abs(acc - conf)
    return float(ece)


def collapse_predictions_to_lesion_level(df_in: pd.DataFrame) -> pd.DataFrame:
    """Resolve technical library replicates within `lesion_uid` BEFORE computing lesion-level metrics (`P1-09`).

    Per Master Spec §1.3 item 6 & Part 05 §3:
    - Filters to non-abstained rows (`~is_abstained` if column present).
    - Groups replicate physical capture libraries strictly within each unique lesion stratum
      `(protocol?, cohort_id, donor_uid, tissue_type, organ_code?, lesion_uid, lineage, model_name?, representation?)`.
    - Averages `s_bar` (and `p_T` / `tau_raw_0` / `tau_raw_sens75`) across technical libraries of that lesion,
      recomputes lesion binary calls `y_hat_0 = int(s_bar >= tau_raw_0)` and `y_hat_sens75 = int(s_bar >= tau_raw_sens75)`,
      and assigns canonical lesion `bag_key` so `compute_lesion_weights` weights distinct lesions equally (`1 row == 1 lesion`).
    """
    if len(df_in) == 0:
        return df_in.copy()

    df = df_in[~df_in["is_abstained"].astype(bool)].copy() if "is_abstained" in df_in.columns else df_in.copy()
    if len(df) == 0:
        return df

    if "organ_code" in df.columns:
        oc = df["organ_code"].fillna("").astype(str).str.strip()
        df["organ_code"] = np.where(oc == "", df["tissue_type"].astype(str), oc)

    key_cols = [
        c
        for c in (
            "protocol",
            "cohort_id",
            "donor_uid",
            "tissue_type",
            "organ_code",
            "lesion_uid",
            "lineage",
            "model_name",
            "representation",
        )
        if c in df.columns
    ]
    if not key_cols:
        return df.reset_index(drop=True)

    has_tau0 = "tau_raw_0" in df.columns
    has_tau75 = "tau_raw_sens75" in df.columns
    has_yh75 = "y_hat_sens75" in df.columns
    has_pt = "p_T" in df.columns
    has_inf_ms = "inference_ms" in df.columns

    rows: List[Dict[str, Any]] = []
    for g_vals, grp in df.groupby(key_cols, sort=True, dropna=False):
        k_tup = g_vals if isinstance(g_vals, tuple) else (g_vals,)
        rec: Dict[str, Any] = {col: val for col, val in zip(key_cols, k_tup)}
        s_val = float(pd.to_numeric(grp["s_bar"], errors="coerce").mean())
        rec["s_bar"] = s_val
        if has_pt:
            rec["p_T"] = float(pd.to_numeric(grp["p_T"], errors="coerce").mean())
        tau0_val = float(pd.to_numeric(grp["tau_raw_0"], errors="coerce").mean()) if has_tau0 else 0.0
        if not math.isfinite(tau0_val):
            tau0_val = 0.0
        rec["tau_raw_0"] = tau0_val
        rec["y_hat_0"] = int(s_val >= tau0_val)

        if has_tau75:
            t75_arr = pd.to_numeric(grp["tau_raw_sens75"], errors="coerce").to_numpy(dtype=np.float64)
            if t75_arr.size > 0 and np.all(np.isfinite(t75_arr)):
                t75_val = float(np.mean(t75_arr))
                rec["tau_raw_sens75"] = t75_val
                rec["y_hat_sens75"] = int(s_val >= t75_val)
            else:
                rec["tau_raw_sens75"] = float("nan")
                rec["y_hat_sens75"] = float("nan")
        elif has_yh75:
            yh75_arr = pd.to_numeric(grp["y_hat_sens75"], errors="coerce").to_numpy(dtype=np.float64)
            if yh75_arr.size > 0 and np.all(np.isfinite(yh75_arr)):
                rec["y_hat_sens75"] = int(float(np.mean(yh75_arr)) >= 0.5)
            else:
                rec["y_hat_sens75"] = float("nan")

        if has_inf_ms:
            rec["inference_ms"] = float(pd.to_numeric(grp["inference_ms"], errors="coerce").mean())

        c_str = str(rec.get("cohort_id", ""))
        d_str = str(rec.get("donor_uid", ""))
        t_str = str(rec.get("tissue_type", ""))
        les_str = str(rec.get("lesion_uid", ""))
        lin_str = str(rec.get("lineage", ""))
        rec["bag_key"] = f"{c_str}::{d_str}::{t_str}::{les_str}::{lin_str}"
        if "library_uid" in grp.columns:
            uniq_libs = sorted(set(grp["library_uid"].astype(str).tolist()))
            rec["library_uid"] = uniq_libs[0] if len(uniq_libs) == 1 else "+".join(uniq_libs)
        else:
            rec["library_uid"] = f"LESION::{les_str}"
        rec["n_replicate_libraries"] = int(len(grp))
        rec["is_abstained"] = False
        if "is_m2_eligible" in grp.columns:
            rec["is_m2_eligible"] = True
        rows.append(rec)

    return pd.DataFrame(rows)


def _fit_calibration_slope_intercept(p: np.ndarray, y: np.ndarray, w: np.ndarray) -> Tuple[float, float]:
    p_clip = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    logits = np.log(p_clip / (1.0 - p_clip))
    y_f = np.asarray(y, dtype=np.float64)
    w_f = np.asarray(w, dtype=np.float64)
    w_sum = float(np.sum(w_f))
    if w_sum <= 0.0:
        return float("nan"), float("nan")
    w_n = w_f / w_sum
    pos_mask = w_n > 1e-18
    if len(np.unique(y_f[pos_mask])) < 2:
        return float("nan"), float("nan")
    mean_l = float(np.sum(w_n * logits))
    var_l = float(np.sum(w_n * ((logits - mean_l) ** 2)))
    if var_l <= 1e-16:
        return float("nan"), float("nan")

    def _obj(params: np.ndarray) -> Tuple[float, np.ndarray]:
        a, c = float(params[0]), float(params[1])
        z = a * logits + c
        loss = float(np.sum(w_n * (np.logaddexp(0.0, z) - y_f * z)) + 1e-5 * ((a - 1.0) ** 2 + c ** 2))
        q = 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))
        diff = w_n * (q - y_f)
        return loss, np.asarray(
            [float(np.sum(diff * logits) + 2e-5 * (a - 1.0)), float(np.sum(diff) + 2e-5 * c)],
            dtype=np.float64,
        )

    res = minimize(
        _obj,
        x0=np.asarray([1.0, 0.0], dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        bounds=[(-20.0, 20.0), (-20.0, 20.0)],
        options={"ftol": 1e-13, "gtol": 1e-10, "maxiter": 500},
    )
    return float(res.x[0]), float(res.x[1])


def _batch_fit_calibration_slope_intercept(
    w_mat: np.ndarray,
    logits: np.ndarray,
    y_f: np.ndarray,
    p_f: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized bounded Newton solver matching `_fit_calibration_slope_intercept` (`P1-11`).

    Uses the exact same bounded strictly convex objective on `[-20, 20]^2`, verifies KKT projected
    gradient optimality `< 1e-9`, and refits any unconverged or active-boundary draw directly with
    `_fit_calibration_slope_intercept` so point and bootstrap solvers agree to `< 1e-6`.
    """
    k_draws = w_mat.shape[0]
    if k_draws == 0:
        return np.full(0, np.nan, dtype=np.float64), np.full(0, np.nan, dtype=np.float64)

    mean_l = w_mat @ logits
    var_l = (w_mat @ (logits * logits)) - mean_l * mean_l
    w_pos = w_mat @ (y_f >= 0.5).astype(np.float64)
    w_neg = w_mat @ (y_f < 0.5).astype(np.float64)
    valid = (var_l > 1e-16) & (w_pos > 1e-15) & (w_neg > 1e-15)

    a_out = np.full(k_draws, np.nan, dtype=np.float64)
    c_out = np.full(k_draws, np.nan, dtype=np.float64)
    if not np.any(valid):
        return a_out, c_out

    wv = w_mat[valid]  # (Kv, J)
    kv = wv.shape[0]
    a = np.ones(kv, dtype=np.float64)
    c = np.zeros(kv, dtype=np.float64)
    reg = 2e-5
    l2 = logits * logits

    def _loss_batch(av: np.ndarray, cv: np.ndarray) -> np.ndarray:
        zv = av[:, None] * logits[None, :] + cv[:, None]
        return np.sum(wv * (np.logaddexp(0.0, zv) - y_f[None, :] * zv), axis=1) + 1e-5 * (
            (av - 1.0) ** 2 + cv ** 2
        )

    cur_loss = _loss_batch(a, c)
    for _ in range(60):
        z = a[:, None] * logits[None, :] + c[:, None]
        q = 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))
        diff = wv * (q - y_f[None, :])
        ga = np.sum(diff * logits[None, :], axis=1) + reg * (a - 1.0)
        gc = np.sum(diff, axis=1) + reg * c

        proj_ga = np.where((a <= -20.0 + 1e-12) & (ga > 0.0), 0.0, np.where((a >= 20.0 - 1e-12) & (ga < 0.0), 0.0, ga))
        proj_gc = np.where((c <= -20.0 + 1e-12) & (gc > 0.0), 0.0, np.where((c >= 20.0 - 1e-12) & (gc < 0.0), 0.0, gc))
        if bool(np.all((np.abs(proj_ga) < 1e-9) & (np.abs(proj_gc) < 1e-9))):
            break

        wq = wv * q * (1.0 - q)
        haa = np.sum(wq * l2[None, :], axis=1) + reg
        hac = np.sum(wq * logits[None, :], axis=1)
        hcc = np.sum(wq, axis=1) + reg
        det = np.maximum(haa * hcc - hac * hac, 1e-24)

        da = (hcc * ga - hac * gc) / det
        dc = (-hac * ga + haa * gc) / det

        accepted = np.zeros(kv, dtype=bool)
        for alpha in (1.0, 0.5, 0.25, 0.125, 0.0625):
            cand_a = np.clip(a - alpha * da, -20.0, 20.0)
            cand_c = np.clip(c - alpha * dc, -20.0, 20.0)
            cand_loss = _loss_batch(cand_a, cand_c)
            improve = (~accepted) & (cand_loss <= cur_loss + 1e-15)
            if np.any(improve):
                a = np.where(improve, cand_a, a)
                c = np.where(improve, cand_c, c)
                cur_loss = np.where(improve, cand_loss, cur_loss)
                accepted |= improve
            if bool(np.all(accepted)):
                break

    # Final KKT optimality verification; refit any unconverged or boundary draw with exact point solver!
    z_fin = a[:, None] * logits[None, :] + c[:, None]
    q_fin = 1.0 / (1.0 + np.exp(-np.clip(z_fin, -60.0, 60.0)))
    diff_fin = wv * (q_fin - y_f[None, :])
    ga_f = np.sum(diff_fin * logits[None, :], axis=1) + reg * (a - 1.0)
    gc_f = np.sum(diff_fin, axis=1) + reg * c
    pga_f = np.where((a <= -20.0 + 1e-9) & (ga_f > 0.0), 0.0, np.where((a >= 20.0 - 1e-9) & (ga_f < 0.0), 0.0, ga_f))
    pgc_f = np.where((c <= -20.0 + 1e-9) & (gc_f > 0.0), 0.0, np.where((c >= 20.0 - 1e-9) & (gc_f < 0.0), 0.0, gc_f))
    at_bound = (np.abs(a) >= 20.0 - 1e-6) | (np.abs(c) >= 20.0 - 1e-6)
    need_refit = np.flatnonzero((np.abs(pga_f) >= 1e-8) | (np.abs(pgc_f) >= 1e-8) | at_bound)
    if need_refit.size > 0:
        p_ref = p_f if p_f is not None else (1.0 / (1.0 + np.exp(-logits)))
        for idx_r in need_refit:
            ar, cr = _fit_calibration_slope_intercept(p_ref, y_f, wv[int(idx_r)])
            a[int(idx_r)] = ar
            c[int(idx_r)] = cr

    a_out[valid] = a
    c_out[valid] = c
    return a_out, c_out


def _empty_weighted_boot_cis() -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k in WEIGHTED_BOOT_METRIC_KEYS:
        out[f"{k}_ci_lo"] = float("nan")
        out[f"{k}_ci_hi"] = float("nan")
    return out


def _prepare_tumor_boot_arrays(tum_df: pd.DataFrame, donors_universe: Sequence[str]) -> Optional[Dict[str, Any]]:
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
    p_clip_logit = np.clip(p_f, 1e-6, 1.0 - 1e-6)
    logits = np.log(p_clip_logit / (1.0 - p_clip_logit))

    yh0 = tum_df["y_hat_0"].astype(np.int64).to_numpy()
    has_s75 = _has_valid_sens75(tum_df)
    if has_s75:
        if "tau_raw_sens75" in tum_df.columns:
            tau75_arr = pd.to_numeric(tum_df["tau_raw_sens75"], errors="coerce").to_numpy(dtype=np.float64)
            yh75 = (s_f >= tau75_arr).astype(np.int64)
        else:
            yh75 = pd.to_numeric(tum_df["y_hat_sens75"], errors="coerce").to_numpy(dtype=np.int64)
    else:
        yh75 = np.zeros_like(yh0)

    d_idx = np.asarray([u_map[str(d)] for d in tum_df["donor_uid"].astype(str)], dtype=np.int64)

    d2w = np.zeros((n_u, len(y_f)), dtype=np.float64)
    for j in range(len(y_f)):
        d2w[d_idx[j], j] = w_norm[j]

    uniq_desc = np.unique(s_f)[::-1]
    n_k = len(uniq_desc)
    s2k = {float(v): k for k, v in enumerate(uniq_desc)}
    m_pos = np.zeros((len(y_f), n_k), dtype=np.float64)
    m_neg = np.zeros((len(y_f), n_k), dtype=np.float64)
    for j in range(len(y_f)):
        k = s2k[float(s_f[j])]
        if y_f[j] >= 0.5:
            m_pos[j, k] = 1.0
        else:
            m_neg[j, k] = 1.0

    edges = np.linspace(0.0, 1.0, 11)
    bin_p = np.zeros((len(y_f), 10), dtype=np.float64)
    bin_y = np.zeros((len(y_f), 10), dtype=np.float64)
    for bi in range(10):
        lo, hi = edges[bi], edges[bi + 1]
        mask = (p_f >= lo) & (p_f <= hi if bi == 9 else p_f < hi)
        bin_p[mask, bi] = p_f[mask]
        bin_y[mask, bi] = y_f[mask]

    def _conf(yh: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return (
            d2w @ ((y_f == 1.0) & (yh == 1)).astype(np.float64),
            d2w @ ((y_f == 1.0) & (yh == 0)).astype(np.float64),
            d2w @ ((y_f == 0.0) & (yh == 0)).astype(np.float64),
            d2w @ ((y_f == 0.0) & (yh == 1)).astype(np.float64),
        )

    return {
        "has_sens75": bool(has_s75),
        "d2w": d2w,
        "logits": logits,
        "p_f": p_f,
        "y_f": y_f,
        "d_mass": d2w.sum(axis=1),
        "d_brier": d2w @ ((p_f - y_f) ** 2),
        "d_pos_wt": d2w @ y_f,
        "d_pos_k": d2w @ m_pos,
        "d_neg_k": d2w @ m_neg,
        "d_bin_p": d2w @ bin_p,
        "d_bin_y": d2w @ bin_y,
        "conf0": _conf(yh0),
        "conf75": _conf(yh75) if has_s75 else None,
    }


def _eval_chunk_tumor(counts: np.ndarray, prep: Mapping[str, Any]) -> Dict[str, np.ndarray]:
    bsz = counts.shape[0]
    out = {k: np.full(bsz, np.nan, dtype=np.float64) for k in WEIGHTED_BOOT_METRIC_KEYS}
    mass = counts @ prep["d_mass"]
    ok_mass = mass > 1e-15
    if not np.any(ok_mass):
        return out
    inv_m = np.where(ok_mass, 1.0 / np.maximum(mass, 1e-30), 0.0)

    out["weighted_brier"][ok_mass] = ((counts @ prep["d_brier"]) * inv_m)[ok_mass]
    out["weighted_pos_rate"][ok_mass] = ((counts @ prep["d_pos_wt"]) * inv_m)[ok_mass]
    bp = (counts @ prep["d_bin_p"]) * inv_m[:, None]
    by = (counts @ prep["d_bin_y"]) * inv_m[:, None]
    out["weighted_ece"][ok_mass] = np.sum(np.abs(by - bp), axis=1)[ok_mass]

    pos_k = (counts @ prep["d_pos_k"]) * inv_m[:, None]
    neg_k = (counts @ prep["d_neg_k"]) * inv_m[:, None]
    tot_pos = np.sum(pos_k, axis=1)
    tot_neg = np.sum(neg_k, axis=1)

    # Weighted step AP is defined whenever tot_pos > 0 (including all-LM strata where AP == 1.0!)
    has_pos_ap = ok_mass & (tot_pos > 1e-15)
    if np.any(has_pos_ap):
        pk_p = pos_k[has_pos_ap]
        nk_p = neg_k[has_pos_ap]
        tp_p = tot_pos[has_pos_ap]
        cum_pos = np.cumsum(pk_p, axis=1)
        cum_tot = cum_pos + np.cumsum(nk_p, axis=1)
        prec = np.divide(cum_pos, cum_tot, out=np.zeros_like(cum_pos), where=cum_tot > 0.0)
        out["weighted_ap"][has_pos_ap] = np.clip(np.sum(pk_p * prec, axis=1) / tp_p, 0.0, 1.0)

    dual = ok_mass & (tot_pos > 1e-15) & (tot_neg > 1e-15)
    if np.any(dual):
        pk = pos_k[dual]
        nk = neg_k[dual]
        tp_t = tot_pos[dual]
        tn_t = tot_neg[dual]
        cum_neg = np.cumsum(nk, axis=1)
        concordant = np.sum(pk * ((tn_t[:, None] - cum_neg) + 0.5 * nk), axis=1)
        out["weighted_auroc"][dual] = np.clip(concordant / (tp_t * tn_t), 0.0, 1.0)

        w_dual = (counts[dual] @ prep["d2w"]) * inv_m[dual, None]
        sl_b, ic_b = _batch_fit_calibration_slope_intercept(w_dual, prep["logits"], prep["y_f"], prep.get("p_f"))
        out["cal_slope"][dual] = sl_b
        out["cal_intercept"][dual] = ic_b

    wp_specs = [("at_0", "conf0")]
    if prep.get("has_sens75") and prep.get("conf75") is not None:
        wp_specs.append(("at_sens75", "conf75"))

    for suffix, key_c in wp_specs:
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


def donor_cluster_bootstrap_weighted_cis(
    tum_df: pd.DataFrame,
    *,
    n_boot: int = 10000,
    stratify_by_source: bool = False,
    seed_tokens: Tuple[object, ...] = (),
) -> Dict[str, float]:
    """Deterministic `B=10,000` whole-donor cluster bootstrap 95% CIs via `make_numpy_rng('cluster_boot', ...)`."""
    out = _empty_weighted_boot_cis()
    if int(n_boot) <= 0 or len(tum_df) == 0:
        return out
    tum_les_df = collapse_predictions_to_lesion_level(tum_df)
    if len(tum_les_df) == 0:
        return out
    donor_cohort = (
        tum_les_df[["donor_uid", "cohort_id"]].drop_duplicates(subset=["donor_uid"]).sort_values(["cohort_id", "donor_uid"])
    )
    donors = donor_cohort["donor_uid"].astype(str).tolist()
    n_d = len(donors)
    if n_d < 2:
        return out
    prep = _prepare_tumor_boot_arrays(tum_les_df, donors)
    if prep is None:
        return out

    u_map = {d: i for i, d in enumerate(donors)}
    if stratify_by_source:
        strata_list = [
            np.asarray([u_map[str(d)] for d in grp["donor_uid"]], dtype=np.int64)
            for _cid, grp in donor_cohort.groupby("cohort_id", sort=True)
        ]
    else:
        strata_list = [np.arange(n_d, dtype=np.int64)]

    rng = make_numpy_rng("cluster_boot", *seed_tokens)
    accum: Dict[str, List[np.ndarray]] = {k: [] for k in WEIGHTED_BOOT_METRIC_KEYS}
    chunk_sz = 2000
    done = 0
    while done < int(n_boot):
        cur = min(chunk_sz, int(n_boot) - done)
        done += cur
        counts = np.zeros((cur, n_d), dtype=np.float64)
        for s_idx in strata_list:
            n_s = int(s_idx.size)
            if n_s == 0:
                continue
            local_draws = rng.integers(0, n_s, size=(cur, n_s))
            local_ar = np.arange(n_s, dtype=np.int64)
            counts[:, s_idx] += (local_draws[:, :, None] == local_ar[None, None, :]).sum(axis=1).astype(np.float64)
        chunk_vals = _eval_chunk_tumor(counts, prep)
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
    pos_75: Optional[np.ndarray],
    *,
    n_boot: int = 10000,
    seed_tokens: Tuple[object, ...] = (),
) -> Dict[str, float]:
    res = {
        "norm_donor_organ_pos_rate_at_0_ci_lo": float("nan"),
        "norm_donor_organ_pos_rate_at_0_ci_hi": float("nan"),
        "norm_donor_organ_pos_rate_at_sens75_ci_lo": float("nan"),
        "norm_donor_organ_pos_rate_at_sens75_ci_hi": float("nan"),
    }
    if int(n_boot) <= 0 or len(do_donors) == 0:
        return res
    uniq_d = sorted(set(str(d) for d in do_donors))
    n_d = len(uniq_d)
    if n_d < 2:
        return res
    d_map = {d: i for i, d in enumerate(uniq_d)}
    d_n_org = np.zeros(n_d, dtype=np.float64)
    d_p0 = np.zeros(n_d, dtype=np.float64)
    d_p75 = np.zeros(n_d, dtype=np.float64)
    for idx_j, (d_str, v0) in enumerate(zip(do_donors, pos_0)):
        i = d_map[str(d_str)]
        d_n_org[i] += 1.0
        d_p0[i] += float(v0)
        if pos_75 is not None:
            d_p75[i] += float(pos_75[idx_j])

    rng = make_numpy_rng("cluster_boot", "norm_do", *seed_tokens)
    r0_list: List[np.ndarray] = []
    r75_list: List[np.ndarray] = []
    d_ar = np.arange(n_d, dtype=np.int64)
    chunk_sz = 2000
    done = 0
    while done < int(n_boot):
        cur = min(chunk_sz, int(n_boot) - done)
        done += cur
        draws = rng.integers(0, n_d, size=(cur, n_d))
        counts = (draws[:, :, None] == d_ar[None, None, :]).sum(axis=1).astype(np.float64)
        denom = counts @ d_n_org
        ok = denom > 0.0
        if np.any(ok):
            r0_list.append((counts[ok] @ d_p0) / denom[ok])
            if pos_75 is not None:
                r75_list.append((counts[ok] @ d_p75) / denom[ok])
    if r0_list:
        v0_all = np.concatenate(r0_list)
        res["norm_donor_organ_pos_rate_at_0_ci_lo"] = float(np.percentile(v0_all, 2.5))
        res["norm_donor_organ_pos_rate_at_0_ci_hi"] = float(np.percentile(v0_all, 97.5))
    if pos_75 is not None and r75_list:
        v75_all = np.concatenate(r75_list)
        res["norm_donor_organ_pos_rate_at_sens75_ci_lo"] = float(np.percentile(v75_all, 2.5))
        res["norm_donor_organ_pos_rate_at_sens75_ci_hi"] = float(np.percentile(v75_all, 97.5))
    return res


def compute_eight_dim_metrics(
    df_sub: pd.DataFrame,
    *,
    cohort_id: str = "",
    lineage: str = "",
    model_name: str = "",
    representation: str = "",
    train_seconds: float = float("nan"),
    trainable_params: int = 0,
    peak_cpu_rss_mb: float = float("nan"),
    peak_accel_vram_mb: Optional[float] = None,
    n_boot: int = 10000,
    stratify_by_source: bool = False,
    boot_seed_tokens: Tuple[object, ...] = (),
) -> Dict[str, Any]:
    """Compute all 8 V2.7 evaluation dimensions + cluster bootstrap & Clopper-Pearson 95% CIs."""
    n_m2_total = int(len(df_sub))
    n_elig = int(df_sub["is_m2_eligible"].astype(bool).sum()) if "is_m2_eligible" in df_sub.columns else n_m2_total
    pred_bags_df = df_sub[~df_sub["is_abstained"].astype(bool)].copy()
    n_pred = int(len(pred_bags_df))
    cov_end_to_end = float(n_pred) / float(n_m2_total) if n_m2_total > 0 else 0.0
    cov_given_elig = float(n_pred) / float(n_elig) if n_elig > 0 else 0.0
    mean_inf_ms_bags = (
        float(pred_bags_df["inference_ms"].mean())
        if ("inference_ms" in pred_bags_df.columns and len(pred_bags_df) > 0)
        else float("nan")
    )

    # Resolve replicate physical libraries within lesion_uid FIRST (`P1-09`: 1 row == 1 unique lesion!)
    pred_df = collapse_predictions_to_lesion_level(pred_bags_df)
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
    norm_df = pred_df[pred_df["tissue_type"].isin(["NC", "NL", "LV", "CL", "CA"])].copy()

    auroc = ap = wt_pos_rate = brier = ece = cal_slope = cal_intercept = float("nan")
    m0 = {k: float("nan") for k in ("sens", "spec", "bal_acc", "f1", "mcc")}
    m75 = {k: float("nan") for k in ("sens", "spec", "bal_acc", "f1", "mcc")}
    boot_cis = _empty_weighted_boot_cis()

    if len(tum_df) > 0:
        y = (tum_df["tissue_type"] == "LM").astype(np.int64).to_numpy()
        s = tum_df["s_bar"].to_numpy(dtype=np.float64)
        p = tum_df["p_T"].to_numpy(dtype=np.float64)
        w = tum_df["lesion_weight"].to_numpy(dtype=np.float64)
        yh0 = tum_df["y_hat_0"].astype(np.int64).to_numpy()
        has_tum_s75 = _has_valid_sens75(tum_df)

        w_sum = float(np.sum(w))
        if w_sum > 0.0:
            wn = w / w_sum
            wt_pos_rate = float(np.sum(wn * y))
            brier = float(np.sum(wn * ((p - y) ** 2)))
            ece = _weighted_ece(p, y, wn, n_bins=10)
            w_pos = float(np.sum(wn[y == 1]))
            if len(np.unique(y)) == 2:
                auroc = float(np.clip(roc_auc_score(y, s, sample_weight=wn), 0.0, 1.0))
                ap = float(np.clip(average_precision_score(y, s, sample_weight=wn), 0.0, 1.0))
                cal_slope, cal_intercept = _fit_calibration_slope_intercept(p, y, wn)
            elif w_pos > 1e-15:
                # All-positive evaluable stratum (e.g. LM-only after PT abstention): step AP == 1.0!
                ap = 1.0
            m0 = _weighted_binary_metrics(y, yh0, wn)
            if has_tum_s75:
                if "tau_raw_sens75" in tum_df.columns:
                    t75 = pd.to_numeric(tum_df["tau_raw_sens75"], errors="coerce").to_numpy(dtype=np.float64)
                    yh75 = (s >= t75).astype(np.int64)
                else:
                    yh75 = pd.to_numeric(tum_df["y_hat_sens75"], errors="coerce").to_numpy(dtype=np.int64)
                m75 = _weighted_binary_metrics(y, yh75, wn)
            boot_cis = donor_cluster_bootstrap_weighted_cis(
                tum_df,
                n_boot=n_boot,
                stratify_by_source=stratify_by_source,
                seed_tokens=(cohort_id, lineage, model_name, representation, *boot_seed_tokens),
            )

    # Dimension 3: Task B patient-level paired LM - PT (resolving replicate libraries within lesion_uid first!)
    dt_mean: Dict[Tuple[str, str], float] = {}
    if len(pred_df) > 0:
        les_means = pred_df.groupby(["donor_uid", "tissue_type", "lesion_uid"], sort=True)["s_bar"].mean().reset_index()
        for (d, t), grp in les_means.groupby(["donor_uid", "tissue_type"], sort=True):
            dt_mean[(str(d), str(t))] = float(grp["s_bar"].mean())

    donors_all = sorted(pred_df["donor_uid"].astype(str).unique().tolist())
    wins = ties = losses = 0
    dt_vals: List[float] = []
    q_dt: List[float] = []
    q_dn: List[float] = []
    for d in donors_all:
        has_pt, has_lm = (d, "PT") in dt_mean, (d, "LM") in dt_mean
        has_nc, has_nl = (d, "NC") in dt_mean, (d, "NL") in dt_mean
        if has_pt and has_lm:
            dt_i = dt_mean[(d, "LM")] - dt_mean[(d, "PT")]
            dt_vals.append(dt_i)
            if abs(dt_i) < 1e-12:
                ties += 1
            elif dt_i > 0.0:
                wins += 1
            else:
                losses += 1
        if has_pt and has_lm and has_nc and has_nl:
            q_dt.append(dt_mean[(d, "LM")] - dt_mean[(d, "PT")])
            q_dn.append(dt_mean[(d, "NL")] - dt_mean[(d, "NC")])

    n_pair = wins + ties + losses
    m_nontie = wins + losses
    half_win = float(wins + 0.5 * ties) / float(n_pair) if n_pair > 0 else float("nan")
    nontie_conc = float(wins) / float(m_nontie) if m_nontie > 0 else float("nan")
    pair_cp_lo, pair_cp_hi, pair_cp_ub = clopper_pearson_ci(wins, m_nontie)
    pair_mean_dt = float(np.mean(dt_vals)) if dt_vals else float("nan")

    # Dimension 6: Normal specificity & background ratios (NEVER substitute 0.0 when tau_raw_sens75 is absent!)
    norm_les_0 = norm_les_75 = norm_do_0 = norm_do_75 = float("nan")
    norm_do_cnt_0 = norm_do_cnt_75 = n_norm_do = n_norm_donors = 0
    norm_do_0_lo = norm_do_0_hi = norm_do_75_lo = norm_do_75_hi = float("nan")
    norm_d_cnt_0 = norm_d_cnt_75 = 0
    norm_d_rate_0 = norm_d_rate_75 = float("nan")
    norm_d_0_lo = norm_d_0_hi = norm_d_0_ub = float("nan")
    norm_d_75_lo = norm_d_75_hi = norm_d_75_ub = float("nan")
    norm_auroc = float("nan")

    if len(norm_df) > 0:
        has_norm_tau75 = "tau_raw_sens75" in norm_df.columns and bool(
            np.all(np.isfinite(pd.to_numeric(norm_df["tau_raw_sens75"], errors="coerce").to_numpy(dtype=np.float64)))
        )
        has_norm_yh75 = "y_hat_sens75" in norm_df.columns and bool(
            np.all(np.isfinite(pd.to_numeric(norm_df["y_hat_sens75"], errors="coerce").to_numpy(dtype=np.float64)))
        )

        norm_les_0 = float(norm_df["y_hat_0"].astype(np.float64).mean())
        if has_norm_tau75:
            norm_les_75 = float(
                (
                    norm_df["s_bar"].to_numpy(dtype=np.float64)
                    >= pd.to_numeric(norm_df["tau_raw_sens75"], errors="coerce").to_numpy(dtype=np.float64)
                ).mean()
            )
        elif has_norm_yh75:
            norm_les_75 = float(pd.to_numeric(norm_df["y_hat_sens75"], errors="coerce").mean())

        organ_col = "organ_code" if "organ_code" in norm_df.columns else "tissue_type"
        norm_les_grp = norm_df.groupby(["donor_uid", organ_col, "lesion_uid"], sort=True)
        agg_cols = ["s_bar"]
        if "tau_raw_0" in norm_df.columns:
            agg_cols.append("tau_raw_0")
        if has_norm_tau75:
            agg_cols.append("tau_raw_sens75")
        norm_les_df = norm_les_grp[agg_cols].mean().reset_index()

        do_grp = norm_les_df.groupby(["donor_uid", organ_col], sort=True)
        n_norm_do = int(do_grp.ngroups)
        do_keys = list(do_grp.groups.keys())
        do_donors = [str(k[0]) for k in do_keys]
        do_t = np.asarray([str(k[1]) for k in do_keys], dtype=object)
        do_s = do_grp["s_bar"].mean().to_numpy(dtype=np.float64)
        do_tau0 = (
            do_grp["tau_raw_0"].mean().to_numpy(dtype=np.float64)
            if "tau_raw_0" in norm_les_df.columns
            else np.zeros(n_norm_do, dtype=np.float64)
        )
        pos_0_v = (do_s >= do_tau0).astype(np.float64)
        norm_do_cnt_0 = int(np.sum(pos_0_v))
        norm_do_0 = float(norm_do_cnt_0) / float(n_norm_do)

        pos_75_v: Optional[np.ndarray] = None
        if has_norm_tau75:
            do_tau75 = do_grp["tau_raw_sens75"].mean().to_numpy(dtype=np.float64)
            pos_75_v = (do_s >= do_tau75).astype(np.float64)
            norm_do_cnt_75 = int(np.sum(pos_75_v))
            norm_do_75 = float(norm_do_cnt_75) / float(n_norm_do)

        if len(set(do_donors)) == n_norm_do:
            norm_do_0_lo, norm_do_0_hi, _ = clopper_pearson_ci(norm_do_cnt_0, n_norm_do)
            if pos_75_v is not None:
                norm_do_75_lo, norm_do_75_hi, _ = clopper_pearson_ci(norm_do_cnt_75, n_norm_do)
        else:
            nboot_do = _donor_cluster_bootstrap_normal_organ_cis(
                do_donors,
                pos_0_v,
                pos_75_v,
                n_boot=n_boot,
                seed_tokens=(cohort_id, lineage, model_name, representation, *boot_seed_tokens),
            )
            norm_do_0_lo = nboot_do["norm_donor_organ_pos_rate_at_0_ci_lo"]
            norm_do_0_hi = nboot_do["norm_donor_organ_pos_rate_at_0_ci_hi"]
            norm_do_75_lo = nboot_do["norm_donor_organ_pos_rate_at_sens75_ci_lo"]
            norm_do_75_hi = nboot_do["norm_donor_organ_pos_rate_at_sens75_ci_hi"]

        d_any_0: Dict[str, int] = {}
        for d_str, v0 in zip(do_donors, pos_0_v):
            d_any_0[d_str] = max(d_any_0.get(d_str, 0), int(v0 >= 0.5))
        n_norm_donors = len(d_any_0)
        norm_d_cnt_0 = int(sum(d_any_0.values()))
        norm_d_rate_0 = float(norm_d_cnt_0) / float(n_norm_donors)
        norm_d_0_lo, norm_d_0_hi, norm_d_0_ub = clopper_pearson_ci(norm_d_cnt_0, n_norm_donors)

        if pos_75_v is not None:
            d_any_75: Dict[str, int] = {}
            for d_str, v75 in zip(do_donors, pos_75_v):
                d_any_75[d_str] = max(d_any_75.get(d_str, 0), int(v75 >= 0.5))
            norm_d_cnt_75 = int(sum(d_any_75.values()))
            norm_d_rate_75 = float(norm_d_cnt_75) / float(n_norm_donors)
            norm_d_75_lo, norm_d_75_hi, norm_d_75_ub = clopper_pearson_ci(norm_d_cnt_75, n_norm_donors)

        nl_nc_mask = np.isin(do_t, ["NC", "NL"])
        if int(np.sum(nl_nc_mask)) >= 2:
            y_n = (do_t[nl_nc_mask] == "NL").astype(np.int64)
            if len(np.unique(y_n)) == 2:
                norm_auroc = float(np.clip(roc_auc_score(y_n, do_s[nl_nc_mask]), 0.0, 1.0))
        else:
            lv_cl_mask = np.isin(do_t, ["CL", "LV"])
            if int(np.sum(lv_cl_mask)) >= 2:
                y_n = (do_t[lv_cl_mask] == "LV").astype(np.int64)
                if len(np.unique(y_n)) == 2:
                    norm_auroc = float(np.clip(roc_auc_score(y_n, do_s[lv_cl_mask]), 0.0, 1.0))

    n_q = len(q_dt)
    sum_dt = float(np.sum(q_dt)) if n_q > 0 else float("nan")
    sum_dn = float(np.sum(q_dn)) if n_q > 0 else float("nan")
    sum_abs_dn = float(np.sum(np.abs(q_dn))) if n_q > 0 else float("nan")
    q_signed_ratio = (sum_dn / sum_dt) if (n_q > 0 and abs(sum_dt) > 1e-12) else float("nan")
    q_abs_ratio = (sum_abs_dn / abs(sum_dt)) if (n_q > 0 and abs(sum_dt) > 1e-12) else float("nan")
    mean_inf_ms = mean_inf_ms_bags

    row: Dict[str, Any] = {
        "cohort_id": cohort_id,
        "lineage": lineage,
        "model_name": model_name,
        "representation": representation,
        # Dim 8: Coverage
        "n_bags_m2_total": n_m2_total,
        "n_bags_eligible": n_elig,
        "n_bags_predicted": n_pred,
        "coverage_end_to_end": cov_end_to_end,
        "coverage_given_eligible": cov_given_elig,
        # Dim 1-2: AUROC & AP + weighted pos rate
        "weighted_auroc": auroc,
        "weighted_ap": ap,
        "weighted_pos_rate": wt_pos_rate,
        # Dim 3: Task B paired
        "task_b_n_pair": n_pair,
        "task_b_wins": wins,
        "task_b_ties": ties,
        "task_b_losses": losses,
        "task_b_m_nontie": m_nontie,
        "task_b_half_win_concordance": half_win,
        "task_b_nontie_concordance": nontie_conc,
        "task_b_nontie_cp_ci_lo": pair_cp_lo,
        "task_b_nontie_cp_ci_hi": pair_cp_hi,
        "task_b_nontie_cp_1s_ub": pair_cp_ub,
        "pair_mean_D_T": pair_mean_dt,
        # Dim 4: Binary @0 & @sens75
        "weighted_sens_at_0": m0["sens"],
        "weighted_spec_at_0": m0["spec"],
        "weighted_bal_acc_at_0": m0["bal_acc"],
        "weighted_f1_at_0": m0["f1"],
        "weighted_mcc_at_0": m0["mcc"],
        "weighted_sens_at_sens75": m75["sens"],
        "weighted_spec_at_sens75": m75["spec"],
        "weighted_bal_acc_at_sens75": m75["bal_acc"],
        "weighted_f1_at_sens75": m75["f1"],
        "weighted_mcc_at_sens75": m75["mcc"],
        # Dim 5: Calibration
        "weighted_brier": brier,
        "weighted_ece": ece,
        "cal_slope": cal_slope,
        "cal_intercept": cal_intercept,
        # Dim 6: Normal specificity & quartet background
        "n_norm_lesions": int(len(norm_df)),
        "n_norm_donor_organs": n_norm_do,
        "n_norm_donors": n_norm_donors,
        "norm_lesion_pos_rate_at_0": norm_les_0,
        "norm_lesion_pos_rate_at_sens75": norm_les_75,
        "norm_donor_organ_pos_cnt_at_0": norm_do_cnt_0,
        "norm_donor_organ_pos_rate_at_0": norm_do_0,
        "norm_donor_organ_pos_rate_at_0_ci_lo": norm_do_0_lo,
        "norm_donor_organ_pos_rate_at_0_ci_hi": norm_do_0_hi,
        "norm_donor_organ_pos_cnt_at_sens75": norm_do_cnt_75,
        "norm_donor_organ_pos_rate_at_sens75": norm_do_75,
        "norm_donor_organ_pos_rate_at_sens75_ci_lo": norm_do_75_lo,
        "norm_donor_organ_pos_rate_at_sens75_ci_hi": norm_do_75_hi,
        "norm_donor_any_pos_cnt_at_0": norm_d_cnt_0,
        "norm_donor_any_pos_rate_at_0": norm_d_rate_0,
        "norm_donor_any_pos_rate_at_0_cp_lo": norm_d_0_lo,
        "norm_donor_any_pos_rate_at_0_cp_hi": norm_d_0_hi,
        "norm_donor_any_pos_rate_at_0_cp_1s_ub": norm_d_0_ub,
        "norm_donor_any_pos_cnt_at_sens75": norm_d_cnt_75,
        "norm_donor_any_pos_rate_at_sens75": norm_d_rate_75,
        "norm_donor_any_pos_rate_at_sens75_cp_lo": norm_d_75_lo,
        "norm_donor_any_pos_rate_at_sens75_cp_hi": norm_d_75_hi,
        "norm_donor_any_pos_rate_at_sens75_cp_1s_ub": norm_d_75_ub,
        "norm_auroc": norm_auroc,
        "n_quartet": n_q,
        "quartet_signed_bg_ratio": q_signed_ratio,
        "quartet_abs_bg_ratio": q_abs_ratio,
        # Dim 7: Efficiency
        "train_seconds": float(train_seconds),
        "inference_ms_per_sample": mean_inf_ms,
        "trainable_params": int(trainable_params),
        "peak_cpu_rss_mb": float(peak_cpu_rss_mb),
        "peak_accel_vram_mb": None if peak_accel_vram_mb is None else float(peak_accel_vram_mb),
    }
    row.update(boot_cis)
    return row


def _prepare_paired_and_normal_boot_arrays(
    sub_l: pd.DataFrame,
    donors_universe: Sequence[str],
) -> Dict[str, Any]:
    """Prepare per-donor paired `D_T` and normal-organ indicators aligned to `donors_universe`."""
    n_u = len(donors_universe)
    u_map = {str(d): i for i, d in enumerate(donors_universe)}
    pred = sub_l[~sub_l["is_abstained"].astype(bool)].copy()

    pair_mask = np.zeros(n_u, dtype=np.float64)
    pair_dt = np.zeros(n_u, dtype=np.float64)
    pair_hw = np.zeros(n_u, dtype=np.float64)
    pair_nt_mask = np.zeros(n_u, dtype=np.float64)
    pair_win = np.zeros(n_u, dtype=np.float64)

    if len(pred) > 0:
        les_m = pred.groupby(["donor_uid", "tissue_type", "lesion_uid"], sort=True)["s_bar"].mean().reset_index()
        dt_m = les_m.groupby(["donor_uid", "tissue_type"], sort=True)["s_bar"].mean().to_dict()
        for d_str, i_u in u_map.items():
            if (d_str, "PT") in dt_m and (d_str, "LM") in dt_m:
                v = float(dt_m[(d_str, "LM")] - dt_m[(d_str, "PT")])
                pair_mask[i_u] = 1.0
                pair_dt[i_u] = v
                if abs(v) < 1e-12:
                    pair_hw[i_u] = 0.5
                elif v > 0.0:
                    pair_hw[i_u] = 1.0
                    pair_nt_mask[i_u] = 1.0
                    pair_win[i_u] = 1.0
                else:
                    pair_nt_mask[i_u] = 1.0

    norm_df = pred[pred["tissue_type"].isin(["NC", "NL", "LV", "CL", "CA"])].copy()
    d_n_org = np.zeros(n_u, dtype=np.float64)
    d_n_don = np.zeros(n_u, dtype=np.float64)
    d_p0 = np.zeros(n_u, dtype=np.float64)
    d_any0 = np.zeros(n_u, dtype=np.float64)
    has_n75 = False
    d_p75 = np.zeros(n_u, dtype=np.float64)
    d_any75 = np.zeros(n_u, dtype=np.float64)

    if len(norm_df) > 0:
        has_n75 = "tau_raw_sens75" in norm_df.columns and bool(
            np.all(np.isfinite(pd.to_numeric(norm_df["tau_raw_sens75"], errors="coerce").to_numpy(dtype=np.float64)))
        )
        organ_col = "organ_code" if "organ_code" in norm_df.columns else "tissue_type"
        cols_a = ["s_bar"] + (["tau_raw_0"] if "tau_raw_0" in norm_df.columns else []) + (["tau_raw_sens75"] if has_n75 else [])
        n_les = norm_df.groupby(["donor_uid", organ_col, "lesion_uid"], sort=True)[cols_a].mean().reset_index()
        do_g = n_les.groupby(["donor_uid", organ_col], sort=True)
        for (d_raw, _org), g_df in do_g:
            i_u = u_map[str(d_raw)]
            s_v = float(g_df["s_bar"].mean())
            t0 = float(g_df["tau_raw_0"].mean()) if "tau_raw_0" in g_df.columns else 0.0
            v0 = 1.0 if s_v >= t0 else 0.0
            d_n_org[i_u] += 1.0
            d_n_don[i_u] = 1.0
            d_p0[i_u] += v0
            d_any0[i_u] = max(d_any0[i_u], v0)
            if has_n75:
                t75 = float(g_df["tau_raw_sens75"].mean())
                v75 = 1.0 if s_v >= t75 else 0.0
                d_p75[i_u] += v75
                d_any75[i_u] = max(d_any75[i_u], v75)

    return {
        "pair_mask": pair_mask,
        "pair_dt": pair_dt,
        "pair_hw": pair_hw,
        "pair_nt_mask": pair_nt_mask,
        "pair_win": pair_win,
        "d_n_org": d_n_org,
        "d_n_don": d_n_don,
        "d_p0": d_p0,
        "d_any0": d_any0,
        "has_n75": has_n75,
        "d_p75": d_p75,
        "d_any75": d_any75,
    }


def _eval_chunk_paired_and_normal(counts: np.ndarray, pn: Mapping[str, Any]) -> Dict[str, np.ndarray]:
    bsz = counts.shape[0]
    out = {k: np.full(bsz, np.nan, dtype=np.float64) for k in MACRO_EXTRA_SIMULTANEOUS_KEYS}

    n_p = counts @ pn["pair_mask"]
    ok_p = n_p > 0.0
    if np.any(ok_p):
        out["pair_mean_D_T"][ok_p] = (counts[ok_p] @ pn["pair_dt"]) / n_p[ok_p]
        out["task_b_half_win_concordance"][ok_p] = (counts[ok_p] @ pn["pair_hw"]) / n_p[ok_p]
    n_nt = counts @ pn["pair_nt_mask"]
    ok_nt = n_nt > 0.0
    if np.any(ok_nt):
        out["task_b_nontie_concordance"][ok_nt] = (counts[ok_nt] @ pn["pair_win"]) / n_nt[ok_nt]

    n_org = counts @ pn["d_n_org"]
    ok_org = n_org > 0.0
    if np.any(ok_org):
        out["norm_donor_organ_pos_rate_at_0"][ok_org] = (counts[ok_org] @ pn["d_p0"]) / n_org[ok_org]
        if pn["has_n75"]:
            out["norm_donor_organ_pos_rate_at_sens75"][ok_org] = (counts[ok_org] @ pn["d_p75"]) / n_org[ok_org]

    n_ndon = counts @ pn["d_n_don"]
    ok_ndon = n_ndon > 0.0
    if np.any(ok_ndon):
        out["norm_donor_any_pos_rate_at_0"][ok_ndon] = (counts[ok_ndon] @ pn["d_any0"]) / n_ndon[ok_ndon]
        if pn["has_n75"]:
            out["norm_donor_any_pos_rate_at_sens75"][ok_ndon] = (counts[ok_ndon] @ pn["d_any75"]) / n_ndon[ok_ndon]

    return out


def _simultaneous_macro_3lineage_bootstrap_cis(
    pred_grp: pd.DataFrame,
    *,
    n_boot: int = 10000,
    seed_tokens: Tuple[object, ...] = (),
) -> Dict[str, float]:
    """Simultaneous whole-donor 3-lineage macro bootstrap 95% CIs across tumor, paired & normal metrics.

    STRICT 3-LINEAGE CONTRACT:
    - Requires ALL 3 canonical lineages `{'T_NK', 'Myeloid', 'B_Plasma'}` to be present.
    - Resamples the union of unique donors across all 3 lineages simultaneously, and requires ALL 3
      lineages to be finite on a replicate (`n_val == 3`) before computing the 3-lineage mean!
    """
    all_keys = (*WEIGHTED_BOOT_METRIC_KEYS, *MACRO_EXTRA_SIMULTANEOUS_KEYS)
    out = {f"{k}_{b}": float("nan") for k in all_keys for b in ("ci_lo", "ci_hi")}
    if int(n_boot) <= 0 or len(pred_grp) == 0:
        return out

    lins_present = set(pred_grp["lineage"].astype(str).unique().tolist()) & set(CANONICAL_LINEAGES)
    if lins_present != set(CANONICAL_LINEAGES):
        return out

    donors_union = sorted(pred_grp["donor_uid"].astype(str).unique().tolist())
    n_d = len(donors_union)
    if n_d < 2:
        return out

    tum_preps: Dict[str, Optional[Dict[str, Any]]] = {}
    pn_preps: Dict[str, Dict[str, Any]] = {}
    for lin in CANONICAL_LINEAGES:
        sub_l = pred_grp[pred_grp["lineage"].astype(str) == lin]
        tum_l = collapse_predictions_to_lesion_level(
            sub_l[(~sub_l["is_abstained"].astype(bool)) & (sub_l["tissue_type"].isin(["PT", "LM"]))].copy()
        )
        tum_preps[lin] = _prepare_tumor_boot_arrays(tum_l, donors_union)
        pn_preps[lin] = _prepare_paired_and_normal_boot_arrays(sub_l, donors_union)

    rng = make_numpy_rng("cluster_boot", "macro3", *seed_tokens)
    accum: Dict[str, List[np.ndarray]] = {k: [] for k in all_keys}
    d_ar = np.arange(n_d, dtype=np.int64)
    chunk_sz = 2000
    done = 0
    while done < int(n_boot):
        cur = min(chunk_sz, int(n_boot) - done)
        done += cur
        draws = rng.integers(0, n_d, size=(cur, n_d))
        counts = (draws[:, :, None] == d_ar[None, None, :]).sum(axis=1).astype(np.float64)

        per_lin_vals: Dict[str, Dict[str, np.ndarray]] = {}
        for lin in CANONICAL_LINEAGES:
            tp_l = tum_preps[lin]
            t_ch = (
                _eval_chunk_tumor(counts, tp_l)
                if tp_l is not None
                else {k: np.full(cur, np.nan, dtype=np.float64) for k in WEIGHTED_BOOT_METRIC_KEYS}
            )
            pn_ch = _eval_chunk_paired_and_normal(counts, pn_preps[lin])
            per_lin_vals[lin] = {**t_ch, **pn_ch}

        for k in all_keys:
            stacked = np.vstack([per_lin_vals[lin][k] for lin in CANONICAL_LINEAGES])  # (3, cur)
            all3_valid = np.all(np.isfinite(stacked), axis=0)
            if np.any(all3_valid):
                accum[k].append(np.mean(stacked[:, all3_valid], axis=0))

    for k in all_keys:
        if accum[k]:
            all_v = np.concatenate(accum[k])
            out[f"{k}_ci_lo"] = float(np.percentile(all_v, 2.5))
            out[f"{k}_ci_hi"] = float(np.percentile(all_v, 97.5))
    return out


def compute_macro_average_3lineages(
    metrics_rows: Sequence[Mapping[str, Any]],
    *,
    group_cols: Sequence[str] = ("cohort_id", "model_name", "representation"),
    pred_df: Optional[pd.DataFrame] = None,
    n_boot: int = 10000,
) -> pd.DataFrame:
    """Compute equal-weight 3-lineage macro-averages across `T_NK`, `Myeloid`, `B_Plasma`.

    STRICT CONTRACT:
    - Requires ALL 3 canonical lineages (`n_lineages_included == 3`) for every macro estimand!
      If fewer than 3 lineages are present or finite for a metric, reports `NaN` (non-estimable)
      instead of emitting a 1- or 2-lineage average under `MACRO_AVG_3LINEAGES`.
    - Retains equal-weight 3-lineage averages for `coverage_end_to_end` and `coverage_given_eligible`.
    - Computes simultaneous whole-donor 3-lineage bootstrap CIs across tumor, paired, and normal metrics.
    """
    if not metrics_rows:
        return pd.DataFrame()
    df = pd.DataFrame(list(metrics_rows))
    df_3 = df[df["lineage"].isin(CANONICAL_LINEAGES)].copy()
    if len(df_3) == 0:
        return pd.DataFrame()

    numeric_cols = [
        c
        for c in (
            "weighted_auroc",
            "weighted_ap",
            "weighted_pos_rate",
            "task_b_half_win_concordance",
            "task_b_nontie_concordance",
            "pair_mean_D_T",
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
            "weighted_brier",
            "weighted_ece",
            "cal_slope",
            "cal_intercept",
            "norm_lesion_pos_rate_at_0",
            "norm_donor_organ_pos_rate_at_0",
            "norm_donor_any_pos_rate_at_0",
            "norm_lesion_pos_rate_at_sens75",
            "norm_donor_organ_pos_rate_at_sens75",
            "norm_donor_any_pos_rate_at_sens75",
            "norm_auroc",
            "quartet_signed_bg_ratio",
            "quartet_abs_bg_ratio",
            "coverage_end_to_end",
            "coverage_given_eligible",
            "inference_ms_per_sample",
        )
        if c in df_3.columns
    ]

    pred_groups: Dict[Tuple[Any, ...], pd.DataFrame] = {}
    if pred_df is not None and len(pred_df) > 0 and all(c in pred_df.columns for c in group_cols):
        for gkeys, pgrp in pred_df.groupby(list(group_cols), sort=True):
            kt = gkeys if isinstance(gkeys, tuple) else (gkeys,)
            pred_groups[kt] = pgrp

    out_rows: List[Dict[str, Any]] = []
    for keys, grp in df_3.groupby(list(group_cols), sort=True):
        key_tuple = keys if isinstance(keys, tuple) else (keys,)
        rec: Dict[str, Any] = {col: val for col, val in zip(group_cols, key_tuple)}
        n_lin = int(grp["lineage"].nunique())
        has_all_3 = set(grp["lineage"].astype(str).tolist()) == set(CANONICAL_LINEAGES) and len(grp) == 3
        rec["lineage"] = "MACRO_AVG_3LINEAGES"
        rec["n_lineages_included"] = n_lin
        rec["macro_estimable_all_3_lineages"] = bool(has_all_3)

        for col in numeric_cols:
            if not has_all_3:
                rec[col] = float("nan")
            else:
                vals = pd.to_numeric(grp[col], errors="coerce").to_numpy(dtype=np.float64)
                fin = vals[np.isfinite(vals)]
                rec[col] = float(np.mean(fin)) if fin.size == 3 else float("nan")

        if {"n_bags_predicted", "n_bags_m2_total", "n_bags_eligible"}.issubset(grp.columns):
            rec["pooled_bags_predicted"] = int(pd.to_numeric(grp["n_bags_predicted"], errors="coerce").fillna(0).sum())
            rec["pooled_bags_m2_total"] = int(pd.to_numeric(grp["n_bags_m2_total"], errors="coerce").fillna(0).sum())
            rec["pooled_bags_eligible"] = int(pd.to_numeric(grp["n_bags_eligible"], errors="coerce").fillna(0).sum())

        if has_all_3 and key_tuple in pred_groups:
            rec.update(
                _simultaneous_macro_3lineage_bootstrap_cis(
                    pred_groups[key_tuple],
                    n_boot=int(n_boot),
                    seed_tokens=tuple(str(x) for x in key_tuple),
                )
            )
        else:
            all_keys = (*WEIGHTED_BOOT_METRIC_KEYS, *MACRO_EXTRA_SIMULTANEOUS_KEYS)
            for k in all_keys:
                rec[f"{k}_ci_lo"] = float("nan")
                rec[f"{k}_ci_hi"] = float("nan")

        rec["task_b_nontie_cp_1s_ub"] = float("nan")
        rec["norm_donor_any_pos_rate_at_0_cp_1s_ub"] = float("nan")
        rec["norm_donor_any_pos_rate_at_sens75_cp_1s_ub"] = float("nan")
        out_rows.append(rec)
    return pd.DataFrame(out_rows)


def build_efficiency_ledger(
    records: Sequence[Mapping[str, Any]],
) -> pd.DataFrame:
    """Build standardized Dimension-7 efficiency ledger across all evaluated methods."""
    cols = [
        "model_name",
        "representation",
        "lineage",
        "protocol_or_cohort",
        "train_seconds",
        "inference_ms_per_sample",
        "trainable_params",
        "peak_cpu_rss_mb",
        "peak_accel_vram_mb",
    ]
    if not records:
        return pd.DataFrame(columns=cols)
    rows = [{c: r.get(c) for c in cols} for r in records]
    return pd.DataFrame(rows, columns=cols)


def plot_reliability_calibration_curves(
    pred_df: pd.DataFrame,
    output_path: Path,
    *,
    stage: str = "M6",
    repo_root: Optional[Path] = None,
    title: str = "CRLM V2.7 External Reliability Calibration Plot",
    n_bins: int = 10,
) -> Path:
    """Save lesion-weighted Reliability Calibration Plot matched to reported `(protocol, cohort, lineage, model, rep)`."""
    out_p = Path(output_path).resolve()
    # Validate destination BEFORE mkdir()!
    resolved_out = validate_path_access(out_p, stage=stage, mode="wb", repo_root=repo_root)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    tum = collapse_predictions_to_lesion_level(
        pred_df[(~pred_df["is_abstained"].astype(bool)) & (pred_df["tissue_type"].isin(["PT", "LM"]))].copy()
    )
    fig, ax = plt.subplots(figsize=(7.5, 6.5), dpi=150)
    ax.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="gray", linewidth=1.2, label="Perfect calibration")

    if len(tum) > 0:
        edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
        group_cols = [
            c for c in ("protocol", "cohort_id", "lineage", "model_name", "representation") if c in tum.columns
        ]
        if not group_cols:
            tum["_group"] = "Model"
            group_cols = ["_group"]

        # Limit legend clutter if > 12 curves while plotting exact matched populations/weights
        grouped_items = list(tum.groupby(group_cols, sort=True))
        show_all_labels = len(grouped_items) <= 12

        for idx_g, (gkey, grp) in enumerate(grouped_items):
            parts = [str(x) for x in (gkey if isinstance(gkey, tuple) else (gkey,))]
            lbl_base = " | ".join(parts)
            if "EXT_E1" in parts:
                lbl_base = f"[POOLED] {lbl_base}"

            metas = [
                BagMeta(
                    str(r.bag_key), str(r.cohort_id), str(r.donor_uid),
                    str(r.tissue_type), str(r.lesion_uid), str(r.library_uid), str(r.lineage),
                )
                for r in grp.itertuples(index=False)
            ]
            w = compute_lesion_weights(metas)
            w_sum = float(np.sum(w))
            if w_sum <= 0.0:
                continue
            wn = w / w_sum
            p = np.clip(grp["p_T"].to_numpy(dtype=np.float64), 0.0, 1.0)
            y = (grp["tissue_type"] == "LM").astype(np.float64).to_numpy()
            ece = _weighted_ece(p, y, wn, n_bins=n_bins)
            brier = float(np.sum(wn * ((p - y) ** 2)))

            bx: List[float] = []
            by: List[float] = []
            for bi in range(int(n_bins)):
                lo, hi = edges[bi], edges[bi + 1]
                mask = (p >= lo) & (p <= hi if bi == int(n_bins) - 1 else p < hi)
                wb = float(np.sum(wn[mask]))
                if wb > 0.0:
                    bx.append(float(np.sum(wn[mask] * p[mask])) / wb)
                    by.append(float(np.sum(wn[mask] * y[mask])) / wb)
            if bx:
                lbl = f"{lbl_base} (Brier={brier:.3f}, ECE={ece:.3f})" if (show_all_labels or idx_g < 10) else "_nolegend_"
                ax.plot(bx, by, marker="o", linewidth=1.4, label=lbl)

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Mean Predicted Probability p_T(x) (Lesion-Weighted)")
    ax.set_ylabel("Observed LM Fraction (Lesion-Weighted)")
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right", fontsize=7)
    fig.tight_layout()
    fig.savefig(resolved_out, format="png")
    plt.close(fig)
    return out_p


__all__ = [
    "MACRO_EXTRA_SIMULTANEOUS_KEYS",
    "WEIGHTED_BOOT_METRIC_KEYS",
    "build_efficiency_ledger",
    "clopper_pearson_ci",
    "collapse_predictions_to_lesion_level",
    "compute_eight_dim_metrics",
    "compute_macro_average_3lineages",
    "donor_cluster_bootstrap_weighted_cis",
    "plot_reliability_calibration_curves",
]

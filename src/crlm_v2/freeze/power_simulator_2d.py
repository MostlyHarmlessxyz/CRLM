"""M5 2D Joint (D_T, D_N) Power & Attrition Simulator (10,000 reps).

Implements V2.7 Master Specification §1.1, §2.2 item 2 & Part 05 §2 item 4:
- Uses `make_numpy_rng("m5_power", ...)` strictly per `configs/rng_adapters.yaml`.
- Simulates `N = 10,000` bivariate `(D_T, D_N)` donor replicates under:
    * `bivariate_normal`: `(D_T, D_N) ~ N_2((delta_T, delta_N), Sigma(sigma_T=1.0, sigma_N=0.5, rho))`
    * `right_skewed_lognormal`: correlated right-skewed lognormal transform calibrated analytically
      via `r_z = ln(1 + rho * (exp(sigma_ln^2) - 1)) / sigma_ln^2` to achieve the EXACT requested
      effect-scale correlation `Corr(D_T, D_N) == rho` AND exact marginal `(mu, sigma)`.
- Grid:
    * `delta_T in {0.8, 1.0, 1.5}`
    * `delta_N in {0.0, 0.25 * delta_T}`
    * `rho in {0.0, 0.3}`
    * `eta in {0.10, 0.20}` (+ empirical M3 Dev attrition `eta_hat` values)
- Superimposes independent single-tissue survival `1 - eta` on M0 verified external ceilings:
    * Source 1 (`GSE315534`): `n_pair_src1` tumor-pair donors (`PT, LM`, default `3`).
    * Source 2 (`GSE225857`): `n_quartet_src2` four-tissue donors (`PT, LM, NC, NL`, default `5`)
      + `n_pair_src2 - n_quartet_src2` pair-only donors (`PT, LM`, default `1`, i.e., `P0920`).
- Preserves the actual nominated family size `m_cand_primary in {0, 1, 2, 3}` (`0` yields `0.0`
  primary family power — NEVER coerced to `1`!).
- Evaluates exact full-family step-down Holm–Bonferroni matching M6 (`apply_exact_family_holm_batch`,
  where `(1/128, 3/128, 1.0) -> (3/128, 0.046875, 1.0)`) on jointly simulated `M`-candidate families
  (`M in {1, 2, 3}`), AND reports the conservative single-signal first-rank bound `min(1, M * p)`
  separately (`p_f1_first_rank_bound_m{1,2,3}`).
- ZERO bare `open()`; validates every write path via `validate_path_access` BEFORE `mkdir()`.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import datetime as dt
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from crlm_v2.infra.determinism import make_numpy_rng
from crlm_v2.infra.firewall import guarded_open, validate_path_access


DEFAULT_N_POWER_SIMS: int = 10000
DEFAULT_DELTA_T_GRID: Tuple[float, ...] = (0.8, 1.0, 1.5)
DEFAULT_DELTA_N_RATIOS: Tuple[float, ...] = (0.0, 0.25)
DEFAULT_RHO_GRID: Tuple[float, ...] = (0.0, 0.3)
DEFAULT_ETA_GRID: Tuple[float, ...] = (0.10, 0.20)
DEFAULT_DISTRIBUTIONS: Tuple[str, ...] = ("bivariate_normal", "right_skewed_lognormal")
DEFAULT_SIGMA_T: float = 1.0
DEFAULT_SIGMA_N: float = 0.5
LOGNORMAL_SHAPE_SIGMA: float = 0.5
SIGN_FLIP_TIE_TOL: float = 1e-12
SIGN_FLIP_TAIL_EPS: float = 1e-15


def analytical_binomial_quartet_estimability(n_quartet_max: int, eta: float, min_q: int = 3) -> float:
    """Exact binomial `P(n_Q >= min_q)` under independent single-tissue attrition `eta` (`p_q = (1-eta)^4`)."""
    n_max = int(n_quartet_max)
    if n_max < int(min_q):
        return 0.0
    p_q = (1.0 - float(eta)) ** 4
    total = 0.0
    for k in range(int(min_q), n_max + 1):
        total += math.comb(n_max, k) * (p_q ** k) * ((1.0 - p_q) ** (n_max - k))
    return float(total)


def calibrate_lognormal_latent_rho(target_effect_rho: float, sigma_ln: float = LOGNORMAL_SHAPE_SIGMA) -> float:
    """Exact closed-form Gaussian copula correlation `r_z` yielding effect-scale `Corr(X_1, X_2) == target_effect_rho`.

    For `X_j = (exp(sigma_ln * Z_j) - mu) / sd` with `(Z_1, Z_2)` standard bivariate normal of correlation `r_z`:
      `Corr(X_1, X_2) = (exp(sigma_ln^2 * r_z) - 1) / (exp(sigma_ln^2) - 1) = target_effect_rho`
      `=> r_z = ln(1 + target_effect_rho * (exp(sigma_ln^2) - 1)) / sigma_ln^2`.
    """
    rho = float(target_effect_rho)
    if not (-1.0 <= rho <= 1.0):
        raise ValueError(f"target_effect_rho must lie in [-1, 1], got {rho}")
    if abs(rho) < 1e-15:
        return 0.0
    s2 = float(sigma_ln) * float(sigma_ln)
    denom_term = math.expm1(s2)
    inside = 1.0 + rho * denom_term
    min_achievable = math.expm1(-s2) / denom_term
    if inside <= 0.0 or rho < min_achievable - 1e-12:
        raise ValueError(
            f"Requested effect-scale rho={rho} is below minimum achievable lognormal correlation "
            f"{min_achievable:.6f} for sigma_ln={sigma_ln}."
        )
    r_z = math.log(inside) / s2
    return float(max(-1.0, min(1.0, r_z)))


def apply_exact_family_holm_batch(raw_p_2d: np.ndarray) -> np.ndarray:
    """Vectorized exact full-family step-down Holm–Bonferroni matching `stats_f1_f2.holm_bonferroni_full_family`.

    Input shape: `(n_reps, M_cand)` with `m == 0` candidates carrying placeholder `p == 1.0`.
    For example, a row `[1/128, 3/128, 1.0]` yields exact `[3/128, 6/128 (0.046875), 1.0]`.
    """
    arr = np.asarray(raw_p_2d, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    n_reps, m_fam = arr.shape
    if m_fam == 0:
        return np.empty((n_reps, 0), dtype=np.float64)
    if np.any(np.isnan(arr)) or np.any(arr < 0.0) or np.any(arr > 1.0 + 1e-12):
        raise ValueError("Invalid raw p-values in apply_exact_family_holm_batch.")
    p_clip = np.clip(arr, 0.0, 1.0)
    if m_fam == 1:
        return p_clip.copy()

    order = np.argsort(p_clip, axis=1, kind="mergesort")
    sorted_p = np.take_along_axis(p_clip, order, axis=1)
    mult = (m_fam - np.arange(m_fam, dtype=np.float64))[None, :]
    scaled = np.minimum(1.0, sorted_p * mult)
    stepdown_sorted = np.maximum.accumulate(scaled, axis=1)

    adjusted = np.empty_like(stepdown_sorted)
    row_idx = np.arange(n_reps)[:, None]
    adjusted[row_idx, order] = stepdown_sorted
    return adjusted


def _build_sign_matrix(m: int) -> np.ndarray:
    """Return `(2^m, m)` float64 sign matrix in `{-1.0, +1.0}` for exact sign-flip enumeration."""
    n_cfg = 1 << m
    ints = np.arange(n_cfg, dtype=np.uint32)[:, None]
    bits = (ints >> np.arange(m, dtype=np.uint32)[None, :]) & 1
    return np.where(bits == 1, 1.0, -1.0).astype(np.float64)


_SIGN_MAT_CACHE: Dict[int, np.ndarray] = {}


def _get_sign_matrix(m: int) -> np.ndarray:
    mat = _SIGN_MAT_CACHE.get(m)
    if mat is None:
        mat = _build_sign_matrix(m)
        _SIGN_MAT_CACHE[m] = mat
    return mat


def _exact_sign_flip_p_batch(deltas_2d: np.ndarray) -> np.ndarray:
    """Exact closed-tail one-sided sign-flip p-values for a batch `(K, m)` of non-tie deltas (`1 <= m <= 16`).

    Uses fast vectorized float64 matrix multiplication for unambiguous rows and refines any row whose
    non-identity configuration falls inside the float64 rounding band via exact dyadic `exact_sign_flip_test`.
    """
    from crlm_v2.evaluation.stats_f1_f2 import exact_sign_flip_test

    k_rows, m = deltas_2d.shape
    if k_rows == 0:
        return np.zeros(0, dtype=np.float64)
    sign_mat = _get_sign_matrix(m)
    all_sums = deltas_2d @ sign_mat.T
    obs_sums = all_sums[:, -1]
    exact_tol = float(m) * SIGN_FLIP_TAIL_EPS
    thresh = obs_sums[:, None] - exact_tol
    ge_cnt = np.sum(all_sums >= thresh, axis=1)
    p_out = ge_cnt.astype(np.float64) / float(sign_mat.shape[0])

    l1_scales = np.maximum(1.0, np.sum(np.abs(deltas_2d), axis=1))
    fp_guard = 64.0 * float(np.finfo(np.float64).eps) * l1_scales
    ambig_rows = np.flatnonzero(
        np.any(np.abs(all_sums[:, :-1] - thresh) <= fp_guard[:, None], axis=1)
    )
    for r_idx in ambig_rows.tolist():
        p_out[r_idx] = exact_sign_flip_test(
            deltas_2d[r_idx], tie_tol=0.0, tail_eps=SIGN_FLIP_TAIL_EPS
        ).p_one_sided
    return p_out


def _draw_bivariate_effects(
    rng: np.random.Generator,
    *,
    n_sims: int,
    n_candidates: int,
    n_donors: int,
    delta_t: float,
    delta_n: float,
    sigma_t: float,
    sigma_n: float,
    rho: float,
    distribution: str,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Generate `(n_sims, n_candidates, n_donors)` correlated `(D_T, D_N)` arrays with exact `(mu, sigma, rho)`."""
    z1 = rng.standard_normal((n_sims, n_candidates, n_donors))
    z_orth = rng.standard_normal((n_sims, n_candidates, n_donors))

    if distribution == "bivariate_normal":
        r_lat = float(rho)
        z2 = r_lat * z1 + math.sqrt(max(0.0, 1.0 - r_lat * r_lat)) * z_orth
        dt_arr = float(delta_t) + float(sigma_t) * z1
        dn_arr = float(delta_n) + float(sigma_n) * z2
        return dt_arr, dn_arr, r_lat

    if distribution == "right_skewed_lognormal":
        sig_ln = LOGNORMAL_SHAPE_SIGMA
        r_lat = calibrate_lognormal_latent_rho(float(rho), sigma_ln=sig_ln)
        z2 = r_lat * z1 + math.sqrt(max(0.0, 1.0 - r_lat * r_lat)) * z_orth
        mu_x = math.exp(0.5 * sig_ln * sig_ln)
        sd_x = math.sqrt(math.expm1(sig_ln * sig_ln) * math.exp(sig_ln * sig_ln))
        x1 = (np.exp(sig_ln * z1) - mu_x) / sd_x
        x2 = (np.exp(sig_ln * z2) - mu_x) / sd_x
        dt_arr = float(delta_t) + float(sigma_t) * x1
        dn_arr = float(delta_n) + float(sigma_n) * x2
        return dt_arr, dn_arr, r_lat

    raise ValueError(f"Unsupported power simulation distribution: {distribution!r}")


def _eval_candidate_slice(
    dt_mat: np.ndarray,
    dn_mat: np.ndarray,
    *,
    n_s1: int,
    n_q2: int,
    eta: float,
    rng: np.random.Generator,
) -> Dict[str, np.ndarray]:
    """Evaluate single-lineage attrition, dual-source positive means, exact F1 raw p, and exact F2 pass."""
    n_rep, n_tot = dt_mat.shape
    p_surv = 1.0 - float(eta)
    pt_ok = rng.random((n_rep, n_tot)) < p_surv
    lm_ok = rng.random((n_rep, n_tot)) < p_surv
    pair_ok = pt_ok & lm_ok

    if n_q2 > 0:
        nc_ok = rng.random((n_rep, n_q2)) < p_surv
        nl_ok = rng.random((n_rep, n_q2)) < p_surv
        q_ok = pair_ok[:, n_s1 : n_s1 + n_q2] & nc_ok & nl_ok
    else:
        q_ok = np.zeros((n_rep, 0), dtype=bool)

    s1_mask = pair_ok[:, :n_s1]
    s2_mask = pair_ok[:, n_s1:]
    n1_surv = np.sum(s1_mask, axis=1)
    n2_surv = np.sum(s2_mask, axis=1)
    sum_s1 = np.sum(np.where(s1_mask, dt_mat[:, :n_s1], 0.0), axis=1)
    sum_s2 = np.sum(np.where(s2_mask, dt_mat[:, n_s1:], 0.0), axis=1)
    dual_pos = (n1_surv >= 1) & (n2_surv >= 1) & (sum_s1 > 0.0) & (sum_s2 > 0.0)

    nontie_mask = pair_ok & (np.abs(dt_mat) >= SIGN_FLIP_TIE_TOL)
    m_counts = np.sum(nontie_mask, axis=1)
    p_f1_raw = np.ones(n_rep, dtype=np.float64)

    for m_val in range(1, n_tot + 1):
        rep_idx = np.flatnonzero(m_counts == m_val)
        if rep_idx.size == 0:
            continue
        sub_mask = nontie_mask[rep_idx]
        sub_dt = dt_mat[rep_idx]
        packed = sub_dt[sub_mask].reshape(rep_idx.size, m_val)
        p_f1_raw[rep_idx] = _exact_sign_flip_p_batch(packed)

    n_q_surv = np.sum(q_ok, axis=1)
    f2_est = n_q_surv >= 3
    f2_pass = np.zeros(n_rep, dtype=bool)
    if n_q2 >= 3:
        q_dt_mat = dt_mat[:, n_s1 : n_s1 + n_q2]
        q_dn_mat = dn_mat[:, n_s1 : n_s1 + n_q2]
        for q_cnt in range(3, n_q2 + 1):
            rep_idx = np.flatnonzero(n_q_surv == q_cnt)
            if rep_idx.size == 0:
                continue
            sm = q_ok[rep_idx]
            dt_q = q_dt_mat[rep_idx][sm].reshape(rep_idx.size, q_cnt)
            dn_q = q_dn_mat[rep_idx][sm].reshape(rep_idx.size, q_cnt)
            sum_dt = np.sum(dt_q, axis=1)
            med_dt = np.median(dt_q, axis=1)
            abs_dn = np.abs(dn_q)
            sum_abs_dn = np.sum(abs_dn, axis=1)
            maj_ok = np.sum(dt_q > abs_dn, axis=1) > (0.5 * float(q_cnt))
            f2_pass[rep_idx] = (sum_dt > 0.0) & (med_dt > 0.0) & maj_ok & (sum_abs_dn < 0.50 * sum_dt)

    return {
        "n_pairs": n1_surv + n2_surv,
        "n_q_surv": n_q_surv,
        "dual_pos": dual_pos,
        "p_f1_raw": p_f1_raw,
        "f2_est": f2_est,
        "f2_pass": f2_pass,
    }


@dataclass(frozen=True)
class PowerScenarioResult:
    """Simulated power & estimability metrics for one `(distribution, delta_T, delta_N, rho, eta)` scenario."""

    distribution: str
    delta_t: float
    delta_n_ratio: float
    delta_n: float
    sigma_t: float
    sigma_n: float
    rho: float
    latent_copula_rho: float
    empirical_effect_corr: float
    eta: float
    eta_source: str
    n_sims: int
    n_pair_src1_max: int
    n_pair_src2_max: int
    n_quartet_src2_max: int
    m_cand_primary: int
    analytical_p_f2_estimable: float
    empirical_p_f2_estimable: float
    p_dual_source_positive_means: float
    p_f1_raw_pass: float
    # Exact joint M-candidate step-down Holm power on candidate #1 (matching M6 `holm_bonferroni_full_family`)
    p_f1_holm_m1_pass: float
    p_f1_holm_m2_pass: float
    p_f1_holm_m3_pass: float
    p_f1_holm_primary_pass: float
    # Family-wise (>=1 candidate in family reaches Level-1 under exact step-down Holm)
    p_family_any_level1_m1: float
    p_family_any_level1_m2: float
    p_family_any_level1_m3: float
    p_family_any_level1_primary: float
    # Conservative single-signal first-rank bound (`min(1, M * p_1)`, i.e. 1 active + M-1 null p=1 placeholders)
    p_f1_first_rank_bound_m2: float
    p_f1_first_rank_bound_m3: float
    p_f2_pass_unconditional: float
    p_f2_pass_given_estimable: float
    p_joint_level1_m1: float
    p_joint_level1_m2: float
    p_joint_level1_m3: float
    p_joint_level1_primary: float
    mean_surviving_pairs: float
    mean_surviving_quartets: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "distribution": self.distribution,
            "delta_t": float(self.delta_t),
            "delta_n_ratio": float(self.delta_n_ratio),
            "delta_n": float(self.delta_n),
            "sigma_t": float(self.sigma_t),
            "sigma_n": float(self.sigma_n),
            "rho": float(self.rho),
            "latent_copula_rho": round(float(self.latent_copula_rho), 8),
            "empirical_effect_corr": round(float(self.empirical_effect_corr), 6),
            "eta": float(self.eta),
            "eta_source": self.eta_source,
            "n_sims": int(self.n_sims),
            "n_pair_src1_max": int(self.n_pair_src1_max),
            "n_pair_src2_max": int(self.n_pair_src2_max),
            "n_quartet_src2_max": int(self.n_quartet_src2_max),
            "m_cand_primary": int(self.m_cand_primary),
            "analytical_p_f2_estimable": round(float(self.analytical_p_f2_estimable), 6),
            "empirical_p_f2_estimable": round(float(self.empirical_p_f2_estimable), 6),
            "p_dual_source_positive_means": round(float(self.p_dual_source_positive_means), 6),
            "p_f1_raw_pass": round(float(self.p_f1_raw_pass), 6),
            "p_f1_holm_m1_pass": round(float(self.p_f1_holm_m1_pass), 6),
            "p_f1_holm_m2_pass": round(float(self.p_f1_holm_m2_pass), 6),
            "p_f1_holm_m3_pass": round(float(self.p_f1_holm_m3_pass), 6),
            "p_f1_holm_primary_pass": round(float(self.p_f1_holm_primary_pass), 6),
            "p_family_any_level1_m1": round(float(self.p_family_any_level1_m1), 6),
            "p_family_any_level1_m2": round(float(self.p_family_any_level1_m2), 6),
            "p_family_any_level1_m3": round(float(self.p_family_any_level1_m3), 6),
            "p_family_any_level1_primary": round(float(self.p_family_any_level1_primary), 6),
            "p_f1_first_rank_bound_m2": round(float(self.p_f1_first_rank_bound_m2), 6),
            "p_f1_first_rank_bound_m3": round(float(self.p_f1_first_rank_bound_m3), 6),
            "p_f2_pass_unconditional": round(float(self.p_f2_pass_unconditional), 6),
            "p_f2_pass_given_estimable": (
                None if math.isnan(self.p_f2_pass_given_estimable) else round(float(self.p_f2_pass_given_estimable), 6)
            ),
            "p_joint_level1_m1": round(float(self.p_joint_level1_m1), 6),
            "p_joint_level1_m2": round(float(self.p_joint_level1_m2), 6),
            "p_joint_level1_m3": round(float(self.p_joint_level1_m3), 6),
            "p_joint_level1_primary": round(float(self.p_joint_level1_primary), 6),
            "mean_surviving_pairs": round(float(self.mean_surviving_pairs), 4),
            "mean_surviving_quartets": round(float(self.mean_surviving_quartets), 4),
        }


@dataclass(frozen=True)
class PowerSimulation2DReport:
    """Full M5 2D power simulation deliverable (`power_simulation_2d.json`)."""

    n_simulations: int
    n_pair_src1_max: int
    n_pair_src2_max: int
    n_quartet_src2_max: int
    m_cand_primary: int
    scenarios: Tuple[PowerScenarioResult, ...]

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame([s.to_dict() for s in self.scenarios])

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": "2.7.0",
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "rng_token_prefix": "m5_power",
            "holm_procedure": "EXACT_FULL_FAMILY_STEP_DOWN_HOLM_MATCHING_M6",
            "family_simulation_assumption": (
                "Jointly simulates up to 3 independent canonical-lineage candidates under stated (delta_T, delta_N, rho, eta) "
                "and applies exact step-down Holm across the M-candidate family; M_cand == 0 yields exact 0.0 primary family power."
            ),
            "n_simulations": int(self.n_simulations),
            "ceilings": {
                "gse315534_n_pair_max": int(self.n_pair_src1_max),
                "gse225857_n_pair_max": int(self.n_pair_src2_max),
                "gse225857_n_quartet_max": int(self.n_quartet_src2_max),
                "ext_e1_combined_n_pair_max": int(self.n_pair_src1_max + self.n_pair_src2_max),
                "ext_e1_combined_n_quartet_max": int(self.n_quartet_src2_max),
            },
            "m_cand_primary": int(self.m_cand_primary),
            "n_scenarios": len(self.scenarios),
            "scenarios": [s.to_dict() for s in self.scenarios],
        }


def simulate_single_power_scenario(
    *,
    distribution: str,
    delta_t: float,
    delta_n_ratio: float,
    rho: float,
    eta: float,
    eta_source: str = "protocol_grid",
    n_sims: int = DEFAULT_N_POWER_SIMS,
    n_pair_src1_max: int = 3,
    n_pair_src2_max: int = 6,
    n_quartet_src2_max: int = 5,
    m_cand_primary: int = 3,
    sigma_t: float = DEFAULT_SIGMA_T,
    sigma_n: float = DEFAULT_SIGMA_N,
) -> PowerScenarioResult:
    """Run one deterministic `n_sims`-rep 2D `(D_T, D_N)` + attrition scenario via `make_numpy_rng('m5_power', ...)`."""
    n_s1 = int(n_pair_src1_max)
    n_s2 = int(n_pair_src2_max)
    n_q2 = min(int(n_quartet_src2_max), n_s2)
    n_tot = n_s1 + n_s2
    n_rep = int(n_sims)
    delta_n = float(delta_n_ratio) * float(delta_t)
    m_primary = int(m_cand_primary)
    if m_primary < 0 or m_primary > 3:
        raise ValueError(f"m_cand_primary must be in {{0, 1, 2, 3}}, got {m_primary}")

    rng = make_numpy_rng(
        "m5_power",
        distribution,
        f"dT={delta_t:.4f}",
        f"dNr={delta_n_ratio:.4f}",
        f"rho={rho:.4f}",
        f"eta={eta:.6f}",
        f"n1={n_s1}",
        f"n2={n_s2}",
        f"nq2={n_q2}",
        f"sims={n_rep}",
    )

    # Simulate 3 independent canonical-lineage candidates jointly
    dt_3d, dn_3d, r_lat = _draw_bivariate_effects(
        rng,
        n_sims=n_rep,
        n_candidates=3,
        n_donors=n_tot,
        delta_t=delta_t,
        delta_n=delta_n,
        sigma_t=sigma_t,
        sigma_n=sigma_n,
        rho=rho,
        distribution=distribution,
    )
    emp_corr = float(np.corrcoef(dt_3d.ravel(), dn_3d.ravel())[0, 1]) if dt_3d.size >= 2 else 0.0

    cand_evals = [
        _eval_candidate_slice(
            dt_3d[:, c_i, :],
            dn_3d[:, c_i, :],
            n_s1=n_s1,
            n_q2=n_q2,
            eta=eta,
            rng=rng,
        )
        for c_i in range(3)
    ]

    c0 = cand_evals[0]
    p_raw_3 = np.column_stack([ce["p_f1_raw"] for ce in cand_evals])  # (n_rep, 3)
    dual_3 = np.column_stack([ce["dual_pos"] for ce in cand_evals])
    f2_3 = np.column_stack([ce["f2_pass"] for ce in cand_evals])

    # Exact full-family step-down Holm matching M6 `holm_bonferroni_full_family`
    holm_m1 = apply_exact_family_holm_batch(p_raw_3[:, :1])  # (n_rep, 1)
    holm_m2 = apply_exact_family_holm_batch(p_raw_3[:, :2])  # (n_rep, 2)
    holm_m3 = apply_exact_family_holm_batch(p_raw_3[:, :3])  # (n_rep, 3)

    f1_raw_pass = p_raw_3[:, 0] < 0.05
    f1_m1_pass = holm_m1[:, 0] < 0.05
    f1_m2_pass = holm_m2[:, 0] < 0.05
    f1_m3_pass = holm_m3[:, 0] < 0.05

    lvl1_m1_mat = dual_3[:, :1] & (holm_m1 < 0.05) & f2_3[:, :1]
    lvl1_m2_mat = dual_3[:, :2] & (holm_m2 < 0.05) & f2_3[:, :2]
    lvl1_m3_mat = dual_3[:, :3] & (holm_m3 < 0.05) & f2_3[:, :3]

    joint_m1 = lvl1_m1_mat[:, 0]
    joint_m2 = lvl1_m2_mat[:, 0]
    joint_m3 = lvl1_m3_mat[:, 0]

    any_m1 = np.any(lvl1_m1_mat, axis=1)
    any_m2 = np.any(lvl1_m2_mat, axis=1)
    any_m3 = np.any(lvl1_m3_mat, axis=1)

    if m_primary == 0:
        p_f1_prim = 0.0
        p_joint_prim = 0.0
        p_any_prim = 0.0
    elif m_primary == 1:
        p_f1_prim = float(np.mean(f1_m1_pass))
        p_joint_prim = float(np.mean(joint_m1))
        p_any_prim = float(np.mean(any_m1))
    elif m_primary == 2:
        p_f1_prim = float(np.mean(f1_m2_pass))
        p_joint_prim = float(np.mean(joint_m2))
        p_any_prim = float(np.mean(any_m2))
    else:
        p_f1_prim = float(np.mean(f1_m3_pass))
        p_joint_prim = float(np.mean(joint_m3))
        p_any_prim = float(np.mean(any_m3))

    # Separate conservative first-rank bound (`min(1, M * p_1)` when the other M-1 candidates have p=1.0)
    first_rank_m2 = np.minimum(1.0, 2.0 * p_raw_3[:, 0]) < 0.05
    first_rank_m3 = np.minimum(1.0, 3.0 * p_raw_3[:, 0]) < 0.05

    n_est = int(np.sum(c0["f2_est"]))
    p_f2_given_est = float(np.sum(c0["f2_pass"])) / float(n_est) if n_est > 0 else float("nan")

    return PowerScenarioResult(
        distribution=distribution,
        delta_t=float(delta_t),
        delta_n_ratio=float(delta_n_ratio),
        delta_n=float(delta_n),
        sigma_t=float(sigma_t),
        sigma_n=float(sigma_n),
        rho=float(rho),
        latent_copula_rho=float(r_lat),
        empirical_effect_corr=emp_corr,
        eta=float(eta),
        eta_source=str(eta_source),
        n_sims=n_rep,
        n_pair_src1_max=n_s1,
        n_pair_src2_max=n_s2,
        n_quartet_src2_max=n_q2,
        m_cand_primary=m_primary,
        analytical_p_f2_estimable=analytical_binomial_quartet_estimability(n_q2, eta, min_q=3),
        empirical_p_f2_estimable=float(np.mean(c0["f2_est"])),
        p_dual_source_positive_means=float(np.mean(c0["dual_pos"])),
        p_f1_raw_pass=float(np.mean(f1_raw_pass)),
        p_f1_holm_m1_pass=float(np.mean(f1_m1_pass)),
        p_f1_holm_m2_pass=float(np.mean(f1_m2_pass)),
        p_f1_holm_m3_pass=float(np.mean(f1_m3_pass)),
        p_f1_holm_primary_pass=p_f1_prim,
        p_family_any_level1_m1=float(np.mean(any_m1)),
        p_family_any_level1_m2=float(np.mean(any_m2)),
        p_family_any_level1_m3=float(np.mean(any_m3)),
        p_family_any_level1_primary=p_any_prim,
        p_f1_first_rank_bound_m2=float(np.mean(first_rank_m2)),
        p_f1_first_rank_bound_m3=float(np.mean(first_rank_m3)),
        p_f2_pass_unconditional=float(np.mean(c0["f2_pass"])),
        p_f2_pass_given_estimable=p_f2_given_est,
        p_joint_level1_m1=float(np.mean(joint_m1)),
        p_joint_level1_m2=float(np.mean(joint_m2)),
        p_joint_level1_m3=float(np.mean(joint_m3)),
        p_joint_level1_primary=p_joint_prim,
        mean_surviving_pairs=float(np.mean(c0["n_pairs"])),
        mean_surviving_quartets=float(np.mean(c0["n_q_surv"])),
    )


def _simulate_power_scenario(kwargs: Mapping[str, Any]) -> PowerScenarioResult:
    return simulate_single_power_scenario(**kwargs)


def run_power_simulation_2d(
    *,
    n_sims: int = DEFAULT_N_POWER_SIMS,
    n_pair_src1_max: int = 3,
    n_pair_src2_max: int = 6,
    n_quartet_src2_max: int = 5,
    m_cand_primary: int = 3,
    delta_t_grid: Sequence[float] = DEFAULT_DELTA_T_GRID,
    delta_n_ratios: Sequence[float] = DEFAULT_DELTA_N_RATIOS,
    rho_grid: Sequence[float] = DEFAULT_RHO_GRID,
    eta_grid: Sequence[float] = DEFAULT_ETA_GRID,
    empirical_etas: Optional[Mapping[str, float]] = None,
    distributions: Sequence[str] = DEFAULT_DISTRIBUTIONS,
    executor: Optional[ProcessPoolExecutor] = None,
) -> PowerSimulation2DReport:
    """Execute full Master §2.2 2D `(D_T, D_N)` power grid + empirical M3 Dev attrition scenarios."""
    m_prim = int(m_cand_primary)
    if m_prim < 0 or m_prim > 3:
        raise ValueError(f"m_cand_primary must be in {{0, 1, 2, 3}}, got {m_prim}")

    eta_entries: List[Tuple[float, str]] = [(float(e), "protocol_grid") for e in eta_grid]
    if empirical_etas:
        for label, val in sorted(empirical_etas.items()):
            fval = float(val)
            if math.isfinite(fval) and 0.0 <= fval <= 1.0:
                eta_entries.append((fval, f"m3_dev_empirical:{label}"))

    jobs = [
        dict(
            distribution=str(dist),
            delta_t=float(d_t),
            delta_n_ratio=float(d_nr),
            rho=float(rho),
            eta=float(eta_val),
            eta_source=eta_src,
            n_sims=int(n_sims),
            n_pair_src1_max=int(n_pair_src1_max),
            n_pair_src2_max=int(n_pair_src2_max),
            n_quartet_src2_max=int(n_quartet_src2_max),
            m_cand_primary=m_prim,
        )
        for dist in distributions
        for d_t in delta_t_grid
        for d_nr in delta_n_ratios
        for rho in rho_grid
        for eta_val, eta_src in eta_entries
    ]
    results = executor.map(_simulate_power_scenario, jobs) if executor else map(_simulate_power_scenario, jobs)

    return PowerSimulation2DReport(
        n_simulations=int(n_sims),
        n_pair_src1_max=int(n_pair_src1_max),
        n_pair_src2_max=int(n_pair_src2_max),
        n_quartet_src2_max=int(n_quartet_src2_max),
        m_cand_primary=m_prim,
        scenarios=tuple(results),
    )


def save_power_simulation_2d(
    report: PowerSimulation2DReport,
    json_path: Path,
    *,
    csv_path: Optional[Path] = None,
    stage: str = "M5_FREEZE",
    repo_root: Optional[Path] = None,
) -> Tuple[Path, Optional[Path]]:
    """Save `power_simulation_2d.json` (and optional `.csv`) strictly through firewall BEFORE `mkdir()`."""
    jp = Path(json_path).resolve()
    validate_path_access(jp, stage=stage, mode="wb", repo_root=repo_root)
    resolved_cp: Optional[Path] = None
    cp_out: Optional[Path] = None
    if csv_path is not None:
        cp = Path(csv_path).resolve()
        resolved_cp = validate_path_access(cp, stage=stage, mode="wb", repo_root=repo_root)
        cp_out = cp

    jp.parent.mkdir(parents=True, exist_ok=True)
    with guarded_open(jp, "w", stage=stage, repo_root=repo_root, encoding="utf-8") as fh:
        json.dump(report.to_dict(), fh, indent=2, sort_keys=True)
        fh.write("\n")

    if resolved_cp is not None and cp_out is not None:
        cp_out.parent.mkdir(parents=True, exist_ok=True)
        report.to_dataframe().to_csv(resolved_cp, index=False)
    return jp, cp_out


__all__ = [
    "DEFAULT_DELTA_N_RATIOS",
    "DEFAULT_DELTA_T_GRID",
    "DEFAULT_DISTRIBUTIONS",
    "DEFAULT_ETA_GRID",
    "DEFAULT_N_POWER_SIMS",
    "DEFAULT_RHO_GRID",
    "DEFAULT_SIGMA_N",
    "DEFAULT_SIGMA_T",
    "LOGNORMAL_SHAPE_SIGMA",
    "PowerScenarioResult",
    "PowerSimulation2DReport",
    "analytical_binomial_quartet_estimability",
    "apply_exact_family_holm_batch",
    "calibrate_lognormal_latent_rho",
    "run_power_simulation_2d",
    "save_power_simulation_2d",
    "simulate_single_power_scenario",
]

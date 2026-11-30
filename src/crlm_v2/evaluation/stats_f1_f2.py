"""M6 Exact Closed-Tail F1 Sign-Flip Test, Exact Binomial Sign Test, Full-M_cand Holm, and Multiplicative F2.

Implements V2.7 Master Specification §0.2, §2.2 item 2 & Part 05 §3:
1. F1 Exact Closed-Tail One-Sided Sign-Flip Test:
     p_F1^1s = 2^{-m} * sum_{eps in {-1, +1}^m} I(T(eps) >= T_obs - 1e-15)
   where T(eps) = (1/m) * sum_i eps_i * Delta_i over the m non-tie paired donors (`|Delta_i| >= 1e-12`).
   - Exact exhaustive enumeration for `1 <= m <= 20` using integer sign sums.
   - Deterministic Monte Carlo fallback (`make_numpy_rng("sign_flip_mc", ...)`) for `m > 20`.
   - When `m == 0`: returns `p_one_sided = 1.0`, `p_two_sided = 1.0`, `placeholder_p_used = True`.
   - Companion symmetry-free exact one-sided binomial sign test on `k = sum(Delta_i > 0)` out of `m`.
2. Full-M_cand Holm-Bonferroni correction:
   - Preserves the COMPLETE nominated family denominator `M_cand` (including `m == 0` placeholders
     with input `p = 1.0`; NEVER shrinks `M_cand`!).
3. Exact Multiplicative F2 Quartet Background Gate (retaining 100% of ties):
   - If `n_Q < 3`: `F2_NE` (`f2_passed = None`).
   - Else requires ALL 4 conditions simultaneously:
       (a) `sum_{Q} D_T > 0`
       (b) `median_{Q}(D_T) > 0`
       (c) strictly `> 50%` of quartets have `D_T > |D_N|`
       (d) `sum_{Q} |D_N| < 0.50 * sum_{Q} D_T`
   - Failure attribution uses exact neutral Master §0.2 labels:
       * If `(not sum > 0) or (not median > 0)` -> `F2_FAIL_TUMOR_DIRECTION_NONPOSITIVE_IN_Q`
       * Else -> `F2_BG_CRITERION_NOT_MET` (NEVER "background dominates"!).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from crlm_v2.infra.determinism import make_numpy_rng


F1_TIE_TOL: float = 1e-12
F1_CLOSED_TAIL_EPS: float = 1e-15
F1_EXACT_ENUM_MAX_M: int = 20
F1_MC_DEFAULT_REPS: int = 100000

F2_MIN_QUARTETS: int = 3
F2_MAX_BG_RATIO: float = 0.50

F2_STATUS_PASS = "F2_PASS"
F2_STATUS_FAIL = "F2_FAIL"
F2_STATUS_NE = "F2_NE"
F2_FAIL_REASON_TUMOR_NONPOS = "F2_FAIL_TUMOR_DIRECTION_NONPOSITIVE_IN_Q"
F2_FAIL_REASON_BG_CRITERION = "F2_BG_CRITERION_NOT_MET"
F2_FAIL_REASON_NE_LT3 = "F2_NE_LT_3_QUARTETS"


def exact_binomial_sign_test_one_sided(n_positive: int, m_nontie: int) -> float:
    """Exact symmetry-free one-sided binomial sign test `P(Bin(m, 0.5) >= n_positive)`."""
    m = int(m_nontie)
    k = int(n_positive)
    if m <= 0:
        return 1.0
    if k <= 0:
        return 1.0
    if k > m:
        return 0.0
    total_ways = sum(math.comb(m, r) for r in range(k, m + 1))
    return float(total_ways) / float(1 << m)


@dataclass(frozen=True)
class F1SignFlipResult:
    """Exact closed-tail F1 sign-flip & companion binomial sign test output."""

    n_pair: int
    n_tie: int
    m_nontie: int
    n_positive: int
    mu_all_pairs: float
    t_obs_nontie: float
    p_one_sided: float
    p_two_sided: float
    p_binomial_one_sided: float
    is_estimable: bool
    placeholder_p_used: bool
    method: str  # EXACT_ENUMERATION | MONTE_CARLO_SIGN_FLIP | NOT_ESTIMABLE_M0
    n_configurations: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_pair": int(self.n_pair),
            "n_tie": int(self.n_tie),
            "m_nontie": int(self.m_nontie),
            "n_positive": int(self.n_positive),
            "mu_all_pairs": None if math.isnan(self.mu_all_pairs) else float(self.mu_all_pairs),
            "t_obs_nontie": None if math.isnan(self.t_obs_nontie) else float(self.t_obs_nontie),
            "p_one_sided": float(self.p_one_sided),
            "p_two_sided": float(self.p_two_sided),
            "p_binomial_one_sided": float(self.p_binomial_one_sided),
            "is_estimable": bool(self.is_estimable),
            "placeholder_p_used": bool(self.placeholder_p_used),
            "method": self.method,
            "n_configurations": int(self.n_configurations),
        }


def exact_sign_flip_test(
    deltas: Sequence[float] | np.ndarray,
    *,
    tie_tol: float = F1_TIE_TOL,
    tail_eps: float = F1_CLOSED_TAIL_EPS,
    exact_max_m: int = F1_EXACT_ENUM_MAX_M,
    mc_reps: int = F1_MC_DEFAULT_REPS,
    seed_tokens: Sequence[object] = ("default",),
) -> F1SignFlipResult:
    """Execute Master §2.2 exact closed-tail one-sided sign-flip test + companion binomial sign test."""
    arr_all = np.asarray([float(x) for x in deltas if math.isfinite(float(x))], dtype=np.float64)
    n_pair = int(arr_all.size)
    if n_pair == 0:
        return F1SignFlipResult(
            n_pair=0,
            n_tie=0,
            m_nontie=0,
            n_positive=0,
            mu_all_pairs=float("nan"),
            t_obs_nontie=float("nan"),
            p_one_sided=1.0,
            p_two_sided=1.0,
            p_binomial_one_sided=1.0,
            is_estimable=False,
            placeholder_p_used=True,
            method="NOT_ESTIMABLE_M0",
            n_configurations=0,
        )

    mu_all = float(np.mean(arr_all))
    nontie = arr_all[np.abs(arr_all) >= float(tie_tol)]
    m = int(nontie.size)
    n_tie = n_pair - m

    if m == 0:
        return F1SignFlipResult(
            n_pair=n_pair,
            n_tie=n_tie,
            m_nontie=0,
            n_positive=0,
            mu_all_pairs=mu_all,
            t_obs_nontie=0.0,
            p_one_sided=1.0,
            p_two_sided=1.0,
            p_binomial_one_sided=1.0,
            is_estimable=False,
            placeholder_p_used=True,
            method="NOT_ESTIMABLE_M0",
            n_configurations=0,
        )

    n_pos = int(np.sum(nontie > 0.0))
    p_binom = exact_binomial_sign_test_one_sided(n_pos, m)

    # Scale the exact dyadic inputs to one integer denominator. The floor gives
    # the largest integer sum difference covered by the exact mean tolerance.
    fracs = [Fraction.from_float(float(x)) for x in nontie]
    exps = [f.denominator.bit_length() - 1 for f in fracs]
    max_k = max(exps)
    d_int = [f.numerator << (max_k - k) for f, k in zip(fracs, exps)]
    s_obs_int = sum(d_int)
    t_obs = float(Fraction(s_obs_int, m * (1 << max_k)))

    te_val = max(0.0, float(tail_eps))
    eps_frac = Fraction(1, 10**15) if te_val == F1_CLOSED_TAIL_EPS else Fraction(str(te_val))
    tol_int = (m * (1 << max_k) * eps_frac.numerator) // eps_frac.denominator
    thresh_1s = s_obs_int - tol_int
    thresh_2s = abs(s_obs_int) - tol_int

    if m <= int(exact_max_m):
        n_cfg = 1 << m
        sums = [0]
        for d_val in d_int:
            sums = [s - d_val for s in sums] + [s + d_val for s in sums]
        cnt_1s = sum(1 for s in sums if s >= thresh_1s)
        cnt_2s = sum(1 for s in sums if abs(s) >= thresh_2s)

        p_1s = float(cnt_1s) / float(n_cfg)
        p_2s = float(cnt_2s) / float(n_cfg)
        return F1SignFlipResult(
            n_pair=n_pair,
            n_tie=n_tie,
            m_nontie=m,
            n_positive=n_pos,
            mu_all_pairs=mu_all,
            t_obs_nontie=t_obs,
            p_one_sided=p_1s,
            p_two_sided=p_2s,
            p_binomial_one_sided=p_binom,
            is_estimable=True,
            placeholder_p_used=False,
            method="EXACT_ENUMERATION",
            n_configurations=n_cfg,
        )

    # Deterministic Monte Carlo fallback for m > exact_max_m strictly via make_numpy_rng("sign_flip_mc", ...)
    b_mc = max(1000, int(mc_reps))
    rng = make_numpy_rng("sign_flip_mc", *seed_tokens, f"m={m}", f"B={b_mc}")
    d_obj = np.asarray(d_int, dtype=object)
    chunk_size = 16384
    cnt_1s = 0
    cnt_2s = 0
    done = 0
    while done < b_mc:
        cur = min(chunk_size, b_mc - done)
        done += cur
        signs_obj = np.where(rng.integers(0, 2, size=(cur, m)) == 1, 1, -1).astype(object)
        sum_vals = signs_obj @ d_obj
        cnt_1s += sum(1 for s in sum_vals.tolist() if s >= thresh_1s)
        cnt_2s += sum(1 for s in sum_vals.tolist() if abs(s) >= thresh_2s)

    p_1s = float(1 + cnt_1s) / float(b_mc + 1)
    p_2s = float(1 + cnt_2s) / float(b_mc + 1)
    return F1SignFlipResult(
        n_pair=n_pair,
        n_tie=n_tie,
        m_nontie=m,
        n_positive=n_pos,
        mu_all_pairs=mu_all,
        t_obs_nontie=t_obs,
        p_one_sided=p_1s,
        p_two_sided=p_2s,
        p_binomial_one_sided=p_binom,
        is_estimable=True,
        placeholder_p_used=False,
        method="MONTE_CARLO_SIGN_FLIP",
        n_configurations=b_mc,
    )


def holm_bonferroni_full_family(
    raw_p_values: Sequence[float],
    *,
    family_size: Optional[int] = None,
) -> List[float]:
    """Exact step-down Holm-Bonferroni correction preserving the full `M_cand` family denominator.

    Non-estimable (`m == 0`) candidates MUST remain in `raw_p_values` as `1.0` placeholders
    (or if `family_size > len(raw_p_values)`, `family_size - len(raw_p_values)` implicit `1.0`
    placeholders are appended and the original-index slice is returned) so `M_cand` NEVER shrinks!
    """
    raw = [float(p) for p in raw_p_values]
    for p in raw:
        if math.isnan(p) or p < 0.0 or p > 1.0 + 1e-12:
            raise ValueError(f"Invalid p-value for Holm-Bonferroni: {p!r}")

    n_in = len(raw)
    if family_size is not None:
        m_fam = int(family_size)
        if m_fam < n_in:
            raise ValueError(f"family_size ({m_fam}) cannot be smaller than len(raw_p_values) ({n_in}).")
    else:
        m_fam = n_in

    if m_fam == 0:
        return []

    padded = list(raw) + [1.0] * (m_fam - n_in)
    order = sorted(range(m_fam), key=lambda idx: (padded[idx], idx))
    adj_full = [0.0] * m_fam
    running_max = 0.0
    for rank, orig_idx in enumerate(order):
        mult = float(m_fam - rank)
        val = min(1.0, mult * padded[orig_idx])
        running_max = max(running_max, val)
        adj_full[orig_idx] = running_max
    return adj_full[:n_in]


@dataclass(frozen=True)
class F2MultiplicativeResult:
    """Exact Master §2.2 multiplicative F2 quartet evaluation (100% ties retained)."""

    n_quartet: int
    f2_status: str  # F2_PASS | F2_FAIL | F2_NE
    f2_passed: Optional[bool]  # True | False | None (when F2_NE)
    f2_tumor_nonpositive: bool
    f2_fail_reason: str  # "" | F2_FAIL_TUMOR_DIRECTION_NONPOSITIVE_IN_Q | F2_BG_CRITERION_NOT_MET | F2_NE_LT_3_QUARTETS
    failed_subclauses: Tuple[str, ...]
    sum_dt: float
    median_dt: float
    n_dt_gt_abs_dn: int
    frac_dt_gt_abs_dn: float
    sum_abs_dn: float
    bg_ratio: float
    n_ties_retained: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_quartet": int(self.n_quartet),
            "f2_status": self.f2_status,
            "f2_passed": self.f2_passed,
            "f2_tumor_nonpositive": bool(self.f2_tumor_nonpositive),
            "f2_fail_reason": self.f2_fail_reason,
            "failed_subclauses": list(self.failed_subclauses),
            "sum_dt": None if math.isnan(self.sum_dt) else float(self.sum_dt),
            "median_dt": None if math.isnan(self.median_dt) else float(self.median_dt),
            "n_dt_gt_abs_dn": int(self.n_dt_gt_abs_dn),
            "frac_dt_gt_abs_dn": None if math.isnan(self.frac_dt_gt_abs_dn) else float(self.frac_dt_gt_abs_dn),
            "sum_abs_dn": None if math.isnan(self.sum_abs_dn) else float(self.sum_abs_dn),
            "bg_ratio": None if math.isnan(self.bg_ratio) else float(self.bg_ratio),
            "n_ties_retained": int(self.n_ties_retained),
        }


def evaluate_f2_quartets(
    q_dt: Sequence[float] | np.ndarray,
    q_dn: Sequence[float] | np.ndarray,
    *,
    min_quartets: int = F2_MIN_QUARTETS,
    max_bg_ratio: float = F2_MAX_BG_RATIO,
    tie_tol: float = F1_TIE_TOL,
) -> F2MultiplicativeResult:
    """Evaluate exact Master §2.2 multiplicative F2 criterion on quartet `(D_T, D_N)` vectors (ties retained!)."""
    dt_arr = np.asarray(q_dt, dtype=np.float64).ravel()
    dn_arr = np.asarray(q_dn, dtype=np.float64).ravel()
    if dt_arr.shape != dn_arr.shape:
        raise ValueError(f"q_dt shape {dt_arr.shape} != q_dn shape {dn_arr.shape}")

    valid = np.isfinite(dt_arr) & np.isfinite(dn_arr)
    dt_v = dt_arr[valid]
    dn_v = dn_arr[valid]
    n_q = int(dt_v.size)
    n_ties = int(np.sum(np.abs(dt_v) < float(tie_tol)))

    if n_q < int(min_quartets):
        return F2MultiplicativeResult(
            n_quartet=n_q,
            f2_status=F2_STATUS_NE,
            f2_passed=None,
            f2_tumor_nonpositive=False,
            f2_fail_reason=F2_FAIL_REASON_NE_LT3,
            failed_subclauses=(f"N_QUARTET_LT_{min_quartets}",),
            sum_dt=float(np.sum(dt_v)) if n_q > 0 else float("nan"),
            median_dt=float(np.median(dt_v)) if n_q > 0 else float("nan"),
            n_dt_gt_abs_dn=int(np.sum(dt_v > np.abs(dn_v))) if n_q > 0 else 0,
            frac_dt_gt_abs_dn=(float(np.sum(dt_v > np.abs(dn_v))) / float(n_q)) if n_q > 0 else float("nan"),
            sum_abs_dn=float(np.sum(np.abs(dn_v))) if n_q > 0 else float("nan"),
            bg_ratio=float("nan"),
            n_ties_retained=n_ties,
        )

    sum_dt = float(np.sum(dt_v))
    med_dt = float(np.median(dt_v))
    abs_dn = np.abs(dn_v)
    n_gt = int(np.sum(dt_v > abs_dn))
    frac_gt = float(n_gt) / float(n_q)
    sum_abs_dn = float(np.sum(abs_dn))
    bg_ratio = (sum_abs_dn / sum_dt) if sum_dt > 0.0 else float("nan")

    failed: List[str] = []
    cond_sum_pos = sum_dt > 0.0
    cond_med_pos = med_dt > 0.0
    cond_maj = n_gt > (0.5 * float(n_q))
    cond_bg = (sum_dt > 0.0) and (sum_abs_dn < float(max_bg_ratio) * sum_dt)

    if not cond_sum_pos:
        failed.append("SUM_DT_NONPOSITIVE")
    if not cond_med_pos:
        failed.append("MEDIAN_DT_NONPOSITIVE")
    if not cond_maj:
        failed.append("FRAC_DT_GT_ABS_DN_LE_50PCT")
    if not cond_bg:
        failed.append("SUM_ABS_DN_GE_50PCT_SUM_DT")

    if not failed:
        return F2MultiplicativeResult(
            n_quartet=n_q,
            f2_status=F2_STATUS_PASS,
            f2_passed=True,
            f2_tumor_nonpositive=False,
            f2_fail_reason="",
            failed_subclauses=(),
            sum_dt=sum_dt,
            median_dt=med_dt,
            n_dt_gt_abs_dn=n_gt,
            frac_dt_gt_abs_dn=frac_gt,
            sum_abs_dn=sum_abs_dn,
            bg_ratio=bg_ratio,
            n_ties_retained=n_ties,
        )

    tumor_nonpos = (not cond_sum_pos) or (not cond_med_pos)
    reason = F2_FAIL_REASON_TUMOR_NONPOS if tumor_nonpos else F2_FAIL_REASON_BG_CRITERION
    return F2MultiplicativeResult(
        n_quartet=n_q,
        f2_status=F2_STATUS_FAIL,
        f2_passed=False,
        f2_tumor_nonpositive=tumor_nonpos,
        f2_fail_reason=reason,
        failed_subclauses=tuple(failed),
        sum_dt=sum_dt,
        median_dt=med_dt,
        n_dt_gt_abs_dn=n_gt,
        frac_dt_gt_abs_dn=frac_gt,
        sum_abs_dn=sum_abs_dn,
        bg_ratio=bg_ratio,
        n_ties_retained=n_ties,
    )


__all__ = [
    "F1SignFlipResult",
    "F1_CLOSED_TAIL_EPS",
    "F1_EXACT_ENUM_MAX_M",
    "F1_MC_DEFAULT_REPS",
    "F1_TIE_TOL",
    "F2MultiplicativeResult",
    "F2_FAIL_REASON_BG_CRITERION",
    "F2_FAIL_REASON_NE_LT3",
    "F2_FAIL_REASON_TUMOR_NONPOS",
    "F2_MAX_BG_RATIO",
    "F2_MIN_QUARTETS",
    "F2_STATUS_FAIL",
    "F2_STATUS_NE",
    "F2_STATUS_PASS",
    "evaluate_f2_quartets",
    "exact_binomial_sign_test_one_sided",
    "exact_sign_flip_test",
    "holm_bonferroni_full_family",
]

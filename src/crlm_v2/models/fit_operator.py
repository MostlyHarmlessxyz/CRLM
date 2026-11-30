"""Unified training operator `fit(T) -> Predictor_T` shared verbatim by M4 and M5.

Implements V2.7 Master Specification §1.3 (items 1, 3, 4, 5) & Part 04 §3.2-3.3:
1. Splits donor set T deterministically into K=5 inner folds {V_1..V_5} FIRST (preserving
   `donor_splits.json` inner folds when provided, or deterministic clinical stratified K-fold).
2. Enforces per-inner-fold & merged OOF dual-class hard gate (`MODEL_NE_DEGENERATE_INNER_OR_OOF`).
3. Inside each inner fold k independently, fits G_tr(T_k) and encoder strictly on T_k = T \\ V_k
   (ZERO access to V_k feature tables or matrices!).
4. Exact 7-set zero-safe `SafeMean` losses (L_cls, L_pair, L_bg_shift = P_norm + C_norm,
   single/dual-organ lesion-level L_bg_hinge = softplus(s + 0.5), L_bg_excess,
   normalized R_ent with lambda_ent=0.05, lambda_l2 * ||theta||_2^2), full-fold gradient step,
   cosine annealing S=200 steps.
5. 32-grid Gamma = {0.25, 0.50}^3 x {0.0, 0.25} x {1e-3, 1e-2} -> hard Sens_LM_oof(s>=0) >= 0.50
   feasibility filter -> minimize J(gamma) -> exact deterministic tie-break
   `(-lambda_l2, lambda_excess, lambda_hinge, lambda_shift, lambda_pair)` within 1e-9.
6. Shared weighted regularized Platt (a_T in [0.05, 20.0], c_T in [-10, 10], reg 1e-3*((a-1)^2+c^2),
   sd < 1e-8 fallback a=0, c=logit(y_bar_wt)) + dual frozen working points (`tau_raw_0 = 0.0` AND
   `tau_raw_sens75(T)` achieving >= 75% weighted OOF LM sensitivity).
7. Deployment inference enforcing ALL 5 member coverage gates, `model.eval()`,
   `torch.inference_mode()`, FP32, `allow_tf32=False`, returning `s_bar`, `p_T`, `y_hat_0`,
   `y_hat_sens75`, additive cell contributions, and exact gene attributions!
"""

from __future__ import annotations

import hashlib
import itertools
import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize

from crlm_v2.encoders.fold_pca import (
    BagExpressionInput,
    FoldPCAEncoder,
    PCA_DEFAULT_N_COMPONENTS,
    PCA_DEFAULT_N_HVG,
    PCABagTransformResult,
    compute_inner_fold_train_axis,
)
from crlm_v2.encoders.lazy_mmap_cache import LazyMmapEmbeddingCache
from crlm_v2.encoders.scgpt_deterministic import ScGPTDeterministicEncoder
from crlm_v2.infra.determinism import (
    configure_deterministic_fp32,
    enforce_eval_inference_mode,
    make_numpy_rng,
    make_torch_rng,
)
from crlm_v2.models.paired_bg_mil import (
    BaseCRLMModel,
    DEFAULT_ATTN_DIM,
    DEFAULT_DROPOUT,
    DEFAULT_PROJ_DIM,
    build_mil_model,
)
from crlm_v2.splits.donor_splitter import stratified_donor_kfold


MODEL_STATUS_OK = "OK"
MODEL_STATUS_DEGENERATE = "MODEL_NE_DEGENERATE_INNER_OR_OOF"

SENS_FEASIBILITY_MIN: float = 0.50
TARGET_MATCHED_SENS: float = 0.75
GAMMA_TIE_TOL: float = 1e-9
LAMBDA_ENT_DEFAULT: float = 0.05
DEFAULT_TRAIN_STEPS: int = 200
DEFAULT_LR: float = 1e-2
DEFAULT_ETA_MIN: float = 1e-4


@dataclass(frozen=True)
class HyperparamGamma:
    """Explicit 5-tuple hyperparameter configuration for PairedBgMIL & ablation baselines."""

    lambda_pair: float
    lambda_shift: float
    lambda_hinge: float
    lambda_excess: float
    lambda_l2: float

    def tie_break_key(self) -> Tuple[float, float, float, float, float]:
        """Canonical V2.7 lexicographic tie-break key (Master Spec §1.3 item 4)."""
        return (
            -float(self.lambda_l2),
            float(self.lambda_excess),
            float(self.lambda_hinge),
            float(self.lambda_shift),
            float(self.lambda_pair),
        )

    def to_dict(self) -> Dict[str, float]:
        return {
            "lambda_pair": float(self.lambda_pair),
            "lambda_shift": float(self.lambda_shift),
            "lambda_hinge": float(self.lambda_hinge),
            "lambda_excess": float(self.lambda_excess),
            "lambda_l2": float(self.lambda_l2),
        }

    def tag(self) -> str:
        return (
            f"p{self.lambda_pair:g}_s{self.lambda_shift:g}_h{self.lambda_hinge:g}_"
            f"e{self.lambda_excess:g}_l2{self.lambda_l2:g}"
        )


def build_default_grid(model_name: str) -> List[HyperparamGamma]:
    """Return canonical hyperparameter grid for `model_name`."""
    if model_name in {"PairedBgMIL", "PairedBgMIL-PanImmune"}:
        # Exact 32-grid: {0.25, 0.50}^3 x {0.0, 0.25} x {1e-3, 1e-2}
        return [
            HyperparamGamma(lp, ls, lh, le, l2)
            for lp, ls, lh, le, l2 in itertools.product(
                (0.25, 0.50),
                (0.25, 0.50),
                (0.25, 0.50),
                (0.0, 0.25),
                (1e-3, 1e-2),
            )
        ]
    if model_name in {"Paired-ABMIL", "PairedMLP"}:
        return [
            HyperparamGamma(lp, 0.0, 0.0, 0.0, l2)
            for lp, l2 in itertools.product((0.25, 0.50), (1e-3, 1e-2))
        ]
    # MeanPool-Linear, Linear-ABMIL, Gated-ABMIL
    return [HyperparamGamma(0.0, 0.0, 0.0, 0.0, l2) for l2 in (1e-3, 1e-2)]


DEFAULT_PAIRED_BGMIL_GRID: Tuple[HyperparamGamma, ...] = tuple(build_default_grid("PairedBgMIL"))


@dataclass(frozen=True)
class BagMeta:
    """Minimal clinical metadata for one bag needed by loss/OOF/Platt computations."""

    bag_key: str
    cohort_id: str
    donor_uid: str
    tissue_type: str  # "PT" | "LM" | "NC" | "NL"
    lesion_uid: str
    library_uid: str
    lineage: str


def _bag_meta(bag: BagExpressionInput | BagMeta) -> BagMeta:
    if isinstance(bag, BagMeta):
        return bag
    return BagMeta(
        bag_key=bag.bag_key,
        cohort_id=bag.cohort_id,
        donor_uid=bag.donor_uid,
        tissue_type=bag.tissue_type,
        lesion_uid=bag.lesion_uid,
        library_uid=bag.library_uid,
        lineage=bag.lineage,
    )


def compute_lesion_weights(metas: Sequence[BagMeta]) -> np.ndarray:
    """Compute exact Task A hierarchical tumor lesion weights w_{i,t,l} = 1 / (|D_tum| * |T_i| * |L_{i,t}|).

    Normal bags receive weight 0.0. Sum of weights over tumor bags equals 1.0 whenever |D_tum| > 0.
    """
    by_donor_tissue: Dict[str, Dict[str, List[int]]] = {}
    for idx, m in enumerate(metas):
        if m.tissue_type in {"PT", "LM"}:
            by_donor_tissue.setdefault(m.donor_uid, {}).setdefault(m.tissue_type, []).append(idx)

    weights = np.zeros(len(metas), dtype=np.float64)
    n_d_tum = len(by_donor_tissue)
    if n_d_tum == 0:
        return weights

    for donor, tmap in by_donor_tissue.items():
        n_t_i = len(tmap)
        for tissue, idx_list in tmap.items():
            n_l = len(idx_list)
            w = 1.0 / (float(n_d_tum) * float(n_t_i) * float(n_l))
            for idx in idx_list:
                weights[idx] = w
    return weights


def _safe_mean_tensors(items: Sequence[torch.Tensor], ref: torch.Tensor) -> torch.Tensor:
    if not items:
        return ref.new_zeros(())
    return torch.stack(list(items), dim=0).mean()


def compute_paired_bg_mil_losses(
    logits: torch.Tensor,
    metas: Sequence[BagMeta],
    *,
    gamma: HyperparamGamma,
    entropy_penalties: Optional[torch.Tensor] = None,
    l2_penalty: Optional[torch.Tensor] = None,
    lambda_ent: float = LAMBDA_ENT_DEFAULT,
    use_entropy: bool = True,
    compute_diag: bool = True,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Exact 7-set zero-safe `SafeMean` loss formulation (Master Spec §1.3 item 3).

    Returns `(total_loss_tensor, diagnostics_dict)` with ZERO NaN even when any subset
    (P_norm, C_norm, D_NC, D_NL, Q_tr, P_tum) is empty!
    """
    n_bags = len(metas)
    if int(logits.shape[0]) != n_bags:
        raise ValueError(f"logits length ({logits.shape[0]}) != len(metas) ({n_bags})")

    # Group indices by donor -> tissue -> [bag_idx]
    by_donor: Dict[str, Dict[str, List[int]]] = {}
    donor_cohort: Dict[str, str] = {}
    for idx, m in enumerate(metas):
        by_donor.setdefault(m.donor_uid, {}).setdefault(m.tissue_type, []).append(idx)
        donor_cohort[m.donor_uid] = m.cohort_id

    donors_sorted = sorted(by_donor.keys())

    # 1. L_cls over D_tum (strictly hierarchical equal donor -> equal tumor tissue -> equal lesion)
    cls_donor_terms: List[torch.Tensor] = []
    d_tum_list: List[str] = []
    for d in donors_sorted:
        tmap = by_donor[d]
        tum_tissues = [t for t in ("PT", "LM") if t in tmap]
        if not tum_tissues:
            continue
        d_tum_list.append(d)
        tissue_losses: List[torch.Tensor] = []
        for t in tum_tissues:
            idxs = tmap[t]
            y_val = 1.0 if t == "LM" else 0.0
            s_vec = logits[idxs]
            y_vec = torch.full_like(s_vec, y_val)
            tissue_losses.append(F.binary_cross_entropy_with_logits(s_vec, y_vec, reduction="mean"))
        cls_donor_terms.append(torch.stack(tissue_losses, dim=0).mean())
    l_cls = _safe_mean_tensors(cls_donor_terms, logits)

    # Precompute donor tissue mean raw scores s_bar_{i,t}
    s_bar: Dict[Tuple[str, str], torch.Tensor] = {}
    for d in donors_sorted:
        for t, idxs in by_donor[d].items():
            s_bar[(d, t)] = torch.mean(logits[idxs])

    # 2. L_pair over P_tum
    pair_terms: List[torch.Tensor] = []
    p_tum_list: List[str] = []
    for d in donors_sorted:
        tmap = by_donor[d]
        if "PT" in tmap and "LM" in tmap:
            p_tum_list.append(d)
            d_t = s_bar[(d, "LM")] - s_bar[(d, "PT")]
            pair_terms.append(F.softplus(1.0 - d_t))
    l_pair = _safe_mean_tensors(pair_terms, logits)

    # 3. L_bg_shift = SafeMean(P_norm, (s_NL - s_NC)^2) + SafeMean(C_norm, (mu_{c,NL} - mu_{c,NC})^2)
    p_norm_terms: List[torch.Tensor] = []
    p_norm_list: List[str] = []
    d_nc_list: List[str] = []
    d_nl_list: List[str] = []
    cohorts_nc: Dict[str, List[torch.Tensor]] = {}
    cohorts_nl: Dict[str, List[torch.Tensor]] = {}

    for d in donors_sorted:
        tmap = by_donor[d]
        c_id = donor_cohort[d]
        has_nc = "NC" in tmap
        has_nl = "NL" in tmap
        if has_nc:
            d_nc_list.append(d)
            cohorts_nc.setdefault(c_id, []).append(s_bar[(d, "NC")])
        if has_nl:
            d_nl_list.append(d)
            cohorts_nl.setdefault(c_id, []).append(s_bar[(d, "NL")])
        if has_nc and has_nl:
            p_norm_list.append(d)
            diff_n = s_bar[(d, "NL")] - s_bar[(d, "NC")]
            p_norm_terms.append(diff_n * diff_n)

    l_bg_shift_paired = _safe_mean_tensors(p_norm_terms, logits)

    c_norm_cohorts = sorted(set(cohorts_nc.keys()) & set(cohorts_nl.keys()))
    c_norm_terms: List[torch.Tensor] = []
    for c_id in c_norm_cohorts:
        mu_nc = torch.stack(cohorts_nc[c_id], dim=0).mean()
        mu_nl = torch.stack(cohorts_nl[c_id], dim=0).mean()
        diff_c = mu_nl - mu_nc
        c_norm_terms.append(diff_c * diff_c)
    l_bg_shift_cohort = _safe_mean_tensors(c_norm_terms, logits)
    l_bg_shift = l_bg_shift_paired + l_bg_shift_cohort

    # 4. Lesion-level single/dual-organ compatible normal hinge L_bg_hinge
    # phi_norm(i, t) = mean_{l in L_{i,t}} softplus(s_{i,t,l} + 0.5)
    nc_hinge_terms: List[torch.Tensor] = [
        torch.mean(F.softplus(logits[by_donor[d]["NC"]] + 0.5)) for d in d_nc_list
    ]
    nl_hinge_terms: List[torch.Tensor] = [
        torch.mean(F.softplus(logits[by_donor[d]["NL"]] + 0.5)) for d in d_nl_list
    ]
    if nc_hinge_terms and nl_hinge_terms:
        l_bg_hinge = 0.5 * (
            _safe_mean_tensors(nc_hinge_terms, logits) + _safe_mean_tensors(nl_hinge_terms, logits)
        )
    elif nc_hinge_terms:
        l_bg_hinge = _safe_mean_tensors(nc_hinge_terms, logits)
    elif nl_hinge_terms:
        l_bg_hinge = _safe_mean_tensors(nl_hinge_terms, logits)
    else:
        l_bg_hinge = logits.new_zeros(())

    # 5. L_bg_excess over Q_tr
    q_terms: List[torch.Tensor] = []
    q_list: List[str] = []
    for d in donors_sorted:
        tmap = by_donor[d]
        if "PT" in tmap and "LM" in tmap and "NC" in tmap and "NL" in tmap:
            q_list.append(d)
            d_t = s_bar[(d, "LM")] - s_bar[(d, "PT")]
            d_n = s_bar[(d, "NL")] - s_bar[(d, "NC")]
            q_terms.append(F.softplus(0.5 - d_t + torch.abs(d_n)))
    l_bg_excess = _safe_mean_tensors(q_terms, logits)

    # 6. Normalized attention entropy penalty R_ent over all bags in B_tr
    if use_entropy and entropy_penalties is not None and int(entropy_penalties.numel()) > 0:
        r_ent = torch.mean(entropy_penalties)
    else:
        r_ent = logits.new_zeros(())

    # 7. Explicit L2 penalty ||theta||_2^2
    l2_term = l2_penalty if l2_penalty is not None else logits.new_zeros(())

    total_loss = (
        l_cls
        + float(gamma.lambda_pair) * l_pair
        + float(gamma.lambda_shift) * l_bg_shift
        + float(gamma.lambda_hinge) * l_bg_hinge
        + float(gamma.lambda_excess) * l_bg_excess
        + (float(lambda_ent) * r_ent if use_entropy else 0.0)
        + float(gamma.lambda_l2) * l2_term
    )

    if not compute_diag:
        return total_loss, {}

    diag: Dict[str, Any] = {
        "n_D_tum": len(d_tum_list),
        "n_P_tum": len(p_tum_list),
        "n_P_norm": len(p_norm_list),
        "n_C_norm": len(c_norm_cohorts),
        "c_norm_cohorts": c_norm_cohorts,
        "n_D_NC": len(d_nc_list),
        "n_D_NL": len(d_nl_list),
        "n_Q": len(q_list),
        "L_cls": float(l_cls.detach().cpu().item()),
        "L_pair": float(l_pair.detach().cpu().item()),
        "L_bg_shift": float(l_bg_shift.detach().cpu().item()),
        "L_bg_shift_paired": float(l_bg_shift_paired.detach().cpu().item()),
        "L_bg_shift_cohort": float(l_bg_shift_cohort.detach().cpu().item()),
        "L_bg_hinge": float(l_bg_hinge.detach().cpu().item()),
        "L_bg_excess": float(l_bg_excess.detach().cpu().item()),
        "R_ent": float(r_ent.detach().cpu().item()),
        "L_l2": float(l2_term.detach().cpu().item()),
        "L_total": float(total_loss.detach().cpu().item()),
    }
    return total_loss, diag


@dataclass(frozen=True)
class GridCandidateEval:
    gamma: HyperparamGamma
    sens_lm_oof: float
    pos_rate_norm_oof: float
    l_cls_oof: float
    l_pair_oof: float
    l_bg_shift_oof: float
    j_score: float
    feasible_sens50: bool


def evaluate_oof_metrics_for_gamma(
    gamma: HyperparamGamma,
    oof_scores: np.ndarray,
    oof_metas: Sequence[BagMeta],
) -> GridCandidateEval:
    """Compute OOF Sens_LM(s>=0), PosRate_norm(s>=0), and selection objective J(gamma)."""
    scores_t = torch.tensor(np.asarray(oof_scores, dtype=np.float64), dtype=torch.float64)
    _, diag = compute_paired_bg_mil_losses(
        scores_t,
        oof_metas,
        gamma=HyperparamGamma(1.0, 1.0, 1.0, 1.0, 0.0),
        use_entropy=False,
    )

    weights = compute_lesion_weights(oof_metas)
    lm_mask = np.asarray([m.tissue_type == "LM" for m in oof_metas], dtype=bool)
    lm_w_sum = float(np.sum(weights[lm_mask]))
    if lm_w_sum > 0.0:
        sens_lm = float(np.sum(weights[lm_mask] * (oof_scores[lm_mask] >= 0.0)) / lm_w_sum)
    else:
        sens_lm = 0.0

    # Normal positive rate at s >= 0 (single/dual-organ safe donor-averaged, matching L_bg_hinge)
    by_donor: Dict[str, Dict[str, List[float]]] = {}
    for sc, m in zip(oof_scores, oof_metas):
        if m.tissue_type in {"NC", "NL"}:
            by_donor.setdefault(m.donor_uid, {}).setdefault(m.tissue_type, []).append(1.0 if float(sc) >= 0.0 else 0.0)
    nc_rates = [float(np.mean(tmap["NC"])) for tmap in by_donor.values() if "NC" in tmap]
    nl_rates = [float(np.mean(tmap["NL"])) for tmap in by_donor.values() if "NL" in tmap]
    if nc_rates and nl_rates:
        pos_norm = 0.5 * (float(np.mean(nc_rates)) + float(np.mean(nl_rates)))
    elif nc_rates:
        pos_norm = float(np.mean(nc_rates))
    elif nl_rates:
        pos_norm = float(np.mean(nl_rates))
    else:
        pos_norm = 0.0

    j_val = (
        float(diag["L_cls"])
        + 0.25 * float(diag["L_pair"])
        + 0.25 * float(diag["L_bg_shift"])
        + 0.25 * pos_norm
    )
    return GridCandidateEval(
        gamma=gamma,
        sens_lm_oof=sens_lm,
        pos_rate_norm_oof=pos_norm,
        l_cls_oof=float(diag["L_cls"]),
        l_pair_oof=float(diag["L_pair"]),
        l_bg_shift_oof=float(diag["L_bg_shift"]),
        j_score=j_val,
        feasible_sens50=bool(sens_lm >= SENS_FEASIBILITY_MIN - 1e-12),
    )


def select_hyperparameter_from_oof(
    candidates: Sequence[GridCandidateEval],
    *,
    sens_floor: float = SENS_FEASIBILITY_MIN,
    tie_tol: float = GAMMA_TIE_TOL,
) -> Tuple[GridCandidateEval, bool]:
    """Hard Sens_LM_oof >= 0.50 feasibility filter -> min J(gamma) -> exact tie-break (Master Spec §1.3 item 4).

    Returns `(selected_candidate, used_sens_fallback)`.
    """
    if not candidates:
        raise ValueError("Cannot select hyperparameter from empty candidate list.")

    feasible = [c for c in candidates if c.sens_lm_oof >= sens_floor - 1e-12]
    used_fallback = False
    if not feasible:
        used_fallback = True
        max_sens = max(c.sens_lm_oof for c in candidates)
        feasible = [c for c in candidates if c.sens_lm_oof >= max_sens - 1e-12]

    j_min = min(c.j_score for c in feasible)
    tied = [c for c in feasible if c.j_score <= j_min + tie_tol]
    best = min(tied, key=lambda c: c.gamma.tie_break_key())
    return best, used_fallback


@dataclass(frozen=True)
class PlattCalibrator:
    """Shared weighted regularized Platt calibrator `(a_T, c_T)`."""

    a: float
    c: float
    used_degenerate_sd_fallback: bool
    oof_score_sd: float
    weighted_pos_rate: float

    def predict_proba(self, raw_score: float | np.ndarray) -> float | np.ndarray:
        z = self.a * np.asarray(raw_score, dtype=np.float64) + self.c
        z_clip = np.clip(z, -60.0, 60.0)
        p = 1.0 / (1.0 + np.exp(-z_clip))
        if np.ndim(raw_score) == 0:
            return float(p)
        return p

    def to_dict(self) -> Dict[str, Any]:
        return {
            "a": float(self.a),
            "c": float(self.c),
            "used_degenerate_sd_fallback": bool(self.used_degenerate_sd_fallback),
            "oof_score_sd": float(self.oof_score_sd),
            "weighted_pos_rate": float(self.weighted_pos_rate),
        }


def fit_regularized_platt(
    scores: np.ndarray,
    y_true: np.ndarray,
    weights: np.ndarray,
    *,
    a_bounds: Tuple[float, float] = (0.05, 20.0),
    c_bounds: Tuple[float, float] = (-10.0, 10.0),
    reg_weight: float = 1e-3,
    sd_eps: float = 1e-8,
) -> PlattCalibrator:
    """Fit shared weighted regularized Platt calibrator (Master Spec §1.3 item 4)."""
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = np.asarray(y_true, dtype=np.float64).reshape(-1)
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    if s.size == 0 or np.sum(w) <= 0.0:
        raise ValueError("Cannot fit Platt calibrator on empty or zero-weight OOF tumor set.")
    w = w / np.sum(w)
    y_bar = float(np.sum(w * y))
    if not (0.0 < y_bar < 1.0):
        raise ValueError(f"Platt requires dual classes in OOF tumor set; got weighted_pos_rate={y_bar}")

    sd = float(np.std(s))
    if sd < sd_eps:
        c_fb = float(math.log(y_bar / (1.0 - y_bar)))
        return PlattCalibrator(
            a=0.0,
            c=c_fb,
            used_degenerate_sd_fallback=True,
            oof_score_sd=sd,
            weighted_pos_rate=y_bar,
        )

    def _obj_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
        a_val, c_val = float(params[0]), float(params[1])
        z = a_val * s + c_val
        # Numerically stable BCE: log(1 + exp(z)) - y*z = logaddexp(0, z) - y*z
        loss_vec = np.logaddexp(0.0, z) - y * z
        reg = reg_weight * ((a_val - 1.0) ** 2 + c_val ** 2)
        val = float(np.sum(w * loss_vec) + reg)

        p = 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))
        diff = w * (p - y)
        grad_a = float(np.sum(diff * s) + 2.0 * reg_weight * (a_val - 1.0))
        grad_c = float(np.sum(diff) + 2.0 * reg_weight * c_val)
        return val, np.asarray([grad_a, grad_c], dtype=np.float64)

    res = minimize(
        _obj_and_grad,
        x0=np.asarray([1.0, 0.0], dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        bounds=[a_bounds, c_bounds],
        options={"ftol": 1e-14, "gtol": 1e-12, "maxiter": 500},
    )
    a_hat = float(np.clip(res.x[0], a_bounds[0], a_bounds[1]))
    c_hat = float(np.clip(res.x[1], c_bounds[0], c_bounds[1]))
    return PlattCalibrator(
        a=a_hat,
        c=c_hat,
        used_degenerate_sd_fallback=False,
        oof_score_sd=sd,
        weighted_pos_rate=y_bar,
    )


def compute_oof_matched_sensitivity_threshold(
    scores: np.ndarray,
    y_true: np.ndarray,
    weights: np.ndarray,
    *,
    target_sens: float = TARGET_MATCHED_SENS,
) -> Tuple[float, float]:
    """Compute maximum raw score threshold tau achieving weighted LM sensitivity >= target_sens (75%).

    Returns `(tau_raw_sens75, achieved_oof_sens)`.
    """
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = np.asarray(y_true, dtype=np.float64).reshape(-1)
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    lm_mask = y >= 0.5
    if not np.any(lm_mask) or float(np.sum(w[lm_mask])) <= 0.0:
        raise ValueError("Cannot compute OOF matched-sensitivity threshold without positive LM bags.")

    lm_scores = s[lm_mask]
    lm_weights = w[lm_mask] / float(np.sum(w[lm_mask]))

    unique_desc = np.unique(lm_scores)[::-1]
    for cand in unique_desc:
        sens = float(np.sum(lm_weights[lm_scores >= cand]))
        if sens >= target_sens - 1e-12:
            return float(cand), sens
    min_s = float(np.min(lm_scores))
    return min_s, 1.0


def _build_inner_splits_for_T(
    bags_T: Sequence[BagExpressionInput],
    *,
    n_inner: int = 5,
    inner_splits: Optional[Sequence[Tuple[Sequence[str], Sequence[str]]]] = None,
) -> List[Tuple[List[str], List[str]]]:
    """Resolve K=5 inner donor folds strictly from clinical metadata (ZERO expression inspection)."""
    donors_T = sorted({b.donor_uid for b in bags_T})
    donors_set = set(donors_T)

    if inner_splits is not None:
        resolved: List[Tuple[List[str], List[str]]] = []
        covered_val: set[str] = set()
        for fold_i, (tr_d, va_d) in enumerate(inner_splits):
            tr_raw = set(tr_d)
            va_raw = set(va_d)
            if tr_raw & va_raw:
                raise ValueError(f"Provided inner_splits fold {fold_i} has overlapping train and val donors!")
            tr_clean = sorted(tr_raw & donors_set)
            va_clean = sorted(va_raw & donors_set)
            tr_clean_set = set(tr_clean)
            va_clean_set = set(va_clean)
            if not va_clean_set or not tr_clean_set:
                raise ValueError(
                    f"Provided inner_splits fold {fold_i} has empty train ({len(tr_clean)}) or val ({len(va_clean)}) set!"
                )
            if tr_clean_set != (donors_set - va_clean_set):
                raise ValueError(
                    f"Provided inner_splits fold {fold_i} train set does not equal T \\ V_k!"
                )
            if covered_val & va_clean_set:
                raise ValueError(
                    f"Provided inner_splits validation folds are not pairwise disjoint (duplicate donors in fold {fold_i})!"
                )
            covered_val.update(va_clean_set)
            resolved.append((tr_clean, va_clean))
        if len(resolved) != n_inner:
            raise ValueError(f"Expected {n_inner} inner folds, got {len(resolved)}")
        if covered_val != donors_set:
            missing = sorted(donors_set - covered_val)
            raise ValueError(
                f"Provided inner_splits validation folds do not partition all donors in T (missing {len(missing)}: {missing[:5]})!"
            )
        return resolved

    # Deterministic clinical stratification matching donor_splitter.py
    donor_summary: Dict[str, Dict[str, Any]] = {}
    for d in donors_T:
        d_bags = [b for b in bags_T if b.donor_uid == d]
        tissues = {b.tissue_type for b in d_bags}
        has_pt = "PT" in tissues
        has_lm = "LM" in tissues
        has_nc = "NC" in tissues
        has_nl = "NL" in tissues
        donor_summary[d] = {
            "cohort_id": d_bags[0].cohort_id,
            "has_PT": has_pt,
            "has_LM": has_lm,
            "has_NC": has_nc,
            "has_NL": has_nl,
            "is_tumor_pair": has_pt and has_lm,
            "is_normal_pair": has_nc and has_nl,
            "is_quartet": has_pt and has_lm and has_nc and has_nl,
        }

    donors_sha = hashlib.sha256("\n".join(donors_T).encode("utf-8")).hexdigest()
    rng = make_numpy_rng("donor_splits", "fit_T_inner_v1", donors_sha)
    val_folds = stratified_donor_kfold(donors_T, donor_summary, n_splits=n_inner, rng=rng)
    out: List[Tuple[List[str], List[str]]] = []
    for va in val_folds:
        va_set = set(va)
        tr = sorted(donors_set - va_set)
        out.append((tr, sorted(va)))
    return out


def _check_dual_class_gate(
    bags_T: Sequence[BagExpressionInput],
    inner_folds: Sequence[Tuple[Sequence[str], Sequence[str]]],
) -> Tuple[bool, Dict[str, Any]]:
    """Enforce Master Spec §1.3 item 1: ALL 5 inner train sets T_k AND merged OOF have >=1 PT & >=1 LM."""
    per_fold_counts: List[Dict[str, int]] = []
    oof_pt = 0
    oof_lm = 0
    all_ok = True

    for k, (tr_donors, va_donors) in enumerate(inner_folds):
        tr_set = set(tr_donors)
        va_set = set(va_donors)
        tr_pt = sum(1 for b in bags_T if b.donor_uid in tr_set and b.tissue_type == "PT")
        tr_lm = sum(1 for b in bags_T if b.donor_uid in tr_set and b.tissue_type == "LM")
        va_pt = sum(1 for b in bags_T if b.donor_uid in va_set and b.tissue_type == "PT")
        va_lm = sum(1 for b in bags_T if b.donor_uid in va_set and b.tissue_type == "LM")
        oof_pt += va_pt
        oof_lm += va_lm
        fold_ok = tr_pt >= 1 and tr_lm >= 1
        if not fold_ok:
            all_ok = False
        per_fold_counts.append(
            {
                "inner_fold": k,
                "train_PT": tr_pt,
                "train_LM": tr_lm,
                "val_PT": va_pt,
                "val_LM": va_lm,
                "train_dual_class_ok": fold_ok,
            }
        )

    oof_ok = oof_pt >= 1 and oof_lm >= 1
    if not oof_ok:
        all_ok = False

    return all_ok, {
        "dual_class_ok": all_ok,
        "oof_PT": oof_pt,
        "oof_LM": oof_lm,
        "oof_dual_class_ok": oof_ok,
        "per_inner_fold": per_fold_counts,
    }


@dataclass
class InnerFoldMember:
    """One inner-fold member trained strictly on T_k = T \\ V_k."""

    fold_idx: int
    model_name: str
    representation: str  # "PCA-32" | "scGPT-512"
    gamma: HyperparamGamma
    train_axis_genes: Tuple[str, ...]
    train_axis_sha256: str
    pca_encoder: Optional[FoldPCAEncoder]
    model: BaseCRLMModel
    final_train_diag: Dict[str, Any]
    train_seconds: float
    train_donors: Tuple[str, ...] = ()

    def state_sha256(self) -> str:
        """Exact cryptographic digest of member k's axis, preprocessing, and trained weights."""
        h = hashlib.sha256()
        h.update(f"{self.fold_idx}|{self.model_name}|{self.representation}|{self.gamma.tag()}|".encode("utf-8"))
        h.update(self.train_axis_sha256.encode("utf-8"))
        h.update(b"\x00")
        if self.pca_encoder is not None:
            h.update(self.pca_encoder.state_sha256().encode("utf-8"))
            h.update(b"\x00")
        for k, v in sorted(self.model.state_dict().items()):
            h.update(k.encode("utf-8"))
            h.update(v.detach().cpu().numpy().astype(np.float32, copy=False).tobytes())
        return h.hexdigest()

    def predict_bag(
        self,
        bag: BagExpressionInput,
        *,
        scgpt_encoder: Optional[ScGPTDeterministicEncoder] = None,
        mmap_cache: Optional[LazyMmapEmbeddingCache] = None,
        compute_gene_attribution: bool = False,
        precomputed_pca_transform: Optional[PCABagTransformResult] = None,
        precomputed_scgpt_emb: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Score one bag through member k with strict coverage gates and eval-mode FP32 forward."""
        if self.representation.startswith("PCA"):
            assert self.pca_encoder is not None
            tr = (
                precomputed_pca_transform
                if precomputed_pca_transform is not None
                else self.pca_encoder.transform_bag(bag, return_z_observed=compute_gene_attribution)
            )
            if not tr.gate_passed or tr.embeddings is None:
                return {
                    "gate_passed": False,
                    "abstain_reason": tr.abstain_reason,
                    "r_cov": tr.r_cov,
                    "sigma_min": tr.sigma_min,
                    "used_ridge_cpca": tr.used_ridge_cpca,
                }
            logit, attn, contrib = self.model.predict_single_bag_eval(tr.embeddings)
            gene_w: Optional[Dict[str, float]] = None
            gene_attr: Optional[Dict[str, float]] = None
            beta0: float = self.model.get_intercept_beta0()
            if compute_gene_attribution and self.model.supports_exact_linear_gene_attr:
                w_proj, beta, b0 = self.model.get_linear_attribution_params()
                beta0 = b0
                gene_w, gene_attr = self.pca_encoder.compute_exact_gene_attribution(
                    tr,
                    cell_weights=attn,
                    w_proj=w_proj,
                    beta=beta,
                )
            return {
                "gate_passed": True,
                "abstain_reason": None,
                "raw_score": logit,
                "attention_weights": attn,
                "cell_contributions": contrib,
                "r_cov": tr.r_cov,
                "sigma_min": tr.sigma_min,
                "used_ridge_cpca": tr.used_ridge_cpca,
                "beta0": beta0,
                "gene_weights": gene_w,
                "gene_attributions": gene_attr,
            }

        # scGPT representation
        if precomputed_scgpt_emb is not None:
            emb = precomputed_scgpt_emb
            n_meas = -1
            n_eff = -1
            vocab_frac = 1.0
        else:
            if scgpt_encoder is None:
                raise ValueError("scgpt_encoder is required for scGPT member prediction.")
            if mmap_cache is not None:
                entry = mmap_cache.get_or_encode_scgpt_bags(
                    [bag],
                    encoder=scgpt_encoder,
                    train_axis_genes=self.train_axis_genes,
                    train_axis_k_sha=self.train_axis_sha256,
                )[bag.bag_key]
                if not entry.gate_passed or entry.embeddings is None:
                    return {
                        "gate_passed": False,
                        "abstain_reason": entry.abstain_reason,
                        "n_measured_vocab_genes": entry.n_measured_vocab_genes,
                        "vocab_cov_fraction": entry.vocab_cov_fraction,
                    }
                emb = entry.embeddings
                n_meas = entry.n_measured_vocab_genes
                n_eff = entry.n_fold_effective_vocab_genes
                vocab_frac = entry.vocab_cov_fraction
            else:
                res = scgpt_encoder.encode_bag(
                    bag,
                    train_axis_genes=self.train_axis_genes,
                    train_axis_k_sha=self.train_axis_sha256,
                )
                if not res.gate_passed or res.embeddings is None:
                    return {
                        "gate_passed": False,
                        "abstain_reason": res.abstain_reason,
                        "n_measured_vocab_genes": res.n_measured_vocab_genes,
                        "vocab_cov_fraction": res.vocab_cov_fraction,
                    }
                emb = res.embeddings
                n_meas = res.n_measured_vocab_genes
                n_eff = res.n_fold_effective_vocab_genes
                vocab_frac = res.vocab_cov_fraction

        logit, attn, contrib = self.model.predict_single_bag_eval(emb)
        beta0 = self.model.get_intercept_beta0()
        return {
            "gate_passed": True,
            "abstain_reason": None,
            "raw_score": logit,
            "attention_weights": attn,
            "cell_contributions": contrib,
            "beta0": beta0,
            "n_measured_vocab_genes": n_meas,
            "n_fold_effective_vocab_genes": n_eff,
            "vocab_cov_fraction": vocab_frac,
        }


@dataclass
class _PreparedInnerFold:
    fold_idx: int
    train_donors: Tuple[str, ...]
    val_donors: Tuple[str, ...]
    train_axis_genes: Tuple[str, ...]
    train_axis_sha256: str
    pca_encoder: Optional[FoldPCAEncoder]
    in_dim: int
    train_metas: List[BagMeta]
    train_x_packed: np.ndarray  # (N_cells_tr, in_dim) float32
    train_bag_slices: List[Tuple[int, int]]
    val_bags: List[BagExpressionInput]
    val_embeddings: Dict[str, Optional[np.ndarray]]  # bag_key -> (n_cells, in_dim) float32 or None if abstained


@dataclass
class _PrecomputedLossSpec:
    """Loop-free vectorized representation of exact 7-set zero-safe losses on one fold."""

    w_cls: torch.Tensor  # (n_bags,)
    y_tum: torch.Tensor  # (n_bags,)
    m_dt: torch.Tensor  # (n_dt, n_bags)
    pair_lm_idx: torch.Tensor  # (n_P_tum,)
    pair_pt_idx: torch.Tensor  # (n_P_tum,)
    pnorm_nl_idx: torch.Tensor  # (n_P_norm,)
    pnorm_nc_idx: torch.Tensor  # (n_P_norm,)
    m_cnorm_diff: torch.Tensor  # (n_C_norm, n_dt)
    w_hinge: torch.Tensor  # (n_bags,)
    q_lm_idx: torch.Tensor  # (n_Q,)
    q_pt_idx: torch.Tensor  # (n_Q,)
    q_nl_idx: torch.Tensor  # (n_Q,)
    q_nc_idx: torch.Tensor  # (n_Q,)

    @classmethod
    def from_metas(cls, metas: Sequence[BagMeta], device: torch.device) -> "_PrecomputedLossSpec":
        n_bags = len(metas)
        w_cls_np = compute_lesion_weights(metas).astype(np.float32)
        y_tum_np = np.asarray([1.0 if m.tissue_type == "LM" else 0.0 for m in metas], dtype=np.float32)

        by_donor: Dict[str, Dict[str, List[int]]] = {}
        donor_cohort: Dict[str, str] = {}
        for idx, m in enumerate(metas):
            by_donor.setdefault(m.donor_uid, {}).setdefault(m.tissue_type, []).append(idx)
            donor_cohort[m.donor_uid] = m.cohort_id

        donors_sorted = sorted(by_donor.keys())
        dt_keys: List[Tuple[str, str]] = []
        dt_index: Dict[Tuple[str, str], int] = {}
        for d in donors_sorted:
            for t in ("PT", "LM", "NC", "NL"):
                if t in by_donor[d]:
                    dt_index[(d, t)] = len(dt_keys)
                    dt_keys.append((d, t))

        n_dt = max(1, len(dt_keys))
        m_dt_np = np.zeros((n_dt, n_bags), dtype=np.float32)
        for row_i, (d, t) in enumerate(dt_keys):
            idxs = by_donor[d][t]
            w = 1.0 / float(len(idxs))
            for idx in idxs:
                m_dt_np[row_i, idx] = w

        p_lm, p_pt = [], []
        pn_nl, pn_nc = [], []
        q_lm, q_pt, q_nl, q_nc = [], [], [], []
        d_nc_list, d_nl_list = [], []
        cohorts_nc: Dict[str, List[int]] = {}
        cohorts_nl: Dict[str, List[int]] = {}

        for d in donors_sorted:
            tmap = by_donor[d]
            c_id = donor_cohort[d]
            has_pt, has_lm = "PT" in tmap, "LM" in tmap
            has_nc, has_nl = "NC" in tmap, "NL" in tmap
            if has_pt and has_lm:
                p_lm.append(dt_index[(d, "LM")])
                p_pt.append(dt_index[(d, "PT")])
            if has_nc:
                d_nc_list.append(d)
                cohorts_nc.setdefault(c_id, []).append(dt_index[(d, "NC")])
            if has_nl:
                d_nl_list.append(d)
                cohorts_nl.setdefault(c_id, []).append(dt_index[(d, "NL")])
            if has_nc and has_nl:
                pn_nl.append(dt_index[(d, "NL")])
                pn_nc.append(dt_index[(d, "NC")])
            if has_pt and has_lm and has_nc and has_nl:
                q_lm.append(dt_index[(d, "LM")])
                q_pt.append(dt_index[(d, "PT")])
                q_nl.append(dt_index[(d, "NL")])
                q_nc.append(dt_index[(d, "NC")])

        c_norm_cohorts = sorted(set(cohorts_nc.keys()) & set(cohorts_nl.keys()))
        m_cnorm_np = np.zeros((len(c_norm_cohorts), n_dt), dtype=np.float32)
        for ci, c_id in enumerate(c_norm_cohorts):
            for idx_nl in cohorts_nl[c_id]:
                m_cnorm_np[ci, idx_nl] += 1.0 / float(len(cohorts_nl[c_id]))
            for idx_nc in cohorts_nc[c_id]:
                m_cnorm_np[ci, idx_nc] -= 1.0 / float(len(cohorts_nc[c_id]))

        # Exact lesion-level single/dual-organ hinge weights
        w_hinge_np = np.zeros(n_bags, dtype=np.float32)
        both_norm = bool(d_nc_list) and bool(d_nl_list)
        organ_scale = 0.5 if both_norm else 1.0
        for d in d_nc_list:
            idxs = by_donor[d]["NC"]
            w_l = organ_scale / (float(len(d_nc_list)) * float(len(idxs)))
            for idx in idxs:
                w_hinge_np[idx] = w_l
        for d in d_nl_list:
            idxs = by_donor[d]["NL"]
            w_l = organ_scale / (float(len(d_nl_list)) * float(len(idxs)))
            for idx in idxs:
                w_hinge_np[idx] = w_l

        return cls(
            w_cls=torch.from_numpy(w_cls_np).to(device=device),
            y_tum=torch.from_numpy(y_tum_np).to(device=device),
            m_dt=torch.from_numpy(m_dt_np).to(device=device),
            pair_lm_idx=torch.tensor(p_lm, dtype=torch.long, device=device),
            pair_pt_idx=torch.tensor(p_pt, dtype=torch.long, device=device),
            pnorm_nl_idx=torch.tensor(pn_nl, dtype=torch.long, device=device),
            pnorm_nc_idx=torch.tensor(pn_nc, dtype=torch.long, device=device),
            m_cnorm_diff=torch.from_numpy(m_cnorm_np).to(device=device),
            w_hinge=torch.from_numpy(w_hinge_np).to(device=device),
            q_lm_idx=torch.tensor(q_lm, dtype=torch.long, device=device),
            q_pt_idx=torch.tensor(q_pt, dtype=torch.long, device=device),
            q_nl_idx=torch.tensor(q_nl, dtype=torch.long, device=device),
            q_nc_idx=torch.tensor(q_nc, dtype=torch.long, device=device),
        )

    def compute_loss(
        self,
        logits: torch.Tensor,
        *,
        gamma: HyperparamGamma,
        entropy_penalties: Optional[torch.Tensor],
        l2_penalty: Optional[torch.Tensor],
        lambda_ent: float,
        use_entropy: bool,
    ) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, self.y_tum, reduction="none")
        total = torch.sum(self.w_cls * bce)

        s_dt = self.m_dt @ logits
        if gamma.lambda_pair != 0.0 and self.pair_lm_idx.numel() > 0:
            total = total + float(gamma.lambda_pair) * F.softplus(1.0 - (s_dt[self.pair_lm_idx] - s_dt[self.pair_pt_idx])).mean()
        if gamma.lambda_shift != 0.0:
            l_shift = logits.new_zeros(())
            if self.pnorm_nl_idx.numel() > 0:
                dn = s_dt[self.pnorm_nl_idx] - s_dt[self.pnorm_nc_idx]
                l_shift = l_shift + (dn * dn).mean()
            if self.m_cnorm_diff.shape[0] > 0:
                dc = self.m_cnorm_diff @ s_dt
                l_shift = l_shift + (dc * dc).mean()
            total = total + float(gamma.lambda_shift) * l_shift
        if gamma.lambda_hinge != 0.0:
            total = total + float(gamma.lambda_hinge) * torch.sum(self.w_hinge * F.softplus(logits + 0.5))
        if gamma.lambda_excess != 0.0 and self.q_lm_idx.numel() > 0:
            q_dt = s_dt[self.q_lm_idx] - s_dt[self.q_pt_idx]
            q_dn = s_dt[self.q_nl_idx] - s_dt[self.q_nc_idx]
            total = total + float(gamma.lambda_excess) * F.softplus(0.5 - q_dt + torch.abs(q_dn)).mean()
        if use_entropy and entropy_penalties is not None and entropy_penalties.numel() > 0:
            total = total + float(lambda_ent) * entropy_penalties.mean()
        if l2_penalty is not None and gamma.lambda_l2 != 0.0:
            total = total + float(gamma.lambda_l2) * l2_penalty
        return total

    def compute_loss_batched(
        self,
        logits_gb: torch.Tensor,  # (G, n_bags)
        *,
        lam_pair: torch.Tensor,  # (G,)
        lam_shift: torch.Tensor,  # (G,)
        lam_hinge: torch.Tensor,  # (G,)
        lam_excess: torch.Tensor,  # (G,)
        lam_l2: torch.Tensor,  # (G,)
        entropy_gb: Optional[torch.Tensor],  # (G, n_bags)
        l2_g: torch.Tensor,  # (G,)
        lambda_ent: float,
        use_entropy: bool,
    ) -> torch.Tensor:
        """Exact vectorized 7-set zero-safe losses across G independent models simultaneously."""
        bce = F.binary_cross_entropy_with_logits(
            logits_gb, self.y_tum.unsqueeze(0).expand_as(logits_gb), reduction="none"
        )
        total = torch.sum(bce * self.w_cls.unsqueeze(0), dim=1)  # (G,)

        s_dt = torch.matmul(logits_gb, self.m_dt.transpose(0, 1))  # (G, n_dt)
        if self.pair_lm_idx.numel() > 0:
            l_pair = F.softplus(1.0 - (s_dt[:, self.pair_lm_idx] - s_dt[:, self.pair_pt_idx])).mean(dim=1)
            total = total + lam_pair * l_pair

        l_shift = logits_gb.new_zeros((logits_gb.shape[0],))
        if self.pnorm_nl_idx.numel() > 0:
            dn = s_dt[:, self.pnorm_nl_idx] - s_dt[:, self.pnorm_nc_idx]
            l_shift = l_shift + (dn * dn).mean(dim=1)
        if self.m_cnorm_diff.shape[0] > 0:
            dc = torch.matmul(s_dt, self.m_cnorm_diff.transpose(0, 1))
            l_shift = l_shift + (dc * dc).mean(dim=1)
        total = total + lam_shift * l_shift

        l_hinge = torch.sum(F.softplus(logits_gb + 0.5) * self.w_hinge.unsqueeze(0), dim=1)
        total = total + lam_hinge * l_hinge

        if self.q_lm_idx.numel() > 0:
            q_dt = s_dt[:, self.q_lm_idx] - s_dt[:, self.q_pt_idx]
            q_dn = s_dt[:, self.q_nl_idx] - s_dt[:, self.q_nc_idx]
            l_exc = F.softplus(0.5 - q_dt + torch.abs(q_dn)).mean(dim=1)
            total = total + lam_excess * l_exc

        if use_entropy and entropy_gb is not None and entropy_gb.shape[1] > 0:
            total = total + float(lambda_ent) * entropy_gb.mean(dim=1)
        total = total + lam_l2 * l2_g
        return total


def _draw_per_gamma_dropout_mask(
    n_cells: int,
    attn_dim: int,
    dropout: float,
    gen: torch.Generator,
    device: torch.device,
) -> Optional[torch.Tensor]:
    """Generate a candidate-independent inverted-dropout mask from candidate gamma's own CPU Generator."""
    p = float(dropout)
    if p <= 0.0:
        return None
    keep_prob = 1.0 - p
    mask_cpu = torch.empty((n_cells, attn_dim), dtype=torch.float32).bernoulli_(keep_prob, generator=gen)
    mask_cpu.mul_(1.0 / keep_prob)
    return mask_cpu.to(device=device) if device.type != "cpu" else mask_cpu


def _train_batched_grid_on_packed_fold(
    *,
    model_name: str,
    representation: str,
    fold_idx: int,
    gammas: Sequence[HyperparamGamma],
    train_axis_sha256: str,
    in_dim: int,
    x_dev: torch.Tensor,
    train_bag_slices: Sequence[Tuple[int, int]],
    train_metas: Sequence[BagMeta],
    packed_index: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int],
    loss_spec: _PrecomputedLossSpec,
    n_steps: int = DEFAULT_TRAIN_STEPS,
    lr: float = DEFAULT_LR,
    eta_min: float = DEFAULT_ETA_MIN,
    lambda_ent: float = LAMBDA_ENT_DEFAULT,
    proj_dim: int = DEFAULT_PROJ_DIM,
    attn_dim: int = DEFAULT_ATTN_DIM,
    dropout: float = DEFAULT_DROPOUT,
    train_device: str = "cpu",
) -> List[Tuple[BaseCRLMModel, Dict[str, Any], float]]:
    """Train G attention-MIL models simultaneously across a gamma chunk (exact independent gradients & Adam)."""
    t0 = time.perf_counter()
    configure_deterministic_fp32()
    g_cnt = len(gammas)
    dev = x_dev.device
    gated = model_name != "Linear-ABMIL"

    # Build individual models on CPU with exact per-gamma deterministic initial weights
    cpu_models: List[BaseCRLMModel] = []
    for gamma in gammas:
        seed_tokens = (representation, fold_idx, gamma.tag(), train_axis_sha256)
        m = build_mil_model(
            model_name,
            in_dim=in_dim,
            proj_dim=proj_dim,
            attn_dim=attn_dim,
            dropout=dropout,
            seed_tokens=seed_tokens,
            device="cpu",
        )
        cpu_models.append(m)

    # Stack initial weights into batched 3D parameters on `dev`
    w_proj = torch.nn.Parameter(
        torch.stack([m.proj.weight.detach().T for m in cpu_models], dim=0).to(device=dev, dtype=torch.float32)
    )  # (G, d_in, d_proj)
    w_v = torch.nn.Parameter(
        torch.stack([m.attn_v.weight.detach().T for m in cpu_models], dim=0).to(device=dev, dtype=torch.float32)
    )  # (G, d_proj, M)
    b_v = torch.nn.Parameter(
        torch.stack([m.attn_v.bias.detach() for m in cpu_models], dim=0).unsqueeze(1).to(device=dev, dtype=torch.float32)
    )  # (G, 1, M)
    w_a = torch.nn.Parameter(
        torch.stack([m.attn_w.weight.detach().T for m in cpu_models], dim=0).to(device=dev, dtype=torch.float32)
    )  # (G, M, 1)
    beta = torch.nn.Parameter(
        torch.stack([m.head.weight.detach().T for m in cpu_models], dim=0).to(device=dev, dtype=torch.float32)
    )  # (G, d_proj, 1)
    beta0 = torch.nn.Parameter(
        torch.stack([m.head.bias.detach() for m in cpu_models], dim=0).to(device=dev, dtype=torch.float32)
    )  # (G, 1)

    params: List[torch.nn.Parameter] = [w_proj, w_v, b_v, w_a, beta, beta0]
    w_u: Optional[torch.nn.Parameter] = None
    b_u: Optional[torch.nn.Parameter] = None
    if gated:
        w_u = torch.nn.Parameter(
            torch.stack([m.attn_u.weight.detach().T for m in cpu_models], dim=0).to(device=dev, dtype=torch.float32)
        )
        b_u = torch.nn.Parameter(
            torch.stack([m.attn_u.bias.detach() for m in cpu_models], dim=0).unsqueeze(1).to(device=dev, dtype=torch.float32)
        )
        params.extend([w_u, b_u])

    lam_pair = torch.tensor([g.lambda_pair for g in gammas], dtype=torch.float32, device=dev)
    lam_shift = torch.tensor([g.lambda_shift for g in gammas], dtype=torch.float32, device=dev)
    lam_hinge = torch.tensor([g.lambda_hinge for g in gammas], dtype=torch.float32, device=dev)
    lam_excess = torch.tensor([g.lambda_excess for g in gammas], dtype=torch.float32, device=dev)
    lam_l2 = torch.tensor([g.lambda_l2 for g in gammas], dtype=torch.float32, device=dev)

    flat_idx, valid_mask, log_nb, max_len = packed_index
    n_bags = len(train_bag_slices)
    total_slots = n_bags * max_len
    flat_idx_g = flat_idx.unsqueeze(0).expand(g_cnt, -1)  # (G, N)
    valid_g = valid_mask.unsqueeze(0)  # (1, B, max_len)
    log_nb_pos = log_nb > 0.0
    log_nb_safe = torch.where(log_nb_pos, log_nb, x_dev.new_ones(())).unsqueeze(0)  # (1, B)
    log_nb_pos_g = log_nb_pos.unsqueeze(0)

    optimizer = torch.optim.Adam(params, lr=float(lr), weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(n_steps)), eta_min=float(eta_min))

    # Strictly independent per-gamma local CPU RNG generators matching `_train_model_on_packed_fold`!
    # Guarantees ZERO coupling between neighboring candidates in `gammas` regardless of grid size/order.
    per_gamma_drop_gens = [
        make_torch_rng("cpu", "torch_init", "train_dropout", representation, fold_idx, g.tag(), train_axis_sha256)
        for g in gammas
    ]

    n_cells = int(x_dev.shape[0])
    ones_col = torch.ones((g_cnt, n_cells, 1), dtype=torch.float32, device=dev)
    last_logits_cpu: Optional[torch.Tensor] = None
    last_ent_cpu: Optional[torch.Tensor] = None
    last_l2_cpu: Optional[torch.Tensor] = None

    for _step in range(int(n_steps)):
        optimizer.zero_grad(set_to_none=True)
        # One single BLAS GEMM for all G models: (N, d_in) @ (d_in, G*d_proj) -> (G, N, d_proj)
        w_proj_2d = w_proj.transpose(0, 1).reshape(in_dim, g_cnt * proj_dim)
        u_all = torch.matmul(x_dev, w_proj_2d).view(n_cells, g_cnt, proj_dim).transpose(0, 1)

        # Fold biases b_v / b_u into augmented BMM so no non-deterministic XPU middle-dim
        # broadcast-sum reduction kernel `(G, N, M) -> (G, 1, M)` is invoked in backward!
        u_aug = torch.cat([u_all, ones_col], dim=2)
        v_part = torch.tanh(torch.bmm(u_aug, torch.cat([w_v, b_v], dim=1)))
        if gated and w_u is not None and b_u is not None:
            gate = v_part * torch.sigmoid(torch.bmm(u_aug, torch.cat([w_u, b_u], dim=1)))
        else:
            gate = v_part
        if float(dropout) > 0.0:
            keep_prob = 1.0 - float(dropout)
            masks_cpu = [
                torch.empty((n_cells, attn_dim), dtype=torch.float32).bernoulli_(keep_prob, generator=gen_g)
                for gen_g in per_gamma_drop_gens
            ]
            mask_stack = torch.stack(masks_cpu, dim=0).mul_(1.0 / keep_prob)
            if dev.type != "cpu":
                mask_stack = mask_stack.to(device=dev)
            gate = gate * mask_stack

        al = torch.bmm(gate, w_a).squeeze(-1)  # (G, N)
        cl = torch.bmm(u_all, beta).squeeze(-1)  # (G, N)

        l2 = x_dev.new_full((g_cnt, total_slots), float("-inf")).scatter(1, flat_idx_g, al).view(g_cnt, n_bags, max_len)
        c2 = x_dev.new_zeros((g_cnt, total_slots)).scatter(1, flat_idx_g, cl).view(g_cnt, n_bags, max_len)

        a2 = F.softmax(l2, dim=2)
        bag_logits = beta0 + torch.sum(a2 * c2, dim=2)  # (G, B)

        clamped = torch.clamp(a2, min=1e-12)
        raw_ent = torch.sum(torch.where(valid_g, a2 * torch.log(clamped), x_dev.new_zeros(())), dim=2)
        ent_gb = torch.where(log_nb_pos_g, 1.0 + raw_ent / log_nb_safe, x_dev.new_zeros(()))  # (G, B)

        l2_g = (
            (w_proj * w_proj).sum(dim=(1, 2))
            + (w_v * w_v).sum(dim=(1, 2))
            + (b_v * b_v).sum(dim=(1, 2))
            + (w_a * w_a).sum(dim=(1, 2))
            + (beta * beta).sum(dim=(1, 2))
            + (beta0 * beta0).sum(dim=1)
        )
        if gated and w_u is not None and b_u is not None:
            l2_g = l2_g + (w_u * w_u).sum(dim=(1, 2)) + (b_u * b_u).sum(dim=(1, 2))

        losses_g = loss_spec.compute_loss_batched(
            bag_logits,
            lam_pair=lam_pair,
            lam_shift=lam_shift,
            lam_hinge=lam_hinge,
            lam_excess=lam_excess,
            lam_l2=lam_l2,
            entropy_gb=ent_gb,
            l2_g=l2_g,
            lambda_ent=lambda_ent,
            use_entropy=True,
        )
        if _step == int(n_steps) - 1:
            if not bool(torch.all(torch.isfinite(losses_g)).item()):
                raise FloatingPointError(f"Non-finite batched loss on fold={fold_idx}, model={model_name}")
            last_logits_cpu = bag_logits.detach().to("cpu")
            last_ent_cpu = ent_gb.detach().to("cpu")
            last_l2_cpu = l2_g.detach().to("cpu")

        losses_g.sum().backward()
        optimizer.step()
        scheduler.step()

    if train_device.startswith("xpu") and hasattr(torch, "xpu"):
        torch.xpu.synchronize()

    # Copy trained slices back into standard BaseCRLMModel instances on CPU
    w_proj_c = w_proj.detach().to("cpu")
    w_v_c = w_v.detach().to("cpu")
    b_v_c = b_v.detach().to("cpu")
    w_a_c = w_a.detach().to("cpu")
    beta_c = beta.detach().to("cpu")
    beta0_c = beta0.detach().to("cpu")
    w_u_c = w_u.detach().to("cpu") if (gated and w_u is not None) else None
    b_u_c = b_u.detach().to("cpu") if (gated and b_u is not None) else None

    per_model_sec = (time.perf_counter() - t0) / float(max(1, g_cnt))
    results: List[Tuple[BaseCRLMModel, Dict[str, Any], float]] = []
    assert last_logits_cpu is not None and last_ent_cpu is not None and last_l2_cpu is not None

    with torch.no_grad():
        for i, (m, gamma) in enumerate(zip(cpu_models, gammas)):
            m.proj.weight.copy_(w_proj_c[i].T)
            m.attn_v.weight.copy_(w_v_c[i].T)
            m.attn_v.bias.copy_(b_v_c[i, 0])
            if gated and w_u_c is not None and b_u_c is not None and m.attn_u is not None:
                m.attn_u.weight.copy_(w_u_c[i].T)
                m.attn_u.bias.copy_(b_u_c[i, 0])
            m.attn_w.weight.copy_(w_a_c[i].T)
            m.head.weight.copy_(beta_c[i].T)
            m.head.bias.copy_(beta0_c[i])
            enforce_eval_inference_mode(m, freeze_params=False)

            _, diag_i = compute_paired_bg_mil_losses(
                last_logits_cpu[i],
                train_metas,
                gamma=gamma,
                entropy_penalties=last_ent_cpu[i],
                l2_penalty=last_l2_cpu[i],
                lambda_ent=lambda_ent,
                use_entropy=True,
                compute_diag=True,
            )
            results.append((m, diag_i, per_model_sec))

    return results


def _train_model_on_packed_fold(
    *,
    model_name: str,
    representation: str,
    fold_idx: int,
    gamma: HyperparamGamma,
    train_axis_sha256: str,
    in_dim: int,
    train_x_packed: np.ndarray,
    train_bag_slices: Sequence[Tuple[int, int]],
    train_metas: Sequence[BagMeta],
    n_steps: int = DEFAULT_TRAIN_STEPS,
    lr: float = DEFAULT_LR,
    eta_min: float = DEFAULT_ETA_MIN,
    lambda_ent: float = LAMBDA_ENT_DEFAULT,
    proj_dim: int = DEFAULT_PROJ_DIM,
    attn_dim: int = DEFAULT_ATTN_DIM,
    dropout: float = DEFAULT_DROPOUT,
    train_device: str = "cpu",
    preloaded_x_tensor: Optional[torch.Tensor] = None,
    preloaded_packed_index: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]] = None,
    preloaded_loss_spec: Optional[_PrecomputedLossSpec] = None,
) -> Tuple[BaseCRLMModel, Dict[str, Any], float]:
    """Deterministic full-fold S-step cosine-annealed training for one `(fold_idx, gamma)`."""
    t0 = time.perf_counter()
    configure_deterministic_fp32()

    # Deterministic per-(fold, gamma, axis) initialization — strictly independent of V_k and D_f!
    seed_tokens = (representation, fold_idx, gamma.tag(), train_axis_sha256)
    model = build_mil_model(
        model_name,
        in_dim=in_dim,
        proj_dim=proj_dim,
        attn_dim=attn_dim,
        dropout=dropout,
        seed_tokens=seed_tokens,
        device=train_device,
    )
    model.train()

    dev = torch.device(train_device)
    owns_x = preloaded_x_tensor is None
    x_tensor = (
        preloaded_x_tensor
        if preloaded_x_tensor is not None
        else torch.from_numpy(np.ascontiguousarray(train_x_packed, dtype=np.float32)).to(device=dev, dtype=torch.float32)
    )

    # For MeanPool-Linear, pre-average bags once (mathematically identical, 50x faster!)
    if model_name == "MeanPool-Linear":
        bag_means = torch.stack([torch.mean(x_tensor[s:e], dim=0) for s, e in train_bag_slices], dim=0)
        fast_slices = [(i, i + 1) for i in range(len(train_bag_slices))]
        packed_index = None
    else:
        bag_means = None
        fast_slices = None
        if model.uses_attention_entropy:
            if preloaded_packed_index is not None:
                packed_index = preloaded_packed_index
            else:
                n_bags_tr = len(train_bag_slices)
                lengths = [e - s for s, e in train_bag_slices]
                max_len = max(lengths)
                flat_idx_np = np.concatenate(
                    [np.arange(L, dtype=np.int64) + i * max_len for i, L in enumerate(lengths)]
                )
                valid_np = np.zeros((n_bags_tr, max_len), dtype=bool)
                for i, L in enumerate(lengths):
                    valid_np[i, :L] = True
                log_nb_np = np.asarray([math.log(float(L)) if L >= 2 else 0.0 for L in lengths], dtype=np.float32)
                packed_index = (
                    torch.from_numpy(flat_idx_np).to(device=dev),
                    torch.from_numpy(valid_np).to(device=dev),
                    torch.from_numpy(log_nb_np).to(device=dev),
                    int(max_len),
                )
        else:
            packed_index = None

    loss_spec = preloaded_loss_spec if preloaded_loss_spec is not None else _PrecomputedLossSpec.from_metas(train_metas, dev)

    optimizer = torch.optim.Adam(model.parameters(), lr=float(lr), weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(n_steps)), eta_min=float(eta_min))

    # Strictly candidate-local CPU Generator for dropout masks: ZERO global RNG mutation across devices
    # and LITERAL 0.0 bit-for-bit invariance regardless of grid size or candidate ordering!
    drop_gen = make_torch_rng("cpu", "torch_init", "train_dropout", *seed_tokens)
    last_diag: Dict[str, Any] = {}
    n_cells_tr = int(x_tensor.shape[0])
    n_bags_tr_local = len(train_bag_slices)

    for _step in range(int(n_steps)):
        optimizer.zero_grad(set_to_none=True)
        if bag_means is not None and fast_slices is not None:
            fwd = model.forward_packed(bag_means, fast_slices)
        elif packed_index is not None:
            dmask = _draw_per_gamma_dropout_mask(n_cells_tr, attn_dim, dropout, drop_gen, dev)
            fwd = model.forward_packed(
                x_tensor, train_bag_slices, packed_index=packed_index, dropout_mask=dmask
            )
        elif model_name == "PairedMLP":
            dmask_mlp = _draw_per_gamma_dropout_mask(n_bags_tr_local, attn_dim, dropout, drop_gen, dev)
            fwd = model.forward_packed(x_tensor, train_bag_slices, dropout_mask=dmask_mlp)
        else:
            fwd = model.forward_packed(x_tensor, train_bag_slices)

        is_last = _step == int(n_steps) - 1
        l2_p = model.l2_penalty()
        loss = loss_spec.compute_loss(
            fwd.logits,
            gamma=gamma,
            entropy_penalties=fwd.entropy_penalties,
            l2_penalty=l2_p,
            lambda_ent=lambda_ent,
            use_entropy=model.uses_attention_entropy,
        )
        if is_last:
            with torch.no_grad():
                _, last_diag = compute_paired_bg_mil_losses(
                    fwd.logits.detach().to("cpu"),
                    train_metas,
                    gamma=gamma,
                    entropy_penalties=fwd.entropy_penalties.detach().to("cpu"),
                    l2_penalty=l2_p.detach().to("cpu"),
                    lambda_ent=lambda_ent,
                    use_entropy=model.uses_attention_entropy,
                    compute_diag=True,
                )
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite loss encountered during training ({model_name}, fold={fold_idx}, gamma={gamma.tag()}): {last_diag}"
                )
        loss.backward()
        optimizer.step()
        scheduler.step()

    if train_device.startswith("xpu") and hasattr(torch, "xpu"):
        torch.xpu.synchronize()
    # Keep trained weights on CPU for deterministic eval/serialization parity
    model = model.to(device="cpu", dtype=torch.float32)
    if owns_x:
        del x_tensor
        if train_device.startswith("xpu") and hasattr(torch, "xpu"):
            torch.xpu.empty_cache()
    enforce_eval_inference_mode(model, freeze_params=False)
    elapsed = time.perf_counter() - t0
    return model, last_diag, elapsed


def fit_inner_member(
    train_bags_k: Sequence[BagExpressionInput],
    *,
    fold_idx: int,
    gamma: HyperparamGamma,
    model_name: str = "PairedBgMIL",
    representation: str = "PCA-32",
    scgpt_encoder: Optional[ScGPTDeterministicEncoder] = None,
    mmap_cache: Optional[LazyMmapEmbeddingCache] = None,
    n_hvg: int = PCA_DEFAULT_N_HVG,
    n_components: int = PCA_DEFAULT_N_COMPONENTS,
    allow_dim_reduction: bool = False,
    n_steps: int = DEFAULT_TRAIN_STEPS,
    lr: float = DEFAULT_LR,
    eta_min: float = DEFAULT_ETA_MIN,
    lambda_ent: float = LAMBDA_ENT_DEFAULT,
    proj_dim: int = DEFAULT_PROJ_DIM,
    attn_dim: int = DEFAULT_ATTN_DIM,
    dropout: float = DEFAULT_DROPOUT,
    train_device: str = "cpu",
) -> InnerFoldMember:
    """Fit ONE inner-fold member k strictly from `train_bags_k` (T_k = T \\ V_k) ONLY.

    Used directly by both `fit()` and Test 2B (verifying that perturbing V_k leaves member k's
    training axis, preprocessing, and trained weights 100% bit-for-bit identical!).
    """
    t0 = time.perf_counter()
    if not train_bags_k:
        raise ValueError(f"Empty train_bags_k for fold {fold_idx}")

    # Deterministic canonical bag ordering inside T_k
    ordered_tr = sorted(train_bags_k, key=lambda b: (b.cohort_id, b.donor_uid, b.tissue_type, b.lesion_uid, b.bag_key))

    pca_enc: Optional[FoldPCAEncoder] = None
    tr_metas: List[BagMeta] = []
    blocks: List[np.ndarray] = []
    slices: List[Tuple[int, int]] = []
    offset = 0

    if representation.startswith("PCA"):
        pca_enc = FoldPCAEncoder.fit(
            ordered_tr,
            n_hvg=n_hvg,
            n_components=n_components,
            allow_dim_reduction=allow_dim_reduction,
        )
        axis_genes = pca_enc.train_axis_genes
        axis_sha = pca_enc.train_axis_sha256
        in_dim = pca_enc.n_components
        for bag in ordered_tr:
            tr_res = pca_enc.transform_bag(bag, return_z_observed=False)
            if not tr_res.gate_passed or tr_res.embeddings is None:
                raise RuntimeError(
                    f"Training bag {bag.bag_key} failed its own fold PCA gate: {tr_res.abstain_reason}"
                )
            blocks.append(tr_res.embeddings)
            slices.append((offset, offset + int(tr_res.embeddings.shape[0])))
            offset += int(tr_res.embeddings.shape[0])
            tr_metas.append(_bag_meta(bag))
    elif representation.startswith("scGPT"):
        if scgpt_encoder is None:
            raise ValueError("scgpt_encoder must be provided when representation is scGPT.")
        axis_genes, axis_sha = compute_inner_fold_train_axis(ordered_tr)
        in_dim = scgpt_encoder.emb_dim
        if mmap_cache is not None:
            entries = mmap_cache.get_or_encode_scgpt_bags(
                ordered_tr,
                encoder=scgpt_encoder,
                train_axis_genes=axis_genes,
                train_axis_k_sha=axis_sha,
            )
            for bag in ordered_tr:
                ent = entries[bag.bag_key]
                if not ent.gate_passed or ent.embeddings is None:
                    raise RuntimeError(
                        f"Training bag {bag.bag_key} failed scGPT vocab gate: {ent.abstain_reason}"
                    )
                arr = np.asarray(ent.embeddings, dtype=np.float32)
                blocks.append(arr)
                slices.append((offset, offset + int(arr.shape[0])))
                offset += int(arr.shape[0])
                tr_metas.append(_bag_meta(bag))
        else:
            for bag in ordered_tr:
                res = scgpt_encoder.encode_bag(bag, train_axis_genes=axis_genes, train_axis_k_sha=axis_sha)
                if not res.gate_passed or res.embeddings is None:
                    raise RuntimeError(
                        f"Training bag {bag.bag_key} failed scGPT vocab gate: {res.abstain_reason}"
                    )
                blocks.append(res.embeddings)
                slices.append((offset, offset + int(res.embeddings.shape[0])))
                offset += int(res.embeddings.shape[0])
                tr_metas.append(_bag_meta(bag))
    else:
        raise ValueError(f"Unsupported representation={representation!r}")

    packed_x = np.concatenate(blocks, axis=0).astype(np.float32, copy=False)
    model, last_diag, _ = _train_model_on_packed_fold(
        model_name=model_name,
        representation=representation,
        fold_idx=fold_idx,
        gamma=gamma,
        train_axis_sha256=axis_sha,
        in_dim=in_dim,
        train_x_packed=packed_x,
        train_bag_slices=slices,
        train_metas=tr_metas,
        n_steps=n_steps,
        lr=lr,
        eta_min=eta_min,
        lambda_ent=lambda_ent,
        proj_dim=proj_dim,
        attn_dim=attn_dim,
        dropout=dropout,
        train_device=train_device,
    )
    total_sec = time.perf_counter() - t0
    return InnerFoldMember(
        fold_idx=fold_idx,
        model_name=model_name,
        representation=representation,
        gamma=gamma,
        train_axis_genes=axis_genes,
        train_axis_sha256=axis_sha,
        pca_encoder=pca_enc,
        model=model,
        final_train_diag=last_diag,
        train_seconds=total_sec,
        train_donors=tuple(sorted({b.donor_uid for b in ordered_tr})),
    )


@dataclass
class BagPredictionResult:
    """Complete deployment output of `Predictor_T.predict_bag(bag)`."""

    bag_key: str
    cohort_id: str
    donor_uid: str
    tissue_type: str
    lesion_uid: str
    library_uid: str
    lineage: str
    is_abstained: bool
    abstain_reason: Optional[str]
    s_bar: float
    p_T: float
    y_hat_0: Optional[int]
    y_hat_sens75: Optional[int]
    member_raw_scores: Optional[Tuple[float, ...]]
    cell_contributions: Optional[np.ndarray]  # (n_cells,) float32
    mean_attention_weights: Optional[np.ndarray]  # (n_cells,) float32
    gene_attributions: Optional[Dict[str, float]]  # sum == s_bar - mean_beta0
    gene_weights: Optional[Dict[str, float]]
    mean_beta0: Optional[float]
    inference_ms: float


@dataclass
class PredictorT:
    """Frozen 5-member ensemble predictor returned by `fit(T)` (identical for M4 & M5)."""

    status: str  # MODEL_STATUS_OK | MODEL_STATUS_DEGENERATE
    model_name: str
    representation: str
    members: List[InnerFoldMember] = field(default_factory=list)
    gamma_star: Optional[HyperparamGamma] = None
    platt: Optional[PlattCalibrator] = None
    tau_raw_0: float = 0.0
    tau_raw_sens75: float = float("nan")
    oof_achieved_sens75: float = float("nan")
    sens50_feasibility_fallback: bool = False
    oof_predictions: List[Dict[str, Any]] = field(default_factory=list)
    grid_evaluations: List[GridCandidateEval] = field(default_factory=list)
    dual_class_report: Dict[str, Any] = field(default_factory=dict)
    inner_fold_donors: List[Dict[str, Any]] = field(default_factory=list)
    fit_seconds: float = 0.0
    trainable_params_per_member: int = 0

    @property
    def is_evaluable(self) -> bool:
        return self.status == MODEL_STATUS_OK and len(self.members) == 5

    def predictor_sha256(self) -> str:
        """Exact cryptographic digest over all 5 members, gamma*, Platt (a_T, c_T), tau_sens75, and OOF."""
        h = hashlib.sha256()
        h.update(f"{self.status}|{self.model_name}|{self.representation}|".encode("utf-8"))
        if self.gamma_star is not None:
            h.update(self.gamma_star.tag().encode("utf-8"))
        if self.platt is not None:
            h.update(f"|{self.platt.a:.16g}|{self.platt.c:.16g}".encode("utf-8"))
        h.update(f"|{self.tau_raw_0:.16g}|{self.tau_raw_sens75:.16g}|".encode("utf-8"))
        for mem in self.members:
            h.update(mem.state_sha256().encode("utf-8"))
        for rec in self.oof_predictions:
            h.update(f"{rec['bag_key']}:{rec['oof_raw_score']:.12g};".encode("utf-8"))
        return h.hexdigest()

    def predict_bag(
        self,
        bag: BagExpressionInput,
        *,
        scgpt_encoder: Optional[ScGPTDeterministicEncoder] = None,
        mmap_cache: Optional[LazyMmapEmbeddingCache] = None,
        compute_gene_attribution: bool = False,
    ) -> BagPredictionResult:
        """Deployment prediction across ALL 5 fold members (abstain entire bag if ineligible or ANY member fails gate)."""
        t0 = time.perf_counter()
        if not self.is_evaluable or self.platt is None:
            return BagPredictionResult(
                bag_key=bag.bag_key,
                cohort_id=bag.cohort_id,
                donor_uid=bag.donor_uid,
                tissue_type=bag.tissue_type,
                lesion_uid=bag.lesion_uid,
                library_uid=bag.library_uid,
                lineage=bag.lineage,
                is_abstained=True,
                abstain_reason=self.status,
                s_bar=float("nan"),
                p_T=float("nan"),
                y_hat_0=None,
                y_hat_sens75=None,
                member_raw_scores=None,
                cell_contributions=None,
                mean_attention_weights=None,
                gene_attributions=None,
                gene_weights=None,
                mean_beta0=None,
                inference_ms=(time.perf_counter() - t0) * 1000.0,
            )

        if not bool(bag.is_eligible):
            inelig_reason = (
                str(bag.bag_status)
                if bag.bag_status and str(bag.bag_status) != "ELIGIBLE"
                else "ABSTAIN_INELIGIBLE_BAG"
            )
            return BagPredictionResult(
                bag_key=bag.bag_key,
                cohort_id=bag.cohort_id,
                donor_uid=bag.donor_uid,
                tissue_type=bag.tissue_type,
                lesion_uid=bag.lesion_uid,
                library_uid=bag.library_uid,
                lineage=bag.lineage,
                is_abstained=True,
                abstain_reason=inelig_reason,
                s_bar=float("nan"),
                p_T=float("nan"),
                y_hat_0=None,
                y_hat_sens75=None,
                member_raw_scores=None,
                cell_contributions=None,
                mean_attention_weights=None,
                gene_attributions=None,
                gene_weights=None,
                mean_beta0=None,
                inference_ms=(time.perf_counter() - t0) * 1000.0,
            )

        member_scores: List[float] = []
        member_probs: List[float] = []
        contrib_sum: Optional[np.ndarray] = None
        attn_sum: Optional[np.ndarray] = None
        gene_attr_accum: Dict[str, float] = {}
        gene_w_accum: Dict[str, float] = {}
        beta0_list: List[float] = []

        for mem in self.members:
            res = mem.predict_bag(
                bag,
                scgpt_encoder=scgpt_encoder,
                mmap_cache=mmap_cache,
                compute_gene_attribution=compute_gene_attribution,
            )
            if not res["gate_passed"]:
                return BagPredictionResult(
                    bag_key=bag.bag_key,
                    cohort_id=bag.cohort_id,
                    donor_uid=bag.donor_uid,
                    tissue_type=bag.tissue_type,
                    lesion_uid=bag.lesion_uid,
                    library_uid=bag.library_uid,
                    lineage=bag.lineage,
                    is_abstained=True,
                    abstain_reason=str(res["abstain_reason"]),
                    s_bar=float("nan"),
                    p_T=float("nan"),
                    y_hat_0=None,
                    y_hat_sens75=None,
                    member_raw_scores=None,
                    cell_contributions=None,
                    mean_attention_weights=None,
                    gene_attributions=None,
                    gene_weights=None,
                    mean_beta0=None,
                    inference_ms=(time.perf_counter() - t0) * 1000.0,
                )

            h_k = float(res["raw_score"])
            member_scores.append(h_k)
            member_probs.append(float(self.platt.predict_proba(h_k)))
            c_k = res["cell_contributions"]
            a_k = res["attention_weights"]
            contrib_sum = c_k.astype(np.float64) if contrib_sum is None else (contrib_sum + c_k.astype(np.float64))
            attn_sum = a_k.astype(np.float64) if attn_sum is None else (attn_sum + a_k.astype(np.float64))

            if res.get("beta0") is not None:
                beta0_list.append(float(res["beta0"]))
            if compute_gene_attribution and res.get("gene_attributions") is not None:
                for g, val in res["gene_attributions"].items():
                    gene_attr_accum[g] = gene_attr_accum.get(g, 0.0) + float(val) / float(len(self.members))
                for g, val in res["gene_weights"].items():
                    gene_w_accum[g] = gene_w_accum.get(g, 0.0) + float(val) / float(len(self.members))

        n_mem = float(len(self.members))
        s_bar = float(np.mean(member_scores))
        p_t = float(np.mean(member_probs))
        y_hat_0 = 1 if s_bar >= self.tau_raw_0 else 0
        y_hat_s75 = 1 if s_bar >= self.tau_raw_sens75 else 0
        mean_contrib = (contrib_sum / n_mem).astype(np.float32) if contrib_sum is not None else None
        mean_attn = (attn_sum / n_mem).astype(np.float32) if attn_sum is not None else None

        return BagPredictionResult(
            bag_key=bag.bag_key,
            cohort_id=bag.cohort_id,
            donor_uid=bag.donor_uid,
            tissue_type=bag.tissue_type,
            lesion_uid=bag.lesion_uid,
            library_uid=bag.library_uid,
            lineage=bag.lineage,
            is_abstained=False,
            abstain_reason=None,
            s_bar=s_bar,
            p_T=p_t,
            y_hat_0=y_hat_0,
            y_hat_sens75=y_hat_s75,
            member_raw_scores=tuple(member_scores),
            cell_contributions=mean_contrib,
            mean_attention_weights=mean_attn,
            gene_attributions=gene_attr_accum if compute_gene_attribution and gene_attr_accum else None,
            gene_weights=gene_w_accum if compute_gene_attribution and gene_w_accum else None,
            mean_beta0=float(np.mean(beta0_list)) if beta0_list else None,
            inference_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def predict_bags(
        self,
        bags: Sequence[BagExpressionInput],
        *,
        scgpt_encoder: Optional[ScGPTDeterministicEncoder] = None,
        mmap_cache: Optional[LazyMmapEmbeddingCache] = None,
        compute_gene_attribution: bool = False,
    ) -> List[BagPredictionResult]:
        return [
            self.predict_bag(
                b,
                scgpt_encoder=scgpt_encoder,
                mmap_cache=mmap_cache,
                compute_gene_attribution=compute_gene_attribution,
            )
            for b in bags
        ]


def fit_predictor(
    bags_T: Sequence[BagExpressionInput],
    *,
    model_name: str = "PairedBgMIL",
    representation: str = "PCA-32",
    inner_splits: Optional[Sequence[Tuple[Sequence[str], Sequence[str]]]] = None,
    n_inner: int = 5,
    gamma_grid: Optional[Sequence[HyperparamGamma]] = None,
    scgpt_encoder: Optional[ScGPTDeterministicEncoder] = None,
    mmap_cache: Optional[LazyMmapEmbeddingCache] = None,
    pca_fold_cache: Optional[Dict[Tuple[str, ...], FoldPCAEncoder]] = None,
    n_hvg: int = PCA_DEFAULT_N_HVG,
    n_components: int = PCA_DEFAULT_N_COMPONENTS,
    allow_dim_reduction: bool = False,
    n_steps: int = DEFAULT_TRAIN_STEPS,
    lr: float = DEFAULT_LR,
    eta_min: float = DEFAULT_ETA_MIN,
    lambda_ent: float = LAMBDA_ENT_DEFAULT,
    proj_dim: int = DEFAULT_PROJ_DIM,
    attn_dim: int = DEFAULT_ATTN_DIM,
    dropout: float = DEFAULT_DROPOUT,
    train_device: str = "cpu",
) -> PredictorT:
    """Unified CRLM V2.7 training operator `fit(T) -> Predictor_T` (shared identically by M4 and M5)."""
    t_start = time.perf_counter()
    configure_deterministic_fp32()

    eligible_bags = [b for b in bags_T if b.is_eligible]
    eligible_bags = sorted(
        eligible_bags,
        key=lambda b: (b.cohort_id, b.donor_uid, b.tissue_type, b.lesion_uid, b.bag_key),
    )

    if len({b.donor_uid for b in eligible_bags}) < n_inner and inner_splits is None:
        return PredictorT(
            status=MODEL_STATUS_DEGENERATE,
            model_name=model_name,
            representation=representation,
            dual_class_report={"dual_class_ok": False, "reason": "fewer_donors_than_n_inner"},
            fit_seconds=time.perf_counter() - t_start,
        )

    # Step 1: Split T into K=5 inner donor folds FIRST (strictly from clinical metadata)
    resolved_inner = _build_inner_splits_for_T(eligible_bags, n_inner=n_inner, inner_splits=inner_splits)

    # Step 2: Per-inner-fold AND merged OOF dual-class hard gate
    dual_ok, dual_report = _check_dual_class_gate(eligible_bags, resolved_inner)
    if not dual_ok:
        return PredictorT(
            status=MODEL_STATUS_DEGENERATE,
            model_name=model_name,
            representation=representation,
            dual_class_report=dual_report,
            inner_fold_donors=[
                {"inner_fold": k, "train_donors": tr, "val_donors": va}
                for k, (tr, va) in enumerate(resolved_inner)
            ],
            fit_seconds=time.perf_counter() - t_start,
        )

    # Step 3: For each inner fold k independently, compute G_tr(T_k) & embeddings strictly from T_k = T \ V_k!
    prepared_folds: List[_PreparedInnerFold] = []
    for k, (tr_donors, va_donors) in enumerate(resolved_inner):
        tr_set = set(tr_donors)
        va_set = set(va_donors)
        tr_bags = [b for b in eligible_bags if b.donor_uid in tr_set]
        va_bags = [b for b in eligible_bags if b.donor_uid in va_set]

        pca_enc: Optional[FoldPCAEncoder] = None
        blocks: List[np.ndarray] = []
        slices: List[Tuple[int, int]] = []
        tr_metas: List[BagMeta] = []
        val_embs: Dict[str, Optional[np.ndarray]] = {}
        offset = 0

        if representation.startswith("PCA"):
            # Fit strictly on tr_bags (NEVER touches va_bags!); optional cache keyed strictly by T_k content hashes
            if pca_fold_cache is not None:
                tr_cache_key = (
                    f"hvg{n_hvg}_c{n_components}_dr{int(allow_dim_reduction)}",
                    *tuple(f"{b.bag_key}:{b.content_sha256()}" for b in tr_bags),
                )
                pca_enc = pca_fold_cache.get(tr_cache_key)
                if pca_enc is None:
                    pca_enc = FoldPCAEncoder.fit(
                        tr_bags,
                        n_hvg=n_hvg,
                        n_components=n_components,
                        allow_dim_reduction=allow_dim_reduction,
                    )
                    pca_fold_cache[tr_cache_key] = pca_enc
            else:
                pca_enc = FoldPCAEncoder.fit(
                    tr_bags,
                    n_hvg=n_hvg,
                    n_components=n_components,
                    allow_dim_reduction=allow_dim_reduction,
                )
            axis_genes = pca_enc.train_axis_genes
            axis_sha = pca_enc.train_axis_sha256
            in_dim = pca_enc.n_components

            for bag in tr_bags:
                tr_res = pca_enc.transform_bag(bag, return_z_observed=False)
                if not tr_res.gate_passed or tr_res.embeddings is None:
                    raise RuntimeError(
                        f"Inner fold {k} training bag {bag.bag_key} failed PCA gate: {tr_res.abstain_reason}"
                    )
                blocks.append(tr_res.embeddings)
                slices.append((offset, offset + int(tr_res.embeddings.shape[0])))
                offset += int(tr_res.embeddings.shape[0])
                tr_metas.append(_bag_meta(bag))

            # Transform validation bags V_k using ONLY the already-fitted fold-k PCA
            for bag in va_bags:
                va_res = pca_enc.transform_bag(bag, return_z_observed=False)
                val_embs[bag.bag_key] = va_res.embeddings if va_res.gate_passed else None
        elif representation.startswith("scGPT"):
            if scgpt_encoder is None:
                raise ValueError("scgpt_encoder is required for scGPT representation in fit(T).")
            # Axis strictly from tr_bags ONLY!
            axis_genes, axis_sha = compute_inner_fold_train_axis(tr_bags)
            in_dim = scgpt_encoder.emb_dim

            if mmap_cache is not None:
                tr_entries = mmap_cache.get_or_encode_scgpt_bags(
                    tr_bags,
                    encoder=scgpt_encoder,
                    train_axis_genes=axis_genes,
                    train_axis_k_sha=axis_sha,
                )
                for bag in tr_bags:
                    ent = tr_entries[bag.bag_key]
                    if not ent.gate_passed or ent.embeddings is None:
                        raise RuntimeError(
                            f"Inner fold {k} training bag {bag.bag_key} failed scGPT gate: {ent.abstain_reason}"
                        )
                    arr = np.asarray(ent.embeddings, dtype=np.float32)
                    blocks.append(arr)
                    slices.append((offset, offset + int(arr.shape[0])))
                    offset += int(arr.shape[0])
                    tr_metas.append(_bag_meta(bag))

                va_entries = mmap_cache.get_or_encode_scgpt_bags(
                    va_bags,
                    encoder=scgpt_encoder,
                    train_axis_genes=axis_genes,
                    train_axis_k_sha=axis_sha,
                )
                for bag in va_bags:
                    ent = va_entries[bag.bag_key]
                    val_embs[bag.bag_key] = (
                        np.asarray(ent.embeddings, dtype=np.float32)
                        if (ent.gate_passed and ent.embeddings is not None)
                        else None
                    )
            else:
                for bag in tr_bags:
                    res = scgpt_encoder.encode_bag(bag, train_axis_genes=axis_genes, train_axis_k_sha=axis_sha)
                    if not res.gate_passed or res.embeddings is None:
                        raise RuntimeError(
                            f"Inner fold {k} training bag {bag.bag_key} failed scGPT gate: {res.abstain_reason}"
                        )
                    blocks.append(res.embeddings)
                    slices.append((offset, offset + int(res.embeddings.shape[0])))
                    offset += int(res.embeddings.shape[0])
                    tr_metas.append(_bag_meta(bag))
                for bag in va_bags:
                    res = scgpt_encoder.encode_bag(bag, train_axis_genes=axis_genes, train_axis_k_sha=axis_sha)
                    val_embs[bag.bag_key] = res.embeddings if res.gate_passed else None
        else:
            raise ValueError(f"Unsupported representation={representation!r}")

        prepared_folds.append(
            _PreparedInnerFold(
                fold_idx=k,
                train_donors=tuple(tr_donors),
                val_donors=tuple(va_donors),
                train_axis_genes=axis_genes,
                train_axis_sha256=axis_sha,
                pca_encoder=pca_enc,
                in_dim=in_dim,
                train_metas=tr_metas,
                train_x_packed=np.concatenate(blocks, axis=0).astype(np.float32, copy=False),
                train_bag_slices=slices,
                val_bags=va_bags,
                val_embeddings=val_embs,
            )
        )

    # Step 4: Evaluate hyperparameter grid over all 5 inner folds & collect merged OOF predictions
    # Loop fold-outer / gamma-inner so each inner fold's x_tensor, packed_index, and loss_spec
    # are uploaded to train_device ONCE and reused across all 32 gammas!
    grid = list(gamma_grid) if gamma_grid is not None else build_default_grid(model_name)
    grid_evals: List[GridCandidateEval] = []
    members_by_gamma: Dict[HyperparamGamma, List[InnerFoldMember]] = {g: [] for g in grid}
    oof_metas_by_gamma: Dict[HyperparamGamma, List[BagMeta]] = {g: [] for g in grid}
    oof_scores_by_gamma: Dict[HyperparamGamma, List[float]] = {g: [] for g in grid}
    oof_folds_by_gamma: Dict[HyperparamGamma, List[int]] = {g: [] for g in grid}

    dev_tr = torch.device(train_device)
    uses_attn_ent = model_name not in {"MeanPool-Linear", "PairedMLP"}

    for pf in prepared_folds:
        x_dev = torch.from_numpy(np.ascontiguousarray(pf.train_x_packed, dtype=np.float32)).to(
            device=dev_tr, dtype=torch.float32
        )
        loss_spec_pf = _PrecomputedLossSpec.from_metas(pf.train_metas, dev_tr)
        p_idx_pf: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]] = None
        if uses_attn_ent:
            n_b = len(pf.train_bag_slices)
            lengths = [e - s for s, e in pf.train_bag_slices]
            max_len = max(lengths)
            flat_idx_np = np.concatenate(
                [np.arange(L, dtype=np.int64) + i * max_len for i, L in enumerate(lengths)]
            )
            valid_np = np.zeros((n_b, max_len), dtype=bool)
            for i, L in enumerate(lengths):
                valid_np[i, :L] = True
            log_nb_np = np.asarray([math.log(float(L)) if L >= 2 else 0.0 for L in lengths], dtype=np.float32)
            p_idx_pf = (
                torch.from_numpy(flat_idx_np).to(device=dev_tr),
                torch.from_numpy(valid_np).to(device=dev_tr),
                torch.from_numpy(log_nb_np).to(device=dev_tr),
                int(max_len),
            )

        # Train EVERY candidate gamma strictly independently through `_train_model_on_packed_fold`
        # (reusing preloaded `x_dev`, `p_idx_pf`, `loss_spec_pf`) so there is ZERO cross-candidate
        # stacked-GEMM BLAS tiling coupling -> LITERAL 0.0 exact bit-for-bit grid-position invariance!
        for gamma in grid:
            model, last_diag, tr_sec = _train_model_on_packed_fold(
                model_name=model_name,
                representation=representation,
                fold_idx=pf.fold_idx,
                gamma=gamma,
                train_axis_sha256=pf.train_axis_sha256,
                in_dim=pf.in_dim,
                train_x_packed=pf.train_x_packed,
                train_bag_slices=pf.train_bag_slices,
                train_metas=pf.train_metas,
                n_steps=n_steps,
                lr=lr,
                eta_min=eta_min,
                lambda_ent=lambda_ent,
                proj_dim=proj_dim,
                attn_dim=attn_dim,
                dropout=dropout,
                train_device=train_device,
                preloaded_x_tensor=x_dev,
                preloaded_packed_index=p_idx_pf,
                preloaded_loss_spec=loss_spec_pf,
            )
            mem = InnerFoldMember(
                fold_idx=pf.fold_idx,
                model_name=model_name,
                representation=representation,
                gamma=gamma,
                train_axis_genes=pf.train_axis_genes,
                train_axis_sha256=pf.train_axis_sha256,
                pca_encoder=pf.pca_encoder,
                model=model,
                final_train_diag=last_diag,
                train_seconds=tr_sec,
                train_donors=pf.train_donors,
            )
            members_by_gamma[gamma].append(mem)

            # Evaluate inner validation fold V_k strictly in model.eval() + torch.inference_mode()
            for vbag in pf.val_bags:
                v_emb = pf.val_embeddings.get(vbag.bag_key)
                if v_emb is None:
                    continue
                sc, _, _ = model.predict_single_bag_eval(v_emb)
                oof_metas_by_gamma[gamma].append(_bag_meta(vbag))
                oof_scores_by_gamma[gamma].append(sc)
                oof_folds_by_gamma[gamma].append(pf.fold_idx)

        del x_dev, loss_spec_pf, p_idx_pf
        if train_device.startswith("xpu") and hasattr(torch, "xpu"):
            torch.xpu.empty_cache()

    oof_records_by_gamma: Dict[HyperparamGamma, Tuple[List[BagMeta], np.ndarray, List[int]]] = {}
    for gamma in grid:
        oof_arr = np.asarray(oof_scores_by_gamma[gamma], dtype=np.float64)
        oof_m = oof_metas_by_gamma[gamma]
        oof_f = oof_folds_by_gamma[gamma]
        cand_eval = evaluate_oof_metrics_for_gamma(gamma, oof_arr, oof_m)
        grid_evals.append(cand_eval)
        oof_records_by_gamma[gamma] = (oof_m, oof_arr, oof_f)

    # Step 5: Feasibility filter (Sens_LM >= 0.50) -> min J(gamma) -> exact tie-break
    best_eval, used_sens_fallback = select_hyperparameter_from_oof(grid_evals)
    gamma_star = best_eval.gamma
    best_members = members_by_gamma[gamma_star]
    best_oof_metas, best_oof_scores, best_oof_folds = oof_records_by_gamma[gamma_star]

    # Step 6: Shared weighted regularized Platt (a_T, c_T) & dual frozen working points (0.0 & sens75)
    all_w = compute_lesion_weights(best_oof_metas)
    tum_mask = np.asarray([m.tissue_type in {"PT", "LM"} for m in best_oof_metas], dtype=bool)
    tum_scores = best_oof_scores[tum_mask]
    tum_y = np.asarray([1.0 if m.tissue_type == "LM" else 0.0 for m in best_oof_metas], dtype=np.float64)[tum_mask]
    tum_w = all_w[tum_mask]

    if not (np.any(tum_y == 0.0) and np.any(tum_y == 1.0)):
        return PredictorT(
            status=MODEL_STATUS_DEGENERATE,
            model_name=model_name,
            representation=representation,
            dual_class_report={**dual_report, "post_gate_oof_dual_class_ok": False},
            fit_seconds=time.perf_counter() - t_start,
        )

    platt = fit_regularized_platt(tum_scores, tum_y, tum_w)
    tau_sens75, achieved_sens75 = compute_oof_matched_sensitivity_threshold(
        tum_scores, tum_y, tum_w, target_sens=TARGET_MATCHED_SENS
    )

    oof_rows: List[Dict[str, Any]] = []
    for meta, sc, f_k, w_b in zip(best_oof_metas, best_oof_scores, best_oof_folds, all_w):
        oof_rows.append(
            {
                "bag_key": meta.bag_key,
                "cohort_id": meta.cohort_id,
                "donor_uid": meta.donor_uid,
                "tissue_type": meta.tissue_type,
                "lesion_uid": meta.lesion_uid,
                "library_uid": meta.library_uid,
                "lineage": meta.lineage,
                "inner_val_fold": int(f_k),
                "oof_raw_score": float(sc),
                "oof_prob": float(platt.predict_proba(float(sc))),
                "y_hat_0": 1 if float(sc) >= 0.0 else 0,
                "y_hat_sens75": 1 if float(sc) >= tau_sens75 else 0,
                "lesion_weight": float(w_b),
            }
        )

    n_params = best_members[0].model.count_trainable_parameters() if best_members else 0

    return PredictorT(
        status=MODEL_STATUS_OK,
        model_name=model_name,
        representation=representation,
        members=best_members,
        gamma_star=gamma_star,
        platt=platt,
        tau_raw_0=0.0,
        tau_raw_sens75=tau_sens75,
        oof_achieved_sens75=achieved_sens75,
        sens50_feasibility_fallback=used_sens_fallback,
        oof_predictions=oof_rows,
        grid_evaluations=grid_evals,
        dual_class_report=dual_report,
        inner_fold_donors=[
            {"inner_fold": pf.fold_idx, "train_donors": list(pf.train_donors), "val_donors": list(pf.val_donors)}
            for pf in prepared_folds
        ],
        fit_seconds=time.perf_counter() - t_start,
        trainable_params_per_member=n_params,
    )


# Canonical alias referenced across M4 and M5 specifications (`P = fit(T)`)
fit = fit_predictor

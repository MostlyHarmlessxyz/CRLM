"""MixMIL (AISTATS 2024) variational wrapper with exact upstream parity, zero-var fallback, and Task B common-lesion helper.

Implements V2.7 Master Specification §1.3 item 6, Part 04 §1, and Test 11:
1. Exact upstream `mixmil==0.1.2` bag random effect formula (`qu_mu` / `qz_mu`):
     alpha_bag = sqrt(mean(qz_mu^2))
     a_{b,c}   = softmax_c(h_{b,c}^T qu_mu)
     z_tilde_b = sum_c a_{b,c} h_{b,c}
     r_b       = z_tilde_b^T qz_mu
     When sigma_{r,tr} > 0 (exact upstream unbiased sample std ddof=1):
       z_bag(b) = alpha_bag * (r_b - mu_{r,tr}) / sigma_{r,tr}
       matches official upstream `MixMIL.predict()` to < 1e-12!
     When sigma_{r,tr} == 0 (or non-finite / degenerate alpha_bag == 0):
       explicit local zero-variance safe fallback returns z_bag(b) = 0.0 (NO NaN/Inf!).
     Full bag logit: s_mixmil(b) = beta_0 + z_bag(b).
2. Strict inner-fold isolation (`T_k = T \\ V_k`), deterministic `make_torch_rng`, `configure_deterministic_fp32`,
   `model.eval()` + `torch.inference_mode()`, Task A hierarchical lesion weights, inner-OOF Platt calibration,
   and dual frozen working points (`0.0` and `sens75`).
3. Multi-Lesion Task B Common-Lesion Rule `evaluate_paired_task_b_common_lesions(preds_a, preds_b)`:
   takes per-patient per-tissue intersection L_{i,t}^{A cap B} of non-abstained lesions FIRST, keeps
   only patients with |L_{i,PT}^{A cap B}| >= 1 and |L_{i,LM}^{A cap B}| >= 1, and recomputes s_bar_{i,t}
   and D_{T,i} strictly on the EXACT same lesions!
"""

from __future__ import annotations

import hashlib
import math
import sys
import time
import types
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from crlm_v2.encoders.fold_pca import (
    BagExpressionInput,
    FoldPCAEncoder,
    PCA_DEFAULT_N_COMPONENTS,
    PCA_DEFAULT_N_HVG,
    compute_inner_fold_train_axis,
)
from crlm_v2.encoders.lazy_mmap_cache import LazyMmapEmbeddingCache
from crlm_v2.encoders.scgpt_deterministic import ScGPTDeterministicEncoder
from crlm_v2.infra.determinism import (
    configure_deterministic_fp32,
    enforce_eval_inference_mode,
    make_torch_rng,
)
from crlm_v2.models.fit_operator import (
    BagMeta,
    BagPredictionResult,
    GAMMA_TIE_TOL,
    MODEL_STATUS_DEGENERATE,
    MODEL_STATUS_OK,
    PlattCalibrator,
    SENS_FEASIBILITY_MIN,
    TARGET_MATCHED_SENS,
    _bag_meta,
    _build_inner_splits_for_T,
    _check_dual_class_gate,
    compute_lesion_weights,
    compute_oof_matched_sensitivity_threshold,
    fit_regularized_platt,
)


# ---------------------------------------------------------------------------
# 1. Official upstream `mixmil==0.1.2` safe import helper (pure-PyTorch scatter fallback if torch_scatter absent)
# ---------------------------------------------------------------------------

def _pure_torch_scatter_softmax(
    src: torch.Tensor,
    index: torch.Tensor,
    dim: int = 0,
) -> torch.Tensor:
    """Exact pure-PyTorch implementation of `torch_scatter.scatter_softmax` along dim=0."""
    if dim != 0:
        src = src.transpose(0, dim)
    n_groups = int(index.max().item()) + 1 if index.numel() > 0 else 0
    out = torch.empty_like(src)
    for g in range(n_groups):
        mask = index == g
        if bool(mask.any().item()):
            out[mask] = torch.softmax(src[mask], dim=0)
    if dim != 0:
        out = out.transpose(0, dim)
    return out


def _pure_torch_segment_add_csr(
    src: torch.Tensor,
    indptr: torch.Tensor,
) -> torch.Tensor:
    """Exact pure-PyTorch implementation of `torch_scatter.segment_add_csr` along dim=0."""
    n_groups = int(indptr.numel()) - 1
    out_shape = (n_groups, *src.shape[1:])
    out = src.new_zeros(out_shape)
    for g in range(n_groups):
        s = int(indptr[g].item())
        e = int(indptr[g + 1].item())
        if e > s:
            out[g] = torch.sum(src[s:e], dim=0)
    return out


def import_official_upstream_mixmil() -> type:
    """Import official unmodified `mixmil.model.MixMIL` installed in `.venv-v2/`.

    If the optional compiled C++ extension `torch_scatter` is unavailable (e.g. Intel XPU PyTorch),
    registers an exact pure-PyTorch shim for `scatter_softmax` and `segment_add_csr` ONLY so the
    unmodified upstream `mixmil.model.MixMIL` class can be imported and executed directly.
    Note that for 3D tensor inputs `Xs`, upstream `MixMIL.predict()` never invokes `torch_scatter`.
    """
    if "torch_scatter" not in sys.modules:
        try:
            import torch_scatter  # noqa: F401
        except ImportError:
            shim = types.ModuleType("torch_scatter")
            shim.scatter_softmax = _pure_torch_scatter_softmax  # type: ignore[attr-defined]
            shim.segment_add_csr = _pure_torch_segment_add_csr  # type: ignore[attr-defined]
            sys.modules["torch_scatter"] = shim

    from mixmil.model import MixMIL  # type: ignore[import-untyped]

    return MixMIL


# ---------------------------------------------------------------------------
# 2. Exact MixMIL bag random-effect formula (positive-var upstream parity + zero-var safe fallback)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MixMILBagRandomEffectResult:
    """Outputs of exact MixMIL random effect & full logit computation."""

    z_bag: np.ndarray  # (n_bags,) float64 pure bag random effect
    logits: np.ndarray  # (n_bags,) float64 full logit beta_0 + z_bag
    raw_r: np.ndarray  # (n_bags,) float64 unscaled r_b = z_tilde_b^T qz_mu
    alpha_bag: float  # sqrt(mean(qz_mu^2))
    mu_r_tr: float
    sigma_r_tr: float  # exact unbiased sample std (ddof=1)
    attention_weights: List[np.ndarray]  # per-bag (n_cells,) float64
    used_zero_var_fallback: bool


MIXMIL_ZERO_VAR_REL_TOL: float = 1e-12


def _stable_softmax_1d(x: np.ndarray) -> np.ndarray:
    m = float(np.max(x))
    ex = np.exp(x - m)
    return ex / float(np.sum(ex))


def _is_zero_variance_scale(mu: float, sigma: float, values: Optional[np.ndarray] = None) -> bool:
    """Return True when sample spread is non-finite or indistinguishable from constant (FP noise)."""
    if not (np.isfinite(mu) and np.isfinite(sigma)):
        return True
    tol = MIXMIL_ZERO_VAR_REL_TOL * max(1.0, abs(float(mu)))
    if float(sigma) <= tol:
        return True
    if values is not None and values.size >= 2:
        ptp = float(np.max(values) - np.min(values))
        if (not np.isfinite(ptp)) or ptp <= tol:
            return True
    return False


def _compute_mixmil_u_and_alpha(
    bag_features: Sequence[np.ndarray] | np.ndarray,
    qu_mu: np.ndarray,
    qz_mu: np.ndarray,
) -> Tuple[torch.Tensor, torch.Tensor, List[np.ndarray]]:
    """Compute exact upstream PyTorch float64 normalized bag responses `u_b` and `b = sqrt(mean(qz_mu^2))`."""
    u_vec_np = np.asarray(qu_mu, dtype=np.float64).reshape(-1)
    z_vec_np = np.asarray(qz_mu, dtype=np.float64).reshape(-1)
    if u_vec_np.shape != z_vec_np.shape:
        raise ValueError(f"qu_mu shape {u_vec_np.shape} != qz_mu shape {z_vec_np.shape}")

    u_t = torch.from_numpy(np.ascontiguousarray(u_vec_np, dtype=np.float64))
    z_t = torch.from_numpy(np.ascontiguousarray(z_vec_np, dtype=np.float64))
    b_t = torch.sqrt((z_t ** 2).mean(0))

    bags_list: List[np.ndarray]
    if isinstance(bag_features, torch.Tensor):
        bag_features = bag_features.detach().cpu().numpy()
    is_3d_tensor = isinstance(bag_features, np.ndarray) and bag_features.ndim == 3
    if is_3d_tensor:
        arr_3d = np.ascontiguousarray(bag_features, dtype=np.float64)
        if arr_3d.shape[1] == 0:
            raise ValueError(f"Bag tensor must have n_cells >= 1, got {arr_3d.shape}")
        if arr_3d.shape[2] != u_vec_np.shape[0]:
            raise ValueError(f"Bag feature dim {arr_3d.shape[2]} != Q={u_vec_np.shape[0]}")
        bags_list = [arr_3d[i] for i in range(arr_3d.shape[0])]
    else:
        bags_list = [np.ascontiguousarray(b, dtype=np.float64) for b in bag_features]
        for i, h_b in enumerate(bags_list):
            if h_b.ndim != 2 or h_b.shape[0] == 0:
                raise ValueError(f"Bag {i} must have shape (n_cells >= 1, Q), got {h_b.shape}")
            if h_b.shape[1] != u_vec_np.shape[0]:
                raise ValueError(f"Bag {i} feature dim {h_b.shape[1]} != Q={u_vec_np.shape[0]}")

    b_val = float(b_t.item())
    if (not np.isfinite(b_val)) or b_val <= 0.0:
        u_zeros = torch.zeros((len(bags_list),), dtype=torch.float64)
        attns = [
            torch.softmax(torch.einsum("iq,q->i", torch.from_numpy(h_b), u_t), dim=0).numpy()
            for h_b in bags_list
        ]
        return u_zeros, b_t, attns

    eta_t = z_t / b_t
    with torch.inference_mode():
        if is_3d_tensor and len(bags_list) > 0:
            # Bit-for-bit identical einsum order to official upstream `MixMIL._calc_bag_emb_effect_tensor`!
            xs_t = torch.from_numpy(arr_3d)  # (N, I, Q)
            w_logits = torch.einsum("niq,q->ni", xs_t, u_t)
            w_t = torch.softmax(w_logits, dim=1)
            t_t = torch.einsum("niq,q->ni", xs_t, eta_t)
            u_vals_t = torch.einsum("ni,ni->n", w_t, t_t)
            attn_list = [w_t[i].numpy().copy() for i in range(w_t.shape[0])]
        else:
            u_parts: List[torch.Tensor] = []
            attn_list = []
            for h_b in bags_list:
                x_t = torch.from_numpy(h_b)
                w_logits = torch.einsum("iq,q->i", x_t, u_t)
                a_t = torch.softmax(w_logits, dim=0)
                t_t = torch.einsum("iq,q->i", x_t, eta_t)
                u_parts.append(torch.sum(a_t * t_t))
                attn_list.append(a_t.numpy().copy())
            u_vals_t = torch.stack(u_parts, dim=0) if u_parts else torch.zeros((0,), dtype=torch.float64)

    return u_vals_t, b_t, attn_list


def compute_mixmil_raw_bag_responses(
    bag_features: Sequence[np.ndarray] | np.ndarray,
    qu_mu: np.ndarray,
    qz_mu: np.ndarray,
) -> Tuple[np.ndarray, float, List[np.ndarray]]:
    """Compute raw MixMIL responses `r_b = alpha_bag * u_b` and `alpha_bag = sqrt(mean(qz_mu^2))`."""
    u_vals_t, b_t, attn_list = _compute_mixmil_u_and_alpha(bag_features, qu_mu, qz_mu)
    alpha_bag = float(b_t.item())
    r_vals = (b_t * u_vals_t).numpy().astype(np.float64, copy=True)
    return r_vals, alpha_bag, attn_list


def compute_mixmil_bag_random_effect(
    bag_features: Sequence[np.ndarray] | np.ndarray,
    *,
    qu_mu: np.ndarray,
    qz_mu: np.ndarray,
    beta_0: float = 0.0,
    mu_r_tr: Optional[float] = None,
    sigma_r_tr: Optional[float] = None,
    mean_u_tr: Optional[float] = None,
    std_u_tr: Optional[float] = None,
) -> MixMILBagRandomEffectResult:
    """Compute MixMIL bag random effect `z_bag(b)` and full logit `beta_0 + z_bag(b)`.

    Matches official upstream `MixMIL.predict(X_bag)` bit-for-bit (`< 1e-15`, well inside `< 1e-12`)
    in `torch.float64` whenever `sigma_r_tr > 0` (even at large offsets or small SD ~1e-7),
    and explicitly returns `z_bag(b) = 0.0` whenever spread is zero or indistinguishable from constant FP noise.
    """
    u_vals_t, b_t, attn_list = _compute_mixmil_u_and_alpha(bag_features, qu_mu, qz_mu)
    alpha_bag = float(b_t.item())
    r_vals = (b_t * u_vals_t).numpy().astype(np.float64, copy=True)

    if (not np.isfinite(alpha_bag)) or alpha_bag <= 0.0:
        z_bag = np.zeros_like(r_vals, dtype=np.float64)
        return MixMILBagRandomEffectResult(
            z_bag=z_bag,
            logits=float(beta_0) + z_bag,
            raw_r=r_vals,
            alpha_bag=alpha_bag,
            mu_r_tr=0.0 if mu_r_tr is None else float(mu_r_tr),
            sigma_r_tr=0.0,
            attention_weights=attn_list,
            used_zero_var_fallback=True,
        )

    u_vals_np = u_vals_t.numpy()
    if mean_u_tr is not None and std_u_tr is not None:
        # Direct unscaled (mean_u, std_u) path: zero alpha_bag multiply/divide round-trip loss!
        mean_u = float(mean_u_tr)
        std_u = float(std_u_tr)
        mean_u_t = torch.tensor(mean_u, dtype=torch.float64)
        std_u_t = torch.tensor(std_u, dtype=torch.float64)
        mu_eff = alpha_bag * mean_u if mu_r_tr is None else float(mu_r_tr)
        sig_eff = alpha_bag * std_u if sigma_r_tr is None else float(sigma_r_tr)
        if _is_zero_variance_scale(mean_u, std_u):
            z_bag = np.zeros_like(r_vals, dtype=np.float64)
            sig_eff = 0.0
            used_fb = True
        else:
            z_bag = (b_t * (u_vals_t - mean_u_t) / std_u_t).numpy().astype(np.float64, copy=True)
            used_fb = False
    elif mu_r_tr is None or sigma_r_tr is None:
        mean_u_t = u_vals_t.mean(0) if u_vals_t.numel() > 0 else torch.tensor(0.0, dtype=torch.float64)
        std_u_t = u_vals_t.std(0, correction=1) if u_vals_t.numel() >= 2 else torch.tensor(0.0, dtype=torch.float64)
        mean_u = float(mean_u_t.item())
        std_u = float(std_u_t.item())
        mu_eff = alpha_bag * mean_u
        sig_eff = alpha_bag * std_u
        if _is_zero_variance_scale(mean_u, std_u, u_vals_np):
            z_bag = np.zeros_like(r_vals, dtype=np.float64)
            sig_eff = 0.0
            used_fb = True
        else:
            # Exact upstream PyTorch float64 order: `b * (u - mean) / std`
            z_bag = (b_t * (u_vals_t - mean_u_t) / std_u_t).numpy().astype(np.float64, copy=True)
            used_fb = False
    else:
        mu_eff = float(mu_r_tr)
        sig_eff = float(sigma_r_tr)
        mean_u_t = torch.tensor(mu_eff, dtype=torch.float64) / b_t
        std_u_t = torch.tensor(sig_eff, dtype=torch.float64) / b_t
        mean_u = float(mean_u_t.item())
        std_u = float(std_u_t.item())
        if _is_zero_variance_scale(mu_eff, sig_eff) or _is_zero_variance_scale(mean_u, std_u):
            z_bag = np.zeros_like(r_vals, dtype=np.float64)
            used_fb = True
        else:
            z_bag = (b_t * (u_vals_t - mean_u_t) / std_u_t).numpy().astype(np.float64, copy=True)
            used_fb = False

    logits = float(beta_0) + z_bag
    return MixMILBagRandomEffectResult(
        z_bag=z_bag,
        logits=logits,
        raw_r=r_vals,
        alpha_bag=alpha_bag,
        mu_r_tr=mu_eff,
        sigma_r_tr=sig_eff,
        attention_weights=attn_list,
        used_zero_var_fallback=used_fb,
    )


def compute_upstream_compatible_scaling(
    train_bag_features: Sequence[np.ndarray] | np.ndarray,
    *,
    qu_mu: np.ndarray,
    qz_mu: np.ndarray,
) -> Tuple[float, float, float, float]:
    """Compute both CRLM `(mu_r_tr, sigma_r_tr)` and upstream `MixMIL` `(mean_u_tr, std_u_tr)` scaling tuples."""
    u_tr_t, b_t, _ = _compute_mixmil_u_and_alpha(train_bag_features, qu_mu, qz_mu)
    alpha_bag = float(b_t.item())
    mean_u = float(u_tr_t.mean(0).item()) if u_tr_t.numel() > 0 else 0.0
    std_u = float(u_tr_t.std(0, correction=1).item()) if u_tr_t.numel() >= 2 else 0.0
    if _is_zero_variance_scale(mean_u, std_u, u_tr_t.numpy()):
        std_u = 0.0
    if np.isfinite(alpha_bag) and alpha_bag > 0.0:
        mu_r = alpha_bag * mean_u
        sig_r = alpha_bag * std_u
    else:
        mu_r = 0.0
        sig_r = 0.0
        mean_u = 0.0
        std_u = 0.0
    return mu_r, sig_r, mean_u, std_u


# ---------------------------------------------------------------------------
# 3. Deterministic Variational MixMIL Module & Inner-Fold Trainer
# ---------------------------------------------------------------------------

class DeterministicMixMILModule(nn.Module):
    """Self-contained deterministic mean-field variational MixMIL (Engelmann et al., AISTATS 2024)."""

    def __init__(self, in_dim: int, *, seed_tokens: Sequence[object] = ("mixmil",)) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        gen = make_torch_rng("cpu", "torch_init", "mixmil", self.in_dim, *seed_tokens)

        q_mu_init = torch.randn((2 * self.in_dim,), generator=gen, dtype=torch.float32) * (1.0 / math.sqrt(max(1, self.in_dim)))
        # Start attention weights slightly smaller so softmax starts near-uniform
        q_mu_init[: self.in_dim] *= 0.25

        self.q_mu = nn.Parameter(q_mu_init)
        self.q_logvar = nn.Parameter(torch.full((2 * self.in_dim,), math.log(0.1), dtype=torch.float32))
        self.log_sigma_u = nn.Parameter(torch.tensor(0.5 * math.log(0.5), dtype=torch.float32))
        self.log_sigma_z = nn.Parameter(torch.tensor(0.5 * math.log(0.5), dtype=torch.float32))
        self.beta_0 = nn.Parameter(torch.zeros((), dtype=torch.float32))

    @property
    def qu_mu(self) -> torch.Tensor:
        return self.q_mu[: self.in_dim]

    @property
    def qz_mu(self) -> torch.Tensor:
        return self.q_mu[self.in_dim :]

    def kl_divergence(self) -> torch.Tensor:
        """Exact analytical KL(N(q_mu, diag(exp(q_logvar))) || N(0, diag(sigma_u^2, sigma_z^2)))."""
        q_var = torch.exp(torch.clamp(self.q_logvar, min=-12.0, max=6.0))
        prior_logvar_u = 2.0 * torch.clamp(self.log_sigma_u, min=-4.0, max=4.0).expand(self.in_dim)
        prior_logvar_z = 2.0 * torch.clamp(self.log_sigma_z, min=-4.0, max=4.0).expand(self.in_dim)
        prior_logvar = torch.cat([prior_logvar_u, prior_logvar_z], dim=0)
        prior_var = torch.exp(prior_logvar)
        kl_elem = 0.5 * (
            prior_logvar - torch.clamp(self.q_logvar, min=-12.0, max=6.0)
            + (q_var + self.q_mu * self.q_mu) / prior_var
            - 1.0
        )
        return torch.sum(kl_elem)

    def forward_mc_packed(
        self,
        x_all: torch.Tensor,  # (N_cells, Q)
        packed_index: Tuple[torch.Tensor, int, int],
        *,
        n_samples: int = 8,
        eps_noise: Optional[torch.Tensor] = None,  # (2*Q, S)
    ) -> torch.Tensor:
        """Vectorized MC forward returning `(n_bags, n_samples)` logits `beta_0 + z_bag`."""
        flat_idx, n_bags, max_len = packed_index
        total_slots = n_bags * max_len
        q_std = torch.exp(0.5 * torch.clamp(self.q_logvar, min=-12.0, max=6.0))
        if eps_noise is None:
            eps_noise = torch.zeros((2 * self.in_dim, n_samples), device=x_all.device, dtype=x_all.dtype)
        beta = self.q_mu.unsqueeze(1) + q_std.unsqueeze(1) * eps_noise  # (2*Q, S)
        beta_u = beta[: self.in_dim, :]  # (Q, S)
        beta_z = beta[self.in_dim :, :]  # (Q, S)

        alpha_bag = torch.sqrt(torch.mean(beta_z * beta_z, dim=0, keepdim=True) + 1e-12)  # (1, S)
        eta = beta_z / alpha_bag  # (Q, S)

        # Single matmul for all cells x all MC samples: (N, S)
        attn_logits = x_all @ beta_u  # (N, S)
        cell_eta = x_all @ eta  # (N, S)

        # Scatter into (S, B, max_len)
        flat_idx_s = flat_idx.unsqueeze(0).expand(n_samples, -1)  # (S, N)
        a_2d = x_all.new_full((n_samples, total_slots), float("-inf")).scatter(1, flat_idx_s, attn_logits.T).view(
            n_samples, n_bags, max_len
        )
        e_2d = x_all.new_zeros((n_samples, total_slots)).scatter(1, flat_idx_s, cell_eta.T).view(
            n_samples, n_bags, max_len
        )
        w_2d = F.softmax(a_2d, dim=2)
        u_raw = torch.sum(w_2d * e_2d, dim=2).T  # (n_bags, S)

        u_f64 = u_raw.to(torch.float64)
        mean_u = torch.mean(u_f64, dim=0, keepdim=True)
        if n_bags >= 2:
            std_u = torch.std(u_f64, dim=0, unbiased=True, keepdim=True)
            ptp_u = torch.max(u_f64, dim=0, keepdim=True).values - torch.min(u_f64, dim=0, keepdim=True).values
            tol_u = MIXMIL_ZERO_VAR_REL_TOL * torch.clamp(torch.abs(mean_u), min=1.0)
            valid = torch.isfinite(std_u) & (std_u > tol_u) & (ptp_u > tol_u)
            safe_std = torch.where(valid, std_u, torch.ones_like(std_u))
            z_f64 = torch.where(
                valid,
                alpha_bag.to(torch.float64) * (u_f64 - mean_u) / safe_std,
                torch.zeros_like(u_f64),
            )
            z_bag = z_f64.to(dtype=u_raw.dtype)
        else:
            z_bag = torch.zeros_like(u_raw)

        return self.beta_0 + z_bag

    def count_trainable_parameters(self) -> int:
        return int(sum(p.numel() for p in self.parameters() if p.requires_grad))


def _build_packed_scatter_index(
    bag_slices: Sequence[Tuple[int, int]],
    device: torch.device,
) -> Tuple[torch.Tensor, int, int]:
    n_bags = len(bag_slices)
    lengths = [e - s for s, e in bag_slices]
    max_len = max(lengths)
    flat_idx_np = np.concatenate(
        [np.arange(L, dtype=np.int64) + i * max_len for i, L in enumerate(lengths)]
    )
    return torch.from_numpy(flat_idx_np).to(device=device), n_bags, int(max_len)


@dataclass
class MixMILFoldMember:
    """One inner-fold MixMIL member trained strictly on T_k = T \\ V_k."""

    fold_idx: int
    representation: str
    kl_weight: float
    train_axis_genes: Tuple[str, ...]
    train_axis_sha256: str
    pca_encoder: Optional[FoldPCAEncoder]
    feat_mean: np.ndarray  # (Q,) float64
    feat_factor: np.ndarray  # (Q,) float64 = std * sqrt(Q)
    qu_mu: np.ndarray  # (Q,) float64
    qz_mu: np.ndarray  # (Q,) float64
    beta_0: float
    alpha_bag: float
    mu_r_tr: float
    sigma_r_tr: float
    n_params: int
    train_donors: Tuple[str, ...] = ()
    mean_u_tr: float = 0.0
    std_u_tr: float = 0.0

    def predict_bag(
        self,
        bag: BagExpressionInput,
        *,
        scgpt_encoder: Optional[ScGPTDeterministicEncoder] = None,
        mmap_cache: Optional[LazyMmapEmbeddingCache] = None,
        precomputed_emb: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        if precomputed_emb is not None:
            emb = np.asarray(precomputed_emb, dtype=np.float64)
        elif self.representation.startswith("PCA"):
            assert self.pca_encoder is not None
            tr = self.pca_encoder.transform_bag(bag, return_z_observed=False)
            if not tr.gate_passed or tr.embeddings is None:
                return {"gate_passed": False, "abstain_reason": tr.abstain_reason}
            emb = np.asarray(tr.embeddings, dtype=np.float64)
        elif self.representation.startswith("scGPT"):
            if mmap_cache is not None and scgpt_encoder is not None:
                ent = mmap_cache.get_or_encode_scgpt_bags(
                    [bag],
                    encoder=scgpt_encoder,
                    train_axis_genes=self.train_axis_genes,
                    train_axis_k_sha=self.train_axis_sha256,
                )[bag.bag_key]
                if not ent.gate_passed or ent.embeddings is None:
                    return {"gate_passed": False, "abstain_reason": ent.abstain_reason}
                emb = np.asarray(ent.embeddings, dtype=np.float64)
            elif scgpt_encoder is not None:
                res = scgpt_encoder.encode_bag(
                    bag,
                    train_axis_genes=self.train_axis_genes,
                    train_axis_k_sha=self.train_axis_sha256,
                )
                if not res.gate_passed or res.embeddings is None:
                    return {"gate_passed": False, "abstain_reason": res.abstain_reason}
                emb = np.asarray(res.embeddings, dtype=np.float64)
            else:
                raise ValueError("scgpt_encoder is required for scGPT MixMIL prediction.")
        else:
            raise ValueError(f"Unsupported representation={self.representation!r}")

        if emb.shape[0] == 0:
            return {"gate_passed": False, "abstain_reason": "ABSTAIN_EMPTY_BAG"}

        h_norm = (emb - self.feat_mean) / self.feat_factor
        eff = compute_mixmil_bag_random_effect(
            h_norm[None, :, :],
            qu_mu=self.qu_mu,
            qz_mu=self.qz_mu,
            beta_0=self.beta_0,
            mu_r_tr=self.mu_r_tr,
            sigma_r_tr=self.sigma_r_tr,
            mean_u_tr=self.mean_u_tr,
            std_u_tr=self.std_u_tr,
        )
        a_b = eff.attention_weights[0]
        # Additive cell contribution relative to bag logit: z_bag(b) = sum_c a_{b,c} * phi_unit_c
        if not eff.used_zero_var_fallback and self.std_u_tr > 0.0 and self.alpha_bag > 0.0:
            eta = self.qz_mu / self.alpha_bag
            cell_u = h_norm @ eta
            phi_c = a_b * (self.alpha_bag * (cell_u - self.mean_u_tr) / self.std_u_tr)
        else:
            phi_c = np.zeros_like(a_b, dtype=np.float64)

        return {
            "gate_passed": True,
            "abstain_reason": None,
            "raw_score": float(eff.logits[0]),
            "z_bag": float(eff.z_bag[0]),
            "beta0": float(self.beta_0),
            "attention_weights": a_b.astype(np.float32),
            "cell_contributions": phi_c.astype(np.float32),
            "used_zero_var_fallback": bool(eff.used_zero_var_fallback),
        }


@dataclass
class MixMILPredictorT:
    """Frozen 5-member MixMIL ensemble."""

    status: str
    representation: str
    model_name: str = "MixMIL"
    members: List[MixMILFoldMember] = field(default_factory=list)
    best_kl_weight: float = 1.0
    platt: Optional[PlattCalibrator] = None
    tau_raw_0: float = 0.0
    tau_raw_sens75: float = float("nan")
    oof_achieved_sens75: float = float("nan")
    oof_predictions: List[Dict[str, Any]] = field(default_factory=list)
    dual_class_report: Dict[str, Any] = field(default_factory=dict)
    fit_seconds: float = 0.0
    trainable_params_per_member: int = 0

    @property
    def is_evaluable(self) -> bool:
        return self.status == MODEL_STATUS_OK and len(self.members) == 5

    def predict_bag(
        self,
        bag: BagExpressionInput,
        *,
        scgpt_encoder: Optional[ScGPTDeterministicEncoder] = None,
        mmap_cache: Optional[LazyMmapEmbeddingCache] = None,
    ) -> BagPredictionResult:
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

        member_scores: List[float] = []
        member_probs: List[float] = []
        contrib_sum: Optional[np.ndarray] = None
        attn_sum: Optional[np.ndarray] = None
        beta0s: List[float] = []

        for mem in self.members:
            res = mem.predict_bag(bag, scgpt_encoder=scgpt_encoder, mmap_cache=mmap_cache)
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
            sc = float(res["raw_score"])
            member_scores.append(sc)
            member_probs.append(float(self.platt.predict_proba(sc)))
            beta0s.append(float(res["beta0"]))
            c_k = res["cell_contributions"].astype(np.float64)
            a_k = res["attention_weights"].astype(np.float64)
            contrib_sum = c_k if contrib_sum is None else (contrib_sum + c_k)
            attn_sum = a_k if attn_sum is None else (attn_sum + a_k)

        n_m = float(len(self.members))
        s_bar = float(np.mean(member_scores))
        p_t = float(np.mean(member_probs))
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
            y_hat_0=1 if s_bar >= self.tau_raw_0 else 0,
            y_hat_sens75=1 if s_bar >= self.tau_raw_sens75 else 0,
            member_raw_scores=tuple(member_scores),
            cell_contributions=(contrib_sum / n_m).astype(np.float32) if contrib_sum is not None else None,
            mean_attention_weights=(attn_sum / n_m).astype(np.float32) if attn_sum is not None else None,
            gene_attributions=None,
            gene_weights=None,
            mean_beta0=float(np.mean(beta0s)) if beta0s else None,
            inference_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def predict_bags(
        self,
        bags: Sequence[BagExpressionInput],
        *,
        scgpt_encoder: Optional[ScGPTDeterministicEncoder] = None,
        mmap_cache: Optional[LazyMmapEmbeddingCache] = None,
    ) -> List[BagPredictionResult]:
        return [
            self.predict_bag(b, scgpt_encoder=scgpt_encoder, mmap_cache=mmap_cache)
            for b in bags
        ]


def _train_single_mixmil_member(
    *,
    fold_idx: int,
    representation: str,
    kl_weight: float,
    train_axis_genes: Tuple[str, ...],
    train_axis_sha256: str,
    pca_encoder: Optional[FoldPCAEncoder],
    train_donors: Tuple[str, ...],
    train_bag_embs: Sequence[np.ndarray],
    train_metas: Sequence[BagMeta],
    n_steps: int = 200,
    lr: float = 1e-2,
    n_mc_samples: int = 8,
    train_device: str = "cpu",
) -> MixMILFoldMember:
    configure_deterministic_fp32()
    all_tr = np.concatenate(train_bag_embs, axis=0).astype(np.float64, copy=False)
    in_dim = int(all_tr.shape[1])
    # Exact upstream MixMIL `normalize_feats(norm_factor="std_sqrt")` fitted strictly on T_k
    feat_mean = np.mean(all_tr, axis=0)
    feat_std = np.std(all_tr, axis=0, ddof=0)
    feat_factor = np.where(feat_std > 1e-8, feat_std * math.sqrt(float(in_dim)), math.sqrt(float(in_dim)))

    norm_bags = [((b.astype(np.float64, copy=False) - feat_mean) / feat_factor) for b in train_bag_embs]
    slices: List[Tuple[int, int]] = []
    off = 0
    for nb in norm_bags:
        slices.append((off, off + int(nb.shape[0])))
        off += int(nb.shape[0])
    x_packed_np = np.concatenate(norm_bags, axis=0).astype(np.float32, copy=False)

    dev = torch.device(train_device)
    x_dev = torch.from_numpy(np.ascontiguousarray(x_packed_np, dtype=np.float32)).to(device=dev, dtype=torch.float32)
    packed_idx = _build_packed_scatter_index(slices, dev)

    y_np = np.asarray([1.0 if m.tissue_type == "LM" else 0.0 for m in train_metas], dtype=np.float32)
    w_np = compute_lesion_weights(train_metas).astype(np.float32)
    w_sum = float(np.sum(w_np))
    if w_sum > 0.0:
        w_np = w_np / w_sum
    y_dev = torch.from_numpy(y_np).to(device=dev)
    w_dev = torch.from_numpy(w_np).to(device=dev)

    donors_sha = hashlib.sha256(",".join(train_donors).encode("utf-8")).hexdigest()[:16]
    seed_toks = (representation, fold_idx, f"kl{kl_weight:g}", train_axis_sha256[:16], donors_sha)
    model = DeterministicMixMILModule(in_dim=in_dim, seed_tokens=seed_toks).to(device=dev, dtype=torch.float32)
    model.train()

    optimizer = torch.optim.Adam(model.parameters(), lr=float(lr), weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(n_steps)), eta_min=1e-4)

    # Pre-generate deterministic MC noise on CPU generator (exact cross-backend repeatability!)
    mc_gen = make_torch_rng("cpu", "torch_init", "mixmil_mc", *seed_toks)
    n_tr_bags = float(max(1, len(train_metas)))

    for _step in range(int(n_steps)):
        optimizer.zero_grad(set_to_none=True)
        eps = torch.randn((2 * in_dim, int(n_mc_samples)), generator=mc_gen, dtype=torch.float32).to(device=dev)
        logits_bs = model.forward_mc_packed(x_dev, packed_idx, n_samples=int(n_mc_samples), eps_noise=eps)
        y_exp = y_dev.unsqueeze(1).expand_as(logits_bs)
        bce_bs = F.binary_cross_entropy_with_logits(logits_bs, y_exp, reduction="none")
        nll = torch.sum(w_dev.unsqueeze(1) * bce_bs, dim=0).mean()
        kl_term = (float(kl_weight) / n_tr_bags) * model.kl_divergence()
        loss = nll + kl_term
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        optimizer.step()
        scheduler.step()

    if train_device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif train_device.startswith("xpu") and hasattr(torch, "xpu"):
        torch.xpu.synchronize()

    model = model.to(device="cpu", dtype=torch.float32)
    enforce_eval_inference_mode(model, freeze_params=False)

    with torch.inference_mode():
        qu_mu_np = model.qu_mu.detach().cpu().numpy().astype(np.float64)
        qz_mu_np = model.qz_mu.detach().cpu().numpy().astype(np.float64)
        beta0_val = float(model.beta_0.detach().cpu().item())

    # Freeze training-fold unscaled (mean_u_tr, std_u_tr) & scaled (mu_r_tr, sigma_r_tr) strictly on T_k!
    scaling_input: Sequence[np.ndarray] | np.ndarray = (
        np.stack(norm_bags, axis=0) if (len(norm_bags) > 0 and len({nb.shape[0] for nb in norm_bags}) == 1) else norm_bags
    )
    mu_r_tr, sigma_r_tr, mean_u_tr, std_u_tr = compute_upstream_compatible_scaling(
        scaling_input, qu_mu=qu_mu_np, qz_mu=qz_mu_np
    )
    alpha_bag = float(torch.sqrt((torch.from_numpy(np.ascontiguousarray(qz_mu_np, dtype=np.float64)) ** 2).mean(0)).item())

    del x_dev, packed_idx
    return MixMILFoldMember(
        fold_idx=fold_idx,
        representation=representation,
        kl_weight=float(kl_weight),
        train_axis_genes=train_axis_genes,
        train_axis_sha256=train_axis_sha256,
        pca_encoder=pca_encoder,
        feat_mean=feat_mean,
        feat_factor=feat_factor,
        qu_mu=qu_mu_np,
        qz_mu=qz_mu_np,
        beta_0=beta0_val,
        alpha_bag=alpha_bag,
        mu_r_tr=mu_r_tr,
        sigma_r_tr=sigma_r_tr,
        n_params=model.count_trainable_parameters(),
        train_donors=train_donors,
        mean_u_tr=mean_u_tr,
        std_u_tr=std_u_tr,
    )


def fit_mixmil_predictor(
    bags_T: Sequence[BagExpressionInput],
    *,
    representation: str = "PCA-32",
    inner_splits: Optional[Sequence[Tuple[Sequence[str], Sequence[str]]]] = None,
    n_inner: int = 5,
    kl_grid: Sequence[float] = (0.1, 1.0),
    scgpt_encoder: Optional[ScGPTDeterministicEncoder] = None,
    mmap_cache: Optional[LazyMmapEmbeddingCache] = None,
    pca_fold_cache: Optional[Dict[Tuple[str, ...], FoldPCAEncoder]] = None,
    n_hvg: int = PCA_DEFAULT_N_HVG,
    n_components: int = PCA_DEFAULT_N_COMPONENTS,
    n_steps: int = 200,
    lr: float = 1e-2,
    n_mc_samples: int = 8,
    train_device: str = "cpu",
) -> MixMILPredictorT:
    """Fit 5-member variational MixMIL strictly inside inner folds with inner-OOF Platt calibration."""
    t_start = time.perf_counter()
    configure_deterministic_fp32()

    eligible_bags = sorted(
        [b for b in bags_T if b.is_eligible],
        key=lambda b: (b.cohort_id, b.donor_uid, b.tissue_type, b.lesion_uid, b.bag_key),
    )
    if len({b.donor_uid for b in eligible_bags}) < n_inner and inner_splits is None:
        return MixMILPredictorT(
            status=MODEL_STATUS_DEGENERATE,
            representation=representation,
            dual_class_report={"dual_class_ok": False, "reason": "fewer_donors_than_n_inner"},
            fit_seconds=time.perf_counter() - t_start,
        )

    resolved_inner = _build_inner_splits_for_T(eligible_bags, n_inner=n_inner, inner_splits=inner_splits)
    dual_ok, dual_report = _check_dual_class_gate(eligible_bags, resolved_inner)
    if not dual_ok:
        return MixMILPredictorT(
            status=MODEL_STATUS_DEGENERATE,
            representation=representation,
            dual_class_report=dual_report,
            fit_seconds=time.perf_counter() - t_start,
        )

    prepared: List[Dict[str, Any]] = []
    for k, (tr_donors, va_donors) in enumerate(resolved_inner):
        tr_set = set(tr_donors)
        va_set = set(va_donors)
        tr_bags = [b for b in eligible_bags if b.donor_uid in tr_set]
        tr_tum_bags = [b for b in tr_bags if b.tissue_type in {"PT", "LM"}]
        va_bags = [b for b in eligible_bags if b.donor_uid in va_set]

        pca_enc: Optional[FoldPCAEncoder] = None
        tr_embs: List[np.ndarray] = []
        tr_metas: List[BagMeta] = []
        va_embs: Dict[str, Optional[np.ndarray]] = {}

        if representation.startswith("PCA"):
            if pca_fold_cache is not None:
                tr_key = (
                    f"hvg{n_hvg}_c{n_components}",
                    *tuple(f"{b.bag_key}:{b.content_sha256()}" for b in tr_bags),
                )
                pca_enc = pca_fold_cache.get(tr_key)
                if pca_enc is None:
                    pca_enc = FoldPCAEncoder.fit(tr_bags, n_hvg=n_hvg, n_components=n_components)
                    pca_fold_cache[tr_key] = pca_enc
            else:
                pca_enc = FoldPCAEncoder.fit(tr_bags, n_hvg=n_hvg, n_components=n_components)
            axis_genes = pca_enc.train_axis_genes
            axis_sha = pca_enc.train_axis_sha256
            for bag in tr_tum_bags:
                res = pca_enc.transform_bag(bag, return_z_observed=False)
                if not res.gate_passed or res.embeddings is None:
                    raise RuntimeError(f"Train bag {bag.bag_key} failed PCA gate: {res.abstain_reason}")
                tr_embs.append(res.embeddings)
                tr_metas.append(_bag_meta(bag))
            for bag in va_bags:
                res = pca_enc.transform_bag(bag, return_z_observed=False)
                va_embs[bag.bag_key] = res.embeddings if res.gate_passed else None
        elif representation.startswith("scGPT"):
            if scgpt_encoder is None:
                raise ValueError("scgpt_encoder is required for scGPT MixMIL.")
            axis_genes, axis_sha = compute_inner_fold_train_axis(tr_bags)
            if mmap_cache is not None:
                tr_ent = mmap_cache.get_or_encode_scgpt_bags(
                    tr_tum_bags, encoder=scgpt_encoder, train_axis_genes=axis_genes, train_axis_k_sha=axis_sha
                )
                for bag in tr_tum_bags:
                    ent = tr_ent[bag.bag_key]
                    if not ent.gate_passed or ent.embeddings is None:
                        raise RuntimeError(f"Train bag {bag.bag_key} failed scGPT gate: {ent.abstain_reason}")
                    tr_embs.append(np.asarray(ent.embeddings, dtype=np.float32))
                    tr_metas.append(_bag_meta(bag))
                va_ent = mmap_cache.get_or_encode_scgpt_bags(
                    va_bags, encoder=scgpt_encoder, train_axis_genes=axis_genes, train_axis_k_sha=axis_sha
                )
                for bag in va_bags:
                    ent = va_ent[bag.bag_key]
                    va_embs[bag.bag_key] = (
                        np.asarray(ent.embeddings, dtype=np.float32)
                        if (ent.gate_passed and ent.embeddings is not None)
                        else None
                    )
            else:
                for bag in tr_tum_bags:
                    res = scgpt_encoder.encode_bag(bag, train_axis_genes=axis_genes, train_axis_k_sha=axis_sha)
                    if not res.gate_passed or res.embeddings is None:
                        raise RuntimeError(f"Train bag {bag.bag_key} failed scGPT gate: {res.abstain_reason}")
                    tr_embs.append(res.embeddings)
                    tr_metas.append(_bag_meta(bag))
                for bag in va_bags:
                    res = scgpt_encoder.encode_bag(bag, train_axis_genes=axis_genes, train_axis_k_sha=axis_sha)
                    va_embs[bag.bag_key] = res.embeddings if res.gate_passed else None
        else:
            raise ValueError(f"Unsupported representation={representation!r}")

        prepared.append(
            {
                "fold_idx": k,
                "train_donors": tuple(tr_donors),
                "train_axis_genes": axis_genes,
                "train_axis_sha256": axis_sha,
                "pca_encoder": pca_enc,
                "tr_embs": tr_embs,
                "tr_metas": tr_metas,
                "val_bags": va_bags,
                "val_embs": va_embs,
            }
        )

    members_by_kl: Dict[float, List[MixMILFoldMember]] = {float(kw): [] for kw in kl_grid}
    oof_metas_by_kl: Dict[float, List[BagMeta]] = {float(kw): [] for kw in kl_grid}
    oof_scores_by_kl: Dict[float, List[float]] = {float(kw): [] for kw in kl_grid}
    oof_folds_by_kl: Dict[float, List[int]] = {float(kw): [] for kw in kl_grid}

    for pf in prepared:
        k = int(pf["fold_idx"])
        for kw in kl_grid:
            kf = float(kw)
            mem = _train_single_mixmil_member(
                fold_idx=k,
                representation=representation,
                kl_weight=kf,
                train_axis_genes=pf["train_axis_genes"],
                train_axis_sha256=pf["train_axis_sha256"],
                pca_encoder=pf["pca_encoder"],
                train_donors=pf["train_donors"],
                train_bag_embs=pf["tr_embs"],
                train_metas=pf["tr_metas"],
                n_steps=n_steps,
                lr=lr,
                n_mc_samples=n_mc_samples,
                train_device=train_device,
            )
            members_by_kl[kf].append(mem)
            for vbag in pf["val_bags"]:
                ve = pf["val_embs"].get(vbag.bag_key)
                if ve is None:
                    continue
                res = mem.predict_bag(vbag, precomputed_emb=ve)
                if res["gate_passed"]:
                    oof_metas_by_kl[kf].append(_bag_meta(vbag))
                    oof_scores_by_kl[kf].append(float(res["raw_score"]))
                    oof_folds_by_kl[kf].append(k)

    # Select kl_weight strictly on inner OOF weighted tumor BCE with Sens>=0.50 feasibility & larger-KL tie-break
    cand_evals: List[Tuple[float, float, float]] = []
    for kw in kl_grid:
        kf = float(kw)
        metas = oof_metas_by_kl[kf]
        if not metas:
            continue
        scores = np.asarray(oof_scores_by_kl[kf], dtype=np.float64)
        w = compute_lesion_weights(metas)
        tum_m = np.asarray([m.tissue_type in {"PT", "LM"} for m in metas], dtype=bool)
        if not np.any(tum_m) or float(np.sum(w[tum_m])) <= 0.0:
            continue
        s_t = scores[tum_m]
        y_t = np.asarray([1.0 if m.tissue_type == "LM" else 0.0 for m in metas], dtype=np.float64)[tum_m]
        lm_m = y_t >= 0.5
        pt_m = y_t < 0.5
        if not (np.any(lm_m) and np.any(pt_m)):
            continue
        w_t = w[tum_m] / float(np.sum(w[tum_m]))
        w_lm_sum = float(np.sum(w_t[lm_m]))
        w_pt_sum = float(np.sum(w_t[pt_m]))
        if w_lm_sum <= 0.0 or w_pt_sum <= 0.0:
            continue
        bce = float(np.sum(w_t * (np.logaddexp(0.0, np.clip(s_t, -40.0, 40.0)) - y_t * np.clip(s_t, -40.0, 40.0))))
        sens_lm = float(np.sum(w_t[lm_m] * (s_t[lm_m] >= 0.0)) / w_lm_sum)
        cand_evals.append((kf, bce, sens_lm))

    if not cand_evals:
        return MixMILPredictorT(
            status=MODEL_STATUS_DEGENERATE,
            representation=representation,
            dual_class_report={**dual_report, "post_gate_oof_dual_class_ok": False},
            fit_seconds=time.perf_counter() - t_start,
        )

    feasible = [x for x in cand_evals if x[2] >= SENS_FEASIBILITY_MIN - 1e-12]
    if not feasible:
        max_s = max(x[2] for x in cand_evals)
        feasible = [x for x in cand_evals if x[2] >= max_s - 1e-12]
    min_bce = min(x[1] for x in feasible)
    tied = [x for x in feasible if x[1] <= min_bce + GAMMA_TIE_TOL]
    best_kl = min(tied, key=lambda x: -x[0])[0]

    best_members = members_by_kl[best_kl]
    best_metas = oof_metas_by_kl[best_kl]
    best_scores = np.asarray(oof_scores_by_kl[best_kl], dtype=np.float64)
    best_folds = oof_folds_by_kl[best_kl]

    all_w = compute_lesion_weights(best_metas)
    tum_m = np.asarray([m.tissue_type in {"PT", "LM"} for m in best_metas], dtype=bool)
    tum_scores = best_scores[tum_m]
    tum_y = np.asarray([1.0 if m.tissue_type == "LM" else 0.0 for m in best_metas], dtype=np.float64)[tum_m]
    tum_w = all_w[tum_m]

    if not (np.any(tum_y == 0.0) and np.any(tum_y == 1.0)):
        return MixMILPredictorT(
            status=MODEL_STATUS_DEGENERATE,
            representation=representation,
            dual_class_report={**dual_report, "post_gate_oof_dual_class_ok": False},
            fit_seconds=time.perf_counter() - t_start,
        )

    platt = fit_regularized_platt(tum_scores, tum_y, tum_w)
    tau_s75, ach_s75 = compute_oof_matched_sensitivity_threshold(
        tum_scores, tum_y, tum_w, target_sens=TARGET_MATCHED_SENS
    )
    oof_rows = [
        {
            "bag_key": meta.bag_key,
            "cohort_id": meta.cohort_id,
            "donor_uid": meta.donor_uid,
            "tissue_type": meta.tissue_type,
            "lesion_uid": meta.lesion_uid,
            "library_uid": meta.library_uid,
            "lineage": meta.lineage,
            "inner_val_fold": int(fk),
            "oof_raw_score": float(sc),
            "oof_prob": float(platt.predict_proba(float(sc))),
            "y_hat_0": 1 if float(sc) >= 0.0 else 0,
            "y_hat_sens75": 1 if float(sc) >= tau_s75 else 0,
            "lesion_weight": float(wb),
        }
        for meta, sc, fk, wb in zip(best_metas, best_scores, best_folds, all_w)
    ]

    return MixMILPredictorT(
        status=MODEL_STATUS_OK,
        representation=representation,
        members=best_members,
        best_kl_weight=best_kl,
        platt=platt,
        tau_raw_0=0.0,
        tau_raw_sens75=tau_s75,
        oof_achieved_sens75=ach_s75,
        oof_predictions=oof_rows,
        dual_class_report=dual_report,
        fit_seconds=time.perf_counter() - t_start,
        trainable_params_per_member=best_members[0].n_params if best_members else 0,
    )


# ---------------------------------------------------------------------------
# 4. Multi-Lesion Task B Common-Lesion Paired Comparison Helper (Master Spec §1.3 item 6)
# ---------------------------------------------------------------------------

def _normalize_pred_table(
    preds: pd.DataFrame | Sequence[BagPredictionResult] | Sequence[Mapping[str, Any]],
) -> pd.DataFrame:
    """Normalize prediction inputs into a DataFrame with `(donor_uid, tissue_type, lesion_uid, is_abstained, s_bar)`."""
    if isinstance(preds, pd.DataFrame):
        df = preds.copy()
    else:
        rows: List[Dict[str, Any]] = []
        for item in preds:
            if isinstance(item, BagPredictionResult):
                rows.append(
                    {
                        "donor_uid": item.donor_uid,
                        "tissue_type": item.tissue_type,
                        "lesion_uid": item.lesion_uid,
                        "is_abstained": bool(item.is_abstained),
                        "s_bar": float(item.s_bar),
                    }
                )
            else:
                rows.append(dict(item))
        df = pd.DataFrame(rows)

    required = {"donor_uid", "tissue_type", "lesion_uid", "is_abstained", "s_bar"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Prediction table missing required columns for Task B common-lesion rule: {sorted(missing)}")
    return df


@dataclass(frozen=True)
class CommonLesionTaskBResult:
    """Result of paired Task B comparison on the exact per-donor per-tissue common-lesion intersection."""

    n_common_donors: int
    n_common_pt_lesions: int
    n_common_lm_lesions: int
    method_a_wins: int
    method_a_ties: int
    method_a_losses: int
    method_a_half_win_concordance: float
    method_a_nontie_concordance: float
    method_a_mean_D_T: float
    method_b_wins: int
    method_b_ties: int
    method_b_losses: int
    method_b_half_win_concordance: float
    method_b_nontie_concordance: float
    method_b_mean_D_T: float
    delta_half_win_concordance_a_minus_b: float
    delta_mean_D_T_a_minus_b: float
    per_donor_records: Tuple[Dict[str, Any], ...]


def evaluate_paired_task_b_common_lesions(
    preds_a: pd.DataFrame | Sequence[BagPredictionResult] | Sequence[Mapping[str, Any]],
    preds_b: pd.DataFrame | Sequence[BagPredictionResult] | Sequence[Mapping[str, Any]],
    *,
    tie_tol: float = 1e-12,
) -> CommonLesionTaskBResult:
    """Compare two methods A and B on Task B strictly on the exact per-donor per-tissue lesion intersection.

    Implements V2.7 Master Specification §1.3 item 6:
    1. For each donor `i` and tissue `t in {PT, LM}`, intersect non-abstained finite lesions:
         L_{i,t}^{A cap B} = L_{i,t}^A cap L_{i,t}^B
    2. Keep ONLY donors satisfying |L_{i,PT}^{A cap B}| >= 1 AND |L_{i,LM}^{A cap B}| >= 1.
    3. Recompute s_bar_{i,PT}, s_bar_{i,LM}, and D_{T,i} = s_bar_{i,LM} - s_bar_{i,PT} for BOTH
       methods strictly on those exact common lesions L_{i,t}^{A cap B}!
    """
    df_a = _normalize_pred_table(preds_a)
    df_b = _normalize_pred_table(preds_b)

    def _valid_map(df: pd.DataFrame) -> Dict[Tuple[str, str], Dict[str, float]]:
        out: Dict[Tuple[str, str], Dict[str, float]] = {}
        for row in df.itertuples(index=False):
            t = str(row.tissue_type)
            if t not in {"PT", "LM"}:
                continue
            if bool(row.is_abstained):
                continue
            sc = float(row.s_bar)
            if not np.isfinite(sc):
                continue
            key = (str(row.donor_uid), t)
            les = str(row.lesion_uid)
            bucket = out.setdefault(key, {})
            if les in bucket:
                raise ValueError(
                    f"Duplicate non-abstained entry for (donor={key[0]}, tissue={key[1]}, lesion={les}) "
                    "passed to evaluate_paired_task_b_common_lesions; filter to a single lineage/model first."
                )
            bucket[les] = sc
        return out

    map_a = _valid_map(df_a)
    map_b = _valid_map(df_b)

    all_donors = sorted({d for d, _ in map_a.keys()} & {d for d, _ in map_b.keys()})
    donor_recs: List[Dict[str, Any]] = []

    a_wins = a_ties = a_losses = 0
    b_wins = b_ties = b_losses = 0
    dt_a_vals: List[float] = []
    dt_b_vals: List[float] = []
    tot_pt = 0
    tot_lm = 0

    for d in all_donors:
        pt_a = map_a.get((d, "PT"), {})
        pt_b = map_b.get((d, "PT"), {})
        lm_a = map_a.get((d, "LM"), {})
        lm_b = map_b.get((d, "LM"), {})

        common_pt = sorted(set(pt_a.keys()) & set(pt_b.keys()))
        common_lm = sorted(set(lm_a.keys()) & set(lm_b.keys()))
        if not common_pt or not common_lm:
            continue

        tot_pt += len(common_pt)
        tot_lm += len(common_lm)

        s_pt_a = float(np.mean([pt_a[les] for les in common_pt]))
        s_lm_a = float(np.mean([lm_a[les] for les in common_lm]))
        dt_a = s_lm_a - s_pt_a

        s_pt_b = float(np.mean([pt_b[les] for les in common_pt]))
        s_lm_b = float(np.mean([lm_b[les] for les in common_lm]))
        dt_b = s_lm_b - s_pt_b

        dt_a_vals.append(dt_a)
        dt_b_vals.append(dt_b)

        if abs(dt_a) < tie_tol:
            a_ties += 1
            out_a = "tie"
        elif dt_a > 0.0:
            a_wins += 1
            out_a = "win"
        else:
            a_losses += 1
            out_a = "loss"

        if abs(dt_b) < tie_tol:
            b_ties += 1
            out_b = "tie"
        elif dt_b > 0.0:
            b_wins += 1
            out_b = "win"
        else:
            b_losses += 1
            out_b = "loss"

        donor_recs.append(
            {
                "donor_uid": d,
                "common_pt_lesions": common_pt,
                "common_lm_lesions": common_lm,
                "n_common_pt": len(common_pt),
                "n_common_lm": len(common_lm),
                "s_bar_PT_a": s_pt_a,
                "s_bar_LM_a": s_lm_a,
                "D_T_a": dt_a,
                "outcome_a": out_a,
                "s_bar_PT_b": s_pt_b,
                "s_bar_LM_b": s_lm_b,
                "D_T_b": dt_b,
                "outcome_b": out_b,
                "delta_D_T_a_minus_b": dt_a - dt_b,
            }
        )

    n_don = len(donor_recs)
    m_a = a_wins + a_losses
    m_b = b_wins + b_losses
    hw_a = float(a_wins + 0.5 * a_ties) / float(n_don) if n_don > 0 else float("nan")
    nt_a = float(a_wins) / float(m_a) if m_a > 0 else float("nan")
    hw_b = float(b_wins + 0.5 * b_ties) / float(n_don) if n_don > 0 else float("nan")
    nt_b = float(b_wins) / float(m_b) if m_b > 0 else float("nan")
    mean_a = float(np.mean(dt_a_vals)) if n_don > 0 else float("nan")
    mean_b = float(np.mean(dt_b_vals)) if n_don > 0 else float("nan")

    return CommonLesionTaskBResult(
        n_common_donors=n_don,
        n_common_pt_lesions=tot_pt,
        n_common_lm_lesions=tot_lm,
        method_a_wins=a_wins,
        method_a_ties=a_ties,
        method_a_losses=a_losses,
        method_a_half_win_concordance=hw_a,
        method_a_nontie_concordance=nt_a,
        method_a_mean_D_T=mean_a,
        method_b_wins=b_wins,
        method_b_ties=b_ties,
        method_b_losses=b_losses,
        method_b_half_win_concordance=hw_b,
        method_b_nontie_concordance=nt_b,
        method_b_mean_D_T=mean_b,
        delta_half_win_concordance_a_minus_b=(hw_a - hw_b) if n_don > 0 else float("nan"),
        delta_mean_D_T_a_minus_b=(mean_a - mean_b) if n_don > 0 else float("nan"),
        per_donor_records=tuple(donor_recs),
    )

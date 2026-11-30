"""scMILD (iScience 2026) two-table separated wrapper: `AENB-scMILD` (T1 raw counts) & `Continuous-scMILD-Adapter` (T2 continuous).

Implements V2.7 Master Specification §1.3 item 6 & Part 04 §1:
- **Table T1 ONLY (`Dev245_5Fold`, exact integer `raw_counts`)**:
  - Canonical model name: `AENB-scMILD`
  - Original NB/ZINB Autoencoder (`AENB` Optimizer) on raw integer UMI counts + library size factor,
    followed by Teacher Attention-MIL, 2-component `GMM-OPL` (Gaussian Mixture Model + Orthogonal
    Projection Loss), and `StudentBranch` cell-level distillation!
  - HARD ROUTING GUARD: raises `ValueError` if called on any continuous (`linear_cp10k` / `log1p_cp10k`)
    bag or continuous protocol (`JointDev_5Fold`, `LOCO_245_to_164`, `LOCO_164_to_245`).
- **Table T2 ONLY (`JointDev_5Fold` continuous track)**:
  - Explicitly renamed canonical model name: `Continuous-scMILD-Adapter` (NEVER labeled `AENB-scMILD`!).
  - Uses MSE/Gaussian continuous autoencoder on standardized `log1p_cp10k`, followed by alternating
    Teacher/Student updates with iterative positive-bag GMM refresh & positive-bag-only OPL!
- Computes per-bag cell AND frozen Kleene subpopulation attribution stability and enforces strict
  `model.eval()` + `torch.inference_mode()` + FP32 + `allow_tf32=False`.
"""

from __future__ import annotations

import hashlib
import itertools
import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.mixture import GaussianMixture

from crlm_v2.encoders.fold_pca import (
    BagExpressionInput,
    PCA_DEFAULT_N_HVG,
    compute_inner_fold_train_axis,
    normalize_bag_on_gene_axis,
)
from crlm_v2.infra.determinism import (
    configure_deterministic_fp32,
    derive_seed32,
    enforce_eval_inference_mode,
    make_numpy_rng,
    make_torch_rng,
)
from crlm_v2.models.fit_operator import (
    BagMeta,
    BagPredictionResult,
    MODEL_STATUS_DEGENERATE,
    MODEL_STATUS_OK,
    PlattCalibrator,
    TARGET_MATCHED_SENS,
    _bag_meta,
    _build_inner_splits_for_T,
    _check_dual_class_gate,
    compute_lesion_weights,
    compute_oof_matched_sensitivity_threshold,
    fit_regularized_platt,
)
from crlm_v2.models.shortcut_controls import assign_three_valued_subpop_labels


SCMILD_RAW_COUNT_MODEL = "AENB-scMILD"
SCMILD_CONTINUOUS_MODEL = "Continuous-scMILD-Adapter"
SCMILD_MODEL_NAMES: Tuple[str, ...] = (SCMILD_RAW_COUNT_MODEL, SCMILD_CONTINUOUS_MODEL)
SCMILD_RAW_COUNT_REPRESENTATION = "RawCounts-NB"
SCMILD_CONTINUOUS_REPRESENTATION = "Continuous-Log1pCP10k"

ABSTAIN_SCMILD_LOW_HVG_COV = "ABSTAIN_SCMILD_LOW_HVG_COV"
SCMILD_MIN_HVG_COV: float = 0.95
MAX_AE_TRAIN_CELLS: int = 24000

# Master Spec §1.3 item 6: AENB-scMILD strictly Table T1 (Dev245_5Fold) ONLY;
# Continuous-scMILD-Adapter strictly Table T2 (JointDev_5Fold) ONLY!
_T1_RAW_COUNT_PROTOCOLS = frozenset({"Dev245_5Fold"})
_T2_CONTINUOUS_PROTOCOLS = frozenset({"JointDev_5Fold"})


def enforce_scmild_table_routing(
    *,
    protocol: Optional[str],
    model_name: str,
    value_scales: Sequence[str],
) -> str:
    """Enforce V2.7 two-table routing: `AENB-scMILD` ONLY on T1 Dev245_5Fold; `Continuous-scMILD-Adapter` ONLY on T2 JointDev_5Fold."""
    if model_name not in SCMILD_MODEL_NAMES:
        raise ValueError(f"Unknown scMILD model_name={model_name!r}; expected one of {SCMILD_MODEL_NAMES}")
    if not isinstance(protocol, str) or not protocol.strip():
        raise ValueError(
            f"Explicit protocol is mandatory for {model_name!r} table routing "
            f"(Table T1={sorted(_T1_RAW_COUNT_PROTOCOLS)}, Table T2={sorted(_T2_CONTINUOUS_PROTOCOLS)}); got protocol={protocol!r}."
        )

    scales_set = {str(s) for s in value_scales}
    has_continuous = any(s != "raw_counts" for s in scales_set)

    if model_name == SCMILD_RAW_COUNT_MODEL:
        if protocol not in _T1_RAW_COUNT_PROTOCOLS:
            raise ValueError(
                f"{SCMILD_RAW_COUNT_MODEL} is strictly restricted to Table T1 {sorted(_T1_RAW_COUNT_PROTOCOLS)}, "
                f"got protocol={protocol!r}."
            )
        if has_continuous:
            raise ValueError(
                f"{SCMILD_RAW_COUNT_MODEL} requires strictly integer raw_counts data (Table T1 ONLY), "
                f"but received value_scales={sorted(scales_set)}. Use {SCMILD_CONTINUOUS_MODEL!r} for Table T2!"
            )
        return SCMILD_RAW_COUNT_MODEL

    # Continuous-scMILD-Adapter strictly Table T2 ONLY!
    if protocol not in _T2_CONTINUOUS_PROTOCOLS:
        raise ValueError(
            f"{SCMILD_CONTINUOUS_MODEL} is strictly restricted to Table T2 {sorted(_T2_CONTINUOUS_PROTOCOLS)}, "
            f"got protocol={protocol!r}."
        )
    return SCMILD_CONTINUOUS_MODEL


def _apply_local_dropout(
    x: torch.Tensor,
    p: float,
    training: bool,
    drop_gen: Optional[torch.Generator],
) -> torch.Tensor:
    """Device-local deterministic inverted dropout using an explicit CPU Generator (zero global RNG mutation)."""
    if (not training) or p <= 0.0:
        return x
    keep = 1.0 - float(p)
    if drop_gen is None:
        return F.dropout(x, p=float(p), training=True)
    mask = (torch.rand(x.shape, generator=drop_gen, dtype=torch.float32) < keep).to(device=x.device, dtype=x.dtype)
    return x * mask * (1.0 / keep)


def nb_negative_log_likelihood(
    x_counts: torch.Tensor,  # (B, G) non-negative integer counts (float32)
    mu: torch.Tensor,  # (B, G) strictly positive library-size-scaled mean
    theta: torch.Tensor,  # (1, G) strictly positive inverse dispersion
    eps: float = 1e-6,
) -> torch.Tensor:
    """Published AENB per-cell summed Negative Binomial (NB) negative log-likelihood (no zero-inflation pi gate)."""
    theta_pos = torch.clamp(theta, min=eps, max=1e4)
    mu_pos = torch.clamp(mu, min=eps, max=1e6)

    t1 = torch.lgamma(theta_pos + x_counts) - torch.lgamma(theta_pos) - torch.lgamma(x_counts + 1.0)
    t2 = theta_pos * (torch.log(theta_pos + eps) - torch.log(theta_pos + mu_pos + eps))
    t3 = x_counts * (torch.log(mu_pos + eps) - torch.log(theta_pos + mu_pos + eps))
    nb_log_prob = t1 + t2 + t3
    return -torch.mean(torch.sum(nb_log_prob, dim=-1))


def orthogonal_projection_loss(
    z_emb: torch.Tensor,  # (M, D)
    soft_labels: torch.Tensor,  # (M,) in [0, 1]
    *,
    max_pairs: int = 512,
) -> torch.Tensor:
    """Orthogonal Projection Loss (OPL) pulling same-group embeddings together and pushing cross-group orthogonal."""
    n = int(z_emb.shape[0])
    if n < 4:
        return z_emb.new_zeros(())
    if n > max_pairs:
        # Deterministic strided selection to bound O(M^2) memory cleanly
        step = max(1, n // max_pairs)
        z_sub = z_emb[::step][:max_pairs]
        y_sub = soft_labels[::step][:max_pairs]
    else:
        z_sub = z_emb
        y_sub = soft_labels

    z_norm = F.normalize(z_sub, p=2, dim=1, eps=1e-8)
    sim = z_norm @ z_norm.T  # (K, K) cosine similarities
    k = int(sim.shape[0])
    off_diag = ~torch.eye(k, dtype=torch.bool, device=z_emb.device)

    hard_pos = y_sub >= 0.5
    same_mask = (hard_pos.unsqueeze(1) == hard_pos.unsqueeze(0)) & off_diag
    diff_mask = (hard_pos.unsqueeze(1) != hard_pos.unsqueeze(0)) & off_diag

    loss = z_emb.new_zeros(())
    if bool(same_mask.any().item()):
        loss = loss + (1.0 - sim[same_mask].mean())
    if bool(diff_mask.any().item()):
        loss = loss + torch.abs(sim[diff_mask]).mean()
    return loss


class ScMILDNet(nn.Module):
    """Dual-branch scMILD network: Autoencoder (ZINB or Continuous-MSE) + Teacher Attention-MIL + StudentBranch."""

    def __init__(
        self,
        n_genes: int,
        *,
        is_zinb: bool,
        hidden_dim: int = 128,
        latent_dim: int = 32,
        attn_dim: int = 32,
        dropout: float = 0.15,
        seed_tokens: Sequence[object] = ("scmild",),
    ) -> None:
        super().__init__()
        self.n_genes = int(n_genes)
        self.is_zinb = bool(is_zinb)
        self.latent_dim = int(latent_dim)
        self.dropout_p = float(dropout)

        with torch.random.fork_rng(devices=[]):
            # Encoder (standardized log1p_cp10k HVGs -> latent z_c)
            self.enc_fc1 = nn.Linear(self.n_genes, hidden_dim)
            self.enc_ln1 = nn.LayerNorm(hidden_dim)
            self.enc_drop = nn.Dropout(p=float(dropout))
            self.enc_fc2 = nn.Linear(hidden_dim, latent_dim)

            # Decoder: Negative Binomial count decoder (AENB-scMILD) vs Continuous MSE decoder (Continuous-scMILD-Adapter)
            self.dec_fc1 = nn.Linear(latent_dim, hidden_dim)
            self.dec_ln1 = nn.LayerNorm(hidden_dim)
            if self.is_zinb:
                self.dec_rho = nn.Linear(hidden_dim, self.n_genes)
                self.log_theta = nn.Parameter(torch.zeros((1, self.n_genes), dtype=torch.float32))
                self.dec_mse = None
            else:
                self.dec_rho = None
                self.log_theta = None
                self.dec_mse = nn.Linear(hidden_dim, self.n_genes)

            # Teacher gated attention MIL branch
            self.attn_v = nn.Linear(latent_dim, attn_dim)
            self.attn_u = nn.Linear(latent_dim, attn_dim)
            self.attn_drop = nn.Dropout(p=float(dropout))
            self.attn_w = nn.Linear(attn_dim, 1, bias=False)
            self.teacher_head = nn.Linear(latent_dim, 1)

            # StudentBranch cell-level classifier
            self.student_fc1 = nn.Linear(latent_dim, latent_dim)
            self.student_drop = nn.Dropout(p=float(dropout))
            self.student_fc2 = nn.Linear(latent_dim, 1)

        self._init_deterministic(seed_tokens)

    def _init_deterministic(self, seed_tokens: Sequence[object]) -> None:
        gen = make_torch_rng("cpu", "torch_init", "scmild", self.is_zinb, self.n_genes, *seed_tokens)
        with torch.no_grad():
            for name, p in self.named_parameters():
                if name == "log_theta":
                    p.fill_(0.5)
                elif p.ndim >= 2:
                    scale = 1.0 / math.sqrt(max(1.0, float(p.shape[-1])))
                    p.copy_(torch.randn(p.shape, generator=gen, dtype=torch.float32) * scale)
                elif "ln" in name and "weight" in name:
                    p.fill_(1.0)
                else:
                    p.zero_()

    def encode(self, x_std: torch.Tensor, *, drop_gen: Optional[torch.Generator] = None) -> torch.Tensor:
        h = _apply_local_dropout(F.relu(self.enc_ln1(self.enc_fc1(x_std))), self.dropout_p, self.training, drop_gen)
        return self.enc_fc2(h)

    def decode_nb(self, z: torch.Tensor, lib_size: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        assert self.is_zinb and self.dec_rho is not None and self.log_theta is not None
        h = F.relu(self.dec_ln1(self.dec_fc1(z)))
        rho = F.softmax(self.dec_rho(h), dim=-1)
        mu = torch.clamp(lib_size.unsqueeze(-1), min=1.0) * rho
        theta = F.softplus(self.log_theta) + 1e-4
        return mu, theta

    def decode_continuous(self, z: torch.Tensor) -> torch.Tensor:
        assert not self.is_zinb and self.dec_mse is not None
        h = F.relu(self.dec_ln1(self.dec_fc1(z)))
        return self.dec_mse(h)

    def teacher_forward_packed(
        self,
        z_all: torch.Tensor,  # (N, D)
        packed_index: Tuple[torch.Tensor, int, int],
        *,
        drop_gen: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return `(bag_logits [B], per_cell_attn [N])` via loop-free scatter softmax."""
        flat_idx, n_bags, max_len = packed_index
        total_slots = n_bags * max_len

        gate = _apply_local_dropout(
            torch.tanh(self.attn_v(z_all)) * torch.sigmoid(self.attn_u(z_all)),
            self.dropout_p,
            self.training,
            drop_gen,
        )
        a_logits = self.attn_w(gate).squeeze(-1)  # (N,)
        a_2d = z_all.new_full((total_slots,), float("-inf")).scatter(0, flat_idx, a_logits).view(n_bags, max_len)
        w_2d = F.softmax(a_2d, dim=1)  # (B, max_len)

        # Recover flat per-cell attention weights
        cell_attn = w_2d.view(total_slots)[flat_idx]  # (N,)

        # Bag weighted mean in latent space using linear head linearity
        beta = self.teacher_head.weight.squeeze(0)  # (D,)
        beta0 = self.teacher_head.bias.squeeze(0)
        c_lin = z_all @ beta  # (N,)
        lin_2d = z_all.new_zeros((total_slots,)).scatter(0, flat_idx, c_lin).view(n_bags, max_len)
        bag_logits = beta0 + torch.sum(w_2d * lin_2d, dim=1)
        return bag_logits, cell_attn

    def student_forward_cells(
        self,
        z_all: torch.Tensor,
        *,
        drop_gen: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        h = _apply_local_dropout(F.relu(self.student_fc1(z_all)), self.dropout_p, self.training, drop_gen)
        return self.student_fc2(h).squeeze(-1)  # (N,)

    def count_trainable_parameters(self) -> int:
        return int(sum(p.numel() for p in self.parameters() if p.requires_grad))


def _select_fold_hvgs_for_scmild(
    tr_bags: Sequence[BagExpressionInput],
    *,
    n_hvg: int = PCA_DEFAULT_N_HVG,
) -> Tuple[Tuple[str, ...], str, Tuple[str, ...], np.ndarray, np.ndarray]:
    """Fit G_tr(T_k), top-512 HVGs, and cell-level standardization stats strictly on T_k."""
    axis_genes, axis_sha = compute_inner_fold_train_axis(tr_bags)
    n_axis = len(axis_genes)
    sum_x = np.zeros(n_axis, dtype=np.float64)
    sum_x2 = np.zeros(n_axis, dtype=np.float64)
    total_cells = 0

    for bag in tr_bags:
        x_log, obs_g, _ = normalize_bag_on_gene_axis(bag, axis_genes, scale_factor=10000.0)
        if len(obs_g) != n_axis:
            raise RuntimeError(f"Train bag {bag.bag_key} missing genes from its own G_tr(T_k)")
        total_cells += int(x_log.shape[0])
        if x_log.nnz > 0:
            sum_x += np.asarray(x_log.sum(axis=0), dtype=np.float64).ravel()
            sq = x_log.copy()
            sq.data = sq.data * sq.data
            sum_x2 += np.asarray(sq.sum(axis=0), dtype=np.float64).ravel()

    mean_all = sum_x / float(max(1, total_cells))
    var_all = np.maximum(0.0, (sum_x2 / float(max(1, total_cells))) - mean_all * mean_all)
    k_hvg = min(int(n_hvg), n_axis)
    order = sorted(range(n_axis), key=lambda idx: (-float(var_all[idx]), axis_genes[idx]))
    hvg_idx = np.asarray(order[:k_hvg], dtype=np.int64)
    hvg_genes = tuple(axis_genes[int(i)] for i in hvg_idx)

    mu = mean_all[hvg_idx].copy()
    sd_raw = np.sqrt(np.maximum(0.0, var_all[hvg_idx] * (float(total_cells) / float(max(1, total_cells - 1)))))
    sd = np.where(sd_raw > 1e-8, sd_raw, 1.0)
    return axis_genes, axis_sha, hvg_genes, mu, sd


def _extract_bag_hvg_matrices(
    bag: BagExpressionInput,
    *,
    train_axis_genes: Sequence[str],
    hvg_genes: Sequence[str],
    mean: np.ndarray,
    std: np.ndarray,
    need_raw_counts: bool,
    min_cov: float = SCMILD_MIN_HVG_COV,
) -> Tuple[bool, Optional[str], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """Extract standardized HVG `log1p_cp10k` matrix (and optional raw counts + lib_size for AENB-scMILD)."""
    avail = bag.measured_genes & frozenset(str(g) for g in bag.genes)
    n_hvg = len(hvg_genes)
    obs_pos: List[int] = []
    obs_names: List[str] = []
    for i, g in enumerate(hvg_genes):
        if g in avail:
            obs_pos.append(i)
            obs_names.append(g)
    r_cov = float(len(obs_pos)) / float(max(1, n_hvg))
    if r_cov < min_cov:
        return False, ABSTAIN_SCMILD_LOW_HVG_COV, None, None, None

    x_log, obs_axis, _ = normalize_bag_on_gene_axis(bag, train_axis_genes, scale_factor=10000.0)
    axis_map = {g: i for i, g in enumerate(obs_axis)}
    cols_in_axis = np.asarray([axis_map[g] for g in obs_names], dtype=np.int64)
    pos_arr = np.asarray(obs_pos, dtype=np.int64)

    x_std = np.zeros((bag.n_cells, n_hvg), dtype=np.float32)
    sub_log = x_log[:, cols_in_axis].toarray().astype(np.float64, copy=False)
    x_std[:, pos_arr] = ((sub_log - mean[pos_arr]) / std[pos_arr]).astype(np.float32)

    if not need_raw_counts:
        return True, None, x_std, None, None

    # Extract raw integer counts on HVGs strictly for AENB-scMILD
    lib_map = {str(g): i for i, g in enumerate(bag.genes)}
    raw_cols = np.asarray([lib_map[g] for g in obs_names], dtype=np.int64)
    x_raw = np.zeros((bag.n_cells, n_hvg), dtype=np.float32)
    x_raw[:, pos_arr] = bag.matrix[:, raw_cols].toarray().astype(np.float32, copy=False)
    lib_size = np.maximum(1.0, np.sum(x_raw, axis=1).astype(np.float32))
    return True, None, x_std, x_raw, lib_size


def _build_packed_index(
    slices: Sequence[Tuple[int, int]],
    device: torch.device,
) -> Tuple[torch.Tensor, int, int]:
    n_bags = len(slices)
    lengths = [e - s for s, e in slices]
    max_len = max(lengths)
    flat = np.concatenate([np.arange(L, dtype=np.int64) + i * max_len for i, L in enumerate(lengths)])
    return torch.from_numpy(flat).to(device=device), n_bags, int(max_len)


@dataclass
class ScMILDFoldMember:
    fold_idx: int
    model_name: str
    is_zinb: bool
    train_axis_genes: Tuple[str, ...]
    train_axis_sha256: str
    hvg_genes: Tuple[str, ...]
    mean: np.ndarray
    std: np.ndarray
    model: ScMILDNet
    gmm_high_component: int
    gmm_threshold: float
    n_params: int
    train_donors: Tuple[str, ...] = ()

    def predict_bag(self, bag: BagExpressionInput) -> Dict[str, Any]:
        configure_deterministic_fp32()
        enforce_eval_inference_mode(self.model, freeze_params=False)
        assert not self.model.training, "ScMILDNet MUST be in eval() mode during inference!"

        if self.is_zinb and bag.value_scale != "raw_counts":
            raise ValueError(
                f"{SCMILD_RAW_COUNT_MODEL} member cannot score continuous bag {bag.bag_key} ({bag.value_scale!r})!"
            )

        ok, reason, x_std, _, _ = _extract_bag_hvg_matrices(
            bag,
            train_axis_genes=self.train_axis_genes,
            hvg_genes=self.hvg_genes,
            mean=self.mean,
            std=self.std,
            need_raw_counts=False,
        )
        if not ok or x_std is None:
            return {"gate_passed": False, "abstain_reason": reason}

        dev = next(self.model.parameters()).device
        x_t = torch.from_numpy(np.ascontiguousarray(x_std, dtype=np.float32)).to(device=dev)
        n_c = int(x_t.shape[0])
        p_idx = (torch.arange(n_c, dtype=torch.long, device=dev), 1, n_c)

        with torch.inference_mode():
            z = self.model.encode(x_t)
            t_logit, attn = self.model.teacher_forward_packed(z, p_idx)
            s_cells = self.model.student_forward_cells(z)
            s_bag = torch.mean(s_cells)
            # Published scMILD (iScience 2026): sample/bag-level prediction comes directly from Teacher MIL branch!
            sample_logit = t_logit[0]
            student_prob = torch.sigmoid(s_cells)
            # Cell-level subpopulation attribution score combining teacher attention & student probability
            cell_attr = attn * student_prob

        return {
            "gate_passed": True,
            "abstain_reason": None,
            "raw_score": float(sample_logit.detach().cpu().item()),
            "teacher_logit": float(sample_logit.detach().cpu().item()),
            "student_logit": float(s_bag.detach().cpu().item()),
            "attention_weights": attn.detach().cpu().numpy().astype(np.float32),
            "cell_contributions": cell_attr.detach().cpu().numpy().astype(np.float32),
        }


def compute_cell_attribution_stability(member_cell_attrs: Sequence[np.ndarray], top_frac: float = 0.20) -> Tuple[float, float]:
    """Compute cross-member top-20% cell Jaccard and mean pairwise Spearman rank correlation."""
    n_m = len(member_cell_attrs)
    if n_m < 2 or member_cell_attrs[0].size < 5:
        return float("nan"), float("nan")
    n_c = int(member_cell_attrs[0].size)
    k_top = max(1, int(round(top_frac * n_c)))
    top_sets = [frozenset(np.argsort(a)[-k_top:].tolist()) for a in member_cell_attrs]

    j_vals: List[float] = []
    rho_vals: List[float] = []
    for i, j in itertools.combinations(range(n_m), 2):
        uni = len(top_sets[i] | top_sets[j])
        j_vals.append(float(len(top_sets[i] & top_sets[j])) / float(max(1, uni)))
        rho, _ = spearmanr(member_cell_attrs[i], member_cell_attrs[j])
        if np.isfinite(rho):
            rho_vals.append(float(rho))

    return (
        float(np.mean(j_vals)) if j_vals else float("nan"),
        float(np.mean(rho_vals)) if rho_vals else float("nan"),
    )


def compute_subpopulation_attribution_stability(
    bag: BagExpressionInput,
    member_attrs: Sequence[np.ndarray],
    *,
    subpop_cfg: Optional[Mapping[str, Any]] = None,
    gate_axis_genes: Optional[Sequence[str]] = None,
    top_frac: float = 0.20,
) -> Dict[str, Any]:
    """Compute cross-member stability of frozen Kleene subpopulation attributions (enrichment & top-20% share)."""
    empty = {
        "subpop_measurable_count": 0,
        "subpop_attr_mean_spearman": float("nan"),
        "subpop_top20_share_l1_stability": float("nan"),
        "top_enriched_subpop_agreement": float("nan"),
        "top_enriched_subpop_consensus": "SUBPOP_UNMEASURABLE",
    }
    if subpop_cfg is None or len(member_attrs) < 2 or bag.n_cells < 5:
        return empty

    assigned, eff_meas, siblings = assign_three_valued_subpop_labels(
        bag, subpop_cfg, gate_axis_genes=gate_axis_genes
    )
    meas_present = [
        sp for sp in siblings if eff_meas.get(sp, False) and int(np.sum(assigned == sp)) > 0
    ]
    if not meas_present:
        return empty

    n_cells = int(bag.n_cells)
    k_top = max(1, int(round(top_frac * n_cells)))
    buckets = [*meas_present, "subpop_ambiguous"]

    mean_vecs: List[np.ndarray] = []
    share_vecs: List[np.ndarray] = []
    top_subpops: List[str] = []

    for attr in member_attrs:
        a = np.asarray(attr, dtype=np.float64)
        top_idx = np.argsort(-a)[:k_top]
        top_labels = assigned[top_idx]

        # Mean student attribution score per measurable present subpopulation
        m_vec = np.asarray([float(np.mean(a[assigned == sp])) for sp in meas_present], dtype=np.float64)
        mean_vecs.append(m_vec)
        top_subpops.append(meas_present[int(np.argmax(m_vec))])

        # Distribution of top-20% attributed cells across subpopulation buckets
        s_vec = np.asarray([float(np.mean(top_labels == bk)) for bk in buckets], dtype=np.float64)
        share_vecs.append(s_vec)

    rho_vals: List[float] = []
    l1_stabs: List[float] = []
    agrees: List[float] = []
    for i, j in itertools.combinations(range(len(member_attrs)), 2):
        agrees.append(1.0 if top_subpops[i] == top_subpops[j] else 0.0)
        l1_dist = float(np.sum(np.abs(share_vecs[i] - share_vecs[j])))
        l1_stabs.append(max(0.0, 1.0 - 0.5 * l1_dist))
        if len(meas_present) >= 2 and float(np.std(mean_vecs[i])) > 1e-12 and float(np.std(mean_vecs[j])) > 1e-12:
            r_val = float(spearmanr(mean_vecs[i], mean_vecs[j]).statistic)
            if np.isfinite(r_val):
                rho_vals.append(r_val)

    counts: Dict[str, int] = {}
    for sp in top_subpops:
        counts[sp] = counts.get(sp, 0) + 1
    consensus = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]

    return {
        "subpop_measurable_count": int(len(meas_present)),
        "subpop_attr_mean_spearman": float(np.mean(rho_vals)) if rho_vals else float("nan"),
        "subpop_top20_share_l1_stability": float(np.mean(l1_stabs)) if l1_stabs else float("nan"),
        "top_enriched_subpop_agreement": float(np.mean(agrees)) if agrees else float("nan"),
        "top_enriched_subpop_consensus": consensus,
    }


@dataclass
class ScMILDPredictorT:
    """Frozen 5-member `AENB-scMILD` (T1) or `Continuous-scMILD-Adapter` (T2) ensemble."""

    status: str
    model_name: str
    representation: str
    members: List[ScMILDFoldMember] = field(default_factory=list)
    platt: Optional[PlattCalibrator] = None
    tau_raw_0: float = 0.0
    tau_raw_sens75: float = float("nan")
    oof_achieved_sens75: float = float("nan")
    oof_predictions: List[Dict[str, Any]] = field(default_factory=list)
    dual_class_report: Dict[str, Any] = field(default_factory=dict)
    fit_seconds: float = 0.0
    trainable_params_per_member: int = 0
    subpop_cfg: Optional[Mapping[str, Any]] = None
    gate_axis_genes: Optional[Tuple[str, ...]] = None
    last_attr_stability_records: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def is_evaluable(self) -> bool:
        return self.status == MODEL_STATUS_OK and len(self.members) == 5

    def predict_bag(self, bag: BagExpressionInput) -> BagPredictionResult:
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
        member_attrs: List[np.ndarray] = []
        attn_sum: Optional[np.ndarray] = None

        for mem in self.members:
            res = mem.predict_bag(bag)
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
            member_attrs.append(res["cell_contributions"])
            a_k = res["attention_weights"].astype(np.float64)
            attn_sum = a_k if attn_sum is None else (attn_sum + a_k)

        n_m = float(len(self.members))
        mean_attr = np.mean(np.vstack([a.astype(np.float64) for a in member_attrs]), axis=0).astype(np.float32)
        top20_jacc, mean_rho = compute_cell_attribution_stability(member_attrs)
        subpop_stab = compute_subpopulation_attribution_stability(
            bag,
            member_attrs,
            subpop_cfg=self.subpop_cfg,
            gate_axis_genes=self.gate_axis_genes,
        )
        self.last_attr_stability_records.append(
            {
                "bag_key": bag.bag_key,
                "donor_uid": bag.donor_uid,
                "tissue_type": bag.tissue_type,
                "lineage": bag.lineage,
                "model_name": self.model_name,
                "top20_cell_jaccard": top20_jacc,
                "mean_spearman_rho": mean_rho,
                **subpop_stab,
            }
        )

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
            cell_contributions=mean_attr,
            mean_attention_weights=(attn_sum / n_m).astype(np.float32) if attn_sum is not None else None,
            gene_attributions=None,
            gene_weights=None,
            mean_beta0=None,
            inference_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def predict_bags(self, bags: Sequence[BagExpressionInput]) -> List[BagPredictionResult]:
        return [self.predict_bag(b) for b in bags]


def _train_single_scmild_member(
    *,
    fold_idx: int,
    model_name: str,
    is_zinb: bool,
    tr_bags: Sequence[BagExpressionInput],
    tr_tum_bags: Sequence[BagExpressionInput],
    n_hvg: int,
    ae_epochs: int,
    mil_steps: int,
    joint_steps: int,
    lr: float,
    train_device: str,
) -> ScMILDFoldMember:
    configure_deterministic_fp32()
    axis_genes, axis_sha, hvg_genes, mu, sd = _select_fold_hvgs_for_scmild(tr_bags, n_hvg=n_hvg)
    tr_donors = tuple(sorted({b.donor_uid for b in tr_bags}))
    donors_sha = hashlib.sha256(",".join(tr_donors).encode("utf-8")).hexdigest()[:16]
    seed_toks = (model_name, fold_idx, axis_sha[:16], donors_sha)

    x_std_list: List[np.ndarray] = []
    x_raw_list: List[np.ndarray] = []
    lib_list: List[np.ndarray] = []
    slices: List[Tuple[int, int]] = []
    tr_metas: List[BagMeta] = []
    off = 0
    for bag in tr_tum_bags:
        ok, reason, xs, xr, ls = _extract_bag_hvg_matrices(
            bag,
            train_axis_genes=axis_genes,
            hvg_genes=hvg_genes,
            mean=mu,
            std=sd,
            need_raw_counts=is_zinb,
        )
        if not ok or xs is None:
            raise RuntimeError(f"Train bag {bag.bag_key} failed scMILD HVG extraction: {reason}")
        x_std_list.append(xs)
        if is_zinb:
            assert xr is not None and ls is not None
            x_raw_list.append(xr)
            lib_list.append(ls)
        slices.append((off, off + int(xs.shape[0])))
        off += int(xs.shape[0])
        tr_metas.append(_bag_meta(bag))

    x_std_all = np.concatenate(x_std_list, axis=0)
    x_raw_all = np.concatenate(x_raw_list, axis=0) if is_zinb else None
    lib_all = np.concatenate(lib_list, axis=0) if is_zinb else None

    dev = torch.device(train_device)
    net = ScMILDNet(n_genes=len(hvg_genes), is_zinb=is_zinb, seed_tokens=seed_toks).to(device=dev, dtype=torch.float32)
    net.train()

    n_total = int(x_std_all.shape[0])
    # Stage 1: Autoencoder pretraining (ZINB for AENB-scMILD; MSE for Continuous-scMILD-Adapter)
    if n_total > MAX_AE_TRAIN_CELLS:
        rng_ae = make_numpy_rng("scmild_ae_sub", *seed_toks)
        ae_idx = np.sort(rng_ae.choice(n_total, size=MAX_AE_TRAIN_CELLS, replace=False))
    else:
        ae_idx = np.arange(n_total, dtype=np.int64)

    x_ae_std = torch.from_numpy(np.ascontiguousarray(x_std_all[ae_idx], dtype=np.float32)).to(device=dev)
    x_ae_raw = (
        torch.from_numpy(np.ascontiguousarray(x_raw_all[ae_idx], dtype=np.float32)).to(device=dev)
        if (is_zinb and x_raw_all is not None)
        else None
    )
    lib_ae = (
        torch.from_numpy(np.ascontiguousarray(lib_all[ae_idx], dtype=np.float32)).to(device=dev)
        if (is_zinb and lib_all is not None)
        else None
    )

    ae_params = [p for n, p in net.named_parameters() if n.startswith(("enc_", "dec_", "log_theta"))]
    ae_opt = torch.optim.Adam(ae_params, lr=float(lr), weight_decay=1e-4)
    batch_sz = 1024
    perm_rng = make_numpy_rng("scmild_ae_perm", *seed_toks)
    # Pure device-local CPU torch.Generator for dropout (ZERO torch.manual_seed / accelerator-wide RNG mutations!)
    ae_drop_gen = make_torch_rng("cpu", "torch_init", "scmild_ae_drop", *seed_toks)

    for _ep in range(int(ae_epochs)):
        order = perm_rng.permutation(int(x_ae_std.shape[0]))
        for start in range(0, len(order), batch_sz):
            b_idx = torch.from_numpy(order[start : start + batch_sz]).to(device=dev)
            ae_opt.zero_grad(set_to_none=True)
            z_b = net.encode(x_ae_std[b_idx], drop_gen=ae_drop_gen)
            if is_zinb:
                assert x_ae_raw is not None and lib_ae is not None
                mu_b, th_b = net.decode_nb(z_b, lib_ae[b_idx])
                ae_loss = nb_negative_log_likelihood(x_ae_raw[b_idx], mu_b, th_b)
            else:
                recon = net.decode_continuous(z_b)
                ae_loss = F.mse_loss(recon, x_ae_std[b_idx])
            ae_loss.backward()
            torch.nn.utils.clip_grad_norm_(ae_params, max_norm=5.0)
            ae_opt.step()

    del x_ae_std, x_ae_raw, lib_ae

    # Stage 2: Initial Teacher Attention-MIL warmup on full T_k tumor bags
    x_dev = torch.from_numpy(np.ascontiguousarray(x_std_all, dtype=np.float32)).to(device=dev)
    p_idx = _build_packed_index(slices, dev)
    y_np = np.asarray([1.0 if m.tissue_type == "LM" else 0.0 for m in tr_metas], dtype=np.float32)
    w_np = compute_lesion_weights(tr_metas).astype(np.float32)
    w_np = w_np / max(float(np.sum(w_np)), 1e-12)
    y_dev = torch.from_numpy(y_np).to(device=dev)
    w_dev = torch.from_numpy(w_np).to(device=dev)

    teacher_params = [p for n, p in net.named_parameters() if n.startswith(("enc_", "attn_", "teacher_head"))]
    student_params = [p for n, p in net.named_parameters() if n.startswith(("enc_", "student_"))]
    teacher_only = [p for n, p in net.named_parameters() if n.startswith(("attn_", "teacher_head"))]
    student_only = [p for n, p in net.named_parameters() if n.startswith("student_")]

    mil_opt = torch.optim.Adam(teacher_params, lr=float(lr), weight_decay=1e-3)
    mil_drop_gen = make_torch_rng("cpu", "torch_init", "scmild_mil_drop", *seed_toks)
    for _step in range(int(mil_steps)):
        mil_opt.zero_grad(set_to_none=True)
        z_all = net.encode(x_dev, drop_gen=mil_drop_gen)
        t_logits, _ = net.teacher_forward_packed(z_all, p_idx, drop_gen=mil_drop_gen)
        bce = F.binary_cross_entropy_with_logits(t_logits, y_dev, reduction="none")
        loss = torch.sum(w_dev * bce)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(teacher_params, max_norm=5.0)
        mil_opt.step()

    cell_is_pos_bag = np.zeros(n_total, dtype=bool)
    for (s, e), m_b in zip(slices, tr_metas):
        cell_is_pos_bag[s:e] = m_b.tissue_type == "LM"
    pos_cell_idx_dev = torch.from_numpy(np.flatnonzero(cell_is_pos_bag).astype(np.int64)).to(device=dev)

    # Stage 3: Alternating Teacher / Student + Iterative Positive-Bag Hard GMM Refresh + Positive-Bag-Only OPL (scMILD iScience 2026)
    n_alt_rounds = 3
    steps_per_round = max(1, int(joint_steps) // n_alt_rounds)
    student_opt = torch.optim.Adam(student_params, lr=float(lr) * 0.5, weight_decay=1e-3)
    teacher_alt_opt = torch.optim.Adam(teacher_params, lr=float(lr) * 0.5, weight_decay=1e-3)

    gmm_high = 1
    gmm_thr = 0.0

    for r_idx in range(n_alt_rounds):
        # 3a. Extract continuous Teacher attention targets (for Student BCE) & 2-component GMM binary labels (for OPL)
        enforce_eval_inference_mode(net, freeze_params=False)
        with torch.inference_mode():
            z_eval = net.encode(x_dev)
            _, attn_eval = net.teacher_forward_packed(z_eval, p_idx)
            attn_np = attn_eval.detach().cpu().numpy().astype(np.float64)

        rel_attn = np.empty_like(attn_np)
        stu_target_np = np.zeros(n_total, dtype=np.float32)
        for (s, e), m_b in zip(slices, tr_metas):
            a_slice = np.maximum(0.0, attn_np[s:e])
            rel_attn[s:e] = np.log1p(a_slice * float(max(1, e - s)))
            if m_b.tissue_type == "LM" and e > s:
                # Continuous Teacher attention supervision on positive bags (min-max normalized into [0, 1]), 0 on negatives!
                a_min = float(np.min(a_slice))
                a_max = float(np.max(a_slice))
                if a_max - a_min > 1e-12:
                    stu_target_np[s:e] = ((a_slice - a_min) / (a_max - a_min)).astype(np.float32)
                else:
                    stu_target_np[s:e] = 0.5

        pos_scores = rel_attn[cell_is_pos_bag].reshape(-1, 1)
        if pos_scores.size >= 4 and float(np.std(pos_scores)) > 1e-8:
            gmm_seed = derive_seed32("kmedoids", "scmild_gmm", r_idx, *seed_toks)
            gmm = GaussianMixture(n_components=2, covariance_type="full", reg_covar=1e-5, random_state=gmm_seed)
            gmm.fit(pos_scores)
            means_1d = gmm.means_.ravel()
            gmm_high = int(np.argmax(means_1d))
            gmm_thr = float(np.mean(means_1d))
            post_pos = gmm.predict_proba(pos_scores)[:, gmm_high]
            opl_gmm_pos_np = (post_pos >= 0.5).astype(np.float32)
        else:
            gmm_thr = float(np.median(pos_scores)) if pos_scores.size > 0 else 0.0
            opl_gmm_pos_np = np.ones((pos_scores.shape[0],), dtype=np.float32)

        stu_target_dev = torch.from_numpy(stu_target_np).to(device=dev)
        opl_gmm_pos_dev = torch.from_numpy(opl_gmm_pos_np).to(device=dev)

        # 3b. Student (continuous Teacher attention supervision + Positive-Bag GMM OPL) update (Teacher branch frozen!)
        net.train()
        for p in teacher_only:
            p.requires_grad_(False)
        for p in student_only:
            p.requires_grad_(True)
        stu_drop_gen = make_torch_rng("cpu", "torch_init", "scmild_stu_drop", r_idx, *seed_toks)
        for _step in range(steps_per_round):
            student_opt.zero_grad(set_to_none=True)
            z_all = net.encode(x_dev, drop_gen=stu_drop_gen)
            s_cells = net.student_forward_cells(z_all, drop_gen=stu_drop_gen)
            l_student_cell = F.binary_cross_entropy_with_logits(s_cells, stu_target_dev)
            if int(pos_cell_idx_dev.numel()) >= 4:
                l_opl = orthogonal_projection_loss(z_all[pos_cell_idx_dev], opl_gmm_pos_dev)
            else:
                l_opl = z_all.new_zeros(())
            loss_s = l_student_cell + 0.1 * l_opl
            loss_s.backward()
            torch.nn.utils.clip_grad_norm_(student_params, max_norm=5.0)
            student_opt.step()

        # 3c. Teacher (sample-level MIL) alternating update (Student branch frozen!)
        for p in teacher_only:
            p.requires_grad_(True)
        for p in student_only:
            p.requires_grad_(False)
        tea_drop_gen = make_torch_rng("cpu", "torch_init", "scmild_tea_drop", r_idx, *seed_toks)
        for _step in range(steps_per_round):
            teacher_alt_opt.zero_grad(set_to_none=True)
            z_all = net.encode(x_dev, drop_gen=tea_drop_gen)
            t_logits, _ = net.teacher_forward_packed(z_all, p_idx, drop_gen=tea_drop_gen)
            l_teacher = torch.sum(w_dev * F.binary_cross_entropy_with_logits(t_logits, y_dev, reduction="none"))
            l_teacher.backward()
            torch.nn.utils.clip_grad_norm_(teacher_params, max_norm=5.0)
            teacher_alt_opt.step()

        for p in student_only:
            p.requires_grad_(True)

    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif dev.type == "xpu" and hasattr(torch, "xpu"):
        torch.xpu.synchronize()

    net = net.to(device="cpu", dtype=torch.float32)
    enforce_eval_inference_mode(net, freeze_params=False)

    del x_dev, p_idx, y_dev, w_dev, stu_target_dev, opl_gmm_pos_dev, pos_cell_idx_dev
    if train_device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif train_device.startswith("xpu") and hasattr(torch, "xpu"):
        torch.xpu.empty_cache()

    return ScMILDFoldMember(
        fold_idx=fold_idx,
        model_name=model_name,
        is_zinb=is_zinb,
        train_axis_genes=axis_genes,
        train_axis_sha256=axis_sha,
        hvg_genes=hvg_genes,
        mean=mu,
        std=sd,
        model=net,
        gmm_high_component=gmm_high,
        gmm_threshold=gmm_thr,
        n_params=net.count_trainable_parameters(),
        train_donors=tr_donors,
    )


def fit_scmild_predictor(
    bags_T: Sequence[BagExpressionInput],
    *,
    model_name: str,
    protocol: str,
    inner_splits: Optional[Sequence[Tuple[Sequence[str], Sequence[str]]]] = None,
    n_inner: int = 5,
    n_hvg: int = PCA_DEFAULT_N_HVG,
    ae_epochs: int = 20,
    mil_steps: int = 80,
    joint_steps: int = 80,
    lr: float = 5e-3,
    train_device: str = "cpu",
    subpop_cfg: Optional[Mapping[str, Any]] = None,
    gate_axis_genes: Optional[Sequence[str]] = None,
) -> ScMILDPredictorT:
    """Fit `AENB-scMILD` (T1 raw counts ONLY) or `Continuous-scMILD-Adapter` (T2 continuous track ONLY)."""
    t_start = time.perf_counter()
    configure_deterministic_fp32()

    eligible_bags = sorted(
        [b for b in bags_T if b.is_eligible],
        key=lambda b: (b.cohort_id, b.donor_uid, b.tissue_type, b.lesion_uid, b.bag_key),
    )

    # Mandatory hard two-table routing guard BEFORE any computation!
    canonical_name = enforce_scmild_table_routing(
        protocol=protocol,
        model_name=model_name,
        value_scales=[b.value_scale for b in eligible_bags],
    )
    is_zinb = canonical_name == SCMILD_RAW_COUNT_MODEL
    rep_label = SCMILD_RAW_COUNT_REPRESENTATION if is_zinb else SCMILD_CONTINUOUS_REPRESENTATION

    if len({b.donor_uid for b in eligible_bags}) < n_inner and inner_splits is None:
        return ScMILDPredictorT(
            status=MODEL_STATUS_DEGENERATE,
            model_name=canonical_name,
            representation=rep_label,
            dual_class_report={"dual_class_ok": False, "reason": "fewer_donors_than_n_inner"},
            fit_seconds=time.perf_counter() - t_start,
        )

    resolved_inner = _build_inner_splits_for_T(eligible_bags, n_inner=n_inner, inner_splits=inner_splits)
    dual_ok, dual_report = _check_dual_class_gate(eligible_bags, resolved_inner)
    if not dual_ok:
        return ScMILDPredictorT(
            status=MODEL_STATUS_DEGENERATE,
            model_name=canonical_name,
            representation=rep_label,
            dual_class_report=dual_report,
            fit_seconds=time.perf_counter() - t_start,
        )

    members: List[ScMILDFoldMember] = []
    oof_metas: List[BagMeta] = []
    oof_scores: List[float] = []
    oof_folds: List[int] = []

    for k, (tr_donors, va_donors) in enumerate(resolved_inner):
        tr_set = set(tr_donors)
        va_set = set(va_donors)
        tr_bags = [b for b in eligible_bags if b.donor_uid in tr_set]
        tr_tum_bags = [b for b in tr_bags if b.tissue_type in {"PT", "LM"}]
        va_bags = [b for b in eligible_bags if b.donor_uid in va_set]

        mem = _train_single_scmild_member(
            fold_idx=k,
            model_name=canonical_name,
            is_zinb=is_zinb,
            tr_bags=tr_bags,
            tr_tum_bags=tr_tum_bags,
            n_hvg=n_hvg,
            ae_epochs=ae_epochs,
            mil_steps=mil_steps,
            joint_steps=joint_steps,
            lr=lr,
            train_device=train_device,
        )
        members.append(mem)

        for vbag in va_bags:
            res = mem.predict_bag(vbag)
            if res["gate_passed"]:
                oof_metas.append(_bag_meta(vbag))
                oof_scores.append(float(res["raw_score"]))
                oof_folds.append(k)

    if not oof_metas:
        return ScMILDPredictorT(
            status=MODEL_STATUS_DEGENERATE,
            model_name=canonical_name,
            representation=rep_label,
            dual_class_report={**dual_report, "post_gate_oof_dual_class_ok": False},
            fit_seconds=time.perf_counter() - t_start,
        )

    all_w = compute_lesion_weights(oof_metas)
    tum_m = np.asarray([m.tissue_type in {"PT", "LM"} for m in oof_metas], dtype=bool)
    oof_arr = np.asarray(oof_scores, dtype=np.float64)
    tum_scores = oof_arr[tum_m]
    tum_y = np.asarray([1.0 if m.tissue_type == "LM" else 0.0 for m in oof_metas], dtype=np.float64)[tum_m]
    tum_w = all_w[tum_m]

    if not (np.any(tum_y == 0.0) and np.any(tum_y == 1.0)):
        return ScMILDPredictorT(
            status=MODEL_STATUS_DEGENERATE,
            model_name=canonical_name,
            representation=rep_label,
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
        for meta, sc, fk, wb in zip(oof_metas, oof_arr, oof_folds, all_w)
    ]

    return ScMILDPredictorT(
        status=MODEL_STATUS_OK,
        model_name=canonical_name,
        representation=rep_label,
        members=members,
        platt=platt,
        tau_raw_0=0.0,
        tau_raw_sens75=tau_s75,
        oof_achieved_sens75=ach_s75,
        oof_predictions=oof_rows,
        dual_class_report=dual_report,
        fit_seconds=time.perf_counter() - t_start,
        trainable_params_per_member=members[0].n_params if members else 0,
        subpop_cfg=subpop_cfg,
        gate_axis_genes=tuple(str(g) for g in gate_axis_genes) if gate_axis_genes is not None else None,
    )

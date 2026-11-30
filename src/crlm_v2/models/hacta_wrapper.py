"""Hierarchical MIL (HA & CTA, Bioinformatics 2025) with strict inner-fold sub-cluster centroid fitting.

Implements V2.7 Master Specification §1.3 item 6 & Part 04 §1 (Do & Lähdesmäki, Bioinformatics 2025):
- `HierarchicalMIL-CTA` (Cell Type Attention): mean pooling within each fine sub-cluster followed by
  masked gated attention across present sub-clusters in each bag.
- `HierarchicalMIL-HA` (Hierarchical Attention): two-level nested gated attention — Level 1 attention
  within each fine sub-cluster, followed by Level 2 masked gated attention across present sub-clusters.
- Anti-leakage guarantee: fine sub-cluster centroids (K-Means) and feature standardization are fit
  STRICTLY inside each inner training fold `T_k = T \\ V_k` using `derive_seed32("kmedoids", ...)`
  and `make_numpy_rng("kmedoids", ...)`, then frozen and projected to validation `V_k` and test bags
  under `model.eval()` + `torch.inference_mode()` + FP32 + `allow_tf32=False`.
"""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans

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
    derive_seed32,
    enforce_eval_inference_mode,
    make_numpy_rng,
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


HACTA_MODEL_NAMES: Tuple[str, ...] = (
    "HierarchicalMIL-CTA",
    "HierarchicalMIL-HA",
)

DEFAULT_N_SUBCLUSTERS: int = 8
MAX_CENTROID_FIT_CELLS: int = 20000


def _assign_clusters_nearest(x_std: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Assign each row of `x_std (N, D)` to nearest centroid `(G, D)` by squared Euclidean distance."""
    # ||x - c||^2 = ||x||^2 + ||c||^2 - 2 x c^T
    x_sq = np.sum(x_std * x_std, axis=1, keepdims=True)
    c_sq = np.sum(centroids * centroids, axis=1, keepdims=True).T
    dists = x_sq + c_sq - 2.0 * (x_std @ centroids.T)
    return np.argmin(dists, axis=1).astype(np.int64)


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


class HierarchicalMILNet(nn.Module):
    """Unified PyTorch implementation of Hierarchical MIL CTA (mean->attn) and HA (attn->attn)."""

    def __init__(
        self,
        in_dim: int,
        *,
        n_clusters: int = DEFAULT_N_SUBCLUSTERS,
        variant: str = "HA",  # "CTA" | "HA"
        proj_dim: int = 32,
        attn_dim: int = 32,
        dropout: float = 0.2,
        seed_tokens: Sequence[object] = ("hacta",),
    ) -> None:
        super().__init__()
        if variant not in {"CTA", "HA"}:
            raise ValueError(f"variant must be 'CTA' or 'HA', got {variant!r}")
        self.in_dim = int(in_dim)
        self.n_clusters = int(n_clusters)
        self.variant = str(variant)
        self.proj_dim = int(proj_dim)
        self.attn_dim = int(attn_dim)
        self.dropout_p = float(dropout)

        with torch.random.fork_rng(devices=[]):
            self.proj = nn.Linear(self.in_dim, self.proj_dim, bias=True)
            self.proj_drop = nn.Dropout(p=float(dropout))

            # Level 1 within-cluster gated attention (HA only)
            if self.variant == "HA":
                self.cell_v = nn.Linear(self.proj_dim, self.attn_dim, bias=True)
                self.cell_u = nn.Linear(self.proj_dim, self.attn_dim, bias=True)
                self.cell_drop = nn.Dropout(p=float(dropout))
                self.cell_w = nn.Linear(self.attn_dim, 1, bias=False)
            else:
                self.cell_v = None
                self.cell_u = None
                self.cell_drop = None
                self.cell_w = None

            # Level 2 across-cluster gated attention (both CTA and HA)
            self.grp_v = nn.Linear(self.proj_dim, self.attn_dim, bias=True)
            self.grp_u = nn.Linear(self.proj_dim, self.attn_dim, bias=True)
            self.grp_drop = nn.Dropout(p=float(dropout))
            self.grp_w = nn.Linear(self.attn_dim, 1, bias=False)

            self.head = nn.Linear(self.proj_dim, 1, bias=True)
        self._init_deterministic(seed_tokens)

    def _init_deterministic(self, seed_tokens: Sequence[object]) -> None:
        gen = make_torch_rng("cpu", "torch_init", "hacta", self.variant, self.in_dim, *seed_tokens)
        with torch.no_grad():
            for name, p in self.named_parameters():
                if p.ndim >= 2:
                    scale = 1.0 / math.sqrt(max(1.0, float(p.shape[-1])))
                    p.copy_(torch.randn(p.shape, generator=gen, dtype=torch.float32) * scale)
                else:
                    p.zero_()

    def forward_packed(
        self,
        x_all: torch.Tensor,  # (N_cells, D)
        cluster_ids: torch.Tensor,  # (N_cells,) int64 in [0, G-1]
        bag_ids: torch.Tensor,  # (N_cells,) int64 in [0, B-1]
        n_bags: int,
        *,
        drop_gen: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Vectorized loop-free hierarchical forward returning `(bag_logits [B], grp_attn [B, G], eff_cell_w [N])`."""
        g_cnt = self.n_clusters
        u_all = _apply_local_dropout(F.relu(self.proj(x_all)), self.dropout_p, self.training, drop_gen)  # (N, d)
        sub_id = bag_ids * g_cnt + cluster_ids  # (N,) in [0, B*G - 1]
        n_sub = n_bags * g_cnt

        # Count cells per (bag, cluster)
        ones = x_all.new_ones((x_all.shape[0],))
        counts = x_all.new_zeros((n_sub,)).index_add(0, sub_id, ones)  # (B*G,)
        present_mask = (counts > 0.0).view(n_bags, g_cnt)  # (B, G)

        if self.variant == "CTA":
            # Level 1: exact mean pooling within each cluster
            sum_u = x_all.new_zeros((n_sub, self.proj_dim)).index_add(0, sub_id, u_all)
            safe_cnt = torch.clamp(counts, min=1.0).unsqueeze(1)
            grp_repr = (sum_u / safe_cnt).view(n_bags, g_cnt, self.proj_dim)
            cell_within_w = 1.0 / torch.clamp(counts[sub_id], min=1.0)
        else:
            # Level 1: exact numerically stabilized within-cluster softmax attention (zero scatter dependency!)
            assert self.cell_v is not None and self.cell_u is not None and self.cell_drop is not None and self.cell_w is not None
            c_gate = _apply_local_dropout(
                torch.tanh(self.cell_v(u_all)) * torch.sigmoid(self.cell_u(u_all)),
                self.dropout_p,
                self.training,
                drop_gen,
            )
            c_logits = self.cell_w(c_gate).squeeze(-1)  # (N,)

            # Subtract per-subbag max (detached constant shift for exact gradient & stability)
            sub_max = x_all.new_full((n_sub,), float("-inf"))
            sub_max = sub_max.scatter_reduce(0, sub_id, c_logits.detach(), reduce="amax", include_self=True).detach()
            exp_c = torch.exp(c_logits - sub_max[sub_id])
            sub_den = x_all.new_zeros((n_sub,)).index_add(0, sub_id, exp_c)
            cell_within_w = exp_c / torch.clamp(sub_den[sub_id], min=1e-12)  # (N,)

            weighted_u = u_all * cell_within_w.unsqueeze(1)
            grp_repr = x_all.new_zeros((n_sub, self.proj_dim)).index_add(0, sub_id, weighted_u).view(
                n_bags, g_cnt, self.proj_dim
            )

        # Level 2: masked gated attention across present clusters per bag
        g_gate = _apply_local_dropout(
            torch.tanh(self.grp_v(grp_repr)) * torch.sigmoid(self.grp_u(grp_repr)),
            self.dropout_p,
            self.training,
            drop_gen,
        )
        g_logits = self.grp_w(g_gate).squeeze(-1)  # (B, G)
        g_logits_masked = torch.where(present_mask, g_logits, x_all.new_full((), float("-inf")))
        grp_attn = F.softmax(g_logits_masked, dim=1)  # (B, G)

        bag_repr = torch.sum(grp_attn.unsqueeze(-1) * grp_repr, dim=1)  # (B, d)
        bag_logits = self.head(bag_repr).squeeze(-1)  # (B,)

        # Effective cell weight = grp_attn[b, g] * cell_within_w[c] (sums to 1 per bag!)
        eff_cell_w = grp_attn[bag_ids, cluster_ids] * cell_within_w
        return bag_logits, grp_attn, eff_cell_w

    def l2_penalty(self) -> torch.Tensor:
        total: Optional[torch.Tensor] = None
        for p in self.parameters():
            if p.requires_grad:
                sq = torch.sum(p * p)
                total = sq if total is None else (total + sq)
        assert total is not None
        return total

    def count_trainable_parameters(self) -> int:
        return int(sum(p.numel() for p in self.parameters() if p.requires_grad))


@dataclass
class HACTAFoldMember:
    """One inner-fold HA or CTA member with frozen centroids & neural weights strictly from T_k."""

    fold_idx: int
    model_name: str
    variant: str
    representation: str
    lambda_l2: float
    train_axis_genes: Tuple[str, ...]
    train_axis_sha256: str
    pca_encoder: Optional[FoldPCAEncoder]
    scaler_mean: np.ndarray  # (D,) float64
    scaler_std: np.ndarray  # (D,) float64
    centroids: np.ndarray  # (G, D) float64 fitted strictly on T_k!
    model: HierarchicalMILNet
    n_params: int
    train_donors: Tuple[str, ...] = ()

    def predict_bag(
        self,
        bag: BagExpressionInput,
        *,
        scgpt_encoder: Optional[ScGPTDeterministicEncoder] = None,
        mmap_cache: Optional[LazyMmapEmbeddingCache] = None,
        precomputed_emb: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        configure_deterministic_fp32()
        enforce_eval_inference_mode(self.model, freeze_params=False)
        assert not self.model.training, "HierarchicalMILNet MUST be in eval() mode during inference!"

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
                raise ValueError("scgpt_encoder required for scGPT HA/CTA inference.")
        else:
            raise ValueError(f"Unsupported representation={self.representation!r}")

        if emb.shape[0] == 0:
            return {"gate_passed": False, "abstain_reason": "ABSTAIN_EMPTY_BAG"}

        x_std = (emb - self.scaler_mean) / self.scaler_std
        c_ids = _assign_clusters_nearest(x_std, self.centroids)

        dev = next(self.model.parameters()).device
        x_t = torch.from_numpy(np.ascontiguousarray(x_std, dtype=np.float32)).to(device=dev)
        c_t = torch.from_numpy(c_ids).to(device=dev)
        b_t = torch.zeros((x_t.shape[0],), dtype=torch.long, device=dev)

        with torch.inference_mode():
            logits, grp_attn, eff_w = self.model.forward_packed(x_t, c_t, b_t, n_bags=1)
            # Compute additive cell contribution in projected space
            u_all = F.relu(self.model.proj(x_t))
            beta = self.model.head.weight.squeeze(0)
            beta0 = float(self.model.head.bias.detach().cpu().item())
            phi_c = eff_w * (u_all @ beta)

        return {
            "gate_passed": True,
            "abstain_reason": None,
            "raw_score": float(logits[0].detach().cpu().item()),
            "beta0": beta0,
            "group_attention": grp_attn[0].detach().cpu().numpy().astype(np.float32),
            "attention_weights": eff_w.detach().cpu().numpy().astype(np.float32),
            "cell_contributions": phi_c.detach().cpu().numpy().astype(np.float32),
        }


@dataclass
class HACTAPredictorT:
    """Frozen 5-member Hierarchical MIL (HA or CTA) ensemble."""

    status: str
    model_name: str
    representation: str
    members: List[HACTAFoldMember] = field(default_factory=list)
    best_lambda_l2: float = 1e-3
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


def fit_hacta_predictor(
    bags_T: Sequence[BagExpressionInput],
    *,
    model_name: str = "HierarchicalMIL-HA",
    representation: str = "PCA-32",
    inner_splits: Optional[Sequence[Tuple[Sequence[str], Sequence[str]]]] = None,
    n_inner: int = 5,
    n_clusters: int = DEFAULT_N_SUBCLUSTERS,
    l2_grid: Sequence[float] = (1e-3, 1e-2),
    scgpt_encoder: Optional[ScGPTDeterministicEncoder] = None,
    mmap_cache: Optional[LazyMmapEmbeddingCache] = None,
    pca_fold_cache: Optional[Dict[Tuple[str, ...], FoldPCAEncoder]] = None,
    n_hvg: int = PCA_DEFAULT_N_HVG,
    n_components: int = PCA_DEFAULT_N_COMPONENTS,
    n_steps: int = 200,
    lr: float = 1e-2,
    train_device: str = "cpu",
) -> HACTAPredictorT:
    """Fit Hierarchical MIL (`HierarchicalMIL-CTA` or `HierarchicalMIL-HA`) with strict inner-fold centroids."""
    t_start = time.perf_counter()
    configure_deterministic_fp32()
    if model_name not in HACTA_MODEL_NAMES:
        raise ValueError(f"Unknown model_name={model_name!r}; expected one of {HACTA_MODEL_NAMES}")
    variant = "CTA" if model_name.endswith("CTA") else "HA"

    eligible_bags = sorted(
        [b for b in bags_T if b.is_eligible],
        key=lambda b: (b.cohort_id, b.donor_uid, b.tissue_type, b.lesion_uid, b.bag_key),
    )
    if len({b.donor_uid for b in eligible_bags}) < n_inner and inner_splits is None:
        return HACTAPredictorT(
            status=MODEL_STATUS_DEGENERATE,
            model_name=model_name,
            representation=representation,
            dual_class_report={"dual_class_ok": False, "reason": "fewer_donors_than_n_inner"},
            fit_seconds=time.perf_counter() - t_start,
        )

    resolved_inner = _build_inner_splits_for_T(eligible_bags, n_inner=n_inner, inner_splits=inner_splits)
    dual_ok, dual_report = _check_dual_class_gate(eligible_bags, resolved_inner)
    if not dual_ok:
        return HACTAPredictorT(
            status=MODEL_STATUS_DEGENERATE,
            model_name=model_name,
            representation=representation,
            dual_class_report=dual_report,
            fit_seconds=time.perf_counter() - t_start,
        )

    # Prepare inner folds + fit fine sub-cluster centroids STRICTLY on T_k ONLY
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
                raise ValueError("scgpt_encoder is required for scGPT HA/CTA.")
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

        x_tr_all = np.concatenate(tr_embs, axis=0).astype(np.float64, copy=False)
        mu = np.mean(x_tr_all, axis=0)
        sd_raw = np.std(x_tr_all, axis=0, ddof=0)
        sd = np.where(sd_raw > 1e-8, sd_raw, 1.0)
        x_tr_std = (x_tr_all - mu) / sd

        donors_sha = hashlib.sha256(",".join(tr_donors).encode("utf-8")).hexdigest()[:16]
        n_total_cells = int(x_tr_std.shape[0])
        k_eff = min(int(n_clusters), max(1, n_total_cells))

        if n_total_cells > MAX_CENTROID_FIT_CELLS:
            rng_sub = make_numpy_rng("kmedoids", "hacta_sub", representation, k, axis_sha[:16], donors_sha)
            sub_idx = rng_sub.choice(n_total_cells, size=MAX_CENTROID_FIT_CELLS, replace=False)
            x_fit_km = x_tr_std[sub_idx]
        else:
            x_fit_km = x_tr_std

        km_seed = derive_seed32("kmedoids", "hacta_km", representation, k, axis_sha[:16], donors_sha)
        km = KMeans(n_clusters=k_eff, init="k-means++", n_init=10, max_iter=100, random_state=km_seed)
        km.fit(x_fit_km)
        centroids = np.asarray(km.cluster_centers_, dtype=np.float64)

        tr_cluster_ids = _assign_clusters_nearest(x_tr_std, centroids)
        bag_id_list = [np.full((int(b.shape[0]),), bi, dtype=np.int64) for bi, b in enumerate(tr_embs)]
        tr_bag_ids = np.concatenate(bag_id_list, axis=0)

        prepared.append(
            {
                "fold_idx": k,
                "train_donors": tuple(tr_donors),
                "donors_sha": donors_sha,
                "train_axis_genes": axis_genes,
                "train_axis_sha256": axis_sha,
                "pca_encoder": pca_enc,
                "mu": mu,
                "sd": sd,
                "centroids": centroids,
                "n_clusters": k_eff,
                "x_tr_std": x_tr_std.astype(np.float32, copy=False),
                "tr_cluster_ids": tr_cluster_ids,
                "tr_bag_ids": tr_bag_ids,
                "tr_metas": tr_metas,
                "val_bags": va_bags,
                "val_embs": va_embs,
            }
        )

    members_by_l2: Dict[float, List[HACTAFoldMember]] = {float(l2): [] for l2 in l2_grid}
    oof_metas_by_l2: Dict[float, List[BagMeta]] = {float(l2): [] for l2 in l2_grid}
    oof_scores_by_l2: Dict[float, List[float]] = {float(l2): [] for l2 in l2_grid}
    oof_folds_by_l2: Dict[float, List[int]] = {float(l2): [] for l2 in l2_grid}

    dev = torch.device(train_device)

    for pf in prepared:
        k = int(pf["fold_idx"])
        x_dev = torch.from_numpy(np.ascontiguousarray(pf["x_tr_std"], dtype=np.float32)).to(device=dev)
        c_dev = torch.from_numpy(pf["tr_cluster_ids"]).to(device=dev)
        b_dev = torch.from_numpy(pf["tr_bag_ids"]).to(device=dev)
        n_b_tr = len(pf["tr_metas"])

        y_np = np.asarray([1.0 if m.tissue_type == "LM" else 0.0 for m in pf["tr_metas"]], dtype=np.float32)
        w_np = compute_lesion_weights(pf["tr_metas"]).astype(np.float32)
        w_sum = float(np.sum(w_np))
        if w_sum > 0.0:
            w_np = w_np / w_sum
        y_dev = torch.from_numpy(y_np).to(device=dev)
        w_dev = torch.from_numpy(w_np).to(device=dev)

        for l2_val in l2_grid:
            l2f = float(l2_val)
            seed_toks = (variant, representation, k, f"l2{l2f:g}", pf["train_axis_sha256"][:16], pf["donors_sha"])
            net = HierarchicalMILNet(
                in_dim=int(x_dev.shape[1]),
                n_clusters=int(pf["n_clusters"]),
                variant=variant,
                seed_tokens=seed_toks,
            ).to(device=dev, dtype=torch.float32)
            net.train()

            optimizer = torch.optim.Adam(net.parameters(), lr=float(lr), weight_decay=0.0)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, int(n_steps)), eta_min=1e-4
            )
            # Pure device-local CPU torch.Generator for dropout (ZERO torch.manual_seed / global RNG calls!)
            drop_gen = make_torch_rng("cpu", "torch_init", "hacta_drop", *seed_toks)
            for _step in range(int(n_steps)):
                optimizer.zero_grad(set_to_none=True)
                logits, _, _ = net.forward_packed(x_dev, c_dev, b_dev, n_bags=n_b_tr, drop_gen=drop_gen)
                bce = F.binary_cross_entropy_with_logits(logits, y_dev, reduction="none")
                loss = torch.sum(w_dev * bce) + l2f * net.l2_penalty()
                loss.backward()
                optimizer.step()
                scheduler.step()

            if train_device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.synchronize()
            elif train_device.startswith("xpu") and hasattr(torch, "xpu"):
                torch.xpu.synchronize()

            net = net.to(device="cpu", dtype=torch.float32)
            enforce_eval_inference_mode(net, freeze_params=False)

            mem = HACTAFoldMember(
                fold_idx=k,
                model_name=model_name,
                variant=variant,
                representation=representation,
                lambda_l2=l2f,
                train_axis_genes=pf["train_axis_genes"],
                train_axis_sha256=pf["train_axis_sha256"],
                pca_encoder=pf["pca_encoder"],
                scaler_mean=pf["mu"],
                scaler_std=pf["sd"],
                centroids=pf["centroids"],
                model=net,
                n_params=net.count_trainable_parameters(),
                train_donors=pf["train_donors"],
            )
            members_by_l2[l2f].append(mem)

            for vbag in pf["val_bags"]:
                ve = pf["val_embs"].get(vbag.bag_key)
                if ve is None:
                    continue
                res = mem.predict_bag(vbag, precomputed_emb=ve)
                if res["gate_passed"]:
                    oof_metas_by_l2[l2f].append(_bag_meta(vbag))
                    oof_scores_by_l2[l2f].append(float(res["raw_score"]))
                    oof_folds_by_l2[l2f].append(k)

        del x_dev, c_dev, b_dev, y_dev, w_dev
        if train_device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif train_device.startswith("xpu") and hasattr(torch, "xpu"):
            torch.xpu.empty_cache()

    cand_evals: List[Tuple[float, float, float]] = []
    for l2_val in l2_grid:
        l2f = float(l2_val)
        metas = oof_metas_by_l2[l2f]
        if not metas:
            continue
        scores = np.asarray(oof_scores_by_l2[l2f], dtype=np.float64)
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
        cand_evals.append((l2f, bce, sens_lm))

    if not cand_evals:
        return HACTAPredictorT(
            status=MODEL_STATUS_DEGENERATE,
            model_name=model_name,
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
    best_l2 = min(tied, key=lambda x: -x[0])[0]

    best_members = members_by_l2[best_l2]
    best_metas = oof_metas_by_l2[best_l2]
    best_scores = np.asarray(oof_scores_by_l2[best_l2], dtype=np.float64)
    best_folds = oof_folds_by_l2[best_l2]

    all_w = compute_lesion_weights(best_metas)
    tum_m = np.asarray([m.tissue_type in {"PT", "LM"} for m in best_metas], dtype=bool)
    tum_scores = best_scores[tum_m]
    tum_y = np.asarray([1.0 if m.tissue_type == "LM" else 0.0 for m in best_metas], dtype=np.float64)[tum_m]
    tum_w = all_w[tum_m]

    if not (np.any(tum_y == 0.0) and np.any(tum_y == 1.0)):
        return HACTAPredictorT(
            status=MODEL_STATUS_DEGENERATE,
            model_name=model_name,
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

    return HACTAPredictorT(
        status=MODEL_STATUS_OK,
        model_name=model_name,
        representation=representation,
        members=best_members,
        best_lambda_l2=best_l2,
        platt=platt,
        tau_raw_0=0.0,
        tau_raw_sens75=tau_s75,
        oof_achieved_sens75=ach_s75,
        oof_predictions=oof_rows,
        dual_class_report=dual_report,
        fit_seconds=time.perf_counter() - t_start,
        trainable_params_per_member=best_members[0].n_params if best_members else 0,
    )

"""All 7 CRLM V2.7 MIL/MLP architectures with M=32 gated attention and exact additive attributions.

Implements V2.7 Master Specification §1.3 & Part 04 §1:
1. `MeanPool-Linear`: uniform weights a_{b,c}=1/n_b, identity W_proj=I, linear head (beta, beta_0).
2. `Linear-ABMIL`: linear projection W_proj (bias=False), single-branch tanh attention (M=32), linear head.
3. `Gated-ABMIL`: linear projection W_proj (bias=False), gated tanh*sigmoid attention (M=32), linear head.
4. `PairedMLP`: mean-pooled bag -> 2-layer MLP (hidden=32, ReLU, Dropout), paired tumor loss.
5. `Paired-ABMIL`: identical gated attention MIL to PairedBgMIL, trained WITHOUT background losses.
6. `PairedBgMIL`: gated attention MIL (M=32) with full 7-set zero-safe background constraints.
7. `PairedBgMIL-PanImmune`: pan-immune gated attention MIL (M=32) over pooled 3-lineage bags.

Key architectural invariants:
- Linear projection `proj = nn.Linear(d_in, d_proj, bias=False)` + linear head `head = nn.Linear(d_proj, 1)`
  guarantees exact additive cell contributions `phi_{b,c} = a_{b,c} * (beta^T u_{b,c})` summing to
  `s_b - beta_0`, and exact PCA/Ridge-CPCA gene attribution `A_{k,O}^T W_proj^T beta` whose sum over
  observed genes equals `s_b - beta_0` to machine precision!
- Dropout layers in attention/MLP are active in `train()` mode and deterministically disabled in `eval()`
  mode (`enforce_eval_inference_mode` + `torch.inference_mode()` + FP32 + `allow_tf32=False`).
- Normalized attention entropy penalty:
    R_ent(a_b) = 1 + (1 / ln(n_b)) * sum_c a_{b,c} * ln(max(a_{b,c}, 1e-12))   if n_b >= 2 else 0.0.
- All weight initialization uses `torch.random.fork_rng(devices=[])` + `make_torch_rng("cpu", "torch_init", ...)`
  so global Torch RNG state is never mutated.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from crlm_v2.infra.determinism import (
    configure_deterministic_fp32,
    enforce_eval_inference_mode,
    make_torch_rng,
)


DEFAULT_PROJ_DIM: int = 32
DEFAULT_ATTN_DIM: int = 32
DEFAULT_DROPOUT: float = 0.2

CORE_TIER1_MODEL_NAMES: Tuple[str, ...] = (
    "MeanPool-Linear",
    "Paired-ABMIL",
    "PairedBgMIL",
)

ALL_MIL_MODEL_NAMES: Tuple[str, ...] = (
    "MeanPool-Linear",
    "Linear-ABMIL",
    "Gated-ABMIL",
    "PairedMLP",
    "Paired-ABMIL",
    "PairedBgMIL",
    "PairedBgMIL-PanImmune",
)


@dataclass
class MILForwardOutput:
    """Outputs of a single-bag or packed-bag MIL forward pass."""

    logits: torch.Tensor  # (n_bags,) float32
    attention_weights: List[torch.Tensor]  # list of (n_cells_b,) float32 summing to 1
    cell_contributions: List[torch.Tensor]  # list of (n_cells_b,) float32; sum == s_b - beta_0
    entropy_penalties: torch.Tensor  # (n_bags,) float32 R_ent(a_b)


def compute_normalized_attention_entropy(attn: torch.Tensor) -> torch.Tensor:
    """Compute normalized anti-collapse entropy R_ent(a_b) in [0, 1] (Master Spec §1.3 item 3).

    R_ent(a_b) = 1 + (1 / ln(n_b)) * sum_c a_{b,c} ln(max(a_{b,c}, 1e-12)) for n_b >= 2, else 0.0.
    Equals 0.0 for uniform attention (1/n_b) and approaches 1.0 for 1-hot collapsed attention.
    """
    n_b = int(attn.numel())
    if n_b < 2:
        return attn.new_zeros(())
    clamped = torch.clamp(attn, min=1e-12)
    ent_term = torch.sum(attn * torch.log(clamped)) / math.log(float(n_b))
    return 1.0 + ent_term


def _init_module_deterministic(module: nn.Module, seed_tokens: Sequence[object]) -> None:
    """Initialize all linear parameters deterministically via local CPU torch.Generator."""
    gen = make_torch_rng("cpu", "torch_init", *seed_tokens)
    with torch.no_grad():
        for name, param in module.named_parameters():
            if param.ndim >= 2:
                fan_in = float(param.shape[-1])
                scale = 1.0 / math.sqrt(max(fan_in, 1.0))
                vals = torch.randn(param.shape, generator=gen, dtype=torch.float32) * scale
                param.copy_(vals.to(device=param.device, dtype=param.dtype))
            elif "norm" in name and "weight" in name:
                param.fill_(1.0)
            else:
                param.zero_()


class BaseCRLMModel(nn.Module):
    """Common interface for all 7 CRLM V2.7 MIL/MLP architectures."""

    model_name: str = "BaseCRLMModel"
    uses_attention_entropy: bool = False
    supports_exact_linear_gene_attr: bool = True

    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.in_dim = int(in_dim)

    def forward_packed(
        self,
        x_all: torch.Tensor,
        bag_slices: Sequence[Tuple[int, int]],
    ) -> MILForwardOutput:
        raise NotImplementedError

    def forward_single_bag(self, x_bag: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward a single `(n_cells, in_dim)` bag returning `(logit_scalar, attn, cell_contrib)`."""
        out = self.forward_packed(x_bag, [(0, int(x_bag.shape[0]))])
        return out.logits[0], out.attention_weights[0], out.cell_contributions[0]

    def predict_single_bag_eval(
        self,
        x_bag: np.ndarray | torch.Tensor,
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        """Strict eval-mode FP32 inference (`model.eval()` + `torch.inference_mode()` + `allow_tf32=False`)."""
        configure_deterministic_fp32()
        enforce_eval_inference_mode(self, freeze_params=False)
        assert not self.training, f"{self.model_name} MUST be in eval() mode during inference!"
        device = next(self.parameters()).device
        if isinstance(x_bag, np.ndarray):
            arr = np.array(x_bag, dtype=np.float32, copy=not (x_bag.dtype == np.float32 and x_bag.flags.c_contiguous and x_bag.flags.writeable))
            x_t = torch.from_numpy(arr).to(device=device, dtype=torch.float32)
        else:
            x_t = x_bag.to(device=device, dtype=torch.float32)
        with torch.inference_mode():
            logit, attn, contrib = self.forward_single_bag(x_t)
        return (
            float(logit.detach().cpu().item()),
            attn.detach().cpu().numpy().astype(np.float32),
            contrib.detach().cpu().numpy().astype(np.float32),
        )

    def get_linear_attribution_params(self) -> Tuple[np.ndarray, np.ndarray, float]:
        """Return `(W_proj [d_proj, in_dim], beta [d_proj], beta_0)` for exact PCA/CPCA gene attribution."""
        raise NotImplementedError

    def get_intercept_beta0(self) -> float:
        """Return scalar classifier intercept `beta_0` so cell attribution conservation holds for ALL representations."""
        _, _, beta0 = self.get_linear_attribution_params()
        return float(beta0)

    def l2_penalty(self) -> torch.Tensor:
        """Explicit sum of squared trainable parameters `||theta||_2^2`."""
        total: Optional[torch.Tensor] = None
        for p in self.parameters():
            if p.requires_grad:
                sq = torch.sum(p * p)
                total = sq if total is None else (total + sq)
        assert total is not None
        return total

    def count_trainable_parameters(self) -> int:
        return int(sum(p.numel() for p in self.parameters() if p.requires_grad))


class MeanPoolLinear(BaseCRLMModel):
    """Mean-pooling over cells with linear classifier head (`s_b = beta_0 + beta^T mean_c(x_c)`)."""

    model_name = "MeanPool-Linear"
    uses_attention_entropy = False
    supports_exact_linear_gene_attr = True

    def __init__(self, in_dim: int, **_: object) -> None:
        super().__init__(in_dim=in_dim)
        self.head = nn.Linear(self.in_dim, 1, bias=True)

    def forward_packed(
        self,
        x_all: torch.Tensor,
        bag_slices: Sequence[Tuple[int, int]],
    ) -> MILForwardOutput:
        # Compute per-cell linear scores in ONE matmul: (N, d) @ (d, 1) -> (N,)
        w = self.head.weight.squeeze(0)  # (d,)
        b0 = self.head.bias.squeeze(0)  # ()
        cell_raw_scores = x_all @ w  # (N,)

        logits_list: List[torch.Tensor] = []
        attn_list: List[torch.Tensor] = []
        contrib_list: List[torch.Tensor] = []
        ent_list: List[torch.Tensor] = []

        for s, e in bag_slices:
            n_b = e - s
            if n_b <= 0:
                raise ValueError("Empty bag encountered in MeanPoolLinear.forward_packed")
            inv_n = 1.0 / float(n_b)
            a_b = x_all.new_full((n_b,), inv_n)
            phi_b = a_b * cell_raw_scores[s:e]
            logit_b = b0 + torch.sum(phi_b)
            logits_list.append(logit_b)
            attn_list.append(a_b)
            contrib_list.append(phi_b)
            ent_list.append(x_all.new_zeros(()))

        return MILForwardOutput(
            logits=torch.stack(logits_list, dim=0),
            attention_weights=attn_list,
            cell_contributions=contrib_list,
            entropy_penalties=torch.stack(ent_list, dim=0),
        )

    def get_linear_attribution_params(self) -> Tuple[np.ndarray, np.ndarray, float]:
        w_proj = np.eye(self.in_dim, dtype=np.float64)
        beta = self.head.weight.detach().cpu().numpy().astype(np.float64).reshape(-1)
        beta0 = float(self.head.bias.detach().cpu().item())
        return w_proj, beta, beta0


class PairedMLP(BaseCRLMModel):
    """Mean-pooled 2-layer MLP baseline trained with tumor classification + patient pairing loss."""

    model_name = "PairedMLP"
    uses_attention_entropy = False
    supports_exact_linear_gene_attr = False

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = DEFAULT_ATTN_DIM,
        dropout: float = DEFAULT_DROPOUT,
        **_: object,
    ) -> None:
        super().__init__(in_dim=in_dim)
        self.hidden_dim = int(hidden_dim)
        self.fc1 = nn.Linear(self.in_dim, self.hidden_dim)
        self.dropout = nn.Dropout(p=float(dropout))
        self.fc2 = nn.Linear(self.hidden_dim, 1)

    def forward_packed(
        self,
        x_all: torch.Tensor,
        bag_slices: Sequence[Tuple[int, int]],
        *,
        dropout_mask: Optional[torch.Tensor] = None,
    ) -> MILForwardOutput:
        means = torch.stack([torch.mean(x_all[s:e], dim=0) for s, e in bag_slices], dim=0)  # (B, d)
        h_pre = self.fc1(means)
        h_act = F.relu(h_pre)
        h_drop = (h_act * dropout_mask) if dropout_mask is not None else self.dropout(h_act)
        logits = self.fc2(h_drop).squeeze(-1)  # (B,)

        attn_list: List[torch.Tensor] = []
        contrib_list: List[torch.Tensor] = []
        ent_list: List[torch.Tensor] = []
        w2 = self.fc2.weight.squeeze(0)  # (H,)
        w1 = self.fc1.weight  # (H, d)

        for idx, (s, e) in enumerate(bag_slices):
            n_b = e - s
            a_b = x_all.new_full((n_b,), 1.0 / float(n_b))
            # Exact active-ReLU local linear decomposition including active fc1 bias so sum(phi_b) == s_b - fc2.bias
            active = (h_pre[idx] > 0.0).to(dtype=x_all.dtype)
            w_act = w2 * active
            w_eff = w_act @ w1  # (d,)
            b1_eff = torch.dot(w_act, self.fc1.bias)  # ()
            phi_b = a_b * (x_all[s:e] @ w_eff + b1_eff)
            attn_list.append(a_b)
            contrib_list.append(phi_b)
            ent_list.append(x_all.new_zeros(()))

        return MILForwardOutput(
            logits=logits,
            attention_weights=attn_list,
            cell_contributions=contrib_list,
            entropy_penalties=torch.stack(ent_list, dim=0),
        )

    def get_linear_attribution_params(self) -> Tuple[np.ndarray, np.ndarray, float]:
        # Linearized approximation around zero bias for diagnostics (not exact due to ReLU)
        w1 = self.fc1.weight.detach().cpu().numpy().astype(np.float64)
        w2 = self.fc2.weight.detach().cpu().numpy().astype(np.float64).reshape(-1)
        b0 = float(self.fc2.bias.detach().cpu().item())
        return w1, w2, b0


class _BaseAttentionMIL(BaseCRLMModel):
    """Shared linear-projection + (linear or gated) M=32 attention MIL core with exact additive phi_{b,c}."""

    uses_attention_entropy = True
    supports_exact_linear_gene_attr = True

    def __init__(
        self,
        in_dim: int,
        proj_dim: int = DEFAULT_PROJ_DIM,
        attn_dim: int = DEFAULT_ATTN_DIM,
        dropout: float = DEFAULT_DROPOUT,
        gated: bool = True,
    ) -> None:
        super().__init__(in_dim=in_dim)
        self.proj_dim = int(proj_dim)
        self.attn_dim = int(attn_dim)
        self.gated = bool(gated)

        # Bias-free linear cell projection so bag score s_b = beta_0 + sum_c a_{b,c} (beta^T W_proj x_{b,c})
        self.proj = nn.Linear(self.in_dim, self.proj_dim, bias=False)
        self.attn_v = nn.Linear(self.proj_dim, self.attn_dim, bias=True)
        self.attn_u = nn.Linear(self.proj_dim, self.attn_dim, bias=True) if self.gated else None
        self.attn_dropout = nn.Dropout(p=float(dropout))
        self.attn_w = nn.Linear(self.attn_dim, 1, bias=False)
        self.head = nn.Linear(self.proj_dim, 1, bias=True)

    def forward_packed(
        self,
        x_all: torch.Tensor,
        bag_slices: Sequence[Tuple[int, int]],
        *,
        packed_index: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]] = None,
        dropout_mask: Optional[torch.Tensor] = None,
    ) -> MILForwardOutput:
        # Single vectorized projection + attention scoring over ALL cells in the fold
        u_all = self.proj(x_all)  # (N, d_proj)
        if self.gated and self.attn_u is not None:
            gate = torch.tanh(self.attn_v(u_all)) * torch.sigmoid(self.attn_u(u_all))
        else:
            gate = torch.tanh(self.attn_v(u_all))
        if dropout_mask is not None:
            gate = gate * dropout_mask
        else:
            gate = self.attn_dropout(gate)
        attn_logits_all = self.attn_w(gate).squeeze(-1)  # (N,)

        beta = self.head.weight.squeeze(0)  # (d_proj,)
        beta0 = self.head.bias.squeeze(0)  # ()
        cell_linear_all = u_all @ beta  # (N,)

        # Fast loop-free, atomic-free 1D scatter -> 2D masked softmax path (exact match to per-bag forward!)
        if packed_index is not None:
            flat_idx, valid_mask, log_nb, max_len = packed_index
            n_bags = len(bag_slices)
            total_slots = n_bags * max_len
            logits_2d = x_all.new_full((total_slots,), float("-inf")).scatter(0, flat_idx, attn_logits_all).view(n_bags, max_len)
            lin_2d = x_all.new_zeros((total_slots,)).scatter(0, flat_idx, cell_linear_all).view(n_bags, max_len)

            attn_2d = F.softmax(logits_2d, dim=1)
            phi_2d = attn_2d * lin_2d
            bag_logits = beta0 + torch.sum(phi_2d, dim=1)

            # Exact normalized entropy R_ent(a_b) = 1 + (1/ln(n_b)) sum_{valid c} a_{b,c} ln(max(a_{b,c}, 1e-12))
            clamped = torch.clamp(attn_2d, min=1e-12)
            raw_ent = torch.sum(torch.where(valid_mask, attn_2d * torch.log(clamped), x_all.new_zeros(())), dim=1)
            ent_penalties = torch.where(
                log_nb > 0.0,
                1.0 + raw_ent / torch.where(log_nb > 0.0, log_nb, x_all.new_ones(())),
                x_all.new_zeros(()),
            )

            return MILForwardOutput(
                logits=bag_logits,
                attention_weights=[],
                cell_contributions=[],
                entropy_penalties=ent_penalties,
            )

        logits_list: List[torch.Tensor] = []
        attn_list: List[torch.Tensor] = []
        contrib_list: List[torch.Tensor] = []
        ent_list: List[torch.Tensor] = []

        for s, e in bag_slices:
            n_b = e - s
            if n_b <= 0:
                raise ValueError(f"Empty bag slice ({s}, {e}) in {self.model_name}")
            a_b = F.softmax(attn_logits_all[s:e], dim=0)  # (n_b,)
            # Additive cell contribution phi_{b,c} = a_{b,c} * (beta^T u_{b,c})
            phi_b = a_b * cell_linear_all[s:e]
            logit_b = beta0 + torch.sum(phi_b)
            logits_list.append(logit_b)
            attn_list.append(a_b)
            contrib_list.append(phi_b)
            ent_list.append(compute_normalized_attention_entropy(a_b))

        return MILForwardOutput(
            logits=torch.stack(logits_list, dim=0),
            attention_weights=attn_list,
            cell_contributions=contrib_list,
            entropy_penalties=torch.stack(ent_list, dim=0),
        )

    def get_linear_attribution_params(self) -> Tuple[np.ndarray, np.ndarray, float]:
        w_proj = self.proj.weight.detach().cpu().numpy().astype(np.float64)  # (d_proj, in_dim)
        beta = self.head.weight.detach().cpu().numpy().astype(np.float64).reshape(-1)  # (d_proj,)
        beta0 = float(self.head.bias.detach().cpu().item())
        return w_proj, beta, beta0


class LinearABMIL(_BaseAttentionMIL):
    """Single-branch tanh Attention-MIL (M=32) trained with tumor classification loss."""

    model_name = "Linear-ABMIL"

    def __init__(
        self,
        in_dim: int,
        proj_dim: int = DEFAULT_PROJ_DIM,
        attn_dim: int = DEFAULT_ATTN_DIM,
        dropout: float = DEFAULT_DROPOUT,
    ) -> None:
        super().__init__(in_dim=in_dim, proj_dim=proj_dim, attn_dim=attn_dim, dropout=dropout, gated=False)


class GatedABMIL(_BaseAttentionMIL):
    """Gated tanh*sigmoid Attention-MIL (M=32) trained with tumor classification loss."""

    model_name = "Gated-ABMIL"

    def __init__(
        self,
        in_dim: int,
        proj_dim: int = DEFAULT_PROJ_DIM,
        attn_dim: int = DEFAULT_ATTN_DIM,
        dropout: float = DEFAULT_DROPOUT,
    ) -> None:
        super().__init__(in_dim=in_dim, proj_dim=proj_dim, attn_dim=attn_dim, dropout=dropout, gated=True)


class PairedABMIL(_BaseAttentionMIL):
    """Gated Attention-MIL (M=32) trained with classification + patient pairing loss (NO background terms)."""

    model_name = "Paired-ABMIL"

    def __init__(
        self,
        in_dim: int,
        proj_dim: int = DEFAULT_PROJ_DIM,
        attn_dim: int = DEFAULT_ATTN_DIM,
        dropout: float = DEFAULT_DROPOUT,
    ) -> None:
        super().__init__(in_dim=in_dim, proj_dim=proj_dim, attn_dim=attn_dim, dropout=dropout, gated=True)


class PairedBgMIL(_BaseAttentionMIL):
    """Patient-paired organ-background-constrained Gated Attention-MIL (M=32)."""

    model_name = "PairedBgMIL"

    def __init__(
        self,
        in_dim: int,
        proj_dim: int = DEFAULT_PROJ_DIM,
        attn_dim: int = DEFAULT_ATTN_DIM,
        dropout: float = DEFAULT_DROPOUT,
    ) -> None:
        super().__init__(in_dim=in_dim, proj_dim=proj_dim, attn_dim=attn_dim, dropout=dropout, gated=True)


class PairedBgMILPanImmune(_BaseAttentionMIL):
    """Pan-Immune variant of PairedBgMIL pooling all 3 lineages (M=32 gated attention)."""

    model_name = "PairedBgMIL-PanImmune"

    def __init__(
        self,
        in_dim: int,
        proj_dim: int = DEFAULT_PROJ_DIM,
        attn_dim: int = DEFAULT_ATTN_DIM,
        dropout: float = DEFAULT_DROPOUT,
    ) -> None:
        super().__init__(in_dim=in_dim, proj_dim=proj_dim, attn_dim=attn_dim, dropout=dropout, gated=True)


_MODEL_REGISTRY: Dict[str, type[BaseCRLMModel]] = {
    "MeanPool-Linear": MeanPoolLinear,
    "Linear-ABMIL": LinearABMIL,
    "Gated-ABMIL": GatedABMIL,
    "PairedMLP": PairedMLP,
    "Paired-ABMIL": PairedABMIL,
    "PairedBgMIL": PairedBgMIL,
    "PairedBgMIL-PanImmune": PairedBgMILPanImmune,
}


def build_mil_model(
    model_name: str,
    *,
    in_dim: int,
    proj_dim: int = DEFAULT_PROJ_DIM,
    attn_dim: int = DEFAULT_ATTN_DIM,
    dropout: float = DEFAULT_DROPOUT,
    seed_tokens: Sequence[object] = ("default",),
    device: str = "cpu",
) -> BaseCRLMModel:
    """Instantiate and deterministically initialize any of the 7 canonical CRLM V2.7 models."""
    if model_name not in _MODEL_REGISTRY:
        raise ValueError(f"Unknown model_name={model_name!r}; expected one of {list(_MODEL_REGISTRY.keys())}")
    cls = _MODEL_REGISTRY[model_name]
    # Isolate default PyTorch init from global RNG
    with torch.random.fork_rng(devices=[]):
        if cls is MeanPoolLinear:
            model = cls(in_dim=in_dim)
        elif cls is PairedMLP:
            model = cls(in_dim=in_dim, hidden_dim=attn_dim, dropout=dropout)
        else:
            model = cls(in_dim=in_dim, proj_dim=proj_dim, attn_dim=attn_dim, dropout=dropout)
    model = model.to(dtype=torch.float32, device=device)
    _init_module_deterministic(model, seed_tokens=(model_name, in_dim, *seed_tokens))
    return model

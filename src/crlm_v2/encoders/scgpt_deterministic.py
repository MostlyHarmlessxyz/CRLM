"""Self-contained deterministic scGPT whole-human encoder with per-cell PCG64 binning.

Implements V2.7 Master Specification §1.3 items 2 & 5, Part 04 §3.1, and Tests 6 & 9:
- Self-contained PyTorch Transformer matching the official Bowang Lab `scGPT_human`
  (`whole-human`) checkpoint (`best_model.pt`, 163/163 tensors) with `strict=True`
  (ZERO missing/unexpected keys, ZERO `flash-attn` dependency; runs identically on CPU
  and Intel Arc A750 XPU `torch 2.15.0+xpu` within FP32 `max_abs_diff < 1e-5`).
- Enforces `model.eval()`, `model.requires_grad_(False)`, `torch.inference_mode()`,
  `float32`, and `allow_tf32=False` on EVERY forward pass.
- Replaces upstream global `np.random.rand()` in `_digitize()` with per-cell
  `make_numpy_rng("digitize_v1", cohort_id, library_uid, barcode, train_axis_k_sha)`
  (nbins=51, nonzero measured vocab genes only) and `>1199` truncation with
  `make_numpy_rng("trunc_v1", cohort_id, library_uid, barcode, train_axis_k_sha)`
  before prepending `<cls>` (`max_seq_len=1200`), `<cls>` pooling + L2 normalization.
- Enforces vocab coverage gate: `>= 8,000` measured vocab genes AND `>= 0.80` of
  fold effective vocab (`G_tr(T_k) cap vocab`).
- Computes the canonical 12-tuple SHA-256 cell cache identity.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

from crlm_v2.encoders.fold_pca import BagExpressionInput, normalize_bag_on_gene_axis
from crlm_v2.infra.determinism import (
    configure_deterministic_fp32,
    derive_seed64,
    enforce_eval_inference_mode,
    make_numpy_rng,
    make_torch_rng,
)
from crlm_v2.infra.firewall import guarded_open, validate_path_access


SCGPT_N_BINS: int = 51
SCGPT_MAX_GENE_TOKENS: int = 1199
SCGPT_MAX_SEQ_LEN: int = 1200  # 1 (<cls>) + 1199 gene tokens
SCGPT_MIN_VOCAB_GENES: int = 8000
SCGPT_MIN_VOCAB_FRACTION: float = 0.80
SCGPT_BACKEND_PRECISION_ID: str = "fp32_allow_tf32_false"

ABSTAIN_SCGPT_VOCAB_COVERAGE = "ABSTAIN_SCGPT_VOCAB_COVERAGE"


def _sha256_file_guarded(
    path: Path,
    *,
    stage: str = "M4_TIER0_TIER1",
    repo_root: Optional[Path] = None,
) -> str:
    h = hashlib.sha256()
    with guarded_open(path, "rb", stage=stage, repo_root=repo_root, compute_sha256=True) as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class _GeneEncoder(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, padding_idx: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx)
        self.enc_norm = nn.LayerNorm(embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.enc_norm(self.embedding(x))


class _ContinuousValueEncoder(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.2, max_value: float = 512.0) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.linear1 = nn.Linear(1, d_model)
        self.activation = nn.ReLU()
        self.linear2 = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.max_value = float(max_value)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(-1)
        x = torch.clamp(x, max=self.max_value)
        x = self.activation(self.linear1(x))
        x = self.linear2(x)
        x = self.norm(x)
        return self.dropout(x)


class _ScGPTMultiheadSelfAttention(nn.Module):
    """Exact pure-PyTorch multi-head self-attention with Wqkv / out_proj matching best_model.pt."""

    def __init__(self, d_model: int, nhead: int, dropout: float = 0.2) -> None:
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead})")
        self.d_model = int(d_model)
        self.nhead = int(nhead)
        self.head_dim = self.d_model // self.nhead
        self.dropout_p = float(dropout)
        self.Wqkv = nn.Linear(self.d_model, 3 * self.d_model, bias=True)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=True)

    def forward(
        self,
        x: torch.Tensor,
        src_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seq_len, emb_dim = x.shape
        qkv = self.Wqkv(x).view(bsz, seq_len, 3, self.nhead, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, L, D)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn_mask: Optional[torch.Tensor] = None
        if src_key_padding_mask is not None and bool(src_key_padding_mask.any().item()):
            # PyTorch convention: src_key_padding_mask True == pad position to mask out
            attn_mask = torch.zeros((bsz, 1, 1, seq_len), dtype=x.dtype, device=x.device)
            attn_mask = attn_mask.masked_fill(src_key_padding_mask.unsqueeze(1).unsqueeze(2), float("-inf"))

        drop_p = self.dropout_p if self.training else 0.0
        ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=drop_p)
        ctx = ctx.transpose(1, 2).contiguous().view(bsz, seq_len, emb_dim)
        return self.out_proj(ctx)

    def forward_cls_only(
        self,
        x: torch.Tensor,
        src_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Exact self-attention output for position 0 (<cls>) only; mathematically identical to forward(x)[:, :1, :]."""
        bsz, seq_len, emb_dim = x.shape
        q_w = self.Wqkv.weight[:emb_dim]
        q_b = self.Wqkv.bias[:emb_dim]
        kv_w = self.Wqkv.weight[emb_dim:]
        kv_b = self.Wqkv.bias[emb_dim:]

        q0 = F.linear(x[:, :1, :], q_w, q_b).view(bsz, 1, self.nhead, self.head_dim).transpose(1, 2)
        kv = F.linear(x, kv_w, kv_b).view(bsz, seq_len, 2, self.nhead, self.head_dim)
        k, v = kv.unbind(dim=2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn_mask: Optional[torch.Tensor] = None
        if src_key_padding_mask is not None and bool(src_key_padding_mask.any().item()):
            attn_mask = torch.zeros((bsz, 1, 1, seq_len), dtype=x.dtype, device=x.device)
            attn_mask = attn_mask.masked_fill(src_key_padding_mask.unsqueeze(1).unsqueeze(2), float("-inf"))

        drop_p = self.dropout_p if self.training else 0.0
        ctx = F.scaled_dot_product_attention(q0, k, v, attn_mask=attn_mask, dropout_p=drop_p)
        ctx = ctx.transpose(1, 2).contiguous().view(bsz, 1, emb_dim)
        return self.out_proj(ctx)


class _ScGPTTransformerEncoderLayer(nn.Module):
    """Exact post-norm ReLU Transformer layer matching scGPT FlashTransformerEncoderLayer keys."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        d_hid: int,
        dropout: float = 0.2,
        layer_norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.self_attn = _ScGPTMultiheadSelfAttention(d_model=d_model, nhead=nhead, dropout=dropout)
        self.linear1 = nn.Linear(d_model, d_hid)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_hid, d_model)
        self.norm1 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.norm2 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(
        self,
        src: torch.Tensor,
        src_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        attn_out = self.self_attn(src, src_key_padding_mask=src_key_padding_mask)
        src = self.norm1(src + self.dropout1(attn_out))
        ff_out = self.linear2(self.dropout(F.relu(self.linear1(src))))
        src = self.norm2(src + self.dropout2(ff_out))
        return src

    def forward_cls_only(
        self,
        src: torch.Tensor,
        src_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        attn_out = self.self_attn.forward_cls_only(src, src_key_padding_mask=src_key_padding_mask)
        cls_tok = self.norm1(src[:, :1, :] + self.dropout1(attn_out))
        ff_out = self.linear2(self.dropout(F.relu(self.linear1(cls_tok))))
        cls_tok = self.norm2(cls_tok + self.dropout2(ff_out))
        return cls_tok


class _ScGPTTransformerEncoder(nn.Module):
    def __init__(
        self,
        d_model: int,
        nhead: int,
        d_hid: int,
        nlayers: int,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [_ScGPTTransformerEncoderLayer(d_model=d_model, nhead=nhead, d_hid=d_hid, dropout=dropout) for _ in range(nlayers)]
        )

    def forward(
        self,
        src: torch.Tensor,
        src_key_padding_mask: Optional[torch.Tensor] = None,
        *,
        cls_only_last: bool = False,
    ) -> torch.Tensor:
        out = src
        if cls_only_last and len(self.layers) > 0:
            for layer in self.layers[:-1]:
                out = layer(out, src_key_padding_mask=src_key_padding_mask)
            return self.layers[-1].forward_cls_only(out, src_key_padding_mask=src_key_padding_mask)
        for layer in self.layers:
            out = layer(out, src_key_padding_mask=src_key_padding_mask)
        return out


class _ExprDecoder(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LeakyReLU(),
            nn.Linear(d_model, d_model),
            nn.LeakyReLU(),
            nn.Linear(d_model, 1),
        )


class _MVCDecoder(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.gene2query = nn.Linear(d_model, d_model)
        self.W = nn.Linear(d_model, d_model, bias=False)


class ScGPTWholeHumanModel(nn.Module):
    """Exact pure-PyTorch scGPT whole-human architecture loading all 163 checkpoint tensors (`strict=True`)."""

    def __init__(
        self,
        *,
        ntoken: int,
        d_model: int = 512,
        nhead: int = 8,
        d_hid: int = 512,
        nlayers: int = 12,
        dropout: float = 0.2,
        pad_token_id: int = 60694,
    ) -> None:
        super().__init__()
        self.ntoken = int(ntoken)
        self.d_model = int(d_model)
        self.nhead = int(nhead)
        self.d_hid = int(d_hid)
        self.nlayers = int(nlayers)
        self.dropout_p = float(dropout)
        self.pad_token_id = int(pad_token_id)

        self.encoder = _GeneEncoder(ntoken, d_model, padding_idx=pad_token_id)
        # Included to strictly match all 163 pretrained whole-human checkpoint parameters
        self.flag_encoder = nn.Embedding(2, d_model)
        self.value_encoder = _ContinuousValueEncoder(d_model, dropout=dropout)
        self.transformer_encoder = _ScGPTTransformerEncoder(
            d_model=d_model,
            nhead=nhead,
            d_hid=d_hid,
            nlayers=nlayers,
            dropout=dropout,
        )
        self.decoder = _ExprDecoder(d_model)
        self.mvc_decoder = _MVCDecoder(d_model)

    def encode_tokens(
        self,
        input_gene_ids: torch.Tensor,
        values: torch.Tensor,
        src_key_padding_mask: Optional[torch.Tensor] = None,
        *,
        cls_only_last: bool = False,
    ) -> torch.Tensor:
        src = self.encoder(input_gene_ids)
        val = self.value_encoder(values)
        total = src + val
        return self.transformer_encoder(
            total,
            src_key_padding_mask=src_key_padding_mask,
            cls_only_last=cls_only_last,
        )

    def forward(
        self,
        input_gene_ids: torch.Tensor,
        values: torch.Tensor,
        src_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return L2-normalized `<cls>` cell embeddings of shape `(batch_size, d_model)` in FP32."""
        out = self.encode_tokens(
            input_gene_ids,
            values,
            src_key_padding_mask=src_key_padding_mask,
            cls_only_last=True,
        )
        cls_emb = out[:, 0, :]
        return F.normalize(cls_emb, p=2, dim=-1, eps=1e-12)


def deterministic_digitize(
    nonzero_values: np.ndarray,
    *,
    cohort_id: str,
    library_uid: str,
    barcode: str,
    train_axis_k_sha: str,
    n_bins: int = SCGPT_N_BINS,
) -> Tuple[np.ndarray, int]:
    """Deterministic per-cell scGPT expression binning using local PCG64 (`digitize_v1`).

    Replaces upstream global `np.random.rand()` in `scgpt.preprocess._digitize` while preserving
    exact tie-breaking distribution across equal quantile edges.
    Returns `(binned_values_int64, digitize_cell_seed64)`.
    """
    x = np.asarray(nonzero_values, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError(f"nonzero_values must be 1D, got shape {x.shape}")
    seed64 = int(derive_seed64("digitize_v1", cohort_id, library_uid, barcode, train_axis_k_sha))
    if x.size == 0:
        return np.zeros(0, dtype=np.int64), seed64

    bins = np.quantile(x, np.linspace(0.0, 1.0, int(n_bins) - 1))
    left_digits = np.digitize(x, bins)
    right_digits = np.digitize(x, bins, right=True)
    rng = make_numpy_rng("digitize_v1", cohort_id, library_uid, barcode, train_axis_k_sha)
    rands = rng.random(x.size)
    digits = np.ceil(rands * (right_digits - left_digits) + left_digits).astype(np.int64)
    digits = np.clip(digits, 1, int(n_bins) - 1)
    return digits, seed64


def deterministic_truncate_genes(
    gene_ids: np.ndarray,
    binned_values: np.ndarray,
    *,
    cohort_id: str,
    library_uid: str,
    barcode: str,
    train_axis_k_sha: str,
    max_gene_tokens: int = SCGPT_MAX_GENE_TOKENS,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Deterministically subsample `> max_gene_tokens` nonzero vocab genes via `trunc_v1`."""
    seed64 = int(derive_seed64("trunc_v1", cohort_id, library_uid, barcode, train_axis_k_sha))
    n = int(gene_ids.size)
    if n <= max_gene_tokens:
        return gene_ids, binned_values, seed64

    rng = make_numpy_rng("trunc_v1", cohort_id, library_uid, barcode, train_axis_k_sha)
    chosen = rng.choice(n, size=int(max_gene_tokens), replace=False)
    # Sort indices to keep canonical gene order independent of sampler ordering
    chosen.sort()
    return gene_ids[chosen], binned_values[chosen], seed64


def compute_scgpt_12tuple_cache_id(
    *,
    ckpt_sha: str,
    vocab_sha: str,
    train_gene_axis_k_sha: str,
    digitize_cell_seed: int,
    truncate_seed: int,
    cell_expr_sha: str,
    n_bins: int = SCGPT_N_BINS,
    max_gene_tokens: int = SCGPT_MAX_GENE_TOKENS,
    backend_precision_id: str = SCGPT_BACKEND_PRECISION_ID,
) -> Tuple[str, Tuple[str, ...]]:
    """Compute exact V2.7 12-tuple SHA-256 cell cache identity (Master Spec §1.3 item 2)."""
    twelve_tuple: Tuple[str, ...] = (
        str(ckpt_sha),
        str(vocab_sha),
        str(train_gene_axis_k_sha),
        "nonzero_only_true",
        f"nbins_{int(n_bins)}",
        "digitize_impl_v1",
        str(int(digitize_cell_seed)),
        f"max_seq_len_{int(max_gene_tokens)}",
        str(int(truncate_seed)),
        "cls_pooling",
        str(backend_precision_id),
        str(cell_expr_sha),
    )
    assert len(twelve_tuple) == 12
    digest = hashlib.sha256("||".join(twelve_tuple).encode("utf-8")).hexdigest()
    return digest, twelve_tuple


def _cell_sparse_expr_sha256(gene_ids: np.ndarray, values: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(np.asarray(gene_ids, dtype=np.int64).tobytes())
    h.update(b"\x00")
    h.update(np.asarray(values, dtype=np.float64).tobytes())
    return h.hexdigest()


@dataclass
class ScGPTBagEncodeResult:
    bag_key: str
    gate_passed: bool
    abstain_reason: Optional[str]
    n_measured_vocab_genes: int
    n_fold_effective_vocab_genes: int
    vocab_cov_fraction: float
    embeddings: Optional[np.ndarray]  # (n_cells, d_model) float32
    cell_cache_keys: Optional[Tuple[str, ...]]
    cell_cache_keys_sha256: Optional[str]
    device_used: str


class ScGPTDeterministicEncoder:
    """Frozen deterministic scGPT cell encoder with vocab coverage gate and 12-tuple identity."""

    def __init__(
        self,
        *,
        model: ScGPTWholeHumanModel,
        vocab: Mapping[str, int],
        args_cfg: Mapping[str, Any],
        ckpt_sha256: str,
        vocab_sha256: str,
        args_sha256: str,
        device: str = "cpu",
        min_vocab_genes: int = SCGPT_MIN_VOCAB_GENES,
        min_vocab_fraction: float = SCGPT_MIN_VOCAB_FRACTION,
        n_bins: int = SCGPT_N_BINS,
        max_gene_tokens: int = SCGPT_MAX_GENE_TOKENS,
        batch_size: int = 32,
    ) -> None:
        configure_deterministic_fp32()
        self.vocab = dict(vocab)
        self.args_cfg = dict(args_cfg)
        self.ckpt_sha256 = str(ckpt_sha256)
        self.vocab_sha256 = str(vocab_sha256)
        self.args_sha256 = str(args_sha256)
        self.device = str(device)
        self.min_vocab_genes = int(min_vocab_genes)
        self.min_vocab_fraction = float(min_vocab_fraction)
        self.n_bins = int(n_bins)
        self.max_gene_tokens = int(max_gene_tokens)
        self.batch_size = int(batch_size)
        self.pad_token = str(self.args_cfg.get("pad_token", "<pad>"))
        self.pad_token_id = int(self.vocab[self.pad_token])
        self.cls_token_id = int(self.vocab["<cls>"])
        self.pad_value = float(self.args_cfg.get("pad_value", -2.0))
        self.emb_dim = int(model.d_model)

        self.model = model.to(device=self.device, dtype=torch.float32)
        enforce_eval_inference_mode(self.model, freeze_params=True)

    @classmethod
    def from_pretrained_dir(
        cls,
        pretrained_dir: Path,
        *,
        device: Optional[str] = None,
        stage: str = "M4_TIER0_TIER1",
        repo_root: Optional[Path] = None,
        min_vocab_genes: int = SCGPT_MIN_VOCAB_GENES,
        min_vocab_fraction: float = SCGPT_MIN_VOCAB_FRACTION,
        batch_size: int = 32,
    ) -> "ScGPTDeterministicEncoder":
        """Load official whole-human scGPT weights with strict=True via firewall-validated reads."""
        pdir = Path(pretrained_dir).resolve()
        args_path = pdir / "args.json"
        vocab_path = pdir / "vocab.json"
        ckpt_path = pdir / "best_model.pt"

        with guarded_open(args_path, "rb", stage=stage, repo_root=repo_root, compute_sha256=True) as fh:
            args_bytes = fh.read()
        args_sha = hashlib.sha256(args_bytes).hexdigest()
        args_cfg = json.loads(args_bytes.decode("utf-8"))

        with guarded_open(vocab_path, "rb", stage=stage, repo_root=repo_root, compute_sha256=True) as fh:
            vocab_bytes = fh.read()
        vocab_sha = hashlib.sha256(vocab_bytes).hexdigest()
        vocab: Dict[str, int] = json.loads(vocab_bytes.decode("utf-8"))

        ckpt_sha = _sha256_file_guarded(ckpt_path, stage=stage, repo_root=repo_root)
        resolved_ckpt = validate_path_access(ckpt_path, stage=stage, mode="rb", repo_root=repo_root, compute_sha256=True)
        state_dict = torch.load(resolved_ckpt, map_location="cpu", weights_only=True)

        pad_token = str(args_cfg.get("pad_token", "<pad>"))
        pad_id = int(vocab[pad_token])
        with torch.random.fork_rng(devices=[]):
            model = ScGPTWholeHumanModel(
                ntoken=len(vocab),
                d_model=int(args_cfg["embsize"]),
                nhead=int(args_cfg["nheads"]),
                d_hid=int(args_cfg["d_hid"]),
                nlayers=int(args_cfg["nlayers"]),
                dropout=float(args_cfg["dropout"]),
                pad_token_id=pad_id,
            )

        incompatible = model.load_state_dict(state_dict, strict=True)
        if incompatible.missing_keys or incompatible.unexpected_keys:  # pragma: no cover - strict=True already raises
            raise RuntimeError(
                f"scGPT strict=True load failed: missing={incompatible.missing_keys}, unexpected={incompatible.unexpected_keys}"
            )

        target_device = device
        if target_device is None:
            if hasattr(torch, "xpu") and torch.xpu.is_available():
                target_device = "xpu:0"
            else:
                target_device = "cpu"

        return cls(
            model=model,
            vocab=vocab,
            args_cfg=args_cfg,
            ckpt_sha256=ckpt_sha,
            vocab_sha256=vocab_sha,
            args_sha256=args_sha,
            device=target_device,
            min_vocab_genes=min_vocab_genes,
            min_vocab_fraction=min_vocab_fraction,
            n_bins=int(args_cfg.get("n_bins", SCGPT_N_BINS)),
            max_gene_tokens=int(args_cfg.get("max_seq_len", SCGPT_MAX_SEQ_LEN)) - 1,
            batch_size=batch_size,
        )

    @classmethod
    def build_synthetic_for_testing(
        cls,
        genes: Sequence[str],
        *,
        d_model: int = 32,
        nhead: int = 4,
        nlayers: int = 2,
        dropout: float = 0.25,
        device: str = "cpu",
        min_vocab_genes: int = 10,
        min_vocab_fraction: float = 0.80,
        max_gene_tokens: int = 63,
        seed_token: str = "synthetic_scgpt_test_v1",
    ) -> "ScGPTDeterministicEncoder":
        """Construct a lightweight deterministic ScGPTWholeHumanModel for fast unit tests."""
        configure_deterministic_fp32()
        vocab: Dict[str, int] = {str(g): i for i, g in enumerate(sorted(set(genes)))}
        pad_id = len(vocab)
        vocab["<pad>"] = pad_id
        vocab["<cls>"] = pad_id + 1
        vocab["<eoc>"] = pad_id + 2
        with torch.random.fork_rng(devices=[]):
            model = ScGPTWholeHumanModel(
                ntoken=len(vocab),
                d_model=d_model,
                nhead=nhead,
                d_hid=d_model,
                nlayers=nlayers,
                dropout=dropout,
                pad_token_id=pad_id,
            ).to(dtype=torch.float32, device="cpu")
        gen = make_torch_rng("cpu", "torch_init", seed_token)
        with torch.no_grad():
            for name, p in model.named_parameters():
                if p.ndim >= 2:
                    p.copy_(torch.randn(p.shape, generator=gen, dtype=torch.float32) * (1.0 / np.sqrt(p.shape[-1])))
                elif "norm" in name and "weight" in name:
                    p.fill_(1.0)
                else:
                    p.zero_()

        vocab_sha = hashlib.sha256(json.dumps(vocab, sort_keys=True).encode("utf-8")).hexdigest()
        h_ckpt = hashlib.sha256()
        for k, v in sorted(model.state_dict().items()):
            h_ckpt.update(k.encode("utf-8"))
            h_ckpt.update(v.detach().cpu().numpy().tobytes())
        ckpt_sha = h_ckpt.hexdigest()
        args_cfg = {
            "pad_token": "<pad>",
            "pad_value": -2.0,
            "embsize": d_model,
            "nheads": nhead,
            "d_hid": d_model,
            "nlayers": nlayers,
            "dropout": dropout,
            "n_bins": SCGPT_N_BINS,
            "max_seq_len": max_gene_tokens + 1,
        }
        args_sha = hashlib.sha256(json.dumps(args_cfg, sort_keys=True).encode("utf-8")).hexdigest()
        return cls(
            model=model,
            vocab=vocab,
            args_cfg=args_cfg,
            ckpt_sha256=ckpt_sha,
            vocab_sha256=vocab_sha,
            args_sha256=args_sha,
            device=device,
            min_vocab_genes=min_vocab_genes,
            min_vocab_fraction=min_vocab_fraction,
            n_bins=SCGPT_N_BINS,
            max_gene_tokens=max_gene_tokens,
            batch_size=32,
        )

    def spec_dict(self) -> Dict[str, Any]:
        return {
            "representation": "scGPT-512" if self.emb_dim == 512 else f"scGPT-{self.emb_dim}",
            "ckpt_sha256": self.ckpt_sha256,
            "vocab_sha256": self.vocab_sha256,
            "args_sha256": self.args_sha256,
            "nonzero_only": True,
            "n_bins": self.n_bins,
            "digitize_impl": "digitize_v1",
            "max_gene_tokens": self.max_gene_tokens,
            "pooling": "cls_l2norm",
            "backend_precision_id": SCGPT_BACKEND_PRECISION_ID,
            "min_vocab_genes": self.min_vocab_genes,
            "min_vocab_fraction": self.min_vocab_fraction,
        }

    def representation_spec_sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.spec_dict(), sort_keys=True).encode("utf-8")).hexdigest()

    def check_vocab_coverage_gate(
        self,
        measured_genes: frozenset[str],
        train_axis_genes: Sequence[str],
        available_lib_genes: Optional[frozenset[str]] = None,
    ) -> Tuple[bool, Optional[str], int, int, float]:
        """Verify scGPT vocab gate: >= min_vocab_genes (8,000) AND >= min_vocab_fraction (0.80)."""
        fold_eff_vocab = [g for g in train_axis_genes if g in self.vocab]
        n_eff = len(fold_eff_vocab)
        present_set = measured_genes if available_lib_genes is None else (measured_genes & available_lib_genes)
        n_meas = sum(1 for g in fold_eff_vocab if g in present_set)
        frac = float(n_meas) / float(n_eff) if n_eff > 0 else 0.0
        if n_meas < self.min_vocab_genes or frac < self.min_vocab_fraction:
            return False, ABSTAIN_SCGPT_VOCAB_COVERAGE, n_meas, n_eff, frac
        return True, None, n_meas, n_eff, frac

    def tokenize_bag(
        self,
        bag: BagExpressionInput,
        *,
        train_axis_genes: Sequence[str],
        train_axis_k_sha: str,
        scale_factor: float = 10000.0,
    ) -> Tuple[list[np.ndarray], list[np.ndarray], list[str], int, int, float, bool, Optional[str]]:
        """Normalize on G_tr(T_k), check vocab gate, and deterministically digitize/truncate all cells."""
        avail_genes = frozenset(str(g) for g in bag.genes)
        gate_ok, abstain_reason, n_meas, n_eff, frac = self.check_vocab_coverage_gate(
            bag.measured_genes, train_axis_genes, available_lib_genes=avail_genes
        )
        if not gate_ok:
            return [], [], [], n_meas, n_eff, frac, False, abstain_reason

        # Normalize strictly on observed genes of G_tr(T_k)
        x_log, obs_axis_genes, _ = normalize_bag_on_gene_axis(
            bag, train_axis_genes, scale_factor=scale_factor
        )
        # Filter columns to those in scGPT vocab (preserving canonical sorted train_axis_genes order)
        vocab_col_indices: list[int] = []
        vocab_token_ids: list[int] = []
        for col_i, g in enumerate(obs_axis_genes):
            tid = self.vocab.get(g)
            if tid is not None:
                vocab_col_indices.append(col_i)
                vocab_token_ids.append(int(tid))

        col_idx_arr = np.asarray(vocab_col_indices, dtype=np.int64)
        token_id_arr = np.asarray(vocab_token_ids, dtype=np.int64)
        x_vocab = x_log[:, col_idx_arr].tocsr()
        x_vocab.eliminate_zeros()
        x_vocab.sort_indices()

        seq_genes_list: list[np.ndarray] = []
        seq_vals_list: list[np.ndarray] = []
        cell_keys: list[str] = []

        indptr = x_vocab.indptr
        indices = x_vocab.indices
        data = x_vocab.data
        cls_id = np.int64(self.cls_token_id)
        pad_v = np.float32(self.pad_value)

        for row_i in range(bag.n_cells):
            start = int(indptr[row_i])
            end = int(indptr[row_i + 1])
            bc = str(bag.barcodes[row_i])

            if end > start:
                nz_cols = indices[start:end]
                nz_vals = data[start:end]
                nz_gids = token_id_arr[nz_cols]
                cell_expr_sha = _cell_sparse_expr_sha256(nz_gids, nz_vals)
                binned, dig_seed = deterministic_digitize(
                    nz_vals,
                    cohort_id=bag.cohort_id,
                    library_uid=bag.library_uid,
                    barcode=bc,
                    train_axis_k_sha=train_axis_k_sha,
                    n_bins=self.n_bins,
                )
                trunc_gids, trunc_bins, trunc_seed = deterministic_truncate_genes(
                    nz_gids,
                    binned,
                    cohort_id=bag.cohort_id,
                    library_uid=bag.library_uid,
                    barcode=bc,
                    train_axis_k_sha=train_axis_k_sha,
                    max_gene_tokens=self.max_gene_tokens,
                )
                seq_g = np.empty(trunc_gids.size + 1, dtype=np.int64)
                seq_v = np.empty(trunc_bins.size + 1, dtype=np.float32)
                seq_g[0] = cls_id
                seq_g[1:] = trunc_gids
                seq_v[0] = pad_v
                seq_v[1:] = trunc_bins.astype(np.float32)
            else:
                cell_expr_sha = _cell_sparse_expr_sha256(np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64))
                dig_seed = int(derive_seed64("digitize_v1", bag.cohort_id, bag.library_uid, bc, train_axis_k_sha))
                trunc_seed = int(derive_seed64("trunc_v1", bag.cohort_id, bag.library_uid, bc, train_axis_k_sha))
                seq_g = np.asarray([cls_id], dtype=np.int64)
                seq_v = np.asarray([pad_v], dtype=np.float32)

            cache_key, _ = compute_scgpt_12tuple_cache_id(
                ckpt_sha=self.ckpt_sha256,
                vocab_sha=self.vocab_sha256,
                train_gene_axis_k_sha=train_axis_k_sha,
                digitize_cell_seed=dig_seed,
                truncate_seed=trunc_seed,
                cell_expr_sha=cell_expr_sha,
                n_bins=self.n_bins,
                max_gene_tokens=self.max_gene_tokens,
                backend_precision_id=SCGPT_BACKEND_PRECISION_ID,
            )
            seq_genes_list.append(seq_g)
            seq_vals_list.append(seq_v)
            cell_keys.append(cache_key)

        return seq_genes_list, seq_vals_list, cell_keys, n_meas, n_eff, frac, True, None

    def encode_sequences(
        self,
        seq_genes_list: Sequence[np.ndarray],
        seq_vals_list: Sequence[np.ndarray],
        *,
        batch_size: Optional[int] = None,
        sort_by_length: bool = True,
    ) -> np.ndarray:
        """Encode tokenized sequences in strict FP32 eval + inference_mode with zero Dropout randomness."""
        n_cells = len(seq_genes_list)
        if n_cells == 0:
            return np.zeros((0, self.emb_dim), dtype=np.float32)

        configure_deterministic_fp32()
        enforce_eval_inference_mode(self.model, freeze_params=True)
        assert not self.model.training, "scGPT model MUST be in eval() mode during encoding!"
        assert all(not p.requires_grad for p in self.model.parameters()), "scGPT parameters MUST be frozen!"

        bs = int(batch_size or self.batch_size)
        dev = torch.device(self.device)
        is_cpu = dev.type == "cpu"
        is_xpu = dev.type == "xpu"
        out_embs = np.empty((n_cells, self.emb_dim), dtype=np.float32)

        # On CPU, MKL/oneDNN SGEMM row-tiling varies slightly (~2e-7) with batch size & batch row index.
        # Encoding per-cell with exact sequence length on CPU guarantees LITERAL 0.0 bitwise invariance
        # across arbitrary cell permutations, batch_size settings, and sort_by_length choices!
        if is_cpu:
            with torch.inference_mode():
                for idx in range(n_cells):
                    g_arr = np.asarray(seq_genes_list[idx], dtype=np.int64)
                    v_arr = np.asarray(seq_vals_list[idx], dtype=np.float32)
                    g_t = torch.from_numpy(np.ascontiguousarray(g_arr)).unsqueeze(0)
                    v_t = torch.from_numpy(np.ascontiguousarray(v_arr)).unsqueeze(0)
                    pad_mask = g_t.eq(self.pad_token_id)
                    emb = self.model(g_t, v_t, src_key_padding_mask=pad_mask)
                    out_embs[idx] = emb[0].detach().to(device="cpu", dtype=torch.float32).numpy()
            return out_embs

        # On GPU (CUDA / XPU), ALWAYS sort cells by a canonical content key `(len, gene_bytes, val_bytes)`
        # so arbitrary input cell permutations produce the EXACT SAME batches -> 0.0 permutation diff
        # regardless of `sort_by_length` (output is scattered back to original `batch_idx` order)!
        if n_cells > 1:
            order = np.asarray(
                sorted(
                    range(n_cells),
                    key=lambda i: (
                        int(seq_genes_list[i].size),
                        np.asarray(seq_genes_list[i], dtype=np.int64).tobytes(),
                        np.asarray(seq_vals_list[i], dtype=np.float32).tobytes(),
                    ),
                ),
                dtype=np.int64,
            )
        else:
            order = np.arange(n_cells, dtype=np.int64)

        max_allowed_l = self.max_gene_tokens + 1
        # Fixed shape buckets prevent GPU kernel-cache explosion & eliminate cross-cell padding jitter
        len_buckets = tuple(b for b in (256, 512, 768, 1024, max_allowed_l) if b <= max_allowed_l)
        if not len_buckets or len_buckets[-1] != max_allowed_l:
            len_buckets = (*len_buckets, max_allowed_l)

        def _bucket_len(raw_l: int) -> int:
            for bl in len_buckets:
                if raw_l <= bl:
                    return bl
            return raw_l

        with torch.inference_mode():
            for start in range(0, n_cells, bs):
                batch_idx = order[start : start + bs]
                b_len = int(batch_idx.size)
                raw_max_l = max(int(seq_genes_list[int(i)].size) for i in batch_idx)
                pad_l = _bucket_len(raw_max_l)
                pad_b = bs if b_len < bs else b_len

                g_pad = np.full((pad_b, pad_l), self.pad_token_id, dtype=np.int64)
                v_pad = np.full((pad_b, pad_l), self.pad_value, dtype=np.float32)
                # Ensure dummy padded batch rows (if any) have valid <cls> at pos 0 so softmax never sees all -inf
                if pad_b > b_len:
                    g_pad[b_len:, 0] = self.cls_token_id
                for local_i, orig_i in enumerate(batch_idx):
                    g_arr = seq_genes_list[int(orig_i)]
                    v_arr = seq_vals_list[int(orig_i)]
                    L = int(g_arr.size)
                    g_pad[local_i, :L] = g_arr
                    v_pad[local_i, :L] = v_arr

                g_t = torch.from_numpy(g_pad).to(device=dev, dtype=torch.long)
                v_t = torch.from_numpy(v_pad).to(device=dev, dtype=torch.float32)
                pad_mask = g_t.eq(self.pad_token_id)

                emb = self.model(g_t, v_t, src_key_padding_mask=pad_mask)
                emb_np = emb[:b_len].detach().to(device="cpu", dtype=torch.float32).numpy()
                out_embs[batch_idx] = emb_np
                del g_t, v_t, pad_mask, emb

        if is_xpu and hasattr(torch, "xpu"):
            torch.xpu.synchronize()
            torch.xpu.empty_cache()
        return out_embs

    def encode_bag(
        self,
        bag: BagExpressionInput,
        *,
        train_axis_genes: Sequence[str],
        train_axis_k_sha: str,
        scale_factor: float = 10000.0,
        batch_size: Optional[int] = None,
        sort_by_length: bool = True,
    ) -> ScGPTBagEncodeResult:
        """Apply vocab coverage gate, deterministic binning/truncation, and FP32 eval forward for one bag."""
        (
            seq_g,
            seq_v,
            cell_keys,
            n_meas,
            n_eff,
            frac,
            gate_ok,
            abstain_reason,
        ) = self.tokenize_bag(
            bag,
            train_axis_genes=train_axis_genes,
            train_axis_k_sha=train_axis_k_sha,
            scale_factor=scale_factor,
        )
        if not gate_ok:
            return ScGPTBagEncodeResult(
                bag_key=bag.bag_key,
                gate_passed=False,
                abstain_reason=abstain_reason,
                n_measured_vocab_genes=n_meas,
                n_fold_effective_vocab_genes=n_eff,
                vocab_cov_fraction=frac,
                embeddings=None,
                cell_cache_keys=None,
                cell_cache_keys_sha256=None,
                device_used=self.device,
            )

        embs = self.encode_sequences(seq_g, seq_v, batch_size=batch_size, sort_by_length=sort_by_length)
        keys_sha = hashlib.sha256("\n".join(cell_keys).encode("utf-8")).hexdigest()
        return ScGPTBagEncodeResult(
            bag_key=bag.bag_key,
            gate_passed=True,
            abstain_reason=None,
            n_measured_vocab_genes=n_meas,
            n_fold_effective_vocab_genes=n_eff,
            vocab_cov_fraction=frac,
            embeddings=embs,
            cell_cache_keys=tuple(cell_keys),
            cell_cache_keys_sha256=keys_sha,
            device_used=self.device,
        )

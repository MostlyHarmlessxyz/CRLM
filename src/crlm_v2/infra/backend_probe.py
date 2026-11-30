"""CPU vs Intel Arc A750 (XPU) FP32 deterministic inference & hardware parity micro-benchmark.

Enforces Part 01 §2.3 & Master Specification §1.3 contract:
- model.eval()
- model.requires_grad_(False)
- with torch.inference_mode():
- float32 with allow_tf32 = False
- Cross-backend tolerance: max_abs_diff < 1e-5
- Wraps model construction inside torch.random.fork_rng(devices=[]) so probe does NOT mutate global Torch RNG.
- Includes CPU repeat_max_abs_diff == 0.0 inside parity_pass and overall_pass.
"""

from __future__ import annotations

import datetime as dt
import json
import platform
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn

from crlm_v2.infra.determinism import (
    configure_deterministic_fp32,
    enforce_eval_inference_mode,
    make_numpy_rng,
    make_torch_rng,
)

FP32_PARITY_TOLERANCE: float = 1e-5


class _ParityProbeGatedMIL(nn.Module):
    """Representative FP32 Gated-ABMIL + Dropout block matching CRLM V2 encoder/MIL ops."""

    def __init__(self, in_dim: int = 128, hidden_dim: int = 64, attn_dim: int = 32) -> None:
        super().__init__()
        self.proj = nn.Linear(in_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(p=0.35)
        self.attn_v = nn.Linear(hidden_dim, attn_dim)
        self.attn_u = nn.Linear(hidden_dim, attn_dim)
        self.attn_w = nn.Linear(attn_dim, 1)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.dropout(self.act(self.norm(self.proj(x))))
        gate = torch.tanh(self.attn_v(h)) * torch.sigmoid(self.attn_u(h))
        logits = self.attn_w(gate).squeeze(-1)
        attn = torch.softmax(logits, dim=-1)
        pooled = torch.einsum("bn,bnd->bd", attn, h)
        out = self.head(pooled).squeeze(-1)
        return out, attn


def _init_deterministic_model(in_dim: int = 128) -> _ParityProbeGatedMIL:
    # Isolate default Linear initialization inside fork_rng so global Torch CPU RNG state is never mutated
    with torch.random.fork_rng(devices=[]):
        model = _ParityProbeGatedMIL(in_dim=in_dim).to(dtype=torch.float32, device="cpu")
    gen = make_torch_rng("cpu", "backend_probe_weights_v1")
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.ndim >= 2:
                vals = torch.randn(param.shape, generator=gen, dtype=torch.float32) * (
                    1.0 / np.sqrt(param.shape[-1])
                )
                param.copy_(vals)
            elif "norm.weight" in name:
                param.fill_(1.0)
            else:
                param.zero_()
    return model


def _timed_eval_forward(
    model: nn.Module,
    x: torch.Tensor,
    *,
    device: str,
    warmup: int = 3,
    repeats: int = 10,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    def _sync() -> None:
        if device.startswith("xpu") and hasattr(torch, "xpu"):
            torch.xpu.synchronize()
        elif device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()

    enforce_eval_inference_mode(model, freeze_params=True)
    with torch.inference_mode():
        for _ in range(warmup):
            _ = model(x)
        _sync()

        t0 = time.perf_counter()
        out = None
        attn = None
        for _ in range(repeats):
            out, attn = model(x)
        _sync()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / repeats

    assert out is not None and attn is not None
    return out.detach().cpu(), attn.detach().cpu(), elapsed_ms


def run_backend_probe(
    output_path: Optional[Path] = None,
    *,
    batch_bags: int = 16,
    cells_per_bag: int = 256,
    in_dim: int = 128,
) -> Dict[str, Any]:
    """Run CPU vs XPU (Intel Arc A750) FP32 parity and eval-mode determinism probe."""
    fp32_cfg = configure_deterministic_fp32()

    rng = make_numpy_rng("backend_probe_inputs_v1")
    x_np = rng.standard_normal(size=(batch_bags, cells_per_bag, in_dim)).astype(np.float32)
    x_cpu = torch.from_numpy(x_np)

    model_cpu = _init_deterministic_model(in_dim=in_dim)
    enforce_eval_inference_mode(model_cpu, freeze_params=True)
    assert not model_cpu.training, "model.eval() failed"
    assert all(not p.requires_grad for p in model_cpu.parameters()), "requires_grad_(False) failed"

    out_cpu_1, attn_cpu_1, cpu_ms = _timed_eval_forward(model_cpu, x_cpu, device="cpu")
    out_cpu_2, attn_cpu_2, _ = _timed_eval_forward(model_cpu, x_cpu, device="cpu")
    cpu_repeat_max_abs_diff = float(
        max(
            torch.max(torch.abs(out_cpu_1 - out_cpu_2)).item(),
            torch.max(torch.abs(attn_cpu_1 - attn_cpu_2)).item(),
        )
    )
    cpu_exact = cpu_repeat_max_abs_diff == 0.0

    xpu_compiled = hasattr(torch, "xpu")
    xpu_available = bool(xpu_compiled and torch.xpu.is_available())

    report: Dict[str, Any] = {
        "schema_version": "2.7.0",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "host": {
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "cpu_threads": torch.get_num_threads(),
        },
        "inference_contract": {
            "model_eval": True,
            "requires_grad_false": True,
            "torch_inference_mode": True,
            "dropout_in_probe_module": True,
            "global_torch_rng_isolated_via_fork_rng": True,
            "fp32_config": fp32_cfg,
            "cross_backend_tolerance": FP32_PARITY_TOLERANCE,
        },
        "probe_shape": {
            "batch_bags": batch_bags,
            "cells_per_bag": cells_per_bag,
            "in_dim": in_dim,
        },
        "cpu": {
            "device": "cpu",
            "mean_forward_ms": round(cpu_ms, 4),
            "repeat_max_abs_diff": cpu_repeat_max_abs_diff,
            "eval_dropout_disabled_exact": cpu_exact,
            "output_checksum_l2": float(torch.linalg.vector_norm(out_cpu_1).item()),
        },
        "xpu": {
            "torch_has_xpu": xpu_compiled,
            "available": xpu_available,
            "device_count": int(torch.xpu.device_count()) if xpu_available else 0,
            "device_name": None,
            "total_memory_mib": None,
            "mean_forward_ms": None,
            "repeat_max_abs_diff": None,
            "cpu_vs_xpu_logits_max_abs_diff": None,
            "cpu_vs_xpu_attn_max_abs_diff": None,
            "cpu_vs_xpu_max_abs_diff": None,
            "parity_pass": None,
            "speedup_vs_cpu": None,
            "error": None,
        },
        "overall_pass": cpu_exact,
        "recommended_primary_backend": "cpu",
    }

    if xpu_available:
        try:
            dev_idx = 0
            props = torch.xpu.get_device_properties(dev_idx)
            report["xpu"]["device_name"] = getattr(props, "name", torch.xpu.get_device_name(dev_idx))
            report["xpu"]["total_memory_mib"] = round(
                getattr(props, "total_memory", 0) / (1024 * 1024), 2
            )

            model_xpu = _init_deterministic_model(in_dim=in_dim).to(device="xpu:0", dtype=torch.float32)
            enforce_eval_inference_mode(model_xpu, freeze_params=True)
            x_xpu = x_cpu.to(device="xpu:0", dtype=torch.float32)

            out_xpu_1, attn_xpu_1, xpu_ms = _timed_eval_forward(model_xpu, x_xpu, device="xpu:0")
            out_xpu_2, attn_xpu_2, _ = _timed_eval_forward(model_xpu, x_xpu, device="xpu:0")

            xpu_repeat_diff = float(
                max(
                    torch.max(torch.abs(out_xpu_1 - out_xpu_2)).item(),
                    torch.max(torch.abs(attn_xpu_1 - attn_xpu_2)).item(),
                )
            )
            logits_diff = float(torch.max(torch.abs(out_cpu_1 - out_xpu_1)).item())
            attn_diff = float(torch.max(torch.abs(attn_cpu_1 - attn_xpu_1)).item())
            overall_diff = max(logits_diff, attn_diff)
            parity_ok = cpu_exact and (overall_diff < FP32_PARITY_TOLERANCE) and (xpu_repeat_diff == 0.0)

            report["xpu"].update(
                {
                    "mean_forward_ms": round(xpu_ms, 4),
                    "repeat_max_abs_diff": xpu_repeat_diff,
                    "eval_dropout_disabled_exact": xpu_repeat_diff == 0.0,
                    "cpu_vs_xpu_logits_max_abs_diff": logits_diff,
                    "cpu_vs_xpu_attn_max_abs_diff": attn_diff,
                    "cpu_vs_xpu_max_abs_diff": overall_diff,
                    "parity_pass": parity_ok,
                    "speedup_vs_cpu": round(cpu_ms / xpu_ms, 3) if xpu_ms > 0 else None,
                }
            )
            report["overall_pass"] = parity_ok
            if parity_ok:
                report["recommended_primary_backend"] = "xpu:0"
        except Exception as exc:
            report["xpu"]["error"] = f"{type(exc).__name__}: {exc}"
            report["xpu"]["parity_pass"] = False
            report["overall_pass"] = False

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, sort_keys=True)
            fh.write("\n")

    return report

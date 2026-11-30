#!/usr/bin/env python3
"""Remote Colab GPU (`G4` RTX PRO 6000 Blackwell) worker for M4 Tier-2 neural/MIL baselines & FP32 parity proof.

Implements V2.7 Master Specification §1.3 item 6, Part 04 §4, and Cloud Anti-Leakage & Determinism Protocol:
1. Mandatory non-TF32 FP32 lock on EVERY execution:
     torch.backends.cuda.matmul.allow_tf32 = False
     torch.backends.cudnn.allow_tf32 = False
     torch.set_float32_matmul_precision("highest")
2. Strict cloud file boundary:
   - Verifies ZERO `data/raw/vault_external/` or `.git/` BEFORE creating any output directory or reading any file.
   - Confines ALL Colab worker paths under `/content/crlm_v2` by default (`--allow-local-test-paths` is strictly
     an explicit opt-in for local CPU unit tests).
3. Strict LOCO cold-cache target-cohort isolation:
   - Loads ONLY `train_donors` libraries and warms ONLY `train_donors` PanImmune scGPT slices BEFORE `fit(T)`.
   - Loads/warms `test_donors` libraries ONLY post-fit during evaluation so unreadable held-out cohorts never block `fit(T)`.
4. Strict scMILD two-table routing & subpopulation attribution stability:
   - `AENB-scMILD`: Table T1 (`Dev245_5Fold` integer counts) ONLY!
   - `Continuous-scMILD-Adapter`: Table T2 (`JointDev_5Fold` continuous track) ONLY!
   - Records frozen Kleene subpopulation attribution stability alongside top-20% cell Jaccard & Spearman rho.
5. Exports actual-operator PCA gene attributions (`gpu_gene_attributions.parquet`) for stepwise MILs & PanImmune.
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import hashlib
import json
import os
import resource
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import psutil
import scipy.sparse as sp
import torch

from crlm_v2.cli.predict_cli import compute_paired_mlp_pca_gene_attribution
from crlm_v2.encoders.fold_pca import (
    BagExpressionInput,
    compute_inner_fold_train_axis,
)
from crlm_v2.encoders.lazy_mmap_cache import LazyMmapEmbeddingCache, SLICE_COLUMNS
from crlm_v2.encoders.scgpt_deterministic import ScGPTDeterministicEncoder
from crlm_v2.infra.determinism import (
    configure_deterministic_fp32,
    enforce_eval_inference_mode,
    make_numpy_rng,
)
from crlm_v2.infra.firewall import guarded_open, validate_path_access
from crlm_v2.models.fit_operator import fit
from crlm_v2.models.hacta_wrapper import (
    HACTA_MODEL_NAMES,
    HierarchicalMILNet,
    fit_hacta_predictor,
)
from crlm_v2.models.mixmil_wrapper import (
    DeterministicMixMILModule,
    fit_mixmil_predictor,
)
from crlm_v2.models.paired_bg_mil import build_mil_model
from crlm_v2.models.scmild_wrapper import (
    SCMILD_CONTINUOUS_MODEL,
    SCMILD_RAW_COUNT_MODEL,
    ScMILDNet,
    fit_scmild_predictor,
)
from crlm_v2.models.shortcut_controls import load_frozen_subpop_config


STAGE_NAME = "M4_TIER2"
COLAB_CONFINED_ROOT = Path("/content/crlm_v2")
REQUIRED_PRODUCTION_N_STEPS: int = 200
CANONICAL_LINEAGES: Tuple[str, ...] = ("T_NK", "Myeloid", "B_Plasma")
ALL_PROTOCOLS: Tuple[str, ...] = (
    "JointDev_5Fold",
    "Dev245_5Fold",
    "LOCO_245_to_164",
    "LOCO_164_to_245",
)
STEPWISE_LINEAGE_MODELS: Tuple[str, ...] = (
    "Linear-ABMIL",
    "Gated-ABMIL",
    "PairedMLP",
)
PAN_IMMUNE_MODEL = "PairedBgMIL-PanImmune"
PARITY_MAX_ABS_TOL: float = 1e-5
EXPECTED_PARITY_KEYS: Tuple[str, ...] = (
    "hacta_cta_eval",
    "hacta_ha_eval",
    "mixmil_eval",
    "paired_bg_mil_10step_train",
    "paired_bg_mil_eval",
    "scmild_aenb_student_eval",
    "scmild_aenb_teacher_eval",
    "scmild_continuous_student_eval",
    "scmild_continuous_teacher_eval",
)


def enforce_strict_cuda_non_tf32() -> Dict[str, Any]:
    """Explicitly disable TF32 on CUDA matmul & cuDNN and force highest FP32 precision."""
    fp32_state = configure_deterministic_fp32()
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")

    cuda_tf32 = (
        bool(torch.backends.cuda.matmul.allow_tf32)
        if (hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"))
        else False
    )
    cudnn_tf32 = bool(torch.backends.cudnn.allow_tf32) if hasattr(torch.backends, "cudnn") else False
    if cuda_tf32 or cudnn_tf32:
        raise RuntimeError(f"Failed to disable TF32: cuda_matmul={cuda_tf32}, cudnn={cudnn_tf32}")
    fp32_state.update(
        {
            "cuda_matmul_allow_tf32": cuda_tf32,
            "cudnn_allow_tf32": cudnn_tf32,
            "float32_matmul_precision": "highest",
        }
    )
    return fp32_state


def _assert_colab_path_boundary(
    paths_to_check: Sequence[Path],
    *,
    work_root: Path,
    write_paths: Sequence[Path] = (),
    allow_local_test_paths: bool = False,
    check_clean_work_root: bool = True,
) -> None:
    """Enforce strict workspace confinement, firewall write checks, & zero `vault_external`/`.git` BEFORE any I/O or `mkdir`."""
    wroot = work_root.resolve()
    if check_clean_work_root:
        if (wroot / "data" / "raw" / "vault_external").exists():
            raise RuntimeError(f"ANTI-LEAKAGE ABORT: vault_external/ detected in worker root {wroot}!")
        if (wroot / ".git").exists():
            raise RuntimeError(f"ANTI-LEAKAGE ABORT: .git/ detected in worker root {wroot}!")

    if not allow_local_test_paths and not wroot.is_relative_to(COLAB_CONFINED_ROOT):
        raise RuntimeError(
            f"CLOUD BOUNDARY ABORT: work_root={wroot} escapes confined root {COLAB_CONFINED_ROOT}!"
        )

    for p in [*paths_to_check, *write_paths]:
        rp = p.resolve()
        if not rp.is_relative_to(wroot):
            raise RuntimeError(f"CLOUD BOUNDARY ABORT: path={rp} escapes work_root={wroot}!")
        if not allow_local_test_paths and not rp.is_relative_to(COLAB_CONFINED_ROOT):
            raise RuntimeError(
                f"CLOUD BOUNDARY ABORT: path={rp} escapes confined root {COLAB_CONFINED_ROOT}!"
            )

    # Validate write destinations through firewall BEFORE reading any input or calling mkdir()!
    for wp in write_paths:
        validate_path_access(wp.resolve(), stage=STAGE_NAME, mode="wb", repo_root=wroot, compute_sha256=False)


def _peak_cpu_rss_mib() -> float:
    ru_max = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    cur_rss = float(psutil.Process(os.getpid()).memory_info().rss) / (1024.0 * 1024.0)
    return round(max(ru_max, cur_rss), 2)


def _peak_gpu_mib(device_str: str) -> Optional[float]:
    if device_str.startswith("cuda") and torch.cuda.is_available():
        return round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)
    if device_str.startswith("xpu") and hasattr(torch, "xpu") and torch.xpu.is_available():
        return round(float(torch.xpu.max_memory_allocated()) / (1024.0 * 1024.0), 2)
    return None


def _sha256_regular_file(path: Path, *, repo_root: Path) -> str:
    """Compute SHA-256 of an existing regular file strictly through firewall-guarded reads (zero bare `open()`)."""
    rp = path.resolve()
    if not rp.is_file():
        raise FileNotFoundError(f"Expected regular file does not exist: {rp}")
    h = hashlib.sha256()
    with guarded_open(rp, "rb", stage=STAGE_NAME, repo_root=repo_root.resolve(), compute_sha256=False) as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _is_deferred_cohort_payload_rel(rel_s: str) -> bool:
    """Per-library expression/bag/mmap payload files verified lazily on donor access to preserve LOCO cold-cache isolation."""
    return (
        rel_s.startswith("artifacts/m1/libraries/")
        or rel_s.startswith("artifacts/m2/bags/")
        or (rel_s.startswith("artifacts/v2_cache/mmap_embeddings/") and rel_s.endswith("/embeddings.npy"))
    )


def _verify_extracted_bundle_identity(
    work_root: Path,
    *,
    bundle_tar: Optional[Path] = None,
    expected_bundle_sha256: str = "",
    allow_local_test_paths: bool = False,
    defer_cohort_payload_files: bool = False,
) -> Tuple[str, str, Dict[str, str]]:
    """Hash physical bundle tar, cross-check archived vs extracted payload manifest, and verify extracted files.

    Never copies unverified caller-supplied digests: every returned digest is freshly computed from disk via `guarded_open`.
    When `defer_cohort_payload_files=True`, per-library M1/M2 payload digests are returned for lazy verification inside
    `DonorScopedBagStore._load_library_payload` so held-out target-cohort matrices are NEVER opened before `fit(T)`.
    """
    root = work_root.resolve()
    pman_p = root / "artifacts" / "m4" / "tier2" / "colab_bundle_payload_manifest.json"
    computed_payload_sha = ""
    deferred_file_shas: Dict[str, str] = {}
    if pman_p.is_file():
        computed_payload_sha = _sha256_regular_file(pman_p, repo_root=root)
        with guarded_open(pman_p, "rb", stage=STAGE_NAME, repo_root=root, compute_sha256=False) as fh:
            pman = json.loads(fh.read().decode("utf-8"))
        files_list = pman.get("files", [])
        if not isinstance(files_list, list) or not files_list:
            raise RuntimeError(f"Invalid empty files list in {pman_p}")
        for entry in files_list:
            rel_s = str(entry["path"])
            rel_p = Path(rel_s)
            if rel_p.is_absolute() or ".." in rel_p.parts:
                raise RuntimeError(f"BUNDLE MANIFEST PATH ESCAPE BLOCKED: {rel_s!r}")
            fp = (root / rel_p).resolve()
            if not fp.is_relative_to(root):
                raise RuntimeError(f"BUNDLE MANIFEST PATH ESCAPE BLOCKED: {fp} escapes {root}")
            exp_sha = str(entry["sha256"])
            if defer_cohort_payload_files and _is_deferred_cohort_payload_rel(rel_s):
                deferred_file_shas[rel_s] = exp_sha
                continue
            if not fp.is_file():
                raise FileNotFoundError(f"Extracted bundle file missing on disk: {fp}")
            act_sha = _sha256_regular_file(fp, repo_root=root)
            if act_sha != exp_sha:
                raise RuntimeError(
                    f"EXTRACTED BUNDLE FILE TAMPERED: {rel_s} sha256={act_sha} != manifest={exp_sha}"
                )
    elif not allow_local_test_paths:
        raise FileNotFoundError(
            f"Mandatory extracted bundle payload manifest missing on disk: {pman_p}"
        )

    tar_candidate = bundle_tar.resolve() if bundle_tar is not None else (root / "m4_tier2_dev_bundle.tar").resolve()
    computed_bundle_sha = ""
    if tar_candidate.is_file():
        if not tar_candidate.is_relative_to(root):
            raise RuntimeError(f"CLOUD BOUNDARY ABORT: bundle_tar={tar_candidate} escapes work_root={root}")
        computed_bundle_sha = _sha256_regular_file(tar_candidate, repo_root=root)
        # Cryptographically bind archive B <-> extracted sidecar A so mismatched tree+tar pairs are ALWAYS rejected!
        if computed_payload_sha:
            with guarded_open(tar_candidate, "rb", stage=STAGE_NAME, repo_root=root, compute_sha256=False) as tf_fh:
                with tarfile.open(fileobj=tf_fh, mode="r:*") as tf:
                    try:
                        mem_fh = tf.extractfile("artifacts/m4/tier2/colab_bundle_payload_manifest.json")
                    except KeyError as exc:
                        raise RuntimeError(
                            f"ARCHIVE-TO-EXTRACTION MISMATCH: {tar_candidate} missing embedded colab_bundle_payload_manifest.json!"
                        ) from exc
                    if mem_fh is None:
                        raise RuntimeError(
                            f"ARCHIVE-TO-EXTRACTION MISMATCH: embedded colab_bundle_payload_manifest.json is not a regular file in {tar_candidate}!"
                        )
                    archived_payload_sha = hashlib.sha256(mem_fh.read()).hexdigest()
            if archived_payload_sha != computed_payload_sha:
                raise RuntimeError(
                    f"ARCHIVE-TO-EXTRACTION MISMATCH: extracted sidecar sha256={computed_payload_sha} "
                    f"!= archive-embedded manifest sha256={archived_payload_sha}!"
                )
    elif bundle_tar is not None or not allow_local_test_paths:
        raise FileNotFoundError(
            f"Mandatory physical Colab bundle archive missing on disk for digest verification: {tar_candidate}"
        )

    if expected_bundle_sha256:
        if len(expected_bundle_sha256) != 64:
            raise ValueError(f"Invalid expected bundle_sha256 length: {expected_bundle_sha256!r}")
        if not computed_bundle_sha:
            raise RuntimeError(
                "Refusing to accept caller-supplied bundle_sha256 without verifying physical bundle archive on disk!"
            )
        if computed_bundle_sha != expected_bundle_sha256:
            raise RuntimeError(
                f"Physical bundle_tar SHA-256 mismatch: on_disk={computed_bundle_sha} != expected={expected_bundle_sha256}"
            )

    return computed_bundle_sha, computed_payload_sha, deferred_file_shas


# ---------------------------------------------------------------------------
# 1. Deterministic Synthetic Cross-Backend FP32 Parity Suite (Zero Cohort Data)
# ---------------------------------------------------------------------------

def _run_parity_suite_on_device(device_str: str) -> Dict[str, np.ndarray]:
    """Run deterministic FP32 forward (+ eval dropout + 10-step PairedBgMIL) on `device_str`."""
    enforce_strict_cuda_non_tf32()
    dev = torch.device(device_str)
    rng = make_numpy_rng("colab_fp32_parity_probe_v1")

    n_bags = 6
    cells_per_bag = 48
    in_dim = 64
    n_total = n_bags * cells_per_bag
    slices = [(i * cells_per_bag, (i + 1) * cells_per_bag) for i in range(n_bags)]

    x_np = rng.standard_normal((n_total, in_dim)).astype(np.float32)
    c_ids_np = rng.integers(0, 6, size=(n_total,), dtype=np.int64)
    b_ids_np = np.repeat(np.arange(n_bags, dtype=np.int64), cells_per_bag)
    x_hvg_np = rng.standard_normal((n_total, 64)).astype(np.float32)

    x_t = torch.from_numpy(x_np).to(device=dev, dtype=torch.float32)
    c_t = torch.from_numpy(c_ids_np).to(device=dev)
    b_t = torch.from_numpy(b_ids_np).to(device=dev)
    xh_t = torch.from_numpy(x_hvg_np).to(device=dev, dtype=torch.float32)

    outputs: Dict[str, np.ndarray] = {}

    # 1. PairedBgMIL eval forward + repeat identity
    mil = build_mil_model("PairedBgMIL", in_dim=in_dim, seed_tokens=("parity_v1",), device="cpu").to(dev)
    enforce_eval_inference_mode(mil, freeze_params=True)
    with torch.inference_mode():
        out1 = mil.forward_packed(x_t, slices).logits.detach().cpu().numpy().astype(np.float32)
        out2 = mil.forward_packed(x_t, slices).logits.detach().cpu().numpy().astype(np.float32)
    outputs["paired_bg_mil_eval"] = out1
    outputs["paired_bg_mil_repeat_diff"] = np.asarray([float(np.max(np.abs(out1 - out2)))], dtype=np.float32)

    # 2. MixMIL deterministic posterior-mean forward
    mm = DeterministicMixMILModule(in_dim=in_dim, seed_tokens=("parity_v1",)).to(dev)
    enforce_eval_inference_mode(mm, freeze_params=True)
    flat_idx = torch.arange(n_total, dtype=torch.long, device=dev)
    with torch.inference_mode():
        mm_out = mm.forward_mc_packed(x_t, (flat_idx, n_bags, cells_per_bag), n_samples=1, eps_noise=None)
    outputs["mixmil_eval"] = mm_out.squeeze(-1).detach().cpu().numpy().astype(np.float32)

    # 3. HierarchicalMIL CTA & HA eval forwards
    for var in ("CTA", "HA"):
        hm = HierarchicalMILNet(in_dim=in_dim, n_clusters=6, variant=var, seed_tokens=("parity_v1",)).to(dev)
        enforce_eval_inference_mode(hm, freeze_params=True)
        with torch.inference_mode():
            hl, _, _ = hm.forward_packed(x_t, c_t, b_t, n_bags=n_bags)
        outputs[f"hacta_{var.lower()}_eval"] = hl.detach().cpu().numpy().astype(np.float32)

    # 4. ScMILDNet (AENB-ZINB & Continuous-Adapter) eval forwards
    for tag, is_zinb in (("aenb", True), ("continuous", False)):
        sm = ScMILDNet(n_genes=64, is_zinb=is_zinb, seed_tokens=("parity_v1",)).to(dev)
        enforce_eval_inference_mode(sm, freeze_params=True)
        with torch.inference_mode():
            z = sm.encode(xh_t)
            tl, _ = sm.teacher_forward_packed(z, (flat_idx, n_bags, cells_per_bag))
            sc = sm.student_forward_cells(z)
        outputs[f"scmild_{tag}_teacher_eval"] = tl.detach().cpu().numpy().astype(np.float32)
        outputs[f"scmild_{tag}_student_eval"] = sc.detach().cpu().numpy().astype(np.float32)

    # 5. Deterministic 10-step PairedBgMIL backward/Adam step parity (dropout=0.0 so pure FP32 matmul/grad parity!)
    mil_tr = build_mil_model("PairedBgMIL", in_dim=in_dim, dropout=0.0, seed_tokens=("parity_train_v1",), device="cpu").to(dev)
    mil_tr.train()
    opt = torch.optim.Adam(mil_tr.parameters(), lr=1e-2)
    y_t = torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0, 1.0], dtype=torch.float32, device=dev)
    for _ in range(10):
        opt.zero_grad(set_to_none=True)
        fwd = mil_tr.forward_packed(x_t, slices)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(fwd.logits, y_t) + 1e-3 * mil_tr.l2_penalty()
        loss.backward()
        opt.step()
    enforce_eval_inference_mode(mil_tr, freeze_params=True)
    with torch.inference_mode():
        tr_out = mil_tr.forward_packed(x_t, slices).logits.detach().cpu().numpy().astype(np.float32)
    outputs["paired_bg_mil_10step_train"] = tr_out

    if device_str.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    return outputs


def run_parity_ref_cpu(output_npz: Path, *, repo_root: Optional[Path] = None) -> Dict[str, Any]:
    """Generate and persist local CPU FP32 reference outputs for cross-backend Colab parity verification."""
    root = (repo_root or Path(__file__).resolve().parents[1]).resolve()
    out_p = validate_path_access(output_npz.resolve(), stage=STAGE_NAME, mode="wb", repo_root=root)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    ref = _run_parity_suite_on_device("cpu")
    with guarded_open(out_p, "wb", stage=STAGE_NAME, repo_root=root) as fh:
        np.savez(fh, **ref)
    summary = {
        "schema_version": "2.7.0",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "device": "cpu",
        "torch_version": torch.__version__,
        "output_npz": str(out_p),
        "output_npz_sha256": _sha256_regular_file(out_p, repo_root=root),
        "keys": sorted(ref.keys()),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def run_parity_probe_gpu(
    ref_npz: Path,
    report_out: Path,
    *,
    work_root: Path,
    bundle_tar: Optional[Path] = None,
    expected_bundle_sha256: str = "",
    session_name: str = "crlm-g4-1",
    device_str: str = "cuda:0",
    allow_local_test_paths: bool = False,
) -> Dict[str, Any]:
    """Verify remote GPU FP32 (allow_tf32=False) vs local CPU reference tensors (`max_abs_diff < 1e-5`)."""
    root = work_root.resolve()
    ref_p = ref_npz.resolve()
    rep_p = report_out.resolve()
    paths_to_check = [ref_p]
    if bundle_tar is not None:
        paths_to_check.append(bundle_tar.resolve())
    _assert_colab_path_boundary(
        paths_to_check,
        work_root=root,
        write_paths=[rep_p],
        allow_local_test_paths=allow_local_test_paths,
        check_clean_work_root=True,
    )
    if not ref_p.is_file():
        raise FileNotFoundError(f"Parity reference archive missing: {ref_p}")

    computed_bundle_sha, computed_payload_sha, _ = _verify_extracted_bundle_identity(
        root,
        bundle_tar=bundle_tar,
        expected_bundle_sha256=expected_bundle_sha256,
        allow_local_test_paths=allow_local_test_paths,
        defer_cohort_payload_files=True,
    )

    fp32_state = enforce_strict_cuda_non_tf32()
    if device_str.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available on remote session!")

    ref_sha = _sha256_regular_file(ref_p, repo_root=root)
    with guarded_open(ref_p, "rb", stage=STAGE_NAME, repo_root=root, compute_sha256=False) as fh:
        with np.load(fh, allow_pickle=False) as ref_data:
            ref_arrays = {k: np.asarray(ref_data[k], dtype=np.float32) for k in sorted(ref_data.files)}

    gpu_out = _run_parity_suite_on_device(device_str)
    gpu_out_repeat = _run_parity_suite_on_device(device_str)

    expected_key_set = set(EXPECTED_PARITY_KEYS)
    ref_keys = {k for k in ref_arrays.keys() if not k.endswith("_repeat_diff")}
    gpu_keys = {k for k in gpu_out.keys() if not k.endswith("_repeat_diff")}
    if ref_keys != expected_key_set:
        raise RuntimeError(
            f"PARITY REFERENCE KEY MISMATCH: missing={sorted(expected_key_set - ref_keys)}, "
            f"extra={sorted(ref_keys - expected_key_set)}"
        )
    if gpu_keys != expected_key_set:
        raise RuntimeError(
            f"GPU PARITY OUTPUT KEY MISMATCH: missing={sorted(expected_key_set - gpu_keys)}, "
            f"extra={sorted(gpu_keys - expected_key_set)}"
        )

    per_model_diffs: Dict[str, Dict[str, Any]] = {}
    max_overall = 0.0
    max_repeat = 0.0

    for k in EXPECTED_PARITY_KEYS:
        r_arr = np.asarray(ref_arrays[k], dtype=np.float32)
        g_arr = np.asarray(gpu_out[k], dtype=np.float32)
        g_rep = np.asarray(gpu_out_repeat[k], dtype=np.float32)
        if r_arr.shape != g_arr.shape or r_arr.size == 0:
            raise RuntimeError(f"Parity tensor shape mismatch for {k!r}: ref={r_arr.shape}, gpu={g_arr.shape}")
        if not (np.all(np.isfinite(r_arr)) and np.all(np.isfinite(g_arr)) and np.all(np.isfinite(g_rep))):
            raise RuntimeError(f"Non-finite values in parity tensor {k!r}!")
        diff = float(np.max(np.abs(r_arr - g_arr)))
        rep_diff = float(np.max(np.abs(g_arr - g_rep)))
        max_overall = max(max_overall, diff)
        max_repeat = max(max_repeat, rep_diff)
        per_model_diffs[k] = {
            "cpu_vs_gpu_max_abs_diff": diff,
            "gpu_repeat_max_abs_diff": rep_diff,
            "pass": bool(diff < PARITY_MAX_ABS_TOL and rep_diff < 1e-6),
        }

    eval_drop_exact = bool(float(gpu_out["paired_bg_mil_repeat_diff"][0]) == 0.0)
    overall_pass = bool(
        set(per_model_diffs.keys()) == expected_key_set
        and all(v["pass"] for v in per_model_diffs.values())
        and max_overall < PARITY_MAX_ABS_TOL
        and eval_drop_exact
        and fp32_state["cuda_matmul_allow_tf32"] is False
        and fp32_state["cudnn_allow_tf32"] is False
    )

    is_cuda = device_str.startswith("cuda") and torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if is_cuda else "cpu"
    vram_mib = (
        round(float(torch.cuda.get_device_properties(0).total_memory) / (1024.0 * 1024.0), 1)
        if is_cuda
        else 0.0
    )

    report = {
        "schema_version": "2.7.0",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "session_name": session_name,
        "device": device_str,
        "gpu_name": gpu_name,
        "gpu_total_vram_mib": vram_mib,
        "torch_version": torch.__version__,
        "cuda_version": getattr(torch.version, "cuda", None) if is_cuda else None,
        "reference_cpu_npz_sha256": ref_sha,
        "bundle_sha256": computed_bundle_sha,
        "payload_manifest_sha256": computed_payload_sha,
        "expected_parity_keys": list(EXPECTED_PARITY_KEYS),
        "inference_contract": {
            "model_eval": True,
            "requires_grad_false_for_eval": True,
            "torch_inference_mode": True,
            "fp32_config": fp32_state,
            "max_abs_diff_tolerance": PARITY_MAX_ABS_TOL,
        },
        "eval_dropout_disabled_exact": eval_drop_exact,
        "max_cpu_vs_gpu_abs_diff": max_overall,
        "max_gpu_repeat_abs_diff": max_repeat,
        "per_model_parity": per_model_diffs,
        "overall_pass": overall_pass,
    }
    rep_p.parent.mkdir(parents=True, exist_ok=True)
    with guarded_open(rep_p, "w", stage=STAGE_NAME, repo_root=root, encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, sort_keys=True)
        fh.write("\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    if not overall_pass:
        raise RuntimeError(f"Colab GPU FP32 parity FAILED: max_abs_diff={max_overall} (tol={PARITY_MAX_ABS_TOL})")
    return report


def merge_parity_reports(
    in_reports: Sequence[Path],
    report_out: Path,
    *,
    work_root: Path,
    allow_local_test_paths: bool = False,
) -> Dict[str, Any]:
    """Merge 1 or 2 Colab GPU session parity reports under strict workspace confinement & guarded I/O."""
    if not in_reports:
        raise ValueError("merge_parity_reports requires at least one input report.")
    root = work_root.resolve()
    out_p = report_out.resolve()
    in_resolved = [rp.resolve() for rp in in_reports]
    _assert_colab_path_boundary(
        in_resolved,
        work_root=root,
        write_paths=[out_p],
        allow_local_test_paths=allow_local_test_paths,
        check_clean_work_root=not allow_local_test_paths,
    )

    sessions: Dict[str, Dict[str, Any]] = {}
    max_cpu_gpu = 0.0
    max_gpu_rep = 0.0
    all_pass = True
    gpu_names: List[str] = []
    devices: List[str] = []
    ref_shas: set[str] = set()
    bundle_shas: set[str] = set()
    payload_shas: set[str] = set()
    first_contract: Dict[str, Any] = {}
    expected_key_set = set(EXPECTED_PARITY_KEYS)

    for rp_res in in_resolved:
        with guarded_open(rp_res, "rb", stage=STAGE_NAME, repo_root=root, compute_sha256=True) as fh:
            data = json.loads(fh.read().decode("utf-8"))
        sname = str(data.get("session_name", rp_res.stem))
        if set(data.get("per_model_parity", {}).keys()) != expected_key_set:
            raise RuntimeError(f"Parity report {rp_res} missing required EXPECTED_PARITY_KEYS!")
        sessions[sname] = data
        max_cpu_gpu = max(max_cpu_gpu, float(data.get("max_cpu_vs_gpu_abs_diff", 1.0)))
        max_gpu_rep = max(max_gpu_rep, float(data.get("max_gpu_repeat_abs_diff", 1.0)))
        all_pass = bool(all_pass and data.get("overall_pass") is True)
        gname = str(data.get("gpu_name", "unknown"))
        if gname not in gpu_names:
            gpu_names.append(gname)
        dev_s = str(data.get("device", "unknown"))
        if dev_s not in devices:
            devices.append(dev_s)
        ref_sha = str(data.get("reference_cpu_npz_sha256", ""))
        if len(ref_sha) == 64:
            ref_shas.add(ref_sha)
        else:
            raise RuntimeError(f"Parity report {rp_res} missing valid 64-char reference_cpu_npz_sha256!")
        bundle_shas.add(str(data.get("bundle_sha256", "")))
        payload_shas.add(str(data.get("payload_manifest_sha256", "")))
        if not first_contract:
            first_contract = dict(data.get("inference_contract", {}))
        fp32 = data.get("inference_contract", {}).get("fp32_config", {})
        if fp32.get("cuda_matmul_allow_tf32") is not False or fp32.get("cudnn_allow_tf32") is not False:
            all_pass = False

    if len(ref_shas) != 1:
        raise RuntimeError(f"Merged parity reports have inconsistent reference_cpu_npz_sha256: {sorted(ref_shas)}")
    if len(bundle_shas) != 1:
        raise RuntimeError(f"Merged parity reports have inconsistent bundle_sha256: {sorted(bundle_shas)}")
    if len(payload_shas) != 1:
        raise RuntimeError(f"Merged parity reports have inconsistent payload_manifest_sha256: {sorted(payload_shas)}")

    merged_bundle_sha = next(iter(bundle_shas))
    merged_payload_sha = next(iter(payload_shas))
    if not allow_local_test_paths:
        if len(merged_bundle_sha) != 64 or len(merged_payload_sha) != 64:
            raise RuntimeError(
                f"Merged parity reports missing 64-char bundle/payload digests: "
                f"bundle={merged_bundle_sha!r}, payload={merged_payload_sha!r}"
            )

    merged = {
        "schema_version": "2.7.0",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "session_name": ",".join(sorted(sessions.keys())),
        "device": ",".join(devices),
        "gpu_name": "; ".join(gpu_names),
        "reference_cpu_npz_sha256": next(iter(ref_shas)),
        "bundle_sha256": merged_bundle_sha,
        "payload_manifest_sha256": merged_payload_sha,
        "expected_parity_keys": list(EXPECTED_PARITY_KEYS),
        "inference_contract": first_contract,
        "max_cpu_vs_gpu_abs_diff": max_cpu_gpu,
        "max_gpu_repeat_abs_diff": max_gpu_rep,
        "overall_pass": bool(all_pass and max_cpu_gpu < PARITY_MAX_ABS_TOL),
        "n_sessions_verified": len(sessions),
        "sessions": sessions,
    }
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with guarded_open(out_p, "w", stage=STAGE_NAME, repo_root=root, encoding="utf-8") as fh:
        json.dump(merged, fh, indent=2, sort_keys=True)
        fh.write("\n")
    print(json.dumps(merged, indent=2, sort_keys=True))
    if not merged["overall_pass"]:
        raise RuntimeError(f"Merged Colab GPU parity FAILED: max_abs_diff={max_cpu_gpu}")
    return merged


# ---------------------------------------------------------------------------
# 2. Donor-Scoped Lazy Bag Store (Strict LOCO Target-Cohort Cold-Cache Isolation!)
# ---------------------------------------------------------------------------

class DonorScopedBagStore:
    """Lazy bag loader that ONLY reads M1/M2 files for explicitly requested `donor_uids`.

    Guarantees LOCO cold-cache isolation: under LOCO `fit(T)`, held-out target-cohort libraries
    are NEVER opened or touched until post-fit evaluation, while lazily verifying each opened
    library's SHA-256 against `expected_file_shas` when provided!
    """

    def __init__(
        self,
        repo_root: Path,
        *,
        stage: str = STAGE_NAME,
        expected_file_shas: Optional[Mapping[str, str]] = None,
    ) -> None:
        self.root = repo_root.resolve()
        self.stage = str(stage)
        self._expected_file_shas: Dict[str, str] = dict(expected_file_shas) if expected_file_shas else {}
        index_path = self.root / "artifacts" / "m2" / "lineage_bags_index.parquet"
        validate_path_access(index_path, stage=self.stage, mode="rb", repo_root=self.root, compute_sha256=True)
        self.index_df = pd.read_parquet(index_path)
        self._lineage_cache: Dict[Tuple[str, str], Optional[BagExpressionInput]] = {}
        self._pan_cache: Dict[str, Optional[BagExpressionInput]] = {}
        self._lib_payload_cache: Dict[str, Tuple[Dict[str, Any], sp.csr_matrix, pd.DataFrame]] = {}

    def _verify_lazy_file_sha_if_pinned(self, rel_path: str, abs_path: Path) -> None:
        if not self._expected_file_shas:
            return
        norm_rel = Path(rel_path).as_posix()
        exp_sha = self._expected_file_shas.get(norm_rel)
        if exp_sha is None:
            raise RuntimeError(f"Lazy library file {norm_rel!r} missing from bundle payload manifest!")
        act_sha = _sha256_regular_file(abs_path, repo_root=self.root)
        if act_sha != exp_sha:
            raise RuntimeError(
                f"EXTRACTED LIBRARY FILE TAMPERED: {norm_rel} sha256={act_sha} != manifest={exp_sha}"
            )

    def _load_library_payload(
        self, library_uid: str, meta_rel: str, mat_rel: str, fates_rel: str
    ) -> Tuple[Dict[str, Any], sp.csr_matrix, pd.DataFrame]:
        cached = self._lib_payload_cache.get(library_uid)
        if cached is not None:
            return cached
        meta_p = (self.root / meta_rel).resolve()
        mat_p = (self.root / mat_rel).resolve()
        fates_p = (self.root / fates_rel).resolve()
        self._verify_lazy_file_sha_if_pinned(meta_rel, meta_p)
        self._verify_lazy_file_sha_if_pinned(mat_rel, mat_p)
        self._verify_lazy_file_sha_if_pinned(fates_rel, fates_p)
        with guarded_open(meta_p, "rb", stage=self.stage, repo_root=self.root, compute_sha256=True) as fh:
            meta = json.loads(fh.read().decode("utf-8"))
        validate_path_access(mat_p, stage=self.stage, mode="rb", repo_root=self.root, compute_sha256=True)
        mat = sp.load_npz(mat_p).tocsr()
        validate_path_access(fates_p, stage=self.stage, mode="rb", repo_root=self.root, compute_sha256=True)
        fates_df = pd.read_parquet(fates_p)
        payload = (meta, mat, fates_df)
        self._lib_payload_cache[library_uid] = payload
        return payload

    def load_lineage_bags_for_donors(
        self,
        lineage: str,
        donor_uids: Iterable[str],
        *,
        eligible_only: bool = True,
    ) -> List[BagExpressionInput]:
        d_set = set(str(d) for d in donor_uids)
        sub = self.index_df[
            (self.index_df["lineage"] == lineage) & (self.index_df["donor_uid"].isin(d_set))
        ]
        if eligible_only:
            sub = sub[sub["is_eligible"].astype(bool)]
        sub = sub.sort_values(["cohort_id", "donor_uid", "tissue_type", "lesion_uid", "library_uid"])

        bags: List[BagExpressionInput] = []
        pure_fate = f"pure_{lineage}"
        for row in sub.itertuples(index=False):
            key = (str(row.library_uid), lineage)
            if key not in self._lineage_cache:
                meta, mat, fates_df = self._load_library_payload(
                    str(row.library_uid),
                    str(row.m1_meta_rel_path),
                    str(row.m1_matrix_rel_path),
                    str(row.m2_gate_fates_rel_path),
                )
                sub_f = fates_df.loc[fates_df["final_fate"] == pure_fate].sort_values("qc_pass_cell_idx")
                rows_idx = sub_f["qc_pass_cell_idx"].to_numpy(dtype=np.int64)
                bcs = sub_f["barcode"].astype(str).to_numpy(dtype=object)
                self._lineage_cache[key] = BagExpressionInput(
                    cohort_id=str(row.cohort_id),
                    donor_uid=str(row.donor_uid),
                    tissue_type=str(row.tissue_type),
                    lesion_uid=str(row.lesion_uid),
                    library_uid=str(row.library_uid),
                    lineage=lineage,
                    barcodes=bcs,
                    genes=np.asarray(meta["genes"], dtype=object),
                    matrix=mat[rows_idx, :].tocsr(),
                    value_scale=str(meta["value_scale"]),
                    measured_genes=frozenset(str(g) for g in meta["mask"]["measured_genes"]),
                    is_eligible=bool(row.is_eligible),
                    bag_status=str(row.bag_status),
                    mask_sha256=str(row.mask_sha256),
                )
            b_obj = self._lineage_cache[key]
            if b_obj is not None:
                bags.append(b_obj)
        return bags

    def load_pan_immune_bags_for_donors(
        self,
        donor_uids: Iterable[str],
        *,
        min_pure_cells: int = 50,
    ) -> List[BagExpressionInput]:
        d_set = set(str(d) for d in donor_uids)
        sub = (
            self.index_df[self.index_df["donor_uid"].isin(d_set)]
            .drop_duplicates(subset=["library_uid"])
            .sort_values(["cohort_id", "donor_uid", "tissue_type", "lesion_uid", "library_uid"])
        )
        pure_labels = ("pure_T_NK", "pure_Myeloid", "pure_B_Plasma")
        bags: List[BagExpressionInput] = []
        for row in sub.itertuples(index=False):
            lib_uid = str(row.library_uid)
            if lib_uid not in self._pan_cache:
                meta, mat, fates_df = self._load_library_payload(
                    lib_uid,
                    str(row.m1_meta_rel_path),
                    str(row.m1_matrix_rel_path),
                    str(row.m2_gate_fates_rel_path),
                )
                sub_f = fates_df.loc[fates_df["final_fate"].isin(pure_labels)].sort_values("qc_pass_cell_idx")
                rows_idx = sub_f["qc_pass_cell_idx"].to_numpy(dtype=np.int64)
                bcs = sub_f["barcode"].astype(str).to_numpy(dtype=object)
                if int(rows_idx.size) < int(min_pure_cells):
                    self._pan_cache[lib_uid] = None
                else:
                    self._pan_cache[lib_uid] = BagExpressionInput(
                        cohort_id=str(row.cohort_id),
                        donor_uid=str(row.donor_uid),
                        tissue_type=str(row.tissue_type),
                        lesion_uid=str(row.lesion_uid),
                        library_uid=lib_uid,
                        lineage="PanImmune",
                        barcodes=bcs,
                        genes=np.asarray(meta["genes"], dtype=object),
                        matrix=mat[rows_idx, :].tocsr(),
                        value_scale=str(meta["value_scale"]),
                        measured_genes=frozenset(str(g) for g in meta["mask"]["measured_genes"]),
                        is_eligible=True,
                        bag_status="ELIGIBLE",
                        mask_sha256=str(row.mask_sha256),
                    )
            b_obj = self._pan_cache[lib_uid]
            if b_obj is not None:
                bags.append(b_obj)
        return bags


def warm_pan_immune_scgpt_cache(
    pan_bags: Sequence[BagExpressionInput],
    lineage_bags_by_lin: Mapping[str, Sequence[BagExpressionInput]],
    *,
    train_axis_genes: Tuple[str, ...],
    train_axis_k_sha: str,
    encoder: ScGPTDeterministicEncoder,
    mmap_cache: LazyMmapEmbeddingCache,
    tier1_mmap_cache: Optional[LazyMmapEmbeddingCache] = None,
) -> Dict[str, int]:
    """Assemble PanImmune scGPT embeddings strictly into dedicated `mmap_cache` with exact 12-tuple cell keys.

    - Calls canonical `encoder.tokenize_bag(...)` (exact 12-tuple cell_cache_keys_sha256).
    - Reads ONLY matching `donor_uid` slices from read-only `tier1_mmap_cache` (NEVER copies full mixed-cohort mmap
      and NEVER mutates `tier1_mmap_cache`!).
    """
    spec_sha = encoder.representation_spec_sha256()
    sdir = mmap_cache.store_dir(train_axis_k_sha, spec_sha)
    npy_path = sdir / "embeddings.npy"
    slices_path = sdir / "bag_slices.parquet"
    manifest_path = sdir / "manifest.json"

    df = mmap_cache._load_slices_df(slices_path)
    existing_keys = {(str(r["bag_key"]), str(r["bag_expr_sha256"])) for r in df.to_dict(orient="records")}

    missing_pan = [b for b in pan_bags if (b.bag_key, b.content_sha256()) not in existing_keys]
    if not missing_pan:
        return {"n_assembled_bags": 0, "n_reused_cells": 0, "n_encoded_leftover": 0}

    allowed_donors = {b.donor_uid for b in missing_pan}
    lin_bag_lookup: Dict[Tuple[str, str], BagExpressionInput] = {}
    for lin, b_list in lineage_bags_by_lin.items():
        for b in b_list:
            if b.donor_uid in allowed_donors:
                lin_bag_lookup[(b.library_uid, lin)] = b

    # Read from read-only tier1_mmap_cache ONLY when 100% of indexed donors in that store belong to `allowed_donors`!
    # If `t1_slices.parquet` indexes ANY out-of-scope / held-out donor, we NEVER open `t1_npy_p` (so neither numpy
    # nor firewall SHA-256 ever reads a single byte of a mixed-cohort mmap!), encoding directly into `mmap_cache`.
    tier1_slice_by_bagkey: Dict[str, Dict[str, Any]] = {}
    tier1_mmap_arr: Optional[np.ndarray] = None
    if tier1_mmap_cache is not None:
        t1_sdir = tier1_mmap_cache.store_dir(train_axis_k_sha, spec_sha)
        t1_slices_p = t1_sdir / "bag_slices.parquet"
        t1_npy_p = t1_sdir / "embeddings.npy"
        if t1_slices_p.is_file() and t1_npy_p.is_file():
            t1_df = tier1_mmap_cache._load_slices_df(t1_slices_p)
            t1_donors = set(t1_df["donor_uid"].astype(str).unique())
            if t1_donors and t1_donors.issubset(allowed_donors):
                for r in t1_df.to_dict(orient="records"):
                    if bool(r["gate_passed"]) and int(r["start_row"]) >= 0:
                        tier1_slice_by_bagkey[str(r["bag_key"])] = r
                if tier1_slice_by_bagkey:
                    tier1_mmap_arr = tier1_mmap_cache._get_mmap_array(t1_npy_p)

    prev_indexed = mmap_cache._indexed_row_count(df)
    cur_row = prev_indexed
    new_blocks: List[np.ndarray] = []
    new_rows: List[Dict[str, Any]] = []
    now_iso = dt.datetime.now(dt.timezone.utc).isoformat()

    n_reused_cells = 0
    n_encoded_leftover = 0

    for pbag in missing_pan:
        # Compute exact per-cell 12-tuple cache keys & sequences via canonical encoder.tokenize_bag()!
        seq_g, seq_v, cell_keys, n_meas, n_eff, frac, gate_ok, abstain_reason = encoder.tokenize_bag(
            pbag,
            train_axis_genes=train_axis_genes,
            train_axis_k_sha=train_axis_k_sha,
        )
        if not gate_ok:
            new_rows.append(
                {
                    "bag_key": pbag.bag_key,
                    "cohort_id": pbag.cohort_id,
                    "donor_uid": pbag.donor_uid,
                    "tissue_type": pbag.tissue_type,
                    "lesion_uid": pbag.lesion_uid,
                    "library_uid": pbag.library_uid,
                    "lineage": pbag.lineage,
                    "bag_expr_sha256": pbag.content_sha256(),
                    "start_row": -1,
                    "end_row": -1,
                    "n_cells": int(pbag.n_cells),
                    "gate_passed": False,
                    "abstain_reason": abstain_reason or "",
                    "n_measured_vocab_genes": int(n_meas),
                    "n_fold_effective_vocab_genes": int(n_eff),
                    "vocab_cov_fraction": float(frac),
                    "cell_cache_keys_sha256": "",
                    "device_used": encoder.device,
                    "created_utc": now_iso,
                }
            )
            continue

        real_keys_sha = hashlib.sha256("\n".join(cell_keys).encode("utf-8")).hexdigest()

        bc_to_emb: Dict[str, np.ndarray] = {}
        if tier1_mmap_arr is not None:
            for lin in CANONICAL_LINEAGES:
                sub_key = f"{pbag.library_uid}::{lin}"
                srec = tier1_slice_by_bagkey.get(sub_key)
                sub_bag = lin_bag_lookup.get((pbag.library_uid, lin))
                if (
                    srec is not None
                    and sub_bag is not None
                    and str(srec["donor_uid"]) == pbag.donor_uid
                    and sub_bag.content_sha256() == str(srec["bag_expr_sha256"])
                ):
                    s_r, e_r = int(srec["start_row"]), int(srec["end_row"])
                    sub_embs = np.asarray(tier1_mmap_arr[s_r:e_r], dtype=np.float32)
                    if sub_embs.shape[0] == len(sub_bag.barcodes):
                        for bc, row_v in zip(sub_bag.barcodes, sub_embs):
                            bc_to_emb[str(bc)] = row_v

        pan_emb = np.empty((pbag.n_cells, encoder.emb_dim), dtype=np.float32)
        leftover_idx: List[int] = []
        for idx, bc in enumerate(pbag.barcodes):
            hit = bc_to_emb.get(str(bc))
            if hit is not None:
                pan_emb[idx] = hit
                n_reused_cells += 1
            else:
                leftover_idx.append(idx)

        if leftover_idx:
            sub_embs_new = encoder.encode_sequences(
                [seq_g[i] for i in leftover_idx],
                [seq_v[i] for i in leftover_idx],
            )
            pan_emb[np.asarray(leftover_idx, dtype=np.int64)] = sub_embs_new
            n_encoded_leftover += len(leftover_idx)

        start_r = cur_row
        end_r = cur_row + int(pan_emb.shape[0])
        cur_row = end_r
        new_blocks.append(pan_emb)
        new_rows.append(
            {
                "bag_key": pbag.bag_key,
                "cohort_id": pbag.cohort_id,
                "donor_uid": pbag.donor_uid,
                "tissue_type": pbag.tissue_type,
                "lesion_uid": pbag.lesion_uid,
                "library_uid": pbag.library_uid,
                "lineage": pbag.lineage,
                "bag_expr_sha256": pbag.content_sha256(),
                "start_row": int(start_r),
                "end_row": int(end_r),
                "n_cells": int(pbag.n_cells),
                "gate_passed": True,
                "abstain_reason": "",
                "n_measured_vocab_genes": int(n_meas),
                "n_fold_effective_vocab_genes": int(n_eff),
                "vocab_cov_fraction": float(frac),
                "cell_cache_keys_sha256": real_keys_sha,
                "device_used": encoder.device,
                "created_utc": now_iso,
            }
        )

    added_rows = int(sum(int(b.shape[0]) for b in new_blocks))
    total_rows = prev_indexed + added_rows
    combined = np.empty((total_rows, encoder.emb_dim), dtype=np.float32)
    if prev_indexed > 0 and npy_path.is_file():
        existing_ro = mmap_cache._get_mmap_array(npy_path)
        combined[:prev_indexed] = existing_ro[:prev_indexed]
    write_pos = prev_indexed
    for blk in new_blocks:
        n_b = int(blk.shape[0])
        combined[write_pos : write_pos + n_b] = blk
        write_pos += n_b

    mmap_cache._atomic_write_npy(npy_path, combined)
    new_df = pd.DataFrame(new_rows, columns=list(SLICE_COLUMNS))
    df_all = pd.concat([df, new_df], ignore_index=True) if len(df) > 0 else new_df
    mmap_cache._atomic_write_parquet(slices_path, df_all)
    mmap_cache._write_manifest(
        manifest_path,
        train_axis_k_sha=train_axis_k_sha,
        representation_spec_sha=spec_sha,
        emb_dim=encoder.emb_dim,
        total_rows=int(combined.shape[0]),
        n_bags=int(len(df_all)),
    )
    print(
        f"  [PanImmune scGPT warm] axis={train_axis_k_sha[:12]} | assembled {len(missing_pan)} bags "
        f"(reused={n_reused_cells} cached cells, newly_encoded={n_encoded_leftover} leftover/cold cells)",
        flush=True,
    )
    return {
        "n_assembled_bags": len(missing_pan),
        "n_reused_cells": n_reused_cells,
        "n_encoded_leftover": n_encoded_leftover,
    }


# ---------------------------------------------------------------------------
# 3. Remote GPU Execution for Heavy M4 Tier-2 Baselines
# ---------------------------------------------------------------------------

def _protocol_outer_tasks(splits: Mapping[str, Any], protocol: str) -> List[Dict[str, Any]]:
    proto = splits["protocols"][protocol]
    if protocol in {"JointDev_5Fold", "Dev245_5Fold"}:
        return [
            {
                "outer_fold": f"outer_{int(entry['outer_fold'])}",
                "train_donors": list(entry["train_donors"]),
                "test_donors": list(entry["test_donors"]),
                "inner_splits": [(f["train_donors"], f["val_donors"]) for f in entry["inner_folds"]],
            }
            for entry in proto["outer_folds"]
        ]
    return [
        {
            "outer_fold": "loco",
            "train_donors": list(proto["train_donors"]),
            "test_donors": list(proto["test_donors"]),
            "inner_splits": [(f["train_donors"], f["val_donors"]) for f in proto["inner_folds"]],
        }
    ]


def _append_pred_and_gene_rows(
    pred_rows: List[Dict[str, Any]],
    gene_rows: List[Dict[str, Any]],
    *,
    protocol: str,
    ofold: str,
    lineage: str,
    representation: str,
    model_name: str,
    te_preds: Sequence[Any],
    predictor: Any,
    te_bags: Optional[Sequence[BagExpressionInput]] = None,
    extra_tag: str = "",
) -> None:
    platt = getattr(predictor, "platt", None)
    tau_0 = float(getattr(predictor, "tau_raw_0", 0.0))
    tau_75 = float(getattr(predictor, "tau_raw_sens75", float("nan")))
    bag_by_key = {b.bag_key: b for b in te_bags} if te_bags is not None else {}
    for p_res in te_preds:
        y_true = 1 if p_res.tissue_type == "LM" else (0 if p_res.tissue_type == "PT" else -1)
        pred_rows.append(
            {
                "protocol": protocol,
                "outer_fold": ofold,
                "lineage": lineage,
                "representation": representation,
                "model_name": model_name,
                "bag_key": p_res.bag_key,
                "cohort_id": p_res.cohort_id,
                "donor_uid": p_res.donor_uid,
                "tissue_type": p_res.tissue_type,
                "lesion_uid": p_res.lesion_uid,
                "library_uid": p_res.library_uid,
                "y_true": y_true,
                "is_abstained": bool(p_res.is_abstained),
                "abstain_reason": p_res.abstain_reason or "",
                "s_bar": float(p_res.s_bar),
                "p_T": float(p_res.p_T),
                "y_hat_0": -1 if p_res.y_hat_0 is None else int(p_res.y_hat_0),
                "y_hat_sens75": -1 if p_res.y_hat_sens75 is None else int(p_res.y_hat_sens75),
                "tau_raw_0": tau_0,
                "tau_raw_sens75": tau_75,
                "platt_a": float(platt.a) if platt else float("nan"),
                "platt_c": float(platt.c) if platt else float("nan"),
                "gamma_star_tag": extra_tag,
                "mean_beta0": float(p_res.mean_beta0) if p_res.mean_beta0 is not None else float("nan"),
                "inference_ms": float(p_res.inference_ms),
            }
        )
        if not p_res.is_abstained:
            gene_attrs = p_res.gene_attributions
            gene_weights = p_res.gene_weights
            if (
                (gene_attrs is None or gene_weights is None)
                and model_name == "PairedMLP"
                and representation.startswith("PCA")
                and p_res.bag_key in bag_by_key
            ):
                gw_mlp, ga_mlp = compute_paired_mlp_pca_gene_attribution(predictor, bag_by_key[p_res.bag_key])
                if gw_mlp and ga_mlp:
                    gene_weights = gw_mlp
                    gene_attrs = ga_mlp
            if gene_attrs is not None and gene_weights is not None:
                for g in sorted(gene_attrs.keys()):
                    gene_rows.append(
                        {
                            "protocol": protocol,
                            "outer_fold": ofold,
                            "lineage": lineage,
                            "representation": representation,
                            "model_name": model_name,
                            "bag_key": p_res.bag_key,
                            "donor_uid": p_res.donor_uid,
                            "tissue_type": p_res.tissue_type,
                            "gene": g,
                            "operator_gene_weight": float(gene_weights[g]),
                            "gene_attribution": float(gene_attrs[g]),
                        }
                    )


def run_gpu_baselines_shard(
    work_root: Path,
    output_dir: Path,
    *,
    groups: Sequence[str] = ("stepwise_mil", "mixmil", "hacta", "scmild"),
    protocols: Sequence[str] = ALL_PROTOCOLS,
    representations: Sequence[str] = ("PCA-32", "scGPT-512"),
    device_str: str = "cuda:0",
    session_name: str = "crlm-g4-1",
    bundle_tar: Optional[Path] = None,
    parity_ref_npz: Optional[Path] = None,
    bundle_sha256: str = "",
    parity_ref_npz_sha256: str = "",
    n_steps: int = REQUIRED_PRODUCTION_N_STEPS,
    batch_size: int = 32,
    allow_local_test_paths: bool = False,
) -> Dict[str, Any]:
    """Execute heavy GPU M4 Tier-2 model groups strictly on the Dev-only bundle with LOCO cold-cache isolation."""
    t_start = time.perf_counter()
    root = work_root.resolve()
    out_dir = output_dir.resolve()

    # 1. Enforce strict cloud boundary & firewall write checks BEFORE creating out_dir or touching any file!
    paths_to_check: List[Path] = []
    if bundle_tar is not None:
        paths_to_check.append(bundle_tar.resolve())
    if parity_ref_npz is not None:
        paths_to_check.append(parity_ref_npz.resolve())
    expected_out_files = [
        out_dir / "gpu_outer_predictions.parquet",
        out_dir / "gpu_gene_attributions.parquet",
        out_dir / "gpu_efficiency_ledger.csv",
        out_dir / "scmild_attribution_stability.csv",
        out_dir / "gpu_shard_manifest.json",
    ]
    _assert_colab_path_boundary(
        paths_to_check,
        work_root=root,
        write_paths=[out_dir, *expected_out_files],
        allow_local_test_paths=allow_local_test_paths,
        check_clean_work_root=True,
    )

    if int(n_steps) < 1:
        raise ValueError(f"n_steps must be >= 1, got {n_steps}")
    if not allow_local_test_paths and int(n_steps) != REQUIRED_PRODUCTION_N_STEPS:
        raise ValueError(
            f"PRODUCTION TRAINING BUDGET VIOLATION: required fixed n_steps={REQUIRED_PRODUCTION_N_STEPS}, got {n_steps}!"
        )

    # 2. Cryptographically compute & verify bundle tar, non-cohort extracted files, and physical parity_ref_npz on disk;
    #    defer per-library M1/M2 payload SHA-256 verification to DonorScopedBagStore so held-out LOCO matrices
    #    are NEVER opened before fit(T)!
    computed_bundle_sha, computed_payload_sha, deferred_file_shas = _verify_extracted_bundle_identity(
        root,
        bundle_tar=bundle_tar,
        expected_bundle_sha256=bundle_sha256,
        allow_local_test_paths=allow_local_test_paths,
        defer_cohort_payload_files=True,
    )
    ref_candidate = parity_ref_npz.resolve() if parity_ref_npz is not None else (root / "parity_ref_cpu.npz").resolve()
    computed_ref_sha = ""
    if ref_candidate.is_file():
        if not ref_candidate.is_relative_to(root):
            raise RuntimeError(f"CLOUD BOUNDARY ABORT: parity_ref_npz={ref_candidate} escapes work_root={root}")
        computed_ref_sha = _sha256_regular_file(ref_candidate, repo_root=root)
    elif parity_ref_npz is not None or not allow_local_test_paths:
        raise FileNotFoundError(
            f"Mandatory physical parity reference NPZ missing on disk for digest verification: {ref_candidate}"
        )
    if parity_ref_npz_sha256:
        if len(parity_ref_npz_sha256) != 64:
            raise ValueError(f"Invalid parity_ref_npz_sha256 length: {parity_ref_npz_sha256!r}")
        if not computed_ref_sha:
            raise RuntimeError(
                "Refusing to accept caller-supplied parity_ref_npz_sha256 without verifying physical parity_ref_cpu.npz on disk!"
            )
        if computed_ref_sha != parity_ref_npz_sha256:
            raise RuntimeError(
                f"Physical parity_ref_npz SHA-256 mismatch: on_disk={computed_ref_sha} != expected={parity_ref_npz_sha256}"
            )

    fp32_state = enforce_strict_cuda_non_tf32()
    if device_str.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Requested device={device_str} but torch.cuda.is_available() is False!")

    out_dir.mkdir(parents=True, exist_ok=True)

    splits_path = root / "artifacts" / "m1" / "donor_splits.json"
    with guarded_open(splits_path, "rb", stage=STAGE_NAME, repo_root=root, compute_sha256=True) as fh:
        splits = json.loads(fh.read().decode("utf-8"))

    # Lazy donor-scoped bag store: reads ONLY lineage_bags_index.parquet upfront & lazily verifies opened library SHAs!
    bag_store = DonorScopedBagStore(root, stage=STAGE_NAME, expected_file_shas=deferred_file_shas)

    # Static subpopulation config & G_gate for scMILD frozen Kleene subpopulation attribution stability
    subpop_cfg = load_frozen_subpop_config(root, stage=STAGE_NAME) if "scmild" in groups else None
    gate_axis_genes: Optional[List[str]] = None
    if "scmild" in groups:
        with guarded_open(root / "configs" / "gate_axis_g_gate.txt", "rb", stage=STAGE_NAME, repo_root=root, compute_sha256=True) as fh:
            gate_axis_genes = [ln.strip() for ln in fh.read().decode("utf-8").splitlines() if ln.strip()]

    need_scgpt = any(r.startswith("scGPT") for r in representations) and any(
        g in groups for g in ("stepwise_mil", "mixmil", "hacta")
    )
    scgpt_enc: Optional[ScGPTDeterministicEncoder] = None
    mmap_cache: Optional[LazyMmapEmbeddingCache] = None
    pan_mmap_cache: Optional[LazyMmapEmbeddingCache] = None
    if need_scgpt:
        pdir = root / "artifacts" / "v2_cache" / "pretrained" / "scgpt_human"
        scgpt_enc = ScGPTDeterministicEncoder.from_pretrained_dir(
            pdir, device=device_str, stage=STAGE_NAME, repo_root=root, batch_size=batch_size
        )
        mmap_cache = LazyMmapEmbeddingCache(
            root / "artifacts" / "v2_cache" / "mmap_embeddings",
            stage=STAGE_NAME,
            repo_root=root,
        )
        # Dedicated PanImmune mmap store so read-only Tier-1 mmap_embeddings/ is NEVER mutated or bulk-copied!
        pan_mmap_cache = LazyMmapEmbeddingCache(
            root / "artifacts" / "v2_cache" / "tier2_panimmune_mmap",
            stage=STAGE_NAME,
            repo_root=root,
        )

    pred_rows: List[Dict[str, Any]] = []
    gene_rows: List[Dict[str, Any]] = []
    eff_rows: List[Dict[str, Any]] = []
    scmild_stab_rows: List[Dict[str, Any]] = []
    pca_fold_cache: Dict[Tuple[str, ...], Any] = {}

    def _record_eff(
        protocol: str,
        ofold: str,
        lin: str,
        rep: str,
        mname: str,
        predictor: Any,
        fit_sec: float,
        te_preds: Sequence[Any],
        extra_tag: str = "",
    ) -> None:
        platt = getattr(predictor, "platt", None)
        eff_rows.append(
            {
                "protocol": protocol,
                "outer_fold": ofold,
                "lineage": lin,
                "representation": rep,
                "model_name": mname,
                "status": str(predictor.status),
                "execution_backend": f"{session_name}:{device_str}",
                "fit_seconds": round(float(fit_sec), 4),
                "mean_inference_ms": round(float(np.mean([p.inference_ms for p in te_preds])), 4) if te_preds else float("nan"),
                "trainable_params_per_member": int(getattr(predictor, "trainable_params_per_member", 0)),
                "peak_cpu_rss_mib": _peak_cpu_rss_mib(),
                "peak_gpu_alloc_mib": _peak_gpu_mib(device_str),
                "hyperparam_tag": extra_tag,
                "platt_a": float(platt.a) if platt else float("nan"),
                "platt_c": float(platt.c) if platt else float("nan"),
                "tau_raw_sens75": float(getattr(predictor, "tau_raw_sens75", float("nan"))),
                "oof_achieved_sens75": float(getattr(predictor, "oof_achieved_sens75", float("nan"))),
            }
        )

    def _warm_pan_subset_for_inner_axes(
        pan_subset: Sequence[BagExpressionInput],
        donor_subset: Sequence[str],
        axes_to_warm: Sequence[Tuple[Tuple[str, ...], str]],
    ) -> None:
        if scgpt_enc is None or pan_mmap_cache is None or not pan_subset:
            return
        lin_sub = {lin: bag_store.load_lineage_bags_for_donors(lin, donor_subset) for lin in CANONICAL_LINEAGES}
        for ax_g, ax_sha in axes_to_warm:
            warm_pan_immune_scgpt_cache(
                pan_subset,
                lin_sub,
                train_axis_genes=ax_g,
                train_axis_k_sha=ax_sha,
                encoder=scgpt_enc,
                mmap_cache=pan_mmap_cache,
                tier1_mmap_cache=mmap_cache,
            )

    # ------------------------------------------------------------------
    # Protocol-level Phase A (ALL fits across requested groups/lineages/folds FIRST -> 0 target-cohort touches!)
    # followed strictly by Phase B (test_donors load & predict_bags ONLY after 100% of fits complete!)
    # ------------------------------------------------------------------
    for protocol in protocols:
        outer_tasks = _protocol_outer_tasks(splits, protocol)
        phase_b_queue: List[Dict[str, Any]] = []

        # === PHASE A: Pure Training-Set Fits ONLY (`train_donors` ONLY!) ===
        if "stepwise_mil" in groups:
            for rep in representations:
                for lin in CANONICAL_LINEAGES:
                    for mname in STEPWISE_LINEAGE_MODELS:
                        t0_c = time.perf_counter()
                        for task in outer_tasks:
                            ofold = task["outer_fold"]
                            tr_donors, te_donors = task["train_donors"], task["test_donors"]
                            assert not (set(tr_donors) & set(te_donors))
                            tr_bags = bag_store.load_lineage_bags_for_donors(lin, tr_donors)
                            t_f = time.perf_counter()
                            predictor = fit(
                                tr_bags,
                                model_name=mname,
                                representation=rep,
                                inner_splits=task["inner_splits"],
                                scgpt_encoder=scgpt_enc if rep.startswith("scGPT") else None,
                                mmap_cache=mmap_cache if rep.startswith("scGPT") else None,
                                pca_fold_cache=pca_fold_cache if rep.startswith("PCA") else None,
                                n_steps=n_steps,
                                train_device=device_str,
                            )
                            fit_sec = time.perf_counter() - t_f
                            phase_b_queue.append(
                                {
                                    "kind": "stepwise_lin",
                                    "ofold": ofold,
                                    "lin": lin,
                                    "rep": rep,
                                    "mname": mname,
                                    "te_donors": te_donors,
                                    "predictor": predictor,
                                    "fit_sec": fit_sec,
                                    "tag": predictor.gamma_star.tag() if predictor.gamma_star else "",
                                }
                            )
                        print(f"[Colab-GPU PhaseA] {protocol:15s} | {lin:9s} | {rep:9s} | {mname:21s} | {time.perf_counter()-t0_c:5.1f}s", flush=True)

                t0_c = time.perf_counter()
                for task in outer_tasks:
                    ofold = task["outer_fold"]
                    tr_donors, te_donors = task["train_donors"], task["test_donors"]
                    assert not (set(tr_donors) & set(te_donors))
                    tr_bags = bag_store.load_pan_immune_bags_for_donors(tr_donors)

                    inner_axes: List[Tuple[Tuple[str, ...], str]] = []
                    if rep.startswith("scGPT"):
                        seen_ax: set[str] = set()
                        tr_set = set(tr_donors)
                        for tr_in, _ in task["inner_splits"]:
                            tr_in_set = set(tr_in) & tr_set
                            sub_tr_pan = [b for b in tr_bags if b.donor_uid in tr_in_set]
                            if not sub_tr_pan:
                                continue
                            ax_g, ax_sha = compute_inner_fold_train_axis(sub_tr_pan)
                            if ax_sha not in seen_ax:
                                seen_ax.add(ax_sha)
                                inner_axes.append((ax_g, ax_sha))
                        _warm_pan_subset_for_inner_axes(tr_bags, tr_donors, inner_axes)

                    t_f = time.perf_counter()
                    predictor = fit(
                        tr_bags,
                        model_name=PAN_IMMUNE_MODEL,
                        representation=rep,
                        inner_splits=task["inner_splits"],
                        scgpt_encoder=scgpt_enc if rep.startswith("scGPT") else None,
                        mmap_cache=pan_mmap_cache if rep.startswith("scGPT") else None,
                        pca_fold_cache=pca_fold_cache if rep.startswith("PCA") else None,
                        n_steps=n_steps,
                        train_device=device_str,
                    )
                    fit_sec = time.perf_counter() - t_f
                    phase_b_queue.append(
                        {
                            "kind": "pan_immune",
                            "ofold": ofold,
                            "lin": "PanImmune",
                            "rep": rep,
                            "mname": PAN_IMMUNE_MODEL,
                            "te_donors": te_donors,
                            "inner_axes": inner_axes,
                            "predictor": predictor,
                            "fit_sec": fit_sec,
                            "tag": predictor.gamma_star.tag() if predictor.gamma_star else "",
                        }
                    )
                print(f"[Colab-GPU PhaseA] {protocol:15s} | PanImmune | {rep:9s} | {PAN_IMMUNE_MODEL:21s} | {time.perf_counter()-t0_c:5.1f}s", flush=True)

        if "mixmil" in groups:
            for rep in representations:
                for lin in CANONICAL_LINEAGES:
                    t0_c = time.perf_counter()
                    for task in outer_tasks:
                        ofold = task["outer_fold"]
                        tr_donors, te_donors = task["train_donors"], task["test_donors"]
                        tr_bags = bag_store.load_lineage_bags_for_donors(lin, tr_donors)
                        t_f = time.perf_counter()
                        predictor = fit_mixmil_predictor(
                            tr_bags,
                            representation=rep,
                            inner_splits=task["inner_splits"],
                            scgpt_encoder=scgpt_enc if rep.startswith("scGPT") else None,
                            mmap_cache=mmap_cache if rep.startswith("scGPT") else None,
                            pca_fold_cache=pca_fold_cache if rep.startswith("PCA") else None,
                            n_steps=n_steps,
                            train_device=device_str,
                        )
                        fit_sec = time.perf_counter() - t_f
                        phase_b_queue.append(
                            {
                                "kind": "lineage_other",
                                "ofold": ofold,
                                "lin": lin,
                                "rep": rep,
                                "mname": "MixMIL",
                                "te_donors": te_donors,
                                "predictor": predictor,
                                "fit_sec": fit_sec,
                                "tag": f"kl={predictor.best_kl_weight:g}",
                            }
                        )
                    print(f"[Colab-GPU PhaseA] {protocol:15s} | {lin:9s} | {rep:9s} | {'MixMIL':21s} | {time.perf_counter()-t0_c:5.1f}s", flush=True)

        if "hacta" in groups:
            for rep in representations:
                for lin in CANONICAL_LINEAGES:
                    for mname in HACTA_MODEL_NAMES:
                        t0_c = time.perf_counter()
                        for task in outer_tasks:
                            ofold = task["outer_fold"]
                            tr_donors, te_donors = task["train_donors"], task["test_donors"]
                            tr_bags = bag_store.load_lineage_bags_for_donors(lin, tr_donors)
                            t_f = time.perf_counter()
                            predictor = fit_hacta_predictor(
                                tr_bags,
                                model_name=mname,
                                representation=rep,
                                inner_splits=task["inner_splits"],
                                scgpt_encoder=scgpt_enc if rep.startswith("scGPT") else None,
                                mmap_cache=mmap_cache if rep.startswith("scGPT") else None,
                                pca_fold_cache=pca_fold_cache if rep.startswith("PCA") else None,
                                n_steps=n_steps,
                                train_device=device_str,
                            )
                            fit_sec = time.perf_counter() - t_f
                            phase_b_queue.append(
                                {
                                    "kind": "lineage_other",
                                    "ofold": ofold,
                                    "lin": lin,
                                    "rep": rep,
                                    "mname": mname,
                                    "te_donors": te_donors,
                                    "predictor": predictor,
                                    "fit_sec": fit_sec,
                                    "tag": f"l2={predictor.best_lambda_l2:g}",
                                }
                            )
                        print(f"[Colab-GPU PhaseA] {protocol:15s} | {lin:9s} | {rep:9s} | {mname:21s} | {time.perf_counter()-t0_c:5.1f}s", flush=True)

        if "scmild" in groups and protocol in {"Dev245_5Fold", "JointDev_5Fold"}:
            mname_sm = SCMILD_RAW_COUNT_MODEL if protocol == "Dev245_5Fold" else SCMILD_CONTINUOUS_MODEL
            for lin in CANONICAL_LINEAGES:
                t0_c = time.perf_counter()
                for task in outer_tasks:
                    ofold = task["outer_fold"]
                    tr_donors, te_donors = task["train_donors"], task["test_donors"]
                    tr_bags = bag_store.load_lineage_bags_for_donors(lin, tr_donors)
                    t_f = time.perf_counter()
                    predictor = fit_scmild_predictor(
                        tr_bags,
                        model_name=mname_sm,
                        protocol=protocol,
                        inner_splits=task["inner_splits"],
                        train_device=device_str,
                        subpop_cfg=subpop_cfg,
                        gate_axis_genes=gate_axis_genes,
                    )
                    fit_sec = time.perf_counter() - t_f
                    phase_b_queue.append(
                        {
                            "kind": "scmild",
                            "ofold": ofold,
                            "lin": lin,
                            "rep": predictor.representation,
                            "mname": predictor.model_name,
                            "te_donors": te_donors,
                            "predictor": predictor,
                            "fit_sec": fit_sec,
                            "tag": predictor.representation,
                        }
                    )
                print(f"[Colab-GPU PhaseA] {protocol:15s} | {lin:9s} | {mname_sm:26s} | {time.perf_counter()-t0_c:5.1f}s", flush=True)

        # === PHASE B: Held-Out Target/Test Evaluation ONLY AFTER 100% of Protocol Fits Finished! ===
        for item in phase_b_queue:
            kind = item["kind"]
            ofold = item["ofold"]
            lin = item["lin"]
            rep = item["rep"]
            mname = item["mname"]
            te_donors = item["te_donors"]
            predictor = item["predictor"]
            fit_sec = item["fit_sec"]
            tag = item["tag"]

            if kind == "stepwise_lin":
                te_bags = bag_store.load_lineage_bags_for_donors(lin, te_donors)
                te_preds = predictor.predict_bags(
                    te_bags,
                    scgpt_encoder=scgpt_enc if rep.startswith("scGPT") else None,
                    mmap_cache=mmap_cache if rep.startswith("scGPT") else None,
                    compute_gene_attribution=rep.startswith("PCA"),
                )
                _append_pred_and_gene_rows(
                    pred_rows, gene_rows, protocol=protocol, ofold=ofold, lineage=lin,
                    representation=rep, model_name=mname, te_preds=te_preds,
                    predictor=predictor, te_bags=te_bags, extra_tag=tag,
                )
                _record_eff(protocol, ofold, lin, rep, mname, predictor, fit_sec, te_preds, tag)
            elif kind == "pan_immune":
                te_bags = bag_store.load_pan_immune_bags_for_donors(te_donors)
                if rep.startswith("scGPT") and item["inner_axes"]:
                    _warm_pan_subset_for_inner_axes(te_bags, te_donors, item["inner_axes"])
                te_preds = predictor.predict_bags(
                    te_bags,
                    scgpt_encoder=scgpt_enc if rep.startswith("scGPT") else None,
                    mmap_cache=pan_mmap_cache if rep.startswith("scGPT") else None,
                    compute_gene_attribution=rep.startswith("PCA"),
                )
                _append_pred_and_gene_rows(
                    pred_rows, gene_rows, protocol=protocol, ofold=ofold, lineage="PanImmune",
                    representation=rep, model_name=PAN_IMMUNE_MODEL, te_preds=te_preds,
                    predictor=predictor, te_bags=te_bags, extra_tag=tag,
                )
                _record_eff(protocol, ofold, "PanImmune", rep, PAN_IMMUNE_MODEL, predictor, fit_sec, te_preds, tag)
            elif kind == "lineage_other":
                te_bags = bag_store.load_lineage_bags_for_donors(lin, te_donors)
                te_preds = predictor.predict_bags(
                    te_bags,
                    scgpt_encoder=scgpt_enc if rep.startswith("scGPT") else None,
                    mmap_cache=mmap_cache if rep.startswith("scGPT") else None,
                )
                _append_pred_and_gene_rows(
                    pred_rows, gene_rows, protocol=protocol, ofold=ofold, lineage=lin,
                    representation=rep, model_name=mname, te_preds=te_preds,
                    predictor=predictor, extra_tag=tag,
                )
                _record_eff(protocol, ofold, lin, rep, mname, predictor, fit_sec, te_preds, tag)
            elif kind == "scmild":
                te_bags = bag_store.load_lineage_bags_for_donors(lin, te_donors)
                te_preds = predictor.predict_bags(te_bags)
                _append_pred_and_gene_rows(
                    pred_rows, gene_rows, protocol=protocol, ofold=ofold, lineage=lin,
                    representation=rep, model_name=mname, te_preds=te_preds,
                    predictor=predictor, extra_tag=tag,
                )
                _record_eff(protocol, ofold, lin, rep, mname, predictor, fit_sec, te_preds, tag)
                for stab_rec in predictor.last_attr_stability_records:
                    scmild_stab_rows.append({"protocol": protocol, "outer_fold": ofold, **stab_rec})

    gc.collect()
    if device_str.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()

    preds_df = pd.DataFrame(pred_rows)
    gene_df = pd.DataFrame(
        gene_rows,
        columns=[
            "protocol", "outer_fold", "lineage", "representation", "model_name",
            "bag_key", "donor_uid", "tissue_type", "gene", "operator_gene_weight", "gene_attribution",
        ],
    )
    eff_df = pd.DataFrame(eff_rows)
    stab_df = pd.DataFrame(scmild_stab_rows)

    preds_p = validate_path_access(out_dir / "gpu_outer_predictions.parquet", stage=STAGE_NAME, mode="wb", repo_root=root)
    genes_p = validate_path_access(out_dir / "gpu_gene_attributions.parquet", stage=STAGE_NAME, mode="wb", repo_root=root)
    eff_p = validate_path_access(out_dir / "gpu_efficiency_ledger.csv", stage=STAGE_NAME, mode="wb", repo_root=root)
    stab_p = validate_path_access(out_dir / "scmild_attribution_stability.csv", stage=STAGE_NAME, mode="wb", repo_root=root)
    preds_df.to_parquet(preds_p, index=False)
    gene_df.to_parquet(genes_p, index=False)
    eff_df.to_csv(eff_p, index=False)
    stab_df.to_csv(stab_p, index=False)

    is_cuda = device_str.startswith("cuda") and torch.cuda.is_available()
    manifest = {
        "schema_version": "2.7.0",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "session_name": session_name,
        "device": device_str,
        "gpu_name": torch.cuda.get_device_name(0) if is_cuda else "cpu",
        "bundle_sha256": computed_bundle_sha,
        "payload_manifest_sha256": computed_payload_sha,
        "parity_ref_npz_sha256": computed_ref_sha,
        "n_steps": int(n_steps),
        "batch_size": int(batch_size),
        "fp32_config": fp32_state,
        "groups": list(groups),
        "protocols": list(protocols),
        "representations": list(representations),
        "wall_seconds": round(time.perf_counter() - t_start, 2),
        "peak_cpu_rss_mib": _peak_cpu_rss_mib(),
        "peak_gpu_alloc_mib": _peak_gpu_mib(device_str),
        "n_prediction_rows": int(len(preds_df)),
        "n_gene_attribution_rows": int(len(gene_df)),
        "n_efficiency_rows": int(len(eff_df)),
        "n_scmild_stability_rows": int(len(stab_df)),
        "files": {
            "gpu_outer_predictions.parquet": _sha256_regular_file(preds_p, repo_root=root),
            "gpu_gene_attributions.parquet": _sha256_regular_file(genes_p, repo_root=root),
            "gpu_efficiency_ledger.csv": _sha256_regular_file(eff_p, repo_root=root),
            "scmild_attribution_stability.csv": _sha256_regular_file(stab_p, repo_root=root),
        },
    }
    man_p = out_dir / "gpu_shard_manifest.json"
    with guarded_open(man_p, "w", stage=STAGE_NAME, repo_root=root, encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)
        fh.write("\n")
    print(f"[Colab-GPU] COMPLETE in {manifest['wall_seconds']}s | pred_rows={len(preds_df)} | gene_rows={len(gene_df)}", flush=True)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Colab GPU worker for M4 Tier-2 & FP32 parity proof.")
    parser.add_argument(
        "--mode",
        choices=["parity-ref-cpu", "parity-probe-gpu", "merge-parity-reports", "run-gpu-baselines"],
        required=True,
    )
    parser.add_argument("--work-root", type=Path, default=COLAB_CONFINED_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--ref-npz", type=Path, default=None)
    parser.add_argument("--bundle-tar", type=Path, default=None)
    parser.add_argument("--parity-ref-npz", type=Path, default=None)
    parser.add_argument("--in-report", action="append", type=Path, default=None)
    parser.add_argument("--report-out", type=Path, default=None)
    parser.add_argument("--session-name", default="crlm-g4-1")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--bundle-sha256", default="")
    parser.add_argument("--parity-ref-sha256", default="")
    parser.add_argument("--groups", nargs="+", default=["stepwise_mil", "mixmil", "hacta", "scmild"])
    parser.add_argument("--protocols", nargs="+", default=list(ALL_PROTOCOLS))
    parser.add_argument("--representations", nargs="+", default=["PCA-32", "scGPT-512"])
    parser.add_argument("--n-steps", type=int, default=REQUIRED_PRODUCTION_N_STEPS)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--allow-local-test-paths",
        action="store_true",
        help="Explicit opt-in for local CPU unit tests outside /content/crlm_v2.",
    )
    args = parser.parse_args()

    if args.mode == "parity-ref-cpu":
        if args.ref_npz is None:
            raise ValueError("--ref-npz is required for --mode parity-ref-cpu")
        ref_repo = args.work_root if args.work_root != COLAB_CONFINED_ROOT else Path(__file__).resolve().parents[1]
        run_parity_ref_cpu(args.ref_npz, repo_root=ref_repo)
        return 0

    if args.mode == "parity-probe-gpu":
        if args.ref_npz is None or args.report_out is None:
            raise ValueError("--ref-npz and --report-out are required for --mode parity-probe-gpu")
        run_parity_probe_gpu(
            args.ref_npz,
            args.report_out,
            work_root=args.work_root,
            bundle_tar=args.bundle_tar,
            expected_bundle_sha256=args.bundle_sha256,
            session_name=args.session_name,
            device_str=args.device,
            allow_local_test_paths=bool(args.allow_local_test_paths),
        )
        return 0

    if args.mode == "merge-parity-reports":
        if not args.in_report or args.report_out is None:
            raise ValueError("--in-report and --report-out are required for --mode merge-parity-reports")
        merge_parity_reports(
            args.in_report,
            args.report_out,
            work_root=args.work_root,
            allow_local_test_paths=bool(args.allow_local_test_paths),
        )
        return 0

    if args.output_dir is None:
        raise ValueError("--output-dir is required for --mode run-gpu-baselines")
    run_gpu_baselines_shard(
        args.work_root,
        args.output_dir,
        groups=args.groups,
        protocols=args.protocols,
        representations=args.representations,
        device_str=args.device,
        session_name=args.session_name,
        bundle_tar=args.bundle_tar,
        parity_ref_npz=args.parity_ref_npz or args.ref_npz,
        bundle_sha256=args.bundle_sha256,
        parity_ref_npz_sha256=args.parity_ref_sha256,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        allow_local_test_paths=bool(args.allow_local_test_paths),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Remote Colab GPU (`G4` RTX PRO 6000 Blackwell) Worker for Post-Freeze M6 External scGPT-512 Encoding & Inference.

Implements V2.7 Master Specification §1.3, §4.1 & Cloud Anti-Leakage & Determinism Protocol:
1. MANDATORY Cryptographic Freeze & Boundary Verification BEFORE ANY external data read:
   - Calls `crlm_v2.infra.firewall.validate_freeze_lock(work_root)` FIRST!
   - Strictly rejects any presence of `GSE335552` (Xenium spatial cohort stays sealed until M7!) or `.git/`!
   - Confines ALL Colab worker paths AND nested manifest relative paths (`meta_rel_path`, `matrix_rel_path`,
     `bundle_rel_dir`) strictly under `/content/crlm_v2` (`--allow-local-test-paths` is explicit test-only).
   - Validates all write destinations via `validate_path_access` BEFORE `mkdir()`.
2. Mandatory non-TF32 FP32 eval contract on EVERY execution:
   - `torch.backends.cuda.matmul.allow_tf32 = False`
   - `torch.backends.cudnn.allow_tf32 = False`
   - `torch.set_float32_matmul_precision("highest")`
   - `float32`, `model.eval()`, `requires_grad_(False)`, `torch.inference_mode()`
3. Real Frozen `scGPT-512` + Deployed `PredictorT` Parity Gate (`< 1e-5` & `0.0` repeat):
   - Sends a fixed deterministic synthetic raw-count `BagExpressionInput` through the ACTUAL frozen
     `ScGPTDeterministicEncoder` (tokenization, PCG64 binning, `<cls>` Transformer forward) AND actual
     deployed M5 `scGPT-512` bundles!
   - `encode-and-infer` REQUIRES a passing `parity_report_json` cryptographically bound to the exact
     `FREEZE_LOCK.json`, `deployed_models_manifest.json`, `scgpt` checkpoint, and bundle archive!
4. Matches index row vs decoded `.meta.json` (`bag_key`, `cohort_id`, `donor_uid`, `tissue_type`,
   `lesion_uid`, `library_uid`, `lineage`, `mask_mode`, `organ_code`, `stimulation_condition`) BEFORE
   loading `.matrix.npz`, and binds all digests in `m6_scgpt_colab_worker_report.json`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import resource
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

_REPO_ROOT_PATH = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT_PATH) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT_PATH))

import numpy as np
import pandas as pd
import psutil
import scipy.sparse as sp
import torch

from crlm_v2.cli.predict_cli import load_predictor_bundle
from crlm_v2.encoders.fold_pca import BagExpressionInput
from crlm_v2.encoders.lazy_mmap_cache import LazyMmapEmbeddingCache
from crlm_v2.encoders.scgpt_deterministic import (
    SCGPT_MIN_VOCAB_GENES,
    ScGPTDeterministicEncoder,
)
from crlm_v2.freeze.freeze_lock_builder import verify_m6_unsealing_bound_inputs
from crlm_v2.infra.determinism import (
    configure_deterministic_fp32,
    make_numpy_rng,
)
from crlm_v2.infra.firewall import (
    M6_ALLOWED_EXTERNAL_COHORTS,
    M7_ONLY_EXTERNAL_COHORTS,
    guarded_open,
    validate_freeze_lock,
    validate_path_access,
)
from crlm_v2.infra.provenance import ProvenanceDAG


STAGE_NAME = "M6"
COLAB_CONFINED_ROOT = Path("/content/crlm_v2")
PARITY_MAX_ABS_TOL: float = 1e-5
BUNDLE_MANIFEST_REL_CANDIDATES: Tuple[str, ...] = (
    "artifacts/m6_unsealed_staging/primary/m6_colab_bundle_payload_manifest.json",
    "artifacts/m6_unsealed_staging/m6_colab_bundle_payload_manifest.json",
)
WORKER_PREDICTION_COLUMNS: Tuple[str, ...] = (
    "protocol",
    "representation",
    "model_name",
    "lineage",
    "bag_key",
    "cohort_id",
    "donor_uid",
    "tissue_type",
    "organ_code",
    "stimulation_condition",
    "mask_mode",
    "lesion_uid",
    "library_uid",
    "is_m2_eligible",
    "is_abstained",
    "abstain_reason",
    "s_bar",
    "p_T",
    "y_hat_0",
    "y_hat_sens75",
    "tau_raw_0",
    "tau_raw_sens75",
    "inference_ms",
)


def enforce_strict_cuda_non_tf32() -> Dict[str, Any]:
    """Disable TF32 on CUDA matmul & cuDNN and lock highest FP32 precision."""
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


def _peak_cpu_rss_mib() -> float:
    ru_max = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    cur_rss = float(psutil.Process(os.getpid()).memory_info().rss) / (1024.0 * 1024.0)
    return round(max(ru_max, cur_rss), 2)


def _reset_gpu_peak_stats(device_str: str) -> None:
    if device_str.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(torch.device(device_str))


def _peak_gpu_mib(device_str: str) -> Optional[float]:
    if device_str.startswith("cuda") and torch.cuda.is_available():
        return round(float(torch.cuda.max_memory_allocated(torch.device(device_str))) / (1024.0 * 1024.0), 2)
    return None


def _sha256_guarded(path: Path, *, repo_root: Path, stage: str = STAGE_NAME) -> str:
    h = hashlib.sha256()
    with guarded_open(path, "rb", stage=stage, repo_root=repo_root.resolve(), compute_sha256=False) as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _resolve_contained_rel_path(
    rel_str: str,
    *,
    work_root: Path,
    allowed_parent: Optional[Path] = None,
    allow_local_test_paths: bool = False,
    label: str = "manifest_path",
) -> Path:
    """Require a clean relative path with zero `..` or `GSE335552` segments contained inside `work_root`."""
    s = str(rel_str).strip()
    if not s:
        raise RuntimeError(f"CLOUD BOUNDARY ABORT: empty {label}!")
    rel_p = Path(s)
    if rel_p.is_absolute() or ".." in rel_p.parts:
        raise RuntimeError(f"CLOUD BOUNDARY ABORT: escaping or absolute {label}={s!r}!")
    for m7_cohort in M7_ONLY_EXTERNAL_COHORTS:
        if m7_cohort in rel_p.parts:
            raise RuntimeError(f"ANTI-LEAKAGE ABORT: M7-only cohort '{m7_cohort}' in {label}={s!r}!")
    wroot = work_root.resolve()
    resolved = (wroot / rel_p).resolve()
    if not resolved.is_relative_to(wroot):
        raise RuntimeError(f"CLOUD BOUNDARY ABORT: {label}={resolved} escapes work_root={wroot}!")
    if allowed_parent is not None and not resolved.is_relative_to(allowed_parent.resolve()):
        raise RuntimeError(
            f"CLOUD BOUNDARY ABORT: {label}={resolved} escapes required directory {allowed_parent.resolve()}!"
        )
    if not allow_local_test_paths and not resolved.is_relative_to(COLAB_CONFINED_ROOT):
        raise RuntimeError(f"CLOUD BOUNDARY ABORT: {label}={resolved} escapes {COLAB_CONFINED_ROOT}!")
    return resolved


def assert_m6_colab_boundary_and_freeze_lock(
    paths_to_check: Sequence[Path],
    *,
    work_root: Path,
    write_paths: Sequence[Path] = (),
    allow_local_test_paths: bool = False,
    require_freeze_lock: bool = True,
) -> Optional[Dict[str, Any]]:
    """Enforce M6 stage, `/content/crlm_v2` confinement, zero `GSE335552`/`.git/`, write firewall, AND `FREEZE_LOCK.json` + 6 bound inputs!"""
    wroot = work_root.resolve()
    env_stage = os.environ.get("CRLM_SANDBOX_STAGE", "").strip()
    env_active = os.environ.get("CRLM_SANDBOX_ACTIVE", "").strip()
    if env_stage and env_stage != STAGE_NAME:
        raise RuntimeError(
            f"CLOUD BOUNDARY ABORT: M6 Colab worker requires stage='M6', got CRLM_SANDBOX_STAGE={env_stage!r}!"
        )
    if not allow_local_test_paths and (env_active != "1" or env_stage != STAGE_NAME):
        raise RuntimeError(
            "CLOUD BOUNDARY ABORT: the M6 Colab worker requires an active M6 stage."
        )

    if (wroot / ".git").exists():
        raise RuntimeError(f"ANTI-LEAKAGE ABORT: .git/ detected in M6 Colab worker root {wroot}!")

    for m7_cohort in sorted(M7_ONLY_EXTERNAL_COHORTS):
        if (wroot / "data" / "raw" / "vault_external" / m7_cohort).exists() or (wroot / "data" / "raw" / m7_cohort).exists():
            raise RuntimeError(
                f"ANTI-LEAKAGE ABORT: M7-only spatial cohort '{m7_cohort}' detected in M6 worker root {wroot}!"
            )

    if not allow_local_test_paths and not wroot.is_relative_to(COLAB_CONFINED_ROOT):
        raise RuntimeError(f"CLOUD BOUNDARY ABORT: work_root={wroot} escapes confined root {COLAB_CONFINED_ROOT}!")

    for p in (*paths_to_check, *write_paths):
        rp = p.resolve()
        if not rp.is_relative_to(wroot):
            raise RuntimeError(f"CLOUD BOUNDARY ABORT: path={rp} escapes work_root={wroot}!")
        if not allow_local_test_paths and not rp.is_relative_to(COLAB_CONFINED_ROOT):
            raise RuntimeError(f"CLOUD BOUNDARY ABORT: path={rp} escapes confined root {COLAB_CONFINED_ROOT}!")
        for m7_cohort in M7_ONLY_EXTERNAL_COHORTS:
            if m7_cohort in rp.parts:
                raise RuntimeError(f"ANTI-LEAKAGE ABORT: M7-only cohort '{m7_cohort}' referenced in path {rp}!")

    lock_payload: Optional[Dict[str, Any]] = None
    if require_freeze_lock:
        lock_payload = validate_freeze_lock(wroot)
        verify_m6_unsealing_bound_inputs(
            wroot,
            lock_payload,
            stage=STAGE_NAME,
            require_all_canonical_gating_files=not allow_local_test_paths,
        )

    for wp in write_paths:
        validate_path_access(wp.resolve(), stage=STAGE_NAME, mode="wb", repo_root=wroot)

    return lock_payload


def _verify_m6_bundle_identity(
    work_root: Path,
    *,
    bundle_tar: Optional[Path] = None,
    expected_bundle_sha256: str = "",
    allow_local_test_paths: bool = False,
) -> Tuple[str, str, Dict[Path, str]]:
    """Verify M6 Colab bundle tar & `m6_colab_bundle_payload_manifest.json` SHA-256 digests + archive membership (`P0-04`, `P0-08`)."""
    root = work_root.resolve()
    exp_sha_clean = str(expected_bundle_sha256).strip()
    if not allow_local_test_paths and len(exp_sha_clean) != 64:
        raise RuntimeError(
            "Production M6 Colab worker requires explicit 64-hex --expected-bundle-sha256 binding!"
        )

    pman_rel = BUNDLE_MANIFEST_REL_CANDIDATES[0]
    pman_p = root / pman_rel
    for cand_rel in BUNDLE_MANIFEST_REL_CANDIDATES:
        if (root / cand_rel).is_file():
            pman_rel = cand_rel
            pman_p = root / cand_rel
            break

    computed_payload_sha = ""
    verified_members: Dict[Path, str] = {}
    if pman_p.is_file():
        computed_payload_sha = _sha256_guarded(pman_p, repo_root=root)
        verified_members[pman_p.resolve()] = computed_payload_sha
        with guarded_open(pman_p, "rb", stage=STAGE_NAME, repo_root=root, compute_sha256=False) as fh:
            pman = json.loads(fh.read().decode("utf-8"))
        files_list = pman.get("files", [])
        if not isinstance(files_list, list) or not files_list:
            raise RuntimeError(f"Invalid empty files list in {pman_p}")
        for entry in files_list:
            rel_s = str(entry["path"])
            fp = _resolve_contained_rel_path(
                rel_s,
                work_root=root,
                allow_local_test_paths=allow_local_test_paths,
                label="payload_manifest_entry",
            )
            if not fp.is_file():
                raise FileNotFoundError(f"Extracted M6 bundle file missing: {fp}")
            act_sha = _sha256_guarded(fp, repo_root=root)
            exp_sha = str(entry["sha256"])
            if act_sha != exp_sha:
                raise RuntimeError(f"EXTRACTED M6 BUNDLE TAMPERED: {rel_s} actual={act_sha} != manifest={exp_sha}")
            verified_members[fp.resolve()] = act_sha
    elif not allow_local_test_paths:
        raise FileNotFoundError(
            f"Mandatory M6 bundle payload manifest missing under {root}: searched {BUNDLE_MANIFEST_REL_CANDIDATES}"
        )

    default_tar = (root / "artifacts" / "m6_unsealed_staging" / "m6_external_bundle.tar").resolve()
    if not default_tar.is_file() and (root / "m6_external_bundle.tar").is_file():
        default_tar = (root / "m6_external_bundle.tar").resolve()
    tar_cand = bundle_tar.resolve() if bundle_tar is not None else default_tar
    computed_tar_sha = ""
    if tar_cand.is_file():
        if not tar_cand.is_relative_to(root):
            raise RuntimeError(f"CLOUD BOUNDARY ABORT: bundle_tar={tar_cand} escapes work_root={root}")
        computed_tar_sha = _sha256_guarded(tar_cand, repo_root=root)
        if computed_payload_sha:
            with guarded_open(tar_cand, "rb", stage=STAGE_NAME, repo_root=root, compute_sha256=False) as tfh:
                with tarfile.open(fileobj=tfh, mode="r:*") as tf:
                    emb_member = None
                    for mem in tf.getmembers():
                        norm_n = mem.name.lstrip("./")
                        if norm_n == pman_rel:
                            emb_member = mem
                            break
                    if emb_member is None:
                        raise RuntimeError(f"ARCHIVE-TO-EXTRACTION MISMATCH: '{pman_rel}' missing inside {tar_cand}")
                    efh = tf.extractfile(emb_member)
                    if efh is None:
                        raise RuntimeError(f"ARCHIVE-TO-EXTRACTION MISMATCH: unreadable '{pman_rel}' inside {tar_cand}")
                    emb_sha = hashlib.sha256(efh.read()).hexdigest()
                    if emb_sha != computed_payload_sha:
                        raise RuntimeError(
                            f"ARCHIVE-TO-EXTRACTION MISMATCH: archive manifest sha={emb_sha} != extracted sha={computed_payload_sha}"
                        )
    elif bundle_tar is not None or not allow_local_test_paths:
        raise FileNotFoundError(f"Mandatory physical M6 Colab bundle archive missing: {tar_cand}")

    if exp_sha_clean:
        if len(exp_sha_clean) != 64 or not computed_tar_sha or computed_tar_sha != exp_sha_clean:
            raise RuntimeError(
                f"M6 bundle_tar SHA-256 mismatch: actual={computed_tar_sha!r}, expected={exp_sha_clean!r}"
            )
    return computed_tar_sha, computed_payload_sha, verified_members


def _build_deterministic_parity_probe_bag(
    vocab_genes_sorted: Sequence[str],
    *,
    lineage: str = "Myeloid",
    n_cells: int = 32,
) -> BagExpressionInput:
    """Build fixed deterministic synthetic raw-count bag spanning the encoder vocabulary."""
    rng = make_numpy_rng("m6_colab_fp32_parity_v1", "synthetic_probe_bag")
    n_genes = len(vocab_genes_sorted)
    if n_genes == 0:
        raise ValueError("Encoder vocabulary has zero non-special gene symbols!")

    # Populate up to 96 active genes per cell with exact integer counts so tokenization + PCG64 binning
    # + <cls> Transformer + deployed predictor head are ALL exercised end-to-end!
    n_active = min(n_genes, 96)
    rows_l: List[int] = []
    cols_l: List[int] = []
    vals_l: List[int] = []
    for ci in range(int(n_cells)):
        col_pick = rng.choice(n_genes, size=n_active, replace=False)
        cnts = rng.integers(1, 25, size=n_active)
        rows_l.extend([ci] * n_active)
        cols_l.extend(int(c) for c in col_pick)
        vals_l.extend(int(v) for v in cnts)

    mat = sp.csr_matrix(
        (np.asarray(vals_l, dtype=np.int32), (np.asarray(rows_l, dtype=np.int32), np.asarray(cols_l, dtype=np.int32))),
        shape=(int(n_cells), n_genes),
        dtype=np.int32,
    )
    return BagExpressionInput(
        cohort_id="GSE315534",
        donor_uid="GSE315534::PARITY_PROBE",
        tissue_type="LM",
        lesion_uid="GSE315534::PARITY_PROBE::LM::L1",
        library_uid="GSE315534::PARITY_PROBE::LM",
        lineage=lineage,
        barcodes=np.asarray([f"PARITY_BC_{i:04d}" for i in range(int(n_cells))], dtype=object),
        genes=np.asarray(list(vocab_genes_sorted), dtype=object),
        matrix=mat,
        value_scale="raw_counts",
        measured_genes=frozenset(vocab_genes_sorted),
        is_eligible=True,
        bag_status="ELIGIBLE",
        mask_sha256="0" * 64,
    )


def _evaluate_scgpt_and_deployed_bundles_on_probe_bag(
    *,
    work_root: Path,
    scgpt_pretrained_dir: Path,
    device_str: str,
    stage: str,
    min_vocab_genes: int = SCGPT_MIN_VOCAB_GENES,
    allow_local_test_paths: bool = False,
) -> Tuple[Dict[str, np.ndarray], Dict[str, str]]:
    """Run fixed synthetic expression bag through the ACTUAL frozen scGPT encoder AND deployed M5 bundles!"""
    enforce_strict_cuda_non_tf32()
    root = work_root.resolve()
    pdir = scgpt_pretrained_dir.resolve()

    scgpt_enc = ScGPTDeterministicEncoder.from_pretrained_dir(
        pdir,
        device=device_str,
        stage=stage,
        repo_root=root,
        min_vocab_genes=int(min_vocab_genes),
    )
    special_tokens = {"<pad>", "<cls>", "<eoc>"}
    vocab_genes = sorted(g for g in scgpt_enc.vocab.keys() if g not in special_tokens)
    probe_bag = _build_deterministic_parity_probe_bag(vocab_genes, lineage="Myeloid", n_cells=32)

    # 1. Exercise actual ScGPTDeterministicEncoder (tokenization + PCG64 binning + Transformer <cls> forward)
    probe_axis_sha = hashlib.sha256("\n".join(vocab_genes).encode("utf-8")).hexdigest()
    emb1 = scgpt_enc.encode_bag(probe_bag, train_axis_genes=vocab_genes, train_axis_k_sha=probe_axis_sha)
    emb2 = scgpt_enc.encode_bag(probe_bag, train_axis_genes=vocab_genes, train_axis_k_sha=probe_axis_sha)
    if (not emb1.gate_passed) or emb1.embeddings is None or emb2.embeddings is None:
        raise RuntimeError(f"M6 scGPT parity probe bag unexpectedly abstained: {emb1.abstain_reason}")
    emb_rep_diff = float(np.max(np.abs(emb1.embeddings - emb2.embeddings)))

    arrays: Dict[str, np.ndarray] = {
        "scgpt_cls_embeddings": np.asarray(emb1.embeddings, dtype=np.float32),
        "scgpt_cls_repeat_diff": np.asarray([emb_rep_diff], dtype=np.float32),
    }

    # 2. Exercise actual deployed M5 scGPT bundles on the probe bag!
    dep_man_p = (root / "artifacts" / "m5" / "deployed_models_manifest.json").resolve()
    with guarded_open(dep_man_p, "rb", stage=stage, repo_root=root, compute_sha256=True) as fh:
        dep_manifest = json.loads(fh.read().decode("utf-8"))

    models_base = (root / "artifacts" / "m5" / "deployed_models").resolve()
    scgpt_bundles = [
        b
        for b in dep_manifest.get("bundles", [])
        if str(b.get("status")) == "OK" and str(b.get("representation", "")).startswith("scGPT")
    ]
    if not scgpt_bundles:
        raise RuntimeError("No evaluable ('OK') scGPT bundles in deployed_models_manifest.json for M6 parity probe!")

    s_vals: List[float] = []
    p_vals: List[float] = []
    rep_diffs: List[float] = []
    slot_names: List[str] = []

    for binfo in scgpt_bundles:
        bdir = _resolve_contained_rel_path(
            str(binfo["bundle_rel_dir"]),
            work_root=root,
            allowed_parent=models_base,
            allow_local_test_paths=allow_local_test_paths,
            label="bundle_rel_dir",
        )
        pred, man = load_predictor_bundle(bdir, stage=stage, repo_root=root)
        for pin_k, actual in (
            ("scgpt_ckpt_sha256", str(scgpt_enc.ckpt_sha256)),
            ("scgpt_vocab_sha256", str(scgpt_enc.vocab_sha256)),
            ("scgpt_args_sha256", str(scgpt_enc.args_sha256)),
            ("scgpt_representation_spec_sha256", str(scgpt_enc.representation_spec_sha256())),
        ):
            if str(man.get(pin_k, "")) != actual:
                raise ValueError(f"M6 scGPT pin mismatch on {pin_k}: bundle={man.get(pin_k)!r} != encoder={actual!r}")

        lin = str(binfo["lineage"])
        lin_bag = _build_deterministic_parity_probe_bag(vocab_genes, lineage=lin, n_cells=32)
        r1 = pred.predict_bag(lin_bag, scgpt_encoder=scgpt_enc, mmap_cache=None, compute_gene_attribution=False)
        r2 = pred.predict_bag(lin_bag, scgpt_encoder=scgpt_enc, mmap_cache=None, compute_gene_attribution=False)
        if r1.is_abstained or r2.is_abstained:
            raise RuntimeError(f"Deployed scGPT bundle abstained on parity probe bag: {r1.abstain_reason}")
        s_vals.append(float(r1.s_bar))
        p_vals.append(float(r1.p_T))
        rep_diffs.append(max(abs(float(r1.s_bar) - float(r2.s_bar)), abs(float(r1.p_T) - float(r2.p_T))))
        slot_names.append(f"{binfo['protocol']}::{binfo['representation']}::{binfo['model_name']}::{lin}")

    arrays["deployed_s_bar"] = np.asarray(s_vals, dtype=np.float32)
    arrays["deployed_p_T"] = np.asarray(p_vals, dtype=np.float32)
    arrays["deployed_repeat_diff"] = np.asarray(rep_diffs, dtype=np.float32)

    if device_str.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize(torch.device(device_str))

    pin_info = {
        "scgpt_ckpt_sha256": str(scgpt_enc.ckpt_sha256),
        "scgpt_vocab_sha256": str(scgpt_enc.vocab_sha256),
        "scgpt_args_sha256": str(scgpt_enc.args_sha256),
        "scgpt_representation_spec_sha256": str(scgpt_enc.representation_spec_sha256()),
        "deployed_models_manifest_sha256": _sha256_guarded(dep_man_p, repo_root=root, stage=stage),
        "n_deployed_scgpt_bundles_tested": str(len(slot_names)),
    }
    return arrays, pin_info


def run_m6_parity_ref_cpu(
    output_npz: Path,
    *,
    repo_root: Path,
    scgpt_pretrained_dir: Optional[Path] = None,
    min_vocab_genes: int = SCGPT_MIN_VOCAB_GENES,
) -> Dict[str, Any]:
    """Generate local CPU FP32 reference `.npz` through the actual frozen scGPT encoder & M5 bundles."""
    root = repo_root.resolve()
    validate_freeze_lock(root)
    pdir = (scgpt_pretrained_dir or (root / "artifacts" / "v2_cache" / "pretrained" / "scgpt_human")).resolve()
    out_p = validate_path_access(output_npz.resolve(), stage=STAGE_NAME, mode="wb", repo_root=root)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    ref, pins = _evaluate_scgpt_and_deployed_bundles_on_probe_bag(
        work_root=root,
        scgpt_pretrained_dir=pdir,
        device_str="cpu",
        stage=STAGE_NAME,
        min_vocab_genes=int(min_vocab_genes),
        allow_local_test_paths=True,
    )
    with guarded_open(out_p, "wb", stage=STAGE_NAME, repo_root=root) as fh:
        np.savez(fh, **ref)
    dag = ProvenanceDAG(root)
    dag.record_artifact(
        out_p,
        stage=STAGE_NAME,
        producer="scripts/m6_external_colab_worker.py",
        inputs=[
            root / "artifacts/m5/FREEZE_LOCK.json",
            root / "artifacts/m5/deployed_models_manifest.json",
            *(pdir / name for name in ("args.json", "vocab.json", "best_model.pt")),
        ],
    )
    dag.save()
    return {
        "schema_version": "2.7.0",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "device": "cpu",
        "output_npz": str(out_p),
        "output_npz_sha256": _sha256_guarded(out_p, repo_root=root),
        "keys": sorted(ref.keys()),
        **pins,
    }


def run_m6_parity_probe_gpu(
    ref_npz: Path,
    report_out: Path,
    *,
    work_root: Path = COLAB_CONFINED_ROOT,
    scgpt_pretrained_dir: Optional[Path] = None,
    bundle_tar: Optional[Path] = None,
    expected_bundle_sha256: str = "",
    session_name: str = "crlm-g4-1",
    device_str: str = "cuda:0",
    min_vocab_genes: int = SCGPT_MIN_VOCAB_GENES,
    allow_local_test_paths: bool = False,
) -> Dict[str, Any]:
    """Verify M6 cloud GPU FP32 (allow_tf32=False) vs CPU reference (`max_abs_diff < 1e-5`) on real scGPT + M5 bundles."""
    root = work_root.resolve()
    ref_p = ref_npz.resolve()
    rep_p = report_out.resolve()
    pdir = (scgpt_pretrained_dir or (root / "artifacts" / "v2_cache" / "pretrained" / "scgpt_human")).resolve()
    paths = [ref_p, pdir] + ([bundle_tar.resolve()] if bundle_tar is not None else [])

    assert_m6_colab_boundary_and_freeze_lock(
        paths,
        work_root=root,
        write_paths=[rep_p],
        allow_local_test_paths=allow_local_test_paths,
        require_freeze_lock=True,
    )
    if not allow_local_test_paths and not str(device_str).strip().startswith("cuda"):
        raise RuntimeError(
            f"Production M6 parity-probe-gpu requires a CUDA GPU device ('cuda:*'), got {device_str!r}!"
        )
    bundle_sha, payload_sha, verified_members = _verify_m6_bundle_identity(
        root,
        bundle_tar=bundle_tar,
        expected_bundle_sha256=expected_bundle_sha256,
        allow_local_test_paths=allow_local_test_paths,
    )
    fp32_state = enforce_strict_cuda_non_tf32()
    if device_str.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available on remote session!")

    lock_sha = _sha256_guarded(root / "artifacts" / "m5" / "FREEZE_LOCK.json", repo_root=root)
    ref_sha = _sha256_guarded(ref_p, repo_root=root)
    if verified_members:
        if ref_p not in verified_members or verified_members[ref_p] != ref_sha:
            raise RuntimeError(
                f"PARITY REFERENCE UNLISTED OR TAMPERED: '{ref_p}' is not bound in verified M6 payload manifest!"
            )
    with guarded_open(ref_p, "rb", stage=STAGE_NAME, repo_root=root, compute_sha256=False) as fh:
        with np.load(fh, allow_pickle=False) as data:
            ref_arrays = {k: np.asarray(data[k], dtype=np.float32) for k in sorted(data.files)}

    gpu_out, pins = _evaluate_scgpt_and_deployed_bundles_on_probe_bag(
        work_root=root,
        scgpt_pretrained_dir=pdir,
        device_str=device_str,
        stage=STAGE_NAME,
        min_vocab_genes=int(min_vocab_genes),
        allow_local_test_paths=allow_local_test_paths,
    )

    emb_diff = float(np.max(np.abs(ref_arrays["scgpt_cls_embeddings"] - gpu_out["scgpt_cls_embeddings"])))
    emb_rep = float(gpu_out["scgpt_cls_repeat_diff"][0])
    s_diff = float(np.max(np.abs(ref_arrays["deployed_s_bar"] - gpu_out["deployed_s_bar"])))
    p_diff = float(np.max(np.abs(ref_arrays["deployed_p_T"] - gpu_out["deployed_p_T"])))
    pred_rep = float(np.max(gpu_out["deployed_repeat_diff"]))

    max_diff = max(emb_diff, s_diff, p_diff)
    max_rep = max(emb_rep, pred_rep)

    overall_pass = bool(
        max_diff < PARITY_MAX_ABS_TOL
        and max_rep == 0.0
        and fp32_state["cuda_matmul_allow_tf32"] is False
        and fp32_state["cudnn_allow_tf32"] is False
    )
    report = {
        "schema_version": "2.7.0",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "stage": STAGE_NAME,
        "session_name": session_name,
        "device": device_str,
        "freeze_lock_sha256": lock_sha,
        "reference_cpu_npz_sha256": ref_sha,
        "bundle_sha256": bundle_sha,
        "payload_manifest_sha256": payload_sha,
        **pins,
        "fp32_config": fp32_state,
        "max_scgpt_embedding_abs_diff": emb_diff,
        "max_deployed_s_bar_abs_diff": s_diff,
        "max_deployed_p_T_abs_diff": p_diff,
        "max_cpu_vs_gpu_abs_diff": max_diff,
        "max_gpu_repeat_abs_diff": max_rep,
        "overall_pass": overall_pass,
    }
    rep_p.parent.mkdir(parents=True, exist_ok=True)
    with guarded_open(rep_p, "w", stage=STAGE_NAME, repo_root=root, encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, sort_keys=True)
        fh.write("\n")
    if not overall_pass:
        raise RuntimeError(f"M6 Colab GPU FP32 parity FAILED: max_abs_diff={max_diff}, max_rep={max_rep}")
    return report


def _verify_parity_report_for_inference(
    parity_report_path: Path,
    *,
    work_root: Path,
    expected_lock_sha: str,
    expected_dep_man_sha: str,
    expected_ckpt_sha: str,
    expected_bundle_sha: str,
    expected_payload_sha: str,
    device_str: str,
    allow_local_test_paths: bool = False,
) -> Tuple[str, Dict[str, Any]]:
    """Gate M6 worker inference strictly on a passing, cryptographically bound parity report!"""
    root = work_root.resolve()
    pr_p = parity_report_path.resolve()
    if not pr_p.is_file():
        raise FileNotFoundError(f"Mandatory M6 parity report missing before scGPT inference: {pr_p}")
    pr_sha = _sha256_guarded(pr_p, repo_root=root)
    with guarded_open(pr_p, "rb", stage=STAGE_NAME, repo_root=root, compute_sha256=True) as fh:
        prep = json.loads(fh.read().decode("utf-8"))

    if prep.get("overall_pass") is not True:
        raise RuntimeError(f"Refusing M6 scGPT inference: parity report overall_pass={prep.get('overall_pass')!r}")
    if float(prep.get("max_cpu_vs_gpu_abs_diff", 1.0)) >= PARITY_MAX_ABS_TOL:
        raise RuntimeError("Refusing M6 scGPT inference: parity max_cpu_vs_gpu_abs_diff >= 1e-5!")
    if float(prep.get("max_gpu_repeat_abs_diff", 1.0)) != 0.0:
        raise RuntimeError("Refusing M6 scGPT inference: parity max_gpu_repeat_abs_diff != 0.0!")
    if not allow_local_test_paths and not str(prep.get("device", "")).strip().startswith("cuda"):
        raise RuntimeError(f"Production M6 parity report must use CUDA device, got {prep.get('device')!r}!")
    if str(prep.get("device", "")) != str(device_str):
        raise RuntimeError(f"Parity report device {prep.get('device')!r} != inference device {device_str!r}!")
    if str(prep.get("freeze_lock_sha256", "")) != expected_lock_sha:
        raise RuntimeError("Parity report freeze_lock_sha256 mismatch!")
    if str(prep.get("deployed_models_manifest_sha256", "")) != expected_dep_man_sha:
        raise RuntimeError("Parity report deployed_models_manifest_sha256 mismatch!")
    if str(prep.get("scgpt_ckpt_sha256", "")) != expected_ckpt_sha:
        raise RuntimeError("Parity report scgpt_ckpt_sha256 mismatch!")
    rep_b_sha = str(prep.get("bundle_sha256", ""))
    rep_p_sha = str(prep.get("payload_manifest_sha256", ""))
    if (not allow_local_test_paths or expected_bundle_sha) and len(rep_b_sha) != 64:
        raise RuntimeError(f"Parity report missing 64-hex bundle_sha256 (got {rep_b_sha!r})!")
    if (not allow_local_test_paths or expected_payload_sha) and len(rep_p_sha) != 64:
        raise RuntimeError(f"Parity report missing 64-hex payload_manifest_sha256 (got {rep_p_sha!r})!")
    if rep_b_sha != str(expected_bundle_sha):
        raise RuntimeError(f"Parity report bundle_sha256 mismatch: {rep_b_sha!r} != {expected_bundle_sha!r}!")
    if rep_p_sha != str(expected_payload_sha):
        raise RuntimeError(f"Parity report payload_manifest_sha256 mismatch: {rep_p_sha!r} != {expected_payload_sha!r}!")
    return pr_sha, prep


def run_m6_scgpt_encode_and_infer(
    *,
    work_root: Path,
    external_bags_index: Path,
    scgpt_pretrained_dir: Path,
    parity_report_json: Path,
    output_dir: Path,
    protocols: Sequence[str] = ("JointDev", "Dev245"),
    device_str: str = "cuda:0",
    bundle_tar: Optional[Path] = None,
    expected_bundle_sha256: str = "",
    min_vocab_genes: int = SCGPT_MIN_VOCAB_GENES,
    allow_local_test_paths: bool = False,
) -> Dict[str, Any]:
    """Encode M6 external pure-lineage bags via frozen scGPT-512 & infer all deployed M5 scGPT bundles."""
    t_start = time.perf_counter()
    root = work_root.resolve()
    idx_p = external_bags_index.resolve()
    pdir = scgpt_pretrained_dir.resolve()
    pr_p = parity_report_json.resolve()
    out_p = output_dir.resolve()

    if not allow_local_test_paths and not str(device_str).strip().startswith("cuda"):
        raise RuntimeError(
            f"Production M6 encode-and-infer requires a CUDA GPU device ('cuda:*'), got {device_str!r}!"
        )
    if device_str.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available on remote session!")

    staging_root = (root / "artifacts" / "m6_unsealed_staging").resolve()
    m6_out_root = (root / "artifacts" / "m6").resolve()
    if not idx_p.is_relative_to(staging_root):
        raise RuntimeError(
            f"STAGE ISOLATION ABORT: external_bags_index={idx_p} must reside inside '{staging_root}'!"
        )
    if not (out_p.is_relative_to(staging_root) or out_p.is_relative_to(m6_out_root)):
        raise RuntimeError(
            f"STAGE ISOLATION ABORT: worker output_dir={out_p} must reside under '{staging_root}' or '{m6_out_root}'!"
        )

    preds_pq = out_p / "m6_scgpt_external_predictions.parquet"
    rep_p = out_p / "m6_scgpt_colab_worker_report.json"
    paths = [idx_p, pdir, pr_p] + ([bundle_tar.resolve()] if bundle_tar is not None else [])

    lock_payload = assert_m6_colab_boundary_and_freeze_lock(
        paths,
        work_root=root,
        write_paths=[preds_pq, rep_p],
        allow_local_test_paths=allow_local_test_paths,
        require_freeze_lock=True,
    )
    assert lock_payload is not None
    bundle_sha, payload_sha, verified_members = _verify_m6_bundle_identity(
        root,
        bundle_tar=bundle_tar,
        expected_bundle_sha256=expected_bundle_sha256,
        allow_local_test_paths=allow_local_test_paths,
    )
    fp32_state = enforce_strict_cuda_non_tf32()
    _reset_gpu_peak_stats(device_str)

    lock_sha = _sha256_guarded(root / "artifacts" / "m5" / "FREEZE_LOCK.json", repo_root=root)
    idx_sha = _sha256_guarded(idx_p, repo_root=root)
    if verified_members:
        if idx_p not in verified_members or verified_members[idx_p] != idx_sha:
            raise RuntimeError(
                f"UNVERIFIED INDEX ABORT: external_bags_index '{idx_p}' is absent from or mismatches verified M6 archive!"
            )

    validate_path_access(idx_p, stage=STAGE_NAME, mode="rb", repo_root=root, compute_sha256=True)
    idx_df = pd.read_parquet(idx_p)
    cohorts_seen = set(idx_df["cohort_id"].astype(str).tolist()) if len(idx_df) > 0 else set()
    forbidden = sorted(cohorts_seen - M6_ALLOWED_EXTERNAL_COHORTS)
    if forbidden:
        raise RuntimeError(
            f"ANTI-LEAKAGE ABORT: unauthorized cohort(s) {forbidden} in M6 external bags index (GSE335552 forbidden in M6)!"
        )

    dep_man_p = (root / "artifacts" / "m5" / "deployed_models_manifest.json").resolve()
    dep_man_sha = _sha256_guarded(dep_man_p, repo_root=root)
    with guarded_open(dep_man_p, "rb", stage=STAGE_NAME, repo_root=root, compute_sha256=True) as fh:
        dep_manifest = json.loads(fh.read().decode("utf-8"))

    scgpt_enc = ScGPTDeterministicEncoder.from_pretrained_dir(
        pdir,
        device=device_str,
        stage=STAGE_NAME,
        repo_root=root,
        min_vocab_genes=int(min_vocab_genes),
    )

    # Gate inference strictly on verified parity report!
    pr_sha, pr_dict = _verify_parity_report_for_inference(
        pr_p,
        work_root=root,
        expected_lock_sha=lock_sha,
        expected_dep_man_sha=dep_man_sha,
        expected_ckpt_sha=str(scgpt_enc.ckpt_sha256),
        expected_bundle_sha=bundle_sha,
        expected_payload_sha=payload_sha,
        device_str=device_str,
        allow_local_test_paths=allow_local_test_paths,
    )

    # Keep external worker embeddings strictly inside m6_unsealed_staging/ (NEVER artifacts/v2_cache/! `P0-02`)
    cache_dir = (staging_root / "worker_scgpt_embeddings").resolve()
    validate_path_access(cache_dir / "mmap_manifest.json", stage=STAGE_NAME, mode="wb", repo_root=root)
    mmap_cache = LazyMmapEmbeddingCache(cache_dir, stage=STAGE_NAME, repo_root=root)

    # Load external BagExpressionInput objects verifying index containment, archive membership, & payload metadata!
    bags_by_lineage: Dict[str, List[Tuple[BagExpressionInput, Dict[str, str]]]] = {}
    bag_dir_parent = idx_p.parent.resolve()
    for row in idx_df.itertuples(index=False):
        lin = str(row.lineage)
        meta_p = _resolve_contained_rel_path(
            str(row.meta_rel_path),
            work_root=root,
            allowed_parent=bag_dir_parent,
            allow_local_test_paths=allow_local_test_paths,
            label="meta_rel_path",
        )
        mat_p = _resolve_contained_rel_path(
            str(row.matrix_rel_path),
            work_root=root,
            allowed_parent=bag_dir_parent,
            allow_local_test_paths=allow_local_test_paths,
            label="matrix_rel_path",
        )
        if verified_members:
            if meta_p not in verified_members or mat_p not in verified_members:
                raise RuntimeError(
                    f"UNVERIFIED BAG MEMBER ABORT: '{meta_p}' or '{mat_p}' is not listed in verified M6 archive manifest!"
                )
        with guarded_open(meta_p, "rb", stage=STAGE_NAME, repo_root=root, compute_sha256=True) as fh:
            meta = json.loads(fh.read().decode("utf-8"))

        meta_cid = str(meta.get("cohort_id", ""))
        if meta_cid in M7_ONLY_EXTERNAL_COHORTS or meta_cid not in M6_ALLOWED_EXTERNAL_COHORTS:
            raise RuntimeError(f"ANTI-LEAKAGE ABORT: forbidden cohort {meta_cid!r} inside bag metadata {meta_p}!")

        for id_field, row_val in (
            ("bag_key", str(row.bag_key)),
            ("cohort_id", str(row.cohort_id)),
            ("donor_uid", str(row.donor_uid)),
            ("tissue_type", str(row.tissue_type)),
            ("lesion_uid", str(row.lesion_uid)),
            ("library_uid", str(row.library_uid)),
            ("lineage", lin),
        ):
            if str(meta.get(id_field, "")) != row_val:
                raise RuntimeError(
                    f"BAG INDEX/PAYLOAD IDENTITY MISMATCH on {id_field} at {meta_p}: "
                    f"meta={meta.get(id_field)!r} != index={row_val!r}"
                )

        row_mask_mode = str(getattr(row, "mask_mode", meta.get("mask_mode", "")))
        if meta.get("mask_mode") is not None and str(meta["mask_mode"]) != row_mask_mode:
            raise RuntimeError(f"BAG MASK_MODE MISMATCH at {meta_p}: meta={meta['mask_mode']!r} != index={row_mask_mode!r}")
        if str(row.cohort_id) == "GSE225857" and row_mask_mode != "conservative_nonzero_only":
            raise RuntimeError(
                f"PRIMARY MASK POLICY ABORT on GSE225857 bag {row.bag_key!r}: "
                f"got mask_mode={row_mask_mode!r}, required 'conservative_nonzero_only'!"
            )

        row_organ = str(getattr(row, "organ_code", meta.get("organ_code", row.tissue_type)))
        row_stim = str(getattr(row, "stimulation_condition", meta.get("stimulation_condition", "")))

        validate_path_access(mat_p, stage=STAGE_NAME, mode="rb", repo_root=root, compute_sha256=True)
        mat = sp.load_npz(mat_p).tocsr()
        bag = BagExpressionInput(
            cohort_id=str(row.cohort_id),
            donor_uid=str(row.donor_uid),
            tissue_type=str(row.tissue_type),
            lesion_uid=str(row.lesion_uid),
            library_uid=str(row.library_uid),
            lineage=lin,
            barcodes=np.asarray(meta["barcodes"], dtype=object),
            genes=np.asarray(meta["genes"], dtype=object),
            matrix=mat,
            value_scale=str(meta["value_scale"]),
            measured_genes=frozenset(str(g) for g in meta["measured_genes"]),
            is_eligible=bool(row.is_eligible),
            bag_status=str(row.bag_status),
            mask_sha256=str(row.mask_sha256),
        )
        bags_by_lineage.setdefault(lin, []).append(
            (
                bag,
                {
                    "mask_mode": row_mask_mode,
                    "organ_code": row_organ,
                    "stimulation_condition": row_stim,
                },
            )
        )

    pred_rows: List[Dict[str, Any]] = []
    proto_set = set(str(p) for p in protocols)
    models_base = (root / "artifacts" / "m5" / "deployed_models").resolve()
    n_expected_bundles_ok = 0

    for binfo in dep_manifest.get("bundles", []):
        if str(binfo.get("status")) != "OK":
            continue
        if str(binfo.get("protocol")) not in proto_set:
            continue
        if not str(binfo.get("representation", "")).startswith("scGPT"):
            continue
        n_expected_bundles_ok += 1
        lin = str(binfo["lineage"])
        bdir = _resolve_contained_rel_path(
            str(binfo["bundle_rel_dir"]),
            work_root=root,
            allowed_parent=models_base,
            allow_local_test_paths=allow_local_test_paths,
            label="bundle_rel_dir",
        )
        pred, man = load_predictor_bundle(bdir, stage=STAGE_NAME, repo_root=root)

        for pin_k, actual in (
            ("scgpt_ckpt_sha256", str(scgpt_enc.ckpt_sha256)),
            ("scgpt_vocab_sha256", str(scgpt_enc.vocab_sha256)),
            ("scgpt_args_sha256", str(scgpt_enc.args_sha256)),
            ("scgpt_representation_spec_sha256", str(scgpt_enc.representation_spec_sha256())),
        ):
            if str(man.get(pin_k, "")) != actual:
                raise ValueError(f"M6 scGPT pin mismatch on {pin_k}: bundle={man.get(pin_k)!r} != encoder={actual!r}")

        arm_out_name = str(man.get("deployment_arm_name") or binfo["model_name"])
        for bag, extra_meta in bags_by_lineage.get(lin, []):
            res = pred.predict_bag(
                bag,
                scgpt_encoder=scgpt_enc,
                mmap_cache=mmap_cache,
                compute_gene_attribution=False,
            )
            pred_rows.append(
                {
                    "protocol": str(binfo["protocol"]),
                    "representation": str(binfo["representation"]),
                    "model_name": arm_out_name,
                    "lineage": lin,
                    "bag_key": res.bag_key,
                    "cohort_id": res.cohort_id,
                    "donor_uid": res.donor_uid,
                    "tissue_type": res.tissue_type,
                    "organ_code": extra_meta["organ_code"],
                    "stimulation_condition": extra_meta["stimulation_condition"],
                    "mask_mode": extra_meta["mask_mode"],
                    "lesion_uid": res.lesion_uid,
                    "library_uid": res.library_uid,
                    "is_m2_eligible": bool(bag.is_eligible),
                    "is_abstained": bool(res.is_abstained),
                    "abstain_reason": res.abstain_reason,
                    "s_bar": float(res.s_bar),
                    "p_T": float(res.p_T),
                    "y_hat_0": res.y_hat_0,
                    "y_hat_sens75": res.y_hat_sens75,
                    "tau_raw_0": float(pred.tau_raw_0),
                    "tau_raw_sens75": float(pred.tau_raw_sens75),
                    "inference_ms": float(res.inference_ms),
                }
            )

    out_p.mkdir(parents=True, exist_ok=True)
    resolved_pq = validate_path_access(preds_pq, stage=STAGE_NAME, mode="wb", repo_root=root)
    pd.DataFrame(pred_rows, columns=list(WORKER_PREDICTION_COLUMNS)).to_parquet(resolved_pq, index=False)

    report = {
        "schema_version": "2.7.0",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "stage": STAGE_NAME,
        "device": device_str,
        "fp32_config": fp32_state,
        "freeze_lock_stage": lock_payload["stage"],
        "freeze_lock_sha256": lock_sha,
        "deployed_models_manifest_sha256": dep_man_sha,
        "external_bags_index_sha256": idx_sha,
        "parity_report_sha256": pr_sha,
        "parity_overall_pass": bool(pr_dict["overall_pass"]),
        "parity_max_cpu_vs_gpu_abs_diff": float(pr_dict["max_cpu_vs_gpu_abs_diff"]),
        "bundle_sha256": bundle_sha,
        "payload_manifest_sha256": payload_sha,
        "scgpt_ckpt_sha256": str(scgpt_enc.ckpt_sha256),
        "cohorts_evaluated": sorted(cohorts_seen),
        "protocols": sorted(proto_set),
        "gse335552_excluded": bool(not (cohorts_seen & M7_ONLY_EXTERNAL_COHORTS)),
        "n_expected_scgpt_bundles_ok": n_expected_bundles_ok,
        "n_external_bags_by_lineage": {lin: len(items) for lin, items in sorted(bags_by_lineage.items())},
        "n_prediction_rows": len(pred_rows),
        "predictions_parquet_sha256": _sha256_guarded(preds_pq, repo_root=root),
        "wall_seconds": round(time.perf_counter() - t_start, 2),
        "peak_cpu_rss_mib": _peak_cpu_rss_mib(),
        "peak_gpu_mib": _peak_gpu_mib(device_str),
    }
    with guarded_open(rep_p, "w", stage=STAGE_NAME, repo_root=root, encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, sort_keys=True)
        fh.write("\n")
    return report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="M6 Post-Freeze Colab G4 scGPT-512 External Worker.")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_ref = sub.add_parser("parity-ref-cpu")
    p_ref.add_argument("--output-npz", required=True)
    p_ref.add_argument("--repo-root", default=str(_REPO_ROOT_PATH))
    p_ref.add_argument("--scgpt-pretrained-dir", default=None)
    p_ref.add_argument("--min-vocab-genes", type=int, default=SCGPT_MIN_VOCAB_GENES)

    p_probe = sub.add_parser("parity-probe-gpu")
    p_probe.add_argument("--ref-npz", required=True)
    p_probe.add_argument("--report-out", required=True)
    p_probe.add_argument("--work-root", default=str(COLAB_CONFINED_ROOT))
    p_probe.add_argument("--scgpt-pretrained-dir", default=None)
    p_probe.add_argument("--bundle-tar", default=None)
    p_probe.add_argument("--expected-bundle-sha256", default="")
    p_probe.add_argument("--session-name", default="crlm-g4-1")
    p_probe.add_argument("--device", default="cuda:0")
    p_probe.add_argument("--min-vocab-genes", type=int, default=SCGPT_MIN_VOCAB_GENES)
    p_probe.add_argument("--allow-local-test-paths", action="store_true")

    p_inf = sub.add_parser("encode-and-infer")
    p_inf.add_argument("--work-root", default=str(COLAB_CONFINED_ROOT))
    p_inf.add_argument("--external-bags-index", required=True)
    p_inf.add_argument("--scgpt-pretrained-dir", required=True)
    p_inf.add_argument("--parity-report-json", required=True)
    p_inf.add_argument("--output-dir", required=True)
    p_inf.add_argument("--protocols", default="JointDev,Dev245")
    p_inf.add_argument("--device", default="cuda:0")
    p_inf.add_argument("--bundle-tar", default=None)
    p_inf.add_argument("--expected-bundle-sha256", default="")
    p_inf.add_argument("--min-vocab-genes", type=int, default=SCGPT_MIN_VOCAB_GENES)
    p_inf.add_argument("--allow-local-test-paths", action="store_true")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "parity-ref-cpu":
        rep = run_m6_parity_ref_cpu(
            Path(args.output_npz),
            repo_root=Path(args.repo_root),
            scgpt_pretrained_dir=Path(args.scgpt_pretrained_dir) if args.scgpt_pretrained_dir else None,
            min_vocab_genes=int(args.min_vocab_genes),
        )
        print(json.dumps(rep, indent=2, sort_keys=True))
        return 0
    if args.cmd == "parity-probe-gpu":
        rep = run_m6_parity_probe_gpu(
            Path(args.ref_npz),
            Path(args.report_out),
            work_root=Path(args.work_root),
            scgpt_pretrained_dir=Path(args.scgpt_pretrained_dir) if args.scgpt_pretrained_dir else None,
            bundle_tar=Path(args.bundle_tar) if args.bundle_tar else None,
            expected_bundle_sha256=str(args.expected_bundle_sha256),
            session_name=str(args.session_name),
            device_str=str(args.device),
            min_vocab_genes=int(args.min_vocab_genes),
            allow_local_test_paths=bool(args.allow_local_test_paths),
        )
        print(json.dumps(rep, indent=2, sort_keys=True))
        return 0
    if args.cmd == "encode-and-infer":
        rep = run_m6_scgpt_encode_and_infer(
            work_root=Path(args.work_root),
            external_bags_index=Path(args.external_bags_index),
            scgpt_pretrained_dir=Path(args.scgpt_pretrained_dir),
            parity_report_json=Path(args.parity_report_json),
            output_dir=Path(args.output_dir),
            protocols=[s.strip() for s in args.protocols.split(",") if s.strip()],
            device_str=str(args.device),
            bundle_tar=Path(args.bundle_tar) if args.bundle_tar else None,
            expected_bundle_sha256=str(args.expected_bundle_sha256),
            min_vocab_genes=int(args.min_vocab_genes),
            allow_local_test_paths=bool(args.allow_local_test_paths),
        )
        print(json.dumps(rep, indent=2, sort_keys=True))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

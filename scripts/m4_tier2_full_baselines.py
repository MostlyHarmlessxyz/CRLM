#!/usr/bin/env python3
"""M4 Tier-2 Orchestrator: Sandboxed Dev-Only Bundle Packaging, Local CPU Baselines, Hybrid Merge & Provenance DAG Registration.

Implements V2.7 Master Specification §1.3 item 6, §2.2 item 4, Part 04 §4, and Cloud Anti-Leakage Protocol:
- Hard startup guard on EVERY subcommand: `assert_stage_sandbox_active("M4_TIER2")` BEFORE reading any file!
- Subcommands:
  1. `package-bundle`: runs strictly inside `bwrap` (`M4_TIER2`), packages ONLY verified Dev-only files
     (`src/`, `configs/`, `scripts/`, `artifacts/m0/pascient_availability.json`, `artifacts/m1/`, `artifacts/m2/`,
     verified Dev-only `mmap_embeddings/`, verified SHA-256 `pretrained/scgpt_human/`), verifies ZERO
     `vault_external/` / `.git` / legacy-cache / external-cohort entries via firewall, and writes
     `artifacts/m4/tier2/colab_dev_bundle_manifest.json` with SHA-256!
  2. `run-local-cpu`: runs strictly inside `bwrap` (`M4_TIER2`) on CPU (NEVER touches local Arc A750 GPU!),
     with strict LOCO cold-cache donor-scoped loading (loading ONLY `train_donors` before `fit(T)` and
     `test_donors` ONLY post-fit!) for Classical ML (`ElasticNet`, `LinearSVM`, `RandomForest`, `XGBoost`),
     `scPanel` (100% leak-free nested CV + Jaccard stability ledger), and all 3 pure Shortcut Controls.
  3. `assemble-and-register`: runs strictly inside `bwrap` (`M4_TIER2`), enforces real CUDA GPU non-TF32 FP32
     parity (`< 1e-5`), cross-binds `bundle_sha256` / `session_name` / `gpu_name` / `reference_cpu_npz_sha256`
     across bundle, parity, and shard manifests, verifies exact completeness of ALL expected models/protocols/
     folds/donors, generates lesion-weighted reliability calibration plots, and registers EVERY output under
     `artifacts/m4/tier2/` and `artifacts/m4/colab_gpu_parity_report.json` in `artifacts/provenance_dag.json`
     with complete end-to-end input edges (0 orphans!).
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import hashlib
import inspect
import io
import json
import math
import os
import resource
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

_REPO_ROOT_PATH = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT_PATH) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT_PATH))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil

from crlm_v2.encoders.fold_pca import BagExpressionInput
from crlm_v2.encoders.lazy_mmap_cache import LazyMmapEmbeddingCache
from crlm_v2.encoders.scgpt_deterministic import ScGPTDeterministicEncoder
from crlm_v2.infra.determinism import configure_deterministic_fp32
from crlm_v2.infra.firewall import (
    EXTERNAL_COHORT_IDS,
    _is_external_data_path,
    _is_git_history_path,
    _is_legacy_cache_path,
    guarded_open,
    validate_path_access,
)
from crlm_v2.infra.provenance import ProvenanceDAG
from crlm_v2.infra.sandbox_runner import assert_stage_sandbox_active
from crlm_v2.models.classical_ml import CLASSICAL_MODEL_NAMES, fit_classical_predictor
from crlm_v2.models.fit_operator import BagMeta, compute_lesion_weights
from crlm_v2.models.hacta_wrapper import HACTA_MODEL_NAMES
from crlm_v2.models.mixmil_wrapper import evaluate_paired_task_b_common_lesions
from crlm_v2.models.scmild_wrapper import (
    SCMILD_CONTINUOUS_MODEL,
    SCMILD_CONTINUOUS_REPRESENTATION,
    SCMILD_RAW_COUNT_MODEL,
    SCMILD_RAW_COUNT_REPRESENTATION,
)
from crlm_v2.models.scpanel_wrapper import compute_panel_jaccard_summary, fit_scpanel_predictor
from crlm_v2.models.shortcut_controls import (
    SHORTCUT_CONTROL_NAMES,
    build_shortcut_feature_tables_from_m1_m2,
    fit_shortcut_control,
)

# Reuse canonical 8-dimension metric & outer-task definitions from verified Tier-1 script + lazy bag store from worker
from scripts.m4_tier1_core_models import (
    CANONICAL_LINEAGES,
    TIER1_PROTOCOLS,
    _protocol_outer_tasks,
    compute_eight_dimension_metrics,
)
from scripts.m4_tier2_colab_worker import (
    DonorScopedBagStore,
    EXPECTED_PARITY_KEYS,
    PAN_IMMUNE_MODEL,
    REQUIRED_PRODUCTION_N_STEPS,
    STEPWISE_LINEAGE_MODELS,
)


STAGE_NAME = "M4_TIER2"
PRODUCER_NAME = "scripts/m4_tier2_full_baselines.py"
DEV_COHORT_IDS = frozenset({"GSE245552", "GSE164522"})


def _peak_cpu_rss_mib() -> float:
    ru_max = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    cur_rss = float(psutil.Process(os.getpid()).memory_info().rss) / (1024.0 * 1024.0)
    return round(max(ru_max, cur_rss), 2)


def _sha256_file(path: Path, *, repo_root: Path) -> str:
    """Compute SHA-256 strictly via `guarded_open` (zero bare `open()` calls)."""
    h = hashlib.sha256()
    with guarded_open(path, "rb", stage=STAGE_NAME, repo_root=repo_root, compute_sha256=False) as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _confine_manifest_file(base_dir: Path, rel_name: str, *, repo_root: Path) -> Path:
    """Confine a manifest-supplied filename strictly inside `base_dir` and validate through firewall."""
    rel_p = Path(rel_name)
    if rel_p.is_absolute() or ".." in rel_p.parts:
        raise RuntimeError(f"MANIFEST PATH ESCAPE BLOCKED: {rel_name!r} in {base_dir}")
    base_res = base_dir.resolve()
    cand = (base_res / rel_p).resolve()
    if not cand.is_relative_to(base_res):
        raise RuntimeError(f"MANIFEST PATH ESCAPE BLOCKED: {cand} not under {base_res}")
    if not cand.is_file():
        raise FileNotFoundError(f"Manifest-referenced file missing: {cand}")
    return validate_path_access(cand, stage=STAGE_NAME, mode="rb", repo_root=repo_root, compute_sha256=False)


def _clean_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else round(obj, 6)
    if isinstance(obj, dict):
        return {k: _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean_json(v) for v in obj]
    return obj


# ---------------------------------------------------------------------------
# Subcommand 1: OS-Guaranteed Dev-Only Colab Upload Bundle (strictly inside bwrap)
# ---------------------------------------------------------------------------

def package_dev_only_colab_bundle(
    repo_root: Path,
    *,
    bundle_out: Optional[Path] = None,
    manifest_out: Optional[Path] = None,
) -> Dict[str, Any]:
    """Package Dev-only archive inside bwrap verifying EVERY mmap store & scGPT weight digest against locked manifests."""
    root = repo_root.resolve()
    sb_info = assert_stage_sandbox_active(STAGE_NAME, repo_root=root)

    tar_path = (bundle_out or (root / "artifacts" / "v2_cache" / "colab_bundles" / "m4_tier2_dev_bundle.tar")).resolve()
    man_path = (manifest_out or (root / "artifacts" / "m4" / "tier2" / "colab_dev_bundle_manifest.json")).resolve()
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    man_path.parent.mkdir(parents=True, exist_ok=True)

    # Explicit Dev-only allowlist (NEVER traverses data/raw/vault_external, .git, or host HOME!)
    candidate_files: List[Path] = []
    candidate_files.append(root / "pyproject.toml")

    for sub in ("src/crlm_v2", "configs"):
        base = root / sub
        for p in sorted(base.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and not p.name.endswith(".pyc"):
                candidate_files.append(p)

    for sc_name in ("m4_tier1_core_models.py", "m4_tier2_colab_worker.py", "m4_tier2_full_baselines.py"):
        sp_p = root / "scripts" / sc_name
        if sp_p.is_file():
            candidate_files.append(sp_p)

    for rel_single in (
        "artifacts/m0/pascient_availability.json",
        "artifacts/m1/donor_splits.json",
        "artifacts/m1/library_qc_summary.csv",
        "artifacts/m2/lineage_bags_index.parquet",
        "artifacts/m4/tier0_resource_pilot.json",
        "artifacts/m4/scgpt_weights_manifest.json",
    ):
        p = root / rel_single
        if not p.is_file():
            raise FileNotFoundError(f"Mandatory Dev artifact missing for Colab bundle: {p}")
        candidate_files.append(p)

    # M1 library metadata + compact QC-pass matrices (verify Dev-only cohorts!)
    for p in sorted((root / "artifacts" / "m1" / "libraries").rglob("*")):
        if p.is_file() and p.name in {"library_meta.json", "qc_pass_matrix.npz"}:
            candidate_files.append(p)

    # M2 per-library gate fates parquets
    for p in sorted((root / "artifacts" / "m2" / "bags").glob("*.parquet")):
        if p.is_file():
            candidate_files.append(p)

    # Verify pretrained scGPT weights match the EXACT 3 files & SHA-256 digests in scgpt_weights_manifest.json!
    weights_man_p = root / "artifacts" / "m4" / "scgpt_weights_manifest.json"
    with guarded_open(weights_man_p, "rb", stage=STAGE_NAME, repo_root=root, compute_sha256=True) as fh:
        weights_man = json.loads(fh.read().decode("utf-8"))
    locked_w_files = weights_man.get("files", {})
    if not isinstance(locked_w_files, dict) or len(locked_w_files) == 0:
        raise RuntimeError(f"Invalid scgpt_weights_manifest.json files section: {weights_man_p}")

    scgpt_dir = root / "artifacts" / "v2_cache" / "pretrained" / "scgpt_human"
    if not scgpt_dir.is_dir():
        raise FileNotFoundError(f"Expected scGPT pretrained dir missing: {scgpt_dir}")
    actual_w_names = sorted(p.name for p in scgpt_dir.iterdir() if p.is_file() and not p.name.startswith("."))
    expected_w_names = sorted(locked_w_files.keys())
    if actual_w_names != expected_w_names:
        raise RuntimeError(
            f"ANTI-LEAKAGE / INTEGRITY BLOCK: pretrained/scgpt_human files {actual_w_names} != locked {expected_w_names}"
        )
    verified_pretrained_paths: List[Path] = []
    for fname in expected_w_names:
        wpath = _confine_manifest_file(scgpt_dir, fname, repo_root=root)
        exp_sha = str(locked_w_files[fname]["sha256"])
        act_sha = _sha256_file(wpath, repo_root=root)
        if act_sha != exp_sha:
            raise RuntimeError(
                f"scGPT pretrained file SHA-256 mismatch for {fname}: expected={exp_sha}, actual={act_sha}"
            )
        verified_pretrained_paths.append(wpath)
        candidate_files.append(wpath)

    # Verify EVERY mmap_embeddings store contains ONLY canonical files & strictly Dev-only cohorts!
    mmap_dir = root / "artifacts" / "v2_cache" / "mmap_embeddings"
    if not mmap_dir.is_dir():
        raise FileNotFoundError(f"Expected mmap_embeddings directory missing: {mmap_dir}")
    verified_mmap_paths: List[Path] = []
    allowed_mmap_files = {"embeddings.npy", "bag_slices.parquet", "manifest.json"}
    for sdir in sorted(p for p in mmap_dir.iterdir() if p.is_dir() and not p.name.startswith(".")):
        slices_p = sdir / "bag_slices.parquet"
        if not slices_p.is_file():
            raise RuntimeError(f"Incomplete mmap store missing bag_slices.parquet: {sdir}")
        validate_path_access(slices_p, stage=STAGE_NAME, mode="rb", repo_root=root, compute_sha256=False)
        sdf = pd.read_parquet(slices_p, columns=["cohort_id", "bag_key"])
        bad_cohorts = sorted(set(sdf["cohort_id"].astype(str).unique()) - DEV_COHORT_IDS)
        if bad_cohorts:
            raise RuntimeError(
                f"ANTI-LEAKAGE BLOCK: non-Dev cohort_ids {bad_cohorts} found in mmap store {slices_p}!"
            )
        for p in sorted(sdir.iterdir()):
            if p.is_file() and not p.name.startswith("."):
                if p.name not in allowed_mmap_files:
                    raise RuntimeError(f"ANTI-LEAKAGE BLOCK: unexpected file {p.name} inside mmap store {sdir}!")
                verified_mmap_paths.append(p)
                candidate_files.append(p)

    # Deduplicate & sort deterministically; validate EVERY path through firewall & anti-leakage blocklist
    unique_files = sorted(set(p.resolve() for p in candidate_files), key=lambda p: p.as_posix())
    file_entries: List[Dict[str, Any]] = []

    for fpath in unique_files:
        rel = fpath.relative_to(root).as_posix()
        low = rel.lower()
        if (
            _is_external_data_path(fpath, root)
            or _is_git_history_path(fpath, root)
            or _is_legacy_cache_path(rel, str(fpath))
        ):
            raise RuntimeError(f"ANTI-LEAKAGE BLOCK: forbidden path in Colab bundle: {rel}")
        if rel.startswith("data/") or any(cid.lower() in low and not rel.startswith("configs/") for cid in EXTERNAL_COHORT_IDS):
            raise RuntimeError(f"ANTI-LEAKAGE BLOCK: external cohort reference in Colab bundle: {rel}")
        validate_path_access(fpath, stage=STAGE_NAME, mode="rb", repo_root=root, compute_sha256=False)

    resolved_tar = validate_path_access(tar_path, stage=STAGE_NAME, mode="wb", repo_root=root)
    payload_man_host = validate_path_access(
        tar_path.parent / "colab_bundle_payload_manifest.json", stage=STAGE_NAME, mode="wb", repo_root=root
    )
    weights_man_sha = _sha256_file(weights_man_p, repo_root=root)
    total_bytes = 0
    with tarfile.open(resolved_tar, "w") as tf:
        for fpath in unique_files:
            rel = fpath.relative_to(root).as_posix()
            st = fpath.stat()
            total_bytes += st.st_size
            info = tf.gettarinfo(str(fpath), arcname=rel)
            info.uid = 0
            info.gid = 0
            info.uname = "root"
            info.gname = "root"
            info.mtime = 1700000000
            with guarded_open(fpath, "rb", stage=STAGE_NAME, repo_root=root, compute_sha256=False) as fh:
                tf.addfile(info, fh)
            file_entries.append(
                {
                    "path": rel,
                    "size_bytes": int(st.st_size),
                    "sha256": _sha256_file(fpath, repo_root=root),
                }
            )

        # Embed canonical file-SHA payload manifest inside archive so remote Colab worker can verify EVERY extracted file!
        payload_manifest = {
            "schema_version": "2.7.0",
            "dev_cohorts_verified_only": sorted(DEV_COHORT_IDS),
            "scgpt_weights_manifest_sha256": weights_man_sha,
            "n_files": len(file_entries),
            "files": file_entries,
        }
        payload_bytes = (json.dumps(payload_manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
        payload_manifest_sha = hashlib.sha256(payload_bytes).hexdigest()
        pinfo = tarfile.TarInfo(name="artifacts/m4/tier2/colab_bundle_payload_manifest.json")
        pinfo.size = len(payload_bytes)
        pinfo.mode = 0o644
        pinfo.uid = 0
        pinfo.gid = 0
        pinfo.uname = "root"
        pinfo.gname = "root"
        pinfo.mtime = 1700000000
        tf.addfile(pinfo, io.BytesIO(payload_bytes))

    with guarded_open(payload_man_host, "wb", stage=STAGE_NAME, repo_root=root) as fh:
        fh.write(payload_bytes)

    bundle_sha = _sha256_file(resolved_tar, repo_root=root)
    manifest = {
        "schema_version": "2.7.0",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "sandbox_info": sb_info,
        "bundle_rel_path": resolved_tar.relative_to(root).as_posix(),
        "bundle_sha256": bundle_sha,
        "payload_manifest_rel_path": payload_man_host.relative_to(root).as_posix(),
        "payload_manifest_sha256": payload_manifest_sha,
        "bundle_size_bytes": int(resolved_tar.stat().st_size),
        "raw_payload_bytes": int(total_bytes),
        "n_files": len(file_entries),
        "scgpt_weights_manifest_sha256": weights_man_sha,
        "verified_pretrained_files": [p.relative_to(root).as_posix() for p in verified_pretrained_paths],
        "verified_mmap_files": [p.relative_to(root).as_posix() for p in verified_mmap_paths],
        "dev_cohorts_verified_only": sorted(DEV_COHORT_IDS),
        "vault_external_included": False,
        "git_included": False,
        "legacy_cache_included": False,
        "files": file_entries,
    }
    with guarded_open(man_path, "w", stage=STAGE_NAME, repo_root=root, encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)
        fh.write("\n")

    print(
        f"[M4-Tier2 bundle] Packaged {len(file_entries)} verified Dev-only files "
        f"({manifest['bundle_size_bytes'] / (1024**2):.1f} MiB) -> {tar_path.name} "
        f"(sha256={bundle_sha[:16]}...)",
        flush=True,
    )
    return manifest


# ---------------------------------------------------------------------------
# Subcommand 2: Local CPU Baselines strictly inside bwrap (ZERO local GPU + LOCO cold-cache!)
# ---------------------------------------------------------------------------

def run_local_cpu_baselines(
    repo_root: Path,
    *,
    output_dir: Optional[Path] = None,
    protocols: Sequence[str] = TIER1_PROTOCOLS,
    representations: Sequence[str] = ("PCA-32", "scGPT-512"),
) -> Dict[str, Any]:
    """Run Classical ML, scPanel, and pure Shortcut Controls on CPU inside bwrap with strict LOCO cold-cache isolation."""
    t_start = time.perf_counter()
    root = repo_root.resolve()
    sb_info = assert_stage_sandbox_active(STAGE_NAME, repo_root=root)
    configure_deterministic_fp32()

    out_dir = (output_dir or (root / "artifacts" / "v2_cache" / "tier2_shards" / "local_cpu_shard")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    splits_path = root / "artifacts" / "m1" / "donor_splits.json"
    with guarded_open(splits_path, "rb", stage=STAGE_NAME, repo_root=root, compute_sha256=True) as fh:
        splits = json.loads(fh.read().decode("utf-8"))

    # Lazy donor-scoped bag store: reads ONLY lineage_bags_index.parquet upfront (ZERO held-out cohort file opens!)
    bag_store = DonorScopedBagStore(root, stage=STAGE_NAME)

    # Read-only scGPT mmap cache (NEVER uses local Arc A750 GPU — CPU only!)
    need_scgpt = any(r.startswith("scGPT") for r in representations)
    scgpt_enc: Optional[ScGPTDeterministicEncoder] = None
    mmap_cache: Optional[LazyMmapEmbeddingCache] = None
    if need_scgpt:
        pdir = root / "artifacts" / "v2_cache" / "pretrained" / "scgpt_human"
        scgpt_enc = ScGPTDeterministicEncoder.from_pretrained_dir(
            pdir, device="cpu", stage=STAGE_NAME, repo_root=root, batch_size=32
        )
        mmap_cache = LazyMmapEmbeddingCache(
            root / "artifacts" / "v2_cache" / "mmap_embeddings",
            stage=STAGE_NAME,
            repo_root=root,
        )

    pred_rows: List[Dict[str, Any]] = []
    eff_rows: List[Dict[str, Any]] = []
    scpanel_rows: List[Dict[str, Any]] = []
    pca_fold_cache: Dict[Tuple[str, ...], Any] = {}

    # Lazy per-bag cache for single-library shortcut features (strictly computed ONLY for requested bags!)
    comp_feat_cache: Dict[str, np.ndarray] = {}
    tech_feat_cache: Dict[str, np.ndarray] = {}
    comp_names_by_lin: Dict[str, List[str]] = {}
    tech_names_ref: List[str] = []

    def _ensure_shortcut_features(bags_subset: Sequence[BagExpressionInput], lin: str) -> None:
        nonlocal tech_names_ref
        missing = [b for b in bags_subset if b.bag_key not in comp_feat_cache or b.bag_key not in tech_feat_cache]
        if not missing:
            return
        c_map, t_map, c_names, t_names, _ = build_shortcut_feature_tables_from_m1_m2(
            root, missing, stage=STAGE_NAME
        )
        comp_feat_cache.update(c_map)
        tech_feat_cache.update(t_map)
        comp_names_by_lin[lin] = list(c_names)
        if not tech_names_ref:
            tech_names_ref = list(t_names)

    def _emit_preds_and_eff(
        protocol: str,
        ofold: str,
        lin: str,
        rep: str,
        mname: str,
        predictor: Any,
        fit_sec: float,
        te_preds: Sequence[Any],
        hp_tag: str = "",
    ) -> None:
        platt = getattr(predictor, "platt", None)
        tau_0 = float(getattr(predictor, "tau_raw_0", 0.0))
        tau_75 = float(getattr(predictor, "tau_raw_sens75", float("nan")))
        for p_res in te_preds:
            y_true = 1 if p_res.tissue_type == "LM" else (0 if p_res.tissue_type == "PT" else -1)
            pred_rows.append(
                {
                    "protocol": protocol,
                    "outer_fold": ofold,
                    "lineage": lin,
                    "representation": rep,
                    "model_name": mname,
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
                    "gamma_star_tag": hp_tag,
                    "mean_beta0": float(p_res.mean_beta0) if p_res.mean_beta0 is not None else float("nan"),
                    "inference_ms": float(p_res.inference_ms),
                }
            )
        eff_rows.append(
            {
                "protocol": protocol,
                "outer_fold": ofold,
                "lineage": lin,
                "representation": rep,
                "model_name": mname,
                "status": str(predictor.status),
                "execution_backend": "local_bwrap:cpu",
                "fit_seconds": round(float(fit_sec), 4),
                "mean_inference_ms": round(float(np.mean([p.inference_ms for p in te_preds])), 4) if te_preds else float("nan"),
                "trainable_params_per_member": int(getattr(predictor, "trainable_params_per_member", 0)),
                "peak_cpu_rss_mib": _peak_cpu_rss_mib(),
                "peak_gpu_alloc_mib": None,
                "hyperparam_tag": hp_tag,
                "platt_a": float(platt.a) if platt else float("nan"),
                "platt_c": float(platt.c) if platt else float("nan"),
                "tau_raw_sens75": tau_75,
                "oof_achieved_sens75": float(getattr(predictor, "oof_achieved_sens75", float("nan"))),
            }
        )

    # Protocol-level Phase A (ALL fits across Classical ML, scPanel, & Shortcut Controls FIRST -> 0 target-cohort opens!)
    # followed strictly by Phase B (test_donors load & predict_bags ONLY after 100% of protocol fits finish!)
    for protocol in protocols:
        outer_tasks = _protocol_outer_tasks(splits, protocol)
        cpu_phase_b: List[Dict[str, Any]] = []

        # === PHASE A: Pure Training-Set Fits ONLY (`train_donors` ONLY!) ===
        for rep in representations:
            for lin in CANONICAL_LINEAGES:
                for mname in CLASSICAL_MODEL_NAMES:
                    t0_c = time.perf_counter()
                    for task in outer_tasks:
                        ofold = task["outer_fold"]
                        tr_donors, te_donors = task["train_donors"], task["test_donors"]
                        assert not (set(tr_donors) & set(te_donors))
                        tr_bags = bag_store.load_lineage_bags_for_donors(lin, tr_donors)
                        t_f = time.perf_counter()
                        predictor = fit_classical_predictor(
                            tr_bags,
                            model_name=mname,
                            representation=rep,
                            inner_splits=task["inner_splits"],
                            scgpt_encoder=scgpt_enc if rep.startswith("scGPT") else None,
                            mmap_cache=mmap_cache if rep.startswith("scGPT") else None,
                            pca_fold_cache=pca_fold_cache if rep.startswith("PCA") else None,
                        )
                        fit_sec = time.perf_counter() - t_f
                        cpu_phase_b.append(
                            {
                                "kind": "classical",
                                "ofold": ofold,
                                "lin": lin,
                                "rep": rep,
                                "mname": mname,
                                "te_donors": te_donors,
                                "predictor": predictor,
                                "fit_sec": fit_sec,
                                "hp_tag": predictor.best_hyperparam.tag() if predictor.best_hyperparam else "",
                            }
                        )
                    print(f"[M4-Tier2 CPU PhaseA] {protocol:15s} | {lin:8s} | {rep:9s} | {mname:16s} | {time.perf_counter()-t0_c:5.1f}s", flush=True)

        for lin in CANONICAL_LINEAGES:
            t0_c = time.perf_counter()
            all_fold_panels: List[Tuple[str, ...]] = []
            for task in outer_tasks:
                ofold = task["outer_fold"]
                tr_donors, te_donors = task["train_donors"], task["test_donors"]
                tr_bags = bag_store.load_lineage_bags_for_donors(lin, tr_donors)
                t_f = time.perf_counter()
                predictor = fit_scpanel_predictor(
                    tr_bags,
                    inner_splits=task["inner_splits"],
                )
                fit_sec = time.perf_counter() - t_f
                j_mean = predictor.panel_stability.get("mean_jaccard", float("nan"))
                p_sz = predictor.panel_stability.get("mean_panel_size", float("nan"))
                hp_tag = f"k={p_sz:.1f}_jaccard={j_mean:.3f}" if np.isfinite(j_mean) else ""
                cpu_phase_b.append(
                    {
                        "kind": "scpanel",
                        "ofold": ofold,
                        "lin": lin,
                        "rep": "GeneExpr",
                        "mname": "scPanel",
                        "te_donors": te_donors,
                        "predictor": predictor,
                        "fit_sec": fit_sec,
                        "hp_tag": hp_tag,
                    }
                )
                for mem in predictor.members:
                    all_fold_panels.append(mem.selected_panel_genes)
                    scpanel_rows.append(
                        {
                            "protocol": protocol,
                            "outer_fold": ofold,
                            "inner_fold": int(mem.fold_idx),
                            "lineage": lin,
                            "panel_size": len(mem.selected_panel_genes),
                            "outer_fold_inner_mean_jaccard": float(j_mean),
                            "selected_genes": ";".join(mem.selected_panel_genes),
                        }
                    )
            cross_stab = compute_panel_jaccard_summary(all_fold_panels)
            scpanel_rows.append(
                {
                    "protocol": protocol,
                    "outer_fold": "ALL_FOLDS_SUMMARY",
                    "inner_fold": -1,
                    "lineage": lin,
                    "panel_size": round(float(cross_stab["mean_panel_size"]), 2),
                    "outer_fold_inner_mean_jaccard": float(cross_stab["mean_jaccard"]),
                    "selected_genes": ";".join(list(cross_stab["gene_frequencies"].keys())[:25]),
                }
            )
            print(
                f"[M4-Tier2 CPU PhaseA] {protocol:15s} | {lin:8s} | GeneExpr  | {'scPanel':16s} | "
                f"mean_k={cross_stab['mean_panel_size']:.1f} | J={cross_stab['mean_jaccard']:.3f} | {time.perf_counter()-t0_c:5.1f}s",
                flush=True,
            )

        for lin in CANONICAL_LINEAGES:
            for cname in SHORTCUT_CONTROL_NAMES:
                t0_c = time.perf_counter()
                for task in outer_tasks:
                    ofold = task["outer_fold"]
                    tr_donors, te_donors = task["train_donors"], task["test_donors"]
                    tr_bags = bag_store.load_lineage_bags_for_donors(lin, tr_donors)
                    if cname in {"Composition-Only", "Technical-Only"}:
                        _ensure_shortcut_features(tr_bags, lin)
                    feats_map = (
                        comp_feat_cache
                        if cname == "Composition-Only"
                        else (tech_feat_cache if cname == "Technical-Only" else None)
                    )
                    fnames = (
                        comp_names_by_lin.get(lin)
                        if cname == "Composition-Only"
                        else (tech_names_ref if cname == "Technical-Only" else None)
                    )
                    t_f = time.perf_counter()
                    predictor = fit_shortcut_control(
                        tr_bags,
                        control_name=cname,
                        inner_splits=task["inner_splits"],
                        precomputed_features=feats_map,
                        feature_names=fnames,
                    )
                    fit_sec = time.perf_counter() - t_f
                    hp_tag = f"C={predictor.best_c:g}" + ("_const_mask" if predictor.all_constant_mask_fallback else "")
                    cpu_phase_b.append(
                        {
                            "kind": "shortcut",
                            "ofold": ofold,
                            "lin": lin,
                            "rep": "ShortcutControl",
                            "mname": cname,
                            "te_donors": te_donors,
                            "predictor": predictor,
                            "fit_sec": fit_sec,
                            "hp_tag": hp_tag,
                        }
                    )
                print(f"[M4-Tier2 CPU PhaseA] {protocol:15s} | {lin:8s} | Shortcut  | {cname:16s} | {time.perf_counter()-t0_c:5.1f}s", flush=True)

        # === PHASE B: Held-Out Target/Test Evaluation ONLY AFTER 100% of Protocol Fits Finished! ===
        for item in cpu_phase_b:
            kind = item["kind"]
            ofold = item["ofold"]
            lin = item["lin"]
            rep = item["rep"]
            mname = item["mname"]
            te_donors = item["te_donors"]
            predictor = item["predictor"]
            fit_sec = item["fit_sec"]
            hp_tag = item["hp_tag"]
            te_bags = bag_store.load_lineage_bags_for_donors(lin, te_donors)
            if kind == "classical":
                te_preds = predictor.predict_bags(
                    te_bags,
                    scgpt_encoder=scgpt_enc if rep.startswith("scGPT") else None,
                    mmap_cache=mmap_cache if rep.startswith("scGPT") else None,
                )
            elif kind == "scpanel":
                te_preds = predictor.predict_bags(te_bags)
            else:
                if mname in {"Composition-Only", "Technical-Only"}:
                    _ensure_shortcut_features(te_bags, lin)
                feats_map = (
                    comp_feat_cache
                    if mname == "Composition-Only"
                    else (tech_feat_cache if mname == "Technical-Only" else None)
                )
                te_preds = predictor.predict_bags(te_bags, precomputed_features=feats_map)
            _emit_preds_and_eff(protocol, ofold, lin, rep, mname, predictor, fit_sec, te_preds, hp_tag)

    gc.collect()
    preds_df = pd.DataFrame(pred_rows)
    eff_df = pd.DataFrame(eff_rows)
    scp_df = pd.DataFrame(scpanel_rows)

    preds_p = validate_path_access(out_dir / "cpu_outer_predictions.parquet", stage=STAGE_NAME, mode="wb", repo_root=root)
    eff_p = validate_path_access(out_dir / "cpu_efficiency_ledger.csv", stage=STAGE_NAME, mode="wb", repo_root=root)
    scp_p = validate_path_access(out_dir / "scpanel_panel_stability.csv", stage=STAGE_NAME, mode="wb", repo_root=root)

    preds_df.to_parquet(preds_p, index=False)
    eff_df.to_csv(eff_p, index=False)
    scp_df.to_csv(scp_p, index=False)

    manifest = {
        "schema_version": "2.7.0",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "sandbox_info": sb_info,
        "wall_seconds": round(time.perf_counter() - t_start, 2),
        "peak_cpu_rss_mib": _peak_cpu_rss_mib(),
        "mmap_cache_stats": dict(mmap_cache.stats) if mmap_cache is not None else {},
        "n_prediction_rows": int(len(preds_df)),
        "n_efficiency_rows": int(len(eff_df)),
        "n_scpanel_rows": int(len(scp_df)),
        "files": {
            "cpu_outer_predictions.parquet": _sha256_file(preds_p, repo_root=root),
            "cpu_efficiency_ledger.csv": _sha256_file(eff_p, repo_root=root),
            "scpanel_panel_stability.csv": _sha256_file(scp_p, repo_root=root),
        },
    }
    with guarded_open(out_dir / "cpu_shard_manifest.json", "w", stage=STAGE_NAME, repo_root=root, encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)
        fh.write("\n")

    print(f"[M4-Tier2 CPU] COMPLETE in {manifest['wall_seconds']}s | pred_rows={len(preds_df)}", flush=True)
    return manifest


# ---------------------------------------------------------------------------
# Subcommand 3: Assemble All Shards, Verify Parity & Completeness, Build Tables/Plots, Register DAG
# ---------------------------------------------------------------------------

def _plot_reliability_calibration(
    all_preds_df: pd.DataFrame,
    out_png: Path,
) -> None:
    """Generate code-rendered Task A lesion-weighted Reliability Calibration Plots for Table T1 & Table T2."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0), dpi=150)
    highlight_models = [
        ("PairedBgMIL", "scGPT-512", "PairedBgMIL (scGPT-512)"),
        ("PairedBgMIL", "PCA-32", "PairedBgMIL (PCA-32)"),
        ("Paired-ABMIL", "PCA-32", "Paired-ABMIL (PCA-32)"),
        ("MeanPool-Linear", "PCA-32", "MeanPool-Linear (PCA-32)"),
        ("MixMIL", "PCA-32", "MixMIL (PCA-32)"),
        ("ElasticNet", "PCA-32", "ElasticNet (PCA-32)"),
    ]
    bins = np.linspace(0.0, 1.0, 6)

    for ax, (proto, title) in zip(
        axes,
        [("Dev245_5Fold", "Table T1: Dev245_5Fold (Integer UMI)"), ("JointDev_5Fold", "Table T2: JointDev_5Fold (Continuous Track)")],
    ):
        ax.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="gray", linewidth=1.0, label="Perfect calibration")
        sub_p = all_preds_df[
            (all_preds_df["protocol"] == proto)
            & (~all_preds_df["is_abstained"].astype(bool))
            & (all_preds_df["tissue_type"].isin(["PT", "LM"]))
        ]
        for mname, rep, lbl in highlight_models:
            df_m = sub_p[(sub_p["model_name"] == mname) & (sub_p["representation"] == rep)]
            if len(df_m) < 5:
                continue
            # Compute Task A hierarchical tumor lesion weights per lineage (equal weight across 3 lineages!)
            p_list: List[np.ndarray] = []
            y_list: List[np.ndarray] = []
            w_list: List[np.ndarray] = []
            for _, grp_l in df_m.groupby("lineage", sort=True):
                metas = [
                    BagMeta(
                        bag_key=str(r.bag_key),
                        cohort_id=str(r.cohort_id),
                        donor_uid=str(r.donor_uid),
                        tissue_type=str(r.tissue_type),
                        lesion_uid=str(r.lesion_uid),
                        library_uid=str(r.library_uid),
                        lineage=str(r.lineage),
                    )
                    for r in grp_l.itertuples(index=False)
                ]
                w_l = compute_lesion_weights(metas)
                w_sum = float(np.sum(w_l))
                if w_sum > 0.0:
                    w_l = w_l / w_sum
                p_list.append(grp_l["p_T"].to_numpy(dtype=np.float64))
                y_list.append((grp_l["tissue_type"] == "LM").astype(np.float64).to_numpy())
                w_list.append(w_l)
            p_vals = np.concatenate(p_list)
            y_vals = np.concatenate(y_list)
            w_vals = np.concatenate(w_list)

            xs: List[float] = []
            ys: List[float] = []
            for b_i in range(len(bins) - 1):
                lo, hi = bins[b_i], bins[b_i + 1]
                mask = (p_vals >= lo) & (p_vals <= hi if b_i == len(bins) - 2 else p_vals < hi)
                w_bin = float(np.sum(w_vals[mask])) if np.any(mask) else 0.0
                if w_bin > 0.0:
                    xs.append(float(np.sum(w_vals[mask] * p_vals[mask]) / w_bin))
                    ys.append(float(np.sum(w_vals[mask] * y_vals[mask]) / w_bin))
            if xs:
                ax.plot(xs, ys, marker="o", linewidth=1.6, markersize=5, label=lbl)

        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Lesion-Weighted Mean Predicted Probability p_T")
        ax.set_ylabel("Lesion-Weighted Observed LM Fraction")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="lower right")

    fig.suptitle("CRLM V2.7 M4 Calibration Reliability Curves (Lesion-Weighted Outer OOF Tumor Bags)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def _expected_outer_bags_by_protocol_lineage(
    splits: Mapping[str, Any],
    m2_df: pd.DataFrame,
) -> Tuple[Dict[Tuple[str, str, str], Set[str]], Dict[Tuple[str, str], int]]:
    """Compute exact expected eligible outer-test bag_keys per `(protocol, outer_fold, lineage)` and total M2 bag counts."""
    exp_bags: Dict[Tuple[str, str, str], Set[str]] = {}
    m2_total_counts: Dict[Tuple[str, str], int] = {}

    for protocol in TIER1_PROTOCOLS:
        outer_tasks = _protocol_outer_tasks(splits, protocol)
        all_test_donors: Set[str] = set()
        for task in outer_tasks:
            ofold = task["outer_fold"]
            te_set = set(task["test_donors"])
            all_test_donors |= te_set
            for lin in CANONICAL_LINEAGES:
                sub = m2_df[
                    (m2_df["lineage"] == lin)
                    & (m2_df["donor_uid"].isin(te_set))
                    & (m2_df["is_eligible"].astype(bool))
                ]
                exp_bags[(protocol, ofold, lin)] = {
                    f"{r.library_uid}::{lin}" for r in sub.itertuples(index=False)
                }
            # PanImmune eligible bags = unique libraries in test_donors with >= 50 total pure immune cells
            sub_lib = m2_df[m2_df["donor_uid"].isin(te_set)].groupby("library_uid")["n_pure_cells"].sum()
            exp_bags[(protocol, ofold, "PanImmune")] = {
                f"{lib_uid}::PanImmune" for lib_uid, cnt in sub_lib.items() if int(cnt) >= 50
            }

        for lin in CANONICAL_LINEAGES:
            m2_total_counts[(protocol, lin)] = int(
                len(m2_df[(m2_df["lineage"] == lin) & (m2_df["donor_uid"].isin(all_test_donors))])
            )
        m2_total_counts[(protocol, "PanImmune")] = int(
            m2_df[m2_df["donor_uid"].isin(all_test_donors)]["library_uid"].nunique()
        )
    return exp_bags, m2_total_counts


def _validate_tier2_completeness(
    tier2_preds_df: pd.DataFrame,
    splits: Mapping[str, Any],
    m2_df: pd.DataFrame,
) -> Dict[Tuple[str, str], int]:
    """Assert ZERO missing `(protocol, outer_fold, lineage, representation, model_name)` combos or outer-test bags."""
    exp_bags, m2_total_counts = _expected_outer_bags_by_protocol_lineage(splits, m2_df)

    expected_specs: List[Tuple[str, str, str, str, str]] = []
    for protocol in TIER1_PROTOCOLS:
        outer_folds = [t["outer_fold"] for t in _protocol_outer_tasks(splits, protocol)]
        for ofold in outer_folds:
            # Classical ML (4 models x 2 reps x 3 lineages)
            for rep in ("PCA-32", "scGPT-512"):
                for lin in CANONICAL_LINEAGES:
                    for mname in CLASSICAL_MODEL_NAMES:
                        expected_specs.append((protocol, ofold, lin, rep, mname))
                    for mname in STEPWISE_LINEAGE_MODELS:
                        expected_specs.append((protocol, ofold, lin, rep, mname))
                    expected_specs.append((protocol, ofold, lin, rep, "MixMIL"))
                    for mname in HACTA_MODEL_NAMES:
                        expected_specs.append((protocol, ofold, lin, rep, mname))
                expected_specs.append((protocol, ofold, "PanImmune", rep, PAN_IMMUNE_MODEL))
            # scPanel + 3 Shortcut Controls (3 lineages)
            for lin in CANONICAL_LINEAGES:
                expected_specs.append((protocol, ofold, lin, "GeneExpr", "scPanel"))
                for cname in SHORTCUT_CONTROL_NAMES:
                    expected_specs.append((protocol, ofold, lin, "ShortcutControl", cname))
            # Strict two-table scMILD routing
            if protocol == "Dev245_5Fold":
                for lin in CANONICAL_LINEAGES:
                    expected_specs.append((protocol, ofold, lin, SCMILD_RAW_COUNT_REPRESENTATION, SCMILD_RAW_COUNT_MODEL))
            elif protocol == "JointDev_5Fold":
                for lin in CANONICAL_LINEAGES:
                    expected_specs.append((protocol, ofold, lin, SCMILD_CONTINUOUS_REPRESENTATION, SCMILD_CONTINUOUS_MODEL))

    grouped_keys: Dict[Tuple[str, str, str, str, str], Set[str]] = {}
    for row in tier2_preds_df.itertuples(index=False):
        k = (str(row.protocol), str(row.outer_fold), str(row.lineage), str(row.representation), str(row.model_name))
        grouped_keys.setdefault(k, set()).add(str(row.bag_key))

    expected_spec_set = set(expected_specs)
    unexpected_combos = sorted(set(grouped_keys.keys()) - expected_spec_set)
    if unexpected_combos:
        raise RuntimeError(
            f"UNEXPECTED EXTRA TIER-2 PREDICTION GROUPS: {len(unexpected_combos)} unexpected "
            f"(protocol,fold,lineage,rep,model) combos! First 5: {unexpected_combos[:5]}"
        )

    missing_combos: List[Tuple[str, str, str, str, str]] = []
    mismatched_bags: List[str] = []
    expected_total_rows = 0
    for spec in expected_specs:
        proto, ofold, lin, rep, mname = spec
        exp_set = exp_bags[(proto, ofold, lin)]
        expected_total_rows += len(exp_set)
        got_set = grouped_keys.get(spec)
        if got_set is None:
            missing_combos.append(spec)
            continue
        if got_set != exp_set:
            mismatched_bags.append(
                f"{spec}: missing={len(exp_set - got_set)}, extra={len(got_set - exp_set)}"
            )

    if missing_combos:
        raise RuntimeError(
            f"INCOMPLETE TIER-2 SHARDS: {len(missing_combos)} expected (protocol,fold,lineage,rep,model) combos missing! "
            f"First 5: {missing_combos[:5]}"
        )
    if mismatched_bags:
        raise RuntimeError(
            f"INCOMPLETE TIER-2 BAGS: {len(mismatched_bags)} combos have missing/extra outer-test bags! "
            f"First 5: {mismatched_bags[:5]}"
        )
    if len(tier2_preds_df) != expected_total_rows:
        raise RuntimeError(
            f"TIER-2 ROW COUNT MISMATCH: got {len(tier2_preds_df)} rows != expected {expected_total_rows} rows!"
        )
    return m2_total_counts


def _compute_metrics_table_for_protocol(
    preds_df: pd.DataFrame,
    eff_df: pd.DataFrame,
    *,
    protocol: str,
    pascient_status: str,
    m2_total_counts: Mapping[Tuple[str, str], int],
    n_boot: int = 10000,
) -> pd.DataFrame:
    """Compute per-lineage + 3-lineage macro-average 8-dimension metrics matching Tier-1 end-to-end coverage + PaSCient row."""
    sub_p = preds_df[preds_df["protocol"] == protocol]
    sub_e = eff_df[eff_df["protocol"] == protocol]
    rows: List[Dict[str, Any]] = []

    sig_params = inspect.signature(compute_eight_dimension_metrics).parameters
    supports_boot = "n_boot" in sig_params
    supports_boot_tokens = "boot_seed_tokens" in sig_params

    combos = sorted(
        {(str(r.representation), str(r.model_name)) for r in sub_p.itertuples(index=False)}
    )
    for rep, mname in combos:
        sub_cm = sub_p[(sub_p["representation"] == rep) & (sub_p["model_name"] == mname)]
        lineages_here = sorted(sub_cm["lineage"].astype(str).unique().tolist())
        per_lin_rows: List[Dict[str, Any]] = []

        for lin in lineages_here:
            df_l = sub_cm[sub_cm["lineage"] == lin]
            ef_l = sub_e[
                (sub_e["lineage"] == lin) & (sub_e["representation"] == rep) & (sub_e["model_name"] == mname)
            ]
            tot_fit = float(ef_l["fit_seconds"].sum()) if len(ef_l) else 0.0
            n_par = int(round(float(ef_l["trainable_params_per_member"].mean()))) if len(ef_l) else 0

            kw_extra: Dict[str, Any] = {}
            if supports_boot:
                kw_extra["n_boot"] = int(n_boot)
            if supports_boot_tokens:
                kw_extra["boot_seed_tokens"] = (protocol, lin, rep, mname)

            m_dict = compute_eight_dimension_metrics(
                df_l,
                total_fit_seconds=tot_fit,
                trainable_params_per_member=n_par,
                **kw_extra,
            )
            # Reconcile unified end-to-end vs conditional coverage identically across Tier-1 & Tier-2 rows!
            n_elig = int(m_dict.get("n_bags_eligible", len(df_l)))
            n_pred = int(m_dict.get("n_bags_predicted", 0))
            n_m2_tot = max(int(m2_total_counts.get((protocol, lin), int(m_dict.get("n_bags_m2_total", n_elig)))), n_elig)
            m_dict["n_bags_m2_total"] = n_m2_tot
            m_dict["n_bags_eligible"] = n_elig
            m_dict["n_bags_predicted"] = n_pred
            m_dict["coverage_rate"] = float(n_pred) / float(n_m2_tot) if n_m2_tot > 0 else float("nan")
            m_dict["coverage_rate_given_eligible"] = float(n_pred) / float(n_elig) if n_elig > 0 else float("nan")

            row_out = {
                "protocol": protocol,
                "lineage": lin,
                "representation": rep,
                "model_name": mname,
                "availability_status": "EVALUATED",
                **m_dict,
            }
            rows.append(row_out)
            if lin in CANONICAL_LINEAGES:
                per_lin_rows.append(row_out)

        if len(per_lin_rows) == 3:
            macro_row: Dict[str, Any] = {
                "protocol": protocol,
                "lineage": "MACRO_AVG_3LINEAGES",
                "representation": rep,
                "model_name": mname,
                "availability_status": "EVALUATED",
            }
            sum_cols = {
                "n_bags_m2_total",
                "n_bags_eligible",
                "n_bags_predicted",
                "n_tumor_bags",
                "n_normal_bags",
                "n_normal_donor_organs",
                "norm_donor_organ_pos_count_at_0",
                "norm_donor_organ_pos_count_at_sens75",
                "n_pair",
                "pair_wins",
                "pair_ties",
                "pair_losses",
                "n_quartet",
                "n_lineages_averaged",
                "n_lineages_with_quartet",
                "total_fit_seconds",
            }
            for key in per_lin_rows[0].keys():
                if key in {"protocol", "lineage", "representation", "model_name", "availability_status"}:
                    continue
                vals = [r[key] for r in per_lin_rows]
                if key in sum_cols:
                    macro_row[key] = float(np.nansum(vals)) if key == "total_fit_seconds" else int(np.nansum(vals))
                elif key == "trainable_params_per_member":
                    macro_row[key] = int(round(float(np.mean(vals))))
                else:
                    fin = [float(v) for v in vals if v is not None and np.isfinite(float(v))]
                    macro_row[key] = float(np.mean(fin)) if fin else float("nan")
            macro_row["n_lineages_averaged"] = int(len(per_lin_rows))
            macro_row["n_lineages_with_quartet"] = int(sum(1 for r in per_lin_rows if int(r.get("n_quartet", 0)) > 0))
            # Compute macro coverage rates directly from summed macro counts so rates ALWAYS match summed denominators!
            macro_row["coverage_rate"] = (
                float(macro_row["n_bags_predicted"]) / float(macro_row["n_bags_m2_total"])
                if int(macro_row["n_bags_m2_total"]) > 0
                else float("nan")
            )
            macro_row["coverage_rate_given_eligible"] = (
                float(macro_row["n_bags_predicted"]) / float(macro_row["n_bags_eligible"])
                if int(macro_row["n_bags_eligible"]) > 0
                else float("nan")
            )
            rows.append(macro_row)

    # Explicit non-fabricated PaSCient disclosure row from M0 audit
    rows.append(
        {
            "protocol": protocol,
            "lineage": "MACRO_AVG_3LINEAGES",
            "representation": "Pretrained-PatientFM",
            "model_name": "PaSCient",
            "availability_status": pascient_status,
            "n_bags_m2_total": 0,
            "n_bags_eligible": 0,
            "n_bags_predicted": 0,
            "coverage_rate": float("nan"),
            "coverage_rate_given_eligible": float("nan"),
            "weighted_auroc": float("nan"),
        }
    )
    return pd.DataFrame(rows)


def _validate_parity_report_and_extract_sessions(
    parity_data: Mapping[str, Any],
    *,
    parity_path: Path,
    expected_bundle_sha: str,
    expected_payload_sha: str,
    expected_ref_npz_sha: str,
    require_real_cuda_gpu: bool,
) -> Dict[str, Dict[str, Any]]:
    """Verify non-TF32 FP32 parity (< 1e-5), complete key set, cryptographic bundle/ref binding, and CUDA GPU evidence."""
    if parity_data.get("overall_pass") is not True:
        raise RuntimeError(f"Refusing to assemble Tier-2 with failing Colab GPU FP32 parity report: {parity_path}")
    if float(parity_data.get("max_cpu_vs_gpu_abs_diff", 1.0)) >= 1e-5:
        raise RuntimeError(f"Colab GPU FP32 parity max diff >= 1e-5: {parity_data.get('max_cpu_vs_gpu_abs_diff')}")

    if str(parity_data.get("reference_cpu_npz_sha256", "")) != expected_ref_npz_sha:
        raise RuntimeError(
            f"Parity report reference_cpu_npz_sha256={parity_data.get('reference_cpu_npz_sha256')!r} "
            f"!= physical parity_ref_cpu.npz sha256={expected_ref_npz_sha!r}!"
        )
    if str(parity_data.get("bundle_sha256", "")) != expected_bundle_sha:
        raise RuntimeError(
            f"Parity report bundle_sha256={parity_data.get('bundle_sha256')!r} "
            f"!= bundle manifest sha256={expected_bundle_sha!r}!"
        )
    if str(parity_data.get("payload_manifest_sha256", "")) != expected_payload_sha:
        raise RuntimeError(
            f"Parity report payload_manifest_sha256={parity_data.get('payload_manifest_sha256')!r} "
            f"!= bundle manifest payload_manifest_sha256={expected_payload_sha!r}!"
        )

    sessions_raw = parity_data.get("sessions")
    if isinstance(sessions_raw, dict) and sessions_raw:
        session_map: Dict[str, Dict[str, Any]] = {str(k): dict(v) for k, v in sessions_raw.items()}
    else:
        sname = str(parity_data.get("session_name", "")).strip()
        if not sname:
            raise RuntimeError(f"Parity report missing session_name: {parity_path}")
        session_map = {sname: dict(parity_data)}

    expected_key_set = set(EXPECTED_PARITY_KEYS)
    for sname, srep in session_map.items():
        if srep.get("overall_pass") is not True:
            raise RuntimeError(f"Colab GPU parity session '{sname}' failed overall_pass!")
        if float(srep.get("max_cpu_vs_gpu_abs_diff", 1.0)) >= 1e-5:
            raise RuntimeError(f"Colab GPU parity session '{sname}' max diff >= 1e-5!")
        per_model = srep.get("per_model_parity", {})
        if not isinstance(per_model, dict) or set(per_model.keys()) != expected_key_set:
            raise RuntimeError(
                f"Colab GPU parity session '{sname}' incomplete per_model_parity keys: "
                f"got={sorted(per_model.keys()) if isinstance(per_model, dict) else None}, "
                f"expected={sorted(expected_key_set)}"
            )
        if not all(bool(v.get("pass")) for v in per_model.values()):
            raise RuntimeError(f"Colab GPU parity session '{sname}' has failing model entries!")
        fp32 = srep.get("inference_contract", {}).get("fp32_config", {})
        if fp32.get("cuda_matmul_allow_tf32") is not False or fp32.get("cudnn_allow_tf32") is not False:
            raise RuntimeError(f"Colab GPU parity session '{sname}' missing allow_tf32 == False!")
        if str(srep.get("reference_cpu_npz_sha256", "")) != expected_ref_npz_sha:
            raise RuntimeError(f"Colab GPU parity session '{sname}' reference_cpu_npz_sha256 mismatch vs physical NPZ!")
        if str(srep.get("bundle_sha256", "")) != expected_bundle_sha:
            raise RuntimeError(f"Colab GPU parity session '{sname}' bundle_sha256 mismatch vs bundle manifest!")
        if str(srep.get("payload_manifest_sha256", "")) != expected_payload_sha:
            raise RuntimeError(f"Colab GPU parity session '{sname}' payload_manifest_sha256 mismatch vs bundle manifest!")
        if require_real_cuda_gpu:
            dev_s = str(srep.get("device", "")).lower()
            gpu_n = str(srep.get("gpu_name", "")).strip().lower()
            cuda_v = srep.get("cuda_version")
            if (not dev_s.startswith("cuda")) or (gpu_n in {"", "cpu", "unknown"}) or (not cuda_v):
                raise RuntimeError(
                    f"PRODUCTION PARITY REJECTED: session '{sname}' is NOT a verified CUDA GPU "
                    f"(device={dev_s!r}, gpu_name={gpu_n!r}, cuda_version={cuda_v!r})!"
                )
    return session_map


def assemble_and_register_tier2(
    repo_root: Path,
    *,
    cpu_shard_dir: Optional[Path] = None,
    gpu_shard_dirs: Optional[Sequence[Path]] = None,
    parity_report_path: Optional[Path] = None,
    parity_ref_npz_path: Optional[Path] = None,
    bundle_manifest_path: Optional[Path] = None,
    require_real_cuda_gpu: bool = True,
) -> Dict[str, Any]:
    """Merge local CPU + Colab GPU Tier-2 shards with Tier-1, verify completeness & parity binding, and register DAG."""
    t_start = time.perf_counter()
    root = repo_root.resolve()
    sb_info = assert_stage_sandbox_active(STAGE_NAME, repo_root=root)

    # 1. Verify mandatory inputs: Tier-1 outputs, PaSCient M0 audit, Colab GPU FP32 parity proof, bundle manifest
    t1_preds_p = root / "artifacts" / "m4" / "tier1" / "tier1_outer_predictions.parquet"
    t1_eff_p = root / "artifacts" / "m4" / "tier1" / "tier1_runtime_efficiency_ledger.csv"
    t1_summary_p = root / "artifacts" / "m4" / "tier1" / "tier1_summary_report.json"
    pascient_p = root / "artifacts" / "m0" / "pascient_availability.json"
    splits_p = root / "artifacts" / "m1" / "donor_splits.json"
    m1_qc_p = root / "artifacts" / "m1" / "library_qc_summary.csv"
    m2_idx_p = root / "artifacts" / "m2" / "lineage_bags_index.parquet"
    weights_man_p = root / "artifacts" / "m4" / "scgpt_weights_manifest.json"
    tier0_p = root / "artifacts" / "m4" / "tier0_resource_pilot.json"
    parity_p = (parity_report_path or (root / "artifacts" / "m4" / "colab_gpu_parity_report.json")).resolve()
    ref_npz_p = (parity_ref_npz_path or (root / "artifacts" / "v2_cache" / "colab_bundles" / "parity_ref_cpu.npz")).resolve()
    bundle_man_p = (bundle_manifest_path or (root / "artifacts" / "m4" / "tier2" / "colab_dev_bundle_manifest.json")).resolve()

    for req_p in (
        t1_preds_p, t1_eff_p, t1_summary_p, pascient_p, splits_p, m1_qc_p, m2_idx_p,
        weights_man_p, tier0_p, parity_p, ref_npz_p, bundle_man_p,
    ):
        if not req_p.is_file():
            raise FileNotFoundError(f"Mandatory M4 Tier-2 assembly input missing: {req_p}")

    with guarded_open(pascient_p, "rb", stage=STAGE_NAME, repo_root=root, compute_sha256=True) as fh:
        pascient_data = json.loads(fh.read().decode("utf-8"))
    pascient_status = str(pascient_data["status"])
    if pascient_status != "UNAVAILABLE_AUTHOR_GATED":
        raise RuntimeError(f"Unexpected PaSCient status={pascient_status!r} in {pascient_p}")

    with guarded_open(splits_p, "rb", stage=STAGE_NAME, repo_root=root, compute_sha256=True) as fh:
        splits = json.loads(fh.read().decode("utf-8"))
    validate_path_access(m2_idx_p, stage=STAGE_NAME, mode="rb", repo_root=root, compute_sha256=True)
    m2_df = pd.read_parquet(m2_idx_p)

    # Verify physical bundle archive & payload manifest on disk BEFORE validating parity & shards!
    with guarded_open(bundle_man_p, "rb", stage=STAGE_NAME, repo_root=root, compute_sha256=True) as fh:
        bundle_man = json.loads(fh.read().decode("utf-8"))
    if bundle_man.get("vault_external_included") is not False or bundle_man.get("git_included") is not False:
        raise RuntimeError("Invalid colab_dev_bundle_manifest.json anti-leakage flags!")
    expected_bundle_sha = str(bundle_man.get("bundle_sha256", ""))
    expected_payload_sha = str(bundle_man.get("payload_manifest_sha256", ""))
    if len(expected_bundle_sha) != 64:
        raise RuntimeError("Invalid bundle_sha256 in colab_dev_bundle_manifest.json!")
    if len(expected_payload_sha) != 64:
        raise RuntimeError("Invalid payload_manifest_sha256 in colab_dev_bundle_manifest.json!")

    bundle_tar_p = _confine_manifest_file(root, str(bundle_man["bundle_rel_path"]), repo_root=root)
    actual_tar_sha = _sha256_file(bundle_tar_p, repo_root=root)
    if actual_tar_sha != expected_bundle_sha:
        raise RuntimeError(
            f"Colab bundle tar SHA-256 drifted on disk: expected={expected_bundle_sha}, actual={actual_tar_sha}"
        )

    payload_rel_raw = bundle_man.get("payload_manifest_rel_path")
    if not isinstance(payload_rel_raw, str) or not payload_rel_raw.strip():
        raise RuntimeError(
            "Missing mandatory payload_manifest_rel_path in colab_dev_bundle_manifest.json!"
        )
    payload_man_p = _confine_manifest_file(root, payload_rel_raw.strip(), repo_root=root)
    actual_payload_sha = _sha256_file(payload_man_p, repo_root=root)
    if actual_payload_sha != expected_payload_sha:
        raise RuntimeError(
            f"Colab payload manifest SHA-256 drifted on disk: expected={expected_payload_sha}, actual={actual_payload_sha}"
        )

    # Hash physical CPU parity reference NPZ directly on disk & cross-bind parity report!
    actual_ref_npz_sha = _sha256_file(ref_npz_p, repo_root=root)
    with guarded_open(parity_p, "rb", stage=STAGE_NAME, repo_root=root, compute_sha256=True) as fh:
        parity_data = json.loads(fh.read().decode("utf-8"))
    verified_sessions = _validate_parity_report_and_extract_sessions(
        parity_data,
        parity_path=parity_p,
        expected_bundle_sha=expected_bundle_sha,
        expected_payload_sha=expected_payload_sha,
        expected_ref_npz_sha=actual_ref_npz_sha,
        require_real_cuda_gpu=require_real_cuda_gpu,
    )

    # Load Tier-1 predictions & efficiency
    validate_path_access(t1_preds_p, stage=STAGE_NAME, mode="rb", repo_root=root, compute_sha256=True)
    validate_path_access(t1_eff_p, stage=STAGE_NAME, mode="rb", repo_root=root, compute_sha256=True)
    t1_preds_df = pd.read_parquet(t1_preds_p)
    t1_eff_df = pd.read_csv(t1_eff_p)
    if "execution_backend" not in t1_eff_df.columns:
        t1_eff_df["execution_backend"] = "local_bwrap:xpu_or_cpu"
    if "peak_gpu_alloc_mib" not in t1_eff_df.columns and "peak_xpu_alloc_mib" in t1_eff_df.columns:
        t1_eff_df["peak_gpu_alloc_mib"] = t1_eff_df["peak_xpu_alloc_mib"]

    # Load Local CPU shard & verify confined manifest SHA-256 digests
    cpu_dir = (cpu_shard_dir or (root / "artifacts" / "v2_cache" / "tier2_shards" / "local_cpu_shard")).resolve()
    cpu_preds_p = _confine_manifest_file(cpu_dir, "cpu_outer_predictions.parquet", repo_root=root)
    cpu_eff_p = _confine_manifest_file(cpu_dir, "cpu_efficiency_ledger.csv", repo_root=root)
    cpu_scp_p = _confine_manifest_file(cpu_dir, "scpanel_panel_stability.csv", repo_root=root)
    cpu_man_p = _confine_manifest_file(cpu_dir, "cpu_shard_manifest.json", repo_root=root)
    with guarded_open(cpu_man_p, "rb", stage=STAGE_NAME, repo_root=root, compute_sha256=True) as fh:
        cpu_man = json.loads(fh.read().decode("utf-8"))
    required_cpu_files = {
        "cpu_outer_predictions.parquet",
        "cpu_efficiency_ledger.csv",
        "scpanel_panel_stability.csv",
    }
    cpu_files_map = cpu_man.get("files")
    if not isinstance(cpu_files_map, dict) or set(cpu_files_map.keys()) != required_cpu_files:
        raise RuntimeError(
            f"Local CPU shard manifest missing required file digests: "
            f"got={sorted(cpu_files_map.keys()) if isinstance(cpu_files_map, dict) else None}, "
            f"expected={sorted(required_cpu_files)}"
        )
    for fname, exp_sha in cpu_files_map.items():
        fp = _confine_manifest_file(cpu_dir, str(fname), repo_root=root)
        act_sha = _sha256_file(fp, repo_root=root)
        if act_sha != exp_sha:
            raise RuntimeError(f"Local CPU shard SHA-256 mismatch for {fname}: expected={exp_sha}, actual={act_sha}")
    cpu_preds_df = pd.read_parquet(cpu_preds_p)
    cpu_eff_df = pd.read_csv(cpu_eff_p)
    scpanel_df = pd.read_csv(cpu_scp_p)
    shard_dag_inputs: List[Path] = [cpu_preds_p, cpu_eff_p, cpu_scp_p, cpu_man_p]

    # Load Colab GPU shard(s) & cryptographically cross-bind bundle + parity + session + confined SHA-256s!
    g_dirs = list(gpu_shard_dirs) if gpu_shard_dirs else [root / "artifacts" / "v2_cache" / "tier2_shards" / "colab_gpu_shard"]
    gpu_pred_parts: List[pd.DataFrame] = []
    gpu_gene_parts: List[pd.DataFrame] = []
    gpu_eff_parts: List[pd.DataFrame] = []
    scmild_stab_parts: List[pd.DataFrame] = []
    gpu_shard_manifests: List[Dict[str, Any]] = []

    for gd in g_dirs:
        gdir = gd.resolve()
        gm = _confine_manifest_file(gdir, "gpu_shard_manifest.json", repo_root=root)
        with guarded_open(gm, "rb", stage=STAGE_NAME, repo_root=root, compute_sha256=True) as fh:
            gman = json.loads(fh.read().decode("utf-8"))

        # Verify non-TF32 FP32 config
        g_fp32 = gman.get("fp32_config", {})
        if g_fp32.get("cuda_matmul_allow_tf32") is not False or g_fp32.get("cudnn_allow_tf32") is not False:
            raise RuntimeError(f"GPU shard {gdir} missing non-TF32 FP32 lock in manifest!")

        # Cross-bind bundle_sha256, payload_manifest_sha256, session_name, gpu_name, device, parity ref SHA-256, & n_steps!
        if str(gman.get("bundle_sha256", "")) != expected_bundle_sha:
            raise RuntimeError(
                f"GPU shard {gdir} bundle_sha256 mismatch: shard={gman.get('bundle_sha256')!r} != bundle={expected_bundle_sha!r}"
            )
        if str(gman.get("payload_manifest_sha256", "")) != expected_payload_sha:
            raise RuntimeError(
                f"GPU shard {gdir} payload_manifest_sha256 mismatch: "
                f"shard={gman.get('payload_manifest_sha256')!r} != bundle={expected_payload_sha!r}"
            )
        raw_n_steps = gman.get("n_steps")
        if not isinstance(raw_n_steps, int) or isinstance(raw_n_steps, bool) or raw_n_steps < 1:
            raise RuntimeError(f"GPU shard {gdir} missing valid integer n_steps in manifest: {raw_n_steps!r}")
        if require_real_cuda_gpu and raw_n_steps != REQUIRED_PRODUCTION_N_STEPS:
            raise RuntimeError(
                f"PRODUCTION TRAINING BUDGET REJECTED: GPU shard {gdir} recorded n_steps={raw_n_steps} != {REQUIRED_PRODUCTION_N_STEPS}!"
            )
        shard_sess = str(gman.get("session_name", ""))
        if shard_sess not in verified_sessions:
            raise RuntimeError(
                f"GPU shard {gdir} session_name={shard_sess!r} not verified in parity report sessions {sorted(verified_sessions.keys())}!"
            )
        srep = verified_sessions[shard_sess]
        if str(gman.get("gpu_name", "")) != str(srep.get("gpu_name", "")) or str(gman.get("device", "")) != str(srep.get("device", "")):
            raise RuntimeError(
                f"GPU shard {gdir} hardware mismatch vs parity session '{shard_sess}': "
                f"shard=({gman.get('gpu_name')}, {gman.get('device')}) != parity=({srep.get('gpu_name')}, {srep.get('device')})"
            )
        if str(gman.get("parity_ref_npz_sha256", "")) != actual_ref_npz_sha:
            raise RuntimeError(
                f"GPU shard {gdir} parity_ref_npz_sha256 mismatch vs physical parity_ref_cpu.npz!"
            )

        # Require ALL 4 mandatory GPU shard files in manifest["files"] & verify confined SHA-256 of EVERY file!
        required_gpu_files = {
            "gpu_outer_predictions.parquet",
            "gpu_gene_attributions.parquet",
            "gpu_efficiency_ledger.csv",
            "scmild_attribution_stability.csv",
        }
        gpu_files_map = gman.get("files")
        if not isinstance(gpu_files_map, dict) or set(gpu_files_map.keys()) != required_gpu_files:
            raise RuntimeError(
                f"GPU shard {gdir} manifest missing required file digests: "
                f"got={sorted(gpu_files_map.keys()) if isinstance(gpu_files_map, dict) else None}, "
                f"expected={sorted(required_gpu_files)}"
            )
        for fname, exp_sha in gpu_files_map.items():
            fp = _confine_manifest_file(gdir, str(fname), repo_root=root)
            act_sha = _sha256_file(fp, repo_root=root)
            if act_sha != exp_sha:
                raise RuntimeError(f"GPU shard {gdir} SHA-256 mismatch for {fname}: expected={exp_sha}, actual={act_sha}")

        gp = _confine_manifest_file(gdir, "gpu_outer_predictions.parquet", repo_root=root)
        gg = _confine_manifest_file(gdir, "gpu_gene_attributions.parquet", repo_root=root)
        ge = _confine_manifest_file(gdir, "gpu_efficiency_ledger.csv", repo_root=root)
        gs = _confine_manifest_file(gdir, "scmild_attribution_stability.csv", repo_root=root)
        shard_dag_inputs.extend([gp, gg, ge, gs, gm])
        gpu_shard_manifests.append(gman)

        gpu_pred_parts.append(pd.read_parquet(gp))
        gpu_gene_parts.append(pd.read_parquet(gg))
        gpu_eff_parts.append(pd.read_csv(ge))
        if gs.stat().st_size > 5:
            scmild_stab_parts.append(pd.read_csv(gs))

    tier2_preds_df = pd.concat([cpu_preds_df, *gpu_pred_parts], ignore_index=True)
    tier2_gene_df = (
        pd.concat(gpu_gene_parts, ignore_index=True)
        if gpu_gene_parts
        else pd.DataFrame(
            columns=[
                "protocol", "outer_fold", "lineage", "representation", "model_name",
                "bag_key", "donor_uid", "tissue_type", "gene", "operator_gene_weight", "gene_attribution",
            ]
        )
    )
    tier2_eff_df = pd.concat([cpu_eff_df, *gpu_eff_parts], ignore_index=True)
    scmild_stab_df = pd.concat(scmild_stab_parts, ignore_index=True) if scmild_stab_parts else pd.DataFrame()

    # Enforce strict two-table routing integrity, exact shard completeness, & zero duplicate keys!
    t1_models = set(tier2_preds_df.loc[tier2_preds_df["protocol"] == "Dev245_5Fold", "model_name"].astype(str))
    t2_models = set(tier2_preds_df.loc[tier2_preds_df["protocol"] == "JointDev_5Fold", "model_name"].astype(str))
    loco_models = set(
        tier2_preds_df.loc[tier2_preds_df["protocol"].isin(["LOCO_245_to_164", "LOCO_164_to_245"]), "model_name"].astype(str)
    )
    if SCMILD_CONTINUOUS_MODEL in t1_models:
        raise RuntimeError(f"TABLE ROUTING VIOLATION: {SCMILD_CONTINUOUS_MODEL} appeared in Table T1 (Dev245_5Fold)!")
    if SCMILD_RAW_COUNT_MODEL in t2_models:
        raise RuntimeError(f"TABLE ROUTING VIOLATION: {SCMILD_RAW_COUNT_MODEL} appeared in Table T2 (JointDev_5Fold)!")
    if SCMILD_RAW_COUNT_MODEL in loco_models or SCMILD_CONTINUOUS_MODEL in loco_models:
        raise RuntimeError(f"TABLE ROUTING VIOLATION: scMILD model appeared in LOCO protocols: {loco_models}!")

    m2_total_counts = _validate_tier2_completeness(tier2_preds_df, splits, m2_df)

    # Combine Tier-1 + Tier-2 for unified T1/T2/LOCO tables and Task B common-lesion comparisons
    combined_preds_df = pd.concat([t1_preds_df, tier2_preds_df], ignore_index=True)
    key_cols = ["protocol", "outer_fold", "lineage", "representation", "model_name", "bag_key"]
    dup_mask = combined_preds_df.duplicated(subset=key_cols, keep=False)
    if bool(dup_mask.any()):
        raise RuntimeError(f"DUPLICATE PREDICTION KEYS detected across merged shards: {int(dup_mask.sum())} rows!")
    combined_eff_df = pd.concat([t1_eff_df, tier2_eff_df], ignore_index=True)

    t1_table = _compute_metrics_table_for_protocol(
        combined_preds_df, combined_eff_df, protocol="Dev245_5Fold", pascient_status=pascient_status, m2_total_counts=m2_total_counts
    )
    t2_table = _compute_metrics_table_for_protocol(
        combined_preds_df, combined_eff_df, protocol="JointDev_5Fold", pascient_status=pascient_status, m2_total_counts=m2_total_counts
    )
    loco_245 = _compute_metrics_table_for_protocol(
        combined_preds_df, combined_eff_df, protocol="LOCO_245_to_164", pascient_status=pascient_status, m2_total_counts=m2_total_counts
    )
    loco_164 = _compute_metrics_table_for_protocol(
        combined_preds_df, combined_eff_df, protocol="LOCO_164_to_245", pascient_status=pascient_status, m2_total_counts=m2_total_counts
    )
    loco_table = pd.concat([loco_245, loco_164], ignore_index=True)

    # Task B Common-Lesion Paired Comparison of EVERY baseline (incl. PanImmune) against PairedBgMIL
    common_tb_rows: List[Dict[str, Any]] = []
    for protocol in TIER1_PROTOCOLS:
        sub_p = combined_preds_df[combined_preds_df["protocol"] == protocol]
        for ref_rep in ("PCA-32", "scGPT-512"):
            for lin in CANONICAL_LINEAGES:
                ref_df = sub_p[
                    (sub_p["lineage"] == lin)
                    & (sub_p["representation"] == ref_rep)
                    & (sub_p["model_name"] == "PairedBgMIL")
                ]
                if len(ref_df) == 0:
                    continue
                other_combos = sorted(
                    {
                        (str(r.lineage), str(r.representation), str(r.model_name))
                        for r in sub_p[sub_p["lineage"].isin([lin, "PanImmune"])].itertuples(index=False)
                        if not (str(r.lineage) == lin and str(r.representation) == ref_rep and str(r.model_name) == "PairedBgMIL")
                    }
                )
                for cmp_lin, cmp_rep, cmp_model in other_combos:
                    cmp_df = sub_p[
                        (sub_p["lineage"] == cmp_lin)
                        & (sub_p["representation"] == cmp_rep)
                        & (sub_p["model_name"] == cmp_model)
                    ]
                    tb = evaluate_paired_task_b_common_lesions(ref_df, cmp_df)
                    common_tb_rows.append(
                        {
                            "protocol": protocol,
                            "lineage": lin,
                            "reference_model": "PairedBgMIL",
                            "reference_representation": ref_rep,
                            "comparator_lineage": cmp_lin,
                            "comparator_model": cmp_model,
                            "comparator_representation": cmp_rep,
                            "n_common_donors": tb.n_common_donors,
                            "n_common_pt_lesions": tb.n_common_pt_lesions,
                            "n_common_lm_lesions": tb.n_common_lm_lesions,
                            "ref_half_win_concordance": tb.method_a_half_win_concordance,
                            "cmp_half_win_concordance": tb.method_b_half_win_concordance,
                            "delta_half_win_ref_minus_cmp": tb.delta_half_win_concordance_a_minus_b,
                            "ref_mean_D_T": tb.method_a_mean_D_T,
                            "cmp_mean_D_T": tb.method_b_mean_D_T,
                            "delta_mean_D_T_ref_minus_cmp": tb.delta_mean_D_T_a_minus_b,
                        }
                    )
    common_tb_df = pd.DataFrame(common_tb_rows)

    # Save ALL final M4 Tier-2 deliverables under artifacts/m4/tier2/
    out_dir = root / "artifacts" / "m4" / "tier2"
    out_dir.mkdir(parents=True, exist_ok=True)

    out_preds_p = out_dir / "tier2_outer_predictions.parquet"
    out_genes_p = out_dir / "tier2_gene_attributions.parquet"
    out_t1_p = out_dir / "tier2_table_t1_dev245_summary.csv"
    out_t2_p = out_dir / "tier2_table_t2_jointdev_summary.csv"
    out_loco_p = out_dir / "tier2_loco_summary.csv"
    out_tb_p = out_dir / "tier2_task_b_common_lesions_vs_pairedbgmil.csv"
    out_eff_p = out_dir / "tier2_runtime_efficiency_ledger.csv"
    out_scp_p = out_dir / "scpanel_panel_stability.csv"
    out_scm_p = out_dir / "scmild_attribution_stability.csv"
    out_plot_p = out_dir / "reliability_calibration_t1_t2.png"
    out_sum_p = out_dir / "tier2_summary_report.json"

    for p_out, df_out, fmt in (
        (out_preds_p, tier2_preds_df, "parquet"),
        (out_genes_p, tier2_gene_df, "parquet"),
        (out_t1_p, t1_table, "csv"),
        (out_t2_p, t2_table, "csv"),
        (out_loco_p, loco_table, "csv"),
        (out_tb_p, common_tb_df, "csv"),
        (out_eff_p, tier2_eff_df, "csv"),
        (out_scp_p, scpanel_df, "csv"),
        (out_scm_p, scmild_stab_df, "csv"),
    ):
        res_p = validate_path_access(p_out, stage=STAGE_NAME, mode="wb", repo_root=root)
        if fmt == "parquet":
            df_out.to_parquet(res_p, index=False)
        else:
            df_out.to_csv(res_p, index=False)

    res_plot = validate_path_access(out_plot_p, stage=STAGE_NAME, mode="wb", repo_root=root)
    _plot_reliability_calibration(combined_preds_df, res_plot)

    summary_payload = _clean_json(
        {
            "schema_version": "2.7.0",
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "sandbox_info": sb_info,
            "assembly_wall_seconds": round(time.perf_counter() - t_start, 2),
            "pascient_availability_status": pascient_status,
            "colab_gpu_parity": {
                "session_name": parity_data.get("session_name"),
                "gpu_name": parity_data.get("gpu_name"),
                "max_cpu_vs_gpu_abs_diff": parity_data.get("max_cpu_vs_gpu_abs_diff"),
                "overall_pass": parity_data.get("overall_pass"),
                "n_sessions_verified": len(verified_sessions),
            },
            "colab_dev_bundle_sha256": expected_bundle_sha,
            "gpu_shard_manifests": gpu_shard_manifests,
            "n_tier2_prediction_rows": int(len(tier2_preds_df)),
            "n_tier2_gene_attribution_rows": int(len(tier2_gene_df)),
            "n_combined_prediction_rows": int(len(combined_preds_df)),
            "table_t1_macro_avg": t1_table[t1_table["lineage"].isin(["MACRO_AVG_3LINEAGES", "PanImmune"])].to_dict(orient="records"),
            "table_t2_macro_avg": t2_table[t2_table["lineage"].isin(["MACRO_AVG_3LINEAGES", "PanImmune"])].to_dict(orient="records"),
            "loco_macro_avg": loco_table[loco_table["lineage"].isin(["MACRO_AVG_3LINEAGES", "PanImmune"])].to_dict(orient="records"),
        }
    )
    with guarded_open(out_sum_p, "w", stage=STAGE_NAME, repo_root=root, encoding="utf-8") as fh:
        json.dump(summary_payload, fh, indent=2, sort_keys=True)
        fh.write("\n")

    # Register EVERY output file in provenance_dag.json with complete end-to-end input edges (0 orphans!)
    m1_m2_inputs: List[Path] = [
        splits_p, m1_qc_p, m2_idx_p, pascient_p, t1_preds_p, t1_eff_p, t1_summary_p,
        weights_man_p, tier0_p, root / "configs" / "frozen_subpop_gates.yaml", root / "configs" / "gate_axis_g_gate.txt",
    ]
    for p in sorted((root / "artifacts" / "m1" / "libraries").rglob("*")):
        if p.is_file() and p.name in {"library_meta.json", "qc_pass_matrix.npz"}:
            m1_m2_inputs.append(p)
    for p in sorted((root / "artifacts" / "m2" / "bags").glob("*.parquet")):
        if p.is_file():
            m1_m2_inputs.append(p)
    sorted_base_inputs = sorted(set(p.resolve() for p in m1_m2_inputs), key=lambda p: p.as_posix())

    # Collect verified pretrained, mmap, archive, payload manifest, and shard inputs for complete DAG traceability
    bundle_extra_inputs: List[Path] = [bundle_tar_p, payload_man_p]
    for rel_k in ("verified_pretrained_files", "verified_mmap_files"):
        for rel_s in bundle_man.get(rel_k, []):
            cand = _confine_manifest_file(root, str(rel_s), repo_root=root)
            bundle_extra_inputs.append(cand)
    bundle_dag_inputs = sorted(set([*sorted_base_inputs, *bundle_extra_inputs]), key=lambda p: p.as_posix())

    parity_dag_inputs: List[Path] = [
        root / "configs" / "rng_adapters.yaml",
        root / "scripts" / "m4_tier2_colab_worker.py",
        ref_npz_p,
        bundle_tar_p,
        payload_man_p,
    ]

    dag = ProvenanceDAG(root)
    dag.record_artifact(
        parity_p,
        stage=STAGE_NAME,
        producer="scripts/m4_tier2_colab_worker.py",
        inputs=sorted(set(p.resolve() for p in parity_dag_inputs), key=lambda p: p.as_posix()),
        metadata={
            "gpu_name": parity_data.get("gpu_name"),
            "max_cpu_vs_gpu_abs_diff": parity_data.get("max_cpu_vs_gpu_abs_diff"),
            "overall_pass": parity_data.get("overall_pass"),
            "n_sessions_verified": len(verified_sessions),
            "reference_cpu_npz_sha256": actual_ref_npz_sha,
            "bundle_sha256": expected_bundle_sha,
            "payload_manifest_sha256": expected_payload_sha,
        },
    )
    dag.record_artifact(
        bundle_man_p,
        stage=STAGE_NAME,
        producer=PRODUCER_NAME,
        inputs=bundle_dag_inputs,
        metadata={
            "bundle_sha256": expected_bundle_sha,
            "payload_manifest_sha256": expected_payload_sha,
            "n_files": bundle_man.get("n_files"),
        },
    )
    core_tier2_inputs = sorted(
        set([*bundle_dag_inputs, *shard_dag_inputs, parity_p, bundle_man_p]),
        key=lambda p: p.as_posix(),
    )
    for art_p, meta in (
        (out_preds_p, {"n_rows": int(len(tier2_preds_df))}),
        (out_genes_p, {"n_rows": int(len(tier2_gene_df))}),
        (out_eff_p, {"n_rows": int(len(tier2_eff_df))}),
        (out_scp_p, {"n_rows": int(len(scpanel_df))}),
        (out_scm_p, {"n_rows": int(len(scmild_stab_df))}),
    ):
        dag.record_artifact(art_p, stage=STAGE_NAME, producer=PRODUCER_NAME, inputs=core_tier2_inputs, metadata=meta)

    derived_inputs = [out_preds_p, out_eff_p, t1_preds_p, t1_eff_p, pascient_p, parity_p]
    for art_p, meta in (
        (out_t1_p, {"n_rows": int(len(t1_table))}),
        (out_t2_p, {"n_rows": int(len(t2_table))}),
        (out_loco_p, {"n_rows": int(len(loco_table))}),
        (out_tb_p, {"n_rows": int(len(common_tb_df))}),
        (out_plot_p, {"format": "png"}),
    ):
        dag.record_artifact(art_p, stage=STAGE_NAME, producer=PRODUCER_NAME, inputs=derived_inputs, metadata=meta)

    dag.record_artifact(
        out_sum_p,
        stage=STAGE_NAME,
        producer=PRODUCER_NAME,
        inputs=[
            out_preds_p, out_genes_p, out_t1_p, out_t2_p, out_loco_p, out_tb_p,
            out_eff_p, out_scp_p, out_scm_p, out_plot_p, parity_p, bundle_man_p,
        ],
        metadata={"n_tier2_prediction_rows": int(len(tier2_preds_df))},
    )
    dag.save()

    print(f"[M4-Tier2 assemble] COMPLETE & DAG-registered in {summary_payload['assembly_wall_seconds']}s!", flush=True)
    return summary_payload


def main() -> int:
    parser = argparse.ArgumentParser(description="M4 Tier-2 full baselines orchestrator (runs strictly inside bwrap).")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pkg = sub.add_parser("package-bundle", help="Package OS-isolated Dev-only upload archive for Colab G4")
    p_pkg.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    p_pkg.add_argument("--bundle-out", type=Path, default=None)
    p_pkg.add_argument("--manifest-out", type=Path, default=None)

    p_cpu = sub.add_parser("run-local-cpu", help="Run classical ML, scPanel, and shortcut controls locally on CPU inside bwrap")
    p_cpu.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    p_cpu.add_argument("--output-dir", type=Path, default=None)
    p_cpu.add_argument("--protocols", nargs="+", default=list(TIER1_PROTOCOLS))
    p_cpu.add_argument("--representations", nargs="+", default=["PCA-32", "scGPT-512"])

    p_asm = sub.add_parser("assemble-and-register", help="Merge Tier-1 + local CPU + Colab GPU shards and register ProvenanceDAG")
    p_asm.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    p_asm.add_argument("--cpu-shard-dir", type=Path, default=None)
    p_asm.add_argument("--gpu-shard-dir", action="append", type=Path, default=None)
    p_asm.add_argument("--parity-report", type=Path, default=None)
    p_asm.add_argument("--parity-ref-npz", type=Path, default=None)
    p_asm.add_argument("--bundle-manifest", type=Path, default=None)

    args = parser.parse_args()
    if args.cmd == "package-bundle":
        package_dev_only_colab_bundle(args.repo_root, bundle_out=args.bundle_out, manifest_out=args.manifest_out)
        return 0
    if args.cmd == "run-local-cpu":
        run_local_cpu_baselines(
            args.repo_root,
            output_dir=args.output_dir,
            protocols=args.protocols,
            representations=args.representations,
        )
        return 0
    assemble_and_register_tier2(
        args.repo_root,
        cpu_shard_dir=args.cpu_shard_dir,
        gpu_shard_dirs=args.gpu_shard_dir,
        parity_report_path=args.parity_report,
        parity_ref_npz_path=args.parity_ref_npz,
        bundle_manifest_path=args.bundle_manifest,
        require_real_cuda_gpu=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

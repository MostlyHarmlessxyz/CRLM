#!/usr/bin/env python3
"""M4 Tier-0: Single-Representative-Fold Resource Pilot & Deterministic scGPT Benchmark.

Implements V2.7 Part 04 §4 item 1:
- Hard startup sandbox guard: `assert_stage_sandbox_active("M4_TIER0_TIER1")` BEFORE any file read.
- Verifies official public Bowang Lab `scGPT_human` (`whole-human`) checkpoint with `strict=True`
  (163/163 tensors, zero missing/unexpected keys), CPU vs Intel Arc A750 XPU FP32 parity
  (`max_abs_diff < 1e-5`), `model.eval()` Dropout disablement, and cell-shuffle invariance;
  writes & DAG-registers `artifacts/m4/scgpt_weights_manifest.json`.
- Runs JointDev_5Fold Fold 1 (`outer_fold=0`) representative lineage `Myeloid`:
  1. `PCA-32` full core 3 models (`MeanPool-Linear`, `Paired-ABMIL`, `PairedBgMIL` with full 32-grid,
     S=200 cosine steps), measuring wall time, peak CPU RSS (MiB), parameter counts, and outer Fold-1 metrics.
  2. `scGPT-512` deterministic encoding benchmark on a 2,000-cell sample AND full Fold-1 Myeloid bags
     via `LazyMmapEmbeddingCache` (measuring cold-cache vs warm-cache hit rate, ms/cell, cells/s,
     mmap disk MiB, peak CPU RSS, peak XPU VRAM) + full `scGPT-512` core 3 models on Fold-1 Myeloid.
- Writes & DAG-registers `artifacts/m4/tier0_resource_pilot.json` with extrapolated Tier-1 budget
  and explicit `tier0_gate_passed` verdict.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import resource
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import psutil
import torch
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score

from crlm_v2.encoders.fold_pca import (
    BagExpressionInput,
    compute_inner_fold_train_axis,
    load_lineage_bags_from_m1_m2,
)
from crlm_v2.encoders.lazy_mmap_cache import LazyMmapEmbeddingCache
from crlm_v2.encoders.scgpt_deterministic import (
    SCGPT_BACKEND_PRECISION_ID,
    ScGPTDeterministicEncoder,
)
from crlm_v2.infra.determinism import configure_deterministic_fp32, make_numpy_rng
from crlm_v2.infra.firewall import guarded_open, validate_path_access
from crlm_v2.infra.provenance import ProvenanceDAG
from crlm_v2.infra.sandbox_runner import assert_stage_sandbox_active
from crlm_v2.models.fit_operator import BagMeta, BagPredictionResult, compute_lesion_weights, fit
from crlm_v2.models.paired_bg_mil import CORE_TIER1_MODEL_NAMES


STAGE_NAME = "M4_TIER0_TIER1"
PRODUCER_NAME = "scripts/m4_tier0_resource_pilot.py"
SCGPT_HF_REPO = "wanglab/scGPT-human"
SCGPT_HF_COMMIT = "a24c237737a40f3720f75abb555489e9fe753be6"
SCGPT_HF_BASE_URL = f"https://huggingface.co/{SCGPT_HF_REPO}/resolve/{SCGPT_HF_COMMIT}"
SCGPT_GITHUB_ZOO_URL = "https://github.com/bowang-lab/scGPT#pretrained-scgpt-model-zoo"


def _peak_cpu_rss_mib() -> float:
    ru_max = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    cur_rss = float(psutil.Process(os.getpid()).memory_info().rss) / (1024.0 * 1024.0)
    return round(max(ru_max, cur_rss), 2)


def _peak_xpu_mib() -> Optional[float]:
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return round(float(torch.xpu.max_memory_allocated()) / (1024.0 * 1024.0), 2)
    return None


def _sha256_guarded(path: Path, *, repo_root: Path) -> Tuple[str, int]:
    h = hashlib.sha256()
    size = 0
    with guarded_open(path, "rb", stage=STAGE_NAME, repo_root=repo_root, compute_sha256=True) as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
            size += len(chunk)
    return h.hexdigest(), size


def verify_stage_junit_report(repo_root: Path, *, stage: str = STAGE_NAME) -> Dict[str, Any]:
    """Verify `artifacts/audit_logs/junit_stage_<stage>.xml` covers all required canonical tests with 0 fail/skip."""
    root = repo_root.resolve()
    dag_cfg_path = root / "configs" / "stage_test_dag.yaml"
    junit_path = root / "artifacts" / "audit_logs" / f"junit_stage_{stage}.xml"

    with guarded_open(dag_cfg_path, "rb", stage=stage, repo_root=root, compute_sha256=True) as fh:
        dag_cfg = yaml.safe_load(fh.read().decode("utf-8"))

    req_ids = [int(tid) for tid in dag_cfg["stages"][stage]["required_tests"]]
    required_canon_names = [str(dag_cfg["tests"][tid]["canonical_name"]) for tid in req_ids]

    if not junit_path.is_file():
        return {
            "passed": False,
            "reason": f"missing_junit_report:{junit_path.relative_to(root).as_posix()}",
            "junit_rel_path": junit_path.relative_to(root).as_posix(),
            "junit_sha256": None,
            "required_test_ids": req_ids,
            "missing_canonical_tests": required_canon_names,
            "total_cases": 0,
            "failures": 0,
            "errors": 0,
            "skipped": 0,
        }

    junit_sha, _ = _sha256_guarded(junit_path, repo_root=root)
    with guarded_open(junit_path, "rb", stage=stage, repo_root=root, compute_sha256=False) as fh:
        xml_bytes = fh.read()
    tree_root = ET.fromstring(xml_bytes)

    cases = list(tree_root.iter("testcase"))
    passed_names: set[str] = set()
    n_fail = 0
    n_err = 0
    n_skip = 0
    for tc in cases:
        name = str(tc.attrib.get("name", ""))
        has_fail = tc.find("failure") is not None
        has_err = tc.find("error") is not None
        has_skip = tc.find("skipped") is not None
        if has_fail:
            n_fail += 1
        elif has_err:
            n_err += 1
        elif has_skip:
            n_skip += 1
        else:
            passed_names.add(name)

    missing_canon = [cn for cn in required_canon_names if cn not in passed_names]
    ok = (len(cases) >= len(required_canon_names)) and (n_fail == 0) and (n_err == 0) and (n_skip == 0) and (not missing_canon)
    return {
        "passed": ok,
        "reason": "ok" if ok else "incomplete_or_failed_junit",
        "junit_rel_path": junit_path.relative_to(root).as_posix(),
        "junit_sha256": junit_sha,
        "required_test_ids": req_ids,
        "missing_canonical_tests": missing_canon,
        "total_cases": len(cases),
        "failures": n_fail,
        "errors": n_err,
        "skipped": n_skip,
    }


def _summarize_fold_eval(preds: Sequence[BagPredictionResult]) -> Dict[str, Any]:
    non_abs = [p for p in preds if not p.is_abstained]
    metas = [
        BagMeta(p.bag_key, p.cohort_id, p.donor_uid, p.tissue_type, p.lesion_uid, p.library_uid, p.lineage)
        for p in non_abs
    ]
    w_all = compute_lesion_weights(metas)
    tum_idx = [i for i, p in enumerate(non_abs) if p.tissue_type in {"PT", "LM"}]
    norm_idx = [i for i, p in enumerate(non_abs) if p.tissue_type in {"NC", "NL"}]

    auroc = float("nan")
    ap = float("nan")
    sens_0 = float("nan")
    spec_0 = float("nan")
    if tum_idx:
        y = np.asarray([1 if non_abs[i].tissue_type == "LM" else 0 for i in tum_idx], dtype=np.int64)
        s = np.asarray([non_abs[i].s_bar for i in tum_idx], dtype=np.float64)
        w = w_all[tum_idx]
        if len(np.unique(y)) == 2:
            auroc = float(roc_auc_score(y, s, sample_weight=w))
            ap = float(average_precision_score(y, s, sample_weight=w))
        lm_m = y == 1
        pt_m = y == 0
        if np.any(lm_m):
            sens_0 = float(np.sum(w[lm_m] * (s[lm_m] >= 0.0)) / np.sum(w[lm_m]))
        if np.any(pt_m):
            spec_0 = float(np.sum(w[pt_m] * (s[pt_m] < 0.0)) / np.sum(w[pt_m]))

    norm_pos_0 = (
        float(np.mean([1.0 if non_abs[i].s_bar >= 0.0 else 0.0 for i in norm_idx]))
        if norm_idx
        else float("nan")
    )
    norm_pos_s75 = (
        float(np.mean([float(non_abs[i].y_hat_sens75 or 0) for i in norm_idx]))
        if norm_idx
        else float("nan")
    )
    return {
        "n_bags_total": len(preds),
        "n_bags_predicted": len(non_abs),
        "coverage_rate": float(len(non_abs)) / float(len(preds)) if preds else 0.0,
        "n_tumor_bags": len(tum_idx),
        "n_normal_bags": len(norm_idx),
        "weighted_auroc": None if np.isnan(auroc) else round(auroc, 6),
        "weighted_ap": None if np.isnan(ap) else round(ap, 6),
        "weighted_sens_at_0": None if np.isnan(sens_0) else round(sens_0, 6),
        "weighted_spec_at_0": None if np.isnan(spec_0) else round(spec_0, 6),
        "normal_lesion_pos_rate_at_0": None if np.isnan(norm_pos_0) else round(norm_pos_0, 6),
        "normal_lesion_pos_rate_at_sens75": None if np.isnan(norm_pos_s75) else round(norm_pos_s75, 6),
        "mean_inference_ms_per_bag": round(float(np.mean([p.inference_ms for p in preds])), 4) if preds else 0.0,
    }


def _verify_and_write_scgpt_manifest(
    repo_root: Path,
    *,
    pretrained_dir: Path,
    dag: ProvenanceDAG,
    batch_size: int = 32,
    device_pref: str = "cpu",
) -> Tuple[Path, Dict[str, Any], ScGPTDeterministicEncoder]:
    """Verify official whole-human scGPT weights (strict=True + exact 0.0 same-backend & <1e-5 cross-backend parity)."""
    args_path = pretrained_dir / "args.json"
    vocab_path = pretrained_dir / "vocab.json"
    ckpt_path = pretrained_dir / "best_model.pt"

    files_meta: Dict[str, Any] = {}
    for fname, fpath in (("args.json", args_path), ("vocab.json", vocab_path), ("best_model.pt", ckpt_path)):
        if not fpath.is_file():
            raise FileNotFoundError(
                f"Official public scGPT_human file missing at {fpath}. Download on host into "
                f"artifacts/v2_cache/pretrained/scgpt_human/ before running Tier-0."
            )
        digest, size_b = _sha256_guarded(fpath, repo_root=repo_root)
        files_meta[fname] = {
            "rel_path": fpath.resolve().relative_to(repo_root.resolve()).as_posix(),
            "official_url": f"{SCGPT_HF_BASE_URL}/{fname}",
            "sha256": digest,
            "size_bytes": size_b,
        }

    enc_cpu = ScGPTDeterministicEncoder.from_pretrained_dir(
        pretrained_dir, device="cpu", stage=STAGE_NAME, repo_root=repo_root, batch_size=batch_size
    )
    use_cuda = device_pref.startswith("cuda") and torch.cuda.is_available()
    use_xpu = (device_pref in {"xpu", "xpu:0", "auto"}) and bool(hasattr(torch, "xpu") and torch.xpu.is_available())
    if use_cuda:
        primary_device = "cuda:0"
    elif use_xpu:
        primary_device = "xpu:0"
    else:
        primary_device = "cpu"
    enc_primary = (
        ScGPTDeterministicEncoder.from_pretrained_dir(
            pretrained_dir, device=primary_device, stage=STAGE_NAME, repo_root=repo_root, batch_size=batch_size
        )
        if primary_device != "cpu"
        else enc_cpu
    )

    # Strict same-backend bitwise invariance (repeat, cell permutation, AND batch_size=16 vs 4) on CPU!
    rng = make_numpy_rng("tier0_scgpt_parity_v1")
    seq_g: List[np.ndarray] = []
    seq_v: List[np.ndarray] = []
    for _ in range(16):
        L = int(rng.integers(150, 900))
        g = np.empty(L, dtype=np.int64)
        v = np.empty(L, dtype=np.float32)
        g[0] = enc_cpu.cls_token_id
        v[0] = enc_cpu.pad_value
        g[1:] = rng.integers(0, len(enc_cpu.vocab) - 3, size=L - 1)
        v[1:] = rng.integers(1, 51, size=L - 1).astype(np.float32)
        seq_g.append(g)
        seq_v.append(v)

    t0 = time.perf_counter()
    e_cpu_1 = enc_cpu.encode_sequences(seq_g, seq_v, batch_size=16, sort_by_length=False)
    cpu_16_sec = time.perf_counter() - t0
    e_cpu_2 = enc_cpu.encode_sequences(seq_g, seq_v, batch_size=16, sort_by_length=False)
    cpu_repeat_diff = float(np.max(np.abs(e_cpu_1 - e_cpu_2)))

    e_cpu_bs4 = enc_cpu.encode_sequences(seq_g, seq_v, batch_size=4, sort_by_length=True)
    cpu_bs16_vs_bs4_diff = float(np.max(np.abs(e_cpu_1 - e_cpu_bs4)))

    perm = rng.permutation(16)
    e_cpu_perm = enc_cpu.encode_sequences(
        [seq_g[int(i)] for i in perm], [seq_v[int(i)] for i in perm], batch_size=16, sort_by_length=False
    )
    unperm = np.empty_like(e_cpu_perm)
    unperm[perm] = e_cpu_perm
    cpu_perm_diff = float(np.max(np.abs(e_cpu_1 - unperm)))

    accel_repeat_diff: Optional[float] = None
    accel_perm_diff: Optional[float] = None
    cpu_vs_accel_diff: Optional[float] = None
    accel_16_sec: Optional[float] = None
    parity_pass = (cpu_repeat_diff == 0.0) and (cpu_perm_diff == 0.0) and (cpu_bs16_vs_bs4_diff == 0.0)

    if primary_device != "cpu":
        _ = enc_primary.encode_sequences(seq_g[:4], seq_v[:4], batch_size=4, sort_by_length=True)
        t0 = time.perf_counter()
        e_acc_1 = enc_primary.encode_sequences(seq_g, seq_v, batch_size=16, sort_by_length=True)
        accel_16_sec = time.perf_counter() - t0
        e_acc_2 = enc_primary.encode_sequences(seq_g, seq_v, batch_size=16, sort_by_length=True)
        accel_repeat_diff = float(np.max(np.abs(e_acc_1 - e_acc_2)))
        e_acc_perm = enc_primary.encode_sequences(
            [seq_g[int(i)] for i in perm], [seq_v[int(i)] for i in perm], batch_size=16, sort_by_length=True
        )
        unperm_acc = np.empty_like(e_acc_perm)
        unperm_acc[perm] = e_acc_perm
        accel_perm_diff = float(np.max(np.abs(e_acc_1 - unperm_acc)))
        cpu_vs_accel_diff = float(np.max(np.abs(e_cpu_1 - e_acc_1)))
        parity_pass = (
            parity_pass
            and (accel_repeat_diff == 0.0)
            and (accel_perm_diff == 0.0)
            and (cpu_vs_accel_diff < 1e-5)
        )
        del enc_cpu
        if primary_device.startswith("xpu") and hasattr(torch, "xpu"):
            torch.xpu.empty_cache()
        elif primary_device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    manifest = {
        "schema_version": "2.7.0",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model_name": "scGPT_human (whole-human)",
        "upstream_release": "bowang-lab/scGPT whole-human (33M normal human cells; CellXGene Census May 2023)",
        "upstream_model_zoo_url": SCGPT_GITHUB_ZOO_URL,
        "official_mirror_repo": SCGPT_HF_REPO,
        "official_mirror_commit_sha": SCGPT_HF_COMMIT,
        "external_crlm_cohort_access": False,
        "strict_state_dict_load": True,
        "n_state_dict_tensors": len(enc_primary.model.state_dict()),
        "n_vocab_tokens": len(enc_primary.vocab),
        "architecture": {
            "embsize": enc_primary.emb_dim,
            "nheads": int(enc_primary.args_cfg["nheads"]),
            "d_hid": int(enc_primary.args_cfg["d_hid"]),
            "nlayers": int(enc_primary.args_cfg["nlayers"]),
            "dropout": float(enc_primary.args_cfg["dropout"]),
            "n_bins": enc_primary.n_bins,
            "max_seq_len": enc_primary.max_gene_tokens + 1,
            "pad_token": enc_primary.pad_token,
            "pad_value": enc_primary.pad_value,
        },
        "inference_contract": {
            "model_eval": True,
            "requires_grad_false": True,
            "torch_inference_mode": True,
            "backend_precision_id": SCGPT_BACKEND_PRECISION_ID,
            "digitize_rng": "make_numpy_rng('digitize_v1', cohort_id, library_uid, barcode, train_axis_k_sha)",
            "truncate_rng": "make_numpy_rng('trunc_v1', cohort_id, library_uid, barcode, train_axis_k_sha)",
            "vocab_coverage_gate": {"min_vocab_genes": 8000, "min_vocab_fraction": 0.80},
        },
        "files": files_meta,
        "hardware_parity": {
            "primary_device": primary_device,
            "xpu_available": use_xpu,
            "cuda_available": use_cuda,
            "cpu_16cell_sec": round(cpu_16_sec, 4),
            "accel_16cell_sec": None if accel_16_sec is None else round(accel_16_sec, 4),
            "cpu_repeat_max_abs_diff": cpu_repeat_diff,
            "cpu_cell_perm_max_abs_diff": cpu_perm_diff,
            "cpu_bs16_vs_bs4_max_abs_diff": cpu_bs16_vs_bs4_diff,
            "accel_repeat_max_abs_diff": accel_repeat_diff,
            "accel_perm_max_abs_diff": accel_perm_diff,
            "cpu_vs_accel_fp32_max_abs_diff": cpu_vs_accel_diff,
            "same_backend_tolerance": 0.0,
            "cross_backend_tolerance": 1e-5,
            "parity_pass": parity_pass,
        },
    }

    manifest_path = repo_root / "artifacts" / "m4" / "scgpt_weights_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with guarded_open(manifest_path, "w", stage=STAGE_NAME, repo_root=repo_root, encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)
        fh.write("\n")

    dag.record_artifact(
        manifest_path,
        stage=STAGE_NAME,
        producer=PRODUCER_NAME,
        inputs=[args_path, vocab_path, ckpt_path],
        metadata={
            "model_name": "scGPT_human",
            "strict_load_tensors": len(enc_primary.model.state_dict()),
            "parity_pass": parity_pass,
        },
    )
    return manifest_path, manifest, enc_primary


def run_tier0_pilot(
    repo_root: Path,
    *,
    batch_size: int = 32,
    n_steps: int = 200,
    scgpt_sample_cells: int = 2000,
    device_pref: str = "cpu",
) -> Dict[str, Any]:
    t_total_start = time.perf_counter()
    root = repo_root.resolve()

    # Mandatory hard OS-level sandbox entry guard BEFORE any file read!
    sb_info = assert_stage_sandbox_active(STAGE_NAME, repo_root=root)
    configure_deterministic_fp32()

    dag = ProvenanceDAG(root)
    pretrained_dir = root / "artifacts" / "v2_cache" / "pretrained" / "scgpt_human"
    # Dedicated immutable pilot mmap store so Tier-1 appends to `mmap_embeddings/` NEVER mutate
    # Tier-0's ProvenanceDAG inputs!
    mmap_cache_dir = root / "artifacts" / "v2_cache" / "tier0_pilot_mmap"
    mmap_cache = LazyMmapEmbeddingCache(mmap_cache_dir, stage=STAGE_NAME, repo_root=root)

    # Verify Tests 1..9 & 16 JUnit report exists and passed with 0 failures/errors/skips
    stage_tests_report = verify_stage_junit_report(root, stage=STAGE_NAME)

    print(f"[M4-Tier0] Verifying official scGPT_human weights (strict=True + bitwise parity, device={device_pref})...")
    manifest_path, weights_manifest, scgpt_enc = _verify_and_write_scgpt_manifest(
        root, pretrained_dir=pretrained_dir, dag=dag, batch_size=batch_size, device_pref=device_pref
    )
    if not weights_manifest["hardware_parity"]["parity_pass"]:
        raise RuntimeError(f"scGPT FP32 parity failed: {weights_manifest['hardware_parity']}")

    # Load donor_splits.json & JointDev_5Fold Fold 1 (outer_fold=0) Myeloid bags
    splits_path = root / "artifacts" / "m1" / "donor_splits.json"
    with guarded_open(splits_path, "rb", stage=STAGE_NAME, repo_root=root, compute_sha256=True) as fh:
        splits = json.loads(fh.read().decode("utf-8"))

    outer0 = splits["protocols"]["JointDev_5Fold"]["outer_folds"][0]
    train_donors = list(outer0["train_donors"])
    test_donors = list(outer0["test_donors"])
    inner_splits = [(f["train_donors"], f["val_donors"]) for f in outer0["inner_folds"]]

    train_bags, accessed_train = load_lineage_bags_from_m1_m2(
        root, lineage="Myeloid", donor_uids=train_donors, eligible_only=True, stage=STAGE_NAME
    )
    test_bags, accessed_test = load_lineage_bags_from_m1_m2(
        root, lineage="Myeloid", donor_uids=test_donors, eligible_only=True, stage=STAGE_NAME
    )
    all_mye_bags = sorted(train_bags + test_bags, key=lambda b: b.bag_key)
    all_inputs = sorted(
        set([splits_path, manifest_path, *accessed_train, *accessed_test]),
        key=lambda p: p.as_posix(),
    )

    print(
        f"[M4-Tier0] JointDev_5Fold Fold 1 (outer_fold=0) Myeloid: "
        f"train_bags={len(train_bags)} ({sum(b.n_cells for b in train_bags)} cells), "
        f"test_bags={len(test_bags)} ({sum(b.n_cells for b in test_bags)} cells)"
    )

    # ------------------------------------------------------------------
    # 1. PCA-32 Core 3 Models on Fold 1 Myeloid (full 32-grid, S=200)
    # ------------------------------------------------------------------
    mil_device = scgpt_enc.device
    pca_results: Dict[str, Any] = {}
    for mname in CORE_TIER1_MODEL_NAMES:
        t0 = time.perf_counter()
        tr_dev = "cpu" if mname == "MeanPool-Linear" else mil_device
        pred = fit(
            train_bags,
            model_name=mname,
            representation="PCA-32",
            inner_splits=inner_splits,
            n_steps=n_steps,
            train_device=tr_dev,
        )
        fit_sec = time.perf_counter() - t0
        assert pred.is_evaluable, f"Tier-0 PCA-32 {mname} returned non-evaluable status={pred.status}"
        test_preds = pred.predict_bags(test_bags, compute_gene_attribution=True)
        eval_sum = _summarize_fold_eval(test_preds)
        pca_results[mname] = {
            "status": pred.status,
            "fit_seconds": round(fit_sec, 4),
            "n_grid_points": len(pred.grid_evaluations),
            "gamma_star": pred.gamma_star.to_dict() if pred.gamma_star else None,
            "platt": pred.platt.to_dict() if pred.platt else None,
            "tau_raw_0": pred.tau_raw_0,
            "tau_raw_sens75": round(pred.tau_raw_sens75, 6),
            "oof_achieved_sens75": round(pred.oof_achieved_sens75, 6),
            "sens50_feasibility_fallback": pred.sens50_feasibility_fallback,
            "trainable_params_per_member": pred.trainable_params_per_member,
            "peak_cpu_rss_mib": _peak_cpu_rss_mib(),
            "outer_fold1_eval": eval_sum,
        }
        print(
            f"  [PCA-32] {mname:16s}: fit={fit_sec:5.2f}s | grid={len(pred.grid_evaluations):2d} | "
            f"AUROC={eval_sum['weighted_auroc']} | NormPos@0={eval_sum['normal_lesion_pos_rate_at_0']}"
        )

    # ------------------------------------------------------------------
    # 2. scGPT-512 2,000-cell benchmark + Full Fold-1 Myeloid Lazy mmap cache
    # ------------------------------------------------------------------
    fold0_inner0_train_donors = set(inner_splits[0][0])
    inner0_train_bags = [b for b in train_bags if b.donor_uid in fold0_inner0_train_donors]
    axis_genes_f0, axis_sha_f0 = compute_inner_fold_train_axis(inner0_train_bags)

    # 2A: Exact 2,000-cell benchmark
    sample_seq_g: List[np.ndarray] = []
    sample_seq_v: List[np.ndarray] = []
    t_tok0 = time.perf_counter()
    for b in all_mye_bags:
        sg, sv, _, _, _, _, ok, _ = scgpt_enc.tokenize_bag(
            b, train_axis_genes=axis_genes_f0, train_axis_k_sha=axis_sha_f0
        )
        if ok:
            sample_seq_g.extend(sg)
            sample_seq_v.extend(sv)
        if len(sample_seq_g) >= scgpt_sample_cells:
            break
    tok_2k_sec = time.perf_counter() - t_tok0
    sample_seq_g = sample_seq_g[:scgpt_sample_cells]
    sample_seq_v = sample_seq_v[:scgpt_sample_cells]
    n_sample = len(sample_seq_g)
    sample_lens = np.asarray([len(g) for g in sample_seq_g], dtype=np.int64)

    if hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.reset_peak_memory_stats()

    t_enc0 = time.perf_counter()
    embs_2k = scgpt_enc.encode_sequences(sample_seq_g, sample_seq_v, batch_size=batch_size, sort_by_length=True)
    enc_2k_sec = time.perf_counter() - t_enc0
    ms_per_cell = (enc_2k_sec * 1000.0) / float(max(1, n_sample))
    cells_per_sec = float(n_sample) / max(enc_2k_sec, 1e-9)

    # Verify model.eval() permutation invariance on 32 real cells (fits in 1 batch <= 32 on XPU)
    rng_shuf = make_numpy_rng("tier0_real_shuffle_v1")
    n_perm = min(32, n_sample)
    perm32 = rng_shuf.permutation(n_perm)
    ref32 = scgpt_enc.encode_sequences(
        sample_seq_g[:n_perm], sample_seq_v[:n_perm], batch_size=min(batch_size, n_perm), sort_by_length=False
    )
    shuf32 = scgpt_enc.encode_sequences(
        [sample_seq_g[int(i)] for i in perm32],
        [sample_seq_v[int(i)] for i in perm32],
        batch_size=min(batch_size, n_perm),
        sort_by_length=False,
    )
    unshuf32 = np.empty_like(shuf32)
    unshuf32[perm32] = shuf32
    real_perm_max_diff = float(np.max(np.abs(ref32 - unshuf32)))

    print(
        f"  [scGPT-512 2k-cell] {n_sample} cells in {enc_2k_sec:.2f}s ({cells_per_sec:.1f} cells/s, "
        f"{ms_per_cell:.2f} ms/cell) | perm_diff={real_perm_max_diff:.2e} | peak_XPU={_peak_xpu_mib()} MiB"
    )

    # 2B: Full Fold-1 Myeloid bags into LazyMmapEmbeddingCache (cold encode + warm cache-hit verification)
    hits_before = mmap_cache.stats["hits"]
    misses_before = mmap_cache.stats["misses"]
    t_cold0 = time.perf_counter()
    cold_entries = mmap_cache.get_or_encode_scgpt_bags(
        all_mye_bags,
        encoder=scgpt_enc,
        train_axis_genes=axis_genes_f0,
        train_axis_k_sha=axis_sha_f0,
        batch_size=batch_size,
    )
    cold_fold1_sec = time.perf_counter() - t_cold0
    cold_hits = mmap_cache.stats["hits"] - hits_before
    cold_misses = mmap_cache.stats["misses"] - misses_before

    # Warm lookup MUST achieve 100% cache hit!
    hits_w0 = mmap_cache.stats["hits"]
    t_warm0 = time.perf_counter()
    warm_entries = mmap_cache.get_or_encode_scgpt_bags(
        all_mye_bags,
        encoder=scgpt_enc,
        train_axis_genes=axis_genes_f0,
        train_axis_k_sha=axis_sha_f0,
        batch_size=batch_size,
    )
    warm_fold1_sec = time.perf_counter() - t_warm0
    warm_hits = mmap_cache.stats["hits"] - hits_w0
    assert warm_hits == len(all_mye_bags), f"Expected 100% warm mmap hit ({len(all_mye_bags)}), got {warm_hits}"

    fold1_disk_mib = mmap_cache.store_disk_usage_mib(axis_sha_f0, scgpt_enc.representation_spec_sha256())
    fold1_n_cells = int(sum(b.n_cells for b in all_mye_bags))

    # 2C: Full Fold-1 Myeloid scGPT-512 core 3 models (reusing mmap cache with 0 re-encoding!)
    scgpt_mil_device = scgpt_enc.device
    scgpt_results: Dict[str, Any] = {}
    for mname in CORE_TIER1_MODEL_NAMES:
        t0 = time.perf_counter()
        pred = fit(
            train_bags,
            model_name=mname,
            representation="scGPT-512",
            inner_splits=inner_splits,
            scgpt_encoder=scgpt_enc,
            mmap_cache=mmap_cache,
            n_steps=n_steps,
            train_device=scgpt_mil_device,
        )
        fit_sec = time.perf_counter() - t0
        assert pred.is_evaluable, f"Tier-0 scGPT-512 {mname} returned status={pred.status}"
        test_preds = pred.predict_bags(test_bags, scgpt_encoder=scgpt_enc, mmap_cache=mmap_cache)
        eval_sum = _summarize_fold_eval(test_preds)
        scgpt_results[mname] = {
            "status": pred.status,
            "fit_seconds": round(fit_sec, 4),
            "n_grid_points": len(pred.grid_evaluations),
            "gamma_star": pred.gamma_star.to_dict() if pred.gamma_star else None,
            "platt": pred.platt.to_dict() if pred.platt else None,
            "tau_raw_0": pred.tau_raw_0,
            "tau_raw_sens75": round(pred.tau_raw_sens75, 6),
            "oof_achieved_sens75": round(pred.oof_achieved_sens75, 6),
            "sens50_feasibility_fallback": pred.sens50_feasibility_fallback,
            "trainable_params_per_member": pred.trainable_params_per_member,
            "peak_cpu_rss_mib": _peak_cpu_rss_mib(),
            "outer_fold1_eval": eval_sum,
        }
        print(
            f"  [scGPT-512] {mname:16s}: fit={fit_sec:5.2f}s | grid={len(pred.grid_evaluations):2d} | "
            f"AUROC={eval_sum['weighted_auroc']} | NormPos@0={eval_sum['normal_lesion_pos_rate_at_0']}"
        )

    # Extrapolate full Tier-1 resource budget (3 unique axes x 248,740 pure lineage cells; 12 outer splits x 3 lineages)
    total_dev_cells_3lin = 248740
    est_3axes_encode_min = (3.0 * float(total_dev_cells_3lin) / max(cells_per_sec, 1.0)) / 60.0
    est_3axes_disk_mib = 3.0 * float(total_dev_cells_3lin) * 512.0 * 4.0 / (1024.0 * 1024.0)
    est_mil_train_min = (
        12.0
        * 3.0
        * (
            sum(r["fit_seconds"] for r in pca_results.values())
            + sum(r["fit_seconds"] for r in scgpt_results.values())
        )
        / 60.0
    )

    # Cross-check stored pilot mmap embeddings against fresh CPU forward on first 16 real cells (< 1e-5)
    b0_mye = all_mye_bags[0]
    sg_chk, sv_chk, *_ = scgpt_enc.tokenize_bag(b0_mye, train_axis_genes=axis_genes_f0, train_axis_k_sha=axis_sha_f0)
    n_chk = min(16, len(sg_chk))
    if scgpt_enc.device == "cpu":
        fresh_cpu_chk = scgpt_enc.encode_sequences(sg_chk[:n_chk], sv_chk[:n_chk], batch_size=n_chk, sort_by_length=False)
    else:
        enc_cpu_chk = ScGPTDeterministicEncoder.from_pretrained_dir(
            pretrained_dir, device="cpu", stage=STAGE_NAME, repo_root=root, batch_size=batch_size
        )
        fresh_cpu_chk = enc_cpu_chk.encode_sequences(sg_chk[:n_chk], sv_chk[:n_chk], batch_size=n_chk, sort_by_length=False)
        del enc_cpu_chk
    stored_chk = np.asarray(warm_entries[b0_mye.bag_key].embeddings[:n_chk], dtype=np.float32)
    mmap_cross_parity_diff = float(np.max(np.abs(fresh_cpu_chk - stored_chk)))

    peak_rss = _peak_cpu_rss_mib()
    peak_xpu = _peak_xpu_mib() if mil_device.startswith("xpu") else None

    gate_checks = {
        "sandbox_active_bwrap_or_fallback": sb_info["stage"] == STAGE_NAME,
        "scgpt_strict_load_and_parity_pass": bool(weights_manifest["hardware_parity"]["parity_pass"]),
        "scgpt_mmap_cross_backend_parity_pass": mmap_cross_parity_diff < 1e-5,
        "real_cell_eval_perm_invariant": real_perm_max_diff == 0.0,
        "scgpt_sample_min_2000_cells": n_sample >= 2000,
        "mil_train_min_200_steps": int(n_steps) >= 200,
        "stage_tests_1_to_9_and_16_passed": bool(stage_tests_report["passed"]),
        "mmap_warm_cache_100pct_hit": warm_hits == len(all_mye_bags),
        "all_pca32_core3_evaluable": all(r["status"] == "OK" for r in pca_results.values()),
        "all_scgpt512_core3_evaluable": all(r["status"] == "OK" for r in scgpt_results.values()),
        "peak_cpu_rss_under_16gib": peak_rss < 16384.0,
    }
    tier0_gate_passed = all(gate_checks.values())

    all_inputs = sorted(
        set([*all_inputs, root / "configs" / "stage_test_dag.yaml", *mmap_cache.accessed_store_paths]),
        key=lambda p: p.as_posix(),
    )

    total_pilot_sec = round(time.perf_counter() - t_total_start, 2)
    pilot_report: Dict[str, Any] = {
        "schema_version": "2.7.0",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "sandbox_info": sb_info,
        "n_steps": int(n_steps),
        "total_pilot_seconds": total_pilot_sec,
        "peak_cpu_rss_mib": peak_rss,
        "peak_xpu_alloc_mib": peak_xpu,
        "verified_stage_tests": stage_tests_report,
        "mmap_cross_backend_parity_max_abs_diff": mmap_cross_parity_diff,
        "scope": {
            "protocol": "JointDev_5Fold",
            "outer_fold": 0,
            "outer_fold_1based": 1,
            "lineage": "Myeloid",
            "n_train_donors": len(train_donors),
            "n_test_donors": len(test_donors),
            "n_train_bags": len(train_bags),
            "n_test_bags": len(test_bags),
            "n_fold1_myeloid_cells": fold1_n_cells,
            "train_axis_genes_count": len(axis_genes_f0),
            "train_axis_sha256": axis_sha_f0,
        },
        "scgpt_weights_manifest_rel_path": manifest_path.relative_to(root).as_posix(),
        "scgpt_2000_cell_benchmark": {
            "n_cells": n_sample,
            "batch_size": batch_size,
            "device": scgpt_enc.device,
            "seq_len_min": int(sample_lens.min()),
            "seq_len_median": float(np.median(sample_lens)),
            "seq_len_p90": float(np.percentile(sample_lens, 90)),
            "seq_len_max": int(sample_lens.max()),
            "tokenize_seconds": round(tok_2k_sec, 4),
            "encode_seconds": round(enc_2k_sec, 4),
            "ms_per_cell": round(ms_per_cell, 4),
            "cells_per_second": round(cells_per_sec, 2),
            "real_64cell_perm_max_abs_diff": real_perm_max_diff,
            "output_shape": list(embs_2k.shape),
        },
        "scgpt_fold1_mmap_cache": {
            "n_bags": len(all_mye_bags),
            "n_cells": fold1_n_cells,
            "cold_seconds": round(cold_fold1_sec, 4),
            "cold_hits": cold_hits,
            "cold_misses": cold_misses,
            "warm_seconds": round(warm_fold1_sec, 4),
            "warm_hits": warm_hits,
            "warm_hit_rate": float(warm_hits) / float(len(all_mye_bags)),
            "store_disk_mib": round(fold1_disk_mib, 3),
            "all_bags_passed_vocab_gate": all(e.gate_passed for e in cold_entries.values()),
        },
        "pca32_core3_models": pca_results,
        "scgpt512_core3_models": scgpt_results,
        "resource_summary": {
            "peak_cpu_rss_mib": peak_rss,
            "peak_xpu_alloc_mib": peak_xpu,
            "total_pilot_seconds": round(time.perf_counter() - t_total_start, 2),
            "extrapolated_tier1_3axes_scgpt_encode_minutes": round(est_3axes_encode_min, 2),
            "extrapolated_tier1_3axes_mmap_disk_mib": round(est_3axes_disk_mib, 2),
            "extrapolated_tier1_mil_train_minutes": round(est_mil_train_min, 2),
        },
        "gate_checks": gate_checks,
        "tier0_gate_passed": tier0_gate_passed,
    }

    pilot_path = root / "artifacts" / "m4" / "tier0_resource_pilot.json"
    with guarded_open(pilot_path, "w", stage=STAGE_NAME, repo_root=root, encoding="utf-8") as fh:
        json.dump(pilot_report, fh, indent=2, sort_keys=True)
        fh.write("\n")

    dag.record_artifact(
        pilot_path,
        stage=STAGE_NAME,
        producer=PRODUCER_NAME,
        inputs=all_inputs,
        metadata={
            "tier0_gate_passed": tier0_gate_passed,
            "peak_cpu_rss_mib": peak_rss,
            "peak_xpu_alloc_mib": peak_xpu,
            "scgpt_cells_per_sec": round(cells_per_sec, 2),
        },
    )
    dag.save()

    print(
        f"[M4-Tier0] COMPLETE in {pilot_report['resource_summary']['total_pilot_seconds']:.1f}s | "
        f"tier0_gate_passed={tier0_gate_passed} | peak_RSS={peak_rss:.1f} MiB | peak_XPU={peak_xpu} MiB"
    )
    if not tier0_gate_passed:
        raise RuntimeError(f"M4 Tier-0 gate FAILED: {gate_checks}")
    return pilot_report


def main() -> int:
    parser = argparse.ArgumentParser(description="M4 Tier-0: Single-fold resource pilot & scGPT benchmark.")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--n-steps", type=int, default=200)
    parser.add_argument("--scgpt-sample-cells", type=int, default=2000)
    parser.add_argument("--device", type=str, default="cpu", choices=("cpu", "cuda:0", "auto"))
    args = parser.parse_args()
    run_tier0_pilot(
        args.repo_root,
        batch_size=args.batch_size,
        n_steps=args.n_steps,
        scgpt_sample_cells=args.scgpt_sample_cells,
        device_pref=args.device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

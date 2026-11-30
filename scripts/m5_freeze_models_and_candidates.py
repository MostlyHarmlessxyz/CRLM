#!/usr/bin/env python3
"""M5 Pipeline: Candidate Nomination, Dev L-R Family Freeze, 2D Power Simulation, Full-Dev `fit(D_all)` & FREEZE_LOCK.json.

Implements V2.7 Master Specification §0.2, §1.3, §2.1, §2.2, §3.1, §4.1 and Part 05 §2:
- ZERO eager module-level file reads; calls `assert_stage_sandbox_active("M5_FREEZE")` FIRST before any I/O.
- Routes EVERY file read and write strictly through `crlm_v2.infra.firewall.{guarded_open, validate_path_access}`,
  validating all write destinations BEFORE `mkdir()`.
- Enforces Dev-only cohort purity (`GSE245552` + `GSE164522`; ZERO external vault access!) and reconciles
  the exact 26-donor (`JointDev`) and 16-donor (`Dev245`) frozen rosters from `artifacts/m1/donor_splits.json`.
- Verifies M4 `scgpt_weights_manifest.json` 3-file SHA-256 pins (`args.json`, `vocab.json`, `best_model.pt`),
  passes explicit encoder device (`cuda:0` / `xpu:0` / `cpu`), and reuses M4's `artifacts/v2_cache/mmap_embeddings`.
- Records all M5 artifacts in `ProvenanceDAG` BEFORE publishing `artifacts/m5/FREEZE_LOCK.json`, then records
  `FREEZE_LOCK.json` and saves `ProvenanceDAG` so the usable lock is published ONLY after all checks succeed!
"""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import json
import multiprocessing
import os
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

_REPO_ROOT_PATH = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT_PATH) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT_PATH))

import numpy as np
import pandas as pd
import psutil
import torch
from joblib import dump, load
from threadpoolctl import threadpool_limits

from crlm_v2.biology.subpop_spec import (
    BagSubpopEvaluation,
    CANONICAL_LINEAGES,
    evaluate_bag_subpopulations,
    load_frozen_subpop_gates_config,
)
from crlm_v2.cli.predict_cli import save_predictor_bundle
from crlm_v2.encoders.fold_pca import BagExpressionInput, load_lineage_bags_from_m1_m2
from crlm_v2.encoders.lazy_mmap_cache import LazyMmapEmbeddingCache
from crlm_v2.encoders.scgpt_deterministic import ScGPTDeterministicEncoder
from crlm_v2.freeze.candidate_nominator import (
    nominate_candidates_from_m3,
    save_nominated_candidates,
)
from crlm_v2.freeze.freeze_lock_builder import build_and_verify_freeze_lock
from crlm_v2.freeze.lr_family_nominator import (
    MAX_FROZEN_LR_AXES,
    is_lr_measurement_valid_bag,
    nominate_lr_family_from_dev,
    save_frozen_lr_family,
)
from crlm_v2.freeze.power_simulator_2d import (
    DEFAULT_N_POWER_SIMS,
    run_power_simulation_2d,
    save_power_simulation_2d,
)
from crlm_v2.infra.determinism import configure_deterministic_fp32
from crlm_v2.infra.firewall import (
    EXTERNAL_COHORT_IDS,
    guarded_open,
    validate_path_access,
)
from crlm_v2.infra.provenance import ProvenanceDAG
from crlm_v2.infra.sandbox_runner import assert_stage_sandbox_active
from crlm_v2.infra.stage_verifier import verify_stage
from crlm_v2.models.fit_operator import (
    DEFAULT_TRAIN_STEPS,
    HyperparamGamma,
    MODEL_STATUS_OK,
    PredictorT,
    fit,
)


STAGE_NAME = "M5_FREEZE"
PRODUCER_NAME = "scripts/m5_freeze_models_and_candidates.py"
ALLOWED_DEV_COHORTS = frozenset({"GSE245552", "GSE164522"})
DEPLOY_PROTOCOLS: Tuple[str, ...] = ("JointDev", "Dev245")
DEPLOY_REPRESENTATIONS: Tuple[str, ...] = ("PCA-32", "scGPT-512")
MATCHED_BG_ABLATION_NAME = "Paired-ABMIL-MatchedBgAblation"
DEPLOY_MODEL_ARMS: Tuple[str, ...] = (
    "PairedBgMIL",
    "Paired-ABMIL",
    MATCHED_BG_ABLATION_NAME,
    "MeanPool-Linear",
)


def _peak_cpu_rss_mib() -> float:
    ru_max = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    cur_rss = float(psutil.Process(os.getpid()).memory_info().rss) / (1024.0 * 1024.0)
    return round(max(ru_max, cur_rss), 2)


def _sha256_guarded(path: Path, *, stage: str, repo_root: Path) -> str:
    h = hashlib.sha256()
    with guarded_open(path, "rb", stage=stage, repo_root=repo_root, compute_sha256=False) as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _resolve_accel_device(device_str: str) -> str:
    dev_s = str(device_str).strip()
    if dev_s.startswith("cuda"):
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError(f"Requested CUDA train_device={dev_s!r}, but torch.cuda.is_available() is False!")
        return dev_s
    if dev_s.startswith("xpu"):
        import torch

        xpu_mod = getattr(torch, "xpu", None)
        if xpu_mod is None or not bool(xpu_mod.is_available()):
            raise RuntimeError(f"Requested XPU train_device={dev_s!r}, but torch.xpu.is_available() is False!")
        return dev_s
    return "cpu"


def _reset_accel_peak_stats(device_str: str) -> None:
    dev_s = str(device_str)
    if dev_s.startswith("cuda"):
        import torch

        if torch.cuda.is_available():
            torch.cuda.init()
            torch.cuda.reset_peak_memory_stats(torch.device(dev_s))
    elif dev_s.startswith("xpu"):
        import torch

        xpu_mod = getattr(torch, "xpu", None)
        if xpu_mod is not None and bool(xpu_mod.is_available()) and hasattr(xpu_mod, "reset_peak_memory_stats"):
            xpu_mod.reset_peak_memory_stats(torch.device(dev_s))


def _peak_accel_vram_mib(device_str: str) -> Optional[float]:
    dev_s = str(device_str)
    if dev_s.startswith("cuda"):
        import torch

        if torch.cuda.is_available():
            return round(float(torch.cuda.max_memory_allocated(torch.device(dev_s))) / (1024.0 * 1024.0), 2)
    elif dev_s.startswith("xpu"):
        import torch

        xpu_mod = getattr(torch, "xpu", None)
        if xpu_mod is not None and bool(xpu_mod.is_available()) and hasattr(xpu_mod, "max_memory_allocated"):
            return round(float(xpu_mod.max_memory_allocated(torch.device(dev_s))) / (1024.0 * 1024.0), 2)
    return None


def _extract_empirical_dev_etas(
    m3_attrition_csv: Path,
    *,
    stage: str,
    repo_root: Path,
    require_present: bool = True,
) -> Dict[str, Optional[float]]:
    """Read empirical Dev donor-tissue attrition rates `eta_hat` from M3's 5-gate attrition rehearsal.

    Distinguishes a missing M3 artifact / missing schema column (hard error when `require_present=True`)
    from documented `NaN` / non-estimable lineage strata.
    """
    if not m3_attrition_csv.is_file():
        if require_present:
            raise FileNotFoundError(
                f"Mandatory M3 empirical Dev attrition artifact missing: {m3_attrition_csv}"
            )
        return {}
    resolved = validate_path_access(m3_attrition_csv, stage=stage, mode="rb", repo_root=repo_root, compute_sha256=True)
    df = pd.read_csv(resolved)
    req_cols = {
        "cohort_scope", "lineage", "entry_type", "subpop_enum",
        "empirical_tissue_attrition_eta", "level1_clinical_donor_tissues",
    }
    missing_cols = sorted(req_cols - set(df.columns))
    if missing_cols:
        raise ValueError(
            f"M3 attrition audit CSV '{m3_attrition_csv}' missing required column(s) {missing_cols}!"
        )

    out: Dict[str, Optional[float]] = {}
    sub = df[df["cohort_scope"].astype(str) == "ALL_DEV"].copy()
    if len(sub) == 0:
        raise ValueError(
            f"M3 attrition audit CSV '{m3_attrition_csv}' has zero required 'ALL_DEV' cohort_scope rows!"
        )
    for lin in CANONICAL_LINEAGES:
        all_lin = sub[sub["lineage"].astype(str) == lin]
        if len(all_lin) == 0:
            raise ValueError(
                f"M3 attrition audit CSV '{m3_attrition_csv}' missing required ALL_DEV stratum for lineage={lin!r}!"
            )
        lin_sub = all_lin[all_lin["entry_type"] == "BOUND_PROGRAM"]
        if len(lin_sub) == 0:
            lin_sub = all_lin[all_lin["subpop_enum"] == f"All_{lin}"]
        if len(lin_sub) == 0:
            raise ValueError(
                f"M3 attrition audit CSV '{m3_attrition_csv}' has no BOUND_PROGRAM or All_{lin} row for lineage={lin!r}!"
            )
        estimates = lin_sub["empirical_tissue_attrition_eta"]
        donors = pd.to_numeric(lin_sub["level1_clinical_donor_tissues"], errors="coerce")
        vals = pd.to_numeric(estimates, errors="coerce")
        valid = ((donors > 0) & vals.between(0.0, 1.0)) | ((donors == 0) & estimates.isna())
        if not valid.all():
            raise ValueError(f"Invalid empirical tissue attrition estimate or clinical denominator for lineage={lin!r}.")
        out[lin] = float(vals.mean()) if vals.notna().any() else None
    return out


def _reconcile_frozen_donor_rosters(
    donor_splits: Mapping[str, Any],
    all_m2_bags: Sequence[BagExpressionInput],
    *,
    require_canonical_counts: bool = True,
) -> Dict[str, Tuple[str, ...]]:
    """Reconcile `JointDev` (26 donors), `Dev245` (16 donors), and ALL `(library_uid, lineage)` pairs BEFORE eligibility filtering!"""
    protos = donor_splits.get("protocols", {})
    joint_donors = tuple(sorted(str(d) for d in protos.get("JointDev_5Fold", {}).get("donors", [])))
    dev245_donors = tuple(sorted(str(d) for d in protos.get("Dev245_5Fold", {}).get("donors", [])))

    if require_canonical_counts:
        if len(joint_donors) != 26 or len(dev245_donors) != 16:
            raise ValueError(
                f"Frozen donor_splits.json clinical roster mismatch: JointDev={len(joint_donors)} (expected 26), "
                f"Dev245={len(dev245_donors)} (expected 16)!"
            )
    elif not joint_donors or not dev245_donors:
        raise ValueError("donor_splits.json must provide non-empty JointDev_5Fold and Dev245_5Fold donor lists.")

    if not set(dev245_donors).issubset(set(joint_donors)):
        raise ValueError("Dev245 donor roster is not a subset of JointDev donor roster in donor_splits.json!")
    if any(not d.startswith("GSE245552::") for d in dev245_donors):
        raise ValueError("Dev245 donor roster contains non-GSE245552 donor UIDs!")

    m2_donors_by_lin: Dict[str, set[str]] = {lin: set() for lin in CANONICAL_LINEAGES}
    m2_lib_lin_pairs: set[Tuple[str, str]] = set()
    for b in all_m2_bags:
        if b.lineage in m2_donors_by_lin:
            m2_donors_by_lin[b.lineage].add(b.donor_uid)
            m2_lib_lin_pairs.add((str(b.library_uid), str(b.lineage)))

    for lin in CANONICAL_LINEAGES:
        missing_d = sorted(set(joint_donors) - m2_donors_by_lin[lin])
        if missing_d:
            raise ValueError(
                f"Incomplete upstream M2 bag export for lineage={lin!r}: missing {len(missing_d)} clinical donors "
                f"from JointDev roster (e.g. {missing_d[:5]})!"
            )

    expected_libs: set[str] = set()
    donor_summary = donor_splits.get("donor_summary", {})
    if isinstance(donor_summary, Mapping):
        for d in joint_donors:
            d_info = donor_summary.get(d, {})
            if isinstance(d_info, Mapping):
                for lu in d_info.get("library_uids", []):
                    expected_libs.add(str(lu))
    lib_manifest = donor_splits.get("library_manifest", [])
    if isinstance(lib_manifest, list) and lib_manifest:
        for entry in lib_manifest:
            expected_libs.add(str(entry["library_uid"]) if isinstance(entry, Mapping) else str(entry))

    if require_canonical_counts:
        exp_n_libs = int(donor_splits.get("n_libraries_total", 81))
        if len(expected_libs) != exp_n_libs:
            raise ValueError(
                f"Frozen donor_splits.json expected library count mismatch: resolved {len(expected_libs)} != n_libraries_total={exp_n_libs}!"
            )

    if expected_libs:
        expected_pairs = {(lu, lin) for lu in expected_libs for lin in CANONICAL_LINEAGES}
        missing_pairs = sorted(expected_pairs - m2_lib_lin_pairs)
        if missing_pairs:
            raise ValueError(
                f"Incomplete upstream M2 `(library_uid, lineage)` export: missing {len(missing_pairs)} records "
                f"(e.g. {missing_pairs[:5]})!"
            )

    return {
        "JointDev": joint_donors,
        "Dev245": dev245_donors,
    }


class _M5FitEmbeddingCache(LazyMmapEmbeddingCache):
    """Serialize writers to the same embedding store across fit processes."""

    def get_or_encode_scgpt_bags(self, bags, *, encoder, train_axis_k_sha, **kwargs):
        store = self.store_dir(train_axis_k_sha, encoder.representation_spec_sha256())
        lock_path = store / ".m5_fit.lock"
        validate_path_access(lock_path, stage=self.stage, mode="ab", repo_root=self.repo_root)
        store.mkdir(parents=True, exist_ok=True)
        with guarded_open(lock_path, "ab", stage=self.stage, repo_root=self.repo_root) as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return super().get_or_encode_scgpt_bags(
                bags, encoder=encoder, train_axis_k_sha=train_axis_k_sha, **kwargs,
            )


def _train_m5_arm(train_bags, arm_name, rep, n_steps, device, encoder, cache, gamma, pca_cache):
    _reset_accel_peak_stats(device)
    t0 = time.perf_counter()
    model_name = "Paired-ABMIL" if arm_name == MATCHED_BG_ABLATION_NAME else arm_name
    pred = fit(
        train_bags,
        model_name=model_name,
        representation=rep,
        gamma_grid=[gamma] if gamma is not None else None,
        scgpt_encoder=encoder,
        mmap_cache=cache,
        pca_fold_cache=pca_cache,
        n_steps=n_steps,
        train_device=device,
    )
    return pred, time.perf_counter() - t0, _peak_accel_vram_mib(device), _peak_cpu_rss_mib()


def _matched_bg_gamma(pred: PredictorT) -> Optional[HyperparamGamma]:
    if not pred.is_evaluable or pred.gamma_star is None:
        return None
    return HyperparamGamma(
        lambda_pair=float(pred.gamma_star.lambda_pair),
        lambda_shift=0.0,
        lambda_hinge=0.0,
        lambda_excess=0.0,
        lambda_l2=float(pred.gamma_star.lambda_l2),
    )


@lru_cache(maxsize=1)
def _m5_worker_encoder(pdir, device, stage, root):
    return ScGPTDeterministicEncoder.from_pretrained_dir(pdir, device=device, stage=stage, repo_root=root)


def _fit_m5_worker(bag_file, roster, arm_name, rep, n_steps, device, pdir, cdir, stage, root, gamma):
    torch.set_num_threads(1)
    configure_deterministic_fp32()
    with threadpool_limits(limits=1):
        train_bags = [b for b in load(bag_file, mmap_mode="c") if b.donor_uid in roster]
        encoder = _m5_worker_encoder(pdir, device, stage, root) if rep.startswith("scGPT") else None
        cache = _M5FitEmbeddingCache(cdir, stage=stage, repo_root=root) if encoder is not None else None
        return _train_m5_arm(train_bags, arm_name, rep, n_steps, device, encoder, cache, gamma, {})


def _fit_m5_arms_parallel(pool, bag_files, rosters, protocols, representations,
                          n_steps, device, pdir, cdir, stage, root):
    from scripts.m5_freeze_models_and_candidates import _fit_m5_worker as fit_worker

    pending = {}

    def submit(key, gamma=None):
        proto, rep, lin, arm = key
        fut = pool.submit(fit_worker, bag_files[lin], rosters[proto], arm, rep,
                          n_steps, device, pdir, cdir, stage, root, gamma)
        pending[fut] = key

    for arm in ("PairedBgMIL", "Paired-ABMIL", "MeanPool-Linear"):
        for proto in protocols:
            for rep in representations:
                for lin in CANONICAL_LINEAGES:
                    submit((proto, rep, lin, arm))

    results = {}
    while pending:
        # Pull new matched fits into the queue as soon as their own base fit returns.
        future = next(as_completed(pending))
        key = pending.pop(future)
        result = future.result()
        results[key] = result
        print(f"[M5-FIT] Worker completed {' / '.join(key)} in {result[1]:.1f}s", flush=True)
        if key[-1] == "PairedBgMIL":
            gamma = _matched_bg_gamma(result[0])
            if gamma is not None:
                submit((*key[:-1], MATCHED_BG_ABLATION_NAME), gamma)
    return results


def _fit_deployed_models_for_m5(
    *,
    repo_root: Path,
    out_dir: Path,
    all_bags_by_lineage: Mapping[str, Sequence[BagExpressionInput]],
    protocol_donor_rosters: Mapping[str, Sequence[str]],
    protocols: Sequence[str],
    representations: Sequence[str],
    n_steps: int,
    train_device: str,
    scgpt_pretrained_dir: Optional[Path],
    mmap_cache_dir: Optional[Path],
    verify_m4_scgpt_manifest: bool,
    stage: str,
    n_workers: int = 1,
) -> Tuple[Dict[str, Any], List[Path], List[Path]]:
    """Run canonical `fit(D_all)` on reconciled `JointDev` & `Dev245` rosters and save frozen bundles."""
    root = repo_root.resolve()
    eff_device = _resolve_accel_device(train_device)
    models_root = out_dir / "deployed_models"

    need_scgpt = any(r.startswith("scGPT") for r in representations)
    scgpt_enc: Optional[ScGPTDeterministicEncoder] = None
    mmap_cache: Optional[LazyMmapEmbeddingCache] = None
    pdir = cdir = None
    extra_inputs: List[Path] = []

    if need_scgpt:
        pdir = (scgpt_pretrained_dir or (root / "artifacts" / "v2_cache" / "pretrained" / "scgpt_human")).resolve()
        wman_p = (root / "artifacts" / "m4" / "scgpt_weights_manifest.json").resolve()
        if verify_m4_scgpt_manifest or wman_p.is_file():
            if not wman_p.is_file():
                raise FileNotFoundError(
                    f"Mandatory M4 scGPT weights manifest missing at '{wman_p}' before M5 scGPT fit!"
                )
            with guarded_open(wman_p, "rb", stage=stage, repo_root=root, compute_sha256=True) as fh:
                wman = json.loads(fh.read().decode("utf-8"))
            extra_inputs.append(wman_p)
            for fname in ("args.json", "vocab.json", "best_model.pt"):
                fpath = (pdir / fname).resolve()
                act_sha = _sha256_guarded(fpath, stage=stage, repo_root=root)
                extra_inputs.append(fpath)
                exp_sha = str(wman.get("files", {}).get(fname, {}).get("sha256", ""))
                if not exp_sha or act_sha != exp_sha:
                    raise RuntimeError(
                        f"M5 scGPT checkpoint SHA-256 mismatch on {fname}: actual={act_sha}, expected={exp_sha!r}"
                    )
        scgpt_enc = ScGPTDeterministicEncoder.from_pretrained_dir(
            pdir,
            device=eff_device if n_workers == 1 else "cpu",
            stage=stage,
            repo_root=root,
        )
        # Reuse M4's exact warm mmap embedding cache directory AFTER validating write access (`P1-03`)!
        cdir = (mmap_cache_dir or (root / "artifacts" / "v2_cache" / "mmap_embeddings")).resolve()
        validate_path_access(cdir / "mmap_manifest.json", stage=stage, mode="wb", repo_root=root)
        mmap_cache = LazyMmapEmbeddingCache(cdir, stage=stage, repo_root=root)

    bundle_records: List[Dict[str, Any]] = []
    saved_files: List[Path] = []

    torch.set_num_threads(1)
    parallel_results = {}
    if n_workers > 1:
        with TemporaryDirectory(prefix="crlm-m5-fits-") as tmp:
            bag_files = {}
            for lin in CANONICAL_LINEAGES:
                bag_files[lin] = Path(tmp) / f"{lin}.joblib"
                dump([b for b in all_bags_by_lineage.get(lin, ()) if b.is_eligible], bag_files[lin])
            with ProcessPoolExecutor(max_workers=n_workers, mp_context=multiprocessing.get_context("spawn")) as pool:
                parallel_results = _fit_m5_arms_parallel(
                    pool, bag_files, protocol_donor_rosters, protocols, representations,
                    n_steps, eff_device, pdir, cdir, stage, root,
                )

    for proto in protocols:
        if proto not in protocol_donor_rosters:
            raise ValueError(f"Unsupported M5 deployment protocol: {proto!r}")
        roster_set = set(protocol_donor_rosters[proto])

        for rep in representations:
            for lin in CANONICAL_LINEAGES:
                proto_all_bags = [b for b in all_bags_by_lineage.get(lin, ()) if b.donor_uid in roster_set]
                train_bags = [b for b in proto_all_bags if b.is_eligible]
                n_clinical_donors = len(roster_set)
                eligible_donors = sorted({b.donor_uid for b in train_bags})
                abstained_donors = sorted(roster_set - set(eligible_donors))
                n_inelig_bags = len(proto_all_bags) - len(train_bags)

                pca_cache: Dict[Tuple[str, ...], Any] = {}
                matched_gamma: Optional[HyperparamGamma] = None

                for arm_name in DEPLOY_MODEL_ARMS:
                    key = (proto, rep, lin, arm_name)
                    if arm_name == MATCHED_BG_ABLATION_NAME and matched_gamma is None:
                        bundle_records.append(
                            {
                                "protocol": proto,
                                "representation": rep,
                                "lineage": lin,
                                "model_name": arm_name,
                                "status": "SKIPPED_UPSTREAM_PAIREDBGMIL_DEGENERATE",
                                "n_clinical_roster_donors": n_clinical_donors,
                                "n_train_donors": len(eligible_donors),
                                "n_lineage_abstained_donors": len(abstained_donors),
                                "lineage_abstained_donors": abstained_donors,
                                "n_train_bags": len(train_bags),
                                "n_lineage_ineligible_bags": n_inelig_bags,
                            }
                        )
                        continue
                    if n_workers > 1:
                        pred, fit_sec, peak_vram, peak_rss = parallel_results.pop(key)
                    else:
                        gamma = matched_gamma if arm_name == MATCHED_BG_ABLATION_NAME else None
                        with threadpool_limits(limits=1):
                            pred, fit_sec, peak_vram, peak_rss = _train_m5_arm(
                                train_bags, arm_name, rep, n_steps, eff_device,
                                scgpt_enc, mmap_cache, gamma, pca_cache,
                            )
                    if arm_name == "PairedBgMIL":
                        matched_gamma = _matched_bg_gamma(pred)
                    if not pred.is_evaluable or pred.platt is None or pred.gamma_star is None:
                        bundle_records.append(
                            {
                                "protocol": proto,
                                "representation": rep,
                                "lineage": lin,
                                "model_name": arm_name,
                                "status": pred.status,
                                "n_clinical_roster_donors": n_clinical_donors,
                                "n_train_donors": len(eligible_donors),
                                "n_lineage_abstained_donors": len(abstained_donors),
                                "lineage_abstained_donors": abstained_donors,
                                "n_train_bags": len(train_bags),
                                "n_lineage_ineligible_bags": n_inelig_bags,
                                "fit_seconds": round(fit_sec, 4),
                                "train_device": eff_device,
                                "peak_cpu_rss_mb": peak_rss,
                                "peak_accel_vram_mb": peak_vram,
                            }
                        )
                        continue

                    bdir = models_root / proto / rep / arm_name / lin
                    validate_path_access(bdir / "bundle_manifest.json", stage=stage, mode="wb", repo_root=root)
                    man_p = save_predictor_bundle(
                        pred,
                        bdir,
                        lineage=lin,
                        stage=stage,
                        repo_root=root,
                        scgpt_encoder=scgpt_enc if rep.startswith("scGPT") else None,
                    )
                    # Persist distinct deployment arm alongside underlying architecture inside standalone bundle (`P2-01`)
                    with guarded_open(man_p, "rb", stage=stage, repo_root=root, compute_sha256=False) as bfh:
                        bman_payload = json.loads(bfh.read().decode("utf-8"))
                    bman_payload["deployment_arm_name"] = arm_name
                    bman_payload["underlying_architecture"] = pred.model_name
                    with guarded_open(man_p, "w", stage=stage, repo_root=root, encoding="utf-8") as bfh:
                        json.dump(bman_payload, bfh, indent=2, sort_keys=True)
                        bfh.write("\n")
                    for fp in sorted(bdir.glob("*")):
                        if fp.is_file():
                            saved_files.append(fp)

                    bundle_records.append(
                        {
                            "protocol": proto,
                            "representation": rep,
                            "lineage": lin,
                            "model_name": arm_name,
                            "deployment_arm_name": arm_name,
                            "underlying_architecture": pred.model_name,
                            "status": MODEL_STATUS_OK,
                            "n_clinical_roster_donors": n_clinical_donors,
                            "n_train_donors": len(eligible_donors),
                            "n_lineage_abstained_donors": len(abstained_donors),
                            "lineage_abstained_donors": abstained_donors,
                            "n_train_bags": len(train_bags),
                            "n_lineage_ineligible_bags": n_inelig_bags,
                            "bundle_rel_dir": bdir.relative_to(root).as_posix(),
                            "bundle_manifest_rel_path": man_p.relative_to(root).as_posix(),
                            "predictor_sha256": pred.predictor_sha256(),
                            "gamma_star": pred.gamma_star.to_dict(),
                            "platt_a": float(pred.platt.a),
                            "platt_c": float(pred.platt.c),
                            "tau_raw_0": float(pred.tau_raw_0),
                            "tau_raw_sens75": float(pred.tau_raw_sens75),
                            "oof_achieved_sens75": float(pred.oof_achieved_sens75),
                            "sens50_feasibility_fallback": bool(pred.sens50_feasibility_fallback),
                            "trainable_params_per_member": int(pred.trainable_params_per_member),
                            "fit_seconds": round(fit_sec, 4),
                            "train_device": eff_device,
                            "peak_cpu_rss_mb": peak_rss,
                            "peak_accel_vram_mb": peak_vram,
                        }
                    )
                    print(
                        f"[M5-FIT] {proto:8s} | {rep:9s} | {arm_name:30s} | {lin:8s} | "
                        f"tau75={pred.tau_raw_sens75:.4f} | oof_sens75={pred.oof_achieved_sens75:.3f} | "
                        f"sec={fit_sec:.1f}s",
                        flush=True,
                    )

    manifest = {
        "schema_version": "2.7.0",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "stage": stage,
        "protocols": list(protocols),
        "representations": list(representations),
        "model_arms": list(DEPLOY_MODEL_ARMS),
        "n_steps": int(n_steps),
        "train_device": eff_device,
        "n_bundles_total": len(bundle_records),
        "n_bundles_ok": sum(1 for r in bundle_records if r.get("status") == MODEL_STATUS_OK),
        "bundles": bundle_records,
    }
    return manifest, saved_files, extra_inputs


def run_m5_freeze_pipeline(
    repo_root: Path,
    *,
    protocols: Sequence[str] = DEPLOY_PROTOCOLS,
    representations: Sequence[str] = DEPLOY_REPRESENTATIONS,
    n_steps: int = DEFAULT_TRAIN_STEPS,
    n_power_sims: int = DEFAULT_N_POWER_SIMS,
    train_device: str = "cpu",
    scgpt_pretrained_dir: Optional[Path] = None,
    mmap_cache_dir: Optional[Path] = None,
    run_live_verify_stage: bool = True,
    register_provenance: bool = True,
    output_dir: Optional[Path] = None,
    allow_non_canonical_test_overrides: bool = False,
    n_workers: int = 1,
    n_power_workers: Optional[int] = None,
) -> Dict[str, Any]:
    """Execute complete M5 cryptographic freeze pipeline inside active OS sandbox."""
    if n_workers < 1 or (n_power_workers is not None and n_power_workers < 1):
        raise ValueError("Worker counts must be >= 1")
    if n_power_workers is None:
        n_power_workers = max(1, (os.cpu_count() or 1) - n_workers) if n_workers > 1 else 1
    t_start = time.perf_counter()
    root = repo_root.resolve()
    canonical_out_dir = (root / "artifacts" / "m5").resolve()
    resolved_out_dir = canonical_out_dir if output_dir is None else Path(output_dir).resolve()
    if not resolved_out_dir.is_relative_to(root):
        raise ValueError(f"M5 output_dir must reside inside repo_root={root}, got {resolved_out_dir}")

    # 0. Guard canonical artifacts/m5/ against non-canonical test overrides
    active_overrides: List[str] = []
    if tuple(protocols) != DEPLOY_PROTOCOLS:
        active_overrides.append(f"protocols={list(protocols)}")
    if tuple(representations) != DEPLOY_REPRESENTATIONS:
        active_overrides.append(f"representations={list(representations)}")
    if int(n_steps) != DEFAULT_TRAIN_STEPS:
        active_overrides.append(f"n_steps={n_steps}")
    if int(n_power_sims) != DEFAULT_N_POWER_SIMS:
        active_overrides.append(f"n_power_sims={n_power_sims}")
    if not run_live_verify_stage:
        active_overrides.append("run_live_verify_stage=False")
    if not register_provenance:
        active_overrides.append("register_provenance=False")
    if allow_non_canonical_test_overrides:
        active_overrides.append("allow_non_canonical_test_overrides=True")

    if active_overrides:
        if not allow_non_canonical_test_overrides:
            raise ValueError(
                f"Non-canonical M5 overrides {active_overrides} require allow_non_canonical_test_overrides=True "
                "and an explicit non-canonical output_dir."
            )
        if resolved_out_dir == canonical_out_dir or resolved_out_dir.is_relative_to(canonical_out_dir):
            raise ValueError(
                f"Refusing to write non-canonical M5 run ({active_overrides}) into canonical '{canonical_out_dir}'."
            )

    # 1. MANDATORY OS-level sandbox isolation guard BEFORE opening ANY file!
    sb_info = assert_stage_sandbox_active(STAGE_NAME, repo_root=root)
    configure_deterministic_fp32()

    # Validate output targets BEFORE mkdir()!
    verif_path = resolved_out_dir / "m5_stage_verification.json"
    models_manifest_path = resolved_out_dir / "deployed_models_manifest.json"
    validate_path_access(verif_path, stage=STAGE_NAME, mode="wb", repo_root=root)
    validate_path_access(models_manifest_path, stage=STAGE_NAME, mode="wb", repo_root=root)
    resolved_out_dir.mkdir(parents=True, exist_ok=True)
    input_paths: List[Path] = []

    # 2. Enforce explicit 15-test M5_FREEZE acceptance gate FIRST
    if run_live_verify_stage:
        v_res = verify_stage("M5_FREEZE", repo_root=root, report_path=None)
        verif_dict = v_res.to_dict()
        with guarded_open(verif_path, "w", stage=STAGE_NAME, repo_root=root, encoding="utf-8") as fh:
            json.dump(verif_dict, fh, indent=2, sort_keys=True)
            fh.write("\n")
        if not v_res.passed:
            raise RuntimeError(f"M5_FREEZE 15-test verification gate FAILED: {v_res.errors}")

    # 3. Load static configs & M0/M1/M3 upstream inputs strictly via guarded_open
    subpop_cfg_path = (root / "configs" / "frozen_subpop_gates.yaml").resolve()
    lineage_cfg_path = (root / "configs" / "frozen_lineage_gate.yaml").resolve()
    datasets_cfg_path = (root / "configs" / "datasets_v2.yaml").resolve()
    gate_axis_path = (root / "configs" / "gate_axis_g_gate.txt").resolve()
    ledger_path = (root / "configs" / "static_exposure_ledger.json").resolve()
    ont_json_path = (root / "configs" / "allowed_ontologies.json").resolve()
    omnipath_path = (root / "configs" / "ontologies" / "omnipath_ligrecextra_human.tsv").resolve()
    m0_gate_path = (root / "artifacts" / "m0" / "external_feasibility_gate.json").resolve()
    splits_path = (root / "artifacts" / "m1" / "donor_splits.json").resolve()
    m3_hk_path = (root / "artifacts" / "m3" / "hk_reference_panels.json").resolve()
    m3_progs_path = (root / "artifacts" / "m3" / "m3_discovered_programs.json").resolve()
    m3_attr_csv = (root / "artifacts" / "m3" / "dev_full_gate_attrition_audit.csv").resolve()

    subpop_cfg = load_frozen_subpop_gates_config(subpop_cfg_path, stage=STAGE_NAME, repo_root=root)
    with guarded_open(gate_axis_path, "rb", stage=STAGE_NAME, repo_root=root, compute_sha256=True) as fh:
        gate_axis_genes = list(
            dict.fromkeys(
                line.strip()
                for line in fh.read().decode("utf-8").splitlines()
                if line.strip() and not line.lstrip().startswith("#")
            )
        )
    with guarded_open(m0_gate_path, "rb", stage=STAGE_NAME, repo_root=root, compute_sha256=True) as fh:
        m0_gate = json.loads(fh.read().decode("utf-8"))
    with guarded_open(splits_path, "rb", stage=STAGE_NAME, repo_root=root, compute_sha256=True) as fh:
        donor_splits = json.loads(fh.read().decode("utf-8"))

    bad_split = sorted(set(str(c) for c in donor_splits.get("cohorts", [])) - ALLOWED_DEV_COHORTS)
    if bad_split:
        raise RuntimeError(f"ANTI-LEAKAGE BLOCK: non-Dev cohort(s) {bad_split} in donor_splits.json!")

    input_paths.extend(
        [
            subpop_cfg_path,
            lineage_cfg_path,
            datasets_cfg_path,
            gate_axis_path,
            ledger_path,
            ont_json_path,
            omnipath_path,
            m0_gate_path,
            splits_path,
            m3_hk_path,
            m3_progs_path,
            m3_attr_csv,
        ]
    )

    # 4. Candidate nomination (0-3 candidates, <= 1 per lineage)
    nom_res = nominate_candidates_from_m3(
        root,
        stage=STAGE_NAME,
        ledger_path=ledger_path,
    )
    cand_json_path = save_nominated_candidates(
        nom_res,
        resolved_out_dir / "nominated_candidates.json",
        stage=STAGE_NAME,
        repo_root=root,
    )
    print(f"[M5-CAND] status={nom_res.status} | M_cand={nom_res.m_cand}", flush=True)

    # 5. Load ALL Dev M2 bags (both eligible and ineligible) & reconcile exact 26/16 clinical rosters!
    all_dev_bags, bag_accessed = load_lineage_bags_from_m1_m2(
        root,
        lineage=None,
        eligible_only=False,
        stage=STAGE_NAME,
    )
    input_paths.extend(bag_accessed)

    all_bags_by_lineage: Dict[str, List[BagExpressionInput]] = {lin: [] for lin in CANONICAL_LINEAGES}
    elig_dev_bags: List[BagExpressionInput] = []
    lr_dev_bags: List[BagExpressionInput] = []
    for b in all_dev_bags:
        if b.cohort_id in EXTERNAL_COHORT_IDS or b.cohort_id not in ALLOWED_DEV_COHORTS:
            raise RuntimeError(f"ANTI-LEAKAGE BLOCK: non-Dev cohort {b.cohort_id!r} in M5 bag loader!")
        if b.lineage in all_bags_by_lineage:
            all_bags_by_lineage[b.lineage].append(b)
            if b.is_eligible:
                elig_dev_bags.append(b)
            if is_lr_measurement_valid_bag(b):
                lr_dev_bags.append(b)

    protocol_rosters = _reconcile_frozen_donor_rosters(
        donor_splits,
        all_dev_bags,
        require_canonical_counts=not bool(active_overrides),
    )

    subpop_evals_by_bag_key: Dict[str, BagSubpopEvaluation] = {}
    for bag in lr_dev_bags:
        subpop_evals_by_bag_key[bag.bag_key] = evaluate_bag_subpopulations(bag, gate_axis_genes, subpop_cfg)

    # 6. Deterministic Dev L-R family generation (<= 30 frozen axes; includes 10..49-cell measurement-valid bags per Part 05 §2.5!)
    lr_res = nominate_lr_family_from_dev(
        nominated_candidates=nom_res.candidates,
        dev_bags=lr_dev_bags,
        subpop_evals_by_bag_key=subpop_evals_by_bag_key,
        hk200_genes=nom_res.hk200_genes,
        gate_axis_genes=gate_axis_genes,
        repo_root=root,
        stage=STAGE_NAME,
        subpop_cfg=subpop_cfg,
        max_axes=MAX_FROZEN_LR_AXES,
    )
    lr_json_path = save_frozen_lr_family(
        lr_res,
        resolved_out_dir / "frozen_lr_family.json",
        stage=STAGE_NAME,
        repo_root=root,
    )
    print(f"[M5-LR] status={lr_res.status} | n_frozen_axes={len(lr_res.axes)}", flush=True)

    # 7. 2D joint (D_T, D_N) power simulation (preserving exact M_cand in {0,1,2,3} & requiring M3 attrition!)
    ceilings = m0_gate["gate_decision"]["verified_ceilings"]
    emp_etas = _extract_empirical_dev_etas(
        m3_attr_csv,
        stage=STAGE_NAME,
        repo_root=root,
        require_present=not bool(active_overrides),
    )
    power_kwargs = dict(
        n_sims=int(n_power_sims),
        n_pair_src1_max=int(ceilings["gse315534_n_pair_max"]),
        n_pair_src2_max=int(ceilings["gse225857_n_pair_max"]),
        n_quartet_src2_max=int(ceilings["gse225857_n_quartet_max"]),
        m_cand_primary=int(nom_res.m_cand),
        empirical_etas={lin: eta for lin, eta in emp_etas.items() if eta is not None},
    )

    # The power grid and model fits have independent inputs after nomination.
    with ExitStack() as stack:
        power_future = None
        if n_workers > 1 or n_power_workers > 1:
            cpu_pool = stack.enter_context(ProcessPoolExecutor(
                max_workers=n_power_workers, mp_context=multiprocessing.get_context("spawn"),
            ))
            coordinator = stack.enter_context(ThreadPoolExecutor(max_workers=1))
            power_future = coordinator.submit(run_power_simulation_2d, **power_kwargs, executor=cpu_pool)

        models_manifest, model_bundle_files, model_extra_inputs = _fit_deployed_models_for_m5(
            repo_root=root,
            out_dir=resolved_out_dir,
            all_bags_by_lineage=all_bags_by_lineage,
            protocol_donor_rosters=protocol_rosters,
            protocols=protocols,
            representations=representations,
            n_steps=int(n_steps),
            train_device=train_device,
            scgpt_pretrained_dir=scgpt_pretrained_dir,
            mmap_cache_dir=mmap_cache_dir,
            verify_m4_scgpt_manifest=not bool(active_overrides),
            stage=STAGE_NAME,
            n_workers=n_workers,
        )
        power_rep = power_future.result() if power_future else run_power_simulation_2d(**power_kwargs)

    power_json_path, power_csv_path = save_power_simulation_2d(
        power_rep,
        resolved_out_dir / "power_simulation_2d.json",
        csv_path=resolved_out_dir / "power_simulation_2d.csv",
        stage=STAGE_NAME,
        repo_root=root,
    )

    input_paths.extend(model_extra_inputs)
    with guarded_open(models_manifest_path, "w", stage=STAGE_NAME, repo_root=root, encoding="utf-8") as fh:
        json.dump(models_manifest, fh, indent=2, sort_keys=True)
        fh.write("\n")

    primary_outputs = [
        verif_path,
        cand_json_path,
        lr_json_path,
        power_json_path,
        models_manifest_path,
        *model_bundle_files,
    ]
    if power_csv_path is not None:
        primary_outputs.append(power_csv_path)

    # 9. Record primary M5 deliverables in ProvenanceDAG FIRST (before publishing FREEZE_LOCK.json!)
    dag: Optional[ProvenanceDAG] = None
    if register_provenance:
        dag = ProvenanceDAG(root)
        unique_inputs = sorted({p.resolve() for p in input_paths if p.is_file()})
        for out_f in primary_outputs:
            if out_f.is_file():
                dag.record_artifact(
                    out_f,
                    stage=STAGE_NAME,
                    producer=PRODUCER_NAME,
                    inputs=unique_inputs,
                    metadata={"non_canonical_overrides": active_overrides},
                )
        dag.save()

    # 10. Publish & validate cryptographic FREEZE_LOCK.json ONLY AFTER all artifact & DAG checks succeed!
    lock_sha = ""
    lock_path: Optional[Path] = None
    if resolved_out_dir == canonical_out_dir:
        extra_paths = [p for p in [power_csv_path] if p is not None]
        lock_res = build_and_verify_freeze_lock(
            root,
            run_live_verify_stage=False,
            stage=STAGE_NAME,
            extra_frozen_paths=extra_paths,
            include_deployed_models_tree=True,
            extra_metadata={
                "sandbox_info": sb_info,
                "total_wall_seconds": round(time.perf_counter() - t_start, 2),
                "peak_cpu_rss_mib": _peak_cpu_rss_mib(),
                "empirical_dev_attrition": {
                    lin: {"eta": eta, "status": "ESTIMATED" if eta is not None else "NO_CLINICAL_DONOR_TISSUES"}
                    for lin, eta in emp_etas.items()
                },
            },
            allow_synthetic_test_fixture=False,
            provenance_inputs=[p for p in primary_outputs if p.is_file()],
        )
        lock_path = lock_res.lock_path
        lock_sha = lock_res.lock_sha256

    return {
        "schema_version": "2.7.0",
        "stage": STAGE_NAME,
        "output_dir_rel": resolved_out_dir.relative_to(root).as_posix(),
        "m_cand": nom_res.m_cand,
        "n_frozen_lr_axes": len(lr_res.axes),
        "n_deployed_bundles_ok": models_manifest["n_bundles_ok"],
        "freeze_lock_sha256": lock_sha,
        "total_wall_seconds": round(time.perf_counter() - t_start, 2),
        "peak_cpu_rss_mib": _peak_cpu_rss_mib(),
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run M5 cryptographic freeze pipeline inside OS sandbox.")
    p.add_argument("--repo-root", default=str(_REPO_ROOT_PATH))
    p.add_argument("--protocols", default="JointDev,Dev245")
    p.add_argument("--representations", default="PCA-32,scGPT-512")
    p.add_argument("--n-steps", type=int, default=DEFAULT_TRAIN_STEPS)
    p.add_argument("--n-power-sims", type=int, default=DEFAULT_N_POWER_SIMS)
    p.add_argument("--train-device", "--device", default="cpu")
    p.add_argument("--n-workers", type=int, default=1)
    p.add_argument("--n-power-workers", type=int, default=None)
    p.add_argument("--scgpt-pretrained-dir", default=None)
    p.add_argument("--mmap-cache-dir", default=None)
    p.add_argument("--output-dir", default=None)
    p.add_argument("--skip-live-verify-stage", action="store_true")
    p.add_argument("--no-register-provenance", action="store_true")
    p.add_argument("--allow-non-canonical-test-overrides", action="store_true")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    summary = run_m5_freeze_pipeline(
        Path(args.repo_root),
        protocols=[s.strip() for s in args.protocols.split(",") if s.strip()],
        representations=[s.strip() for s in args.representations.split(",") if s.strip()],
        n_steps=int(args.n_steps),
        n_power_sims=int(args.n_power_sims),
        train_device=str(args.train_device),
        n_workers=args.n_workers,
        n_power_workers=args.n_power_workers,
        scgpt_pretrained_dir=Path(args.scgpt_pretrained_dir) if args.scgpt_pretrained_dir else None,
        mmap_cache_dir=Path(args.mmap_cache_dir) if args.mmap_cache_dir else None,
        run_live_verify_stage=not bool(args.skip_live_verify_stage),
        register_provenance=not bool(args.no_register_provenance),
        output_dir=Path(args.output_dir) if args.output_dir else None,
        allow_non_canonical_test_overrides=bool(args.allow_non_canonical_test_overrides),
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

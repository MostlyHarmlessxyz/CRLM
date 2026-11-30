#!/usr/bin/env python3
"""M7 Pipeline: Explicit-Background Pathway ORA/GSEA, Strict-Denom Frozen-Family LIANA+, GSE335552 Xenium Spatial & Wet-Lab Protocols.

Implements V2.7 Master Specification §3 & Part 06:
- ZERO eager module-level file reads; calls `assert_stage_sandbox_active("M7_M8")` AND
  `validate_freeze_lock()` FIRST before reading any config, artifact, or external data!
- Routes 100% of file I/O through `crlm_v2.infra.firewall.{guarded_open, validate_path_access}`.
- Canonical `artifacts/m7/` immutability: refuses `allow_non_canonical_test_overrides=True`, injected bags,
  custom paths, or incomplete upstream M0/M3/M4/M5/M6 prerequisites targeting canonical `artifacts/m7/`.
- Reads M6's exact `m6_external_bags_index.parquet` schema (`meta_rel_path`, `matrix_rel_path`, `mask_mode`,
  `is_eligible`, `bag_status`, `mask_sha256`), reconciles index vs payload metadata + primary `mask_mode`,
  keeps measurement-valid `<50`-cell bags so M7's `>=10`-cell L-R rule governs, and enforces positive M0
  CRLM membership (`GSE315534` `crlm_patients`) + `GSE225857` `TRACEABLE_UNIQUE` clinical patient remapping.
- Records exact per-output input edges in `ProvenanceDAG` (zero external inputs on Dev pathway annotations!).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import multiprocessing
import os
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

_REPO_ROOT_PATH = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT_PATH) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT_PATH))

import numpy as np
import pandas as pd
import psutil
import scipy.sparse as sp
import yaml

from crlm_v2.biology.dev_attrition_rehearsal import load_m4_outer_gene_attributions
from crlm_v2.biology.subpop_spec import (
    BagSubpopEvaluation,
    CANONICAL_LINEAGES,
    evaluate_bag_subpopulations,
    load_frozen_subpop_gates_config,
)
from crlm_v2.encoders.fold_pca import BagExpressionInput
from crlm_v2.infra.firewall import (
    guarded_open,
    validate_freeze_lock,
    validate_path_access,
)
from crlm_v2.infra.provenance import ProvenanceDAG
from crlm_v2.infra.sandbox_runner import assert_stage_sandbox_active
from crlm_v2.io.library_mask import (
    MASK_MODE_CONSERVATIVE_NONZERO,
    MASK_MODE_RAW_FEATURES,
)
from crlm_v2.mechanism.liana_frozen_family import (
    evaluate_frozen_lr_family,
    is_lr_measurement_valid_bag,
    load_frozen_lr_family_manifest,
)
from crlm_v2.mechanism.pathway_enrichment import (
    CANONICAL_GMT_ONTOLOGY_IDS,
    DEFAULT_GSEA_PERMUTATIONS,
    load_explicit_g_gate_background,
    run_m7_pathway_enrichment_suite,
)
from crlm_v2.mechanism.wetlab_hypothesis_spec import (
    generate_wetlab_falsification_protocols,
    save_wetlab_falsification_protocols,
)
from crlm_v2.mechanism.xenium_h5_spatial import (
    CANONICAL_GSE335552_SLIDES,
    CELL_OCCUPANCY_PROXY_MASK_NAME,
    PROXY_MASK_SCOPE_DISCLAIMER,
    SPATIAL_PERM_DEFAULT_REPS,
    XENIUM_DISJOINT_TABLE_COLUMNS,
    XENIUM_HOMOTYPIC_RING_COLUMNS,
    XeniumHomotypicRingSummary,
    XeniumSlideData,
    XeniumSpatialAxisResult,
    apply_across_slide_bh_to_spatial_results,
    compute_slide_log1p_cp10k,
    gate_xenium_subpopulations_kleene,
    load_aligned_xenium_slide,
    make_unestimable_spatial_axis_result,
    partition_xenium_measured_rois,
    run_xenium_spatial_axis_test,
    verify_gse335552_panel_contract,
)


STAGE_NAME = "M7_M8"
PRODUCER_NAME = "scripts/m7_run_mechanism_and_spatial.py"

M6_ALLOWED_SC_EXTERNAL_COHORTS = frozenset(
    {
        "GSE315534",
        "GSE225857",
        "E-MTAB-11536",
        "GSE178318",
        "GSE203608",
        "GSE298084",
    }
)

PRIMARY_LR_EXT_E1_COHORTS = frozenset({"GSE315534", "GSE225857"})

PRIMARY_EXT_E1_MASK_MODE_BY_COHORT: Mapping[str, str] = {
    "GSE315534": MASK_MODE_RAW_FEATURES,
    "GSE225857": MASK_MODE_CONSERVATIVE_NONZERO,
}

CANONICAL_M6_PRIMARY_BAGS_INDEX_REL = (
    "artifacts/m6_unsealed_staging/primary/m6_external_bags_index.parquet"
)


def _peak_cpu_rss_mib() -> float:
    ru_max = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    cur_rss = float(psutil.Process(os.getpid()).memory_info().rss) / (1024.0 * 1024.0)
    return round(max(ru_max, cur_rss), 2)


def _clean_json(obj: Any) -> Any:
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        if math.isnan(v):
            return None
        if math.isinf(v):
            return "+inf" if v > 0 else "-inf"
        return v
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    return obj


def _compute_measured_genes_sha256(measured_genes: Iterable[str]) -> str:
    payload = "\n".join(sorted(str(g) for g in measured_genes)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _sha256_guarded(path: Path, *, stage: str, repo_root: Path) -> str:
    h = hashlib.sha256()
    with guarded_open(path, "rb", stage=stage, repo_root=repo_root, compute_sha256=False) as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _write_json_guarded(
    path: Path,
    payload: Mapping[str, Any],
    *,
    stage: str,
    repo_root: Path,
) -> Path:
    resolved = validate_path_access(path, stage=stage, mode="w", repo_root=repo_root)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with guarded_open(resolved, "w", stage=stage, repo_root=repo_root, encoding="utf-8") as fh:
        json.dump(_clean_json(dict(payload)), fh, indent=2, sort_keys=True)
        fh.write("\n")
    return resolved


def _write_csv_guarded(
    path: Path,
    df: pd.DataFrame,
    *,
    stage: str,
    repo_root: Path,
) -> Path:
    resolved = validate_path_access(path, stage=stage, mode="wb", repo_root=repo_root)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(resolved, index=False)
    return resolved


def _resolve_contained_path(
    rel_or_abs: str | Path,
    *,
    repo_root: Path,
    allowed_parent: Path,
    label: str,
) -> Path:
    p_in = Path(rel_or_abs)
    resolved = p_in.resolve() if p_in.is_absolute() else (repo_root / p_in).resolve()
    if not resolved.is_relative_to(repo_root.resolve()):
        raise ValueError(f"{label}='{rel_or_abs}' escapes repo_root='{repo_root.resolve()}'!")
    if not resolved.is_relative_to(allowed_parent.resolve()):
        raise ValueError(
            f"{label}='{rel_or_abs}' escapes designated directory '{allowed_parent.resolve()}'!"
        )
    return resolved


def _assert_inputs_inside_repo_root(paths: Iterable[Path], *, repo_root: Path) -> List[Path]:
    """Fail closed if ANY provenance input path resolves outside `repo_root` or does not exist."""
    root = repo_root.resolve()
    checked: List[Path] = []
    for p in paths:
        rp = Path(p).resolve()
        if not rp.is_relative_to(root):
            raise ValueError(f"Provenance input '{rp}' escapes repo_root='{root}'!")
        if not rp.is_file():
            raise FileNotFoundError(f"Provenance input does not exist on disk: '{rp}'")
        checked.append(rp)
    return sorted(set(checked))


def _resolve_pinned_m6_primary_bags_index(
    repo_root: Path,
    *,
    stage: str = STAGE_NAME,
    enforce_canonical_location: bool = True,
) -> Tuple[Path, Optional[str], List[Path]]:
    """Resolve and pin the exact M6 primary external bags index path & SHA-256 (`P0-2`)."""
    root = repo_root.resolve()
    canon_idx = (root / CANONICAL_M6_PRIMARY_BAGS_INDEX_REL).resolve()
    m6_sum_p = (root / "artifacts" / "m6" / "m6_summary_report.json").resolve()
    dag_p = (root / "artifacts" / "provenance_dag.json").resolve()

    pinned_idx = canon_idx
    expected_sha: Optional[str] = None
    extra_inputs: List[Path] = []

    if m6_sum_p.is_file():
        with guarded_open(m6_sum_p, "rb", stage=stage, repo_root=root, compute_sha256=True) as fh:
            m6_sum = json.loads(fh.read().decode("utf-8"))
        extra_inputs.append(m6_sum_p)
        rel_idx = str(
            m6_sum.get("primary_external_bags_index_rel_path")
            or m6_sum.get("primary_bags_index_rel")
            or ""
        ).strip()
        if rel_idx:
            pinned_idx = _resolve_contained_path(
                rel_idx,
                repo_root=root,
                allowed_parent=root,
                label="primary_external_bags_index_rel_path",
            )
            if enforce_canonical_location and pinned_idx != canon_idx:
                raise ValueError(
                    f"Canonical M6 primary_external_bags_index_rel_path must equal "
                    f"'{CANONICAL_M6_PRIMARY_BAGS_INDEX_REL}', got '{rel_idx}'."
                )
        raw_sha = str(m6_sum.get("primary_external_bags_index_sha256") or "").strip().lower()
        if raw_sha:
            expected_sha = raw_sha

    if dag_p.is_file():
        with guarded_open(dag_p, "rb", stage=stage, repo_root=root, compute_sha256=False) as fh:
            dag_obj = json.loads(fh.read().decode("utf-8"))
        nodes = dag_obj.get("nodes", {}) if isinstance(dag_obj, Mapping) else {}
        target_rel = pinned_idx.relative_to(root).as_posix()
        dag_sha: Optional[str] = None
        if isinstance(nodes.get(target_rel), Mapping):
            s_node = str(nodes[target_rel].get("sha256", "")).strip().lower()
            if len(s_node) == 64:
                dag_sha = s_node
        if dag_sha is None and isinstance(nodes.get("artifacts/m6/m6_summary_report.json"), Mapping):
            for inp in nodes["artifacts/m6/m6_summary_report.json"].get("inputs", []):
                if isinstance(inp, Mapping) and str(inp.get("path", "")).strip() == target_rel:
                    s_inp = str(inp.get("sha256", "")).strip().lower()
                    if len(s_inp) == 64:
                        dag_sha = s_inp
                        break
        if dag_sha is not None:
            if expected_sha is not None and expected_sha != dag_sha:
                raise ValueError(
                    f"M6 primary external bags index SHA-256 mismatch between m6_summary_report.json "
                    f"({expected_sha}) and provenance_dag.json ({dag_sha})!"
                )
            expected_sha = dag_sha

    return pinned_idx, expected_sha, extra_inputs


def _load_exported_external_bags(
    repo_root: Path,
    index_parquet: Path,
    *,
    gate_axis_genes: Sequence[str],
    subpop_cfg: Mapping[str, Any],
    stage: str = STAGE_NAME,
    allowed_index_parent: Optional[Path] = None,
    expected_index_sha256: Optional[str] = None,
    require_index_sha256_pin: bool = False,
) -> Tuple[Dict[str, List[BagExpressionInput]], Dict[str, BagSubpopEvaluation], Dict[str, str], List[Path]]:
    """Load M6-serialized external bags index (`meta_rel_path`, `matrix_rel_path`, `mask_mode`, ...) via firewall.

    Checks ALL index cohort identities against the M6 6-cohort allowlist (`GSE335552` rejected),
    requires an authoritative M6 SHA-256 pin when `require_index_sha256_pin=True` (`R3 P1-1`),
    selects primary Ext-E1 L-R cohorts (`GSE315534`, `GSE225857`) FIRST before touching auxiliary payloads (`P0-3`),
    and enforces non-empty matching index/payload `mask_mode` + mandatory `mask_sha256` on every primary bag (`P1-2`).
    """
    root = repo_root.resolve()
    parent_bound = (allowed_index_parent or root).resolve()
    idx_resolved = _resolve_contained_path(
        index_parquet,
        repo_root=root,
        allowed_parent=parent_bound,
        label="external_bags_index",
    )
    norm_exp_sha = str(expected_index_sha256 or "").strip().lower()
    if require_index_sha256_pin and (
        len(norm_exp_sha) != 64 or any(c not in "0123456789abcdef" for c in norm_exp_sha)
    ):
        raise ValueError(
            f"Strict/canonical M7 refuses unpinned external bags index '{idx_resolved}': "
            "neither m6_summary_report.json['primary_external_bags_index_sha256'] nor provenance_dag.json "
            "provides an authoritative 64-hex SHA-256 digest (P1-1)."
        )
    resolved_idx = validate_path_access(idx_resolved, stage=stage, mode="rb", repo_root=root, compute_sha256=True)
    if norm_exp_sha:
        actual_idx_sha = _sha256_guarded(resolved_idx, stage=stage, repo_root=root)
        if actual_idx_sha != norm_exp_sha:
            raise ValueError(
                f"M6 primary external bags index SHA-256 mismatch at '{resolved_idx}': "
                f"expected={norm_exp_sha}, actual={actual_idx_sha}."
            )
    idx_df = pd.read_parquet(resolved_idx)
    accessed: List[Path] = [resolved_idx]
    designated_bag_dir = resolved_idx.parent.resolve()

    req_idx_cols = {
        "bag_key",
        "cohort_id",
        "donor_uid",
        "tissue_type",
        "mask_mode",
        "lesion_uid",
        "library_uid",
        "lineage",
        "is_eligible",
        "bag_status",
        "mask_sha256",
        "meta_rel_path",
        "matrix_rel_path",
    }
    if len(idx_df) > 0:
        miss_cols = sorted(req_idx_cols - set(idx_df.columns))
        if miss_cols:
            raise ValueError(
                f"M6 external bags index '{resolved_idx}' missing required schema columns: {miss_cols}"
            )
        cohorts_seen = set(idx_df["cohort_id"].astype(str).tolist())
        forbidden = sorted(cohorts_seen - M6_ALLOWED_SC_EXTERNAL_COHORTS)
        if forbidden:
            raise RuntimeError(
                f"Forbidden cohort(s) {forbidden} in scRNA external bags index '{resolved_idx}'!"
            )

    # P0-3: Select primary Ext-E1 L-R cohorts FIRST so valid auxiliary M6 cohorts (e.g. GSE203608) never abort M7!
    primary_idx_df = (
        idx_df[idx_df["cohort_id"].astype(str).isin(PRIMARY_LR_EXT_E1_COHORTS)].copy()
        if len(idx_df) > 0
        else idx_df
    )

    bags_by_lin: Dict[str, List[BagExpressionInput]] = {lin: [] for lin in CANONICAL_LINEAGES}
    subpop_evals: Dict[str, BagSubpopEvaluation] = {}
    mask_modes_by_key: Dict[str, str] = {}

    for row in primary_idx_df.itertuples(index=False):
        lin = str(row.lineage)
        if lin not in bags_by_lin:
            raise ValueError(f"Unknown canonical lineage {lin!r} in external bags index '{resolved_idx}'.")

        meta_p = _resolve_contained_path(
            str(row.meta_rel_path),
            repo_root=root,
            allowed_parent=designated_bag_dir,
            label="meta_rel_path",
        )
        mat_p = _resolve_contained_path(
            str(row.matrix_rel_path),
            repo_root=root,
            allowed_parent=designated_bag_dir,
            label="matrix_rel_path",
        )
        with guarded_open(meta_p, "rb", stage=stage, repo_root=root, compute_sha256=True) as fh:
            meta = json.loads(fh.read().decode("utf-8"))

        meta_cohort = str(meta.get("cohort_id", ""))
        if meta_cohort == "GSE335552" or meta_cohort not in PRIMARY_LR_EXT_E1_COHORTS:
            raise RuntimeError(
                f"Forbidden or mismatched cohort {meta_cohort!r} inside primary Ext-E1 bag metadata '{meta_p}'!"
            )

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
                raise ValueError(
                    f"Bag index vs payload identity mismatch on {id_field} at '{meta_p}': "
                    f"meta={meta.get(id_field)!r} != index={row_val!r}"
                )

        # P1-2: Require non-empty, equal mask_mode in BOTH index and payload .meta.json!
        row_mmode = str(getattr(row, "mask_mode", "") or "").strip()
        meta_mmode = str(meta.get("mask_mode", "") or "").strip()
        if not row_mmode or not meta_mmode:
            raise ValueError(
                f"Primary Ext-E1 bag '{row.bag_key}' requires non-empty 'mask_mode' in BOTH index and payload "
                f"metadata '{meta_p}' (index={row_mmode!r}, meta={meta_mmode!r})."
            )
        if meta_mmode != row_mmode:
            raise ValueError(
                f"Bag mask_mode mismatch at '{meta_p}': meta={meta_mmode!r} != index={row_mmode!r}"
            )
        expected_primary_mmode = PRIMARY_EXT_E1_MASK_MODE_BY_COHORT[str(row.cohort_id)]
        if row_mmode != expected_primary_mmode:
            raise ValueError(
                f"Primary M7 L-R refuses non-primary mask_mode={row_mmode!r} for cohort '{row.cohort_id}' "
                f"(expected {expected_primary_mmode!r})."
            )

        measured_set = frozenset(str(g) for g in meta["measured_genes"])
        row_mask_sha = str(getattr(row, "mask_sha256", "") or "").strip().lower()
        if len(row_mask_sha) != 64:
            raise ValueError(
                f"Primary Ext-E1 bag '{row.bag_key}' is missing mandatory 64-hex 'mask_sha256' in index!"
            )
        meta_mask_sha = str(meta.get("mask_sha256", "") or "").strip().lower()
        if meta_mask_sha and meta_mask_sha != row_mask_sha:
            raise ValueError(
                f"LibraryMask SHA-256 mismatch between index and payload metadata on bag '{row.bag_key}': "
                f"index={row_mask_sha}, meta={meta_mask_sha}."
            )
        actual_mask_sha = _compute_measured_genes_sha256(measured_set)
        if actual_mask_sha != row_mask_sha:
            raise ValueError(
                f"LibraryMask SHA-256 mismatch on bag '{row.bag_key}': "
                f"index={row_mask_sha}, computed={actual_mask_sha}."
            )

        resolved_mat = validate_path_access(mat_p, stage=stage, mode="rb", repo_root=root, compute_sha256=True)
        mat = sp.load_npz(resolved_mat).tocsr()
        accessed.extend([meta_p, resolved_mat])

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
            measured_genes=measured_set,
            is_eligible=bool(row.is_eligible),
            bag_status=str(row.bag_status),
            mask_sha256=row_mask_sha,
        )
        bags_by_lin[lin].append(bag)
        mask_modes_by_key[bag.bag_key] = row_mmode
        # Evaluate Kleene subpopulations on ALL measurement-valid pure-lineage bags (including 10..49 cell bags!)
        if is_lr_measurement_valid_bag(bag):
            subpop_evals[bag.bag_key] = evaluate_bag_subpopulations(bag, gate_axis_genes, subpop_cfg)

    return bags_by_lin, subpop_evals, mask_modes_by_key, accessed


def _discover_gse335552_slide_files(
    xenium_dir: Path,
    *,
    repo_root: Path,
    stage: str = STAGE_NAME,
) -> List[Dict[str, Any]]:
    """Validate `xenium_dir` through firewall & containment BEFORE enumerating paired H5 + cells.parquet[.gz]."""
    root = repo_root.resolve()
    xen_resolved = xenium_dir.resolve()
    if not xen_resolved.is_relative_to(root):
        raise ValueError(f"xenium_dir='{xen_resolved}' escapes repo_root='{root}'!")
    validate_path_access(xen_resolved, stage=stage, mode="rb", repo_root=root, compute_sha256=False)
    if not xen_resolved.is_dir():
        raise FileNotFoundError(f"GSE335552 Xenium directory does not exist: {xen_resolved}")

    specs: List[Dict[str, Any]] = []
    for slide_id, meta in sorted(CANONICAL_GSE335552_SLIDES.items()):
        h5_matches = sorted(xen_resolved.rglob(f"*{slide_id}*cell_feature_matrix.h5"))
        if not h5_matches:
            h5_matches = sorted(xen_resolved.rglob(f"*{slide_id}*.h5"))
        pq_matches = sorted(xen_resolved.rglob(f"*{slide_id}*cells.parquet.gz"))
        if not pq_matches:
            pq_matches = sorted(xen_resolved.rglob(f"*{slide_id}*cells.parquet"))
        if len(h5_matches) != 1 or len(pq_matches) != 1:
            raise FileNotFoundError(
                f"Expected unique paired H5 and cells.parquet[.gz] for '{slide_id}' under '{xen_resolved}'; "
                f"found h5={[p.name for p in h5_matches]}, parquet={[p.name for p in pq_matches]}."
            )
        h5_p = _resolve_contained_path(h5_matches[0], repo_root=root, allowed_parent=xen_resolved, label="h5_path")
        pq_p = _resolve_contained_path(pq_matches[0], repo_root=root, allowed_parent=xen_resolved, label="cells_parquet_path")
        specs.append(
            {
                "slide_id": slide_id,
                "donor_id": str(meta["donor"]),
                "tissue_type": str(meta["tissue"]),
                "h5_path": h5_p,
                "cells_parquet_path": pq_p,
            }
        )
    return specs


def _filter_primary_ext_e1_bags(
    bags_by_lineage: Mapping[str, Sequence[BagExpressionInput]],
    *,
    repo_root: Path,
    subpop_evals: Optional[Mapping[str, BagSubpopEvaluation]] = None,
    mask_modes_by_bag_key: Optional[Mapping[str, str]] = None,
    require_mask_mode_provenance: bool = True,
    nonmet_315534_donors: Sequence[str] = (),
    allow_caller_nonmet_override: bool = False,
    stage: str = STAGE_NAME,
) -> Tuple[Dict[str, List[BagExpressionInput]], Dict[str, BagSubpopEvaluation], Optional[Path]]:
    """Restrict primary LIANA+ bags strictly to Ext-E1 (fail-closed positive CRLM roster + clinical ID remapping + primary mask_mode)."""
    has_225 = any(b.cohort_id == "GSE225857" for bl in bags_by_lineage.values() for b in bl)
    has_315 = any(b.cohort_id == "GSE315534" for bl in bags_by_lineage.values() for b in bl)

    m0_p = (repo_root / "artifacts" / "m0" / "external_feasibility_gate.json").resolve()
    alias_to_canon_225: Dict[str, str] = {}
    untraceable_225: set[str] = set()
    crlm_315_short: set[str] = set()
    m0_nonmet_315: set[str] = set()
    used_m0: Optional[Path] = None

    if m0_p.is_file():
        with guarded_open(m0_p, "rb", stage=stage, repo_root=repo_root, compute_sha256=True) as fh:
            m0_gate = json.loads(fh.read().decode("utf-8"))
        used_m0 = m0_p
        classifications = m0_gate.get("gse225857_identity_audit", {}).get("code_classifications", {})
        if not isinstance(classifications, Mapping):
            raise ValueError(f"Malformed gse225857_identity_audit.code_classifications in {m0_p}")
        for code, entry in sorted(classifications.items()):
            if not isinstance(entry, Mapping):
                continue
            cls = str(entry.get("classification", "")).strip()
            cid_raw = entry.get("clinical_patient_id")
            cid = str(cid_raw).strip() if cid_raw is not None else ""
            if cls == "TRACEABLE_UNIQUE" and cid:
                canon_uid = f"GSE225857::{cid}"
                for alias in (str(code), f"GSE225857::{code}", cid, canon_uid):
                    alias_to_canon_225[alias] = canon_uid
            else:
                untraceable_225.update({str(code), f"GSE225857::{code}"})
                if cid:
                    untraceable_225.update({cid, f"GSE225857::{cid}"})

        gse315_meta = m0_gate.get("public_download_availability", {}).get("GSE315534", {})
        if has_315:
            raw_crlm = gse315_meta.get("crlm_patients") if isinstance(gse315_meta, Mapping) else None
            if not isinstance(raw_crlm, list) or len(raw_crlm) == 0:
                raise ValueError(
                    f"Fail-closed Ext-E1 filter: '{m0_p}' missing mandatory positive 'crlm_patients' roster for GSE315534."
                )
            crlm_315_short = {str(p).strip() for p in raw_crlm if str(p).strip()}
        if isinstance(gse315_meta, Mapping):
            for nm in gse315_meta.get("non_metastatic_crc_patients", []):
                m0_nonmet_315.update({str(nm).strip(), f"GSE315534::{str(nm).strip()}"})
    elif has_225 or has_315:
        raise FileNotFoundError(
            f"External Ext-E1 bags require verified M0 feasibility gate '{m0_p}' to enforce GSE225857 traceability "
            f"and GSE315534 positive CRLM membership (fail-closed)."
        )

    caller_nonmet = [str(d).strip() for d in nonmet_315534_donors if str(d).strip()]
    if caller_nonmet and not allow_caller_nonmet_override:
        raise ValueError(
            "Caller-supplied nonmet_315534_donors is prohibited on canonical runs (P1-1); "
            "GSE315534 CRLM vs non-metastatic donor membership must derive strictly from M0!"
        )
    nonmet_set = m0_nonmet_315 | set(caller_nonmet)
    filtered: Dict[str, List[BagExpressionInput]] = {lin: [] for lin in CANONICAL_LINEAGES}
    remapped_evals: Dict[str, BagSubpopEvaluation] = dict(subpop_evals or {})

    for lin in CANONICAL_LINEAGES:
        for b in bags_by_lineage.get(lin, ()):
            if b.cohort_id not in PRIMARY_LR_EXT_E1_COHORTS:
                continue

            if require_mask_mode_provenance:
                if mask_modes_by_bag_key is None:
                    raise ValueError(
                        f"Bag '{b.bag_key}' missing mandatory measurement mask_mode provenance map!"
                    )
                mmode = str(mask_modes_by_bag_key.get(b.bag_key, "") or "").strip()
                expected_mmode = PRIMARY_EXT_E1_MASK_MODE_BY_COHORT[b.cohort_id]
                if mmode != expected_mmode:
                    raise ValueError(
                        f"Primary M7 L-R rejected bag '{b.bag_key}' with mask_mode={mmode!r} "
                        f"(expected explicit primary mode {expected_mmode!r} for {b.cohort_id})."
                    )

            short_d = b.donor_uid.split("::")[-1].strip()
            canon_donor: Optional[str] = None
            if b.cohort_id == "GSE315534":
                if (
                    short_d in crlm_315_short
                    and short_d not in nonmet_set
                    and b.donor_uid not in nonmet_set
                ):
                    canon_donor = f"GSE315534::{short_d}"
            elif b.cohort_id == "GSE225857":
                if b.donor_uid not in untraceable_225 and short_d not in untraceable_225:
                    canon_donor = alias_to_canon_225.get(b.donor_uid) or alias_to_canon_225.get(short_d)

            if canon_donor is None:
                continue

            old_key = b.bag_key
            if b.donor_uid != canon_donor:
                b_new = BagExpressionInput(**{**b.__dict__, "donor_uid": canon_donor})
            else:
                b_new = b
            filtered[lin].append(b_new)
            if subpop_evals is not None and old_key in subpop_evals:
                ev_old = subpop_evals[old_key]
                if b_new.bag_key != old_key or ev_old.donor_uid != canon_donor:
                    remapped_evals[b_new.bag_key] = BagSubpopEvaluation(
                        bag_key=b_new.bag_key,
                        cohort_id=ev_old.cohort_id,
                        donor_uid=canon_donor,
                        tissue_type=ev_old.tissue_type,
                        lesion_uid=ev_old.lesion_uid,
                        library_uid=ev_old.library_uid,
                        lineage=ev_old.lineage,
                        n_lineage_cells=ev_old.n_lineage_cells,
                        gate_axis_cov=ev_old.gate_axis_cov,
                        gate_result=ev_old.gate_result,
                        subpop_counts=dict(ev_old.subpop_counts),
                        subpop_proportions=dict(ev_old.subpop_proportions),
                        subpop_eligible_ge_20=dict(ev_old.subpop_eligible_ge_20),
                        n_subpop_ambiguous=ev_old.n_subpop_ambiguous,
                    )
                else:
                    remapped_evals[b_new.bag_key] = ev_old

    return filtered, remapped_evals, used_m0


def run_m7_mechanism_and_spatial(
    repo_root: Path,
    *,
    external_bags_by_lineage: Optional[Mapping[str, Sequence[BagExpressionInput]]] = None,
    external_subpop_evals: Optional[Mapping[str, BagSubpopEvaluation]] = None,
    external_bag_mask_modes: Optional[Mapping[str, str]] = None,
    external_bags_index: Optional[Path] = None,
    nonmet_315534_donors: Sequence[str] = (),
    xenium_dir: Optional[Path] = None,
    xenium_slide_specs: Optional[Sequence[Mapping[str, Any]]] = None,
    verify_canonical_gse335552_panel: bool = True,
    ontology_ids: Sequence[str] = CANONICAL_GMT_ONTOLOGY_IDS,
    n_perm_gsea: int = DEFAULT_GSEA_PERMUTATIONS,
    n_perm_spatial: int = SPATIAL_PERM_DEFAULT_REPS,
    n_workers: int = 1,
    emit_exploratory_lr_fallback: bool = True,
    register_provenance: bool = True,
    output_dir: Optional[Path] = None,
    allow_non_canonical_test_overrides: bool = False,
) -> Dict[str, Any]:
    """Execute complete M7 mechanism, strict-denom LIANA+, Xenium spatial & wet-lab pipeline inside sandbox."""
    if n_workers < 1:
        raise ValueError("n_workers must be >= 1")
    t_start = time.perf_counter()
    root = repo_root.resolve()

    # 1. MANDATORY OS sandbox + cryptographic FREEZE_LOCK verification BEFORE ANY file I/O!
    sb_info = assert_stage_sandbox_active(STAGE_NAME, repo_root=root)
    freeze_lock = validate_freeze_lock(root)

    canonical_out_dir = (root / "artifacts" / "m7").resolve()
    resolved_out_dir = canonical_out_dir if output_dir is None else Path(output_dir).resolve()
    if not resolved_out_dir.is_relative_to(root):
        raise ValueError(f"M7 output_dir must reside inside repo_root={root}, got {resolved_out_dir}")
    is_canonical_out = resolved_out_dir == canonical_out_dir or resolved_out_dir.is_relative_to(canonical_out_dir)

    canonical_xenium_dir = (root / "data" / "raw" / "vault_external" / "GSE335552").resolve()
    canonical_m6_primary_idx = (root / CANONICAL_M6_PRIMARY_BAGS_INDEX_REL).resolve()

    # 2. Canonical artifacts/m7/ immutability guard against ALL test-override & injection paths
    active_overrides: List[str] = []
    if allow_non_canonical_test_overrides:
        active_overrides.append("allow_non_canonical_test_overrides=True")
    if external_bags_by_lineage is not None or external_subpop_evals is not None:
        active_overrides.append("injected_external_bags")
    if any(str(d).strip() for d in nonmet_315534_donors):
        active_overrides.append("nonmet_315534_donors=custom")
    if external_bags_index is not None and Path(external_bags_index).resolve() != canonical_m6_primary_idx:
        active_overrides.append("non_canonical_external_bags_index")
    if xenium_dir is not None and Path(xenium_dir).resolve() != canonical_xenium_dir:
        active_overrides.append("custom_xenium_dir")
    if int(n_perm_gsea) != DEFAULT_GSEA_PERMUTATIONS:
        active_overrides.append(f"n_perm_gsea={n_perm_gsea}")
    if int(n_perm_spatial) != SPATIAL_PERM_DEFAULT_REPS:
        active_overrides.append(f"n_perm_spatial={n_perm_spatial}")
    if tuple(ontology_ids) != CANONICAL_GMT_ONTOLOGY_IDS:
        active_overrides.append(f"ontology_ids={list(ontology_ids)}")
    if not verify_canonical_gse335552_panel:
        active_overrides.append("verify_canonical_gse335552_panel=False")
    if xenium_slide_specs is not None:
        active_overrides.append("xenium_slide_specs=custom")
    if not emit_exploratory_lr_fallback:
        active_overrides.append("emit_exploratory_lr_fallback=False")
    if not register_provenance:
        active_overrides.append("register_provenance=False")

    if active_overrides:
        if not allow_non_canonical_test_overrides:
            raise ValueError(
                f"Non-canonical M7 overrides {active_overrides} require allow_non_canonical_test_overrides=True "
                "and an explicit non-canonical output_dir."
            )
        if is_canonical_out:
            raise ValueError(
                f"Refusing to write non-canonical M7 run ({active_overrides}) into canonical '{canonical_out_dir}'."
            )

    validate_path_access(resolved_out_dir, stage=STAGE_NAME, mode="w", repo_root=root)
    resolved_out_dir.mkdir(parents=True, exist_ok=True)

    # 3. Load frozen configs & M5/M6/M3/M4 upstream artifacts strictly through firewall
    lock_p = (root / "artifacts" / "m5" / "FREEZE_LOCK.json").resolve()
    cand_p = (root / "artifacts" / "m5" / "nominated_candidates.json").resolve()
    subpop_cfg_p = (root / "configs" / "frozen_subpop_gates.yaml").resolve()
    lineage_cfg_p = (root / "configs" / "frozen_lineage_gate.yaml").resolve()
    m6_adj_p = (root / "artifacts" / "m6" / "m6_candidate_evidence_adjudication.json").resolve()
    m3_loadings_p = (root / "artifacts" / "m3" / "program_full_loadings.parquet").resolve()

    with guarded_open(cand_p, "rb", stage=STAGE_NAME, repo_root=root, compute_sha256=True) as fh:
        cand_manifest = json.loads(fh.read().decode("utf-8"))
    candidates = list(cand_manifest.get("candidates", []))
    subpop_cfg = load_frozen_subpop_gates_config(subpop_cfg_p, stage=STAGE_NAME, repo_root=root)
    with guarded_open(lineage_cfg_p, "rb", stage=STAGE_NAME, repo_root=root, compute_sha256=True) as fh:
        lineage_cfg = yaml.safe_load(fh.read().decode("utf-8"))
    gate_axis, gate_axis_p = load_explicit_g_gate_background(root, stage=STAGE_NAME)

    pw_dag_inputs: set[Path] = {lock_p, cand_p, gate_axis_p}
    lr_dag_inputs: set[Path] = {lock_p, cand_p, subpop_cfg_p, gate_axis_p}
    spatial_dag_inputs: set[Path] = {lock_p, subpop_cfg_p, lineage_cfg_p}
    wetlab_dag_inputs: set[Path] = {lock_p, cand_p}

    m6_adjudications: List[Dict[str, Any]] = []
    if m6_adj_p.is_file():
        with guarded_open(m6_adj_p, "rb", stage=STAGE_NAME, repo_root=root, compute_sha256=True) as fh:
            m6_adj_obj = json.loads(fh.read().decode("utf-8"))
        m6_adjudications = list(m6_adj_obj.get("primary_hk200_adjudications", []))
        wetlab_dag_inputs.add(m6_adj_p)
    elif is_canonical_out or not allow_non_canonical_test_overrides:
        raise FileNotFoundError(f"Canonical M7 requires M6 adjudication artifact: {m6_adj_p}")

    full_loadings_df: Optional[pd.DataFrame] = None
    if m3_loadings_p.is_file():
        resolved_ld = validate_path_access(m3_loadings_p, stage=STAGE_NAME, mode="rb", repo_root=root, compute_sha256=True)
        full_loadings_df = pd.read_parquet(resolved_ld)
        pw_dag_inputs.add(resolved_ld)
    elif is_canonical_out or not allow_non_canonical_test_overrides:
        raise FileNotFoundError(f"Canonical M7 requires M3 full loadings parquet for GSEA: {m3_loadings_p}")

    gene_attr_df: Optional[pd.DataFrame] = None
    try:
        gene_attr_df, attr_paths, _attr_src = load_m4_outer_gene_attributions(root, stage=STAGE_NAME)
        pw_dag_inputs.update(attr_paths)
    except FileNotFoundError:
        if is_canonical_out or not allow_non_canonical_test_overrides:
            raise
        gene_attr_df = None

    # 4. Module 1: Explicit G_gate Background Pathway ORA + Pre-Ranked GSEA (pure Dev inputs!)
    ora_df, gsea_df, pw_summary, pw_inputs = run_m7_pathway_enrichment_suite(
        repo_root=root,
        nominated_candidates=candidates,
        program_full_loadings_df=full_loadings_df,
        paired_bg_mil_attributions_df=gene_attr_df,
        ontology_ids=ontology_ids,
        n_perm=int(n_perm_gsea),
        stage=STAGE_NAME,
        strict_canonical_inputs=bool(is_canonical_out or not allow_non_canonical_test_overrides),
    )
    pw_dag_inputs.update(pw_inputs)

    # 5. Module 2: Strict Consistent-Denominator Frozen-Family LIANA+
    frozen_lr_axes, hk200_genes, _lr_raw, lr_inputs = load_frozen_lr_family_manifest(
        root, stage=STAGE_NAME
    )
    lr_dag_inputs.update(lr_inputs)
    spatial_dag_inputs.update(lr_inputs)

    strict_canonical_mode = bool(is_canonical_out or not allow_non_canonical_test_overrides)
    pinned_m6_idx, pinned_m6_idx_sha, pinned_m6_inputs = _resolve_pinned_m6_primary_bags_index(
        root,
        stage=STAGE_NAME,
        enforce_canonical_location=strict_canonical_mode,
    )
    eff_bags_index = external_bags_index
    if eff_bags_index is None and pinned_m6_idx.is_file():
        eff_bags_index = pinned_m6_idx
    if strict_canonical_mode and eff_bags_index is not None:
        if Path(eff_bags_index).resolve() != pinned_m6_idx:
            raise ValueError(
                f"Canonical M7 requires exact M6 primary bags index '{pinned_m6_idx}', got '{eff_bags_index}'."
            )

    ext_bags_map: Mapping[str, Sequence[BagExpressionInput]]
    ext_evals_map: Mapping[str, BagSubpopEvaluation]
    if external_bags_by_lineage is not None and external_subpop_evals is not None:
        ext_bags_map, ext_evals_map, m0_used = _filter_primary_ext_e1_bags(
            external_bags_by_lineage,
            repo_root=root,
            subpop_evals=external_subpop_evals,
            mask_modes_by_bag_key=external_bag_mask_modes,
            require_mask_mode_provenance=True,
            nonmet_315534_donors=nonmet_315534_donors,
            allow_caller_nonmet_override=bool(allow_non_canonical_test_overrides and not is_canonical_out),
            stage=STAGE_NAME,
        )
        if m0_used is not None:
            lr_dag_inputs.add(m0_used)
    elif eff_bags_index is not None:
        resolved_eff_idx = Path(eff_bags_index).resolve()
        use_pinned_sha = bool(strict_canonical_mode or resolved_eff_idx == pinned_m6_idx)
        raw_ext_bags, raw_evals_map, mask_modes_map, bag_inputs = _load_exported_external_bags(
            root,
            resolved_eff_idx,
            gate_axis_genes=gate_axis,
            subpop_cfg=subpop_cfg,
            stage=STAGE_NAME,
            allowed_index_parent=pinned_m6_idx.parent if strict_canonical_mode else root,
            expected_index_sha256=pinned_m6_idx_sha if use_pinned_sha else None,
            require_index_sha256_pin=strict_canonical_mode,
        )
        ext_bags_map, ext_evals_map, m0_used = _filter_primary_ext_e1_bags(
            raw_ext_bags,
            repo_root=root,
            subpop_evals=raw_evals_map,
            mask_modes_by_bag_key=mask_modes_map,
            require_mask_mode_provenance=True,
            nonmet_315534_donors=nonmet_315534_donors,
            allow_caller_nonmet_override=bool(allow_non_canonical_test_overrides and not is_canonical_out),
            stage=STAGE_NAME,
        )
        lr_dag_inputs.update(bag_inputs)
        if strict_canonical_mode or resolved_eff_idx == pinned_m6_idx:
            lr_dag_inputs.update(pinned_m6_inputs)
        if m0_used is not None:
            lr_dag_inputs.add(m0_used)
    else:
        if is_canonical_out and len(frozen_lr_axes) > 0:
            raise ValueError(
                "Canonical M7 with non-empty frozen_lr_family requires M6 primary external bags index "
                f"('{CANONICAL_M6_PRIMARY_BAGS_INDEX_REL}')."
            )
        if not allow_non_canonical_test_overrides and len(frozen_lr_axes) > 0:
            raise ValueError(
                f"M7 with non-empty frozen_lr_family requires '{CANONICAL_M6_PRIMARY_BAGS_INDEX_REL}' "
                "or --external-bags-index."
            )
        ext_bags_map = {lin: [] for lin in CANONICAL_LINEAGES}
        ext_evals_map = {}

    lr_bundle = evaluate_frozen_lr_family(
        frozen_axes=frozen_lr_axes,
        bags_by_lineage=ext_bags_map,
        subpop_evals_by_bag_key=ext_evals_map,
        hk200_genes=hk200_genes,
        cohort_scope="EXT_E1_POOLED",
        gate_axis_genes=gate_axis,
        emit_exploratory_single_lib_fallback=bool(emit_exploratory_lr_fallback),
    )

    # 6. Module 3: GSE335552 Xenium H5 + cells.parquet.gz Spatial Colocalization
    slide_specs: List[Dict[str, Any]]
    if xenium_slide_specs is not None:
        slide_specs = [dict(s) for s in xenium_slide_specs]
    else:
        xen_root = (xenium_dir or canonical_xenium_dir).resolve()
        slide_specs = _discover_gse335552_slide_files(xen_root, repo_root=root, stage=STAGE_NAME)

    slides: List[XeniumSlideData] = []
    for sp_spec in slide_specs:
        h5_in = _resolve_contained_path(sp_spec["h5_path"], repo_root=root, allowed_parent=root, label="h5_path")
        pq_in = _resolve_contained_path(
            sp_spec["cells_parquet_path"], repo_root=root, allowed_parent=root, label="cells_parquet_path"
        )
        sl = load_aligned_xenium_slide(
            slide_id=str(sp_spec["slide_id"]),
            h5_path=h5_in,
            cells_parquet_path=pq_in,
            donor_id=str(sp_spec.get("donor_id", "")),
            tissue_type=str(sp_spec.get("tissue_type", "LM")),
            stage=STAGE_NAME,
            repo_root=root,
        )
        slides.append(sl)
        spatial_dag_inputs.add(Path(sl.h5_path).resolve())
        spatial_dag_inputs.add(Path(sl.parquet_path).resolve())

    panel_contract_audit: Dict[str, Any] = {}
    if verify_canonical_gse335552_panel:
        panel_contract_audit = verify_gse335552_panel_contract(slides)
    else:
        shared_set: Optional[set[str]] = None
        for sl in slides:
            gset = set(sl.measured_genes)
            shared_set = gset if shared_set is None else (shared_set & gset)
        panel_contract_audit = {
            "per_slide_gene_counts": {sl.slide_id: sl.n_genes for sl in slides},
            "shared_panel_intersection_count": len(shared_set or ()),
        }

    disjoint_results: List[XeniumSpatialAxisResult] = []
    homotypic_rings: List[XeniumHomotypicRingSummary] = []
    roi_audits: Dict[str, Dict[str, Any]] = {}

    def run_spatial_slide(sl, executor=None):
        slide_disjoint: List[XeniumSpatialAxisResult] = []
        slide_rings: List[XeniumHomotypicRingSummary] = []
        roi = partition_xenium_measured_rois(sl)
        roi_audit = {
            **roi.to_metadata_dict(),
            "n_cells_total": sl.n_cells,
            "n_cells_qc_pass": int(np.sum(sl.qc_pass_mask)),
            "n_genes": sl.n_genes,
            "was_reordered_to_align": sl.was_reordered_to_align,
        }
        x_norm = compute_slide_log1p_cp10k(sl)
        subpop_masks = gate_xenium_subpopulations_kleene(
            sl,
            lineage_gate_cfg=lineage_cfg,
            subpop_cfg=subpop_cfg,
            norm_matrix=x_norm,
        )

        for ax in frozen_lr_axes:
            s_sub = str(ax["sender_subpop"])
            r_sub = str(ax["receiver_subpop"])
            s_st, s_mask = subpop_masks.get(s_sub, ("SUBPOP_UNMEASURABLE", np.zeros(sl.n_cells, dtype=bool)))
            r_st, r_mask = subpop_masks.get(r_sub, ("SUBPOP_UNMEASURABLE", np.zeros(sl.n_cells, dtype=bool)))
            if s_st != "SUBPOP_MEASURABLE" or r_st != "SUBPOP_MEASURABLE":
                sp_unm, ring_unm = make_unestimable_spatial_axis_result(
                    slide=sl,
                    axis_id=str(ax["axis_id"]),
                    sender_subpop=s_sub,
                    receiver_subpop=r_sub,
                    ligand_genes=ax["ligand_genes"],
                    receptor_genes=ax["receptor_genes"],
                    status="SLIDE_SPATIAL_SUBPOP_UNMEASURABLE",
                    roi_partition=roi,
                )
                if ring_unm is not None:
                    slide_rings.append(ring_unm)
                else:
                    slide_disjoint.append(sp_unm)
                continue

            sp_res, ring_res = run_xenium_spatial_axis_test(
                slide=sl,
                axis_id=str(ax["axis_id"]),
                sender_subpop=s_sub,
                receiver_subpop=r_sub,
                ligand_genes=ax["ligand_genes"],
                receptor_genes=ax["receptor_genes"],
                sender_mask=s_mask,
                receiver_mask=r_mask,
                roi_partition=roi,
                norm_matrix=x_norm,
                n_perm=int(n_perm_spatial),
                executor=executor,
            )
            if ring_res is not None:
                slide_rings.append(ring_res)
            else:
                slide_disjoint.append(sp_res)
        return slide_disjoint, slide_rings, roi_audit

    if n_workers > 1 and slides:
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            with ThreadPoolExecutor(max_workers=min(n_workers, len(slides))) as coordinators:
                slide_outputs = list(coordinators.map(lambda sl: run_spatial_slide(sl, pool), slides))
    else:
        slide_outputs = [run_spatial_slide(sl) for sl in slides]
    for sl, (slide_disjoint, slide_rings, roi_audit) in zip(slides, slide_outputs, strict=True):
        disjoint_results.extend(slide_disjoint)
        homotypic_rings.extend(slide_rings)
        roi_audits[sl.slide_id] = roi_audit

    disjoint_results = apply_across_slide_bh_to_spatial_results(disjoint_results)
    disjoint_df = pd.DataFrame(
        [r.to_dict() for r in disjoint_results],
        columns=list(XENIUM_DISJOINT_TABLE_COLUMNS),
    )
    homotypic_df = pd.DataFrame(
        [r.to_dict() for r in homotypic_rings],
        columns=list(XENIUM_HOMOTYPIC_RING_COLUMNS),
    )

    spatial_roi_audit = {
        "schema_version": "2.7.0",
        "proxy_mask_name": CELL_OCCUPANCY_PROXY_MASK_NAME,
        "proxy_mask_disclaimer": PROXY_MASK_SCOPE_DISCLAIMER,
        "panel_contract_audit": panel_contract_audit,
        "slides": roi_audits,
    }
    n_disjoint_slide_axis_tests = int(sum(1 for r in disjoint_results if r.tile_permutation_executed))
    n_disjoint_unique_axes = int(len({r.axis_id for r in disjoint_results if r.tile_permutation_executed}))
    spatial_summary = {
        "schema_version": "2.7.0",
        "proxy_mask_name": CELL_OCCUPANCY_PROXY_MASK_NAME,
        "proxy_mask_disclaimer": PROXY_MASK_SCOPE_DISCLAIMER,
        "n_slides_loaded": len(slides),
        "n_frozen_axes_evaluated": len(frozen_lr_axes),
        "n_disjoint_rows": len(disjoint_results),
        "n_disjoint_slide_axis_tests": n_disjoint_slide_axis_tests,
        "n_disjoint_unique_axes_tested": n_disjoint_unique_axes,
        "n_disjoint_significant_fdr05": int(
            sum(
                1
                for r in disjoint_results
                if r.tile_permutation_executed and math.isfinite(r.fdr_bh) and r.fdr_bh < 0.05
            )
        ),
        "n_homotypic_ring_rows": len(homotypic_rings),
        "n_perm_spatial": int(n_perm_spatial),
        "roi_partitions": roi_audits,
    }

    # 7. Module 4: Falsifiable Wet-Lab Validation Protocols
    anchor_shas = {
        "artifacts/m5/FREEZE_LOCK.json": _sha256_guarded(lock_p, stage=STAGE_NAME, repo_root=root),
        "artifacts/m5/nominated_candidates.json": _sha256_guarded(cand_p, stage=STAGE_NAME, repo_root=root),
    }
    if m6_adj_p.is_file():
        anchor_shas["artifacts/m6/m6_candidate_evidence_adjudication.json"] = _sha256_guarded(
            m6_adj_p, stage=STAGE_NAME, repo_root=root
        )
    wetlab_bundle = generate_wetlab_falsification_protocols(
        nominated_candidates=candidates,
        m6_adjudications=m6_adjudications,
        pathway_gsea_df=gsea_df,
        liana_main_df=lr_bundle.main_family_df,
        xenium_spatial_df=disjoint_df,
        source_artifact_sha256=anchor_shas,
    )

    # 8. Persist ALL M7 outputs strictly through firewall
    pw_ora_p = _write_csv_guarded(resolved_out_dir / "m7_pathway_ora_results.csv", ora_df, stage=STAGE_NAME, repo_root=root)
    pw_gsea_p = _write_csv_guarded(resolved_out_dir / "m7_pathway_gsea_results.csv", gsea_df, stage=STAGE_NAME, repo_root=root)
    pw_sum_p = _write_json_guarded(resolved_out_dir / "m7_pathway_enrichment_summary.json", pw_summary, stage=STAGE_NAME, repo_root=root)

    lr_main_p = _write_csv_guarded(resolved_out_dir / "m7_liana_frozen_family_results.csv", lr_bundle.main_family_df, stage=STAGE_NAME, repo_root=root)
    lr_les_p = _write_csv_guarded(resolved_out_dir / "m7_liana_lesion_scores.csv", lr_bundle.lesion_scores_df, stage=STAGE_NAME, repo_root=root)
    lr_exp_p = _write_csv_guarded(resolved_out_dir / "exploratory_lr_single_lib_fallback.csv", lr_bundle.exploratory_fallback_df, stage=STAGE_NAME, repo_root=root)
    lr_sum_p = _write_json_guarded(resolved_out_dir / "m7_liana_frozen_family_summary.json", lr_bundle.summary, stage=STAGE_NAME, repo_root=root)

    sp_disj_p = _write_csv_guarded(resolved_out_dir / "m7_xenium_spatial_disjoint_results.csv", disjoint_df, stage=STAGE_NAME, repo_root=root)
    sp_ring_p = _write_csv_guarded(resolved_out_dir / "homotypic_or_nested_descriptive_ring_summary.csv", homotypic_df, stage=STAGE_NAME, repo_root=root)
    sp_roi_p = _write_json_guarded(resolved_out_dir / "m7_xenium_roi_and_panel_audit.json", spatial_roi_audit, stage=STAGE_NAME, repo_root=root)
    sp_sum_p = _write_json_guarded(resolved_out_dir / "m7_xenium_spatial_summary.json", spatial_summary, stage=STAGE_NAME, repo_root=root)

    wl_json_p, wl_md_p = save_wetlab_falsification_protocols(
        wetlab_bundle,
        json_path=resolved_out_dir / "wetlab_falsification_protocols.json",
        md_path=resolved_out_dir / "wetlab_falsification_protocols.md",
        stage=STAGE_NAME,
        repo_root=root,
    )

    m7_summary = _clean_json(
        {
            "schema_version": "2.7.0",
            "stage": STAGE_NAME,
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "sandbox_info": sb_info,
            "freeze_lock_stage": freeze_lock["stage"],
            "n_candidates": len(candidates),
            "n_frozen_lr_axes": len(frozen_lr_axes),
            "pathway_summary": pw_summary,
            "liana_summary": lr_bundle.summary,
            "spatial_summary": spatial_summary,
            "wetlab_status": wetlab_bundle["status"],
            "n_wetlab_protocols": wetlab_bundle["n_protocols_generated"],
            "total_wall_seconds": round(time.perf_counter() - t_start, 2),
            "peak_cpu_rss_mib": _peak_cpu_rss_mib(),
        }
    )
    m7_sum_p = _write_json_guarded(resolved_out_dir / "m7_summary_report.json", m7_summary, stage=STAGE_NAME, repo_root=root)

    # 9. Register ALL M7 outputs in ProvenanceDAG with exact per-module input sets (zero cross-module pollution!)
    if register_provenance:
        dag = ProvenanceDAG(root)
        pw_in_list = _assert_inputs_inside_repo_root(pw_dag_inputs, repo_root=root)
        lr_in_list = _assert_inputs_inside_repo_root(lr_dag_inputs, repo_root=root)
        sp_in_list = _assert_inputs_inside_repo_root(spatial_dag_inputs, repo_root=root)
        wl_in_list = _assert_inputs_inside_repo_root(
            [*wetlab_dag_inputs, pw_gsea_p, lr_main_p, sp_disj_p],
            repo_root=root,
        )
        sum_in_list = _assert_inputs_inside_repo_root(
            [lock_p, pw_sum_p, lr_sum_p, sp_sum_p, wl_json_p],
            repo_root=root,
        )

        for out_f in (pw_ora_p, pw_gsea_p, pw_sum_p):
            dag.record_artifact(out_f, stage=STAGE_NAME, producer=PRODUCER_NAME, inputs=pw_in_list)
        for out_f in (lr_main_p, lr_les_p, lr_exp_p, lr_sum_p):
            dag.record_artifact(out_f, stage=STAGE_NAME, producer=PRODUCER_NAME, inputs=lr_in_list)
        for out_f in (sp_disj_p, sp_ring_p, sp_roi_p, sp_sum_p):
            dag.record_artifact(out_f, stage=STAGE_NAME, producer=PRODUCER_NAME, inputs=sp_in_list)
        for out_f in (wl_json_p, wl_md_p):
            dag.record_artifact(out_f, stage=STAGE_NAME, producer=PRODUCER_NAME, inputs=wl_in_list)
        dag.record_artifact(m7_sum_p, stage=STAGE_NAME, producer=PRODUCER_NAME, inputs=sum_in_list)
        dag.save()

    return m7_summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run M7 pathway enrichment, strict-denom LIANA+, Xenium spatial & wet-lab protocols.")
    p.add_argument("--repo-root", default=str(_REPO_ROOT_PATH))
    p.add_argument("--external-bags-index", default=None, help="Optional exported M6 external bags index parquet for LIANA+.")
    p.add_argument("--nonmet-315534-donors", default="", help="Comma-separated GSE315534 non-metastatic CRC PT donor_uids.")
    p.add_argument("--xenium-dir", default=None, help="Directory containing GSE335552 Xenium H5 + cells.parquet.gz files.")
    p.add_argument("--output-dir", default=None)
    p.add_argument("--n-perm-gsea", type=int, default=DEFAULT_GSEA_PERMUTATIONS)
    p.add_argument("--n-perm-spatial", type=int, default=SPATIAL_PERM_DEFAULT_REPS)
    p.add_argument("--n-workers", type=int, default=1)
    p.add_argument("--no-register-provenance", action="store_true")
    p.add_argument("--allow-non-canonical-test-overrides", action="store_true")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    root = Path(args.repo_root).resolve()
    assert_stage_sandbox_active(STAGE_NAME, repo_root=root)
    validate_freeze_lock(root)

    nonmet_list = [s.strip() for s in str(args.nonmet_315534_donors).split(",") if s.strip()]
    summary = run_m7_mechanism_and_spatial(
        root,
        external_bags_index=Path(args.external_bags_index).resolve() if args.external_bags_index else None,
        nonmet_315534_donors=nonmet_list,
        xenium_dir=Path(args.xenium_dir).resolve() if args.xenium_dir else None,
        n_perm_gsea=int(args.n_perm_gsea),
        n_perm_spatial=int(args.n_perm_spatial),
        n_workers=args.n_workers,
        register_provenance=not bool(args.no_register_provenance),
        output_dir=Path(args.output_dir).resolve() if args.output_dir else None,
        allow_non_canonical_test_overrides=bool(args.allow_non_canonical_test_overrides),
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

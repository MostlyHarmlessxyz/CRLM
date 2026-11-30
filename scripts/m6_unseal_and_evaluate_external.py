#!/usr/bin/env python3
"""M6 Pipeline: Conditional External Unsealing, Preparation, Evaluation, Dual-Branch Waterfall, C1-C3 & Evidence Tree.

Implements V2.7 Master Specification §0.2, §0.3, §2.1, §2.2 & Part 05 §3:
- ZERO eager module-level file reads; calls `assert_stage_sandbox_active("M6")`, `validate_freeze_lock()`,
  AND `verify_m6_unsealing_bound_inputs()` BEFORE opening ANY config, frozen model, or external cohort file!
- Strictly EXCLUDES `GSE335552` Xenium spatial cohort (sealed until M7!) across ALL bag, metadata, and
  prediction shard inputs.
- Routes EVERY file read and write strictly through `crlm_v2.infra.firewall.{guarded_open, validate_path_access}`,
  validating all write destinations BEFORE `mkdir()`.
- Provides BOTH `prepare` (raw external cohort ingestion -> stage-isolated `artifacts/m6_unsealed_staging/`
  index + verified Colab worker payload manifest & tar archive) AND `evaluate` (full M6 evaluation suite).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import multiprocessing
import os
import re
import resource
import sys
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

_REPO_ROOT_PATH = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT_PATH) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT_PATH))

import numpy as np
import pandas as pd
import psutil
import scipy.sparse as sp
import yaml
from threadpoolctl import threadpool_limits

from crlm_v2.biology.subpop_spec import (
    BagSubpopEvaluation,
    CANONICAL_LINEAGES,
    evaluate_bag_subpopulations,
    load_frozen_subpop_gates_config,
)
from crlm_v2.cli.predict_cli import load_predictor_bundle
from crlm_v2.encoders.fold_pca import BagExpressionInput
from crlm_v2.evaluation.branched_waterfall import (
    BranchedWaterfallResult,
    build_branched_waterfall_from_lesions,
    waterfall_results_to_dataframe,
)
from crlm_v2.evaluation.confirmatory_scorer import (
    PANEL_MODE_PRIMARY_HK200,
    PANEL_MODE_SENSITIVITY_HK400,
    build_external_subpop_decomposition_table,
    build_patient_level_state_prop_contrasts_table,
    score_frozen_candidate_on_external_bags,
)
from crlm_v2.evaluation.evidence_tree import (
    adjudicate_candidate_family,
    adjudications_to_dataframe,
)
from crlm_v2.evaluation.method_comparisons import (
    C2_COMPARISON_COLUMNS,
    EMTAB_REQUIRED_ORGANS,
    TASK_B_COMMON_COLUMNS,
    compare_c1_c3_delta_auroc,
    compare_c2_normal_fp_dual_working_points,
    compare_task_b_common_lesions,
)
from crlm_v2.evaluation.metrics_eight_dims import (
    MACRO_EXTRA_SIMULTANEOUS_KEYS,
    WEIGHTED_BOOT_METRIC_KEYS,
    build_efficiency_ledger,
    collapse_predictions_to_lesion_level,
    compute_eight_dim_metrics,
    compute_macro_average_3lineages,
    plot_reliability_calibration_curves,
)
from crlm_v2.freeze.freeze_lock_builder import verify_m6_unsealing_bound_inputs
from crlm_v2.freeze.lr_family_nominator import (
    is_lr_measurement_valid_bag,
    resolve_lineage_for_subpop,
    score_library_lr_axis_pair,
)
from crlm_v2.infra.determinism import configure_deterministic_fp32
from crlm_v2.infra.firewall import (
    M6_ALLOWED_EXTERNAL_COHORTS,
    M7_ONLY_EXTERNAL_COHORTS,
    guarded_open,
    validate_freeze_lock,
    validate_path_access,
)
from crlm_v2.infra.provenance import ProvenanceDAG
from crlm_v2.infra.sandbox_runner import assert_stage_sandbox_active
from crlm_v2.io.hgnc_aligner import AlignedLibraryData, HGNCAligner, align_library_to_hgnc
from crlm_v2.io.library_mask import (
    MASK_MODE_CONSERVATIVE_NONZERO,
    MASK_MODE_EXPLORATORY_HEADER,
    MASK_MODE_RAW_FEATURES,
    compute_exploratory_header_mask,
    compute_library_mask,
)
from crlm_v2.io.readers import (
    RawLibraryData,
    read_10x_h5_library,
    read_10x_mtx_library,
    read_h5ad_backed_libraries,
    read_pooled_delimited_libraries,
)
from crlm_v2.qc.library_qc import LibraryQCConfig, run_library_qc
from crlm_v2.qc.lineage_gate_m2 import (
    load_frozen_lineage_gate_config,
    load_gate_axis_genes,
    run_m2_lineage_gate,
)


STAGE_NAME = "M6"
PRODUCER_NAME = "scripts/m6_unseal_and_evaluate_external.py"
DEFAULT_CANONICAL_BOOT = 10000
FORBIDDEN_EXPORT_PREFIXES: Tuple[str, ...] = (
    "artifacts/m0",
    "artifacts/m1",
    "artifacts/m2",
    "artifacts/m3",
    "artifacts/m4",
    "artifacts/m5",
    "artifacts/v2_cache",
    "data/raw",
)
GSE203608_ALLOWED_SAMPLE_TYPES = frozenset({"Colon", "Tumor", "Liver", "LiverMet"})
GSE203608_REQUIRED_VERSION = "v1_126014_rows"
GSE203608_V1_CELLS = 126_014
GSE203608_V1_IN_VIVO_CELLS = 59_661
TISSUE_TO_225857_IMMUNE_ORGAN: Dict[str, str] = {
    "PT": "CCL",
    "LM": "LCL",
    "NC": "CNL",
    "NL": "LNL",
}

EXPORTED_BAGS_INDEX_COLUMNS: Tuple[str, ...] = (
    "bag_key",
    "cohort_id",
    "donor_uid",
    "tissue_type",
    "organ_code",
    "stimulation_condition",
    "mask_mode",
    "annotation_version",
    "sample_type",
    "is_mss_pair",
    "treatment_group",
    "lesion_uid",
    "library_uid",
    "lineage",
    "is_eligible",
    "bag_status",
    "mask_sha256",
    "meta_rel_path",
    "matrix_rel_path",
)

EXTERNAL_PREDICTIONS_COLUMNS: Tuple[str, ...] = (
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
    "is_mss_pair",
    "treatment_group",
    "is_traceable_unique",
    "is_nonmet_315534_pt",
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

EIGHT_DIM_TABLE_COLUMNS: Tuple[str, ...] = (
    "cohort_id",
    "lineage",
    "model_name",
    "representation",
    "n_bags_m2_total",
    "n_bags_eligible",
    "n_bags_predicted",
    "coverage_end_to_end",
    "coverage_given_eligible",
    "weighted_auroc",
    "weighted_ap",
    "weighted_pos_rate",
    "task_b_n_pair",
    "task_b_wins",
    "task_b_ties",
    "task_b_losses",
    "task_b_m_nontie",
    "task_b_half_win_concordance",
    "task_b_nontie_concordance",
    "task_b_nontie_cp_ci_lo",
    "task_b_nontie_cp_ci_hi",
    "task_b_nontie_cp_1s_ub",
    "pair_mean_D_T",
    "weighted_sens_at_0",
    "weighted_spec_at_0",
    "weighted_bal_acc_at_0",
    "weighted_f1_at_0",
    "weighted_mcc_at_0",
    "weighted_sens_at_sens75",
    "weighted_spec_at_sens75",
    "weighted_bal_acc_at_sens75",
    "weighted_f1_at_sens75",
    "weighted_mcc_at_sens75",
    "weighted_brier",
    "weighted_ece",
    "cal_slope",
    "cal_intercept",
    "n_norm_lesions",
    "n_norm_donor_organs",
    "n_norm_donors",
    "norm_lesion_pos_rate_at_0",
    "norm_lesion_pos_rate_at_sens75",
    "norm_donor_organ_pos_cnt_at_0",
    "norm_donor_organ_pos_rate_at_0",
    "norm_donor_organ_pos_rate_at_0_ci_lo",
    "norm_donor_organ_pos_rate_at_0_ci_hi",
    "norm_donor_organ_pos_cnt_at_sens75",
    "norm_donor_organ_pos_rate_at_sens75",
    "norm_donor_organ_pos_rate_at_sens75_ci_lo",
    "norm_donor_organ_pos_rate_at_sens75_ci_hi",
    "norm_donor_any_pos_cnt_at_0",
    "norm_donor_any_pos_rate_at_0",
    "norm_donor_any_pos_rate_at_0_cp_lo",
    "norm_donor_any_pos_rate_at_0_cp_hi",
    "norm_donor_any_pos_rate_at_0_cp_1s_ub",
    "norm_donor_any_pos_cnt_at_sens75",
    "norm_donor_any_pos_rate_at_sens75",
    "norm_donor_any_pos_rate_at_sens75_cp_lo",
    "norm_donor_any_pos_rate_at_sens75_cp_hi",
    "norm_donor_any_pos_rate_at_sens75_cp_1s_ub",
    "norm_auroc",
    "n_quartet",
    "quartet_signed_bg_ratio",
    "quartet_abs_bg_ratio",
    "train_seconds",
    "inference_ms_per_sample",
    "trainable_params",
    "peak_cpu_rss_mb",
    "peak_accel_vram_mb",
    *(f"{k}_{b}" for k in WEIGHTED_BOOT_METRIC_KEYS for b in ("ci_lo", "ci_hi")),
    "protocol",
)

MACRO_TABLE_COLUMNS: Tuple[str, ...] = (
    "protocol",
    "cohort_id",
    "model_name",
    "representation",
    "lineage",
    "n_lineages_included",
    "macro_estimable_all_3_lineages",
    "weighted_auroc",
    "weighted_ap",
    "weighted_pos_rate",
    "task_b_half_win_concordance",
    "task_b_nontie_concordance",
    "pair_mean_D_T",
    "weighted_sens_at_0",
    "weighted_spec_at_0",
    "weighted_bal_acc_at_0",
    "weighted_f1_at_0",
    "weighted_mcc_at_0",
    "weighted_sens_at_sens75",
    "weighted_spec_at_sens75",
    "weighted_bal_acc_at_sens75",
    "weighted_f1_at_sens75",
    "weighted_mcc_at_sens75",
    "weighted_brier",
    "weighted_ece",
    "cal_slope",
    "cal_intercept",
    "norm_lesion_pos_rate_at_0",
    "norm_donor_organ_pos_rate_at_0",
    "norm_donor_any_pos_rate_at_0",
    "norm_lesion_pos_rate_at_sens75",
    "norm_donor_organ_pos_rate_at_sens75",
    "norm_donor_any_pos_rate_at_sens75",
    "norm_auroc",
    "quartet_signed_bg_ratio",
    "quartet_abs_bg_ratio",
    "coverage_end_to_end",
    "coverage_given_eligible",
    "inference_ms_per_sample",
    "pooled_bags_predicted",
    "pooled_bags_m2_total",
    "pooled_bags_eligible",
    *(f"{k}_{b}" for k in (*WEIGHTED_BOOT_METRIC_KEYS, *MACRO_EXTRA_SIMULTANEOUS_KEYS) for b in ("ci_lo", "ci_hi")),
    "task_b_nontie_cp_1s_ub",
    "norm_donor_any_pos_rate_at_0_cp_1s_ub",
    "norm_donor_any_pos_rate_at_sens75_cp_1s_ub",
)

GSE203608_SENS_COLUMNS: Tuple[str, ...] = (*EIGHT_DIM_TABLE_COLUMNS, "donor49_sensitivity")

NONMET_315534_COLUMNS: Tuple[str, ...] = (
    "protocol",
    "cohort_id",
    "lineage",
    "model_name",
    "representation",
    "n_nonmet_pt_bags",
    "n_nonmet_pt_donors",
    "fp_rate_at_0",
    "fp_rate_at_sens75",
    "mean_s_bar",
)

UNION_HEADER_SENS_COLUMNS: Tuple[str, ...] = (
    "candidate_id",
    "program_id",
    "lineage",
    "subpop_enum",
    "mask_policy",
    "eligible_for_level1",
    "n_pairs_225857",
    "n_quartets_225857",
    "mean_dt_225857",
)

GSE225857_CODE_DESC_COLUMNS: Tuple[str, ...] = (
    "sample_code",
    "classification",
    "clinical_patient_id",
    "included_in_primary",
    "n_bags_observed",
    "tissues_observed",
)

GSE298084_EXPLORATORY_COLUMNS: Tuple[str, ...] = (
    "protocol",
    "cohort_id",
    "lineage",
    "model_name",
    "representation",
    "n_peritumoral_bags",
    "n_evaluable_pairs",
    "wins_liver_gt_colon",
    "ties",
    "losses_liver_lt_colon",
    "mean_liver_minus_colon_s_bar",
    "role",
)


def _peak_cpu_rss_mib() -> float:
    ru_max = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    cur_rss = float(psutil.Process(os.getpid()).memory_info().rss) / (1024.0 * 1024.0)
    return round(max(ru_max, cur_rss), 2)


def _sha256_guarded(path: Path, *, repo_root: Path, stage: str = STAGE_NAME) -> str:
    h = hashlib.sha256()
    with guarded_open(path, "rb", stage=stage, repo_root=repo_root.resolve(), compute_sha256=False) as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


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


def _resolve_contained_rel_path(
    rel_str: str,
    *,
    repo_root: Path,
    allowed_parent: Optional[Path] = None,
    label: str = "manifest_path",
) -> Path:
    """Require a relative non-escaping path strictly inside `repo_root` (and `allowed_parent`), blocking GSE335552!"""
    s = str(rel_str).strip()
    if not s:
        raise ValueError(f"Empty {label} in M6 manifest!")
    rel_p = Path(s)
    if rel_p.is_absolute() or ".." in rel_p.parts:
        raise ValueError(f"Escaping or absolute {label}={s!r} blocked!")
    for m7_cohort in M7_ONLY_EXTERNAL_COHORTS:
        if m7_cohort in rel_p.parts:
            raise RuntimeError(f"ANTI-LEAKAGE BLOCK: M7-only cohort '{m7_cohort}' in {label}={s!r}!")
    root = repo_root.resolve()
    resolved = (root / rel_p).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"{label}={resolved} escapes repo_root={root}!")
    if allowed_parent is not None and not resolved.is_relative_to(allowed_parent.resolve()):
        raise ValueError(f"{label}={resolved} escapes required parent {allowed_parent.resolve()}!")
    return resolved


def _parse_m0_external_governance(m0_gate: Mapping[str, Any]) -> Dict[str, Any]:
    """Extract fail-closed GSE225857 patient+sampling-event maps, clinical vs verified waterfall, & GSE315534 rosters."""
    id_audit = m0_gate.get("gse225857_identity_audit", {})
    summary_225 = id_audit.get("summary", {})
    classifications = id_audit.get("code_classifications", {})

    # Fail-CLOSED positive maps: alias -> canonical_donor_uid, verified (donor, tissue) pairs, & verified cartridges (`P0-05`)
    alias_to_canonical_225: Dict[str, str] = {}
    untraceable_aliases_225: Dict[str, str] = {}
    verified_donor_tissues_225: set[Tuple[str, str]] = set()
    verified_batches_225: Dict[str, FrozenSet[str]] = {}
    code_records_225: List[Dict[str, Any]] = []

    step1_clin_donors_225 = 0
    step1_clin_pairs_225 = 0
    step1_clin_quartets_225 = 0
    step1_clin_dt_225 = 0

    step2_ver_donors_225 = 0
    step2_ver_pairs_225 = 0
    step2_ver_quartets_225 = 0
    step2_ver_dt_225 = 0

    immune_4_organs = {"CCL", "LCL", "CNL", "LNL"}

    for code, entry in sorted(classifications.items()):
        cls = str(entry.get("classification", ""))
        cid_raw = entry.get("clinical_patient_id")
        cid = str(cid_raw).strip() if cid_raw is not None else ""
        organs = entry.get("geo_immune_organs", {})
        ccl_pos = int(organs.get("CCL", 0)) > 0
        lcl_pos = int(organs.get("LCL", 0)) > 0
        cnl_pos = int(organs.get("CNL", 0)) > 0
        lnl_pos = int(organs.get("LNL", 0)) > 0
        n_4t_present = sum(1 for k in immune_4_organs if int(organs.get(k, 0)) > 0)

        # Step 1 (`P1-06`): derive pairs & quartets directly from clinical sampling records BEFORE traceability verification!
        clin_has_pair = bool(entry.get("has_pt_lm_immune_organs", ccl_pos and lcl_pos))
        clin_has_q = bool(entry.get("has_four_tissue_immune_organs", ccl_pos and lcl_pos and cnl_pos and lnl_pos))
        in_clin_table = bool(entry.get("verification_checks", {}).get("clinical_table_s2_s4_present", bool(cid)))
        if in_clin_table:
            step1_clin_donors_225 += 1
            step1_clin_dt_225 += n_4t_present
            if clin_has_pair:
                step1_clin_pairs_225 += 1
            if clin_has_q:
                step1_clin_quartets_225 += 1

        # Step 2: apply TRACEABLE_UNIQUE verification & positive per-tissue sampling-event eligibility (`P0-05`)
        ver_has_pair = bool(entry.get("eligible_pt_lm_pair", clin_has_pair))
        ver_has_q = bool(entry.get("eligible_four_tissue_quartet", clin_has_q))
        if cls == "TRACEABLE_UNIQUE" and cid:
            canon_uid = f"GSE225857::{cid}"
            for alias in (str(code), f"GSE225857::{code}", cid, canon_uid):
                alias_to_canonical_225[alias] = canon_uid
            for tis_name, org_key in TISSUE_TO_225857_IMMUNE_ORGAN.items():
                if int(organs.get(org_key, 0)) > 0:
                    verified_donor_tissues_225.add((canon_uid, tis_name))
            batches_raw = entry.get("geo_immune_batches", [])
            if isinstance(batches_raw, list) and batches_raw:
                verified_batches_225[canon_uid] = frozenset(str(b) for b in batches_raw)

            step2_ver_donors_225 += 1
            step2_ver_dt_225 += n_4t_present
            if ver_has_pair:
                step2_ver_pairs_225 += 1
            if ver_has_q:
                step2_ver_quartets_225 += 1
            code_records_225.append(
                {
                    "sample_code": str(code),
                    "classification": cls,
                    "clinical_patient_id": cid,
                    "canonical_donor_uid": canon_uid,
                    "included_in_primary": True,
                }
            )
        else:
            canon_untr = f"GSE225857::{code}"
            for alias in (str(code), canon_untr):
                untraceable_aliases_225[alias] = canon_untr
            code_records_225.append(
                {
                    "sample_code": str(code),
                    "classification": cls or "UNTRACEABLE_CODE_ONLY",
                    "clinical_patient_id": cid,
                    "canonical_donor_uid": canon_untr,
                    "included_in_primary": False,
                }
            )

    if "total_clinical_patients_in_table_s2_s4" in summary_225 and step1_clin_donors_225 == 0:
        step1_clin_donors_225 = int(summary_225["total_clinical_patients_in_table_s2_s4"])

    # GSE315534 positive CRLM (P1..P3) vs Non-Metastatic CRC (P4..P6) + verified per-patient tissues from M0 (`P0-05`)!
    avail_315 = m0_gate.get("public_download_availability", {}).get("GSE315534", {})
    crlm_315_raw = [str(x) for x in avail_315.get("crlm_patients", ["P1", "P2", "P3"])]
    nonmet_315_raw = [str(x) for x in avail_315.get("non_metastatic_crc_patients", ["P4", "P5", "P6"])]
    patients_315 = avail_315.get("patients", {})

    def _patient_tissues_315(pid: str, default_set: Tuple[str, ...]) -> set[str]:
        p_entry = patients_315.get(pid)
        if isinstance(p_entry, Mapping) and isinstance(p_entry.get("tissues"), Mapping):
            return {
                str(t_k)
                for t_k, t_v in p_entry["tissues"].items()
                if (bool(len(t_v) > 0) if isinstance(t_v, Mapping) else bool(t_v))
            }
        return set(default_set)

    alias_to_canonical_315: Dict[str, str] = {}
    crlm_315_canon: set[str] = set()
    nonmet_315_canon: set[str] = set()
    verified_donor_tissues_315: set[Tuple[str, str]] = set()
    for p in crlm_315_raw:
        cu = f"GSE315534::{p}"
        alias_to_canonical_315[p] = cu
        alias_to_canonical_315[cu] = cu
        crlm_315_canon.add(cu)
        for tis_315 in _patient_tissues_315(p, ("PT", "LM", "NC")):
            verified_donor_tissues_315.add((cu, tis_315))
    for p in nonmet_315_raw:
        cu = f"GSE315534::{p}"
        alias_to_canonical_315[p] = cu
        alias_to_canonical_315[cu] = cu
        nonmet_315_canon.add(cu)
        for tis_315 in _patient_tissues_315(p, ("PT", "NC")):
            verified_donor_tissues_315.add((cu, tis_315))

    step1_315_dt = sum(
        len(_patient_tissues_315(p, ("PT", "LM", "NC"))) for p in crlm_315_raw
    ) or (3 * len(crlm_315_raw))

    ceilings = m0_gate.get("gate_decision", {}).get("verified_ceilings", {})
    level1_reachable = bool(m0_gate.get("gate_decision", {}).get("level1_structurally_reachable", False))

    return {
        "level1_reachable": level1_reachable,
        "alias_to_canonical_225": alias_to_canonical_225,
        "untraceable_aliases_225": untraceable_aliases_225,
        "traceable_canon_set_225": frozenset(alias_to_canonical_225.values()),
        "verified_donor_tissues_225": frozenset(verified_donor_tissues_225),
        "verified_batches_225": verified_batches_225,
        "code_records_225": code_records_225,
        "untraceable_code_count_225": len(untraceable_aliases_225) // 2,
        "clin_225": {
            "donors": step1_clin_donors_225,
            "tumor_pairs": step1_clin_pairs_225,
            "quartets": step1_clin_quartets_225,
            "donor_tissues": step1_clin_dt_225,
        },
        "traceable_225": {
            "donors": step2_ver_donors_225,
            "tumor_pairs": step2_ver_pairs_225,
            "quartets": step2_ver_quartets_225,
            "donor_tissues": step2_ver_dt_225,
        },
        "alias_to_canonical_315": alias_to_canonical_315,
        "crlm_315_canon": frozenset(crlm_315_canon),
        "nonmet_315_canon": frozenset(nonmet_315_canon),
        "verified_donor_tissues_315": frozenset(verified_donor_tissues_315),
        "clin_315": {
            "donors": len(crlm_315_raw),
            "tumor_pairs": int(ceilings.get("gse315534_n_pair_max", len(crlm_315_raw))),
            "quartets": int(ceilings.get("gse315534_n_quartet_max", 0)),
            "donor_tissues": step1_315_dt,
        },
    }


def _canonicalize_bag_and_subpop_donor_uid(
    bag: BagExpressionInput,
    subpop_ev: Optional[BagSubpopEvaluation],
    m0_gov: Mapping[str, Any],
    *,
    sidecar_meta: Optional[Mapping[str, Any]] = None,
) -> Tuple[BagExpressionInput, Optional[BagSubpopEvaluation], bool]:
    """Canonicalize `donor_uid` for `GSE225857` & `GSE315534` and join to M0 positive `(patient, tissue, cartridge)` records (`P0-05`)."""
    d_raw = str(bag.donor_uid)
    sc = sidecar_meta or {}
    if bag.cohort_id == "GSE225857":
        map_225 = m0_gov["alias_to_canonical_225"]
        untr_225 = m0_gov["untraceable_aliases_225"]
        ver_dt_225 = m0_gov.get("verified_donor_tissues_225", frozenset())
        ver_batches_225 = m0_gov.get("verified_batches_225", {})
        if d_raw in map_225:
            canon_d = map_225[d_raw]
            has_ver_tissue = (canon_d, str(bag.tissue_type)) in ver_dt_225
            batch_id = str(sc.get("cartridge_id") or sc.get("batch_id") or "").strip()
            allowed_batches = ver_batches_225.get(canon_d)
            batch_ok = True if (not batch_id or not allowed_batches) else (batch_id in allowed_batches)
            is_tr = bool(has_ver_tissue and batch_ok)
        elif d_raw in untr_225:
            canon_d = untr_225[d_raw]
            is_tr = False
        else:
            canon_d = d_raw if d_raw.startswith("GSE225857::") else f"GSE225857::{d_raw}"
            is_tr = False
    elif bag.cohort_id == "GSE315534":
        map_315 = m0_gov["alias_to_canonical_315"]
        ver_dt_315 = m0_gov.get("verified_donor_tissues_315", frozenset())
        known_315 = set(m0_gov.get("crlm_315_canon", frozenset())) | set(m0_gov.get("nonmet_315_canon", frozenset()))
        if d_raw in map_315:
            canon_d = map_315[d_raw]
            is_tr = bool((canon_d in known_315) and ((canon_d, str(bag.tissue_type)) in ver_dt_315))
        else:
            canon_d = d_raw if d_raw.startswith("GSE315534::") else f"GSE315534::{d_raw}"
            is_tr = False
    else:
        canon_d = d_raw
        is_tr = True

    if canon_d == bag.donor_uid:
        return bag, subpop_ev, is_tr

    new_bag = BagExpressionInput(
        cohort_id=bag.cohort_id,
        donor_uid=canon_d,
        tissue_type=bag.tissue_type,
        lesion_uid=bag.lesion_uid,
        library_uid=bag.library_uid,
        lineage=bag.lineage,
        barcodes=bag.barcodes,
        genes=bag.genes,
        matrix=bag.matrix,
        value_scale=bag.value_scale,
        measured_genes=bag.measured_genes,
        is_eligible=bag.is_eligible,
        bag_status=bag.bag_status,
        mask_sha256=bag.mask_sha256,
    )
    new_ev: Optional[BagSubpopEvaluation] = None
    if subpop_ev is not None:
        new_ev = BagSubpopEvaluation(
            bag_key=new_bag.bag_key,
            cohort_id=new_bag.cohort_id,
            donor_uid=canon_d,
            tissue_type=new_bag.tissue_type,
            lesion_uid=new_bag.lesion_uid,
            library_uid=new_bag.library_uid,
            lineage=new_bag.lineage,
            n_lineage_cells=subpop_ev.n_lineage_cells,
            gate_axis_cov=subpop_ev.gate_axis_cov,
            gate_result=subpop_ev.gate_result,
            subpop_counts=subpop_ev.subpop_counts,
            subpop_proportions=subpop_ev.subpop_proportions,
            subpop_eligible_ge_20=subpop_ev.subpop_eligible_ge_20,
            n_subpop_ambiguous=subpop_ev.n_subpop_ambiguous,
        )
    return new_bag, new_ev, is_tr


def _normalize_203608_donor_token(donor_uid: str) -> str:
    """Extract exact normalized donor token for GSE203608 (so '49' matches '49'/'P49'/'049', NEVER '149'!)."""
    tok = str(donor_uid).split("::")[-1].strip()
    m = re.fullmatch(r"(?:patient|pt|donor|p|d)[_-]?(\d+)", tok, flags=re.IGNORECASE)
    if m:
        tok = m.group(1)
    if tok.isdigit():
        return str(int(tok))
    return tok


def preprocess_external_raw_libraries(
    raw_libraries: Sequence[RawLibraryData],
    *,
    aligner: Optional[HGNCAligner],
    gate_axis: Sequence[str],
    lineage_gate_cfg: Mapping[str, Any],
    subpop_cfg: Mapping[str, Any],
    library_extra_metadata: Optional[Mapping[str, Mapping[str, Any]]] = None,
    use_exploratory_header_mask: bool = False,
    symmetric_mt_max_pct: float = 20.0,
) -> Tuple[Dict[str, List[BagExpressionInput]], Dict[str, BagSubpopEvaluation], Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
    """Run HGNC align -> single-library independent mask -> symmetric QC -> M2 gate -> M3 subpop gate on raw libs."""
    bags_by_lineage: Dict[str, List[BagExpressionInput]] = {lin: [] for lin in CANONICAL_LINEAGES}
    subpop_evals: Dict[str, BagSubpopEvaluation] = {}
    bag_sidecar_meta: Dict[str, Dict[str, Any]] = {}
    lib_audit: List[Dict[str, Any]] = []
    extra_by_lib = library_extra_metadata or {}

    for raw_lib in raw_libraries:
        if raw_lib.cohort_id in M7_ONLY_EXTERNAL_COHORTS or raw_lib.cohort_id not in M6_ALLOWED_EXTERNAL_COHORTS:
            raise RuntimeError(
                f"ANTI-LEAKAGE BLOCK: cohort {raw_lib.cohort_id!r} is NOT permitted in stage M6!"
            )

        lmeta = dict(extra_by_lib.get(raw_lib.library_uid, {}))

        # Cohort-specific ingestion admission guards BEFORE QC/M2!
        if raw_lib.cohort_id == "E-MTAB-11536":
            stim = str(lmeta.get("stimulation_condition", "")).strip()
            org = str(lmeta.get("organ_code", "")).strip()
            if stim.lower() != "unstimulated":
                raise ValueError(
                    f"E-MTAB-11536 ingestion admits ONLY 'unstimulated' CountAdded libraries, got {stim!r} on {raw_lib.library_uid}!"
                )
            if org not in EMTAB_REQUIRED_ORGANS:
                raise ValueError(
                    f"E-MTAB-11536 library {raw_lib.library_uid} must specify organ_code in {EMTAB_REQUIRED_ORGANS}, got {org!r}!"
                )
            if raw_lib.value_scale != "raw_counts":
                raise ValueError(f"E-MTAB-11536 requires raw_counts ('CountAdded'), got {raw_lib.value_scale!r}!")
        elif raw_lib.cohort_id == "GSE203608":
            ver = str(lmeta.get("annotation_version", "")).strip()
            stype = str(lmeta.get("sample_type", "")).strip()
            if ver != GSE203608_REQUIRED_VERSION or stype not in GSE203608_ALLOWED_SAMPLE_TYPES:
                raise ValueError(
                    f"GSE203608 library {raw_lib.library_uid} violates v1/in-vivo lock: "
                    f"annotation_version={ver!r}, sample_type={stype!r}!"
                )
        elif raw_lib.cohort_id == "GSE298084":
            org298 = str(lmeta.get("organ_code", raw_lib.tissue_type)).strip()
            if "pbmc" in org298.lower() or "pbmc" in raw_lib.tissue_type.lower() or "pbmc" in raw_lib.library_uid.lower():
                raise ValueError(
                    f"GSE298084 PBMC library {raw_lib.library_uid!r} MUST be excluded from M6 peritumoral ingestion!"
                )

        if aligner is not None:
            aligned = align_library_to_hgnc(raw_lib, aligner, verify_cp10k_sum=(raw_lib.value_scale == "log1p_cp10k"))
        else:
            aligned = AlignedLibraryData(
                cohort_id=raw_lib.cohort_id,
                donor_uid=raw_lib.donor_uid,
                tissue_type=raw_lib.tissue_type,
                lesion_uid=raw_lib.lesion_uid,
                library_uid=raw_lib.library_uid,
                barcodes=raw_lib.barcodes,
                genes=raw_lib.gene_symbols.astype(object),
                matrix=raw_lib.matrix.tocsr(),
                value_scale=raw_lib.value_scale,
                has_raw_library_features=raw_lib.has_raw_library_features,
                source_format=raw_lib.source_format,
                obs_metadata=raw_lib.obs_metadata,
            )

        mask = (
            compute_exploratory_header_mask(aligned)
            if use_exploratory_header_mask
            else compute_library_mask(aligned)
        )
        is_raw = aligned.value_scale == "raw_counts"
        has_measured_mt = any(
            str(g).upper().startswith("MT-") and (str(g) in mask.measured_genes) for g in aligned.genes
        )
        qc_cfg = LibraryQCConfig(
            min_gate_axis_coverage=float(lineage_gate_cfg["normalization"].get("min_gate_axis_coverage", 0.80)),
            min_genes_nuclear=250,
            scrublet_enabled=bool(is_raw),
            apply_mt_filter=bool(is_raw and has_measured_mt),
            mt_pct_max=float(symmetric_mt_max_pct),
        )
        qc_res = run_library_qc(aligned, mask, gate_axis_genes=gate_axis, config=qc_cfg)
        m2_res = run_m2_lineage_gate(
            aligned,
            mask,
            qc_res,
            gate_axis_genes=gate_axis,
            gate_cfg=lineage_gate_cfg,
            matrix_is_qc_pass_subset=False,
        )

        lib_audit.append(
            {
                "cohort_id": aligned.cohort_id,
                "donor_uid": aligned.donor_uid,
                "tissue_type": aligned.tissue_type,
                "lesion_uid": aligned.lesion_uid,
                "library_uid": aligned.library_uid,
                "mask_mode": str(mask.mask_mode),
                "n_measured_genes": int(mask.n_measured_genes),
                "n_unknown_zero_masked": int(mask.n_unknown_zero_masked),
                "n_cells_raw": int(aligned.matrix.shape[0]),
                "n_cells_qc_pass": int(qc_res.n_qc_pass),
            }
        )

        for lin in CANONICAL_LINEAGES:
            bsum = m2_res.bag_summaries[lin]
            pure_idx = bsum.pure_cell_indices
            bag = BagExpressionInput(
                cohort_id=aligned.cohort_id,
                donor_uid=aligned.donor_uid,
                tissue_type=aligned.tissue_type,
                lesion_uid=aligned.lesion_uid,
                library_uid=aligned.library_uid,
                lineage=lin,
                barcodes=aligned.barcodes[pure_idx],
                genes=aligned.genes,
                matrix=aligned.matrix[pure_idx, :].tocsr(),
                value_scale=aligned.value_scale,
                measured_genes=mask.measured_genes,
                is_eligible=bool(bsum.is_eligible),
                bag_status=str(bsum.bag_status),
                mask_sha256=mask.mask_sha256,
            )
            bags_by_lineage[lin].append(bag)
            bag_sidecar_meta[bag.bag_key] = {
                "mask_mode": str(mask.mask_mode),
                "organ_code": str(lmeta.get("organ_code", aligned.tissue_type)),
                "stimulation_condition": str(lmeta.get("stimulation_condition", "unstimulated" if aligned.cohort_id != "E-MTAB-11536" else lmeta.get("stimulation_condition", ""))),
                "annotation_version": str(lmeta.get("annotation_version", "")),
                "sample_type": str(lmeta.get("sample_type", "")),
                "is_mss_pair": bool(lmeta.get("is_mss_pair", False)),
                "treatment_group": str(lmeta.get("treatment_group", "")),
            }
            if is_lr_measurement_valid_bag(bag):
                subpop_evals[bag.bag_key] = evaluate_bag_subpopulations(bag, gate_axis, subpop_cfg)

    return bags_by_lineage, subpop_evals, bag_sidecar_meta, lib_audit


def audit_gse178318_vs_gse245552_clinical_overlap(
    gse245552_clinical: Sequence[Mapping[str, Any]],
    gse178318_clinical: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Compare demographic `(age, sex, primary_site)` tuples between `GSE245552` and `GSE178318` (Master §0.3, `P1-07`)."""
    def _norm(rec: Mapping[str, Any]) -> Tuple[str, str, str]:
        age = str(rec.get("age", "")).strip() if rec.get("age") is not None else ""
        sex = str(rec.get("sex", "")).strip().lower() if rec.get("sex") is not None else ""
        site = str(rec.get("primary_site", "")).strip().lower() if rec.get("primary_site") is not None else ""
        if age.lower() in {"nan", "none", "na", "unknown"}:
            age = ""
        if sex in {"nan", "none", "na", "unknown"}:
            sex = ""
        return age, sex, site

    d245 = {str(r.get("donor_uid", i)): _norm(r) for i, r in enumerate(gse245552_clinical)}
    d178 = {str(r.get("donor_uid", i)): _norm(r) for i, r in enumerate(gse178318_clinical)}

    n_comp_245 = sum(1 for tup in d245.values() if tup[0] and tup[1])
    n_comp_178 = sum(1 for tup in d178.values() if tup[0] and tup[1])
    assessable = bool(n_comp_245 > 0 and n_comp_178 > 0)

    potential_matches: List[Dict[str, Any]] = []
    matched_178_donors: set[str] = set()
    if assessable:
        for k178, tup178 in sorted(d178.items()):
            if not tup178[0] or not tup178[1]:
                continue
            for k245, tup245 in sorted(d245.items()):
                if tup178[0] == tup245[0] and tup178[1] == tup245[1]:
                    matched_178_donors.add(k178)
                    potential_matches.append(
                        {
                            "gse178318_donor": k178,
                            "gse245552_donor": k245,
                            "age": tup178[0],
                            "sex": tup178[1],
                            "site_178": tup178[2],
                            "site_245": tup245[2],
                            "exact_site_match": bool(tup178[2] and tup178[2] == tup245[2]),
                        }
                    )
    return {
        "n_gse245552_donors": len(d245),
        "n_gse178318_donors": len(d178),
        "n_gse245552_comparable_demographics": n_comp_245,
        "n_gse178318_comparable_demographics": n_comp_178,
        "overlap_assessable": assessable,
        "overlap_status": (
            "ASSESSED"
            if assessable
            else "NON_ASSESSABLE_INSUFFICIENT_COMPARABLE_DEMOGRAPHICS"
        ),
        "n_potential_age_sex_matches": len(potential_matches) if assessable else None,
        "matched_gse178318_donor_uids": sorted(matched_178_donors),
        "potential_matches": potential_matches,
        "historical_review_note": (
            "GSE178318 is a historical Ext-E2a review cohort excluded from Level-1 confirmation; "
            "report 3_untreated, 3_chemo, 6_pooled, and sensitivity excluding any demographic overlap "
            "(when comparable age+sex records exist in both cohorts; otherwise report NON_ASSESSABLE)."
        ),
    }


def _assert_m6_stage_and_lock_for_bag_io(
    repo_root: Path,
    *,
    stage: str,
    allow_non_canonical_test_overrides: bool = False,
) -> Dict[str, Any]:
    """Enforce active M6 sandbox + verified FREEZE_LOCK + bound M0/gate digests on ALL external bag export/load boundaries!"""
    if stage != STAGE_NAME:
        raise ValueError(f"External M6 bag staging is restricted strictly to stage='M6', got {stage!r}!")
    root = repo_root.resolve()
    assert_stage_sandbox_active(STAGE_NAME, repo_root=root)
    lock_payload = validate_freeze_lock(root)
    verify_m6_unsealing_bound_inputs(
        root,
        lock_payload,
        stage=STAGE_NAME,
        require_all_canonical_gating_files=not allow_non_canonical_test_overrides,
    )
    return lock_payload


def export_m6_external_bags_for_colab(
    repo_root: Path,
    bags_by_lineage: Mapping[str, Sequence[BagExpressionInput]],
    export_dir: Optional[Path] = None,
    *,
    bag_sidecar_metadata: Optional[Mapping[str, Mapping[str, Any]]] = None,
    default_mask_mode: str = MASK_MODE_CONSERVATIVE_NONZERO,
    build_colab_archive: bool = False,
    parity_ref_npz: Optional[Path] = None,
    archive_path: Optional[Path] = None,
    register_provenance: bool = True,
    provenance_inputs: Sequence[Path] = (),
    allow_non_canonical_test_overrides: bool = False,
    stage: str = STAGE_NAME,
) -> Path:
    """Serialize preprocessed M6 external pure-lineage bags into stage-restricted `m6_unsealed_staging/`."""
    root = repo_root.resolve()
    if not register_provenance and not allow_non_canonical_test_overrides:
        raise ValueError(
            "Canonical M6 bag export requires register_provenance=True (`P1-02`)!"
        )
    _assert_m6_stage_and_lock_for_bag_io(
        root,
        stage=stage,
        allow_non_canonical_test_overrides=allow_non_canonical_test_overrides,
    )

    staging_base = (root / "artifacts" / "m6_unsealed_staging").resolve()
    out_d = (export_dir or staging_base).resolve()
    if not out_d.is_relative_to(root):
        raise ValueError(f"export_dir must reside inside repo_root={root}, got {out_d}")
    rel_out = out_d.relative_to(root).as_posix()
    for bad_pref in FORBIDDEN_EXPORT_PREFIXES:
        if rel_out == bad_pref or rel_out.startswith(bad_pref + "/"):
            raise ValueError(
                f"STAGE ISOLATION BLOCK: external expression export_dir '{rel_out}' is forbidden under Dev path '{bad_pref}'!"
            )
    if not out_d.is_relative_to(staging_base):
        raise ValueError(
            f"STAGE ISOLATION BLOCK: external expression export_dir '{rel_out}' must resolve inside 'artifacts/m6_unsealed_staging/'!"
        )
    if not allow_non_canonical_test_overrides and not provenance_inputs:
        raise ValueError("Canonical M6 bag export requires recorded preparation inputs.")

    idx_p = out_d / "m6_external_bags_index.parquet"
    validate_path_access(idx_p, stage=STAGE_NAME, mode="wb", repo_root=root)
    bags_dir = out_d / "bags"

    sidecars = bag_sidecar_metadata or {}
    rows: List[Dict[str, Any]] = []
    exported_files: List[Path] = []

    for lin in CANONICAL_LINEAGES:
        for bag in bags_by_lineage.get(lin, ()):
            if bag.cohort_id in M7_ONLY_EXTERNAL_COHORTS or bag.cohort_id not in M6_ALLOWED_EXTERNAL_COHORTS:
                raise RuntimeError(
                    f"ANTI-LEAKAGE BLOCK: forbidden cohort {bag.cohort_id!r} cannot be exported in M6 bundle!"
                )
            b_extra = dict(sidecars.get(bag.bag_key, {}))
            if bag.cohort_id == "GSE225857" and not allow_non_canonical_test_overrides and not b_extra.get("mask_mode"):
                raise ValueError(
                    f"Canonical M6 export of GSE225857 bag '{bag.bag_key}' requires explicit sidecar 'mask_mode'!"
                )
            mmode = str(b_extra.get("mask_mode") or (MASK_MODE_RAW_FEATURES if bag.cohort_id == "GSE315534" else default_mask_mode))
            org_code = str(b_extra.get("organ_code") or ("" if bag.cohort_id == "E-MTAB-11536" else bag.tissue_type))
            stim_cond = str(b_extra.get("stimulation_condition") or ("" if bag.cohort_id == "E-MTAB-11536" else "unstimulated"))
            ann_ver = str(b_extra.get("annotation_version", ""))
            samp_type = str(b_extra.get("sample_type", ""))
            is_mss = bool(b_extra.get("is_mss_pair", False))
            treat_grp = str(b_extra.get("treatment_group", ""))

            if bag.cohort_id == "E-MTAB-11536":
                if org_code not in EMTAB_REQUIRED_ORGANS or stim_cond.lower() != "unstimulated":
                    raise ValueError(
                        f"E-MTAB-11536 export requires organ_code in {EMTAB_REQUIRED_ORGANS} and "
                        f"stimulation_condition='unstimulated'; got organ_code={org_code!r}, stim={stim_cond!r}!"
                    )
            if bag.cohort_id == "GSE203608":
                if ann_ver != GSE203608_REQUIRED_VERSION or samp_type not in GSE203608_ALLOWED_SAMPLE_TYPES:
                    raise ValueError(
                        f"GSE203608 export requires annotation_version='{GSE203608_REQUIRED_VERSION}' and "
                        f"sample_type in {sorted(GSE203608_ALLOWED_SAMPLE_TYPES)}; got version={ann_ver!r}, sample_type={samp_type!r}!"
                    )
            if bag.cohort_id == "GSE298084":
                if "pbmc" in org_code.lower() or "pbmc" in bag.tissue_type.lower() or "pbmc" in bag.library_uid.lower():
                    raise ValueError(f"GSE298084 PBMC bag '{bag.bag_key}' cannot be exported in M6!")

            safe_id = bag.bag_key.replace("::", "__").replace("/", "_")
            meta_p = bags_dir / f"{safe_id}.meta.json"
            mat_p = bags_dir / f"{safe_id}.matrix.npz"
            validate_path_access(meta_p, stage=STAGE_NAME, mode="wb", repo_root=root)
            resolved_mat_w = validate_path_access(mat_p, stage=STAGE_NAME, mode="wb", repo_root=root)
            bags_dir.mkdir(parents=True, exist_ok=True)

            meta_payload = {
                "bag_key": bag.bag_key,
                "cohort_id": bag.cohort_id,
                "donor_uid": bag.donor_uid,
                "tissue_type": bag.tissue_type,
                "organ_code": org_code,
                "stimulation_condition": stim_cond,
                "mask_mode": mmode,
                "annotation_version": ann_ver,
                "sample_type": samp_type,
                "is_mss_pair": is_mss,
                "treatment_group": treat_grp,
                "lesion_uid": bag.lesion_uid,
                "library_uid": bag.library_uid,
                "lineage": bag.lineage,
                "value_scale": bag.value_scale,
                "barcodes": [str(bc) for bc in bag.barcodes.tolist()],
                "genes": [str(g) for g in bag.genes.tolist()],
                "measured_genes": sorted(bag.measured_genes),
            }
            with guarded_open(meta_p, "w", stage=STAGE_NAME, repo_root=root, encoding="utf-8") as fh:
                json.dump(meta_payload, fh, sort_keys=True)
            sp.save_npz(resolved_mat_w, bag.matrix.tocsr())
            exported_files.extend([meta_p, mat_p])
            rows.append(
                {
                    "bag_key": bag.bag_key,
                    "cohort_id": bag.cohort_id,
                    "donor_uid": bag.donor_uid,
                    "tissue_type": bag.tissue_type,
                    "organ_code": org_code,
                    "stimulation_condition": stim_cond,
                    "mask_mode": mmode,
                    "annotation_version": ann_ver,
                    "sample_type": samp_type,
                    "is_mss_pair": is_mss,
                    "treatment_group": treat_grp,
                    "lesion_uid": bag.lesion_uid,
                    "library_uid": bag.library_uid,
                    "lineage": bag.lineage,
                    "is_eligible": bool(bag.is_eligible),
                    "bag_status": bag.bag_status,
                    "mask_sha256": bag.mask_sha256,
                    "meta_rel_path": meta_p.relative_to(root).as_posix(),
                    "matrix_rel_path": mat_p.relative_to(root).as_posix(),
                }
            )

    out_d.mkdir(parents=True, exist_ok=True)
    resolved_idx_w = validate_path_access(idx_p, stage=STAGE_NAME, mode="wb", repo_root=root)
    pd.DataFrame(rows, columns=list(EXPORTED_BAGS_INDEX_COLUMNS)).to_parquet(resolved_idx_w, index=False)
    exported_files.append(idx_p)

    archive_edges: Dict[Path, Sequence[Path]] = {}
    if build_colab_archive:
        pman_p = out_d / "m6_colab_bundle_payload_manifest.json"
        tar_p = (archive_path or (staging_base / "m6_external_bundle.tar")).resolve()
        if not tar_p.is_relative_to(staging_base):
            raise ValueError(
                f"STAGE ISOLATION BLOCK: archive_path='{tar_p}' must resolve inside '{staging_base}'!"
            )
        validate_path_access(pman_p, stage=STAGE_NAME, mode="wb", repo_root=root)
        validate_path_access(tar_p, stage=STAGE_NAME, mode="wb", repo_root=root)

        bundle_members: List[Path] = [
            *exported_files,
            root / "artifacts" / "m5" / "FREEZE_LOCK.json",
            *(root / rel_a for rel_a in (
                "artifacts/m5/m5_stage_verification.json",
                "artifacts/m5/nominated_candidates.json",
                "artifacts/m5/frozen_lr_family.json",
                "artifacts/m5/deployed_models_manifest.json",
                "artifacts/m5/power_simulation_2d.json",
            )),
        ]
        # Also include any bound gating files listed in FREEZE_LOCK so validate_freeze_lock succeeds inside worker!
        with guarded_open(root / "artifacts" / "m5" / "FREEZE_LOCK.json", "rb", stage=STAGE_NAME, repo_root=root) as lfh:
            l_obj = json.loads(lfh.read().decode("utf-8"))
        for f_rel in sorted(l_obj.get("frozen_artifact_sha256", {}).keys()):
            cand_f = (root / f_rel).resolve()
            if cand_f.is_file():
                bundle_members.append(cand_f)
        if parity_ref_npz is not None:
            ref_path = validate_path_access(parity_ref_npz, stage=STAGE_NAME, mode="rb", repo_root=root)
            if not ref_path.is_file():
                raise FileNotFoundError(f"M6 CPU parity reference missing: {ref_path}")
            bundle_members.append(ref_path)
            archive_edges[pman_p] = (ref_path,)
        archive_edges[tar_p] = (pman_p,)

        uniq_members = sorted({p.resolve() for p in bundle_members if p.is_file()})
        pman_payload = {
            "schema_version": "2.7.0",
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "stage": STAGE_NAME,
            "gse335552_excluded": True,
            "files": [
                {
                    "path": p.relative_to(root).as_posix(),
                    "sha256": _sha256_guarded(p, repo_root=root, stage=STAGE_NAME),
                }
                for p in uniq_members
            ],
        }
        with guarded_open(pman_p, "w", stage=STAGE_NAME, repo_root=root, encoding="utf-8") as fh:
            json.dump(pman_payload, fh, indent=2, sort_keys=True)
            fh.write("\n")
        exported_files.append(pman_p)

        tar_p.parent.mkdir(parents=True, exist_ok=True)
        with guarded_open(tar_p, "wb", stage=STAGE_NAME, repo_root=root) as tfh:
            with tarfile.open(fileobj=tfh, mode="w") as tf:
                for mem_p in [*uniq_members, pman_p.resolve()]:
                    arcname = mem_p.relative_to(root).as_posix()
                    with guarded_open(mem_p, "rb", stage=STAGE_NAME, repo_root=root, compute_sha256=False) as mfh:
                        raw_b = mfh.read()
                    ti = tarfile.TarInfo(name=arcname)
                    ti.size = len(raw_b)
                    ti.mtime = 0
                    import io as _io
                    tf.addfile(ti, _io.BytesIO(raw_b))
        exported_files.append(tar_p)

    if register_provenance:
        dag = ProvenanceDAG(root)
        deps = sorted(
            {
                p.resolve()
                for p in [
                    root / "artifacts" / "m5" / "FREEZE_LOCK.json",
                    root / "configs" / "gate_axis_g_gate.txt",
                    root / "configs" / "frozen_lineage_gate.yaml",
                    root / "configs" / "frozen_subpop_gates.yaml",
                    *provenance_inputs,
                ]
                if p.is_file()
            }
        )
        for ef in exported_files:
            if ef.is_file():
                dag.record_artifact(
                    ef,
                    stage=STAGE_NAME,
                    producer=PRODUCER_NAME,
                    inputs=(
                        sorted({*deps, *(p for p in exported_files if p != idx_p and p.suffix in {".json", ".npz"})})
                        if ef == idx_p else [*deps, *archive_edges.get(ef, ())]
                    ),
                )
        dag.save()

    return idx_p


def load_exported_m6_external_bags(
    repo_root: Path,
    index_parquet: Path,
    *,
    gate_axis_genes: Sequence[str],
    subpop_cfg: Mapping[str, Any],
    allow_non_canonical_test_overrides: bool = False,
    stage: str = STAGE_NAME,
) -> Tuple[Dict[str, List[BagExpressionInput]], Dict[str, BagSubpopEvaluation], Dict[str, Dict[str, Any]], List[Path]]:
    """Reload serialized M6 external bags strictly inside active M6 sandbox + verified FREEZE_LOCK!"""
    root = repo_root.resolve()
    _assert_m6_stage_and_lock_for_bag_io(
        root,
        stage=stage,
        allow_non_canonical_test_overrides=allow_non_canonical_test_overrides,
    )

    staging_base = (root / "artifacts" / "m6_unsealed_staging").resolve()
    idx_p = validate_path_access(index_parquet.resolve(), stage=STAGE_NAME, mode="rb", repo_root=root, compute_sha256=True)
    if not idx_p.is_relative_to(staging_base):
        raise ValueError(
            f"STAGE ISOLATION BLOCK: index_parquet={idx_p} must reside inside '{staging_base}'!"
        )
    idx_df = pd.read_parquet(idx_p)
    cohorts_seen = set(idx_df["cohort_id"].astype(str).tolist()) if len(idx_df) > 0 else set()
    forbidden = sorted(cohorts_seen - M6_ALLOWED_EXTERNAL_COHORTS)
    if forbidden:
        raise RuntimeError(
            f"ANTI-LEAKAGE BLOCK: forbidden cohort(s) {forbidden} in M6 external bags index '{idx_p}'!"
        )

    bags_by_lineage: Dict[str, List[BagExpressionInput]] = {lin: [] for lin in CANONICAL_LINEAGES}
    subpop_evals: Dict[str, BagSubpopEvaluation] = {}
    sidecar_meta: Dict[str, Dict[str, Any]] = {}
    read_files: List[Path] = [idx_p]
    bag_dir_parent = idx_p.parent.resolve()

    for row in idx_df.itertuples(index=False):
        lin = str(row.lineage)
        meta_p = _resolve_contained_rel_path(
            str(row.meta_rel_path), repo_root=root, allowed_parent=bag_dir_parent, label="meta_rel_path"
        )
        mat_p = _resolve_contained_rel_path(
            str(row.matrix_rel_path), repo_root=root, allowed_parent=bag_dir_parent, label="matrix_rel_path"
        )

        with guarded_open(meta_p, "rb", stage=STAGE_NAME, repo_root=root, compute_sha256=True) as fh:
            meta = json.loads(fh.read().decode("utf-8"))

        meta_cid = str(meta.get("cohort_id", ""))
        if meta_cid in M7_ONLY_EXTERNAL_COHORTS or meta_cid not in M6_ALLOWED_EXTERNAL_COHORTS:
            raise RuntimeError(f"ANTI-LEAKAGE BLOCK: forbidden cohort {meta_cid!r} inside metadata '{meta_p}'!")

        # Reconcile index vs payload identities BEFORE touching .matrix.npz!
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

        row_mmode = str(getattr(row, "mask_mode", meta.get("mask_mode", "")))
        if "mask_mode" in meta and str(meta["mask_mode"]) != row_mmode:
            raise ValueError(f"Bag mask_mode mismatch at '{meta_p}': meta={meta['mask_mode']!r} != index={row_mmode!r}")
        if not row_mmode:
            raise ValueError(f"Exported bag '{row.bag_key}' is missing mandatory 'mask_mode' provenance!")

        resolved_mat = validate_path_access(mat_p, stage=STAGE_NAME, mode="rb", repo_root=root, compute_sha256=True)
        mat = sp.load_npz(resolved_mat).tocsr()
        read_files.extend([meta_p, mat_p])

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
        ann_v = str(getattr(row, "annotation_version", meta.get("annotation_version", "")))
        st_v = str(getattr(row, "sample_type", meta.get("sample_type", "")))
        if str(row.cohort_id) == "GSE203608":
            if ann_v != GSE203608_REQUIRED_VERSION or st_v not in GSE203608_ALLOWED_SAMPLE_TYPES:
                raise ValueError(
                    f"GSE203608 bag '{row.bag_key}' missing locked v1/in-vivo metadata at import: "
                    f"annotation_version={ann_v!r}, sample_type={st_v!r}!"
                )
            if "is_mss_pair" not in meta or not isinstance(meta["is_mss_pair"], bool):
                raise ValueError(
                    f"GSE203608 bag '{row.bag_key}' missing explicit boolean 'is_mss_pair' metadata!"
                )
        sidecar_meta[bag.bag_key] = {
            "mask_mode": row_mmode,
            "organ_code": str(getattr(row, "organ_code", meta.get("organ_code", ""))) or str(meta.get("organ_code", "")),
            "stimulation_condition": str(getattr(row, "stimulation_condition", meta.get("stimulation_condition", ""))) or str(meta.get("stimulation_condition", "")),
            "annotation_version": ann_v,
            "sample_type": st_v,
            "is_mss_pair": bool(meta.get("is_mss_pair", getattr(row, "is_mss_pair", False))),
            "treatment_group": str(getattr(row, "treatment_group", meta.get("treatment_group", ""))),
            "cartridge_id": str(meta.get("cartridge_id", "")),
            "batch_id": str(meta.get("batch_id", "")),
        }
        if lin in bags_by_lineage:
            bags_by_lineage[lin].append(bag)
            if is_lr_measurement_valid_bag(bag):
                subpop_evals[bag.bag_key] = evaluate_bag_subpopulations(bag, gate_axis_genes, subpop_cfg)

    return bags_by_lineage, subpop_evals, sidecar_meta, read_files


def _assert_cell_metadata_cohort_purity(
    meta_df: pd.DataFrame,
    *,
    expected_cohort_id: str,
) -> pd.DataFrame:
    """Validate cell-metadata cohort allowlist & manifest match BEFORE opening any expression matrix (`P0-03`)!"""
    if len(meta_df) == 0:
        raise ValueError(f"Empty cell metadata table for cohort {expected_cohort_id!r}!")
    if "cohort_id" in meta_df.columns:
        if meta_df["cohort_id"].isna().any():
            raise ValueError(f"Cell metadata for {expected_cohort_id!r} contains missing cohort_id values!")
        obs_cohorts = set(meta_df["cohort_id"].astype(str).str.strip().tolist())
        if (
            (obs_cohorts & M7_ONLY_EXTERNAL_COHORTS)
            or not obs_cohorts.issubset(M6_ALLOWED_EXTERNAL_COHORTS)
            or obs_cohorts != {expected_cohort_id}
        ):
            raise RuntimeError(
                f"ANTI-LEAKAGE BLOCK: cell metadata cohort(s) {sorted(obs_cohorts)} violate M6 allowlist or "
                f"mismatch manifest cohort {expected_cohort_id!r} BEFORE expression read!"
            )
        return meta_df.copy()
    out_df = meta_df.copy()
    out_df["cohort_id"] = expected_cohort_id
    return out_df


def _read_merged_10x_mtx_libraries(
    mtx_dir: Path,
    meta_df_checked: pd.DataFrame,
    *,
    cohort_id: str,
    entry: Mapping[str, Any],
    stage: str = STAGE_NAME,
) -> Tuple[List[Tuple[RawLibraryData, Dict[str, Any]]], List[Path]]:
    """Split a merged 10x MTX directory (`GSE178318` / `GSE203608`) into physical libraries via barcode metadata (`P0-08`)."""
    barcode_col = str(entry.get("barcode_col", "barcode"))
    donor_col = str(entry.get("donor_col", "donor_uid"))
    tissue_col = str(entry.get("tissue_col", "tissue_type"))
    library_col = str(entry.get("library_col", "library_uid"))
    lesion_col = str(entry.get("lesion_col", "lesion_uid"))
    for req_c in (barcode_col, donor_col, tissue_col, library_col):
        if req_c not in meta_df_checked.columns:
            raise ValueError(f"Merged MTX metadata for {cohort_id!r} missing required column {req_c!r}!")

    merged_rl = read_10x_mtx_library(
        mtx_dir,
        cohort_id=cohort_id,
        donor_uid=f"{cohort_id}::MERGED",
        tissue_type="PT",
        lesion_uid=f"{cohort_id}::MERGED::L0",
        library_uid=f"{cohort_id}::MERGED",
        has_raw_library_features=bool(entry.get("has_raw_library_features", True)),
        stage=stage,
    )
    bc_to_idx: Dict[str, int] = {}
    for idx_i, bc in enumerate(merged_rl.barcodes.tolist()):
        s_bc = str(bc)
        if s_bc in bc_to_idx:
            raise ValueError(f"Duplicate barcode {s_bc!r} in merged MTX directory {mtx_dir}!")
        bc_to_idx[s_bc] = idx_i

    meta_bcs = meta_df_checked[barcode_col].astype(str).tolist()
    if len(set(meta_bcs)) != len(meta_bcs):
        raise ValueError(f"Duplicate barcodes in cell metadata for merged MTX {cohort_id!r}!")
    missing_bcs = [b for b in meta_bcs if b not in bc_to_idx]
    if missing_bcs:
        raise ValueError(
            f"Merged MTX {mtx_dir} missing {len(missing_bcs)} metadata barcode(s) (e.g. {missing_bcs[:5]})!"
        )

    per_lib_meta = entry.get("per_library_metadata", {})
    base_meta = dict(entry.get("metadata", {}))
    out_items: List[Tuple[RawLibraryData, Dict[str, Any]]] = []

    for lib_key, grp in meta_df_checked.groupby(library_col, sort=True):
        grp_bcs = grp[barcode_col].astype(str).tolist()
        row_idx = np.asarray([bc_to_idx[b] for b in grp_bcs], dtype=np.int64)
        order = np.argsort(row_idx, kind="mergesort")
        row_idx_sorted = row_idx[order]
        grp_sorted = grp.iloc[order].reset_index(drop=True)

        d_vals = grp_sorted[donor_col].astype(str).unique().tolist()
        t_vals = grp_sorted[tissue_col].astype(str).unique().tolist()
        if len(d_vals) != 1 or len(t_vals) != 1:
            raise ValueError(
                f"Merged MTX library {lib_key!r} mixes multiple donors/tissues: donors={d_vals}, tissues={t_vals}!"
            )
        d_raw = d_vals[0]
        donor_uid = d_raw if "::" in d_raw else f"{cohort_id}::{d_raw}"
        tissue_type = t_vals[0]
        lib_str = str(lib_key)
        library_uid = lib_str if "::" in lib_str else f"{cohort_id}::{lib_str}"
        if lesion_col in grp_sorted.columns:
            les_raw = str(grp_sorted[lesion_col].iloc[0])
            lesion_uid = les_raw if "::" in les_raw else f"{donor_uid}::{tissue_type}::{les_raw}"
        else:
            lesion_uid = f"{donor_uid}::{tissue_type}::{lib_str}"

        sub_mat = merged_rl.matrix[row_idx_sorted, :].tocsr()
        bcs_arr = grp_sorted[barcode_col].astype(str).to_numpy(dtype=object)
        obs_df = grp_sorted.copy()
        obs_df.index = pd.Index(bcs_arr, name="barcode")

        rl = RawLibraryData(
            cohort_id=cohort_id,
            donor_uid=donor_uid,
            tissue_type=tissue_type,
            lesion_uid=lesion_uid,
            library_uid=library_uid,
            barcodes=bcs_arr,
            gene_ids=merged_rl.gene_ids.copy(),
            gene_symbols=merged_rl.gene_symbols.copy(),
            matrix=sub_mat,
            value_scale=merged_rl.value_scale,
            has_raw_library_features=merged_rl.has_raw_library_features,
            source_format="10x_mtx_merged",
            obs_metadata=obs_df,
            source_paths=merged_rl.source_paths,
        )
        l_ex = {**base_meta, **dict(per_lib_meta.get(library_uid, per_lib_meta.get(lib_str, {})))}
        if "treatment_group" in grp_sorted.columns and not l_ex.get("treatment_group"):
            tg_vals = [str(x).strip() for x in grp_sorted["treatment_group"].dropna().unique().tolist() if str(x).strip()]
            if len(tg_vals) > 1:
                raise ValueError(f"Merged MTX library {library_uid!r} mixes treatment_group values {tg_vals}!")
            if len(tg_vals) == 1:
                l_ex["treatment_group"] = tg_vals[0]
        if "annotation_version" in grp_sorted.columns and not l_ex.get("annotation_version"):
            l_ex["annotation_version"] = str(grp_sorted["annotation_version"].iloc[0]).strip()
        if "sample_type" in grp_sorted.columns and not l_ex.get("sample_type"):
            l_ex["sample_type"] = str(grp_sorted["sample_type"].iloc[0]).strip()
        if "is_mss_pair" in grp_sorted.columns and "is_mss_pair" not in l_ex:
            l_ex["is_mss_pair"] = bool(grp_sorted["is_mss_pair"].iloc[0])
        out_items.append((rl, l_ex))

    return out_items, [Path(s) for s in merged_rl.source_paths]


def prepare_m6_external_package(
    repo_root: Path,
    *,
    ingestion_manifest_json: Path,
    staging_dir: Optional[Path] = None,
    build_colab_archive: bool = True,
    parity_ref_npz: Optional[Path] = None,
    register_provenance: bool = True,
    allow_non_canonical_test_overrides: bool = False,
) -> Dict[str, Any]:
    """Production M6 preparation entrypoint: ingest raw external cohorts -> primary & sensitivity indexes + Colab tar."""
    root = repo_root.resolve()
    canonical_stg_root = (root / "artifacts" / "m6_unsealed_staging").resolve()
    stg_root = (staging_dir or canonical_stg_root).resolve()
    if not stg_root.is_relative_to(canonical_stg_root):
        raise ValueError(
            f"STAGE ISOLATION BLOCK: M6 staging_dir='{stg_root}' must reside inside '{canonical_stg_root}'!"
        )

    _assert_m6_stage_and_lock_for_bag_io(
        root,
        stage=STAGE_NAME,
        allow_non_canonical_test_overrides=allow_non_canonical_test_overrides,
    )
    configure_deterministic_fp32()

    ing_p = ingestion_manifest_json.resolve()
    with guarded_open(ing_p, "rb", stage=STAGE_NAME, repo_root=root, compute_sha256=True) as fh:
        ing_spec = json.loads(fh.read().decode("utf-8"))

    use_hgnc = bool(ing_spec.get("use_hgnc_aligner", True))
    hgnc_p = (root / "configs" / "hgnc_canonical_v2026.parquet").resolve()

    prep_overrides: List[str] = []
    if not register_provenance:
        prep_overrides.append("register_provenance=False")
    if not use_hgnc:
        prep_overrides.append("use_hgnc_aligner=False")
    if not hgnc_p.is_file():
        prep_overrides.append("missing_hgnc_table")
    if allow_non_canonical_test_overrides:
        prep_overrides.append("allow_non_canonical_test_overrides=True")

    if prep_overrides:
        if not allow_non_canonical_test_overrides:
            raise ValueError(
                f"Canonical M6 preparation forbids overrides {prep_overrides} "
                "(requires ProvenanceDAG registration and canonical HGNC alignment table)!"
            )
        if root == _REPO_ROOT_PATH and stg_root == canonical_stg_root:
            raise ValueError(
                f"Refusing non-canonical M6 preparation ({prep_overrides}) into canonical staging root '{canonical_stg_root}'!"
            )

    aligner: Optional[HGNCAligner] = None
    if use_hgnc:
        if not hgnc_p.is_file():
            if not allow_non_canonical_test_overrides:
                raise FileNotFoundError(f"Mandatory HGNC alignment table missing at '{hgnc_p}'!")
        else:
            hgnc_resolved = validate_path_access(
                hgnc_p, stage=STAGE_NAME, mode="rb", repo_root=root, compute_sha256=True
            )
            hgnc_sha = _sha256_guarded(hgnc_resolved, repo_root=root, stage=STAGE_NAME)
            aligner = HGNCAligner.from_dataframe(pd.read_parquet(hgnc_resolved), table_sha256=hgnc_sha)

    gate_axis = load_gate_axis_genes((root / "configs" / "gate_axis_g_gate.txt").resolve(), stage=STAGE_NAME)
    lin_cfg = load_frozen_lineage_gate_config((root / "configs" / "frozen_lineage_gate.yaml").resolve(), stage=STAGE_NAME)
    sub_cfg = load_frozen_subpop_gates_config((root / "configs" / "frozen_subpop_gates.yaml").resolve(), stage=STAGE_NAME, repo_root=root)

    raw_libs: List[RawLibraryData] = []
    lib_extra: Dict[str, Dict[str, Any]] = {}
    prov_inputs: List[Path] = [ing_p]
    if hgnc_p.is_file() and use_hgnc:
        prov_inputs.append(hgnc_p)

    lib_entries = ing_spec.get("libraries")
    if not isinstance(lib_entries, list):
        raise ValueError("M6 ingestion manifest must provide a 'libraries' list!")
    if len(lib_entries) == 0 and not allow_non_canonical_test_overrides:
        raise ValueError("Canonical M6 preparation requires all 6 external cohorts; received empty 'libraries' list!")

    gse203_v1_cells = 0
    gse203_in_vivo_cells = 0

    def select_gse203608_v1(meta: pd.DataFrame) -> pd.DataFrame:
        nonlocal gse203_v1_cells, gse203_in_vivo_cells
        if not {"annotation_version", "sample_type"} <= set(meta.columns):
            raise ValueError("GSE203608 metadata requires annotation_version and sample_type columns.")
        v1 = meta[meta["annotation_version"].astype(str).str.strip() == GSE203608_REQUIRED_VERSION]
        in_vivo = v1[v1["sample_type"].astype(str).str.strip().isin(GSE203608_ALLOWED_SAMPLE_TYPES)].copy()
        if in_vivo.empty:
            raise ValueError("GSE203608 metadata retained zero locked v1 in-vivo cells.")
        gse203_v1_cells += len(v1)
        gse203_in_vivo_cells += len(in_vivo)
        return in_vivo

    for entry in lib_entries:
        cid = str(entry["cohort_id"])
        if cid in M7_ONLY_EXTERNAL_COHORTS or cid not in M6_ALLOWED_EXTERNAL_COHORTS:
            raise RuntimeError(f"ANTI-LEAKAGE BLOCK: forbidden cohort {cid!r} in M6 ingestion manifest!")
        fmt = str(entry["format"])
        if cid == "GSE203608" and fmt not in {"10x_mtx_merged", "pooled_delimited", "annotated_expression_with_v1_meta"}:
            raise ValueError("GSE203608 requires merged expression and cell metadata carrying the locked v1 annotation.")
        if fmt == "annotated_expression_with_v1_meta" and cid != "GSE203608":
            raise ValueError("The locked v1 annotation format is specific to GSE203608.")
        if fmt == "10x_mtx" and "cell_metadata_path" not in entry:
            mtx_d = _resolve_contained_rel_path(str(entry["path"]), repo_root=root, label="10x_mtx_dir")
            rl = read_10x_mtx_library(
                mtx_d,
                cohort_id=cid,
                donor_uid=str(entry["donor_uid"]),
                tissue_type=str(entry["tissue_type"]),
                lesion_uid=str(entry["lesion_uid"]),
                library_uid=str(entry["library_uid"]),
                has_raw_library_features=bool(entry.get("has_raw_library_features", True)),
                stage=STAGE_NAME,
            )
            raw_libs.append(rl)
            lib_extra[rl.library_uid] = dict(entry.get("metadata", {}))
            prov_inputs.extend(Path(sp_s) for sp_s in rl.source_paths)
        elif fmt in {"10x_mtx_merged", "10x_mtx"}:
            mtx_d = _resolve_contained_rel_path(str(entry["path"]), repo_root=root, label="10x_mtx_merged_dir")
            meta_csv_p = _resolve_contained_rel_path(str(entry["cell_metadata_path"]), repo_root=root, label="cell_metadata_path")
            meta_df_raw = pd.read_csv(
                validate_path_access(meta_csv_p, stage=STAGE_NAME, mode="rb", repo_root=root, compute_sha256=True)
            )
            meta_df = _assert_cell_metadata_cohort_purity(meta_df_raw, expected_cohort_id=cid)
            if cid == "GSE203608":
                meta_df = select_gse203608_v1(meta_df)
            split_items, mtx_paths = _read_merged_10x_mtx_libraries(
                mtx_d,
                meta_df,
                cohort_id=cid,
                entry=entry,
                stage=STAGE_NAME,
            )
            for rl, l_ex in split_items:
                if cid == "GSE203608":
                    l_ex.setdefault("annotation_version", GSE203608_REQUIRED_VERSION)
                raw_libs.append(rl)
                lib_extra[rl.library_uid] = l_ex
            prov_inputs.extend([meta_csv_p, *mtx_paths])
        elif fmt == "10x_h5":
            h5_p = _resolve_contained_rel_path(str(entry["path"]), repo_root=root, label="10x_h5_path")
            rl = read_10x_h5_library(
                h5_p,
                cohort_id=cid,
                donor_uid=str(entry["donor_uid"]),
                tissue_type=str(entry["tissue_type"]),
                lesion_uid=str(entry["lesion_uid"]),
                library_uid=str(entry["library_uid"]),
                has_raw_library_features=bool(entry.get("has_raw_library_features", True)),
                stage=STAGE_NAME,
            )
            raw_libs.append(rl)
            lib_extra[rl.library_uid] = dict(entry.get("metadata", {}))
            prov_inputs.append(h5_p)
        elif fmt in {"pooled_delimited", "annotated_expression_with_v1_meta"}:
            expr_p = _resolve_contained_rel_path(str(entry["expr_path"]), repo_root=root, label="expr_path")
            meta_csv_p = _resolve_contained_rel_path(str(entry["cell_metadata_path"]), repo_root=root, label="cell_metadata_path")
            meta_df_raw = pd.read_csv(
                validate_path_access(meta_csv_p, stage=STAGE_NAME, mode="rb", repo_root=root, compute_sha256=True)
            )
            # Check cell-metadata cohort BEFORE invoking expression reader (`P0-03`)!
            meta_df = _assert_cell_metadata_cohort_purity(meta_df_raw, expected_cohort_id=cid)
            if cid == "GSE203608":
                meta_df = select_gse203608_v1(meta_df)
            pooled_map = read_pooled_delimited_libraries(
                expr_p,
                meta_df,
                value_scale=str(entry.get("value_scale", "raw_counts")),
                has_raw_library_features=bool(entry.get("has_raw_library_features", False)),
                orientation=str(entry.get("orientation", "genes_by_cells")),
                stage=STAGE_NAME,
            )
            per_lib_meta = entry.get("per_library_metadata", {})
            base_m = dict(entry.get("metadata", {}))
            for l_uid, rl in sorted(pooled_map.items()):
                short_l = l_uid.split("::")[-1]
                l_ex = {**base_m, **dict(per_lib_meta.get(l_uid, per_lib_meta.get(short_l, {})))}
                if rl.obs_metadata is not None:
                    if "sample_type" in rl.obs_metadata.columns and not l_ex.get("sample_type"):
                        l_ex["sample_type"] = str(rl.obs_metadata["sample_type"].iloc[0]).strip()
                    if "annotation_version" in rl.obs_metadata.columns and not l_ex.get("annotation_version"):
                        l_ex["annotation_version"] = str(rl.obs_metadata["annotation_version"].iloc[0]).strip()
                    if "is_mss_pair" in rl.obs_metadata.columns and "is_mss_pair" not in l_ex:
                        l_ex["is_mss_pair"] = bool(rl.obs_metadata["is_mss_pair"].iloc[0])
                if cid == "GSE203608":
                    l_ex.setdefault("annotation_version", GSE203608_REQUIRED_VERSION)
                raw_libs.append(rl)
                lib_extra[l_uid] = l_ex
            prov_inputs.extend([expr_p, meta_csv_p])
        elif fmt == "h5ad_backed":
            h5ad_p = _resolve_contained_rel_path(str(entry["path"]), repo_root=root, label="h5ad_path")
            stim_col_raw = entry.get("stimulation_col")
            stim_col = str(stim_col_raw).strip() if stim_col_raw is not None else ""
            req_stim = str(entry.get("required_stimulation", "unstimulated")).strip()
            if cid == "E-MTAB-11536":
                if not stim_col:
                    raise ValueError(
                        "E-MTAB-11536 h5ad_backed ingestion requires explicit 'stimulation_col' in manifest entry (`P0-07`)!"
                    )
                if req_stim.lower() != "unstimulated":
                    raise ValueError(f"E-MTAB-11536 required_stimulation must be 'unstimulated', got {req_stim!r}!")

            def _make_h5ad_obs_filter(sc_name: str, target_stim: str):
                def _filt(df: pd.DataFrame) -> pd.Series:
                    if sc_name not in df.columns:
                        raise ValueError(
                            f"Required stimulation_col={sc_name!r} missing from H5AD obs columns {list(df.columns)}!"
                        )
                    return df[sc_name].astype(str).str.strip().str.lower() == target_stim.lower()

                return _filt

            obs_filt = _make_h5ad_obs_filter(stim_col, req_stim) if stim_col else None
            default_mat_src = "layer:CountAdded" if cid == "E-MTAB-11536" else "X"
            mat_src_cfg = str(entry.get("matrix_source", default_mat_src)).strip()
            if mat_src_cfg.startswith("layers/"):
                mat_src_cfg = "layer:" + mat_src_cfg.split("/", 1)[1]
            if cid == "E-MTAB-11536" and mat_src_cfg != "layer:CountAdded":
                raise ValueError(
                    f"E-MTAB-11536 requires raw UMI matrix_source='layer:CountAdded', got {mat_src_cfg!r}!"
                )

            for rl in read_h5ad_backed_libraries(
                h5ad_p,
                cohort_id=cid,
                donor_col=str(entry["donor_col"]),
                tissue_col=str(entry["tissue_col"]),
                library_col=str(entry["library_col"]),
                lesion_col=entry.get("lesion_col"),
                tissue_map=entry.get("tissue_map"),
                obs_filter=obs_filt,
                matrix_source=mat_src_cfg,
                value_scale="raw_counts",
                has_raw_library_features=True,
                stage=STAGE_NAME,
            ):
                if cid == "E-MTAB-11536":
                    if rl.obs_metadata is None or stim_col not in rl.obs_metadata.columns:
                        raise ValueError(
                            f"E-MTAB-11536 library {rl.library_uid} missing retained '{stim_col}' observations!"
                        )
                    obs_stims = sorted(
                        set(rl.obs_metadata[stim_col].astype(str).str.strip().str.lower().tolist())
                    )
                    if obs_stims != ["unstimulated"]:
                        raise ValueError(
                            f"E-MTAB-11536 library {rl.library_uid} retained non-unstimulated observations {obs_stims}!"
                        )
                    derived_stim = "unstimulated"
                else:
                    derived_stim = str(entry.get("metadata", {}).get("stimulation_condition", "unstimulated"))

                raw_libs.append(rl)
                org_map = entry.get("organ_by_library", {})
                short_lib = rl.library_uid.split("::")[-1]
                org_c = str(org_map.get(rl.library_uid, org_map.get(short_lib, rl.tissue_type)))
                lib_extra[rl.library_uid] = {
                    **dict(entry.get("metadata", {})),
                    "organ_code": org_c,
                    "stimulation_condition": derived_stim,
                }
            prov_inputs.append(h5ad_p)
        else:
            raise ValueError(f"Unsupported external ingestion format: {fmt!r}")

    if not allow_non_canonical_test_overrides:
        ingested_cohorts = {rl.cohort_id for rl in raw_libs}
        missing_cohorts = sorted(set(M6_ALLOWED_EXTERNAL_COHORTS) - ingested_cohorts)
        if missing_cohorts:
            raise ValueError(
                f"Canonical M6 preparation requires all 6 external cohorts {sorted(M6_ALLOWED_EXTERNAL_COHORTS)}; "
                f"missing {missing_cohorts}!"
            )
        if (gse203_v1_cells, gse203_in_vivo_cells) != (GSE203608_V1_CELLS, GSE203608_V1_IN_VIVO_CELLS):
            raise ValueError(
                f"GSE203608 v1 metadata must cover {GSE203608_V1_CELLS} cells and "
                f"{GSE203608_V1_IN_VIVO_CELLS} in-vivo cells; got {gse203_v1_cells} and {gse203_in_vivo_cells}."
            )
    prim_bags, _prim_sub, prim_sidecar, prim_audit = preprocess_external_raw_libraries(
        raw_libs,
        aligner=aligner,
        gate_axis=gate_axis,
        lineage_gate_cfg=lin_cfg,
        subpop_cfg=sub_cfg,
        library_extra_metadata=lib_extra,
        use_exploratory_header_mask=False,
    )
    prim_idx = export_m6_external_bags_for_colab(
        root,
        prim_bags,
        stg_root / "primary",
        bag_sidecar_metadata=prim_sidecar,
        build_colab_archive=build_colab_archive,
        parity_ref_npz=parity_ref_npz,
        archive_path=stg_root / "m6_external_bundle.tar",
        register_provenance=register_provenance,
        provenance_inputs=prov_inputs,
        allow_non_canonical_test_overrides=allow_non_canonical_test_overrides,
    )

    libs_225 = [rl for rl in raw_libs if rl.cohort_id == "GSE225857"]
    sens_idx_rel: Optional[str] = None
    if libs_225:
        sens_bags, _sens_sub, sens_sidecar, _sens_aud = preprocess_external_raw_libraries(
            libs_225,
            aligner=aligner,
            gate_axis=gate_axis,
            lineage_gate_cfg=lin_cfg,
            subpop_cfg=sub_cfg,
            library_extra_metadata=lib_extra,
            use_exploratory_header_mask=True,
        )
        sens_idx = export_m6_external_bags_for_colab(
            root,
            sens_bags,
            stg_root / "exploratory_225857_union_header",
            bag_sidecar_metadata=sens_sidecar,
            default_mask_mode=MASK_MODE_EXPLORATORY_HEADER,
            build_colab_archive=False,
            register_provenance=register_provenance,
            provenance_inputs=prov_inputs,
            allow_non_canonical_test_overrides=allow_non_canonical_test_overrides,
        )
        sens_idx_rel = sens_idx.relative_to(root).as_posix()

    return {
        "schema_version": "2.7.0",
        "stage": STAGE_NAME,
        "n_raw_libraries_ingested": len(raw_libs),
        "primary_bags_index_rel": prim_idx.relative_to(root).as_posix(),
        "exploratory_225857_bags_index_rel": sens_idx_rel,
        "colab_bundle_tar_rel": (stg_root / "m6_external_bundle.tar").relative_to(root).as_posix() if build_colab_archive else None,
        "library_audit": prim_audit,
    }


def _score_frozen_lr_axes_on_external(
    frozen_lr_axes: Sequence[Mapping[str, Any]],
    *,
    primary_ext_bags_by_lineage: Mapping[str, Sequence[BagExpressionInput]],
    subpop_evals_by_bag_key: Mapping[str, BagSubpopEvaluation],
    hk200_genes: Sequence[str],
) -> pd.DataFrame:
    """Score frozen M5 L-R axes on primary Ext-E1 bags reusing `score_library_lr_axis_pair` & lesion-equal aggregation."""
    cols = [
        "axis_id",
        "sender_subpop",
        "receiver_subpop",
        "ligand_genes",
        "receptor_genes",
        "direction",
        "n_ext_e1_tumor_pairs",
        "n_ext_e1_quartets",
        "ext_mean_dt_aligned",
        "ext_nontie_concordance",
        "ext_sum_dt_q",
        "ext_sum_abs_dn_q",
        "role",
    ]
    if not frozen_lr_axes:
        return pd.DataFrame(columns=cols)

    by_lin_lib: Dict[Tuple[str, str], BagExpressionInput] = {}
    lib_meta: Dict[str, Tuple[str, str, str, str]] = {}
    for lin, blist in primary_ext_bags_by_lineage.items():
        for b in blist:
            if is_lr_measurement_valid_bag(b):
                by_lin_lib[(lin, b.library_uid)] = b
                lib_meta[b.library_uid] = (b.cohort_id, b.donor_uid, b.tissue_type, b.lesion_uid)

    rows: List[Dict[str, Any]] = []
    for ax in frozen_lr_axes:
        ax_id = str(ax["axis_id"])
        s_subpop = str(ax["sender_subpop"])
        r_subpop = str(ax["receiver_subpop"])
        s_lin = resolve_lineage_for_subpop(s_subpop)
        r_lin = resolve_lineage_for_subpop(r_subpop)
        lig_g = [str(g) for g in ax["ligand_genes"]]
        rec_g = [str(g) for g in ax["receptor_genes"]]
        dir_lr = int(ax["direction"])

        # Resolve replicate libraries within lesion_uid FIRST before (donor, tissue) mean!
        by_lesion: Dict[Tuple[str, str, str], List[float]] = {}
        for lib_uid, (_cid, d_uid, t_type, les_uid) in sorted(lib_meta.items()):
            sb = by_lin_lib.get((s_lin, lib_uid))
            rb = by_lin_lib.get((r_lin, lib_uid))
            if sb is None or rb is None:
                continue
            se = subpop_evals_by_bag_key.get(sb.bag_key)
            re_ev = subpop_evals_by_bag_key.get(rb.bag_key)
            if se is None or re_ev is None:
                continue
            sc_val = score_library_lr_axis_pair(
                sender_bag=sb,
                receiver_bag=rb,
                sender_eval=se,
                receiver_eval=re_ev,
                sender_subpop=s_subpop,
                receiver_subpop=r_subpop,
                ligand_genes=lig_g,
                receptor_genes=rec_g,
                hk200_genes=hk200_genes,
                axis_id=ax_id,
            )
            if math.isfinite(sc_val):
                les_k = les_uid if les_uid else lib_uid
                by_lesion.setdefault((d_uid, t_type, les_k), []).append(float(sc_val))

        by_dt: Dict[Tuple[str, str], List[float]] = {}
        for (d_uid, t_type, _les_k), vals in sorted(by_lesion.items()):
            by_dt.setdefault((d_uid, t_type), []).append(float(np.mean(vals)))
        means = {k: float(np.mean(v)) for k, v in by_dt.items() if v}

        donors = sorted({k[0] for k in means})
        dts: List[float] = []
        q_dt: List[float] = []
        q_dn: List[float] = []
        for d in donors:
            if (d, "PT") in means and (d, "LM") in means:
                dt_v = float(dir_lr) * (means[(d, "LM")] - means[(d, "PT")])
                dts.append(dt_v)
                if (d, "NC") in means and (d, "NL") in means:
                    q_dt.append(dt_v)
                    q_dn.append(float(dir_lr) * (means[(d, "NL")] - means[(d, "NC")]))
        nontie = [v for v in dts if abs(v) >= 1e-12]
        rows.append(
            {
                "axis_id": ax_id,
                "sender_subpop": s_subpop,
                "receiver_subpop": r_subpop,
                "ligand_genes": "+".join(lig_g),
                "receptor_genes": "+".join(rec_g),
                "direction": dir_lr,
                "n_ext_e1_tumor_pairs": len(dts),
                "n_ext_e1_quartets": len(q_dt),
                "ext_mean_dt_aligned": float(np.mean(dts)) if dts else float("nan"),
                "ext_nontie_concordance": (
                    float(sum(1 for v in nontie if v > 0.0)) / float(len(nontie)) if nontie else float("nan")
                ),
                "ext_sum_dt_q": float(np.sum(q_dt)) if q_dt else float("nan"),
                "ext_sum_abs_dn_q": float(np.sum(np.abs(q_dn))) if q_dt else float("nan"),
                "role": "EXPLORATORY_FROZEN_LR_EXT_E1",
            }
        )
    return pd.DataFrame(rows, columns=cols)


def _is_valid_nonzero_hex64(val: Any) -> bool:
    if not isinstance(val, str):
        return False
    s = val.strip().lower()
    if len(s) != 64 or set(s) == {"0"}:
        return False
    return all(ch in "0123456789abcdef" for ch in s)


def _verify_and_reconcile_scgpt_shard(
    *,
    scgpt_df: Optional[pd.DataFrame],
    scgpt_worker_report: Optional[Mapping[str, Any]],
    scgpt_parquet_path: Optional[Path],
    scgpt_bundle_tar_path: Optional[Path] = None,
    scgpt_parity_report_path: Optional[Path] = None,
    local_bundle_sha: Optional[str] = None,
    expected_lock_sha: str,
    expected_dep_man_sha: str,
    expected_bags_idx_sha: Optional[str],
    ok_scgpt_bundles: Sequence[Mapping[str, Any]],
    bags_by_lineage: Mapping[str, Sequence[BagExpressionInput]],
    repo_root: Path,
    allow_missing_scgpt_for_test: bool,
    allow_non_canonical_test_overrides: bool = False,
) -> pd.DataFrame:
    """Strictly verify scGPT worker report, archive/parity/parquet hashes, zero GSE335552, and exact `(bundle x bag)` coverage (`P0-04`)!"""
    if scgpt_df is not None and len(scgpt_df) > 0:
        bad_c = sorted(set(scgpt_df["cohort_id"].astype(str).tolist()) - M6_ALLOWED_EXTERNAL_COHORTS)
        if bad_c:
            raise RuntimeError(
                f"ANTI-LEAKAGE BLOCK: forbidden cohort(s) {bad_c} in precomputed scGPT predictions (GSE335552 forbidden)!"
            )

    if not ok_scgpt_bundles:
        if scgpt_df is not None and len(scgpt_df) > 0:
            raise ValueError(
                f"Refusing {len(scgpt_df)} unsigned scGPT prediction rows when 0 scGPT bundles are evaluable in deployed_models_manifest.json!"
            )
        if scgpt_parquet_path is not None and scgpt_parquet_path.is_file():
            disk_zero_df = pd.read_parquet(
                validate_path_access(scgpt_parquet_path, stage=STAGE_NAME, mode="rb", repo_root=repo_root)
            )
            if len(disk_zero_df) > 0:
                raise ValueError(
                    f"Refusing {len(disk_zero_df)} scGPT Parquet rows when 0 scGPT bundles are evaluable!"
                )
        return pd.DataFrame()

    total_expected_bags = sum(len(bags_by_lineage.get(str(b["lineage"]), ())) for b in ok_scgpt_bundles)
    if scgpt_worker_report is None or (scgpt_parquet_path is None and scgpt_df is None):
        if allow_missing_scgpt_for_test:
            return pd.DataFrame()
        raise ValueError(
            f"Canonical M6 has {len(ok_scgpt_bundles)} frozen scGPT bundles; BOTH --scgpt-predictions-parquet "
            "AND --scgpt-worker-report-json are mandatory!"
        )

    if scgpt_parquet_path is None or not Path(scgpt_parquet_path).is_file():
        raise ValueError(
            "Verified M6 scGPT import requires the physical scgpt_parquet_path on disk; "
            "refusing unverified in-memory precomputed_scgpt_predictions!"
        )

    if scgpt_worker_report.get("parity_overall_pass") is not True:
        raise ValueError("Refusing M6 scGPT shard: worker report parity_overall_pass is not True!")
    if scgpt_worker_report.get("gse335552_excluded") is not True:
        raise ValueError("Refusing M6 scGPT shard: worker report gse335552_excluded is not True!")
    if str(scgpt_worker_report.get("freeze_lock_sha256", "")) != expected_lock_sha:
        raise ValueError("Refusing M6 scGPT shard: freeze_lock_sha256 mismatch vs local FREEZE_LOCK.json!")
    if str(scgpt_worker_report.get("deployed_models_manifest_sha256", "")) != expected_dep_man_sha:
        raise ValueError("Refusing M6 scGPT shard: deployed_models_manifest_sha256 mismatch!")
    if expected_bags_idx_sha and str(scgpt_worker_report.get("external_bags_index_sha256", "")) != expected_bags_idx_sha:
        raise ValueError("Refusing M6 scGPT shard: external_bags_index_sha256 mismatch!")

    # Verify reported archive & parity report identities (`P0-04` + Mutation Survivor #5)!
    rep_bundle_sha = str(scgpt_worker_report.get("bundle_sha256", "")).strip()
    rep_parity_sha = str(scgpt_worker_report.get("parity_report_sha256", "")).strip()
    if not _is_valid_nonzero_hex64(rep_bundle_sha):
        raise ValueError(
            f"Refusing M6 scGPT shard: missing, zeroed, or invalid 64-hex bundle_sha256={rep_bundle_sha!r} in worker report!"
        )
    if not _is_valid_nonzero_hex64(rep_parity_sha):
        raise ValueError(
            f"Refusing M6 scGPT shard: missing, zeroed, or invalid 64-hex parity_report_sha256={rep_parity_sha!r} in worker report!"
        )

    eff_tar_p = (
        Path(scgpt_bundle_tar_path).resolve()
        if scgpt_bundle_tar_path is not None
        else (repo_root / "artifacts" / "m6_unsealed_staging" / "m6_external_bundle.tar").resolve()
    )
    if eff_tar_p.is_file():
        local_tar_sha = local_bundle_sha or _sha256_guarded(eff_tar_p, repo_root=repo_root, stage=STAGE_NAME)
        if rep_bundle_sha != local_tar_sha:
            raise ValueError(
                f"Refusing M6 scGPT shard: worker bundle_sha256={rep_bundle_sha} != local archive {local_tar_sha} ({eff_tar_p})!"
            )
    elif not allow_non_canonical_test_overrides:
        raise FileNotFoundError(
            f"Canonical M6 scGPT import requires local bundle archive at '{eff_tar_p}' to verify bundle_sha256!"
        )

    eff_par_p = (
        Path(scgpt_parity_report_path).resolve()
        if scgpt_parity_report_path is not None
        else (repo_root / "artifacts" / "m6_unsealed_staging" / "gpu_parity_report.json").resolve()
    )
    if eff_par_p.is_file():
        local_par_sha = _sha256_guarded(eff_par_p, repo_root=repo_root, stage=STAGE_NAME)
        if rep_parity_sha != local_par_sha:
            raise ValueError(
                f"Refusing M6 scGPT shard: worker parity_report_sha256={rep_parity_sha} != local parity report {local_par_sha} ({eff_par_p})!"
            )
        with guarded_open(eff_par_p, "rb", stage=STAGE_NAME, repo_root=repo_root, compute_sha256=False) as pfh:
            local_par_obj = json.loads(pfh.read().decode("utf-8"))
        if not allow_non_canonical_test_overrides and str(local_par_obj.get("device", "")).split(":", 1)[0] != "cuda":
            raise ValueError("Canonical M6 scGPT import requires a CUDA parity report.")
        if local_par_obj.get("overall_pass") is not True:
            raise ValueError("Refusing M6 scGPT shard: local parity report overall_pass is not True!")
        if str(local_par_obj.get("freeze_lock_sha256", "")) != expected_lock_sha:
            raise ValueError("Refusing M6 scGPT shard: local parity report freeze_lock_sha256 mismatch!")
        if str(local_par_obj.get("bundle_sha256", "")) != rep_bundle_sha:
            raise ValueError("Refusing M6 scGPT shard: local parity report bundle_sha256 != worker bundle_sha256!")
    elif not allow_non_canonical_test_overrides:
        raise FileNotFoundError(
            f"Canonical M6 scGPT import requires local parity report at '{eff_par_p}' to verify parity_report_sha256!"
        )

    # Verify Parquet SHA-256 AND consume the verified Parquet from disk directly (`P0-04`)!
    resolved_pq = validate_path_access(
        Path(scgpt_parquet_path).resolve(), stage=STAGE_NAME, mode="rb", repo_root=repo_root, compute_sha256=True
    )
    act_pq_sha = _sha256_guarded(resolved_pq, repo_root=repo_root, stage=STAGE_NAME)
    if str(scgpt_worker_report.get("predictions_parquet_sha256", "")) != act_pq_sha:
        raise ValueError(
            f"TAMPERED M6 scGPT SHARD: parquet sha={act_pq_sha} != report={scgpt_worker_report.get('predictions_parquet_sha256')!r}!"
        )
    verified_disk_df = pd.read_parquet(resolved_pq)
    if len(verified_disk_df) > 0:
        bad_c_disk = sorted(set(verified_disk_df["cohort_id"].astype(str).tolist()) - M6_ALLOWED_EXTERNAL_COHORTS)
        if bad_c_disk:
            raise RuntimeError(
                f"ANTI-LEAKAGE BLOCK: forbidden cohort(s) {bad_c_disk} in M6 scGPT Parquet (GSE335552 forbidden)!"
            )

    if scgpt_df is not None:
        if list(scgpt_df.columns) != list(verified_disk_df.columns) or len(scgpt_df) != len(verified_disk_df):
            raise ValueError(
                "In-memory precomputed_scgpt_predictions schema/row-count differs from verified scGPT Parquet on disk!"
            )
        if len(verified_disk_df) > 0:
            s_mem = pd.to_numeric(scgpt_df["s_bar"], errors="coerce").to_numpy(dtype=np.float64)
            s_dsk = pd.to_numeric(verified_disk_df["s_bar"], errors="coerce").to_numpy(dtype=np.float64)
            p_mem = pd.to_numeric(scgpt_df["p_T"], errors="coerce").to_numpy(dtype=np.float64)
            p_dsk = pd.to_numeric(verified_disk_df["p_T"], errors="coerce").to_numpy(dtype=np.float64)
            if not (
                np.allclose(s_mem, s_dsk, rtol=0.0, atol=1e-12, equal_nan=True)
                and np.allclose(p_mem, p_dsk, rtol=0.0, atol=1e-12, equal_nan=True)
                and list(scgpt_df["bag_key"].astype(str)) == list(verified_disk_df["bag_key"].astype(str))
            ):
                raise ValueError(
                    "TAMPERED IN-MEMORY M6 scGPT FRAME: precomputed_scgpt_predictions values differ from verified Parquet!"
                )
    scgpt_df = verified_disk_df

    expected_keys = {
        (
            str(b["protocol"]),
            str(b["representation"]),
            str(b["model_name"]),
            str(b["lineage"]),
            str(bag.bag_key),
        )
        for b in ok_scgpt_bundles
        for bag in bags_by_lineage.get(str(b["lineage"]), ())
    }
    if total_expected_bags == 0 and len(scgpt_df) == 0:
        return scgpt_df.copy()

    if len(scgpt_df) != len(expected_keys):
        raise ValueError(
            f"Incomplete or duplicate M6 scGPT shard: got {len(scgpt_df)} rows, expected exact {len(expected_keys)}!"
        )
    obs_keys = [
        (str(r.protocol), str(r.representation), str(r.model_name), str(r.lineage), str(r.bag_key))
        for r in scgpt_df.itertuples(index=False)
    ]
    if len(set(obs_keys)) != len(obs_keys):
        raise ValueError("Duplicate `(protocol, representation, model_name, lineage, bag_key)` rows in M6 scGPT shard!")
    if set(obs_keys) != expected_keys:
        missing = sorted(expected_keys - set(obs_keys))[:5]
        extra = sorted(set(obs_keys) - expected_keys)[:5]
        raise ValueError(f"M6 scGPT shard key mismatch: missing={missing}, unexpected={extra}!")

    return scgpt_df.copy()


def _verify_scgpt_protocol_shards(shards, *, frozen_protocols, bundle_tar, ok_bundles, repo_root, **checks):
    frames = []
    reports = {}
    tar_path = bundle_tar or repo_root / "artifacts" / "m6_unsealed_staging" / "m6_external_bundle.tar"
    local_bundle_sha = _sha256_guarded(tar_path, repo_root=repo_root)
    for parquet, report_path, parity_report in shards:
        with guarded_open(report_path, "rb", stage=STAGE_NAME, repo_root=repo_root, compute_sha256=True) as fh:
            report = json.load(fh)
        protocols = set(report.get("protocols", ()))
        if not protocols or not protocols <= frozen_protocols or protocols & reports.keys():
            raise ValueError(f"scGPT shard {report_path} has invalid or overlapping protocols: {sorted(protocols)}")
        if report.get("device", "").split(":", 1)[0] != "cuda":
            raise ValueError(f"scGPT protocol shard {report_path} requires CUDA inference")
        config = report.get("fp32_config", {})
        if config.get("cuda_matmul_allow_tf32") is not False or config.get("cudnn_allow_tf32") is not False:
            raise ValueError(f"scGPT protocol shard {report_path} requires TF32 disabled")
        frames.append(_verify_and_reconcile_scgpt_shard(
            scgpt_df=None,
            scgpt_worker_report=report,
            scgpt_parquet_path=parquet,
            scgpt_bundle_tar_path=tar_path,
            scgpt_parity_report_path=parity_report,
            local_bundle_sha=local_bundle_sha,
            ok_scgpt_bundles=[b for b in ok_bundles if b["protocol"] in protocols],
            repo_root=repo_root,
            **checks,
        ))
        reports.update(dict.fromkeys(protocols, report))
    if frozen_protocols != reports.keys():
        raise ValueError(f"Missing scGPT protocol shards: {sorted(frozen_protocols - reports.keys())}")
    return pd.concat(frames, ignore_index=True), reports


def _compute_m6_metric_job(job):
    frame, proto, kwargs = job
    with threadpool_limits(limits=1):
        result = compute_eight_dim_metrics(frame, **kwargs)
    result["protocol"] = proto
    return result


def evaluate_external_suite(
    repo_root: Path,
    *,
    bags_by_lineage: Mapping[str, Sequence[BagExpressionInput]],
    subpop_evals_by_bag_key: Mapping[str, BagSubpopEvaluation],
    bag_sidecar_metadata: Optional[Mapping[str, Mapping[str, Any]]] = None,
    exploratory_225857_bags_by_lineage: Optional[Mapping[str, Sequence[BagExpressionInput]]] = None,
    exploratory_225857_subpop_evals: Optional[Mapping[str, BagSubpopEvaluation]] = None,
    exploratory_225857_sidecar_metadata: Optional[Mapping[str, Mapping[str, Any]]] = None,
    precomputed_scgpt_predictions: Optional[pd.DataFrame] = None,
    scgpt_worker_report: Optional[Mapping[str, Any]] = None,
    scgpt_worker_report_source: Optional[Path] = None,
    scgpt_parquet_path: Optional[Path] = None,
    scgpt_bundle_tar_path: Optional[Path] = None,
    scgpt_parity_report_path: Optional[Path] = None,
    scgpt_protocol_shards: Sequence[Tuple[Path, Path, Path]] = (),
    primary_bags_index_path: Optional[Path] = None,
    exploratory_225857_bags_index_path: Optional[Path] = None,
    external_bags_index_sha256: Optional[str] = None,
    nonmet_315534_donor_uids: Optional[FrozenSet[str]] = None,
    chemo_178318_donor_uids: Optional[FrozenSet[str]] = None,
    gse178318_clinical_records: Optional[Sequence[Mapping[str, Any]]] = None,
    gse245552_clinical_records: Optional[Sequence[Mapping[str, Any]]] = None,
    organ_code_by_library: Optional[Mapping[str, str]] = None,
    stimulation_by_library: Optional[Mapping[str, str]] = None,
    extra_provenance_inputs: Sequence[Path] = (),
    output_dir: Optional[Path] = None,
    n_boot: int = DEFAULT_CANONICAL_BOOT,
    n_workers: int = 1,
    register_provenance: bool = True,
    allow_non_canonical_test_overrides: bool = False,
    allow_missing_scgpt_for_test: bool = False,
) -> Dict[str, Any]:
    """Execute complete M6 external confirmation, branched waterfall, neutral evidence tree, C1-C3 & 8-dim evaluation."""
    if n_workers < 1:
        raise ValueError("n_workers must be >= 1")
    if scgpt_protocol_shards and any(value is not None for value in (
        precomputed_scgpt_predictions, scgpt_worker_report, scgpt_worker_report_source,
        scgpt_parquet_path, scgpt_parity_report_path,
    )):
        raise ValueError("Use either scGPT protocol shards or single-worker inputs")
    t_start = time.perf_counter()
    root = repo_root.resolve()
    canonical_out_dir = (root / "artifacts" / "m6").resolve()
    out_dir = canonical_out_dir if output_dir is None else Path(output_dir).resolve()
    if not out_dir.is_relative_to(root):
        raise ValueError(f"M6 output_dir must reside inside repo_root={root}, got {out_dir}")

    # 0. Guard canonical artifacts/m6/ against non-canonical overrides (`P1-01`)!
    active_overrides: List[str] = []
    if out_dir != canonical_out_dir:
        active_overrides.append("custom_output_dir")
        protected_dirs = ("m0", "m1", "m2", "m3", "m4", "m5", "m6_unsealed_staging", "m7", "m8", "v2_cache")
        if any(out_dir.is_relative_to(root / "artifacts" / name) for name in protected_dirs):
            raise ValueError(f"M6 evaluation output_dir overlaps another stage or the staging area: {out_dir}")
    if int(n_boot) != DEFAULT_CANONICAL_BOOT:
        active_overrides.append(f"n_boot={n_boot}")
    if int(n_boot) <= 0:
        raise ValueError(f"M6 n_boot must be positive (canonical=10000), got {n_boot}!")
    if not register_provenance:
        active_overrides.append("register_provenance=False")
    if allow_missing_scgpt_for_test:
        active_overrides.append("allow_missing_scgpt_for_test=True")
    if allow_non_canonical_test_overrides:
        active_overrides.append("allow_non_canonical_test_overrides=True")

    if active_overrides:
        if not allow_non_canonical_test_overrides:
            raise ValueError(
                f"Non-canonical M6 overrides {active_overrides} require allow_non_canonical_test_overrides=True "
                "and a non-canonical output_dir!"
            )
        if out_dir == canonical_out_dir or out_dir.is_relative_to(canonical_out_dir):
            raise ValueError(
                f"Refusing to write non-canonical M6 run ({active_overrides}) into canonical '{canonical_out_dir}'!"
            )

    # 1. MANDATORY OS sandbox + cryptographic FREEZE_LOCK + bound gating input check BEFORE ANY read!
    sb_info = assert_stage_sandbox_active(STAGE_NAME, repo_root=root)
    freeze_lock = validate_freeze_lock(root)
    verify_m6_unsealing_bound_inputs(
        root,
        freeze_lock,
        stage=STAGE_NAME,
        require_all_canonical_gating_files=not allow_non_canonical_test_overrides,
    )
    configure_deterministic_fp32()

    canonical_staging_root = (root / "artifacts" / "m6_unsealed_staging").resolve()
    canonical_primary_idx = (canonical_staging_root / "primary" / "m6_external_bags_index.parquet").resolve()
    resolved_prim_idx: Optional[Path] = Path(primary_bags_index_path).resolve() if primary_bags_index_path is not None else None
    if resolved_prim_idx is not None and not resolved_prim_idx.is_relative_to(canonical_staging_root):
        raise ValueError(
            f"STAGE ISOLATION BLOCK: primary_bags_index_path='{resolved_prim_idx}' must reside under '{canonical_staging_root}'!"
        )
    if not active_overrides:
        if resolved_prim_idx is None or resolved_prim_idx != canonical_primary_idx:
            raise ValueError(
                f"Canonical M6 evaluation (`P0-09`) requires primary external bags index at '{canonical_primary_idx}', "
                f"got {resolved_prim_idx}!"
            )

    primary_index_sha = None
    if resolved_prim_idx is not None:
        primary_index_sha = _sha256_guarded(resolved_prim_idx, repo_root=root, stage=STAGE_NAME)
        if external_bags_index_sha256 is not None and primary_index_sha != external_bags_index_sha256:
            raise ValueError("M6 primary external bags index SHA-256 mismatch.")

    # Verify prior raw-to-bag preparation provenance on canonical evaluation (`P1-02`)!
    if not active_overrides:
        prep_dag = ProvenanceDAG(root)
        staged_indexes = [resolved_prim_idx]
        if exploratory_225857_bags_index_path is not None:
            staged_indexes.append(Path(exploratory_225857_bags_index_path).resolve())
        for sf in staged_indexes:
            if not sf.is_relative_to(canonical_staging_root):
                raise ValueError(f"Prepared M6 index escapes the staging area: {sf}")
            rel_sf = sf.relative_to(root).as_posix()
            node_sf = prep_dag.nodes.get(rel_sf)
            if node_sf is None or node_sf.get("stage") != STAGE_NAME:
                raise ValueError(
                    f"Missing M6 preparation provenance node in ProvenanceDAG for staged artifact '{rel_sf}' (`P1-02`)!"
                )
            act_sf_sha = primary_index_sha if sf == resolved_prim_idx else _sha256_guarded(sf, repo_root=root, stage=STAGE_NAME)
            if str(node_sf.get("sha256", "")) != act_sf_sha:
                raise ValueError(
                    f"Staged M6 artifact SHA-256 drift vs ProvenanceDAG on '{rel_sf}': "
                    f"disk={act_sf_sha} != dag={node_sf.get('sha256')!r}!"
                )
            if not isinstance(node_sf.get("inputs"), list) or len(node_sf["inputs"]) == 0:
                raise ValueError(
                    f"Staged M6 artifact '{rel_sf}' has zero raw-input provenance edges in ProvenanceDAG (`P1-02`)!"
                )
            recorded_inputs = {item["path"]: item["sha256"] for item in node_sf["inputs"]}
            with guarded_open(sf, "rb", stage=STAGE_NAME, repo_root=root) as fh:
                members = pd.read_parquet(fh, columns=["meta_rel_path", "matrix_rel_path"])
            for rel in sorted(set(members["meta_rel_path"]) | set(members["matrix_rel_path"])):
                member = _resolve_contained_rel_path(rel, repo_root=root, allowed_parent=sf.parent, label="prepared bag member")
                member_node = prep_dag.nodes.get(rel)
                if not member_node or member_node.get("stage") != STAGE_NAME or not member_node.get("inputs"):
                    raise ValueError(f"Missing M6 preparation provenance for staged bag member '{rel}'.")
                if _sha256_guarded(member, repo_root=root, stage=STAGE_NAME) != recorded_inputs.get(rel) or (
                    member_node.get("sha256") != recorded_inputs.get(rel)
                ):
                    raise ValueError(f"Staged M6 bag member SHA-256 drift vs preparation provenance on '{rel}'.")

    # Validate output targets BEFORE mkdir()!
    sum_p = out_dir / "m6_summary_report.json"
    preds_pq = out_dir / "m6_external_predictions.parquet"
    validate_path_access(sum_p, stage=STAGE_NAME, mode="wb", repo_root=root)
    validate_path_access(preds_pq, stage=STAGE_NAME, mode="wb", repo_root=root)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 2. Load frozen M5 & M0 manifests strictly via guarded_open
    cand_p = (root / "artifacts" / "m5" / "nominated_candidates.json").resolve()
    lr_p = (root / "artifacts" / "m5" / "frozen_lr_family.json").resolve()
    dep_p = (root / "artifacts" / "m5" / "deployed_models_manifest.json").resolve()
    m0_p = (root / "artifacts" / "m0" / "external_feasibility_gate.json").resolve()
    lock_p = (root / "artifacts" / "m5" / "FREEZE_LOCK.json").resolve()
    subpop_cfg_p = (root / "configs" / "frozen_subpop_gates.yaml").resolve()
    lineage_cfg_p = (root / "configs" / "frozen_lineage_gate.yaml").resolve()
    gate_axis_p = (root / "configs" / "gate_axis_g_gate.txt").resolve()
    gse245_clin_p = (root / "src" / "crlm_v2" / "splits" / "gse245552_clinical_samples.json").resolve()

    lock_sha = _sha256_guarded(lock_p, repo_root=root, stage=STAGE_NAME)
    dep_man_sha = _sha256_guarded(dep_p, repo_root=root, stage=STAGE_NAME)

    with guarded_open(cand_p, "rb", stage=STAGE_NAME, repo_root=root, compute_sha256=True) as fh:
        cand_manifest = json.loads(fh.read().decode("utf-8"))
    with guarded_open(lr_p, "rb", stage=STAGE_NAME, repo_root=root, compute_sha256=True) as fh:
        lr_manifest = json.loads(fh.read().decode("utf-8"))
    with guarded_open(dep_p, "rb", stage=STAGE_NAME, repo_root=root, compute_sha256=True) as fh:
        dep_manifest = json.loads(fh.read().decode("utf-8"))
    with guarded_open(m0_p, "rb", stage=STAGE_NAME, repo_root=root, compute_sha256=True) as fh:
        m0_gate = json.loads(fh.read().decode("utf-8"))
    subpop_cfg = load_frozen_subpop_gates_config(subpop_cfg_p, stage=STAGE_NAME, repo_root=root)

    m0_gov = _parse_m0_external_governance(m0_gate)
    level1_reachable: bool = bool(m0_gov["level1_reachable"])
    traceable_225_canon: FrozenSet[str] = m0_gov["traceable_canon_set_225"]

    # Derive GSE315534 non-metastatic CRC PTs (P4, P5, P6) directly from M0 (+ any explicit caller additions)
    nonmet_315_canon = set(m0_gov["nonmet_315_canon"])
    if nonmet_315534_donor_uids:
        for d in nonmet_315534_donor_uids:
            ds = str(d)
            nonmet_315_canon.add(m0_gov["alias_to_canonical_315"].get(ds, ds if ds.startswith("GSE315534::") else f"GSE315534::{ds}"))
    nonmet_315 = frozenset(nonmet_315_canon)

    gse245_clin_loaded: List[Dict[str, Any]] = list(gse245552_clinical_records) if gse245552_clinical_records is not None else []
    extra_read_inputs: List[Path] = [Path(p).resolve() for p in extra_provenance_inputs]
    if not gse245_clin_loaded and gse245_clin_p.is_file():
        with guarded_open(gse245_clin_p, "rb", stage=STAGE_NAME, repo_root=root, compute_sha256=True) as fh:
            raw_245 = json.loads(fh.read().decode("utf-8"))
        seen_d: set[str] = set()
        for samp in raw_245.get("samples", []):
            d_key = str(samp.get("donor", ""))
            if d_key and d_key not in seen_d:
                seen_d.add(d_key)
                gse245_clin_loaded.append(
                    {
                        "donor_uid": f"GSE245552::{d_key}",
                        "age": samp.get("age", ""),
                        "sex": samp.get("sex", ""),
                        "primary_site": samp.get("primary_site", ""),
                    }
                )
        extra_read_inputs.append(gse245_clin_p)

    # 3. Canonicalize & validate ALL bags + sidecar metadata (strictly blocking GSE335552 & union-header as primary!)
    sidecars_in = bag_sidecar_metadata or {}
    organ_map_in = organ_code_by_library or {}
    stim_map_in = stimulation_by_library or {}

    canon_bags_by_lin: Dict[str, List[BagExpressionInput]] = {lin: [] for lin in CANONICAL_LINEAGES}
    canon_subpops: Dict[str, BagSubpopEvaluation] = {}
    canon_sidecars: Dict[str, Dict[str, Any]] = {}
    canon_traceable_by_key: Dict[str, bool] = {}
    orig_bag_key_to_canon: Dict[str, BagExpressionInput] = {}
    all_seen_cohorts: set[str] = set()
    code_obs_225: Dict[str, List[str]] = {}

    for lin in CANONICAL_LINEAGES:
        for orig_bag in bags_by_lineage.get(lin, ()):
            if orig_bag.cohort_id in M7_ONLY_EXTERNAL_COHORTS or orig_bag.cohort_id not in M6_ALLOWED_EXTERNAL_COHORTS:
                raise RuntimeError(
                    f"ANTI-LEAKAGE BLOCK: forbidden cohort {orig_bag.cohort_id!r} passed into M6 evaluation!"
                )
            all_seen_cohorts.add(orig_bag.cohort_id)
            b_meta = dict(sidecars_in.get(orig_bag.bag_key, {}))

            # Enforce primary mask_mode policy on GSE225857 (union-header or missing mask_mode CANNOT enter primary!)
            if orig_bag.cohort_id == "GSE225857":
                mm = str(
                    b_meta.get("mask_mode")
                    or (MASK_MODE_CONSERVATIVE_NONZERO if allow_non_canonical_test_overrides else "")
                )
                if mm != MASK_MODE_CONSERVATIVE_NONZERO:
                    raise ValueError(
                        f"PRIMARY MASK POLICY VIOLATION on GSE225857 bag '{orig_bag.bag_key}': "
                        f"got mask_mode={mm!r}, required '{MASK_MODE_CONSERVATIVE_NONZERO}'!"
                    )
                raw_short = str(orig_bag.donor_uid).split("::")[-1]
                code_obs_225.setdefault(raw_short, []).append(orig_bag.tissue_type)

            # Enforce E-MTAB-11536 organ_code & stimulation_condition metadata!
            org_c = str(b_meta.get("organ_code") or organ_map_in.get(orig_bag.library_uid, ""))
            stim_c = str(b_meta.get("stimulation_condition") or stim_map_in.get(orig_bag.library_uid, ""))
            if orig_bag.cohort_id == "E-MTAB-11536":
                if not stim_c:
                    raise ValueError(
                        f"E-MTAB-11536 bag '{orig_bag.bag_key}' missing explicit stimulation_condition metadata!"
                    )
                if stim_c.strip().lower() == "unstimulated" and org_c not in EMTAB_REQUIRED_ORGANS:
                    raise ValueError(
                        f"E-MTAB-11536 unstimulated bag '{orig_bag.bag_key}' missing valid organ_code in {EMTAB_REQUIRED_ORGANS}: {org_c!r}"
                    )
            else:
                if not org_c:
                    org_c = orig_bag.tissue_type
                if not stim_c:
                    stim_c = "unstimulated"

            # Enforce GSE203608 mandatory v1 / in-vivo / MSS metadata (`P1-08`) & block GSE298084 PBMC!
            if orig_bag.cohort_id == "GSE203608":
                ann_v = str(b_meta.get("annotation_version", "")).strip()
                st_v = str(b_meta.get("sample_type", "")).strip()
                if ann_v != GSE203608_REQUIRED_VERSION:
                    raise ValueError(
                        f"GSE203608 bag '{orig_bag.bag_key}' missing or violates v1 annotation lock: {ann_v!r}!"
                    )
                if st_v not in GSE203608_ALLOWED_SAMPLE_TYPES:
                    raise ValueError(
                        f"GSE203608 bag '{orig_bag.bag_key}' missing or non-in-vivo sample_type={st_v!r}!"
                    )
                if "is_mss_pair" not in b_meta or not isinstance(b_meta["is_mss_pair"], bool):
                    raise ValueError(
                        f"GSE203608 bag '{orig_bag.bag_key}' missing explicit boolean 'is_mss_pair' metadata!"
                    )
            if orig_bag.cohort_id == "GSE298084":
                if "pbmc" in org_c.lower() or "pbmc" in orig_bag.tissue_type.lower() or "pbmc" in orig_bag.library_uid.lower():
                    raise ValueError(f"GSE298084 PBMC bag '{orig_bag.bag_key}' forbidden in M6 peritumoral evaluation!")

            orig_ev = subpop_evals_by_bag_key.get(orig_bag.bag_key)
            c_bag, c_ev, is_tr = _canonicalize_bag_and_subpop_donor_uid(
                orig_bag, orig_ev, m0_gov, sidecar_meta=b_meta
            )
            canon_bags_by_lin[lin].append(c_bag)
            if c_ev is not None:
                canon_subpops[c_bag.bag_key] = c_ev
            canon_sidecars[c_bag.bag_key] = {
                **b_meta,
                "organ_code": org_c,
                "stimulation_condition": stim_c,
                "mask_mode": str(b_meta.get("mask_mode") or (MASK_MODE_RAW_FEATURES if c_bag.cohort_id == "GSE315534" else MASK_MODE_CONSERVATIVE_NONZERO)),
            }
            canon_traceable_by_key[c_bag.bag_key] = is_tr
            orig_bag_key_to_canon[orig_bag.bag_key] = c_bag
            orig_bag_key_to_canon[c_bag.bag_key] = c_bag

    # Enforce canonical 6-cohort physical roster completeness (`P0-10`)!
    total_physical_bags = sum(len(canon_bags_by_lin[lin]) for lin in CANONICAL_LINEAGES)
    if not active_overrides:
        if total_physical_bags == 0:
            raise ValueError("Canonical M6 evaluation received zero external bags (`P0-10`)!")
        missing_ext_cohorts = sorted(set(M6_ALLOWED_EXTERNAL_COHORTS) - all_seen_cohorts)
        if missing_ext_cohorts:
            raise ValueError(
                f"Canonical M6 evaluation requires all 6 external cohorts {sorted(M6_ALLOWED_EXTERNAL_COHORTS)}; "
                f"missing {missing_ext_cohorts} (`P0-10`)!"
            )
        # Reconcile documented 4 MSS tumor pairs on GSE203608 (`P1-08`)
        mss_tissues_by_203: Dict[str, set[str]] = {}
        for lin in CANONICAL_LINEAGES:
            for cb in canon_bags_by_lin[lin]:
                if cb.cohort_id == "GSE203608" and bool(canon_sidecars[cb.bag_key].get("is_mss_pair", False)):
                    mss_tissues_by_203.setdefault(cb.donor_uid, set()).add(cb.tissue_type)
        mss_pair_donors_203 = sorted(d for d, ts in mss_tissues_by_203.items() if {"PT", "LM"}.issubset(ts))
        if len(mss_pair_donors_203) != 4:
            raise ValueError(
                f"Canonical GSE203608 requires exact 4 documented MSS PT-LM pair donors (`P1-08`), "
                f"got {len(mss_pair_donors_203)} ({mss_pair_donors_203})!"
            )

    # Build GSE225857 code-level descriptive audit table (retaining excluded s0816!)
    code_desc_rows: List[Dict[str, Any]] = []
    for crec in m0_gov["code_records_225"]:
        sc = str(crec["sample_code"])
        cid = str(crec["clinical_patient_id"])
        obs_t = sorted(set(code_obs_225.get(sc, []) + (code_obs_225.get(cid, []) if cid else [])))
        n_b = len(code_obs_225.get(sc, [])) + (len(code_obs_225.get(cid, [])) if (cid and cid != sc) else 0)
        code_desc_rows.append(
            {
                "sample_code": sc,
                "classification": str(crec["classification"]),
                "clinical_patient_id": cid,
                "included_in_primary": bool(crec["included_in_primary"]),
                "n_bags_observed": n_b,
                "tissues_observed": ";".join(obs_t),
            }
        )

    # Reconcile exploratory union-header GSE225857 index against primary GSE225857 physical libraries (`P0-06`)!
    has_225_primary = "GSE225857" in all_seen_cohorts
    if has_225_primary:
        if exploratory_225857_bags_by_lineage is None:
            if not active_overrides:
                raise ValueError(
                    "Canonical M6 evaluation with GSE225857 requires --exploratory-225857-bags-index "
                    "(EXPLORATORY_ONLY_ASSUME_HEADER_MEASURED) so the union-header sensitivity table is populated!"
                )
        else:
            exp_sc_check = exploratory_225857_sidecar_metadata or {}
            for lin in CANONICAL_LINEAGES:
                prim_225_libs = {
                    b.library_uid for b in bags_by_lineage.get(lin, ()) if b.cohort_id == "GSE225857"
                }
                exp_225_items = [
                    eb for eb in exploratory_225857_bags_by_lineage.get(lin, ()) if eb.cohort_id == "GSE225857"
                ]
                exp_225_libs = {eb.library_uid for eb in exp_225_items}
                if exp_225_libs != prim_225_libs:
                    raise ValueError(
                        f"GSE225857 exploratory union-header index mismatch vs primary physical libraries on lineage={lin!r} (`P0-06`): "
                        f"primary_n={len(prim_225_libs)}, exploratory_n={len(exp_225_libs)}!"
                    )
                for eb in exp_225_items:
                    eb_mm = str(exp_sc_check.get(eb.bag_key, {}).get("mask_mode", ""))
                    if eb_mm != MASK_MODE_EXPLORATORY_HEADER:
                        raise ValueError(
                            f"Exploratory GSE225857 bag '{eb.bag_key}' missing mandatory '{MASK_MODE_EXPLORATORY_HEADER}' "
                            f"(got {eb_mm!r})!"
                        )

    # 4. Evaluate frozen M5 candidates (0-3) on Ext-E1a (GSE315534 3 CRLM) & Ext-E1b (traceable GSE225857)
    candidates = cand_manifest.get("candidates", [])
    hk200_man = cand_manifest.get("hk200_genes") or None
    hk400_man = cand_manifest.get("hk400_genes") or None

    waterfalls: List[BranchedWaterfallResult] = []
    family_inputs: List[Dict[str, Any]] = []
    hk400_sens_inputs: List[Dict[str, Any]] = []
    union_header_sens_rows: List[Dict[str, Any]] = []

    clin_315 = m0_gov["clin_315"]
    clin_225 = m0_gov["clin_225"]
    tr_225 = m0_gov["traceable_225"]

    for cand in candidates:
        lin = str(cand["lineage"])
        cid = str(cand["candidate_id"])
        pid = str(cand["program_id"])
        sp_enum = str(cand["subpop_enum"])
        direction = int(cand["direction"])
        lin_bags = list(canon_bags_by_lin.get(lin, ()))

        # Fail-CLOSED positive sampling-event filtering (`P0-05`):
        # - GSE315534: positive CRLM roster (P1, P2, P3) AND M0-verified tissue
        # - GSE225857: M0 TRACEABLE_UNIQUE patient AND M0-verified immune tissue/cartridge
        crlm_315_canon = m0_gov["crlm_315_canon"]
        ext_e1a_bags = [
            b
            for b in lin_bags
            if b.cohort_id == "GSE315534"
            and b.donor_uid in crlm_315_canon
            and bool(canon_traceable_by_key.get(b.bag_key, False))
        ]
        ext_e1b_bags = [
            b
            for b in lin_bags
            if b.cohort_id == "GSE225857"
            and b.donor_uid in traceable_225_canon
            and bool(canon_traceable_by_key.get(b.bag_key, False))
        ]

        b_315 = score_frozen_candidate_on_external_bags(
            candidate=cand,
            lineage_bags=ext_e1a_bags,
            subpop_evals_by_bag_key=canon_subpops,
            hk200_genes=hk200_man,
            hk400_genes=hk400_man,
            mask_policy=MASK_MODE_RAW_FEATURES,
        )
        b_225 = score_frozen_candidate_on_external_bags(
            candidate=cand,
            lineage_bags=ext_e1b_bags,
            subpop_evals_by_bag_key=canon_subpops,
            hk200_genes=hk200_man,
            hk400_genes=hk400_man,
            mask_policy=MASK_MODE_CONSERVATIVE_NONZERO,
        )

        wf_315 = build_branched_waterfall_from_lesions(
            candidate_id=cid,
            program_id=pid,
            lineage=lin,
            subpop_enum=sp_enum,
            direction=direction,
            cohort_scope="GSE315534",
            clinical_counts=clin_315,
            traceable_counts=clin_315,
            lineage_bags=ext_e1a_bags,
            lesion_scores=b_315.primary_lesion_scores,
        )
        wf_225 = build_branched_waterfall_from_lesions(
            candidate_id=cid,
            program_id=pid,
            lineage=lin,
            subpop_enum=sp_enum,
            direction=direction,
            cohort_scope="GSE225857",
            clinical_counts=clin_225,
            traceable_counts=tr_225,
            lineage_bags=ext_e1b_bags,
            lesion_scores=b_225.primary_lesion_scores,
        )
        wf_pool = build_branched_waterfall_from_lesions(
            candidate_id=cid,
            program_id=pid,
            lineage=lin,
            subpop_enum=sp_enum,
            direction=direction,
            cohort_scope="EXT_E1_POOLED",
            clinical_counts={
                k: clin_315[k] + clin_225[k] for k in ("donors", "tumor_pairs", "quartets", "donor_tissues")
            },
            traceable_counts={
                k: clin_315[k] + tr_225[k] for k in ("donors", "tumor_pairs", "quartets", "donor_tissues")
            },
            lineage_bags=[*ext_e1a_bags, *ext_e1b_bags],
            lesion_scores=[*b_315.primary_lesion_scores, *b_225.primary_lesion_scores],
        )
        waterfalls.extend([wf_315, wf_225, wf_pool])

        aux_tags: List[str] = ["Dev_M3_Bound"]
        for aux_cid in ("GSE178318", "GSE203608", "GSE298084"):
            aux_bags = [b for b in lin_bags if b.cohort_id == aux_cid]
            if aux_bags:
                b_aux = score_frozen_candidate_on_external_bags(
                    candidate=cand,
                    lineage_bags=aux_bags,
                    subpop_evals_by_bag_key=canon_subpops,
                    hk200_genes=hk200_man,
                    hk400_genes=hk400_man,
                )
                aux_dts = list(b_aux.primary_patient_agg["tumor_pair_dt"].values())
                if aux_dts:
                    aux_tags.append(f"{aux_cid}:n={len(aux_dts)},mean={float(np.mean(aux_dts)):.4f}")

        family_inputs.append(
            {
                "candidate_id": cid,
                "program_id": pid,
                "lineage": lin,
                "subpop_enum": sp_enum,
                "is_lineage_all": bool(b_315.is_lineage_all),
                "delta_prop_identically_zero": bool(b_315.delta_prop_identically_zero),
                "scientific_boundary_note": str(b_315.scientific_boundary_note),
                "level1_structurally_reachable": level1_reachable,
                "source1_deltas": list(wf_315.branch_a_all_pair_deltas),
                "source2_deltas": list(wf_225.branch_a_all_pair_deltas),
                "q_dt": list(wf_pool.branch_b_q_dt),
                "q_dn": list(wf_pool.branch_b_q_dn),
                "known_225857_lit_dir": bool(cand.get("known_225857_lit_dir", False)),
                "aux_support": ";".join(aux_tags),
            }
        )

        s1_h4 = list(b_315.sensitivity_patient_agg["tumor_pair_dt"].values())
        s2_h4 = list(b_225.sensitivity_patient_agg["tumor_pair_dt"].values())
        q_h4_donors = b_225.sensitivity_patient_agg["quartet_donors"]
        hk400_sens_inputs.append(
            {
                "candidate_id": cid,
                "program_id": pid,
                "lineage": lin,
                "subpop_enum": sp_enum,
                "is_lineage_all": bool(b_315.is_lineage_all),
                "delta_prop_identically_zero": bool(b_315.delta_prop_identically_zero),
                "scientific_boundary_note": str(b_315.scientific_boundary_note),
                "level1_structurally_reachable": level1_reachable,
                "source1_deltas": s1_h4,
                "source2_deltas": s2_h4,
                "q_dt": [b_225.sensitivity_patient_agg["tumor_pair_dt"][d] for d in q_h4_donors],
                "q_dn": [b_225.sensitivity_patient_agg["normal_pair_dn"][d] for d in q_h4_donors],
                "known_225857_lit_dir": bool(cand.get("known_225857_lit_dir", False)),
                "aux_support": "SENSITIVITY_HK400",
            }
        )

        # GSE225857 union-header exploratory sensitivity (strictly verifies EXPLORATORY_ONLY_ASSUME_HEADER_MEASURED!)
        if exploratory_225857_bags_by_lineage is not None and exploratory_225857_subpop_evals is not None:
            exp_sidecars = exploratory_225857_sidecar_metadata or {}
            exp_225_bags: List[BagExpressionInput] = []
            exp_225_subpops: Dict[str, BagSubpopEvaluation] = {}
            for eb in exploratory_225857_bags_by_lineage.get(lin, ()):
                if eb.cohort_id != "GSE225857":
                    continue
                eb_sc = exp_sidecars.get(eb.bag_key, {})
                emm = str(eb_sc.get("mask_mode", ""))
                if emm != MASK_MODE_EXPLORATORY_HEADER:
                    raise ValueError(
                        f"Exploratory GSE225857 bag '{eb.bag_key}' must carry mask_mode='{MASK_MODE_EXPLORATORY_HEADER}', got {emm!r}!"
                    )
                ceb, cev, ctr = _canonicalize_bag_and_subpop_donor_uid(
                    eb, exploratory_225857_subpop_evals.get(eb.bag_key), m0_gov, sidecar_meta=eb_sc
                )
                if ctr and ceb.donor_uid in traceable_225_canon:
                    exp_225_bags.append(ceb)
                    if cev is not None:
                        exp_225_subpops[ceb.bag_key] = cev

            b_exp = score_frozen_candidate_on_external_bags(
                candidate=cand,
                lineage_bags=exp_225_bags,
                subpop_evals_by_bag_key=exp_225_subpops,
                hk200_genes=hk200_man,
                hk400_genes=hk400_man,
                mask_policy=MASK_MODE_EXPLORATORY_HEADER,
            )
            dts_e = list(b_exp.primary_patient_agg["tumor_pair_dt"].values())
            union_header_sens_rows.append(
                {
                    "candidate_id": cid,
                    "program_id": pid,
                    "lineage": lin,
                    "subpop_enum": sp_enum,
                    "mask_policy": MASK_MODE_EXPLORATORY_HEADER,
                    "eligible_for_level1": False,
                    "n_pairs_225857": len(dts_e),
                    "n_quartets_225857": len(b_exp.primary_patient_agg["quartet_donors"]),
                    "mean_dt_225857": float(np.mean(dts_e)) if dts_e else float("nan"),
                }
            )

    adjudications = adjudicate_candidate_family(family_inputs, level1_structurally_reachable=level1_reachable)
    hk400_adjudications = adjudicate_candidate_family(hk400_sens_inputs, level1_structurally_reachable=level1_reachable)

    primary_ext_e1_bags: Dict[str, List[BagExpressionInput]] = {lin: [] for lin in CANONICAL_LINEAGES}
    crlm_315_pos = m0_gov["crlm_315_canon"]
    for lin in CANONICAL_LINEAGES:
        for b in canon_bags_by_lin.get(lin, ()):
            if (
                b.cohort_id == "GSE315534"
                and b.donor_uid in crlm_315_pos
                and bool(canon_traceable_by_key.get(b.bag_key, False))
            ):
                primary_ext_e1_bags[lin].append(b)
            elif (
                b.cohort_id == "GSE225857"
                and b.donor_uid in traceable_225_canon
                and bool(canon_traceable_by_key.get(b.bag_key, False))
            ):
                primary_ext_e1_bags[lin].append(b)

    decomp_df = build_external_subpop_decomposition_table(
        candidates=candidates,
        lineage_bags_by_lineage=primary_ext_e1_bags,
        subpop_evals_by_bag_key=canon_subpops,
        hk200_genes=hk200_man,
        hk400_genes=hk400_man,
        panel_mode=PANEL_MODE_PRIMARY_HK200,
        allowed_donor_uids_by_cohort={"GSE225857": traceable_225_canon},
        subpop_cfg=subpop_cfg,
    )
    patient_contrasts_df = build_patient_level_state_prop_contrasts_table(
        candidates=candidates,
        lineage_bags_by_lineage=primary_ext_e1_bags,
        subpop_evals_by_bag_key=canon_subpops,
        hk200_genes=hk200_man,
        hk400_genes=hk400_man,
        panel_modes=(PANEL_MODE_PRIMARY_HK200, PANEL_MODE_SENSITIVITY_HK400),
        allowed_donor_uids_by_cohort={"GSE225857": traceable_225_canon},
    )
    frozen_lr_ext_df = _score_frozen_lr_axes_on_external(
        lr_manifest.get("axes", []),
        primary_ext_bags_by_lineage=primary_ext_e1_bags,
        subpop_evals_by_bag_key=canon_subpops,
        hk200_genes=cand_manifest.get("hk200_genes", []),
    )

    # 5. Run deployed M5 PCA-32 models locally + reconcile verified scGPT-512 predictions
    ok_scgpt_bundles = [
        b
        for b in dep_manifest.get("bundles", [])
        if str(b.get("status")) == "OK" and str(b.get("representation", "")).startswith("scGPT")
    ]
    shard_checks = dict(
        expected_lock_sha=lock_sha,
        expected_dep_man_sha=dep_man_sha,
        expected_bags_idx_sha=primary_index_sha or external_bags_index_sha256,
        bags_by_lineage=bags_by_lineage,
        allow_missing_scgpt_for_test=allow_missing_scgpt_for_test,
        allow_non_canonical_test_overrides=allow_non_canonical_test_overrides,
    )
    verified_shard_paths: List[Tuple[Path, Optional[Path], Optional[Path]]] = []
    bundle_path = scgpt_bundle_tar_path or root / "artifacts/m6_unsealed_staging/m6_external_bundle.tar"
    if scgpt_protocol_shards:
        verified_scgpt_df, scgpt_reports = _verify_scgpt_protocol_shards(
            scgpt_protocol_shards, frozen_protocols=set(dep_manifest["protocols"]),
            bundle_tar=scgpt_bundle_tar_path, ok_bundles=ok_scgpt_bundles, repo_root=root,
            **shard_checks,
        )
        verified_shard_paths.extend(scgpt_protocol_shards)
    else:
        verified_scgpt_df = _verify_and_reconcile_scgpt_shard(
            scgpt_df=precomputed_scgpt_predictions,
            scgpt_worker_report=scgpt_worker_report,
            scgpt_parquet_path=scgpt_parquet_path,
            scgpt_bundle_tar_path=scgpt_bundle_tar_path,
            scgpt_parity_report_path=scgpt_parity_report_path,
            ok_scgpt_bundles=ok_scgpt_bundles,
            repo_root=root,
            **shard_checks,
        )
        scgpt_reports = {}
        if scgpt_worker_report is not None and scgpt_parquet_path is not None and ok_scgpt_bundles:
            parity_path = scgpt_parity_report_path or root / "artifacts/m6_unsealed_staging/gpu_parity_report.json"
            verified_shard_paths.append((scgpt_parquet_path, scgpt_worker_report_source, parity_path))

    if verified_shard_paths:
        extra_read_inputs.extend(p for shard in verified_shard_paths for p in shard if p is not None)
        extra_read_inputs.append(bundle_path)

    pred_rows: List[Dict[str, Any]] = []
    eff_records: List[Dict[str, Any]] = []
    eff_by_combo: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}
    tau_sens75_lookup: Dict[Tuple[str, str, str, str], float] = {}
    models_base = (root / "artifacts" / "m5" / "deployed_models").resolve()

    scgpt_inf_ms_lookup: Dict[Tuple[str, str, str, str], float] = {}
    if len(verified_scgpt_df) > 0 and "inference_ms" in verified_scgpt_df.columns:
        for keys, grp in verified_scgpt_df.groupby(
            ["protocol", "representation", "model_name", "lineage"], sort=True
        ):
            scgpt_inf_ms_lookup[(str(keys[0]), str(keys[1]), str(keys[2]), str(keys[3]))] = float(
                pd.to_numeric(grp["inference_ms"], errors="coerce").mean()
            )

    for binfo in dep_manifest.get("bundles", []):
        if str(binfo.get("status")) != "OK":
            continue
        proto = str(binfo["protocol"])
        worker_report = scgpt_reports.get(proto, scgpt_worker_report) or {}
        rss = worker_report.get("peak_cpu_rss_mib")
        gpu = worker_report.get("peak_gpu_mib")
        worker_rss_mib = float(rss) if rss is not None else float("nan")
        worker_gpu_mib = float(gpu) if gpu is not None else None
        rep = str(binfo["representation"])
        mname = str(binfo["model_name"])
        lin = str(binfo["lineage"])
        combo = (proto, rep, mname, lin)
        tau_sens75_lookup[combo] = float(binfo["tau_raw_sens75"])
        fit_sec = float(binfo.get("fit_seconds", float("nan")))
        n_params = int(binfo.get("trainable_params_per_member", 0))
        b_vram = binfo.get("peak_accel_vram_mb")
        train_vram = None if b_vram is None else float(b_vram)

        if rep.startswith("scGPT"):
            eff_vram = worker_gpu_mib if worker_gpu_mib is not None else train_vram
            rec_e = {
                "model_name": mname,
                "representation": rep,
                "lineage": lin,
                "protocol_or_cohort": proto,
                "train_seconds": fit_sec,
                "inference_ms_per_sample": scgpt_inf_ms_lookup.get(combo, float("nan")),
                "trainable_params": n_params,
                "peak_cpu_rss_mb": worker_rss_mib,
                "peak_accel_vram_mb": eff_vram,
            }
            eff_records.append(rec_e)
            eff_by_combo[combo] = rec_e
            continue

        bdir = _resolve_contained_rel_path(
            str(binfo["bundle_rel_dir"]),
            repo_root=root,
            allowed_parent=models_base,
            label="bundle_rel_dir",
        )
        for fp in sorted(bdir.glob("*")):
            if fp.is_file():
                extra_read_inputs.append(fp)
        pred, _man = load_predictor_bundle(bdir, stage=STAGE_NAME, repo_root=root)
        arm_mname = str(_man.get("deployment_arm_name") or mname)
        inf_times: List[float] = []
        for bag in canon_bags_by_lin.get(lin, ()):
            res = pred.predict_bag(bag, compute_gene_attribution=False)
            inf_times.append(float(res.inference_ms))
            sc_meta = canon_sidecars[bag.bag_key]
            pred_rows.append(
                {
                    "protocol": proto,
                    "representation": rep,
                    "model_name": arm_mname,
                    "lineage": lin,
                    "bag_key": bag.bag_key,
                    "cohort_id": bag.cohort_id,
                    "donor_uid": bag.donor_uid,
                    "tissue_type": bag.tissue_type,
                    "organ_code": sc_meta["organ_code"],
                    "stimulation_condition": sc_meta["stimulation_condition"],
                    "mask_mode": sc_meta["mask_mode"],
                    "is_mss_pair": bool(sc_meta.get("is_mss_pair", False)),
                    "treatment_group": str(sc_meta.get("treatment_group", "")),
                    "is_traceable_unique": bool(canon_traceable_by_key[bag.bag_key]),
                    "is_nonmet_315534_pt": bool(
                        bag.cohort_id == "GSE315534" and bag.tissue_type == "PT" and bag.donor_uid in nonmet_315
                    ),
                    "lesion_uid": bag.lesion_uid,
                    "library_uid": bag.library_uid,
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
        local_rss = _peak_cpu_rss_mib()
        rec_pca = {
            "model_name": mname,
            "representation": rep,
            "lineage": lin,
            "protocol_or_cohort": proto,
            "train_seconds": fit_sec,
            "inference_ms_per_sample": float(np.mean(inf_times)) if inf_times else float("nan"),
            "trainable_params": n_params,
            "peak_cpu_rss_mb": local_rss,
            "peak_accel_vram_mb": train_vram,
        }
        eff_records.append(rec_pca)
        eff_by_combo[combo] = rec_pca

    # Canonicalize & merge verified scGPT rows (NEVER trusting pre-existing is_traceable_unique / is_nonmet flags!)
    if len(verified_scgpt_df) > 0:
        for r in verified_scgpt_df.itertuples(index=False):
            c_bag = orig_bag_key_to_canon.get(str(r.bag_key))
            if c_bag is not None:
                all_seen_cohorts.add(c_bag.cohort_id)
                sc_m = canon_sidecars[c_bag.bag_key]
                c_key = c_bag.bag_key
                c_cid = c_bag.cohort_id
                c_don = c_bag.donor_uid
                c_tis = c_bag.tissue_type
                c_les = c_bag.lesion_uid
                c_lib = c_bag.library_uid
                c_tr = bool(canon_traceable_by_key[c_key])
                org_v = sc_m["organ_code"]
                stim_v = sc_m["stimulation_condition"]
                mm_v = sc_m["mask_mode"]
                mss_v = bool(sc_m.get("is_mss_pair", False))
                tr_grp = str(sc_m.get("treatment_group", ""))
            else:
                c_cid = str(r.cohort_id)
                all_seen_cohorts.add(c_cid)
                raw_d = str(r.donor_uid)
                c_tis = str(r.tissue_type)
                if c_cid == "GSE225857":
                    c_don = m0_gov["alias_to_canonical_225"].get(
                        raw_d, m0_gov["untraceable_aliases_225"].get(raw_d, raw_d if raw_d.startswith("GSE225857::") else f"GSE225857::{raw_d}")
                    )
                    c_tr = bool(
                        (c_don in traceable_225_canon)
                        and ((c_don, c_tis) in m0_gov.get("verified_donor_tissues_225", frozenset()))
                    )
                elif c_cid == "GSE315534":
                    c_don = m0_gov["alias_to_canonical_315"].get(raw_d, raw_d if raw_d.startswith("GSE315534::") else f"GSE315534::{raw_d}")
                    known_315_all = set(m0_gov.get("crlm_315_canon", frozenset())) | set(m0_gov.get("nonmet_315_canon", frozenset()))
                    c_tr = bool(
                        (c_don in known_315_all)
                        and ((c_don, c_tis) in m0_gov.get("verified_donor_tissues_315", frozenset()))
                    )
                else:
                    c_don = raw_d
                    c_tr = True
                c_les = str(r.lesion_uid)
                c_lib = str(r.library_uid)
                c_key = f"{c_cid}::{c_don}::{c_tis}::{c_les}::{c_lib}::{r.lineage}"
                org_v = str(getattr(r, "organ_code", organ_map_in.get(c_lib, "")))
                stim_v = str(getattr(r, "stimulation_condition", stim_map_in.get(c_lib, "")))
                if c_cid == "E-MTAB-11536":
                    if not stim_v or (stim_v.strip().lower() == "unstimulated" and org_v not in EMTAB_REQUIRED_ORGANS):
                        raise ValueError(f"E-MTAB-11536 scGPT row '{c_key}' missing valid organ_code/stimulation metadata!")
                else:
                    org_v = org_v or c_tis
                    stim_v = stim_v or "unstimulated"
                mm_v = str(getattr(r, "mask_mode", MASK_MODE_CONSERVATIVE_NONZERO))
                mss_v = False
                tr_grp = ""

            combo = (str(r.protocol), str(r.representation), str(r.model_name), str(r.lineage))
            t75_frozen = tau_sens75_lookup.get(combo, float(getattr(r, "tau_raw_sens75", float("nan"))))
            pred_rows.append(
                {
                    "protocol": str(r.protocol),
                    "representation": str(r.representation),
                    "model_name": str(r.model_name),
                    "lineage": str(r.lineage),
                    "bag_key": c_key,
                    "cohort_id": c_cid,
                    "donor_uid": c_don,
                    "tissue_type": c_tis,
                    "organ_code": org_v,
                    "stimulation_condition": stim_v,
                    "mask_mode": mm_v,
                    "is_mss_pair": mss_v,
                    "treatment_group": tr_grp,
                    "is_traceable_unique": c_tr,
                    "is_nonmet_315534_pt": bool(c_cid == "GSE315534" and c_tis == "PT" and c_don in nonmet_315),
                    "lesion_uid": c_les,
                    "library_uid": c_lib,
                    "is_m2_eligible": bool(r.is_m2_eligible),
                    "is_abstained": bool(r.is_abstained),
                    "abstain_reason": getattr(r, "abstain_reason", None),
                    "s_bar": float(r.s_bar),
                    "p_T": float(r.p_T),
                    "y_hat_0": getattr(r, "y_hat_0", None),
                    "y_hat_sens75": getattr(r, "y_hat_sens75", None),
                    "tau_raw_0": 0.0,
                    "tau_raw_sens75": float(t75_frozen),
                    "inference_ms": float(r.inference_ms),
                }
            )

    pred_df = pd.DataFrame(pred_rows, columns=list(EXTERNAL_PREDICTIONS_COLUMNS))
    if not active_overrides and len(pred_df) == 0:
        raise ValueError(
            "Canonical M6 evaluation produced zero prediction rows (`P0-10`); refusing to publish empty summary!"
        )

    # 6. Compute 8-dim metrics per cohort + pooled EXT_E1, 3-lineage macro, C1-C3, Task B common-lesion, & cohort audits
    metric_rows: List[Dict[str, Any]] = []
    nonmet_rows: List[Dict[str, Any]] = []
    gse203_sens_rows: List[Dict[str, Any]] = []
    gse298_rows: List[Dict[str, Any]] = []
    c1_c3_results: List[Dict[str, Any]] = []
    c2_rows: List[Dict[str, Any]] = []
    task_b_common_rows: List[Dict[str, Any]] = []
    gse178_strat_rows: List[Dict[str, Any]] = []

    overlap_audit_178 = audit_gse178318_vs_gse245552_clinical_overlap(
        gse245_clin_loaded,
        gse178318_clinical_records or (),
    )

    primary_df = pd.DataFrame()
    primary_with_pooled_df = pd.DataFrame()

    if len(pred_df) > 0:
        primary_df = pred_df[
            (pred_df["is_traceable_unique"].astype(bool))
            & (~pred_df["is_nonmet_315534_pt"].astype(bool))
            & (
                (pred_df["cohort_id"] != "E-MTAB-11536")
                | (pred_df["stimulation_condition"].astype(str).str.strip().str.lower() == "unstimulated")
            )
        ].copy()

        def metric_job(grp, proto, cid, lin, mname, rep, pooled=False):
            eff_c = eff_by_combo.get((str(proto), str(rep), str(mname), str(lin)), {})
            return grp, str(proto), dict(
                cohort_id=str(cid),
                lineage=str(lin),
                model_name=str(mname),
                representation=str(rep),
                train_seconds=float(eff_c.get("train_seconds", float("nan"))),
                trainable_params=int(eff_c.get("trainable_params", 0)),
                peak_cpu_rss_mb=float(eff_c.get("peak_cpu_rss_mb", float("nan"))),
                peak_accel_vram_mb=eff_c.get("peak_accel_vram_mb"),
                n_boot=int(n_boot),
                stratify_by_source=pooled,
                boot_seed_tokens=(str(proto), "EXT_E1") if pooled else (str(proto),),
            )

        # Group-level jobs retain each full B=10,000 donor bootstrap stream.
        metric_jobs = [
            metric_job(grp, proto, cid, lin, mname, rep)
            for (proto, cid, lin, mname, rep), grp in primary_df.groupby(
                ["protocol", "cohort_id", "lineage", "model_name", "representation"], sort=True
            )
        ]
        ext_e1_df = primary_df[primary_df["cohort_id"].isin(["GSE315534", "GSE225857", "E-MTAB-11536"])].copy()
        if len(ext_e1_df) > 0:
            metric_jobs.extend(
                metric_job(grp, proto, "EXT_E1", lin, mname, rep, pooled=True)
                for (proto, lin, mname, rep), grp in ext_e1_df.groupby(
                    ["protocol", "lineage", "model_name", "representation"], sort=True
                )
            )
            ext_e1_dup = ext_e1_df.copy()
            ext_e1_dup["source_cohort_id"] = ext_e1_dup["cohort_id"]
            ext_e1_dup["cohort_id"] = "EXT_E1"
            primary_with_pooled_df = pd.concat([primary_df, ext_e1_dup], ignore_index=True)
        else:
            primary_with_pooled_df = primary_df

        if n_workers == 1:
            metric_rows = list(map(_compute_m6_metric_job, metric_jobs))
        else:
            from scripts.m6_unseal_and_evaluate_external import _compute_m6_metric_job as metric_worker

            with ProcessPoolExecutor(max_workers=n_workers, mp_context=multiprocessing.get_context("spawn")) as pool:
                metric_rows = list(pool.map(metric_worker, metric_jobs))

        # GSE315534 non-metastatic CRC 3 PT auxiliary metastasis-specificity table (`P1-09` lesion collapse!)
        nonmet_df = pred_df[pred_df["is_nonmet_315534_pt"].astype(bool) & (~pred_df["is_abstained"].astype(bool))]
        for (proto, lin, mname, rep), grp in nonmet_df.groupby(
            ["protocol", "lineage", "model_name", "representation"], sort=True
        ):
            les_grp = collapse_predictions_to_lesion_level(grp)
            has_s75 = "tau_raw_sens75" in les_grp.columns and bool(
                len(les_grp) > 0
                and np.all(np.isfinite(pd.to_numeric(les_grp["tau_raw_sens75"], errors="coerce")))
            )
            fp75 = (
                float(
                    (
                        les_grp["s_bar"].to_numpy(dtype=np.float64)
                        >= pd.to_numeric(les_grp["tau_raw_sens75"], errors="coerce").to_numpy(dtype=np.float64)
                    ).mean()
                )
                if has_s75
                else float("nan")
            )
            nonmet_rows.append(
                {
                    "protocol": str(proto),
                    "cohort_id": "GSE315534_NONMET_CRC_PT",
                    "lineage": str(lin),
                    "model_name": str(mname),
                    "representation": str(rep),
                    "n_nonmet_pt_bags": int(len(grp)),
                    "n_nonmet_pt_donors": int(les_grp["donor_uid"].nunique()),
                    "fp_rate_at_0": float(les_grp["y_hat_0"].astype(np.float64).mean()) if len(les_grp) > 0 else float("nan"),
                    "fp_rate_at_sens75": fp75,
                    "mean_s_bar": float(les_grp["s_bar"].mean()) if len(les_grp) > 0 else float("nan"),
                }
            )

        # GSE178318 stratified (3_untreated, 3_chemo, 6_pooled + overlap_excluded sensitivity; `P1-07`!)
        df_178 = primary_df[primary_df["cohort_id"] == "GSE178318"].copy()
        if len(df_178) > 0:
            if not gse178318_clinical_records and not allow_non_canonical_test_overrides:
                raise ValueError(
                    "GSE178318 evaluation requires explicit gse178318_clinical_records (--gse178318-clinical-json) "
                    "for 3/3 treatment partition and demographic overlap audit vs GSE245552!"
                )
            chemo_set_178 = set(chemo_178318_donor_uids or ())
            untreated_set_178: set[str] = set()
            for r178 in gse178318_clinical_records or ():
                d_u = str(r178.get("donor_uid", ""))
                tg = str(r178.get("treatment_group", r178.get("treatment", ""))).strip().lower()
                if "chemo" in tg or tg == "treated":
                    chemo_set_178.add(d_u)
                elif "untreat" in tg or "naive" in tg:
                    untreated_set_178.add(d_u)
            for r_row in df_178.itertuples(index=False):
                tg_b = str(getattr(r_row, "treatment_group", "")).strip().lower()
                if "chemo" in tg_b or tg_b == "treated":
                    chemo_set_178.add(str(r_row.donor_uid))
                elif "untreat" in tg_b or "naive" in tg_b:
                    untreated_set_178.add(str(r_row.donor_uid))

            obs_178_donors = set(df_178["donor_uid"].astype(str).unique().tolist())
            if not chemo_set_178 and not untreated_set_178:
                raise ValueError(
                    "GSE178318 bags have no treatment assignment (cannot partition 3_untreated vs 3_chemo)!"
                )
            if (
                not untreated_set_178
                and allow_non_canonical_test_overrides
                and bool(chemo_set_178)
                and not gse178318_clinical_records
            ):
                untreated_set_178 = obs_178_donors - chemo_set_178

            chemo_obs = obs_178_donors & chemo_set_178
            untreat_obs = obs_178_donors & untreated_set_178
            overlap_tr = chemo_obs & untreat_obs
            if overlap_tr:
                raise ValueError(
                    f"GSE178318 treatment groups must be strictly disjoint (`P1-07`); overlapping donors={sorted(overlap_tr)}!"
                )
            unassigned_tr = obs_178_donors - (chemo_obs | untreat_obs)
            if unassigned_tr:
                raise ValueError(
                    f"GSE178318 treatment partition must be exhaustive (`P1-07`); unassigned donors={sorted(unassigned_tr)}!"
                )
            tissues_by_178 = (
                df_178.groupby("donor_uid", sort=True)["tissue_type"]
                .apply(lambda s: set(s.astype(str).tolist()))
                .to_dict()
            )
            unpaired_178 = sorted(
                d for d in obs_178_donors if not {"PT", "LM"}.issubset(tissues_by_178.get(d, set()))
            )
            if unpaired_178:
                raise ValueError(
                    f"GSE178318 donors must each have paired PT and LM tissues (`P1-07`); unpaired={unpaired_178}!"
                )
            if not active_overrides or len(obs_178_donors) == 6:
                if len(obs_178_donors) != 6 or len(untreat_obs) != 3 or len(chemo_obs) != 3:
                    raise ValueError(
                        f"GSE178318 6-donor paired cohort must partition into exact 3 untreated + 3 chemo (`P1-07`), "
                        f"got n_donors={len(obs_178_donors)}, untreated={sorted(untreat_obs)}, chemo={sorted(chemo_obs)}!"
                    )

            matched_178 = set(overlap_audit_178["matched_gse178318_donor_uids"])

            for (proto, lin, mname, rep), grp in df_178.groupby(
                ["protocol", "lineage", "model_name", "representation"], sort=True
            ):
                eff_c = eff_by_combo.get((str(proto), str(rep), str(mname), str(lin)), {})
                strata_178 = [
                    ("3_untreated", grp[grp["donor_uid"].isin(untreat_obs)]),
                    ("3_chemo", grp[grp["donor_uid"].isin(chemo_obs)]),
                    ("6_pooled", grp),
                ]
                if matched_178:
                    strata_178.append(("overlap_excluded", grp[~grp["donor_uid"].isin(matched_178)]))

                for stratum, sub_g in strata_178:
                    if len(sub_g) > 0:
                        m178 = compute_eight_dim_metrics(
                            sub_g,
                            cohort_id=f"GSE178318_{stratum}",
                            lineage=str(lin),
                            model_name=str(mname),
                            representation=str(rep),
                            train_seconds=float(eff_c.get("train_seconds", float("nan"))),
                            trainable_params=int(eff_c.get("trainable_params", 0)),
                            peak_cpu_rss_mb=float(eff_c.get("peak_cpu_rss_mb", float("nan"))),
                            peak_accel_vram_mb=eff_c.get("peak_accel_vram_mb"),
                            n_boot=int(n_boot),
                            boot_seed_tokens=(str(proto), stratum),
                        )
                        m178["protocol"] = str(proto)
                        m178["treatment_stratum"] = stratum
                        gse178_strat_rows.append(m178)

        # GSE203608 exact donor '49' conflict sensitivity + mandatory MSS-only sensitivity (`P1-08`, full n_boot!)
        df_203 = primary_df[primary_df["cohort_id"] == "GSE203608"].copy()
        if len(df_203) > 0:
            is_d49 = df_203["donor_uid"].astype(str).map(lambda d: _normalize_203608_donor_token(d) == "49")
            for (proto, lin, mname, rep), grp in df_203.groupby(
                ["protocol", "lineage", "model_name", "representation"], sort=True
            ):
                eff_c = eff_by_combo.get((str(proto), str(rep), str(mname), str(lin)), {})
                mss_sub = grp[grp["is_mss_pair"].astype(bool)] if "is_mss_pair" in grp.columns else grp.iloc[0:0]
                slices_203 = [
                    ("with_donor49", grp),
                    ("without_donor49", grp[~is_d49.loc[grp.index]]),
                    ("mss_pairs_only", mss_sub),
                ]
                for tag, sub_g in slices_203:
                    m203 = compute_eight_dim_metrics(
                        sub_g,
                        cohort_id=f"GSE203608_{tag}",
                        lineage=str(lin),
                        model_name=str(mname),
                        representation=str(rep),
                        train_seconds=float(eff_c.get("train_seconds", float("nan"))),
                        trainable_params=int(eff_c.get("trainable_params", 0)),
                        peak_cpu_rss_mb=float(eff_c.get("peak_cpu_rss_mb", float("nan"))),
                        peak_accel_vram_mb=eff_c.get("peak_accel_vram_mb"),
                        n_boot=int(n_boot),
                        boot_seed_tokens=(str(proto), tag),
                    )
                    m203["protocol"] = str(proto)
                    m203["donor49_sensitivity"] = tag
                    gse203_sens_rows.append(m203)

        # GSE298084 within-donor peritumoral liver-minus-colon paired contrasts!
        df_298 = primary_df[(primary_df["cohort_id"] == "GSE298084") & (~primary_df["is_abstained"].astype(bool))].copy()
        if len(df_298) > 0:
            def _map_298_side(r_tup: Any) -> str:
                oc = str(getattr(r_tup, "organ_code", "")).lower()
                tt = str(getattr(r_tup, "tissue_type", "")).upper()
                if "liver" in oc or tt in {"LM", "NL", "LV"}:
                    return "peritumoral_liver"
                if "colon" in oc or tt in {"PT", "NC", "CL"}:
                    return "peritumoral_colon"
                raise ValueError(f"GSE298084 row '{r_tup.bag_key}' has unrecognized peritumoral tissue: organ={oc!r}, tissue={tt!r}")

            df_298["peritumoral_side"] = [_map_298_side(r) for r in df_298.itertuples(index=False)]
            for (proto, lin, mname, rep), grp in df_298.groupby(
                ["protocol", "lineage", "model_name", "representation"], sort=True
            ):
                les_m = grp.groupby(["donor_uid", "peritumoral_side", "lesion_uid"], sort=True)["s_bar"].mean().reset_index()
                side_m = les_m.groupby(["donor_uid", "peritumoral_side"], sort=True)["s_bar"].mean().to_dict()
                donors_298 = sorted({d for d, _s in side_m.keys()})
                diffs_298 = [
                    float(side_m[(d, "peritumoral_liver")] - side_m[(d, "peritumoral_colon")])
                    for d in donors_298
                    if (d, "peritumoral_liver") in side_m and (d, "peritumoral_colon") in side_m
                ]
                w298 = sum(1 for v in diffs_298 if v >= 1e-12)
                t298 = sum(1 for v in diffs_298 if abs(v) < 1e-12)
                l298 = sum(1 for v in diffs_298 if v <= -1e-12)
                gse298_rows.append(
                    {
                        "protocol": str(proto),
                        "cohort_id": "GSE298084",
                        "lineage": str(lin),
                        "model_name": str(mname),
                        "representation": str(rep),
                        "n_peritumoral_bags": int(len(grp)),
                        "n_evaluable_pairs": len(diffs_298),
                        "wins_liver_gt_colon": w298,
                        "ties": t298,
                        "losses_liver_lt_colon": l298,
                        "mean_liver_minus_colon_s_bar": float(np.mean(diffs_298)) if diffs_298 else float("nan"),
                        "role": "PERITUMORAL_BOUNDARY_EXPLORATORY_ONLY",
                    }
                )

        # Method Comparisons C1, C3, C2, AND separate Task B Common-Lesion table on Ext-E1
        for proto in sorted(ext_e1_df["protocol"].unique().tolist()):
            p_df = ext_e1_df[ext_e1_df["protocol"] == proto]
            for lin in CANONICAL_LINEAGES:
                pl_df = p_df[p_df["lineage"] == lin]
                for rep in sorted(pl_df["representation"].unique().tolist()):
                    df_bg = pl_df[(pl_df["representation"] == rep) & (pl_df["model_name"] == "PairedBgMIL")]
                    df_mp = pl_df[(pl_df["representation"] == rep) & (pl_df["model_name"] == "MeanPool-Linear")]
                    if len(df_bg) > 0 and len(df_mp) > 0:
                        c1 = compare_c1_c3_delta_auroc(
                            df_bg,
                            df_mp,
                            comparison_id=f"C1_{proto}_{rep}",
                            method_a_name="PairedBgMIL",
                            method_b_name="MeanPool-Linear",
                            cohort_scope="EXT_E1",
                            lineage=lin,
                            n_boot=int(n_boot),
                            seed_tokens=(proto, rep),
                        )
                        c1_c3_results.append(c1.to_dict())
                        tb_c1 = compare_task_b_common_lesions(
                            df_bg,
                            df_mp,
                            method_a_name=f"PairedBgMIL({rep})",
                            method_b_name=f"MeanPool-Linear({rep})",
                            n_boot=int(n_boot),
                            seed_tokens=(proto, rep, lin, "C1"),
                        )
                        task_b_common_rows.append(
                            tb_c1.to_dict(protocol=proto, cohort_scope="EXT_E1", lineage=lin, comparison_id=f"TaskB_C1_{proto}_{rep}")
                        )

                    for ab_name in ("Paired-ABMIL", "Paired-ABMIL-MatchedBgAblation"):
                        df_ab = pl_df[(pl_df["representation"] == rep) & (pl_df["model_name"] == ab_name)]
                        t_bg = tau_sens75_lookup.get((proto, rep, "PairedBgMIL", lin))
                        t_ab = tau_sens75_lookup.get((proto, rep, ab_name, lin))
                        if len(df_bg) > 0 and len(df_ab) > 0 and t_bg is not None and t_ab is not None:
                            for c2r in compare_c2_normal_fp_dual_working_points(
                                df_bg,
                                df_ab,
                                tau_sens75_a=t_bg,
                                tau_sens75_b=t_ab,
                                model_a_name="PairedBgMIL",
                                model_b_name=ab_name,
                                lineage=lin,
                                traceable_225857_donors=sorted(traceable_225_canon),
                                n_boot=int(n_boot),
                                seed_tokens=(proto, rep),
                            ):
                                d_row = c2r.to_dict()
                                d_row["protocol"] = proto
                                d_row["representation"] = rep
                                c2_rows.append(d_row)

                            tb_c2 = compare_task_b_common_lesions(
                                df_bg,
                                df_ab,
                                method_a_name=f"PairedBgMIL({rep})",
                                method_b_name=f"{ab_name}({rep})",
                                n_boot=int(n_boot),
                                seed_tokens=(proto, rep, lin, ab_name),
                            )
                            task_b_common_rows.append(
                                tb_c2.to_dict(protocol=proto, cohort_scope="EXT_E1", lineage=lin, comparison_id=f"TaskB_C2_{ab_name}_{proto}_{rep}")
                            )

                df_sc = pl_df[(pl_df["representation"] == "scGPT-512") & (pl_df["model_name"] == "PairedBgMIL")]
                df_pc = pl_df[(pl_df["representation"] == "PCA-32") & (pl_df["model_name"] == "PairedBgMIL")]
                if len(df_sc) > 0 and len(df_pc) > 0:
                    c3 = compare_c1_c3_delta_auroc(
                        df_sc,
                        df_pc,
                        comparison_id=f"C3_{proto}",
                        method_a_name="PairedBgMIL(scGPT-512)",
                        method_b_name="PairedBgMIL(PCA-32)",
                        cohort_scope="EXT_E1",
                        lineage=lin,
                        n_boot=int(n_boot),
                        seed_tokens=(proto, "C3"),
                    )
                    c1_c3_results.append(c3.to_dict())
                    tb_c3 = compare_task_b_common_lesions(
                        df_sc,
                        df_pc,
                        method_a_name="PairedBgMIL(scGPT-512)",
                        method_b_name="PairedBgMIL(PCA-32)",
                        n_boot=int(n_boot),
                        seed_tokens=(proto, lin, "C3"),
                    )
                    task_b_common_rows.append(
                        tb_c3.to_dict(protocol=proto, cohort_scope="EXT_E1", lineage=lin, comparison_id=f"TaskB_C3_{proto}")
                    )

    if metric_rows:
        macro_df = compute_macro_average_3lineages(
            metric_rows,
            group_cols=("protocol", "cohort_id", "model_name", "representation"),
            pred_df=primary_with_pooled_df if len(primary_with_pooled_df) > 0 else None,
            n_boot=int(n_boot),
        )
        macro_df = macro_df.reindex(columns=list(MACRO_TABLE_COLUMNS)) if len(macro_df) > 0 else pd.DataFrame(columns=list(MACRO_TABLE_COLUMNS))
    else:
        macro_df = pd.DataFrame(columns=list(MACRO_TABLE_COLUMNS))

    # 7. Write all M6 artifacts strictly through firewall (with full column schemas even when empty — `P2-02`!)
    out_files: List[Path] = []

    pd.DataFrame(pred_df, columns=list(EXTERNAL_PREDICTIONS_COLUMNS)).to_parquet(
        validate_path_access(preds_pq, stage=STAGE_NAME, mode="wb", repo_root=root), index=False
    )
    out_files.append(preds_pq)

    eight_dim_df = (
        pd.DataFrame(metric_rows, columns=list(EIGHT_DIM_TABLE_COLUMNS))
        if metric_rows
        else pd.DataFrame(columns=list(EIGHT_DIM_TABLE_COLUMNS))
    )
    c2_df = pd.DataFrame(c2_rows, columns=list(C2_COMPARISON_COLUMNS)) if c2_rows else pd.DataFrame(columns=list(C2_COMPARISON_COLUMNS))
    tb_df = pd.DataFrame(task_b_common_rows, columns=list(TASK_B_COMMON_COLUMNS)) if task_b_common_rows else pd.DataFrame(columns=list(TASK_B_COMMON_COLUMNS))
    nonmet_out_df = pd.DataFrame(nonmet_rows, columns=list(NONMET_315534_COLUMNS)) if nonmet_rows else pd.DataFrame(columns=list(NONMET_315534_COLUMNS))
    union_sens_df = pd.DataFrame(union_header_sens_rows, columns=list(UNION_HEADER_SENS_COLUMNS)) if union_header_sens_rows else pd.DataFrame(columns=list(UNION_HEADER_SENS_COLUMNS))
    code_225_df = pd.DataFrame(code_desc_rows, columns=list(GSE225857_CODE_DESC_COLUMNS)) if code_desc_rows else pd.DataFrame(columns=list(GSE225857_CODE_DESC_COLUMNS))
    gse203_df = (
        pd.DataFrame(gse203_sens_rows, columns=list(GSE203608_SENS_COLUMNS))
        if gse203_sens_rows
        else pd.DataFrame(columns=list(GSE203608_SENS_COLUMNS))
    )
    gse298_df = pd.DataFrame(gse298_rows, columns=list(GSE298084_EXPLORATORY_COLUMNS)) if gse298_rows else pd.DataFrame(columns=list(GSE298084_EXPLORATORY_COLUMNS))

    for fname, df_obj in (
        ("m6_eight_dim_metrics.csv", eight_dim_df),
        ("m6_macro_avg_3lineages.csv", macro_df),
        ("m6_efficiency_ledger.csv", build_efficiency_ledger(eff_records)),
        ("m6_c2_normal_fp_comparisons.csv", c2_df),
        ("m6_task_b_common_lesion_comparisons.csv", tb_df),
        ("m6_branched_waterfall.csv", waterfall_results_to_dataframe(waterfalls)),
        ("m6_candidate_evidence_adjudication.csv", adjudications_to_dataframe(adjudications)),
        ("m6_external_subpop_decomposition.csv", decomp_df),
        ("m6_patient_level_state_prop_contrasts.csv", patient_contrasts_df),
        ("m6_frozen_lr_external_scores.csv", frozen_lr_ext_df),
        ("m6_gse315534_nonmet_pt_specificity.csv", nonmet_out_df),
        ("m6_gse225857_union_header_sensitivity.csv", union_sens_df),
        ("m6_gse225857_code_level_descriptive.csv", code_225_df),
        ("m6_gse203608_donor49_sensitivity.csv", gse203_df),
        ("m6_gse298084_peritumoral_exploratory.csv", gse298_df),
    ):
        fp = out_dir / fname
        df_obj.to_csv(validate_path_access(fp, stage=STAGE_NAME, mode="wb", repo_root=root), index=False)
        out_files.append(fp)

    # Plot calibration strictly on filtered primary_with_pooled_df!
    rel_png = plot_reliability_calibration_curves(
        primary_with_pooled_df if len(primary_with_pooled_df) > 0 else pd.DataFrame(columns=["is_abstained", "tissue_type", "p_T"]),
        out_dir / "m6_reliability_calibration.png",
        stage=STAGE_NAME,
        repo_root=root,
    )
    out_files.append(rel_png)

    for fname, payload in (
        (
            "m6_candidate_evidence_adjudication.json",
            _clean_json(
                {
                    "schema_version": "2.7.0",
                    "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                    "m_cand": len(candidates),
                    "level1_structurally_reachable": level1_reachable,
                    "primary_hk200_adjudications": [a.to_dict() for a in adjudications],
                    "sensitivity_hk400_adjudications": [a.to_dict() for a in hk400_adjudications],
                }
            ),
        ),
        (
            "m6_c1_c3_comparisons.json",
            _clean_json(
                {
                    "schema_version": "2.7.0",
                    "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                    "comparisons": c1_c3_results,
                }
            ),
        ),
        (
            "m6_gse178318_stratified_and_overlap_audit.json",
            _clean_json(
                {
                    "schema_version": "2.7.0",
                    "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                    "stratified_metrics": gse178_strat_rows,
                    "clinical_overlap_audit_vs_gse245552": overlap_audit_178,
                }
            ),
        ),
    ):
        fp = out_dir / fname
        validate_path_access(fp, stage=STAGE_NAME, mode="wb", repo_root=root)
        with guarded_open(fp, "w", stage=STAGE_NAME, repo_root=root, encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.write("\n")
        out_files.append(fp)

    gse335_excluded = bool(not (all_seen_cohorts & M7_ONLY_EXTERNAL_COHORTS))
    prim_idx_rel: Optional[str] = (
        resolved_prim_idx.relative_to(root).as_posix()
        if (resolved_prim_idx is not None and resolved_prim_idx.is_relative_to(root))
        else None
    )
    summary = _clean_json(
        {
            "schema_version": "2.7.0",
            "stage": STAGE_NAME,
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "sandbox_info": sb_info,
            "freeze_lock_stage": freeze_lock["stage"],
            "freeze_lock_sha256": lock_sha,
            "primary_external_bags_index_rel_path": prim_idx_rel,
            "primary_external_bags_index_sha256": primary_index_sha,
            "cohorts_evaluated": sorted(all_seen_cohorts),
            "gse335552_strictly_excluded": gse335_excluded,
            "gse225857_untraceable_codes_excluded_count": m0_gov["untraceable_code_count_225"],
            "gse315534_nonmet_crc_donors": sorted(nonmet_315),
            "m_cand": len(candidates),
            "n_frozen_lr_axes_scored": int(len(frozen_lr_ext_df)),
            "n_adjudications": len(adjudications),
            "n_external_prediction_rows": int(len(pred_df)),
            "n_eight_dim_rows": len(metric_rows),
            "n_c1_c3_comparisons": len(c1_c3_results),
            "n_c2_rows": len(c2_rows),
            "n_task_b_common_rows": len(task_b_common_rows),
            "total_wall_seconds": round(time.perf_counter() - t_start, 2),
            "peak_cpu_rss_mib": _peak_cpu_rss_mib(),
        }
    )
    with guarded_open(sum_p, "w", stage=STAGE_NAME, repo_root=root, encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, sort_keys=True)
        fh.write("\n")
    out_files.append(sum_p)

    # 8. Register every M6 output artifact in ProvenanceDAG with complete input edges (incl. gate axis & bag files!)
    if register_provenance:
        dag = ProvenanceDAG(root)
        shard_inputs = [lock_p, dep_p, *(p for p in (primary_bags_index_path, bundle_path) if p and p.is_file())]
        for parquet, report, parity in verified_shard_paths:
            present_parity = parity if parity is not None and parity.is_file() else None
            if present_parity is not None:
                dag.record_artifact(
                    present_parity, stage=STAGE_NAME, producer="scripts/m6_external_colab_worker.py",
                    inputs=shard_inputs,
                )
            predictions_inputs = [*shard_inputs, *([present_parity] if present_parity is not None else [])]
            dag.record_artifact(
                parquet, stage=STAGE_NAME, producer="scripts/m6_external_colab_worker.py", inputs=predictions_inputs,
            )
            if report is not None:
                dag.record_artifact(
                    report, stage=STAGE_NAME, producer="scripts/m6_external_colab_worker.py",
                    inputs=[*predictions_inputs, parquet],
                )
        inputs_m6 = sorted(
            {
                p.resolve()
                for p in [
                    lock_p,
                    cand_p,
                    lr_p,
                    dep_p,
                    m0_p,
                    subpop_cfg_p,
                    lineage_cfg_p,
                    gate_axis_p,
                    *extra_read_inputs,
                ]
                if p.is_file()
            }
        )
        for out_f in out_files:
            if out_f.is_file():
                dag.record_artifact(
                    out_f,
                    stage=STAGE_NAME,
                    producer=PRODUCER_NAME,
                    inputs=inputs_m6,
                    metadata={"non_canonical_overrides": active_overrides},
                )
        dag.save()

    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run M6 conditional external preparation & evaluation inside OS sandbox.")
    p.add_argument("--mode", choices=["evaluate", "prepare"], default="evaluate")
    p.add_argument("--repo-root", default=str(_REPO_ROOT_PATH))
    p.add_argument("--ingestion-manifest-json", default=None, help="For --mode prepare: JSON manifest of raw external libraries.")
    p.add_argument("--staging-dir", default=None, help="For --mode prepare: output staging dir (default artifacts/m6_unsealed_staging).")
    p.add_argument("--parity-ref-npz", default=None, help="Optional local CPU parity ref .npz to embed in Colab tar.")
    p.add_argument("--external-bags-index", default=None, help="For --mode evaluate: exported M6 primary external bags index parquet.")
    p.add_argument("--exploratory-225857-bags-index", default=None, help="Optional GSE225857 union-header exploratory sensitivity bags index.")
    p.add_argument("--output-dir", default=None)
    p.add_argument("--scgpt-predictions-parquet", default=None)
    p.add_argument("--scgpt-worker-report-json", default=None)
    p.add_argument("--scgpt-bundle-tar", default=None, help="Local M6 Colab bundle tar path for archive SHA-256 verification.")
    p.add_argument("--scgpt-parity-report-json", default=None, help="Local GPU parity report JSON path for parity identity verification.")
    p.add_argument("--scgpt-shard", nargs=3, action="append", metavar=("PARQUET", "WORKER_REPORT", "PARITY_REPORT"),
                   help="Add one GPU protocol shard and its bound reports. Repeat for each runtime.")
    p.add_argument("--gse178318-clinical-json", default=None, help="Optional JSON list of GSE178318 clinical/treatment records.")
    p.add_argument("--gse245552-clinical-json", default=None, help="Optional JSON list/dict of GSE245552 clinical comparator records.")
    p.add_argument("--nonmet-315534-donors", default="", help="Optional additional GSE315534 non-metastatic donor_uids (M0 P4..P6 auto-loaded).")
    p.add_argument("--chemo-178318-donors", default="", help="Optional comma-separated GSE178318 chemo-treated donor_uids.")
    p.add_argument("--n-boot", type=int, default=DEFAULT_CANONICAL_BOOT)
    p.add_argument("--n-workers", type=int, default=1)
    p.add_argument("--no-register-provenance", action="store_true")
    p.add_argument("--allow-non-canonical-test-overrides", action="store_true")
    p.add_argument("--allow-missing-scgpt-for-test", action="store_true")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    root = Path(args.repo_root).resolve()
    allow_test = bool(args.allow_non_canonical_test_overrides)

    # Enforce active M6 sandbox + FREEZE_LOCK + bound M0/gate inputs immediately!
    _assert_m6_stage_and_lock_for_bag_io(
        root,
        stage=STAGE_NAME,
        allow_non_canonical_test_overrides=allow_test,
    )

    if args.mode == "prepare":
        if not args.ingestion_manifest_json:
            raise ValueError("--mode prepare requires --ingestion-manifest-json!")
        prep_rep = prepare_m6_external_package(
            root,
            ingestion_manifest_json=Path(args.ingestion_manifest_json),
            staging_dir=Path(args.staging_dir) if args.staging_dir else None,
            parity_ref_npz=Path(args.parity_ref_npz) if args.parity_ref_npz else None,
            register_provenance=not bool(args.no_register_provenance),
            allow_non_canonical_test_overrides=allow_test,
        )
        print(json.dumps(_clean_json(prep_rep), indent=2, sort_keys=True))
        return 0

    if not args.external_bags_index:
        raise ValueError("--mode evaluate requires --external-bags-index!")

    # NOTE: load_gate_axis_genes takes (path, *, stage=...) — NO repo_root kwarg!
    gate_axis = load_gate_axis_genes((root / "configs" / "gate_axis_g_gate.txt").resolve(), stage=STAGE_NAME)
    subpop_cfg = load_frozen_subpop_gates_config(
        (root / "configs" / "frozen_subpop_gates.yaml").resolve(), stage=STAGE_NAME, repo_root=root
    )

    idx_p = Path(args.external_bags_index).resolve()
    idx_sha = _sha256_guarded(idx_p, repo_root=root, stage=STAGE_NAME)
    bags_by_lin, subpop_evals, sidecar_meta, prim_read_files = load_exported_m6_external_bags(
        root,
        idx_p,
        gate_axis_genes=gate_axis,
        subpop_cfg=subpop_cfg,
        allow_non_canonical_test_overrides=allow_test,
        stage=STAGE_NAME,
    )
    extra_inputs: List[Path] = list(prim_read_files)

    exp_p: Optional[Path] = None
    exp_225_bags = None
    exp_225_subpops = None
    exp_225_sidecars = None
    if args.exploratory_225857_bags_index:
        exp_p = Path(args.exploratory_225857_bags_index).resolve()
        exp_225_bags, exp_225_subpops, exp_225_sidecars, exp_files = load_exported_m6_external_bags(
            root,
            exp_p,
            gate_axis_genes=gate_axis,
            subpop_cfg=subpop_cfg,
            allow_non_canonical_test_overrides=allow_test,
            stage=STAGE_NAME,
        )
        extra_inputs.extend(exp_files)

    scgpt_df: Optional[pd.DataFrame] = None
    sp_path: Optional[Path] = None
    if args.scgpt_predictions_parquet:
        sp_path = validate_path_access(
            Path(args.scgpt_predictions_parquet).resolve(), stage=STAGE_NAME, mode="rb", repo_root=root, compute_sha256=True
        )
        scgpt_df = pd.read_parquet(sp_path)
        extra_inputs.append(sp_path)

    scgpt_rep: Optional[Dict[str, Any]] = None
    sr_path: Optional[Path] = None
    if args.scgpt_worker_report_json:
        sr_path = Path(args.scgpt_worker_report_json).resolve()
        with guarded_open(sr_path, "rb", stage=STAGE_NAME, repo_root=root, compute_sha256=True) as fh:
            scgpt_rep = json.loads(fh.read().decode("utf-8"))
        extra_inputs.append(sr_path)

    sb_tar_p: Optional[Path] = Path(args.scgpt_bundle_tar).resolve() if args.scgpt_bundle_tar else None
    sp_par_p: Optional[Path] = Path(args.scgpt_parity_report_json).resolve() if args.scgpt_parity_report_json else None

    clin_178: Optional[List[Dict[str, Any]]] = None
    if args.gse178318_clinical_json:
        c178_p = Path(args.gse178318_clinical_json).resolve()
        with guarded_open(c178_p, "rb", stage=STAGE_NAME, repo_root=root, compute_sha256=True) as fh:
            clin_178 = json.loads(fh.read().decode("utf-8"))
        extra_inputs.append(c178_p)

    clin_245: Optional[List[Dict[str, Any]]] = None
    if args.gse245552_clinical_json:
        c245_p = Path(args.gse245552_clinical_json).resolve()
        with guarded_open(c245_p, "rb", stage=STAGE_NAME, repo_root=root, compute_sha256=True) as fh:
            raw_c245 = json.loads(fh.read().decode("utf-8"))
        if isinstance(raw_c245, Mapping) and "samples" in raw_c245:
            seen_d_cli: set[str] = set()
            clin_245 = []
            for samp in raw_c245.get("samples", []):
                d_key = str(samp.get("donor", samp.get("donor_uid", "")))
                if d_key and d_key not in seen_d_cli:
                    seen_d_cli.add(d_key)
                    clin_245.append(
                        {
                            "donor_uid": d_key if d_key.startswith("GSE245552::") else f"GSE245552::{d_key}",
                            "age": samp.get("age", ""),
                            "sex": samp.get("sex", ""),
                            "primary_site": samp.get("primary_site", ""),
                        }
                    )
        elif isinstance(raw_c245, list):
            clin_245 = list(raw_c245)
        else:
            raise ValueError(f"--gse245552-clinical-json must be a list or {{'samples': [...]}} mapping: {c245_p}")
        extra_inputs.append(c245_p)

    nonmet_set = frozenset(s.strip() for s in str(args.nonmet_315534_donors).split(",") if s.strip())
    chemo_set = frozenset(s.strip() for s in str(args.chemo_178318_donors).split(",") if s.strip())

    summary = evaluate_external_suite(
        root,
        bags_by_lineage=bags_by_lin,
        subpop_evals_by_bag_key=subpop_evals,
        bag_sidecar_metadata=sidecar_meta,
        exploratory_225857_bags_by_lineage=exp_225_bags,
        exploratory_225857_subpop_evals=exp_225_subpops,
        exploratory_225857_sidecar_metadata=exp_225_sidecars,
        precomputed_scgpt_predictions=scgpt_df,
        scgpt_worker_report=scgpt_rep,
        scgpt_worker_report_source=sr_path,
        scgpt_parquet_path=sp_path,
        scgpt_bundle_tar_path=sb_tar_p,
        scgpt_parity_report_path=sp_par_p,
        scgpt_protocol_shards=[tuple(Path(p).resolve() for p in paths) for paths in args.scgpt_shard or ()],
        primary_bags_index_path=idx_p,
        exploratory_225857_bags_index_path=exp_p,
        external_bags_index_sha256=idx_sha,
        nonmet_315534_donor_uids=nonmet_set,
        chemo_178318_donor_uids=chemo_set,
        gse178318_clinical_records=clin_178,
        gse245552_clinical_records=clin_245,
        extra_provenance_inputs=extra_inputs,
        output_dir=Path(args.output_dir) if args.output_dir else None,
        n_boot=int(args.n_boot),
        n_workers=args.n_workers,
        register_provenance=not bool(args.no_register_provenance),
        allow_non_canonical_test_overrides=allow_test,
        allow_missing_scgpt_for_test=bool(args.allow_missing_scgpt_for_test),
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

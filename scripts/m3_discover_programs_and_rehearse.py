#!/usr/bin/env python3
"""M3 Pipeline: Three-Valued SubpopulationSpec, sigma_f-Unscaled Consensus NMF, hk200/hk400, and Dev 5-Gate Rehearsal.

Implements V2.7 Master Specification §0.1, §2.1, §3.1, §4.1 and Part 03:
- 100% LOCAL CPU-ONLY (zero GPU / XPU imports or device touches).
- Hard startup guard: calls `assert_stage_sandbox_active("M3")` BEFORE opening any config or data file,
  with ZERO eager module-level file reads.
- Enforces `M4_TIER2` prerequisite lock (`artifacts/m4/tier2/tier2_summary_report.json`) by default
  per `configs/stage_test_dag.yaml` (`M3 depends_on: [M1_M2, M4_TIER2]`).
- Routes EVERY file read and write strictly through `crlm_v2.infra.firewall.{guarded_open, validate_path_access}`.
- Writes all 9 M3 deliverables under `artifacts/m3/`:
    1. `hk_panel_stability_diagnostic.csv`  (read-only cross-tissue instability diagnostic; no subjective zero gate)
    2. `hk_reference_panels.json`           (frozen hk200 primary + hk400/sensitivity panel & step-down audit)
    3. `m3_subpop_library_audit.csv`        (per library x lineage x subpop three-valued measurability & counts)
    4. `m3_program_scope_audit.csv`         (per discovered program x scope Dev eligibility & branch binding audit)
    5. `program_full_loadings.parquet`      (5-fold unscaled mean loading vectors w_bar_r in G_gate for M7 GSEA)
    6. `dev_full_gate_attrition_audit.csv`  (5-level Dev waterfall + empirical donor-tissue attrition eta_hat for M5)
    7. `m3_subpop_decomposition_audit.csv`  (`All_<Lineage>` composition vs within-subpop confirmatory state audit)
    8. `m3_discovered_programs.json`        (bound programs, full-precision top-30 weights, M4 NES linkage, ranking)
    9. `m3_summary_report.json`             (end-to-end M3 run metadata, fold HVGs + sigma_f, & summary)
- Registers EVERY output file in `artifacts/provenance_dag.json` with complete end-to-end input edges (0 orphans).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import multiprocessing
import os
import math
import os
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

_REPO_ROOT_PATH = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT_PATH) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT_PATH))

import numpy as np
import pandas as pd
import psutil
import scipy.sparse as sp
from threadpoolctl import threadpool_limits

from crlm_v2.biology.dev_attrition_rehearsal import (
    CANONICAL_JOINTDEV_OUTER_FOLDS,
    ProgramAttributionNESResult,
    build_program_scope_audit_table,
    build_subpop_decomposition_table,
    compute_program_attribution_nes,
    load_m4_outer_gene_attributions,
    load_static_exposure_ledger,
    rank_lineage_candidates_preview,
    rehearse_dev_five_gate_attrition,
)
from crlm_v2.biology.program_discovery_nmf import (
    DiscoveredStableProgram,
    FoldNMFConsensusResult,
    NMF_MAX_CELLS_PER_DONOR_TISSUE,
    NMF_MAX_ITER,
    NMF_MIN_CROSS_FOLD_COSINE,
    NMF_MIN_WITHIN_FOLD_SILHOUETTE,
    NMF_N_COMPONENTS,
    NMF_N_HVG,
    NMF_N_RESTARTS,
    NMF_TOP_GENES,
    SCOPE_STATUS_BOUND,
    ScopeBindingResult,
    ScopeDevEvaluation,
    bind_unique_scope_for_program,
    discover_consensus_nmf_programs_for_lineage,
    evaluate_program_scope_on_dev,
)
from crlm_v2.biology.reference_panel_hk import (
    HK_PRIMARY_SIZE,
    HK_SENSITIVITY_SIZE,
    HK_STATUS_INSUFFICIENT,
    LibraryExpressionMatrix,
    build_hk_reference_panels,
)
from crlm_v2.biology.subpop_spec import (
    BagSubpopEvaluation,
    CANONICAL_LINEAGES,
    CANONICAL_SUBPOP_ENUMS,
    build_subpop_library_audit_table,
    evaluate_bag_subpopulations,
    get_all_gate_exclusion_genes,
    load_frozen_subpop_gates_config,
)
from crlm_v2.encoders.fold_pca import BagExpressionInput, load_lineage_bags_from_m1_m2
from crlm_v2.infra.firewall import EXTERNAL_COHORT_IDS, guarded_open, validate_path_access
from crlm_v2.infra.provenance import ProvenanceDAG
from crlm_v2.infra.sandbox_runner import assert_stage_sandbox_active


STAGE_NAME = "M3"
PRODUCER_NAME = "scripts/m3_discover_programs_and_rehearse.py"
ALLOWED_DEV_COHORTS = frozenset({"GSE245552", "GSE164522"})
CANONICAL_M4_PROTOCOL_OUTER_FOLDS: Dict[str, FrozenSet[str]] = {
    "JointDev_5Fold": frozenset(CANONICAL_JOINTDEV_OUTER_FOLDS),
    "Dev245_5Fold": frozenset(CANONICAL_JOINTDEV_OUTER_FOLDS),
    "LOCO_245_to_164": frozenset({"loco"}),
    "LOCO_164_to_245": frozenset({"loco"}),
}


def _peak_cpu_rss_mib() -> float:
    ru_max = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    cur_rss = float(psutil.Process(os.getpid()).memory_info().rss) / (1024.0 * 1024.0)
    return round(max(ru_max, cur_rss), 2)


def _clean_json(obj: Any) -> Any:
    """Serialize JSON preserving full IEEE float64 precision (mapping NaN/inf safely)."""
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if math.isnan(val):
            return None
        if math.isinf(val):
            return "+inf" if val > 0 else "-inf"
        return val
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    return obj


def _validate_outer_predictions_coverage(preds_df: pd.DataFrame, *, tier_label: str) -> None:
    """Verify outer predictions cover all 4 canonical M4 protocols x 3 canonical lineages x exact outer folds."""
    req_cols = {"protocol", "outer_fold", "lineage"}
    miss_cols = sorted(req_cols - set(preds_df.columns))
    if miss_cols:
        raise ValueError(f"{tier_label} outer predictions missing required columns: {miss_cols}")

    obs_protocols = set(preds_df["protocol"].astype(str).tolist())
    exp_protocols = set(CANONICAL_M4_PROTOCOL_OUTER_FOLDS.keys())
    if obs_protocols != exp_protocols:
        raise ValueError(
            f"{tier_label} outer predictions protocol coverage mismatch: "
            f"observed={sorted(obs_protocols)}, expected={sorted(exp_protocols)}."
        )

    for proto, exp_folds_fs in sorted(CANONICAL_M4_PROTOCOL_OUTER_FOLDS.items()):
        exp_folds = set(exp_folds_fs)
        sub_proto = preds_df[preds_df["protocol"].astype(str) == proto]
        all_proto_folds = set(sub_proto["outer_fold"].astype(str).tolist())
        extra_proto_folds = sorted(all_proto_folds - exp_folds)
        if extra_proto_folds:
            raise ValueError(
                f"{tier_label} outer predictions contain unexpected outer_fold(s) {extra_proto_folds} "
                f"in protocol={proto!r}."
            )
        for lin in CANONICAL_LINEAGES:
            sub_pl = sub_proto[sub_proto["lineage"].astype(str) == lin]
            obs_folds = set(sub_pl["outer_fold"].astype(str).tolist())
            if obs_folds != exp_folds:
                raise ValueError(
                    f"{tier_label} outer predictions incomplete for protocol={proto!r}, lineage={lin!r}: "
                    f"observed_folds={sorted(obs_folds)}, expected_folds={sorted(exp_folds)}."
                )


def _validate_m4_prerequisites(
    repo_root: Path,
    *,
    stage: str = STAGE_NAME,
) -> List[Path]:
    """Strictly verify real M4 Tier-1 and Tier-2 completion prerequisites before running M3."""
    root = repo_root.resolve()
    t1_summary_path = (root / "artifacts" / "m4" / "tier1" / "tier1_summary_report.json").resolve()
    t1_preds_path = (root / "artifacts" / "m4" / "tier1" / "tier1_outer_predictions.parquet").resolve()
    t1_attr_path = (root / "artifacts" / "m4" / "tier1" / "tier1_gene_attributions.parquet").resolve()
    t2_summary_path = (root / "artifacts" / "m4" / "tier2" / "tier2_summary_report.json").resolve()
    t2_preds_path = (root / "artifacts" / "m4" / "tier2" / "tier2_outer_predictions.parquet").resolve()

    for p in (t1_summary_path, t1_preds_path, t1_attr_path, t2_summary_path, t2_preds_path):
        if not p.is_file():
            raise FileNotFoundError(
                f"M3 depends on verified M4_TIER1 & M4_TIER2 completion, but required artifact '{p}' is missing."
            )

    with guarded_open(t1_summary_path, "rb", stage=stage, repo_root=root, compute_sha256=True) as fh:
        t1_summary = json.loads(fh.read().decode("utf-8"))
    if not isinstance(t1_summary, dict):
        raise ValueError(f"Malformed Tier-1 summary report at '{t1_summary_path}'.")
    if not str(t1_summary.get("schema_version", "")).startswith("2.7"):
        raise ValueError(
            f"Tier-1 summary report schema_version invalid: {t1_summary.get('schema_version')!r}"
        )
    t1_n_preds = int(t1_summary.get("n_outer_prediction_rows", 0))
    t1_macro = t1_summary.get("macro_avg_3lineages")
    if t1_n_preds <= 0 or not isinstance(t1_macro, list) or len(t1_macro) == 0:
        raise ValueError(
            f"Tier-1 summary report incomplete (n_outer_prediction_rows={t1_n_preds}, "
            f"macro_avg_3lineages_len={len(t1_macro) if isinstance(t1_macro, list) else -1})."
        )

    validate_path_access(t1_preds_path, stage=stage, mode="rb", repo_root=root, compute_sha256=True)
    t1_preds_df = pd.read_parquet(t1_preds_path)
    if len(t1_preds_df) <= 0 or len(t1_preds_df) != t1_n_preds:
        raise ValueError(
            f"Tier-1 outer predictions row count mismatch: parquet={len(t1_preds_df)}, "
            f"summary={t1_n_preds}."
        )
    _validate_outer_predictions_coverage(t1_preds_df, tier_label="Tier-1")

    validate_path_access(t1_attr_path, stage=stage, mode="rb", repo_root=root, compute_sha256=True)
    t1_attr_df = pd.read_parquet(t1_attr_path)
    if "n_gene_attribution_rows" in t1_summary:
        exp_n_attr = int(t1_summary["n_gene_attribution_rows"])
        if exp_n_attr <= 0 or len(t1_attr_df) != exp_n_attr:
            raise ValueError(
                f"Tier-1 gene attributions row count mismatch: parquet={len(t1_attr_df)}, "
                f"summary={exp_n_attr}."
            )
    req_attr_cols = {
        "protocol",
        "outer_fold",
        "lineage",
        "representation",
        "model_name",
        "gene",
        "diff_attr_LM_minus_PT",
    }
    miss_attr_cols = sorted(req_attr_cols - set(t1_attr_df.columns))
    if miss_attr_cols:
        raise ValueError(f"Tier-1 gene attributions missing required columns: {miss_attr_cols}")
    if len(t1_attr_df) == 0:
        raise ValueError("Tier-1 gene attributions parquet is empty.")

    def _validate_attr_groups(attr_df: pd.DataFrame, *, tier_label: str) -> None:
        for (proto_g, mname_g, rep_g, lin_g), sub_grp in attr_df.groupby(
            ["protocol", "model_name", "representation", "lineage"], sort=True, dropna=False
        ):
            proto_s = str(proto_g)
            if proto_s not in CANONICAL_M4_PROTOCOL_OUTER_FOLDS:
                raise ValueError(
                    f"{tier_label} gene attributions contain unknown protocol={proto_s!r} "
                    f"in group ({proto_g!r}, {mname_g!r}, {rep_g!r}, {lin_g!r})."
                )
            exp_grp_folds = set(CANONICAL_M4_PROTOCOL_OUTER_FOLDS[proto_s])
            raw_grp_folds = set(sub_grp["outer_fold"].astype(str).tolist())
            grp_scores = pd.to_numeric(sub_grp["diff_attr_LM_minus_PT"], errors="coerce")
            all_finite = bool(np.all(np.isfinite(grp_scores.to_numpy(dtype=np.float64))))
            fin_grp_folds = set(sub_grp.loc[np.isfinite(grp_scores), "outer_fold"].astype(str).tolist())
            if raw_grp_folds != exp_grp_folds or fin_grp_folds != exp_grp_folds or not all_finite:
                raise ValueError(
                    f"{tier_label} gene attributions invalid/incomplete for "
                    f"({proto_s}/{mname_g}/{rep_g}/{lin_g}): "
                    f"raw_folds={sorted(raw_grp_folds)}, finite_folds={sorted(fin_grp_folds)}, "
                    f"all_finite={all_finite}, expected={sorted(exp_grp_folds)}."
                )

    _validate_attr_groups(t1_attr_df, tier_label="Tier-1")
    exp_jdev_folds = set(CANONICAL_JOINTDEV_OUTER_FOLDS)
    for lin in CANONICAL_LINEAGES:
        sub_a = t1_attr_df[
            (t1_attr_df["protocol"].astype(str) == "JointDev_5Fold")
            & (t1_attr_df["model_name"].astype(str) == "PairedBgMIL")
            & (t1_attr_df["representation"].astype(str) == "PCA-32")
            & (t1_attr_df["lineage"].astype(str) == lin)
        ]
        if set(sub_a["outer_fold"].astype(str).tolist()) != exp_jdev_folds:
            raise ValueError(
                f"Tier-1 gene attributions missing required canonical group "
                f"JointDev_5Fold/PairedBgMIL/PCA-32/{lin}."
            )

    with guarded_open(t2_summary_path, "rb", stage=stage, repo_root=root, compute_sha256=True) as fh:
        t2_summary = json.loads(fh.read().decode("utf-8"))
    if not isinstance(t2_summary, dict):
        raise ValueError(f"Malformed Tier-2 summary report at '{t2_summary_path}'.")
    if not str(t2_summary.get("schema_version", "")).startswith("2.7"):
        raise ValueError(
            f"Tier-2 summary report schema_version invalid: {t2_summary.get('schema_version')!r}"
        )
    parity = t2_summary.get("colab_gpu_parity")
    if not isinstance(parity, dict) or parity.get("overall_pass") is not True:
        raise ValueError(
            f"Tier-2 summary report failed colab_gpu_parity.overall_pass gate: {parity!r}"
        )
    t2_t1_macro = t2_summary.get("table_t1_macro_avg")
    t2_t2_macro = t2_summary.get("table_t2_macro_avg")
    t2_n_preds = int(t2_summary.get("n_tier2_prediction_rows", 0))
    t2_n_comb = int(t2_summary.get("n_combined_prediction_rows", 0))
    if (
        not isinstance(t2_t1_macro, list)
        or len(t2_t1_macro) == 0
        or not isinstance(t2_t2_macro, list)
        or len(t2_t2_macro) == 0
        or t2_n_preds <= 0
        or t2_n_comb <= 0
    ):
        raise ValueError(
            f"Tier-2 summary report incomplete: n_tier2_prediction_rows={t2_n_preds}, "
            f"n_combined_prediction_rows={t2_n_comb}, "
            f"table_t1_len={len(t2_t1_macro) if isinstance(t2_t1_macro, list) else -1}, "
            f"table_t2_len={len(t2_t2_macro) if isinstance(t2_t2_macro, list) else -1}."
        )

    t2_attr_path = (root / "artifacts" / "m4" / "tier2" / "tier2_gene_attributions.parquet").resolve()
    extra_validated: List[Path] = []
    if t2_attr_path.is_file():
        validate_path_access(t2_attr_path, stage=stage, mode="rb", repo_root=root, compute_sha256=True)
        t2_attr_df = pd.read_parquet(t2_attr_path)
        req_t2_attr_cols = {
            "protocol",
            "outer_fold",
            "lineage",
            "representation",
            "model_name",
            "bag_key",
            "donor_uid",
            "tissue_type",
            "gene",
            "operator_gene_weight",
            "gene_attribution",
        }
        miss_t2_attr = sorted(req_t2_attr_cols - set(t2_attr_df.columns))
        if miss_t2_attr:
            raise ValueError(f"Tier-2 gene attributions missing required writer columns: {miss_t2_attr}")
        if "n_tier2_gene_attribution_rows" in t2_summary:
            exp_n_t2_attr = int(t2_summary["n_tier2_gene_attribution_rows"])
            if exp_n_t2_attr < 0 or len(t2_attr_df) != exp_n_t2_attr:
                raise ValueError(
                    f"Tier-2 gene attributions row count mismatch: parquet={len(t2_attr_df)}, "
                    f"summary={exp_n_t2_attr}."
                )
        if len(t2_attr_df) > 0:
            w_num = pd.to_numeric(t2_attr_df["operator_gene_weight"], errors="coerce").to_numpy(dtype=np.float64)
            ga_num = pd.to_numeric(t2_attr_df["gene_attribution"], errors="coerce").to_numpy(dtype=np.float64)
            if not (bool(np.all(np.isfinite(w_num))) and bool(np.all(np.isfinite(ga_num)))):
                raise ValueError("Tier-2 gene attributions contain non-finite operator_gene_weight or gene_attribution.")
            allowed_t2_lineages = {*CANONICAL_LINEAGES, "PanImmune"}
            bad_t2_lin = sorted(set(t2_attr_df["lineage"].astype(str).tolist()) - allowed_t2_lineages)
            if bad_t2_lin:
                raise ValueError(f"Tier-2 gene attributions contain unexpected lineage(s): {bad_t2_lin}")
            bad_t2_tis = sorted(set(t2_attr_df["tissue_type"].astype(str).tolist()) - {"PT", "LM", "NC", "NL"})
            if bad_t2_tis:
                raise ValueError(f"Tier-2 gene attributions contain unexpected tissue_type(s): {bad_t2_tis}")
            for (proto_g, mname_g, rep_g, lin_g), sub_grp in t2_attr_df.groupby(
                ["protocol", "model_name", "representation", "lineage"], sort=True, dropna=False
            ):
                proto_s = str(proto_g)
                if proto_s not in CANONICAL_M4_PROTOCOL_OUTER_FOLDS:
                    raise ValueError(
                        f"Tier-2 gene attributions contain unknown protocol={proto_s!r} "
                        f"in group ({proto_g!r}, {mname_g!r}, {rep_g!r}, {lin_g!r})."
                    )
                exp_grp_folds = set(CANONICAL_M4_PROTOCOL_OUTER_FOLDS[proto_s])
                obs_grp_folds = set(sub_grp["outer_fold"].astype(str).tolist())
                extra_grp_folds = sorted(obs_grp_folds - exp_grp_folds)
                if not obs_grp_folds or extra_grp_folds:
                    raise ValueError(
                        f"Tier-2 gene attributions contain invalid outer_fold(s) for "
                        f"({proto_s}/{mname_g}/{rep_g}/{lin_g}): "
                        f"observed={sorted(obs_grp_folds)}, expected_subset_of={sorted(exp_grp_folds)}."
                    )
        extra_validated.append(t2_attr_path)

    validate_path_access(t2_preds_path, stage=stage, mode="rb", repo_root=root, compute_sha256=True)
    t2_preds_df = pd.read_parquet(t2_preds_path)
    if len(t2_preds_df) <= 0 or len(t2_preds_df) != t2_n_preds:
        raise ValueError(
            f"Tier-2 outer predictions row count mismatch: parquet={len(t2_preds_df)}, "
            f"summary={t2_n_preds}."
        )
    expected_comb = len(t1_preds_df) + len(t2_preds_df)
    if t2_n_comb != expected_comb:
        raise ValueError(
            f"Tier-2 n_combined_prediction_rows mismatch: summary={t2_n_comb}, "
            f"len(tier1)+len(tier2)={expected_comb}."
        )
    _validate_outer_predictions_coverage(t2_preds_df, tier_label="Tier-2")

    return [t1_summary_path, t1_preds_path, t1_attr_path, t2_summary_path, t2_preds_path, *extra_validated]


def _assert_dev_manifests_pure(
    repo_root: Path,
    *,
    stage: str = STAGE_NAME,
) -> None:
    """Verify M1/M2 index manifests contain ONLY Dev cohorts BEFORE opening any expression matrices."""
    root = repo_root.resolve()
    qc_summary_path = (root / "artifacts" / "m1" / "library_qc_summary.csv").resolve()
    bags_index_path = (root / "artifacts" / "m2" / "lineage_bags_index.parquet").resolve()

    validate_path_access(qc_summary_path, stage=stage, mode="rb", repo_root=root, compute_sha256=True)
    qc_df = pd.read_csv(qc_summary_path)
    qc_cohorts = set(qc_df["cohort_id"].astype(str).tolist())
    bad_qc = sorted(qc_cohorts - ALLOWED_DEV_COHORTS)
    if bad_qc:
        raise RuntimeError(
            f"ANTI-LEAKAGE BLOCK: non-Dev cohort(s) {bad_qc} found in '{qc_summary_path}' BEFORE matrix load!"
        )

    validate_path_access(bags_index_path, stage=stage, mode="rb", repo_root=root, compute_sha256=True)
    idx_df = pd.read_parquet(bags_index_path)
    idx_cohorts = set(idx_df["cohort_id"].astype(str).tolist())
    bad_idx = sorted(idx_cohorts - ALLOWED_DEV_COHORTS)
    if bad_idx:
        raise RuntimeError(
            f"ANTI-LEAKAGE BLOCK: non-Dev cohort(s) {bad_idx} found in '{bags_index_path}' BEFORE matrix load!"
        )


def _load_dev_qc_pass_libraries(
    repo_root: Path,
    *,
    stage: str = STAGE_NAME,
) -> Tuple[List[LibraryExpressionMatrix], List[Path]]:
    """Load all Dev M1 QC-pass libraries via firewall for hk200 100% library-level detection."""
    root = repo_root.resolve()
    qc_summary_path = (root / "artifacts" / "m1" / "library_qc_summary.csv").resolve()
    validate_path_access(qc_summary_path, stage=stage, mode="rb", repo_root=root, compute_sha256=True)
    qc_df = pd.read_csv(qc_summary_path)
    qc_df = qc_df.sort_values(["cohort_id", "donor_uid", "tissue_type", "library_uid"]).reset_index(drop=True)

    libs: List[LibraryExpressionMatrix] = []
    accessed: List[Path] = [qc_summary_path]

    for row in qc_df.itertuples(index=False):
        bundle_dir = (root / str(row.bundle_rel_dir)).resolve()
        if not bundle_dir.is_relative_to(root):
            raise RuntimeError(f"Path escape blocked on bundle_rel_dir: {row.bundle_rel_dir!r}")
        meta_path = (bundle_dir / "library_meta.json").resolve()
        mat_path = (bundle_dir / "qc_pass_matrix.npz").resolve()

        with guarded_open(meta_path, "rb", stage=stage, repo_root=root, compute_sha256=True) as fh:
            meta = json.loads(fh.read().decode("utf-8"))
        cohort_id = str(meta["cohort_id"])
        if cohort_id in EXTERNAL_COHORT_IDS or cohort_id not in ALLOWED_DEV_COHORTS:
            raise RuntimeError(
                f"ANTI-LEAKAGE BLOCK: non-Dev cohort {cohort_id!r} encountered in Dev M3 library loader!"
            )
        validate_path_access(mat_path, stage=stage, mode="rb", repo_root=root, compute_sha256=True)
        mat = sp.load_npz(mat_path).tocsr()

        accessed.extend([meta_path, mat_path])
        libs.append(
            LibraryExpressionMatrix(
                cohort_id=str(meta["cohort_id"]),
                donor_uid=str(meta["donor_uid"]),
                tissue_type=str(meta["tissue_type"]),
                lesion_uid=str(meta["lesion_uid"]),
                library_uid=str(meta["library_uid"]),
                genes=np.asarray(meta["genes"], dtype=object),
                matrix=mat,
                value_scale=str(meta["value_scale"]),
                measured_genes=frozenset(str(g) for g in meta["mask"]["measured_genes"]),
            )
        )

    return libs, accessed


def _build_full_loadings_dataframe(
    programs: Sequence[DiscoveredStableProgram],
    gate_axis_genes: Sequence[str],
) -> pd.DataFrame:
    """Build strictly typed full G_gate 5-fold mean loading table for downstream M7 pathway GSEA."""
    unique_gate = [str(g) for g in dict.fromkeys(gate_axis_genes)]
    if not programs:
        return pd.DataFrame(
            {
                "gene": pd.Series(unique_gate, dtype="object"),
            }
        )
    data: Dict[str, Any] = {"gene": unique_gate}
    for prog in programs:
        data[prog.program_id] = np.asarray(prog.full_gate_weights, dtype=np.float64)
    df = pd.DataFrame(data)
    df["gene"] = df["gene"].astype("object")
    for prog in programs:
        df[prog.program_id] = df[prog.program_id].astype("float64")
    return df


def run_m3_pipeline(
    repo_root: Path,
    *,
    require_m4_tier2: bool = True,
    max_cells_per_donor_tissue: int = NMF_MAX_CELLS_PER_DONOR_TISSUE,
    n_hvg: int = NMF_N_HVG,
    n_components: int = NMF_N_COMPONENTS,
    n_restarts: int = NMF_N_RESTARTS,
    max_iter: int = NMF_MAX_ITER,
    min_within_fold_silhouette: float = NMF_MIN_WITHIN_FOLD_SILHOUETTE,
    min_cross_fold_cosine: float = NMF_MIN_CROSS_FOLD_COSINE,
    top_n_genes: int = NMF_TOP_GENES,
    hk_primary_size: int = HK_PRIMARY_SIZE,
    hk_sensitivity_size: int = HK_SENSITIVITY_SIZE,
    n_perm_nes: int = 1000,
    register_provenance: bool = True,
    require_full_dev_manifest: bool = True,
    output_dir: Optional[Path] = None,
    allow_non_canonical_test_overrides: bool = False,
    n_workers: int = 1,
) -> Dict[str, Any]:
    """Execute complete CPU-only M3 pipeline inside active OS sandbox.

    Canonical production outputs under `artifacts/m3/` are immutable against non-canonical
    overrides: any override of frozen hyperparameters, M4 Tier-2 lock, Dev manifest check,
    or provenance registration MUST pass `allow_non_canonical_test_overrides=True` AND target
    an explicit non-canonical `output_dir` outside `artifacts/m3/`.
    """
    if n_workers < 1:
        raise ValueError("n_workers must be >= 1")
    t_start = time.perf_counter()
    root = repo_root.resolve()
    canonical_out_dir = (root / "artifacts" / "m3").resolve()
    resolved_out_dir = canonical_out_dir if output_dir is None else Path(output_dir).resolve()
    if not resolved_out_dir.is_relative_to(root):
        raise ValueError(f"M3 output_dir must reside inside repo_root={root}, got {resolved_out_dir}")

    # 0. Guard canonical production output directory against test/override contamination
    active_overrides: List[str] = []
    if not require_m4_tier2:
        active_overrides.append("require_m4_tier2=False")
    if max_cells_per_donor_tissue != NMF_MAX_CELLS_PER_DONOR_TISSUE:
        active_overrides.append(f"max_cells_per_donor_tissue={max_cells_per_donor_tissue}")
    if n_hvg != NMF_N_HVG:
        active_overrides.append(f"n_hvg={n_hvg}")
    if n_components != NMF_N_COMPONENTS:
        active_overrides.append(f"n_components={n_components}")
    if n_restarts != NMF_N_RESTARTS:
        active_overrides.append(f"n_restarts={n_restarts}")
    if max_iter != NMF_MAX_ITER:
        active_overrides.append(f"max_iter={max_iter}")
    if min_within_fold_silhouette != NMF_MIN_WITHIN_FOLD_SILHOUETTE:
        active_overrides.append(f"min_within_fold_silhouette={min_within_fold_silhouette}")
    if min_cross_fold_cosine != NMF_MIN_CROSS_FOLD_COSINE:
        active_overrides.append(f"min_cross_fold_cosine={min_cross_fold_cosine}")
    if top_n_genes != NMF_TOP_GENES:
        active_overrides.append(f"top_n_genes={top_n_genes}")
    if hk_primary_size != HK_PRIMARY_SIZE:
        active_overrides.append(f"hk_primary_size={hk_primary_size}")
    if hk_sensitivity_size != HK_SENSITIVITY_SIZE:
        active_overrides.append(f"hk_sensitivity_size={hk_sensitivity_size}")
    if n_perm_nes != 1000:
        active_overrides.append(f"n_perm_nes={n_perm_nes}")
    if not register_provenance:
        active_overrides.append("register_provenance=False")
    if not require_full_dev_manifest:
        active_overrides.append("require_full_dev_manifest=False")

    if active_overrides:
        if not allow_non_canonical_test_overrides:
            raise ValueError(
                f"Non-canonical M3 overrides {active_overrides} require explicit "
                f"allow_non_canonical_test_overrides=True and a non-canonical output_dir."
            )
        if resolved_out_dir == canonical_out_dir or resolved_out_dir.is_relative_to(canonical_out_dir):
            raise ValueError(
                f"Refusing to write non-canonical M3 run ({active_overrides}) into canonical "
                f"production directory '{canonical_out_dir}'; supply a separate non-canonical output_dir."
            )

    # 1. MANDATORY OS-level sandbox isolation guard BEFORE opening ANY file!
    sb_info = assert_stage_sandbox_active(STAGE_NAME, repo_root=root)

    # 2. Enforce real M4 Tier-1 & Tier-2 prerequisite lock per configs/stage_test_dag.yaml
    input_paths: List[Path] = []
    if require_m4_tier2:
        input_paths.extend(_validate_m4_prerequisites(root, stage=STAGE_NAME))

    # 3. Load frozen static configs strictly through guarded_open
    subpop_cfg_path = (root / "configs" / "frozen_subpop_gates.yaml").resolve()
    gate_axis_path = (root / "configs" / "gate_axis_g_gate.txt").resolve()
    ledger_path = (root / "configs" / "static_exposure_ledger.json").resolve()
    splits_path = (root / "artifacts" / "m1" / "donor_splits.json").resolve()

    subpop_cfg = load_frozen_subpop_gates_config(subpop_cfg_path, stage=STAGE_NAME, repo_root=root)
    with guarded_open(gate_axis_path, "rb", stage=STAGE_NAME, repo_root=root, compute_sha256=True) as fh:
        gate_axis_genes = list(
            dict.fromkeys(
                line.strip()
                for line in fh.read().decode("utf-8").splitlines()
                if line.strip() and not line.lstrip().startswith("#")
            )
        )
    if not gate_axis_genes:
        raise ValueError(f"Gate axis file {gate_axis_path} contains zero genes")
    exposure_ledger = load_static_exposure_ledger(ledger_path, stage=STAGE_NAME, repo_root=root)
    with guarded_open(splits_path, "rb", stage=STAGE_NAME, repo_root=root, compute_sha256=True) as fh:
        donor_splits = json.loads(fh.read().decode("utf-8"))
    input_paths.extend([subpop_cfg_path, gate_axis_path, ledger_path, splits_path])

    # Verify donor_splits & M1/M2 manifests contain ONLY Dev cohorts BEFORE opening any matrix!
    split_cohorts = set(str(c) for c in donor_splits.get("cohorts", []))
    bad_split_cohorts = sorted(split_cohorts - ALLOWED_DEV_COHORTS)
    if bad_split_cohorts:
        raise RuntimeError(
            f"ANTI-LEAKAGE BLOCK: non-Dev cohort(s) {bad_split_cohorts} in donor_splits.json!"
        )
    expected_library_uids: List[str] = []
    for _donor_uid, d_info in sorted(donor_splits["donor_summary"].items()):
        c_id = str(d_info.get("cohort_id", ""))
        if c_id not in ALLOWED_DEV_COHORTS:
            raise RuntimeError(
                f"ANTI-LEAKAGE BLOCK: non-Dev cohort {c_id!r} in donor_splits.json donor_summary!"
            )
        for u in d_info.get("library_uids", []):
            expected_library_uids.append(str(u))
    if require_full_dev_manifest and len(expected_library_uids) != 81:
        raise ValueError(
            f"Full Dev manifest requires 81 library_uids in donor_splits.json, found {len(expected_library_uids)}."
        )
    expected_library_uids_opt: Optional[List[str]] = expected_library_uids if expected_library_uids else None

    _assert_dev_manifests_pure(root, stage=STAGE_NAME)

    # 4. Load M4 outer gene attributions (Tier-1 + optional Tier-2)
    gene_attr_df, attr_paths, attr_source = load_m4_outer_gene_attributions(root, stage=STAGE_NAME)
    input_paths.extend(attr_paths)

    # 5. Load ALL Dev M2 pure-lineage bags (including <50-cell pure bags for NMF pooling per Part 03 §3.1)
    #    and ALL M1 QC-pass libraries via firewall
    all_bags, bag_accessed = load_lineage_bags_from_m1_m2(
        root,
        lineage=None,
        eligible_only=False,
        stage=STAGE_NAME,
    )
    input_paths.extend(bag_accessed)

    dev_libraries, lib_accessed = _load_dev_qc_pass_libraries(root, stage=STAGE_NAME)
    input_paths.extend(lib_accessed)

    bags_by_lineage: Dict[str, List[BagExpressionInput]] = {lin: [] for lin in CANONICAL_LINEAGES}
    for b in all_bags:
        if b.cohort_id in EXTERNAL_COHORT_IDS or b.cohort_id not in ALLOWED_DEV_COHORTS:
            raise RuntimeError(
                f"ANTI-LEAKAGE BLOCK: non-Dev cohort {b.cohort_id!r} encountered in Dev M3 bags!"
            )
        if b.lineage in bags_by_lineage:
            bags_by_lineage[b.lineage].append(b)

    # 6. Evaluate three-valued SubpopulationSpec across every Dev lineage bag
    subpop_evals: List[BagSubpopEvaluation] = []
    subpop_evals_by_bag_key: Dict[str, BagSubpopEvaluation] = {}
    for lin in CANONICAL_LINEAGES:
        for bag in bags_by_lineage[lin]:
            ev = evaluate_bag_subpopulations(bag, gate_axis_genes, subpop_cfg)
            subpop_evals.append(ev)
            subpop_evals_by_bag_key[bag.bag_key] = ev
    subpop_audit_df = build_subpop_library_audit_table(subpop_evals, subpop_cfg=subpop_cfg)

    # 7. Discover cross-fold stable consensus NMF programs per lineage on JointDev_5Fold outer training folds
    outer_folds = donor_splits["protocols"]["JointDev_5Fold"]["outer_folds"]
    programs_by_lineage: Dict[str, List[DiscoveredStableProgram]] = {}
    fold_diagnostics: Dict[str, List[Dict[str, Any]]] = {}
    all_stable_programs: List[DiscoveredStableProgram] = []

    def discover_lineage(lin, executor=None):
        t_lin = time.perf_counter()
        progs, f_results = discover_consensus_nmf_programs_for_lineage(
            bags_by_lineage[lin],
            outer_folds,
            gate_axis_genes,
            lineage=lin,
            subpop_cfg=subpop_cfg,
            max_cells_per_donor_tissue=max_cells_per_donor_tissue,
            n_hvg=n_hvg,
            n_components=n_components,
            n_restarts=n_restarts,
            max_iter=max_iter,
            min_within_fold_silhouette=min_within_fold_silhouette,
            min_cross_fold_cosine=min_cross_fold_cosine,
            top_n_genes=top_n_genes,
            executor=executor,
        )
        print(
            f"[M3-NMF] {lin:8s} | stable_programs={len(progs)} | "
            f"elapsed={time.perf_counter() - t_lin:.1f}s | peak_RSS={_peak_cpu_rss_mib():.0f} MiB",
            flush=True,
        )
        return progs, f_results

    with threadpool_limits(limits=1):
        if n_workers == 1:
            discovered = [discover_lineage(lin) for lin in CANONICAL_LINEAGES]
        else:
            with ProcessPoolExecutor(max_workers=n_workers, mp_context=multiprocessing.get_context("spawn")) as pool:
                with ThreadPoolExecutor(max_workers=len(CANONICAL_LINEAGES)) as coordinators:
                    discovered = list(coordinators.map(
                        lambda lin: discover_lineage(lin, pool), CANONICAL_LINEAGES
                    ))

    for lin, (progs, f_results) in zip(CANONICAL_LINEAGES, discovered, strict=True):
        programs_by_lineage[lin] = progs
        all_stable_programs.extend(progs)
        fold_diagnostics[lin] = [
            {
                "fold_id": fr.fold_id,
                "n_sampled_cells": fr.n_sampled_cells,
                "n_donors_in_fold": fr.n_donors_in_fold,
                "n_hvg": len(fr.hvg_genes),
                "hvg_genes": list(fr.hvg_genes),
                "sigma_f": [float(x) for x in fr.sigma_f],
                "n_raw_components": fr.n_raw_components,
                "n_after_outlier_filter": fr.n_after_outlier_filter,
                "n_clusters_retained": fr.n_clusters_retained,
                "cluster_silhouettes": [float(s) for s in fr.cluster_silhouettes],
            }
            for fr in f_results
        ]

    # 8. Construct frozen hk200 / hk400 reference panels inside G_gate excluding gate genes & U_r P_r
    all_program_genes = frozenset(g for prog in all_stable_programs for g in prog.top_genes)
    all_gate_excl = get_all_gate_exclusion_genes(subpop_cfg, include_m2_exclusion_compartments=True)

    hk_result = build_hk_reference_panels(
        dev_libraries,
        gate_axis_genes,
        excluded_gate_genes=all_gate_excl,
        excluded_program_genes=all_program_genes,
        expected_library_uids=expected_library_uids_opt,
        require_full_dev_manifest=require_full_dev_manifest,
        primary_size=hk_primary_size,
        sensitivity_size=hk_sensitivity_size,
    )
    print(
        f"[M3-HK] status={hk_result.status} | step={hk_result.selected_step} | "
        f"pool={hk_result.n_pool_at_selected_step} | hk200={len(hk_result.hk200_genes)} | "
        f"hk400={len(hk_result.hk400_genes)}",
        flush=True,
    )

    # 9. Scope Binding Closure (Branches A / B / C1 / C2) & M4 Model-Attribution NES Linkage
    all_scope_eval_tuples: List[
        Tuple[DiscoveredStableProgram, ScopeBindingResult, Mapping[str, ScopeDevEvaluation]]
    ] = []
    bound_programs_all: List[Tuple[DiscoveredStableProgram, ScopeBindingResult, ScopeDevEvaluation]] = []
    bound_with_nes_by_lineage: Dict[
        str,
        List[Tuple[DiscoveredStableProgram, ScopeBindingResult, ScopeDevEvaluation, ProgramAttributionNESResult]],
    ] = {lin: [] for lin in CANONICAL_LINEAGES}

    if hk_result.status != HK_STATUS_INSUFFICIENT:
        for lin in CANONICAL_LINEAGES:
            for prog in programs_by_lineage[lin]:
                scope_eval_map: Dict[str, ScopeDevEvaluation] = {}
                for sp_enum in CANONICAL_SUBPOP_ENUMS[lin]:
                    scope_eval_map[sp_enum] = evaluate_program_scope_on_dev(
                        program=prog,
                        subpop_enum=sp_enum,
                        lineage_bags=bags_by_lineage[lin],
                        subpop_evals_by_bag_key=subpop_evals_by_bag_key,
                        hk_reference_genes=hk_result.hk200_genes,
                        gate_axis_genes=gate_axis_genes,
                        subpop_cfg=subpop_cfg,
                    )
                binding = bind_unique_scope_for_program(
                    program_id=prog.program_id,
                    lineage=lin,
                    scope_evaluations=scope_eval_map,
                )
                all_scope_eval_tuples.append((prog, binding, scope_eval_map))
                if binding.status == SCOPE_STATUS_BOUND and binding.bound_scope is not None:
                    bound_ev = scope_eval_map[binding.bound_scope]
                    bound_programs_all.append((prog, binding, bound_ev))
                    nes_res = compute_program_attribution_nes(
                        program_id=prog.program_id,
                        lineage=lin,
                        program_genes=prog.top_genes,
                        gene_attributions_df=gene_attr_df,
                        attribution_source=attr_source,
                        expected_outer_folds=CANONICAL_JOINTDEV_OUTER_FOLDS,
                        strict_missing_raise=True,
                        n_perm=n_perm_nes,
                    )
                    bound_with_nes_by_lineage[lin].append((prog, binding, bound_ev, nes_res))

    scope_audit_df = build_program_scope_audit_table(all_scope_eval_tuples)
    full_loadings_df = _build_full_loadings_dataframe(all_stable_programs, gate_axis_genes)

    # 10. Within-lineage candidate ranking preview (Master §2.1.2)
    lineage_rankings: Dict[str, Any] = {}
    for lin in CANONICAL_LINEAGES:
        lineage_rankings[lin] = rank_lineage_candidates_preview(
            lineage=lin,
            bound_entries=bound_with_nes_by_lineage[lin],
            exposure_ledger=exposure_ledger,
        )

    # 11. Dev 5-level full-gate attrition rehearsal waterfall & All_<Lineage> composition/state decomposition
    dev_attrition_df = rehearse_dev_five_gate_attrition(
        donor_splits=donor_splits,
        lineage_bags_by_lineage=bags_by_lineage,
        subpop_evals_by_bag_key=subpop_evals_by_bag_key,
        hk_reference_genes=hk_result.hk200_genes,
        hk_panel_status=hk_result.status,
        bound_programs=bound_programs_all,
        subpop_cfg=subpop_cfg,
        n_workers=n_workers,
    )
    subpop_decomp_df = build_subpop_decomposition_table(
        bound_programs=bound_programs_all,
        lineage_bags_by_lineage=bags_by_lineage,
        subpop_evals_by_bag_key=subpop_evals_by_bag_key,
        hk_reference_genes=hk_result.hk200_genes,
        hk_panel_status=hk_result.status,
        subpop_cfg=subpop_cfg,
    )

    # 12. Write all 9 outputs under resolved_out_dir strictly via firewall-validated paths
    out_dir = resolved_out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    hk_diag_path = out_dir / "hk_panel_stability_diagnostic.csv"
    hk_json_path = out_dir / "hk_reference_panels.json"
    subpop_audit_path = out_dir / "m3_subpop_library_audit.csv"
    scope_audit_path = out_dir / "m3_program_scope_audit.csv"
    loadings_path = out_dir / "program_full_loadings.parquet"
    attrition_path = out_dir / "dev_full_gate_attrition_audit.csv"
    subpop_decomp_path = out_dir / "m3_subpop_decomposition_audit.csv"
    programs_json_path = out_dir / "m3_discovered_programs.json"
    summary_json_path = out_dir / "m3_summary_report.json"

    for p_out, df_out, fmt in (
        (hk_diag_path, hk_result.diagnostic_df, "csv"),
        (subpop_audit_path, subpop_audit_df, "csv"),
        (scope_audit_path, scope_audit_df, "csv"),
        (loadings_path, full_loadings_df, "parquet"),
        (attrition_path, dev_attrition_df, "csv"),
        (subpop_decomp_path, subpop_decomp_df, "csv"),
    ):
        resolved_out = validate_path_access(p_out, stage=STAGE_NAME, mode="wb", repo_root=root)
        if fmt == "parquet":
            df_out.to_parquet(resolved_out, index=False)
        else:
            df_out.to_csv(resolved_out, index=False)

    hk_payload = _clean_json(
        {
            "schema_version": "2.7.0",
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            **hk_result.to_metadata_dict(),
        }
    )
    with guarded_open(hk_json_path, "w", stage=STAGE_NAME, repo_root=root, encoding="utf-8") as fh:
        json.dump(hk_payload, fh, indent=2, sort_keys=True)
        fh.write("\n")

    programs_payload = _clean_json(
        {
            "schema_version": "2.7.0",
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "hk_panel_status": hk_result.status,
            "confirmatory_family_closed_due_to_hk": hk_result.status == HK_STATUS_INSUFFICIENT,
            "attribution_source": attr_source,
            "n_stable_programs_total": len(all_stable_programs),
            "n_bound_programs_total": len(bound_programs_all),
            "stable_programs_summary": [
                {
                    "program_id": p.program_id,
                    "lineage": p.lineage,
                    "min_cross_fold_cosine": p.min_cross_fold_cosine,
                    "cross_fold_cosines": {str(k): v for k, v in p.cross_fold_cosines.items()},
                    "top_genes": list(p.top_genes),
                    "top_gene_weights": p.top_gene_weights,
                }
                for p in all_stable_programs
            ],
            "lineage_rankings": lineage_rankings,
        }
    )
    with guarded_open(programs_json_path, "w", stage=STAGE_NAME, repo_root=root, encoding="utf-8") as fh:
        json.dump(programs_payload, fh, indent=2, sort_keys=True)
        fh.write("\n")

    summary_payload = _clean_json(
        {
            "schema_version": "2.7.0",
            "stage": STAGE_NAME,
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "sandbox_info": sb_info,
            "compute_device": "cpu_only",
            "output_dir_rel": out_dir.relative_to(root).as_posix(),
            "non_canonical_overrides": active_overrides,
            "total_wall_seconds": round(time.perf_counter() - t_start, 2),
            "peak_cpu_rss_mib": _peak_cpu_rss_mib(),
            "require_m4_tier2": bool(require_m4_tier2),
            "require_full_dev_manifest": bool(require_full_dev_manifest),
            "attribution_source": attr_source,
            "n_dev_libraries_checked_for_hk": hk_result.n_libraries_checked,
            "hk_panel_status": hk_result.status,
            "hk_selected_detection_step": hk_result.selected_step,
            "hk_step_pool_sizes": hk_result.step_pool_sizes,
            "n_hk200_genes": len(hk_result.hk200_genes),
            "n_hk400_sensitivity_genes": len(hk_result.hk400_genes),
            "n_stable_programs_by_lineage": {lin: len(programs_by_lineage[lin]) for lin in CANONICAL_LINEAGES},
            "n_bound_programs_by_lineage": {
                lin: lineage_rankings[lin]["n_bound_candidates"] for lin in CANONICAL_LINEAGES
            },
            "n_subpop_decomposition_rows": int(len(subpop_decomp_df)),
            "recommended_program_by_lineage": {
                lin: lineage_rankings[lin]["recommended_program_id"] for lin in CANONICAL_LINEAGES
            },
            "fold_nmf_diagnostics": fold_diagnostics,
        }
    )
    with guarded_open(summary_json_path, "w", stage=STAGE_NAME, repo_root=root, encoding="utf-8") as fh:
        json.dump(summary_payload, fh, indent=2, sort_keys=True)
        fh.write("\n")

    # 13. Register EVERY M3 artifact in provenance_dag.json with complete end-to-end inputs
    if register_provenance:
        sorted_inputs = sorted(set(p.resolve() for p in input_paths), key=lambda p: p.as_posix())
        dag = ProvenanceDAG(root)
        for art_p, meta in (
            (subpop_audit_path, {"n_rows": int(len(subpop_audit_df))}),
            (loadings_path, {"n_genes": int(len(full_loadings_df)), "n_programs": len(all_stable_programs)}),
            (hk_diag_path, {"status": hk_result.status, "n_rows": int(len(hk_result.diagnostic_df))}),
            (hk_json_path, {"status": hk_result.status, "n_hk200": len(hk_result.hk200_genes)}),
            (scope_audit_path, {"n_rows": int(len(scope_audit_df))}),
            (attrition_path, {"n_rows": int(len(dev_attrition_df))}),
            (subpop_decomp_path, {"n_rows": int(len(subpop_decomp_df))}),
            (programs_json_path, {"n_stable": len(all_stable_programs), "n_bound": len(bound_programs_all)}),
        ):
            dag.record_artifact(
                art_p,
                stage=STAGE_NAME,
                producer=PRODUCER_NAME,
                inputs=sorted_inputs,
                metadata=meta,
            )
        dag.record_artifact(
            summary_json_path,
            stage=STAGE_NAME,
            producer=PRODUCER_NAME,
            inputs=[
                subpop_audit_path,
                loadings_path,
                hk_diag_path,
                hk_json_path,
                scope_audit_path,
                attrition_path,
                subpop_decomp_path,
                programs_json_path,
                *sorted_inputs,
            ],
            metadata={
                "hk_panel_status": hk_result.status,
                "n_stable_programs": len(all_stable_programs),
                "n_bound_programs": len(bound_programs_all),
                "n_subpop_decomposition_rows": int(len(subpop_decomp_df)),
            },
        )
        dag.save()

    print(
        f"[M3] COMPLETE in {summary_payload['total_wall_seconds']}s | "
        f"stable={len(all_stable_programs)} | bound={len(bound_programs_all)} | "
        f"hk={hk_result.status} | peak_RSS={summary_payload['peak_cpu_rss_mib']} MiB",
        flush=True,
    )
    return summary_payload


def main() -> int:
    parser = argparse.ArgumentParser(
        description="M3 (CPU-only): SubpopulationSpec, sigma_f-unscaled Consensus NMF, hk200/hk400, and Dev 5-gate rehearsal."
    )
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional non-canonical output directory (required when passing test overrides).",
    )
    parser.add_argument(
        "--allow-non-canonical-test-overrides",
        action="store_true",
        help="Explicitly unlock non-canonical overrides (strictly blocked from writing into artifacts/m3/).",
    )
    parser.add_argument(
        "--allow-tier1-only",
        action="store_true",
        help="Testing-only opt-out of M4 Tier-2 completion lock check (requires non-canonical output-dir).",
    )
    parser.add_argument(
        "--skip-full-dev-manifest-check",
        action="store_true",
        help="Testing-only opt-out of exact 81-library Dev manifest check (requires non-canonical output-dir).",
    )
    parser.add_argument("--n-restarts", type=int, default=NMF_N_RESTARTS)
    parser.add_argument("--n-components", type=int, default=NMF_N_COMPONENTS)
    parser.add_argument("--n-hvg", type=int, default=NMF_N_HVG)
    parser.add_argument("--max-cells-per-dt", type=int, default=NMF_MAX_CELLS_PER_DONOR_TISSUE)
    parser.add_argument("--n-perm-nes", type=int, default=1000)
    parser.add_argument("--n-workers", type=int, default=min(32, os.cpu_count() or 1))
    args = parser.parse_args()

    run_m3_pipeline(
        args.repo_root,
        require_m4_tier2=not args.allow_tier1_only,
        max_cells_per_donor_tissue=args.max_cells_per_dt,
        n_hvg=args.n_hvg,
        n_components=args.n_components,
        n_restarts=args.n_restarts,
        n_perm_nes=args.n_perm_nes,
        require_full_dev_manifest=not args.skip_full_dev_manifest_check,
        output_dir=args.output_dir,
        allow_non_canonical_test_overrides=args.allow_non_canonical_test_overrides,
        n_workers=args.n_workers,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

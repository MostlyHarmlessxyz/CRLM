#!/usr/bin/env python3
"""M2 Pipeline: Three-Valued Frozen Major-Lineage Gate & Real Post-Gate Attrition Audit.

Enforces active OS-level sandbox isolation (must run via `crlm-v2 run-sandboxed --stage M1_M2`),
reads compact M1 per-library bundles (`artifacts/m1/`), applies the frozen four-step
three-valued M2 major-lineage gate strictly on static `configs/gate_axis_g_gate.txt`,
saves per-library gate fate parquets & `lineage_bags_index.parquet`, writes the 4 mandatory
real post-gate attrition/survival CSV tables:
  - artifacts/m2/cell_fate_ledger.csv          (exact barcode conservation per library)
  - artifacts/m2/lesion_bag_survival.csv       (per library x lineage survival & u)
  - artifacts/m2/donor_pair_quartet_counts.csv (real post-gate 7-set counts per fold)
  - artifacts/m2/gate_exclusion_diagnostic.csv (author-label-blind exclusion diagnostics)
and wires complete end-to-end provenance DAG edges in `artifacts/provenance_dag.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp

from crlm_v2.infra.provenance import ProvenanceDAG
from crlm_v2.infra.sandbox_runner import (
    SandboxIsolationError,
    verify_vault_permission_fallback,
)
from crlm_v2.io.hgnc_aligner import AlignedLibraryData
from crlm_v2.io.library_mask import LibraryMask
from crlm_v2.io.readers import _audit_external_path_before_c_open, _guarded_open_file
from crlm_v2.qc.attrition_auditor import write_m2_attrition_tables
from crlm_v2.qc.library_qc import QC_FATE_PASS, LibraryQCResult
from crlm_v2.qc.lineage_gate_m2 import (
    CANONICAL_LINEAGES,
    M2GateResult,
    load_frozen_lineage_gate_config,
    load_gate_axis_genes,
    run_m2_lineage_gate,
)


STAGE_NAME = "M1_M2"
PRODUCER_NAME = "scripts/m2_build_lineage_bags_and_audit.py"
ALLOWED_SANDBOX_STAGES = frozenset({"M1", "M2", "M1_M2"})


def require_active_os_sandbox(repo_root: Path, expected_stages: frozenset[str] = ALLOWED_SANDBOX_STAGES) -> None:
    """Hard entry guard enforcing that M2 runs strictly inside OS-level sandbox isolation."""
    if os.environ.get("CRLM_SANDBOX_ACTIVE") != "1":
        raise SandboxIsolationError(
            "Direct execution outside OS sandbox is forbidden. Run via: "
            "`.venv-v2/bin/crlm-v2 run-sandboxed --stage M1_M2 -- .venv-v2/bin/python <script>`."
        )
    active_stage = os.environ.get("CRLM_SANDBOX_STAGE", "")
    if active_stage not in expected_stages:
        raise SandboxIsolationError(
            f"Active sandbox stage {active_stage!r} is not permitted for M1-M2 "
            f"(expected one of {sorted(expected_stages)})."
        )
    root = repo_root.resolve()
    vault_dir = root / "data" / "raw" / "vault_external"
    verify_vault_permission_fallback(vault_dir)
    mode = os.environ.get("CRLM_SANDBOX_MODE", "")
    if not mode.startswith("permission_fallback"):
        if vault_dir.exists():
            raise SandboxIsolationError(
                f"Expected bwrap mount namespace to hide {vault_dir}, but path still exists."
            )
        if (root / ".git").exists():
            raise SandboxIsolationError(
                f"Expected bwrap mount namespace to hide {root / '.git'}, but path still exists."
            )


def _reload_m1_bundle(
    repo_root: Path, bundle_rel_dir: str
) -> tuple[AlignedLibraryData, LibraryMask, LibraryQCResult, Path, Path, Path]:
    bundle_dir = repo_root / bundle_rel_dir
    meta_path = bundle_dir / "library_meta.json"
    mat_path = bundle_dir / "qc_pass_matrix.npz"
    ledger_path = bundle_dir / "cell_qc_ledger.parquet"

    with _guarded_open_file(meta_path, mode="rb", stage=STAGE_NAME, compute_sha256=True) as fh:
        meta = json.loads(fh.read().decode("utf-8"))

    _audit_external_path_before_c_open(mat_path, stage=STAGE_NAME, compute_sha256=True)
    qc_pass_mat = sp.load_npz(mat_path).tocsr()

    _audit_external_path_before_c_open(ledger_path, stage=STAGE_NAME, compute_sha256=True)
    cell_metrics = pd.read_parquet(ledger_path)

    mask_dict = meta["mask"]
    mask = LibraryMask(
        library_uid=str(mask_dict["library_uid"]),
        mask_mode=str(mask_dict["mask_mode"]),
        measured_genes=frozenset(mask_dict["measured_genes"]),
        unknown_zero_genes=frozenset(mask_dict.get("unknown_zero_genes", [])),
        n_header_genes=int(mask_dict["n_header_genes"]),
        n_measured_genes=int(mask_dict["n_measured_genes"]),
        n_unknown_zero_masked=int(mask_dict["n_unknown_zero_masked"]),
        mask_sha256=str(mask_dict["mask_sha256"]),
    )

    aligned_qc_pass = AlignedLibraryData(
        cohort_id=str(meta["cohort_id"]),
        donor_uid=str(meta["donor_uid"]),
        tissue_type=str(meta["tissue_type"]),
        lesion_uid=str(meta["lesion_uid"]),
        library_uid=str(meta["library_uid"]),
        barcodes=np.asarray(meta["qc_pass_barcodes"], dtype=object),
        genes=np.asarray(meta["genes"], dtype=object),
        matrix=qc_pass_mat,
        value_scale=str(meta["value_scale"]),
        has_raw_library_features=bool(meta["has_raw_library_features"]),
        source_format=str(meta["source_format"]),
        alignment_stats=dict(meta.get("alignment_stats", {})),
    )

    qc_fates = cell_metrics["qc_fate"].astype(str).to_numpy(dtype=object)
    qc_pass_mask = qc_fates == QC_FATE_PASS
    qc_res = LibraryQCResult(
        library_uid=str(meta["library_uid"]),
        cohort_id=str(meta["cohort_id"]),
        donor_uid=str(meta["donor_uid"]),
        tissue_type=str(meta["tissue_type"]),
        lesion_uid=str(meta["lesion_uid"]),
        library_status=str(meta["library_status"]),
        gate_axis_cov=float(meta["gate_axis_cov"]),
        n_gate_axis_measured=int(meta["n_gate_axis_measured"]),
        n_gate_axis_total=int(meta["n_gate_axis_total"]),
        n_raw_barcodes=int(meta["n_raw_barcodes"]),
        n_qc_pass=int(meta["n_qc_pass"]),
        qc_fates=qc_fates,
        qc_pass_mask=qc_pass_mask,
        cell_metrics=cell_metrics,
        scrublet_status=str(meta["scrublet_status"]),
        scrublet_seed32=meta.get("scrublet_seed32"),
        scrublet_threshold=meta.get("scrublet_threshold"),
        stress_threshold_used=meta.get("stress_threshold_used"),
        n_nuclear_genes_used=int(meta["n_nuclear_genes_used"]),
        qc_fate_counts=dict(meta["qc_fate_counts"]),
    )
    return aligned_qc_pass, mask, qc_res, meta_path, mat_path, ledger_path


def run_m2_pipeline(repo_root: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    root = repo_root.resolve()

    # Hard OS-level sandbox isolation guard
    require_active_os_sandbox(root)

    m1_dir = root / "artifacts" / "m1"
    m2_dir = root / "artifacts" / "m2"
    bags_dir = m2_dir / "bags"
    m2_dir.mkdir(parents=True, exist_ok=True)
    bags_dir.mkdir(parents=True, exist_ok=True)

    splits_path = m1_dir / "donor_splits.json"
    qc_summary_path = m1_dir / "library_qc_summary.csv"
    gate_yaml_path = root / "configs" / "frozen_lineage_gate.yaml"
    gate_axis_path = root / "configs" / "gate_axis_g_gate.txt"

    with _guarded_open_file(splits_path, mode="rb", stage=STAGE_NAME) as fh:
        donor_splits = json.loads(fh.read().decode("utf-8"))

    _audit_external_path_before_c_open(qc_summary_path, stage=STAGE_NAME)
    qc_summary_df = pd.read_csv(qc_summary_path)

    gate_cfg = load_frozen_lineage_gate_config(gate_yaml_path, stage=STAGE_NAME)
    gate_axis_genes = load_gate_axis_genes(gate_axis_path, stage=STAGE_NAME)

    dag = ProvenanceDAG(root)
    gate_results: list[M2GateResult] = []
    bag_index_rows: list[dict[str, Any]] = []
    all_gate_fates_paths: list[Path] = []

    print(
        f"[M2] Running frozen 3-valued lineage gate on {len(qc_summary_df)} Dev libraries "
        f"(|G_gate|={len(gate_axis_genes)}) ..."
    )
    for row in qc_summary_df.itertuples(index=False):
        bundle_rel = str(row.bundle_rel_dir)
        slug = str(row.library_slug)
        aligned_qc_pass, mask, qc_res, meta_p, mat_p, ledger_p = _reload_m1_bundle(root, bundle_rel)

        m2_res = run_m2_lineage_gate(
            aligned_qc_pass,
            mask,
            qc_res,
            gate_axis_genes=gate_axis_genes,
            gate_cfg=gate_cfg,
            matrix_is_qc_pass_subset=True,
        )
        gate_results.append(m2_res)

        # Save per-library QC-pass gate fates & scores for downstream M4 & M3 bag slicing
        fates_parquet = bags_dir / f"{slug}_gate_fates.parquet"
        m2_res.qc_pass_gate_df.to_parquet(fates_parquet, index=False)
        all_gate_fates_paths.append(fates_parquet)
        dag.record_artifact(
            fates_parquet,
            stage=STAGE_NAME,
            producer=PRODUCER_NAME,
            inputs=[meta_p, mat_p, ledger_p, gate_yaml_path, gate_axis_path],
            metadata={"library_uid": m2_res.library_uid, "n_qc_pass": m2_res.n_qc_pass},
        )

        for lineage in CANONICAL_LINEAGES:
            bs = m2_res.bag_summaries[lineage]
            bag_index_rows.append(
                {
                    "cohort_id": bs.cohort_id,
                    "donor_uid": bs.donor_uid,
                    "tissue_type": bs.tissue_type,
                    "lesion_uid": bs.lesion_uid,
                    "library_uid": bs.library_uid,
                    "library_slug": slug,
                    "lineage": bs.lineage,
                    "value_scale": aligned_qc_pass.value_scale,
                    "n_raw_barcodes": bs.n_raw_barcodes,
                    "n_qc_pass": bs.n_qc_pass,
                    "n_cand_pool": bs.n_cand_pool,
                    "n_pure_cells": bs.n_pure_cells,
                    "n_ambig_cells": bs.n_ambig_cells,
                    "ambiguity_rate_u": bs.ambiguity_rate_u,
                    "bag_status": bs.bag_status,
                    "is_eligible": bs.is_eligible,
                    "m1_meta_rel_path": str(meta_p.relative_to(root).as_posix()),
                    "m1_matrix_rel_path": str(mat_p.relative_to(root).as_posix()),
                    "m2_gate_fates_rel_path": str(fates_parquet.relative_to(root).as_posix()),
                    "mask_sha256": mask.mask_sha256,
                }
            )

    # Write the 4 mandatory real post-gate attrition/survival CSV tables
    csv_paths = write_m2_attrition_tables(gate_results, donor_splits, output_dir=m2_dir)

    # Write downstream bag index parquet for M4 & M3
    bag_index_path = m2_dir / "lineage_bags_index.parquet"
    pd.DataFrame(bag_index_rows).to_parquet(bag_index_path, index=False)

    # Complete end-to-end provenance closure: every aggregate M2 artifact depends on all 81 per-library gate parquets
    table_inputs = [
        splits_path,
        qc_summary_path,
        gate_yaml_path,
        gate_axis_path,
        *sorted(all_gate_fates_paths),
    ]
    for key, p in csv_paths.items():
        dag.record_artifact(
            p,
            stage=STAGE_NAME,
            producer=PRODUCER_NAME,
            inputs=table_inputs,
            metadata={"table_role": key, "n_libraries": len(gate_results)},
        )
    dag.record_artifact(
        bag_index_path,
        stage=STAGE_NAME,
        producer=PRODUCER_NAME,
        inputs=table_inputs,
        metadata={"n_bag_rows": len(bag_index_rows)},
    )
    dag.save()

    # Print concise factual summary of exact post-gate survival counts
    ledger_df = pd.read_csv(csv_paths["cell_fate_ledger"])
    assert bool(ledger_df["barcode_conservation_exact"].all()), "Barcode conservation check failed!"
    counts_df = pd.read_csv(csv_paths["donor_pair_quartet_counts"])

    print(
        f"[M2] COMPLETE in {time.perf_counter() - t0:.1f}s | "
        f"libraries={len(ledger_df)} | raw_barcodes={int(ledger_df['n_raw_barcodes'].sum())} | "
        f"exact_barcode_conservation=ALL_TRUE"
    )
    print("\n=== REAL POST-GATE SURVIVAL (ALL_DEV / GSE245552 / GSE164522) ===")
    full_view = counts_df[counts_df["protocol"].isin(["ALL_DEV", "GSE245552_ONLY", "GSE164522_ONLY"])]
    cols = [
        "protocol",
        "lineage",
        "n_bags_PT",
        "n_bags_LM",
        "n_bags_NC",
        "n_bags_NL",
        "n_D_tum",
        "n_P_tum",
        "n_P_norm",
        "n_C_norm",
        "n_D_NC",
        "n_D_NL",
        "n_Q",
        "pt18_is_eligible_quartet",
    ]
    print(full_view[cols].to_string(index=False))

    return {
        "n_libraries": len(ledger_df),
        "n_raw_barcodes_total": int(ledger_df["n_raw_barcodes"].sum()),
        "n_qc_pass_total": int(ledger_df["n_qc_pass"].sum()),
        "tables": {k: str(v) for k, v in csv_paths.items()},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="M2: Build frozen lineage bags and attrition audit tables.")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository root path.",
    )
    args = parser.parse_args()
    run_m2_pipeline(args.repo_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

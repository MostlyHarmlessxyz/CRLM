#!/usr/bin/env python3
"""M1 Pipeline: Clinical-only Donor Splits + Symmetric Single-Library QC (Dev Cohorts Only).

Strict V2.7 Execution Order & Anti-Leakage Guarantees:
0. Enforce active OS-level sandbox isolation (must run via `crlm-v2 run-sandboxed --stage M1_M2`).
1. Build `artifacts/m1/donor_splits.json` STRICTLY from clinical/sample metadata BEFORE
   opening any expression matrix.
2. For GSE245552 (all 39 libraries: 33 tumor + 6 normal):
   - Align FULL physical raw library to HGNC and compute truthful physical `raw_feature_list`
     mask `m_g(b)` FIRST (preserving all 29,850 measured features including `ALDH2` & 13 `MT-`
     genes on the 6 normal libraries and all 29,497 on the 33 tumor libraries).
   - Validate each library STRICTLY INDEPENDENTLY (zero cross-donor header reads!) against
     the static frozen 29,497 aligned shared nuclear gene panel in
     `src/crlm_v2/qc/gse245552_shared_nuclear_genes.txt`.
   - Pass `symmetric_nuclear_genes=shared_nuclear_29497` to `run_library_qc()` so CP10k
     denominator, `n_genes_nuclear >= 250`, within-library two-sided `MAD <= 4.0`, extreme
     `pct_stress`, and `Scrublet` (`derive_seed32("scrublet", library_uid)`) execute
     identically on the shared 29,497 nuclear panel across ALL 39 libraries while preserving
     truthful physical masks and full QC-passing matrices.
3. For GSE164522 (all 42 physical libraries across PT/LM/NC/NL; excluding PBMC/LN):
   - Stream-read dense `ln(1+CP10k)` CSV.gz (`has_raw_library_features=True`) and split by
     metadata into physical `library_uid`s (blind to author celltype labels).
   - Convert via `expm1` to linear CP10k, verify sums ~10,000, sum HGNC duplicates linearly,
     NEVER fabricate integer UMI counts via `round(expm1)`, NEVER run Scrublet or fake `log_UMI`.
4. Wire complete end-to-end cryptographic provenance edges (raw expression files -> M1 bundles
   -> `library_qc_summary.csv`) into `artifacts/provenance_dag.json` (zero orphan files).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
import yaml

from crlm_v2.infra.provenance import ProvenanceDAG
from crlm_v2.infra.sandbox_runner import (
    SandboxIsolationError,
    verify_vault_permission_fallback,
)
from crlm_v2.io.hgnc_aligner import AlignedLibraryData, HGNCAligner, align_library_to_hgnc
from crlm_v2.io.library_mask import LibraryMask, compute_library_mask
from crlm_v2.io.readers import (
    _guarded_open_file,
    read_10x_mtx_library,
    read_pooled_delimited_libraries,
)
from crlm_v2.qc.library_qc import (
    GSE245552_SHARED_NUCLEAR_GENES_PATH,
    LibraryQCConfig,
    LibraryQCResult,
    load_gse245552_shared_nuclear_genes,
    run_library_qc,
)
from crlm_v2.qc.lineage_gate_m2 import load_gate_axis_genes
from crlm_v2.splits.donor_splitter import (
    GSE164522_TISSUE_FILE_MAP,
    GSE164522_TISSUE_MAP,
    GSE245552_CLINICAL_SAMPLES_PATH,
    generate_and_save_donor_splits,
)


STAGE_NAME = "M1_M2"
PRODUCER_NAME = "scripts/m1_build_splits_and_qc.py"
ALLOWED_SANDBOX_STAGES = frozenset({"M1", "M2", "M1_M2"})


def require_active_os_sandbox(repo_root: Path, expected_stages: frozenset[str] = ALLOWED_SANDBOX_STAGES) -> None:
    """Hard entry guard enforcing that M1/M2 scripts run strictly inside OS-level isolation."""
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
    # Verify vault_external is physically hidden or unreadable/untraversable (both R_OK and X_OK)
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


def library_uid_to_slug(library_uid: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "__", library_uid.strip())


def _save_m1_library_bundle(
    *,
    repo_root: Path,
    out_libs_dir: Path,
    aligned_lib: AlignedLibraryData,
    mask: LibraryMask,
    qc_res: LibraryQCResult,
    dag: ProvenanceDAG,
    bundle_inputs: list[Path],
    extra_meta: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], Path, Path]:
    """Persist single-library M1 outputs with full source-to-bundle provenance edges."""
    slug = library_uid_to_slug(aligned_lib.library_uid)
    lib_dir = out_libs_dir / slug
    lib_dir.mkdir(parents=True, exist_ok=True)

    meta_path = lib_dir / "library_meta.json"
    mat_path = lib_dir / "qc_pass_matrix.npz"
    ledger_path = lib_dir / "cell_qc_ledger.parquet"

    qc_pass_idx = np.flatnonzero(qc_res.qc_pass_mask)
    qc_pass_mat = aligned_lib.matrix[qc_pass_idx, :].tocsr()
    qc_pass_barcodes = aligned_lib.barcodes[qc_pass_idx].astype(str).tolist()
    sp.save_npz(mat_path, qc_pass_mat, compressed=True)

    qc_res.cell_metrics.to_parquet(ledger_path, index=False)

    meta_payload = {
        "schema_version": "2.7.0",
        "cohort_id": aligned_lib.cohort_id,
        "donor_uid": aligned_lib.donor_uid,
        "tissue_type": aligned_lib.tissue_type,
        "lesion_uid": aligned_lib.lesion_uid,
        "library_uid": aligned_lib.library_uid,
        "library_slug": slug,
        "source_format": aligned_lib.source_format,
        "value_scale": aligned_lib.value_scale,
        "has_raw_library_features": aligned_lib.has_raw_library_features,
        "library_status": qc_res.library_status,
        "gate_axis_cov": qc_res.gate_axis_cov,
        "n_gate_axis_measured": qc_res.n_gate_axis_measured,
        "n_gate_axis_total": qc_res.n_gate_axis_total,
        "n_raw_barcodes": qc_res.n_raw_barcodes,
        "n_qc_pass": qc_res.n_qc_pass,
        "n_nuclear_genes_used": qc_res.n_nuclear_genes_used,
        "scrublet_status": qc_res.scrublet_status,
        "scrublet_seed32": qc_res.scrublet_seed32,
        "scrublet_threshold": qc_res.scrublet_threshold,
        "stress_threshold_used": qc_res.stress_threshold_used,
        "qc_fate_counts": qc_res.qc_fate_counts,
        "alignment_stats": aligned_lib.alignment_stats,
        "mask": mask.to_dict(),
        "genes": aligned_lib.genes.astype(str).tolist(),
        "qc_pass_barcodes": qc_pass_barcodes,
        **(extra_meta or {}),
    }
    meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")

    dag.record_artifact(
        meta_path,
        stage=STAGE_NAME,
        producer=PRODUCER_NAME,
        inputs=bundle_inputs,
        metadata={"library_uid": aligned_lib.library_uid, "cohort_id": aligned_lib.cohort_id},
    )
    dag.record_artifact(
        mat_path,
        stage=STAGE_NAME,
        producer=PRODUCER_NAME,
        inputs=[meta_path],
        metadata={"library_uid": aligned_lib.library_uid, "n_qc_pass": qc_res.n_qc_pass},
    )
    dag.record_artifact(
        ledger_path,
        stage=STAGE_NAME,
        producer=PRODUCER_NAME,
        inputs=[meta_path],
        metadata={"library_uid": aligned_lib.library_uid, "n_raw_barcodes": qc_res.n_raw_barcodes},
    )

    n_genes_pass = qc_res.cell_metrics.loc[qc_res.qc_pass_mask, "n_genes_nuclear"]
    pct_stress_pass = qc_res.cell_metrics.loc[qc_res.qc_pass_mask, "pct_stress"]
    summary_row = {
        "cohort_id": aligned_lib.cohort_id,
        "donor_uid": aligned_lib.donor_uid,
        "tissue_type": aligned_lib.tissue_type,
        "lesion_uid": aligned_lib.lesion_uid,
        "library_uid": aligned_lib.library_uid,
        "library_slug": slug,
        "source_format": aligned_lib.source_format,
        "value_scale": aligned_lib.value_scale,
        "library_status": qc_res.library_status,
        "gate_axis_cov": round(float(qc_res.gate_axis_cov), 6),
        "n_aligned_genes": aligned_lib.n_genes,
        "n_nuclear_genes_used": qc_res.n_nuclear_genes_used,
        "n_measured_genes": mask.n_measured_genes,
        "mask_mode": mask.mask_mode,
        "mask_sha256": mask.mask_sha256,
        "n_raw_barcodes": qc_res.n_raw_barcodes,
        "n_qc_low_genes": qc_res.qc_fate_counts.get("qc_low_genes", 0),
        "n_qc_mad_outlier": qc_res.qc_fate_counts.get("qc_mad_outlier", 0),
        "n_qc_extreme_stress": qc_res.qc_fate_counts.get("qc_extreme_stress", 0),
        "n_qc_high_mt": qc_res.qc_fate_counts.get("qc_high_mt", 0),
        "n_qc_scrublet_doublet": qc_res.qc_fate_counts.get("qc_scrublet_doublet", 0),
        "n_qc_pass": qc_res.n_qc_pass,
        "pct_qc_pass": round(100.0 * qc_res.n_qc_pass / max(1, qc_res.n_raw_barcodes), 4),
        "median_n_genes_qc_pass": float(n_genes_pass.median()) if len(n_genes_pass) else float("nan"),
        "median_pct_stress_qc_pass": float(pct_stress_pass.median()) if len(pct_stress_pass) else float("nan"),
        "stress_threshold_used": qc_res.stress_threshold_used,
        "scrublet_status": qc_res.scrublet_status,
        "scrublet_seed32": qc_res.scrublet_seed32,
        "scrublet_threshold": qc_res.scrublet_threshold,
        "linear_cp10k_sum_median": aligned_lib.alignment_stats.get("linear_cp10k_sum_median"),
        "n_duplicates_merged": aligned_lib.alignment_stats.get("n_duplicate_extra_cols_summed"),
        "bundle_rel_dir": str((lib_dir.relative_to(repo_root)).as_posix()),
    }
    return summary_row, meta_path, ledger_path


def _load_gse164522_cell_metadata_by_tissue(
    meta_path: Path,
    manifest_164: list[dict[str, Any]],
) -> dict[str, pd.DataFrame]:
    """Read ONLY barcode/patient/tissue/sample columns from GSE164522 metadata (blind to author celltypes)."""
    lookup: dict[tuple[str, str, str], dict[str, Any]] = {
        (rec["donor_raw_id"], rec["tissue_type"], rec["raw_sample_label"]): rec
        for rec in manifest_164
    }
    rows_by_tissue: dict[str, list[dict[str, str]]] = {"PT": [], "LM": [], "NC": [], "NL": []}

    with _guarded_open_file(meta_path, mode="rb", stage=STAGE_NAME, compute_sha256=True) as raw_fh:
        with gzip.GzipFile(fileobj=raw_fh, mode="rb") as gz:
            reader = csv.DictReader(line.decode("utf-8") for line in gz)
            for row in reader:
                raw_tissue = row["tissue"].strip()
                if raw_tissue not in GSE164522_TISSUE_MAP:
                    continue
                tissue = GSE164522_TISSUE_MAP[raw_tissue]
                patient = row["patient"].strip()
                sample = row["sample"].strip()
                barcode = row[""].strip()
                rec = lookup[(patient, tissue, sample)]
                rows_by_tissue[tissue].append(
                    {
                        "barcode": barcode,
                        "cohort_id": rec["cohort_id"],
                        "donor_uid": rec["donor_uid"],
                        "tissue_type": rec["tissue_type"],
                        "lesion_uid": rec["lesion_uid"],
                        "library_uid": rec["library_uid"],
                    }
                )
    return {t: pd.DataFrame(rows) for t, rows in rows_by_tissue.items()}


def run_m1_pipeline(repo_root: Path, master_seed: int = 20260201) -> dict[str, Any]:
    t0 = time.perf_counter()
    root = repo_root.resolve()

    # STEP 0: Hard OS-level sandbox isolation guard (refuses to run outside bwrap / isolated env)
    require_active_os_sandbox(root)

    m1_dir = root / "artifacts" / "m1"
    libs_dir = m1_dir / "libraries"
    m1_dir.mkdir(parents=True, exist_ok=True)
    libs_dir.mkdir(parents=True, exist_ok=True)

    datasets_yaml = root / "configs" / "datasets_v2.yaml"
    hgnc_parquet = root / "configs" / "hgnc_canonical_v2026.parquet"
    gate_axis_txt = root / "configs" / "gate_axis_g_gate.txt"
    meta_164_path = root / "data" / "raw" / "dev" / "GSE164522" / "GSE164522_CRLM_metadata.csv.gz"
    splits_path = m1_dir / "donor_splits.json"

    dag = ProvenanceDAG(root)

    # ------------------------------------------------------------------
    # STEP 1: Clinical-metadata-only donor splits (ZERO expression reads!)
    # ------------------------------------------------------------------
    print("[M1] Step 1: Generating clinical-metadata-only donor_splits.json ...")
    donor_splits = generate_and_save_donor_splits(
        root,
        output_path=splits_path,
        datasets_yaml_path=datasets_yaml,
        master_seed=master_seed,
        stage=STAGE_NAME,
    )
    dag.record_artifact(
        splits_path,
        stage=STAGE_NAME,
        producer=PRODUCER_NAME,
        inputs=[datasets_yaml, GSE245552_CLINICAL_SAMPLES_PATH, meta_164_path],
        metadata={
            "built_from_expression_matrices": False,
            "n_donors_total": donor_splits["n_donors_total"],
            "n_libraries_total": donor_splits["n_libraries_total"],
            "dev245_pt18_outer_fold": donor_splits["protocols"]["Dev245_5Fold"]["pt18_outer_fold"],
        },
    )
    print(
        f"[M1] Saved donor_splits.json: {donor_splits['n_donors_total']} donors, "
        f"{donor_splits['n_libraries_total']} libraries; "
        f"Dev245 Pt18 outer_fold={donor_splits['protocols']['Dev245_5Fold']['pt18_outer_fold']}, "
        f"inner_folds={donor_splits['protocols']['Dev245_5Fold']['pt18_inner_fold_by_outer_fold']}"
    )

    with _guarded_open_file(datasets_yaml, mode="rb", stage=STAGE_NAME) as fh:
        datasets_cfg = yaml.safe_load(fh.read().decode("utf-8"))

    aligner = HGNCAligner.from_parquet(hgnc_parquet, stage=STAGE_NAME)
    gate_axis_genes = load_gate_axis_genes(gate_axis_txt, stage=STAGE_NAME)
    manifest = donor_splits["library_manifest"]

    summary_rows: list[dict[str, Any]] = []
    all_library_meta_paths: list[Path] = []
    all_library_ledger_paths: list[Path] = []
    base_inputs = [splits_path, hgnc_parquet, gate_axis_txt]

    # ------------------------------------------------------------------
    # STEP 2: GSE245552 (39 libraries)
    #   - Truthful physical mask m_g(b) computed on FULL aligned library (29,497 PT/LM; 29,850 NC/NL)
    #   - Single-library independent symmetric QC on static 29,497 aligned shared nuclear genes
    # ------------------------------------------------------------------
    manifest_245 = [r for r in manifest if r["cohort_id"] == "GSE245552"]
    shared_nuclear_245 = load_gse245552_shared_nuclear_genes(stage=STAGE_NAME)
    shared_nuclear_path = GSE245552_SHARED_NUCLEAR_GENES_PATH

    qc_cfg_245 = LibraryQCConfig(
        min_gate_axis_coverage=0.80,
        min_genes_nuclear=int(datasets_cfg["cohorts"]["GSE245552"]["qc_policy"]["min_genes_nuclear"]),
        within_library_mad_max=float(datasets_cfg["cohorts"]["GSE245552"]["qc_policy"]["within_library_mad_max"]),
        apply_mt_filter=False,  # Strictly symmetric MT-free across ALL 39 libraries (PT/LM/NC/NL)
        scrublet_enabled=True,
        master_seed=master_seed,
    )

    print(
        f"[M1] Step 2: Processing GSE245552 ({len(manifest_245)} libraries) independently with "
        f"truthful physical masks + static {len(shared_nuclear_245)}-gene symmetric nuclear QC ..."
    )
    for idx, rec in enumerate(manifest_245, start=1):
        lib_dir = root / rec["relative_path"]
        raw_lib = read_10x_mtx_library(
            lib_dir,
            cohort_id=rec["cohort_id"],
            donor_uid=rec["donor_uid"],
            tissue_type=rec["tissue_type"],
            lesion_uid=rec["lesion_uid"],
            library_uid=rec["library_uid"],
            has_raw_library_features=True,
            stage=STAGE_NAME,
        )
        # Align FULL physical library first and compute truthful physical raw_feature_list mask m_g(b)
        aligned_full = align_library_to_hgnc(raw_lib, aligner)
        mask = compute_library_mask(aligned_full)

        # Single-library independent check against static 29,497 aligned shared nuclear panel
        missing_nuc = shared_nuclear_245 - mask.measured_genes
        if missing_nuc:
            raise ValueError(
                f"GSE245552 library {rec['library_uid']} missing {len(missing_nuc)} static shared "
                f"nuclear genes (examples: {sorted(missing_nuc)[:5]})."
            )

        # Symmetric MT-free QC + Scrublet strictly on the static 29,497 shared nuclear genes
        qc_res = run_library_qc(
            aligned_full,
            mask,
            gate_axis_genes=gate_axis_genes,
            config=qc_cfg_245,
            symmetric_nuclear_genes=shared_nuclear_245,
        )
        assert qc_res.n_nuclear_genes_used == len(shared_nuclear_245), (
            f"Expected exactly {len(shared_nuclear_245)} symmetric nuclear genes in QC for "
            f"{rec['library_uid']}, got {qc_res.n_nuclear_genes_used}"
        )

        raw_source_inputs = [Path(p) for p in raw_lib.source_paths]
        row, meta_p, ledger_p = _save_m1_library_bundle(
            repo_root=root,
            out_libs_dir=libs_dir,
            aligned_lib=aligned_full,
            mask=mask,
            qc_res=qc_res,
            dag=dag,
            bundle_inputs=[*base_inputs, shared_nuclear_path, *raw_source_inputs],
            extra_meta={
                "symmetric_nuclear_qc_panel_applied": True,
                "symmetric_nuclear_qc_gene_count": len(shared_nuclear_245),
                "source_raw_files": [str(Path(p).resolve().relative_to(root).as_posix()) for p in raw_lib.source_paths],
            },
        )
        summary_rows.append(row)
        all_library_meta_paths.append(meta_p)
        all_library_ledger_paths.append(ledger_p)
        print(
            f"  [{idx:02d}/{len(manifest_245)}] {rec['library_uid']} ({rec['tissue_type']}): "
            f"phys_genes={mask.n_measured_genes} qc_nuc={qc_res.n_nuclear_genes_used} | "
            f"raw={qc_res.n_raw_barcodes} -> qc_pass={qc_res.n_qc_pass} "
            f"(scrublet={qc_res.qc_fate_counts.get('qc_scrublet_doublet', 0)}, {qc_res.scrublet_status})"
        )

    # ------------------------------------------------------------------
    # STEP 3: GSE164522 (42 libraries across 4 tissue CSV.gz; expm1 linear CP10k, NO Scrublet, NO fake log_UMI)
    # ------------------------------------------------------------------
    manifest_164 = [r for r in manifest if r["cohort_id"] == "GSE164522"]
    meta_164_by_tissue = _load_gse164522_cell_metadata_by_tissue(meta_164_path, manifest_164)

    qc_cfg_164 = LibraryQCConfig(
        min_gate_axis_coverage=0.80,
        min_genes_nuclear=int(datasets_cfg["cohorts"]["GSE164522"]["qc_policy"]["min_genes_nuclear"]),
        within_library_mad_max=float(datasets_cfg["cohorts"]["GSE164522"]["qc_policy"]["within_library_mad_max"]),
        apply_mt_filter=False,
        scrublet_enabled=False,  # Strictly forbidden on continuous GSE164522
        master_seed=master_seed,
    )

    print(f"[M1] Step 3: Processing GSE164522 ({len(manifest_164)} libraries across 4 tissue CSV.gz files) ...")
    processed_164 = 0
    for tissue in ("PT", "LM", "NC", "NL"):
        expr_path = root / "data" / "raw" / "dev" / "GSE164522" / GSE164522_TISSUE_FILE_MAP[tissue]
        t_file0 = time.perf_counter()
        tissue_meta = meta_164_by_tissue[tissue]
        print(f"  Streaming {expr_path.name} ({len(tissue_meta)} cells) ...")
        raw_libs = read_pooled_delimited_libraries(
            expr_path,
            tissue_meta,
            value_scale="log1p_cp10k",
            has_raw_library_features=True,  # Fixed dense full matrix header (V2.7 §1.1)
            orientation="genes_by_cells",
            sep=",",
            chunk_size=512,
            allow_dot_hyphen_equiv=True,
            stage=STAGE_NAME,
        )
        print(
            f"  Split {expr_path.name} into {len(raw_libs)} physical libraries in "
            f"{time.perf_counter() - t_file0:.1f}s"
        )
        for lib_uid in sorted(raw_libs.keys()):
            processed_164 += 1
            raw_lib = raw_libs[lib_uid]
            aligned_lib = align_library_to_hgnc(
                raw_lib,
                aligner,
                verify_cp10k_sum=True,
                cp10k_target=10000.0,
                cp10k_abs_tol=150.0,
            )
            mask = compute_library_mask(aligned_lib)
            qc_res = run_library_qc(
                aligned_lib,
                mask,
                gate_axis_genes=gate_axis_genes,
                config=qc_cfg_164,
            )
            row, meta_p, ledger_p = _save_m1_library_bundle(
                repo_root=root,
                out_libs_dir=libs_dir,
                aligned_lib=aligned_lib,
                mask=mask,
                qc_res=qc_res,
                dag=dag,
                bundle_inputs=[*base_inputs, expr_path, meta_164_path],
                extra_meta={
                    "source_expression_file": str(expr_path.relative_to(root).as_posix()),
                    "symmetric_nuclear_qc_panel_applied": False,
                },
            )
            summary_rows.append(row)
            all_library_meta_paths.append(meta_p)
            all_library_ledger_paths.append(ledger_p)
            print(
                f"  [{processed_164:02d}/{len(manifest_164)}] {lib_uid} ({tissue}): "
                f"raw={qc_res.n_raw_barcodes} -> qc_pass={qc_res.n_qc_pass} "
                f"(expm1_med={aligned_lib.alignment_stats.get('linear_cp10k_sum_median', float('nan')):.2f})"
            )

    summary_df = pd.DataFrame(summary_rows).sort_values(
        ["cohort_id", "donor_uid", "tissue_type", "library_uid"]
    )
    summary_path = m1_dir / "library_qc_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    # Wire complete DAG closure: summary depends on splits, configs, all 81 library metas, AND all 81 cell QC ledgers
    dag.record_artifact(
        summary_path,
        stage=STAGE_NAME,
        producer=PRODUCER_NAME,
        inputs=[
            splits_path,
            datasets_yaml,
            hgnc_parquet,
            gate_axis_txt,
            *sorted(all_library_meta_paths),
            *sorted(all_library_ledger_paths),
        ],
        metadata={
            "n_libraries": len(summary_df),
            "n_raw_barcodes_total": int(summary_df["n_raw_barcodes"].sum()),
            "n_qc_pass_total": int(summary_df["n_qc_pass"].sum()),
        },
    )
    dag.save()

    elapsed = time.perf_counter() - t0
    print(
        f"[M1] COMPLETE in {elapsed:.1f}s: {len(summary_df)} libraries, "
        f"raw_barcodes={int(summary_df['n_raw_barcodes'].sum())}, "
        f"qc_pass={int(summary_df['n_qc_pass'].sum())}"
    )
    return {
        "n_libraries": len(summary_df),
        "n_raw_barcodes_total": int(summary_df["n_raw_barcodes"].sum()),
        "n_qc_pass_total": int(summary_df["n_qc_pass"].sum()),
        "elapsed_sec": elapsed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="M1: Build clinical donor splits and run symmetric Dev QC.")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository root path.",
    )
    parser.add_argument("--master-seed", type=int, default=20260201)
    args = parser.parse_args()
    run_m1_pipeline(args.repo_root, master_seed=args.master_seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

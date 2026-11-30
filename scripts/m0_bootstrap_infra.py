#!/usr/bin/env python3
"""M0 infrastructure bootstrapper, hardware parity probe, provenance lock, and M0 stage verification.

Runs cleanly without reading external expression matrices, legacy V1 caches, or git history.
Performs ALL pre-flight checks (config existence, frozen config SHA-256 drift guard, mandatory
extaudit schema validation, and AST hygiene audits) BEFORE rewriting hardware_parity_report.json
or saving provenance_dag.json, preserving all concurrent stage nodes via locked merge-save.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from crlm_v2.infra.backend_probe import run_backend_probe
from crlm_v2.infra.determinism import scan_source_tree_for_determinism_violations
from crlm_v2.infra.firewall import scan_codebase_for_leakage_violations
from crlm_v2.infra.provenance import (
    ProvenanceDAG,
    sha256_file,
    validate_m0_extaudit_artifacts,
    verify_v2_integrity,
)
from crlm_v2.infra.sandbox_runner import is_bwrap_functional
from crlm_v2.infra.stage_verifier import verify_stage

REQUIRED_STATIC_CONFIGS = [
    "configs/datasets_v2.yaml",
    "configs/static_exposure_ledger.json",
    "configs/rng_adapters.yaml",
    "configs/stage_test_dag.yaml",
    "configs/hgnc_canonical_v2026.parquet",
    "configs/gate_axis_g_gate.txt",
    "configs/frozen_lineage_gate.yaml",
    "configs/frozen_subpop_gates.yaml",
    "configs/allowed_ontologies.json",
]

MANDATORY_M0_EXTAUDIT_ARTIFACTS = [
    "artifacts/m0/external_feasibility_gate.json",
    "artifacts/m0/external_feasibility_report.md",
    "artifacts/m0/pascient_availability.json",
]

REQUIRED_DEV_COHORTS = ["GSE245552", "GSE164522"]


def bootstrap_m0(
    repo_root: Path,
    *,
    run_tests: bool = True,
    relock: bool = False,
    require_extaudit: bool = True,
) -> dict:
    root = repo_root.resolve()
    m0_dir = root / "artifacts" / "m0"
    m0_dir.mkdir(parents=True, exist_ok=True)
    (root / "artifacts" / "v2_cache").mkdir(parents=True, exist_ok=True)
    (root / "artifacts" / "audit_logs").mkdir(parents=True, exist_ok=True)

    # ---- Pre-flight checks BEFORE mutating ANY output file on disk ----
    # 1. Verify physical directory layout (never inspects files inside vault_external)
    dev_dir = root / "data" / "raw" / "dev"
    vault_dir = root / "data" / "raw" / "vault_external"
    missing_dev = [c for c in REQUIRED_DEV_COHORTS if not (dev_dir / c).is_dir()]
    if missing_dev:
        raise FileNotFoundError(f"Missing required Dev cohort directories under {dev_dir}: {missing_dev}")

    # 2. Verify all 9 required static configs exist
    missing_cfgs = [rel for rel in REQUIRED_STATIC_CONFIGS if not (root / rel).is_file()]
    if missing_cfgs:
        raise FileNotFoundError(f"Missing required static M0 configs: {missing_cfgs}")

    # 3. Validate frozen-config drift BEFORE rewriting hardware_parity_report.json or provenance_dag.json
    dag = ProvenanceDAG(root)
    config_hashes: dict[str, str] = {}
    for rel in REQUIRED_STATIC_CONFIGS:
        abs_p = root / rel
        dag.record_artifact(
            abs_p,
            stage="M0",
            producer="scripts/m0_bootstrap_infra.py",
            allow_overwrite_digest=relock,
        )
        config_hashes[rel] = sha256_file(abs_p)

    ont_dir = root / "configs" / "ontologies"
    if ont_dir.is_dir():
        for ont_file in sorted(ont_dir.iterdir()):
            if ont_file.is_file():
                dag.record_artifact(
                    ont_file,
                    stage="M0",
                    producer="scripts/m0_bootstrap_infra.py",
                    allow_overwrite_digest=relock,
                )

    # 4. Validate mandatory M0 external feasibility & PaSCient schemas BEFORE mutating any M0 artifact
    extaudit_summary = None
    extaudit_registered: list[str] = []
    if require_extaudit:
        extaudit_summary = validate_m0_extaudit_artifacts(root)
    elif all((root / rel).is_file() for rel in MANDATORY_M0_EXTAUDIT_ARTIFACTS):
        extaudit_summary = validate_m0_extaudit_artifacts(root)

    # 5. Run static AST determinism & anti-leakage audits on src/crlm_v2 and scripts/
    det_violations = scan_source_tree_for_determinism_violations(
        [root / "src" / "crlm_v2", root / "scripts"]
    )
    leak_violations = scan_codebase_for_leakage_violations(
        [root / "src" / "crlm_v2", root / "scripts"]
    )
    if det_violations:
        raise RuntimeError(f"Determinism AST violations detected: {det_violations}")
    if leak_violations:
        raise RuntimeError(f"Anti-leakage AST violations detected: {leak_violations}")

    # 6. Verify OS-level sandbox availability
    bwrap_ok, bwrap_detail = is_bwrap_functional()

    # ---- All pre-flight checks passed: run probe and persist M0 artifacts atomically ----
    parity_path = m0_dir / "hardware_parity_report.json"
    parity_report = run_backend_probe(output_path=None)
    if not parity_report.get("overall_pass"):
        raise RuntimeError(f"Hardware parity probe failed: {parity_report}")
    parity_path.write_text(json.dumps(parity_report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    dag.record_artifact(
        parity_path,
        stage="M0",
        producer="src/crlm_v2/infra/backend_probe.py",
        inputs=[root / "configs" / "rng_adapters.yaml"],
    )

    gate_p = root / "artifacts" / "m0" / "external_feasibility_gate.json"
    report_p = root / "artifacts" / "m0" / "external_feasibility_report.md"
    pasc_p = root / "artifacts" / "m0" / "pascient_availability.json"

    if gate_p.is_file():
        dag.record_artifact(gate_p, stage="M0", producer="src/crlm_v2/audit/m0_external_identity_audit.py")
        extaudit_registered.append("artifacts/m0/external_feasibility_gate.json")
    if report_p.is_file():
        report_inputs = [gate_p] if gate_p.is_file() else []
        dag.record_artifact(
            report_p,
            stage="M0",
            producer="src/crlm_v2/audit/m0_external_identity_audit.py",
            inputs=report_inputs,
        )
        extaudit_registered.append("artifacts/m0/external_feasibility_report.md")
    if pasc_p.is_file():
        dag.record_artifact(pasc_p, stage="M0", producer="src/crlm_v2/audit/m0_pascient_check.py")
        extaudit_registered.append("artifacts/m0/pascient_availability.json")

    manifest_path = m0_dir / "m0_infra_manifest.json"
    manifest = {
        "schema_version": "2.7.0",
        "bwrap_functional": bwrap_ok,
        "bwrap_detail": bwrap_detail,
        "dev_cohorts_present": sorted(p.name for p in dev_dir.iterdir() if p.is_dir()),
        "vault_external_exists": vault_dir.is_dir(),
        "determinism_ast_violations": 0,
        "leakage_ast_violations": 0,
        "config_sha256": config_hashes,
        "extaudit_artifacts_registered": extaudit_registered,
        "extaudit_summary": extaudit_summary,
        "hardware_parity_report": "artifacts/m0/hardware_parity_report.json",
        "recommended_primary_backend": parity_report.get("recommended_primary_backend"),
        "xpu_available": parity_report["xpu"]["available"],
        "xpu_device_name": parity_report["xpu"]["device_name"],
        "xpu_parity_pass": parity_report["xpu"]["parity_pass"],
        "overall_parity_pass": parity_report["overall_pass"],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest_inputs = [root / rel for rel in REQUIRED_STATIC_CONFIGS] + [parity_path]
    if gate_p.is_file():
        manifest_inputs.append(gate_p)
    if pasc_p.is_file():
        manifest_inputs.append(pasc_p)
    dag.record_artifact(
        manifest_path,
        stage="M0",
        producer="scripts/m0_bootstrap_infra.py",
        inputs=manifest_inputs,
    )
    dag.save()

    # Stage-scoped M0 provenance integrity check (NEVER opens later-stage external vault inputs)
    integrity = verify_v2_integrity(
        root,
        scan_dirs=[root / "configs", m0_dir],
        allowed_stages={"M0"},
        firewall_stage="M0",
    )
    if not integrity.ok:
        raise RuntimeError(f"M0 provenance integrity check failed: {integrity.to_dict()}")

    stage_res_dict = None
    if run_tests:
        stage_res = verify_stage("M0", repo_root=root)
        stage_res_dict = stage_res.to_dict()
        if not stage_res.passed:
            print(stage_res.pytest_stdout)
            print(stage_res.pytest_stderr, file=sys.stderr)
            raise RuntimeError(f"M0 stage verification failed: {stage_res.errors}")

    return {
        "manifest": manifest,
        "integrity": integrity.to_dict(),
        "stage_m0_verification": stage_res_dict,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bootstrap CRLM V2 M0 infrastructure and run M0 verification.")
    parser.add_argument(
        "--repo-root",
        default=str(Path(__file__).resolve().parents[1]),
        help="Repository root directory",
    )
    parser.add_argument(
        "--skip-tests",
        action="store_true",
        help="Skip pytest M0 stage verification (bootstrap artifacts only)",
    )
    parser.add_argument(
        "--relock",
        action="store_true",
        help="Explicitly allow updating locked SHA-256 digests of static configs in provenance_dag.json",
    )
    parser.add_argument(
        "--allow-missing-extaudit",
        action="store_true",
        help="Allow cold infra bootstrap before extaudit artifacts exist",
    )
    args = parser.parse_args(argv)
    summary = bootstrap_m0(
        Path(args.repo_root),
        run_tests=not args.skip_tests,
        relock=args.relock,
        require_extaudit=not args.allow_missing_extaudit,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

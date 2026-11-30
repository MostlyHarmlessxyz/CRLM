#!/usr/bin/env python3
"""M8 Pipeline: Programmatic Final Report Packaging, 16-Test Verification & Full-Repository Integrity Closure.

Implements V2.7 Part 06 §1 & §2.4:
- ZERO eager module-level file reads; calls `assert_stage_sandbox_active("M7_M8")` AND
  `validate_freeze_lock()` FIRST before reading any config or artifact!
- Routes 100% of file I/O through `crlm_v2.infra.firewall.{guarded_open, validate_path_access}`.
- Canonical `artifacts/m8/` immutability: refuses `allow_non_canonical_test_overrides=True`, alternate
  upstream directories, or incomplete prerequisites targeting canonical `artifacts/m8/`.
- Re-run safe closure (`P0-13`): verifies any pre-existing closure package BEFORE overwriting,
  excludes the superseded closure node from the intermediate check, binds `m8_stage_verification_16tests.json`
  to actual tested code/test/DAG inputs (`P1-4`), and verifies final 0-orphan DAG closure including
  the newly sealed `m8_integrity_closure_report.json`!
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

_REPO_ROOT_PATH = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT_PATH) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT_PATH))

from crlm_v2.infra.firewall import (
    guarded_open,
    validate_freeze_lock,
    validate_path_access,
)
from crlm_v2.infra.provenance import ProvenanceDAG, verify_v2_integrity
from crlm_v2.infra.sandbox_runner import assert_stage_sandbox_active
from crlm_v2.infra.stage_verifier import verify_stage
from crlm_v2.reporting.build_tables_and_figures import build_m8_tables_figures_and_report
from crlm_v2.reporting.verify_v2_integrity import (
    collect_m7_m8_tested_code_and_test_files,
    run_full_v2_integrity_closure,
    verify_expected_deliverable_inventory,
)


STAGE_NAME = "M7_M8"
PRODUCER_NAME = "scripts/m8_verify_and_package_report.py"


def _prune_superseded_closure_node_guarded(
    repo_root: Path,
    *,
    closure_path: Path,
    stage: str = STAGE_NAME,
) -> None:
    """Verify existing DAG before replacement, then remove superseded `closure_path` node & file prior to rebuild."""
    root = repo_root.resolve()
    dag_file = (root / "artifacts" / "provenance_dag.json").resolve()
    if not closure_path.is_file() or not dag_file.is_file():
        return

    prior_check = verify_v2_integrity(
        root,
        dag_path=dag_file,
        scan_dirs=[p for p in (root / "configs", root / "artifacts") if p.exists()],
        firewall_stage=stage,
    )
    if not prior_check.ok:
        raise RuntimeError(
            "Pre-replacement integrity check on existing M8 package FAILED before re-packaging: "
            f"{json.dumps(prior_check.to_dict(), indent=2)}"
        )

    closure_rel = closure_path.resolve().relative_to(root).as_posix()
    with guarded_open(dag_file, "rb", stage=stage, repo_root=root, compute_sha256=True) as fh:
        dag_payload = json.loads(fh.read().decode("utf-8"))
    nodes = dict(dag_payload.get("nodes", {}))
    if closure_rel in nodes:
        nodes.pop(closure_rel, None)
        dag_payload["nodes"] = dict(sorted(nodes.items()))
        dag_payload["node_count"] = len(dag_payload["nodes"])
        dag_payload["updated_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        validate_path_access(dag_file, stage=stage, mode="w", repo_root=root)
        with guarded_open(dag_file, "w", stage=stage, repo_root=root, encoding="utf-8") as wfh:
            json.dump(dag_payload, wfh, indent=2, sort_keys=True)
            wfh.write("\n")

    validate_path_access(closure_path, stage=stage, mode="w", repo_root=root)
    closure_path.unlink()


def run_m8_verify_and_package_report(
    repo_root: Path,
    *,
    output_dir: Optional[Path] = None,
    m7_dir: Optional[Path] = None,
    m6_dir: Optional[Path] = None,
    m5_dir: Optional[Path] = None,
    run_live_verify_stage: bool = True,
    stage_verification_override: Optional[Mapping[str, Any]] = None,
    require_m0_audit: bool = True,
    check_ast_hygiene: bool = True,
    register_provenance: bool = True,
    python_executable: Optional[str] = None,
    allow_non_canonical_test_overrides: bool = False,
) -> Dict[str, Any]:
    """Execute complete M8 report packaging, 16-test verification, and full cryptographic closure inside sandbox."""
    t_start = time.perf_counter()
    root = repo_root.resolve()

    # 1. MANDATORY OS sandbox + cryptographic FREEZE_LOCK verification BEFORE ANY file I/O!
    sb_info = assert_stage_sandbox_active(STAGE_NAME, repo_root=root)
    freeze_lock = validate_freeze_lock(root)

    canonical_out_dir = (root / "artifacts" / "m8").resolve()
    resolved_out_dir = canonical_out_dir if output_dir is None else Path(output_dir).resolve()
    if not resolved_out_dir.is_relative_to(root):
        raise ValueError(f"M8 output_dir must reside inside repo_root={root}, got {resolved_out_dir}")
    is_canonical_out = resolved_out_dir == canonical_out_dir or resolved_out_dir.is_relative_to(canonical_out_dir)

    canon_m5 = (root / "artifacts" / "m5").resolve()
    canon_m6 = (root / "artifacts" / "m6").resolve()
    canon_m7 = (root / "artifacts" / "m7").resolve()

    # 2. Canonical artifacts/m8/ immutability guard against ALL test overrides & alternate upstream dirs
    active_overrides: List[str] = []
    if allow_non_canonical_test_overrides:
        active_overrides.append("allow_non_canonical_test_overrides=True")
    if m5_dir is not None and Path(m5_dir).resolve() != canon_m5:
        active_overrides.append("custom_m5_dir")
    if m6_dir is not None and Path(m6_dir).resolve() != canon_m6:
        active_overrides.append("custom_m6_dir")
    if m7_dir is not None and Path(m7_dir).resolve() != canon_m7:
        active_overrides.append("custom_m7_dir")
    if not run_live_verify_stage:
        active_overrides.append("run_live_verify_stage=False")
    if stage_verification_override is not None:
        active_overrides.append("stage_verification_override=custom")
    if not require_m0_audit:
        active_overrides.append("require_m0_audit=False")
    if not check_ast_hygiene:
        active_overrides.append("check_ast_hygiene=False")
    if not register_provenance:
        active_overrides.append("register_provenance=False")

    if active_overrides:
        if not allow_non_canonical_test_overrides:
            raise ValueError(
                f"Non-canonical M8 overrides {active_overrides} require allow_non_canonical_test_overrides=True "
                "and an explicit non-canonical output_dir."
            )
        if is_canonical_out:
            raise ValueError(
                f"Refusing to write non-canonical M8 run ({active_overrides}) into canonical '{canonical_out_dir}'."
            )

    validate_path_access(resolved_out_dir, stage=STAGE_NAME, mode="w", repo_root=root)
    resolved_out_dir.mkdir(parents=True, exist_ok=True)
    closure_path = (resolved_out_dir / "m8_integrity_closure_report.json").resolve()

    # 2b. Verify any previous package BEFORE overwriting & prune its superseded closure node cleanly (P0-13)
    if register_provenance:
        _prune_superseded_closure_node_guarded(root, closure_path=closure_path, stage=STAGE_NAME)

    # 3. Build 100% programmatic M8 tables, figures, key-value ledger, and Markdown report
    build_res = build_m8_tables_figures_and_report(
        root,
        stage=STAGE_NAME,
        output_dir=resolved_out_dir,
        m7_dir=m7_dir,
        m6_dir=m6_dir,
        m5_dir=m5_dir,
        require_complete_m6_m7=True if is_canonical_out else (not bool(allow_non_canonical_test_overrides)),
        allow_non_canonical_test_overrides=bool(allow_non_canonical_test_overrides),
    )

    # 4. Run live 16-test M7_M8 verification gate (and bind tested files + code SHA-256 digests!)
    verif_path = validate_path_access(
        resolved_out_dir / "m8_stage_verification_16tests.json", stage=STAGE_NAME, mode="w", repo_root=root
    )
    req_test_files, code_sha_map, tested_code_paths = collect_m7_m8_tested_code_and_test_files(
        root, stage=STAGE_NAME
    )
    if run_live_verify_stage:
        v_res = verify_stage(
            "M7_M8",
            repo_root=root,
            python_executable=python_executable,
            report_path=None,
        )
        verif_dict = v_res.to_dict()
        verif_dict["input_code_and_test_sha256"] = code_sha_map
    elif stage_verification_override is not None:
        verif_dict = dict(stage_verification_override)
        if "required_test_files" not in verif_dict and req_test_files:
            verif_dict["required_test_files"] = req_test_files
        if "input_code_and_test_sha256" not in verif_dict and code_sha_map:
            verif_dict["input_code_and_test_sha256"] = code_sha_map
    else:
        raise ValueError("run_live_verify_stage=False requires stage_verification_override.")

    with guarded_open(verif_path, "w", stage=STAGE_NAME, repo_root=root, encoding="utf-8") as fh:
        json.dump(verif_dict, fh, indent=2, sort_keys=True)
        fh.write("\n")

    # 5. Register all generated M8 deliverables in ProvenanceDAG with exact per-artifact consumed inputs (`P2-2`)
    report_inputs = sorted(
        {
            p.resolve()
            for p in [*build_res.input_artifact_paths, root / "artifacts" / "m5" / "FREEZE_LOCK.json"]
            if p.is_file() and p.is_relative_to(root)
        }
    )
    verif_inputs = tested_code_paths if tested_code_paths else report_inputs
    if register_provenance:
        dag = ProvenanceDAG(root)
        for tbl_or_fig in [*build_res.table_paths, *build_res.figure_paths, build_res.ledger_json_path]:
            art_inputs = [
                p.resolve()
                for p in build_res.inputs_by_artifact.get(tbl_or_fig.resolve(), ())
                if p.is_file() and p.is_relative_to(root)
            ]
            dag.record_artifact(
                tbl_or_fig,
                stage=STAGE_NAME,
                producer=PRODUCER_NAME,
                inputs=sorted(set(art_inputs)) if art_inputs else report_inputs,
            )
        rep_specific_inputs = [
            p.resolve()
            for p in build_res.inputs_by_artifact.get(build_res.report_md_path.resolve(), ())
            if p.is_file() and p.is_relative_to(root)
        ]
        dag.record_artifact(
            build_res.report_md_path,
            stage=STAGE_NAME,
            producer=PRODUCER_NAME,
            inputs=sorted(
                set(rep_specific_inputs)
                if rep_specific_inputs
                else {
                    *report_inputs,
                    *build_res.table_paths,
                    *build_res.figure_paths,
                    build_res.ledger_json_path,
                }
            ),
        )
        dag.record_artifact(
            verif_path,
            stage=STAGE_NAME,
            producer=PRODUCER_NAME,
            inputs=verif_inputs,
        )
        dag.save()

    # 6. Execute pre-receipt integrity closure (`require_closure_receipt=False` before writing closure_path;
    #    Step 7 immediately verifies the sealed `m8_integrity_closure_report.json` + DAG node with `require_closure_receipt=True`!)
    closure = run_full_v2_integrity_closure(
        root,
        stage=STAGE_NAME,
        ledger_path=build_res.ledger_json_path,
        report_md_path=build_res.report_md_path,
        m5_dir=m5_dir,
        m6_dir=m6_dir,
        m7_dir=m7_dir,
        stage_verification_report=verif_dict,
        run_live_verify_stage=False,
        require_freeze_lock=True,
        require_m0_audit=require_m0_audit,
        check_ast_hygiene=check_ast_hygiene,
        require_closure_receipt=False,
    )

    # P1-3: Check `closure.ok` BEFORE publishing `m8_integrity_closure_report.json` so a failed gate NEVER
    # leaves an unregistered orphan receipt that blocks the subsequent clean retry!
    if not closure.ok:
        raise RuntimeError(
            f"M8 full integrity closure FAILED with {len(closure.issues)} issue(s): "
            f"{json.dumps(closure.issues, indent=2)}"
        )

    closure_payload = {
        **closure.to_dict(),
        "sandbox_info": sb_info,
        "freeze_lock_stage": freeze_lock["stage"],
        "n_tables_generated": len(build_res.table_paths),
        "n_figures_generated": len(build_res.figure_paths),
        "total_wall_seconds": round(time.perf_counter() - t_start, 2),
    }
    validate_path_access(closure_path, stage=STAGE_NAME, mode="w", repo_root=root)
    with guarded_open(closure_path, "w", stage=STAGE_NAME, repo_root=root, encoding="utf-8") as fh:
        json.dump(closure_payload, fh, indent=2, sort_keys=True)
        fh.write("\n")

    # 7. Register closure report itself in ProvenanceDAG and verify final 0-orphan DAG + complete deliverable inventory (incl. receipt!)
    if register_provenance:
        dag_final = ProvenanceDAG(root)
        dag_final.record_artifact(
            closure_path,
            stage=STAGE_NAME,
            producer=PRODUCER_NAME,
            inputs=sorted(
                {
                    *report_inputs,
                    *build_res.table_paths,
                    *build_res.figure_paths,
                    build_res.ledger_json_path,
                    build_res.report_md_path,
                    verif_path,
                }
            ),
        )
        dag_final.save()

        final_dag_check = verify_v2_integrity(
            root,
            scan_dirs=[p for p in (root / "configs", root / "artifacts") if p.exists()],
            firewall_stage=STAGE_NAME,
        )
        final_inv_issues = verify_expected_deliverable_inventory(
            root,
            report_md_path=build_res.report_md_path,
            dag_path=(root / "artifacts" / "provenance_dag.json").resolve(),
            stage=STAGE_NAME,
            require_closure_receipt=True,
        )
        if not final_dag_check.ok or final_inv_issues:
            raise RuntimeError(
                "Final post-closure ProvenanceDAG / deliverable inventory verification failed: "
                f"dag={json.dumps(final_dag_check.to_dict(), indent=2)}, inventory_issues={final_inv_issues}"
            )

    return closure_payload


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run M8 programmatic report packaging & full V2.7 integrity closure.")
    p.add_argument("--repo-root", default=str(_REPO_ROOT_PATH))
    p.add_argument("--output-dir", default=None)
    p.add_argument("--no-live-verify-stage", action="store_true")
    p.add_argument("--no-register-provenance", action="store_true")
    p.add_argument("--allow-non-canonical-test-overrides", action="store_true")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    root = Path(args.repo_root).resolve()
    assert_stage_sandbox_active(STAGE_NAME, repo_root=root)
    validate_freeze_lock(root)

    payload = run_m8_verify_and_package_report(
        root,
        output_dir=Path(args.output_dir).resolve() if args.output_dir else None,
        run_live_verify_stage=not bool(args.no_live_verify_stage),
        register_provenance=not bool(args.no_register_provenance),
        allow_non_canonical_test_overrides=bool(args.allow_non_canonical_test_overrides),
    )
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

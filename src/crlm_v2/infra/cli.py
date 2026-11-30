"""Unified `crlm-v2` CLI entrypoint for M0-M8 infrastructure commands.

Subcommands:
- crlm-v2 run-sandboxed --stage <STAGE> [--no-gpu] -- <cmd...>
- crlm-v2 verify-stage --target <STAGE> [--report <path>]
- crlm-v2 verify-integrity [--dag <path>] [--stage <STAGE>] [--scan-dir <path>...]
- crlm-v2 probe-backend [--output <path>]
- crlm-v2 predict <args...> (dispatches to crlm_v2.cli.predict_cli once M4 Tier-2 is installed)
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from typing import List, Optional

from crlm_v2.infra.backend_probe import run_backend_probe
from crlm_v2.infra.provenance import verify_v2_integrity
from crlm_v2.infra.sandbox_runner import run_sandboxed
from crlm_v2.infra.stage_verifier import verify_stage


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _cmd_run_sandboxed(args: argparse.Namespace) -> int:
    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("ERROR: No command provided to run-sandboxed.", file=sys.stderr)
        return 2
    proc = run_sandboxed(
        cmd,
        stage=args.stage,
        repo_root=Path(args.repo_root).resolve() if args.repo_root else _repo_root(),
        allow_gpu=not args.no_gpu,
        capture_output=False,
        check=False,
    )
    return int(proc.returncode)


def _cmd_verify_stage(args: argparse.Namespace) -> int:
    root = Path(args.repo_root).resolve() if args.repo_root else _repo_root()
    report_path = Path(args.report).resolve() if args.report else None
    res = verify_stage(
        args.target,
        repo_root=root,
        report_path=report_path,
    )
    print(
        f"[verify-stage] target={res.stage} passed={res.passed} "
        f"total={res.total_tests} passed_tests={res.passed_tests} "
        f"failed={res.failed_tests} errors={res.error_tests} skipped={res.skipped_tests}"
    )
    if res.errors:
        for err in res.errors:
            print(f"  ERROR: {err}", file=sys.stderr)
    if res.pytest_stdout:
        print(res.pytest_stdout)
    if not res.passed and res.pytest_stderr:
        print(res.pytest_stderr, file=sys.stderr)
    return 0 if res.passed else 1


def _cmd_verify_integrity(args: argparse.Namespace) -> int:
    root = Path(args.repo_root).resolve() if args.repo_root else _repo_root()
    dag = Path(args.dag).resolve() if args.dag else None
    scan_dirs = [Path(d).resolve() for d in args.scan_dir] if args.scan_dir else None
    allowed_stages = [args.stage] if args.stage else None
    report = verify_v2_integrity(
        root,
        dag_path=dag,
        scan_dirs=scan_dirs,
        allowed_stages=allowed_stages,
        firewall_stage=args.stage,
    )
    print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    return 0 if report.ok else 1


def _cmd_probe_backend(args: argparse.Namespace) -> int:
    root = Path(args.repo_root).resolve() if args.repo_root else _repo_root()
    out = Path(args.output).resolve() if args.output else (root / "artifacts" / "m0" / "hardware_parity_report.json")
    report = run_backend_probe(output_path=out)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report.get("overall_pass") is True else 1


def _cmd_predict(args: argparse.Namespace) -> int:
    try:
        mod = importlib.import_module("crlm_v2.cli.predict_cli")
    except ImportError as exc:
        print(
            f"ERROR: `crlm-v2 predict` requires M4 Tier-2 module `crlm_v2.cli.predict_cli` ({exc}).",
            file=sys.stderr,
        )
        return 2
    return int(mod.main(args.predict_args))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="crlm-v2", description="CRLM V2.7 CLI")
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_sb = sub.add_parser("run-sandboxed", help="Execute a command inside the OS-level bwrap sandbox")
    p_sb.add_argument("--stage", required=True, help="Pipeline stage (e.g., M0, M1_M2, M4_TIER0_TIER1, M3, M5_FREEZE, M6, M7_M8)")
    p_sb.add_argument("--repo-root", default=None, help="Override repository root path")
    p_sb.add_argument("--no-gpu", action="store_true", help="Do not bind /dev/dri inside sandbox")
    p_sb.add_argument("cmd", nargs=argparse.REMAINDER, help="Command to execute inside sandbox")
    p_sb.set_defaults(func=_cmd_run_sandboxed)

    p_vs = sub.add_parser("verify-stage", help="Run explicit DAG stage test verification (NO numeric --up-to)")
    p_vs.add_argument("--target", required=True, help="Target DAG stage name in configs/stage_test_dag.yaml")
    p_vs.add_argument("--repo-root", default=None, help="Override repository root path")
    p_vs.add_argument("--report", default=None, help="Optional JSON report output path")
    p_vs.set_defaults(func=_cmd_verify_stage)

    p_vi = sub.add_parser("verify-integrity", help="Verify provenance_dag.json SHA-256 hashes and detect orphan files")
    p_vi.add_argument("--repo-root", default=None, help="Override repository root path")
    p_vi.add_argument("--dag", default=None, help="Override provenance_dag.json path")
    p_vi.add_argument("--stage", default=None, help="Optional stage scope and firewall stage for read verification")
    p_vi.add_argument("--scan-dir", action="append", default=None, help="Optional directory to scan for orphans (repeatable)")
    p_vi.set_defaults(func=_cmd_verify_integrity)

    p_bp = sub.add_parser("probe-backend", help="Run CPU vs Intel Arc A750 (XPU) FP32 deterministic parity probe")
    p_bp.add_argument("--repo-root", default=None, help="Override repository root path")
    p_bp.add_argument("--output", default=None, help="Output JSON path (default: artifacts/m0/hardware_parity_report.json)")
    p_bp.set_defaults(func=_cmd_probe_backend)

    p_pr = sub.add_parser("predict", add_help=False, help="Run frozen M4/M5 patient inference CLI")
    p_pr.add_argument("predict_args", nargs=argparse.REMAINDER)
    p_pr.set_defaults(func=_cmd_predict)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "predict":
        return _cmd_predict(argparse.Namespace(predict_args=raw_argv[1:]))
    parser = build_parser()
    args = parser.parse_args(raw_argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

"""Explicit DAG-based stage test verifier reading configs/stage_test_dag.yaml.

Implements Part 01 §2.4 & Master Specification §4.1:
- NO numeric `--up-to` comparison (because M4 executes before M3!).
- Reads explicit required_tests set for `--target <STAGE>` from configs/stage_test_dag.yaml.
- Fails closed if ANY required test entry omits a non-empty `canonical_name`.
- Unlinks stale JUnit XML before invoking pytest (or uses a fresh temp XML if audit_logs is read-only)
  so a pre-collection error NEVER reports stale prior counts.
- Rejects missing test files, zero collected tests, missing/failed canonical test names per required test ID,
  and ANY skipped/failed/errored test inside target set.
- Runs AST anti-placeholder inspection rejecting constant assertions (including `assert True`,
  `assert 1 + 1 == 2`, and constant-assigned local variables like `x = True; assert x`), empty/`pass`/`...`,
  or unconditional skips.
"""

from __future__ import annotations

import ast
import datetime as dt
import json
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import yaml


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


@dataclass
class PlaceholderFinding:
    file_path: str
    test_name: str
    line_no: int
    reason: str


@dataclass
class StageVerificationResult:
    stage: str
    passed: bool
    required_test_ids: List[int]
    required_test_files: List[str]
    total_tests: int = 0
    passed_tests: int = 0
    failed_tests: int = 0
    error_tests: int = 0
    skipped_tests: int = 0
    missing_files: List[str] = field(default_factory=list)
    missing_canonical_tests: List[str] = field(default_factory=list)
    placeholder_findings: List[PlaceholderFinding] = field(default_factory=list)
    zero_collected_files: List[str] = field(default_factory=list)
    pytest_returncode: int = -1
    pytest_stdout: str = ""
    pytest_stderr: str = ""
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "stage": self.stage,
            "passed": self.passed,
            "required_test_ids": self.required_test_ids,
            "required_test_files": self.required_test_files,
            "total_tests": self.total_tests,
            "passed_tests": self.passed_tests,
            "failed_tests": self.failed_tests,
            "error_tests": self.error_tests,
            "skipped_tests": self.skipped_tests,
            "missing_files": self.missing_files,
            "missing_canonical_tests": self.missing_canonical_tests,
            "placeholder_findings": [
                {
                    "file_path": f.file_path,
                    "test_name": f.test_name,
                    "line_no": f.line_no,
                    "reason": f.reason,
                }
                for f in self.placeholder_findings
            ],
            "zero_collected_files": self.zero_collected_files,
            "pytest_returncode": self.pytest_returncode,
            "errors": self.errors,
        }


def load_stage_dag(dag_path: Optional[Path] = None, repo_root: Optional[Path] = None) -> Dict[str, Any]:
    """Load and validate configs/stage_test_dag.yaml."""
    root = (repo_root or _default_repo_root()).resolve()
    cfg_path = dag_path or (root / "configs" / "stage_test_dag.yaml")
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Stage DAG config missing: {cfg_path}")
    with open(cfg_path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict) or "stages" not in data or "tests" not in data:
        raise ValueError(f"Malformed stage_test_dag.yaml at {cfg_path}")

    stages = data["stages"]
    visiting: set[str] = set()
    visited: set[str] = set()

    def _dfs(st: str) -> None:
        if st in visiting:
            raise ValueError(f"Cycle detected in stage_test_dag.yaml involving '{st}'")
        if st in visited:
            return
        visiting.add(st)
        for dep in stages[st].get("depends_on", []):
            if dep not in stages:
                raise ValueError(f"Stage '{st}' depends on unknown stage '{dep}'")
            _dfs(dep)
        visiting.remove(st)
        visited.add(st)

    for st_name in stages:
        _dfs(st_name)
    return data


def _strip_docstring(stmts: list[ast.stmt]) -> list[ast.stmt]:
    if (
        stmts
        and isinstance(stmts[0], ast.Expr)
        and isinstance(stmts[0].value, ast.Constant)
        and isinstance(stmts[0].value.value, str)
    ):
        return stmts[1:]
    return stmts


def _is_pure_constant_expr(expr: ast.expr, const_vars: Optional[Set[str]] = None) -> bool:
    """Recursively check whether an AST expression depends solely on literal constants or constant-bound local vars."""
    if isinstance(expr, ast.Constant):
        return True
    if isinstance(expr, ast.Name):
        return bool(const_vars and expr.id in const_vars)
    if isinstance(expr, ast.UnaryOp):
        return _is_pure_constant_expr(expr.operand, const_vars)
    if isinstance(expr, ast.BinOp):
        return _is_pure_constant_expr(expr.left, const_vars) and _is_pure_constant_expr(
            expr.right, const_vars
        )
    if isinstance(expr, ast.BoolOp):
        return all(_is_pure_constant_expr(v, const_vars) for v in expr.values)
    if isinstance(expr, ast.Compare):
        return _is_pure_constant_expr(expr.left, const_vars) and all(
            _is_pure_constant_expr(c, const_vars) for c in expr.comparators
        )
    if isinstance(expr, ast.IfExp):
        return (
            _is_pure_constant_expr(expr.test, const_vars)
            and _is_pure_constant_expr(expr.body, const_vars)
            and _is_pure_constant_expr(expr.orelse, const_vars)
        )
    if isinstance(expr, (ast.Tuple, ast.List, ast.Set)):
        return all(_is_pure_constant_expr(e, const_vars) for e in expr.elts)
    if isinstance(expr, ast.Dict):
        return all(
            (k is None or _is_pure_constant_expr(k, const_vars))
            and _is_pure_constant_expr(v, const_vars)
            for k, v in zip(expr.keys, expr.values)
        )
    return False


def _is_constant_true_expr(expr: ast.expr, const_vars: Optional[Set[str]] = None) -> bool:
    """Return True if an assert test expression is purely constant (incl. constant-assigned locals)."""
    return _is_pure_constant_expr(expr, const_vars)


def _collect_constant_local_vars(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> Set[str]:
    """Identify local variables inside `fn` that are bound exclusively to constant expressions."""
    param_names = {a.arg for a in fn.args.args} | {a.arg for a in fn.args.kwonlyargs}
    const_vars: set[str] = set()
    non_const_vars: set[str] = set(param_names)

    for st in ast.walk(fn):
        if isinstance(st, ast.Assign):
            is_const_rhs = _is_pure_constant_expr(st.value, const_vars - non_const_vars)
            for target in st.targets:
                if isinstance(target, ast.Name):
                    if is_const_rhs and target.id not in non_const_vars:
                        const_vars.add(target.id)
                    else:
                        non_const_vars.add(target.id)
                        const_vars.discard(target.id)
        elif isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name):
            if st.value is not None and _is_pure_constant_expr(st.value, const_vars - non_const_vars):
                if st.target.id not in non_const_vars:
                    const_vars.add(st.target.id)
            else:
                non_const_vars.add(st.target.id)
                const_vars.discard(st.target.id)
        elif isinstance(st, ast.AugAssign) and isinstance(st.target, ast.Name):
            if not _is_pure_constant_expr(st.value, const_vars - non_const_vars):
                non_const_vars.add(st.target.id)
                const_vars.discard(st.target.id)
        elif isinstance(st, (ast.For, ast.AsyncFor)) and isinstance(st.target, ast.Name):
            non_const_vars.add(st.target.id)
            const_vars.discard(st.target.id)
        elif isinstance(st, (ast.With, ast.AsyncWith)):
            for item in st.items:
                if isinstance(item.optional_vars, ast.Name):
                    non_const_vars.add(item.optional_vars.id)
                    const_vars.discard(item.optional_vars.id)

    return const_vars - non_const_vars


def _has_unconditional_skip_decorator(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for dec in fn.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        if isinstance(target, ast.Attribute) and target.attr == "skip":
            return True
    return False


def detect_placeholder_tests(test_file: Path) -> List[PlaceholderFinding]:
    """AST scanner catching empty, pass-only, constant-assert (incl. const-local), or skipped tests."""
    source = test_file.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(test_file))
    findings: list[PlaceholderFinding] = []

    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if not node.name.startswith("test_"):
            continue

        if _has_unconditional_skip_decorator(node):
            findings.append(
                PlaceholderFinding(
                    file_path=str(test_file),
                    test_name=node.name,
                    line_no=node.lineno,
                    reason="Unconditional @pytest.mark.skip is prohibited inside target stage tests.",
                )
            )

        body = _strip_docstring(list(node.body))
        if not body:
            findings.append(
                PlaceholderFinding(
                    file_path=str(test_file),
                    test_name=node.name,
                    line_no=node.lineno,
                    reason="Test function has empty body.",
                )
            )
            continue

        if all(
            isinstance(st, ast.Pass)
            or (
                isinstance(st, ast.Expr)
                and isinstance(st.value, ast.Constant)
                and st.value.value is Ellipsis
            )
            for st in body
        ):
            findings.append(
                PlaceholderFinding(
                    file_path=str(test_file),
                    test_name=node.name,
                    line_no=node.lineno,
                    reason="Test function contains only pass/Ellipsis placeholder.",
                )
            )
            continue

        for st in body:
            if isinstance(st, ast.Expr) and isinstance(st.value, ast.Call):
                fn = st.value.func
                if isinstance(fn, ast.Attribute) and fn.attr == "skip":
                    findings.append(
                        PlaceholderFinding(
                            file_path=str(test_file),
                            test_name=node.name,
                            line_no=st.lineno,
                            reason="Unconditional pytest.skip() call inside target stage test.",
                        )
                    )

        const_vars = _collect_constant_local_vars(node)

        if len(body) == 1 and isinstance(body[0], ast.Assert) and _is_constant_true_expr(body[0].test, const_vars):
            findings.append(
                PlaceholderFinding(
                    file_path=str(test_file),
                    test_name=node.name,
                    line_no=body[0].lineno,
                    reason="Trivial constant assertion placeholder (`assert True` / constant expression).",
                )
            )
            continue

        asserts = [n for n in ast.walk(node) if isinstance(n, ast.Assert)]
        has_raises = any(
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr in {"raises", "warns"}
            for n in ast.walk(node)
        )
        if asserts and not has_raises and all(_is_constant_true_expr(a.test, const_vars) for a in asserts):
            findings.append(
                PlaceholderFinding(
                    file_path=str(test_file),
                    test_name=node.name,
                    line_no=node.lineno,
                    reason="All assertions in test function evaluate trivial constants or constant-bound locals.",
                )
            )
        if not asserts and not has_raises:
            findings.append(
                PlaceholderFinding(
                    file_path=str(test_file),
                    test_name=node.name,
                    line_no=node.lineno,
                    reason="Test function contains zero assertions and zero pytest.raises checks.",
                )
            )

    return findings


@dataclass
class _JUnitSummary:
    total: int
    failures: int
    errors: int
    skipped: int
    per_file_counts: Dict[str, int]
    passed_cases_by_file: Dict[str, set[str]]


def _parse_junit_xml(xml_path: Path) -> _JUnitSummary:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    suites = [root] if root.tag == "testsuite" else list(root.findall("testsuite"))

    total = 0
    failures = 0
    errors = 0
    skipped = 0
    per_file_counts: dict[str, int] = {}
    passed_cases_by_file: dict[str, set[str]] = {}

    for suite in suites:
        for tc in suite.findall("testcase"):
            total += 1
            file_attr = tc.attrib.get("file", "")
            classname = tc.attrib.get("classname", "")
            raw_name = tc.attrib.get("name", "")
            base_name = raw_name.split("[", 1)[0]
            key = file_attr or classname
            per_file_counts[key] = per_file_counts.get(key, 0) + 1

            is_fail = tc.find("failure") is not None
            is_err = tc.find("error") is not None
            is_skip = tc.find("skipped") is not None
            if is_fail:
                failures += 1
            elif is_err:
                errors += 1
            elif is_skip:
                skipped += 1
            else:
                passed_cases_by_file.setdefault(key, set()).add(base_name)

    return _JUnitSummary(
        total=total,
        failures=failures,
        errors=errors,
        skipped=skipped,
        per_file_counts=per_file_counts,
        passed_cases_by_file=passed_cases_by_file,
    )


def verify_stage(
    target_stage: str,
    *,
    repo_root: Optional[Path] = None,
    dag_path: Optional[Path] = None,
    python_executable: Optional[str] = None,
    report_path: Optional[Path] = None,
) -> StageVerificationResult:
    """Verify every required test and canonical test function for `target_stage` via stage_test_dag.yaml."""
    root = (repo_root or _default_repo_root()).resolve()
    dag = load_stage_dag(dag_path=dag_path, repo_root=root)

    stages = dag["stages"]
    tests_map = {int(k): v for k, v in dag["tests"].items()}

    if target_stage not in stages:
        raise ValueError(
            f"Unknown target stage '{target_stage}'. Valid DAG stages: {list(stages.keys())}"
        )

    stage_cfg = stages[target_stage]
    req_ids = [int(tid) for tid in stage_cfg["required_tests"]]

    for dep in stage_cfg.get("depends_on", []):
        dep_ids = {int(tid) for tid in stages[dep]["required_tests"]}
        missing_dep_ids = sorted(dep_ids - set(req_ids))
        if missing_dep_ids:
            raise ValueError(
                f"DAG inconsistency: stage '{target_stage}' depends on '{dep}' but omits tests {missing_dep_ids}"
            )

    req_rel_paths: list[str] = []
    req_abs_paths: list[Path] = []
    req_canonical_specs: list[tuple[int, str, str]] = []
    schema_errors: list[str] = []

    for tid in req_ids:
        if tid not in tests_map:
            raise ValueError(f"Stage '{target_stage}' references undefined test ID {tid}")
        rel = tests_map[tid]["path"]
        cname = tests_map[tid].get("canonical_name")
        req_rel_paths.append(rel)
        req_abs_paths.append(root / rel)
        if not isinstance(cname, str) or not cname.strip():
            schema_errors.append(
                f"DAG test entry {tid} ({rel}) is missing mandatory non-empty 'canonical_name' (fail-closed)."
            )
            req_canonical_specs.append((tid, rel, ""))
        else:
            req_canonical_specs.append((tid, rel, cname.strip()))

    result = StageVerificationResult(
        stage=target_stage,
        passed=False,
        required_test_ids=req_ids,
        required_test_files=req_rel_paths,
        errors=list(schema_errors),
    )

    if schema_errors:
        _maybe_write_report(result, report_path)
        return result

    for rel, abs_p in zip(req_rel_paths, req_abs_paths):
        if not abs_p.is_file():
            result.missing_files.append(rel)
            result.errors.append(f"Required test file missing: {rel}")
        else:
            findings = detect_placeholder_tests(abs_p)
            result.placeholder_findings.extend(findings)
            for f in findings:
                result.errors.append(f"Placeholder/skip defect in {rel}:{f.line_no} ({f.test_name}): {f.reason}")

    if result.missing_files or result.placeholder_findings:
        _maybe_write_report(result, report_path)
        return result

    py_exe = python_executable or sys.executable
    audit_dir = root / "artifacts" / "audit_logs"
    cache_dir = root / "artifacts" / "v2_cache" / "pytest_cache"
    tmp_ctx: Optional[tempfile.TemporaryDirectory[str]] = None

    # Always remove stale JUnit XML before pytest; if audit_logs is read-only (e.g. read-only audit sandbox),
    # emit JUnit + pytest cache into a fresh TemporaryDirectory so stale XML is NEVER reused!
    try:
        audit_dir.mkdir(parents=True, exist_ok=True)
        cache_dir.mkdir(parents=True, exist_ok=True)
        junit_path = audit_dir / f"junit_stage_{target_stage}.xml"
        if junit_path.exists():
            junit_path.unlink()
        # Probe writability
        probe_fd, probe_name = tempfile.mkstemp(dir=str(audit_dir), prefix=".junit_probe_")
        os.close(probe_fd)
        os.unlink(probe_name)
    except OSError:
        tmp_ctx = tempfile.TemporaryDirectory(prefix=f"crlm_verify_{target_stage}_")
        tmp_base = Path(tmp_ctx.name)
        junit_path = tmp_base / f"junit_stage_{target_stage}.xml"
        cache_dir = tmp_base / "pytest_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)

    try:
        cmd = [
            py_exe,
            "-m",
            "pytest",
            "-v",
            "--tb=short",
            "-o",
            f"cache_dir={cache_dir}",
            f"--junitxml={junit_path}",
            *[str(p) for p in req_abs_paths],
        ]
        proc = subprocess.run(
            cmd,
            cwd=str(root),
            capture_output=True,
            text=True,
            check=False,
        )
        result.pytest_returncode = proc.returncode
        result.pytest_stdout = proc.stdout
        result.pytest_stderr = proc.stderr

        if not junit_path.is_file():
            result.errors.append(f"pytest did not emit fresh JUnit XML report at {junit_path} (rc={proc.returncode})")
            _maybe_write_report(result, report_path)
            return result

        summary = _parse_junit_xml(junit_path)
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    result.total_tests = summary.total
    result.failed_tests = summary.failures
    result.error_tests = summary.errors
    result.skipped_tests = summary.skipped
    result.passed_tests = max(0, summary.total - summary.failures - summary.errors - summary.skipped)

    for tid, rel, canonical_name in req_canonical_specs:
        stem = Path(rel).stem
        norm_rel = rel.replace("\\", "/")
        matched_keys = [
            key
            for key in summary.per_file_counts
            if norm_rel in key.replace("\\", "/") or stem in key
        ]
        matched_total = sum(summary.per_file_counts[k] for k in matched_keys)
        if matched_total == 0:
            result.zero_collected_files.append(rel)
            result.errors.append(f"Required test file collected 0 tests: {rel}")
            continue

        passed_names: set[str] = set()
        for k in matched_keys:
            passed_names.update(summary.passed_cases_by_file.get(k, set()))
        if canonical_name not in passed_names:
            spec_label = f"Test {tid}:{rel}::{canonical_name}"
            result.missing_canonical_tests.append(spec_label)
            result.errors.append(
                f"Required canonical test '{canonical_name}' (Test {tid} in {rel}) did not execute and pass."
            )

    if summary.total == 0:
        result.errors.append("pytest collected 0 tests total for target stage.")
    if summary.failures > 0:
        result.errors.append(f"{summary.failures} test(s) failed in target stage '{target_stage}'.")
    if summary.errors > 0:
        result.errors.append(f"{summary.errors} test error(s) in target stage '{target_stage}'.")
    if summary.skipped > 0:
        result.errors.append(
            f"{summary.skipped} test(s) were SKIPPED in target stage '{target_stage}' (policy: SKIPPED in target set => FAILED)."
        )
    if proc.returncode != 0:
        result.errors.append(f"pytest exited with non-zero return code {proc.returncode}.")

    result.passed = len(result.errors) == 0
    _maybe_write_report(result, report_path)
    return result


def _maybe_write_report(result: StageVerificationResult, report_path: Optional[Path]) -> None:
    if report_path is None:
        return
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(result.to_dict(), fh, indent=2, sort_keys=True)

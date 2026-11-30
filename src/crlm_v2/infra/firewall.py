"""Application-layer anti-leakage firewall, guarded_open() audit logger, and AST leakage scanner.

Complements OS-level bwrap mount isolation (sandbox_runner.py) by:
1. Blocking any access to ~/.cache/crlm*, .git/refs/heads/main, or git subprocesses (incl. env/sh wrappers) across ALL stages.
2. Blocking any access to data/raw/vault_external/ (and legacy unmoved external cohort paths) in M0..M5.
3. Restricting M0_METADATA_ONLY strictly to cohorts carrying M0_METADATA_ONLY in static_exposure_ledger.json
   (GSE315534, GSE225857, E-MTAB-11536) and read-only access on an explicit non-expression/non-archive/non-PDF allowlist.
4. Enforcing strict schema + mandatory M5 artifact & acceptance verification of artifacts/m5/FREEZE_LOCK.json before
   external unsealing in M6..M8, and keeping spatial cohort GSE335552 blocked during M6 (allowed only in M7/M8).
5. Always logging real SHA-256 digests on allowed regular-file reads (O(1) stat-keyed cache) in DEV/UNSEALED stages.
"""

from __future__ import annotations

import ast
import datetime as dt
import hashlib
import json
import os
import re
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, IO, Iterable, List, Optional, Sequence, Tuple

DEV_ONLY_STAGES = frozenset(
    {
        "M0",
        "M1",
        "M2",
        "M1_M2",
        "M4",
        "M4_TIER0",
        "M4_TIER1",
        "M4_TIER0_TIER1",
        "M4_TIER2",
        "M3",
        "M5",
        "M5_FREEZE",
    }
)

POST_FREEZE_ARTIFACT_DIRS = ("m6", "m6_unsealed_staging", "m7", "m8")

EXTERNAL_METADATA_ONLY_STAGES = frozenset({"M0_METADATA_ONLY"})

EXTERNAL_M6_STAGES = frozenset({"M6"})
EXTERNAL_M7_M8_STAGES = frozenset({"M7", "M8", "M7_M8"})
EXTERNAL_UNSEALED_STAGES = EXTERNAL_M6_STAGES | EXTERNAL_M7_M8_STAGES

ALL_VALID_STAGES = (
    DEV_ONLY_STAGES | EXTERNAL_METADATA_ONLY_STAGES | EXTERNAL_UNSEALED_STAGES
)

# Exact cohorts authorized for M0_METADATA_ONLY per configs/static_exposure_ledger.json
M0_METADATA_ALLOWED_COHORTS = frozenset(
    {
        "GSE315534",
        "GSE225857",
        "E-MTAB-11536",
    }
)

M6_ALLOWED_EXTERNAL_COHORTS = frozenset(
    {
        "GSE315534",
        "GSE225857",
        "E-MTAB-11536",
        "GSE178318",
        "GSE203608",
        "GSE298084",
    }
)

M7_ONLY_EXTERNAL_COHORTS = frozenset({"GSE335552"})

EXTERNAL_COHORT_IDS = M6_ALLOWED_EXTERNAL_COHORTS | M7_ONLY_EXTERNAL_COHORTS

M5_REQUIRED_TEST_IDS: List[int] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16]

# Mandatory M5 deliverables required in FREEZE_LOCK.json before external unsealing (Part 05 §2)
M5_REQUIRED_FROZEN_ARTIFACTS: Tuple[str, ...] = (
    "artifacts/m5/m5_stage_verification.json",
    "artifacts/m5/nominated_candidates.json",
    "artifacts/m5/frozen_lr_family.json",
    "artifacts/m5/deployed_models_manifest.json",
    "artifacts/m5/power_simulation_2d.json",
)

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

# Strict allowlist for M0_METADATA_ONLY on local vault files: ONLY pure clinical/sampleinfo/series_matrix/header/feature-list files
# Mixed cell-metadata tables (*immune_meta*, *non_immune_meta*, *cell_meta*, *meta.txt.gz) are explicitly blocked!
_M0_METADATA_ALLOWLIST_RE = re.compile(
    r"^(?:"
    r".*(?:clinical|sampleinfo|donor|series_matrix|soft|readme|manifest)"
    r".*\.(?:txt|tsv|csv|json|yaml|yml|md)(?:\.gz)?$"
    r"|features\.tsv(?:\.gz)?$"
    r"|barcodes\.tsv(?:\.gz)?$"
    r")$",
    re.IGNORECASE,
)

# Explicit hard blocklist (checked BEFORE allowlist) for expression/count/mixed-cell-meta/archive/PDF payloads
_M0_BLOCKED_PAYLOAD_RE = re.compile(
    r"(?:\.mtx(?:\.gz)?$|\.h5$|\.h5ad$|\.hdf5$|\.pdf$|\.tar(?:\.gz|\.bz2|\.xz)?$|\.zip$|\.parquet(?:\.gz)?$"
    r"|immune_meta|non_immune_meta|cell_meta|meta\.txt\.gz$|meta\.tsv\.gz$|meta\.csv\.gz$"
    r"|expression|counts|matrix(?!.*series_matrix)|umi_counts|raw_counts)",
    re.IGNORECASE,
)

_LEGACY_CACHE_SEGMENT = ".cache" + os.sep + "crlm"

# In-process O(1) stat-keyed SHA-256 cache: (st_dev, st_ino, st_size, st_mtime_ns) -> hex sha256
_SHA256_STAT_CACHE: Dict[Tuple[int, int, int, int], str] = {}


class FirewallViolationError(PermissionError):
    """Raised when an operation violates CRLM V2 anti-leakage firewall rules."""


def _default_repo_root() -> Path:
    env_root = os.environ.get("CRLM_REPO_ROOT")
    if env_root:
        return Path(env_root).resolve()
    return Path(__file__).resolve().parents[3]


def _cached_file_sha256(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    st = path.stat()
    key = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
    cached = _SHA256_STAT_CACHE.get(key)
    if cached is not None:
        return cached
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    digest = h.hexdigest()
    _SHA256_STAT_CACHE[key] = digest
    return digest


def _is_under(candidate: Path, parent: Path) -> bool:
    try:
        candidate.relative_to(parent)
        return True
    except ValueError:
        return False


def _is_legacy_cache_path(raw_str: str, resolved_str: str) -> bool:
    for s in (raw_str, resolved_str):
        norm = s.replace("\\", "/")
        if "/.cache/crlm" in norm or norm.endswith("/.cache/crlm") or "~/.cache/crlm" in norm:
            return True
        if _LEGACY_CACHE_SEGMENT in s:
            return True
    return False


def _is_git_history_path(candidate: Path, repo_root: Path) -> bool:
    git_dir = repo_root / ".git"
    if _is_under(candidate, git_dir):
        return True
    return ".git" in candidate.parts


def _is_external_data_path(candidate: Path, repo_root: Path) -> bool:
    vault_dir = repo_root / "data" / "raw" / "vault_external"
    if _is_under(candidate, vault_dir):
        return True
    raw_dir = repo_root / "data" / "raw"
    for cohort_id in EXTERNAL_COHORT_IDS:
        if _is_under(candidate, raw_dir / cohort_id):
            return True
    return "vault_external" in candidate.parts


def _detect_external_cohort(candidate: Path, repo_root: Path) -> Optional[str]:
    for cohort_id in sorted(EXTERNAL_COHORT_IDS):
        if cohort_id in candidate.parts:
            return cohort_id
    vault_dir = repo_root / "data" / "raw" / "vault_external"
    if _is_under(candidate, vault_dir):
        rel = candidate.relative_to(vault_dir)
        if rel.parts:
            return rel.parts[0]
    return None


def _is_allowed_m0_metadata_file(path: Path) -> bool:
    name = path.name
    if _M0_BLOCKED_PAYLOAD_RE.search(name):
        return False
    return bool(_M0_METADATA_ALLOWLIST_RE.match(name))


def validate_freeze_lock(repo_root: Path) -> Dict[str, Any]:
    """Strictly validate artifacts/m5/FREEZE_LOCK.json schema, M5 acceptance report, and mandatory frozen digests.

    Raises FirewallViolationError if missing, malformed, incomplete, missing any mandatory Part 05 M5 deliverable,
    missing valid M5 stage acceptance evidence, or if any frozen artifact digest drifts on disk.
    """
    root = repo_root.resolve()
    freeze_lock = root / "artifacts" / "m5" / "FREEZE_LOCK.json"
    if not freeze_lock.is_file():
        raise FirewallViolationError(
            f"External unsealing requires verified '{freeze_lock}'."
        )
    try:
        payload = json.loads(freeze_lock.read_text(encoding="utf-8"))
    except Exception as exc:
        raise FirewallViolationError(f"Corrupt FREEZE_LOCK.json at '{freeze_lock}': {exc}") from exc

    if not isinstance(payload, dict):
        raise FirewallViolationError("FREEZE_LOCK.json must be a JSON object.")

    schema_ver = payload.get("schema_version")
    if not isinstance(schema_ver, str) or not schema_ver.startswith("2.7"):
        raise FirewallViolationError(
            f"FREEZE_LOCK.json invalid schema_version={schema_ver!r}; expected '2.7.x'."
        )

    if payload.get("stage") != "M5_FREEZE":
        raise FirewallViolationError(
            f"FREEZE_LOCK.json invalid stage={payload.get('stage')!r}; expected 'M5_FREEZE'."
        )

    if payload.get("stage_verification_passed") is not True:
        raise FirewallViolationError(
            "FREEZE_LOCK.json requires stage_verification_passed == True."
        )

    req_ids = payload.get("required_test_ids")
    if not isinstance(req_ids, list) or sorted(int(x) for x in req_ids) != M5_REQUIRED_TEST_IDS:
        raise FirewallViolationError(
            f"FREEZE_LOCK.json required_test_ids must match M5_FREEZE 15-test set {M5_REQUIRED_TEST_IDS}, got {req_ids!r}."
        )

    frozen_map = payload.get("frozen_artifact_sha256")
    if not isinstance(frozen_map, dict) or len(frozen_map) == 0:
        raise FirewallViolationError(
            "FREEZE_LOCK.json must include a non-empty 'frozen_artifact_sha256' digest map."
        )

    # Require ALL 5 mandatory Part 05 M5 deliverables in frozen_artifact_sha256
    missing_mandatory = [rel for rel in M5_REQUIRED_FROZEN_ARTIFACTS if rel not in frozen_map]
    if missing_mandatory:
        raise FirewallViolationError(
            f"FREEZE_LOCK.json missing mandatory M5 deliverables in frozen_artifact_sha256: {missing_mandatory}."
        )

    for rel_path, expected_sha in sorted(frozen_map.items()):
        if not isinstance(rel_path, str) or not rel_path.strip():
            raise FirewallViolationError("FREEZE_LOCK.json contains invalid artifact key.")
        if not isinstance(expected_sha, str) or not _HEX64_RE.match(expected_sha):
            raise FirewallViolationError(
                f"FREEZE_LOCK.json invalid SHA-256 for '{rel_path}': {expected_sha!r}."
            )
        target = (root / rel_path).resolve()
        if not _is_under(target, root) or not target.is_file():
            raise FirewallViolationError(
                f"FREEZE_LOCK.json frozen artifact missing on disk: '{rel_path}'."
            )
        if _is_external_data_path(target, root):
            raise FirewallViolationError(
                f"FREEZE_LOCK.json cannot list vault_external artifact: '{rel_path}'."
            )
        actual_sha = _cached_file_sha256(target)
        if actual_sha != expected_sha:
            raise FirewallViolationError(
                f"FREEZE_LOCK.json SHA-256 mismatch for '{rel_path}': expected={expected_sha}, actual={actual_sha}."
            )

    # Cross-check the frozen M5 stage verification report on disk (cannot be self-declared without passing report)
    m5_verif_path = root / "artifacts" / "m5" / "m5_stage_verification.json"
    try:
        m5_verif = json.loads(m5_verif_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise FirewallViolationError(f"Failed to parse {m5_verif_path}: {exc}") from exc
    if not isinstance(m5_verif, dict):
        raise FirewallViolationError("FREEZE_LOCK.json M5 stage verification report must be a JSON object.")

    total_tests = m5_verif.get("total_tests")
    passed_tests = m5_verif.get("passed_tests")
    failed_tests = m5_verif.get("failed_tests")
    error_tests = m5_verif.get("error_tests")
    skipped_tests = m5_verif.get("skipped_tests")
    pytest_rc = m5_verif.get("pytest_returncode")
    missing_canon = m5_verif.get("missing_canonical_tests")
    missing_files = m5_verif.get("missing_files", [])
    placeholder_findings = m5_verif.get("placeholder_findings", [])
    zero_collected = m5_verif.get("zero_collected_files", [])

    if (
        m5_verif.get("stage") != "M5_FREEZE"
        or m5_verif.get("passed") is not True
        or not isinstance(total_tests, int)
        or isinstance(total_tests, bool)
        or not isinstance(passed_tests, int)
        or isinstance(passed_tests, bool)
        or total_tests < len(M5_REQUIRED_TEST_IDS)
        or passed_tests != total_tests
        or failed_tests != 0
        or error_tests != 0
        or skipped_tests != 0
        or pytest_rc != 0
        or not isinstance(missing_canon, list)
        or len(missing_canon) != 0
        or not isinstance(missing_files, list)
        or len(missing_files) != 0
        or not isinstance(placeholder_findings, list)
        or len(placeholder_findings) != 0
        or not isinstance(zero_collected, list)
        or len(zero_collected) != 0
        or sorted(int(x) for x in m5_verif.get("required_test_ids", [])) != M5_REQUIRED_TEST_IDS
    ):
        raise FirewallViolationError(
            "FREEZE_LOCK.json M5 stage verification report failed strict 15-test passing acceptance contract "
            "(requires passed==True, passed_tests==total_tests>=15, failed==error==skipped==0, "
            "pytest_returncode==0, and missing_canonical_tests==[])."
        )

    return payload


def _append_audit_record(
    audit_log: Path,
    *,
    stage: str,
    mode: str,
    requested_path: str,
    resolved_path: str,
    allowed: bool,
    reason: str,
    file_sha256: Optional[str] = None,
    size_bytes: Optional[int] = None,
) -> None:
    try:
        audit_log.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "pid": os.getpid(),
            "stage": stage,
            "mode": mode,
            "requested_path": requested_path,
            "resolved_path": resolved_path,
            "allowed": allowed,
            "reason": reason,
            "size_bytes": size_bytes,
            "sha256": file_sha256,
        }
        with open(audit_log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=True) + "\n")
    except OSError:
        if not allowed:
            return
        raise


def validate_path_access(
    path: str | os.PathLike[str],
    stage: str,
    *,
    mode: str = "r",
    repo_root: Optional[Path] = None,
    audit_log: Optional[Path] = None,
    compute_sha256: bool = True,
) -> Path:
    """Validate `path` against CRLM V2 firewall rules and emit a JSONL audit entry.

    Raises FirewallViolationError on any prohibited access BEFORE reading any file bytes.
    In DEV_ONLY_STAGES and EXTERNAL_UNSEALED_STAGES, ALL allowed regular-file reads record a
    cached SHA-256 digest regardless of `compute_sha256` (so audit logs never omit digests).
    """
    if stage not in ALL_VALID_STAGES:
        raise FirewallViolationError(f"Unknown CRLM stage '{stage}'; refusing unvalidated access.")

    default_root = _default_repo_root()
    root = (repo_root or default_root).resolve()
    raw_str = os.fspath(path)
    expanded = Path(os.path.expanduser(raw_str))
    if not expanded.is_absolute():
        abs_unres = (Path.cwd() / expanded).absolute()
    else:
        abs_unres = expanded
    resolved = abs_unres.resolve()

    default_log_env = os.environ.get("CRLM_FIREWALL_LOG")
    if audit_log is not None:
        log_path = audit_log
    elif default_log_env and root == default_root:
        log_path = Path(default_log_env)
    else:
        log_path = root / "artifacts" / "audit_logs" / "firewall_access.jsonl"

    is_write_mode = any(flag in mode for flag in ("w", "a", "x", "+"))

    def _deny(reason: str) -> None:
        _append_audit_record(
            log_path,
            stage=stage,
            mode=mode,
            requested_path=raw_str,
            resolved_path=str(resolved),
            allowed=False,
            reason=reason,
        )
        raise FirewallViolationError(f"[FIREWALL BLOCKED][stage={stage}] {reason}: {raw_str} -> {resolved}")

    # Rule 1: Legacy V1 cache is banned in ALL stages
    if _is_legacy_cache_path(raw_str, str(resolved)):
        _deny("Access to prohibited legacy cache (~/.cache/crlm*) is strictly forbidden in all V2 stages.")

    # Rule 2: Reading .git internals / main branch history is banned in ALL stages
    if _is_git_history_path(abs_unres, root) or _is_git_history_path(resolved, root):
        _deny("Direct access to .git history/refs is strictly forbidden in production pipelines.")

    if stage in DEV_ONLY_STAGES and any(
        _is_under(candidate, root / "artifacts" / name)
        for candidate in (abs_unres, resolved)
        for name in POST_FREEZE_ARTIFACT_DIRS
    ):
        _deny("Post-freeze artifacts are forbidden during M0-M5 development stages.")

    # Rule 3: External vault isolation
    is_ext = _is_external_data_path(abs_unres, root) or _is_external_data_path(resolved, root)
    if is_ext:
        if is_write_mode:
            _deny("vault_external/ is strictly read-only in ALL stages (write/append/create/update blocked).")

        cohort = _detect_external_cohort(resolved, root) or _detect_external_cohort(abs_unres, root)

        if stage in DEV_ONLY_STAGES:
            _deny("External cohort vault_external/ is physically forbidden during M0-M5 development stages.")
        elif stage in EXTERNAL_METADATA_ONLY_STAGES:
            if cohort not in M0_METADATA_ALLOWED_COHORTS:
                _deny(
                    f"Cohort '{cohort}' is NOT authorized for M0_METADATA_ONLY "
                    f"(allowed only: {sorted(M0_METADATA_ALLOWED_COHORTS)} per static_exposure_ledger.json)."
                )
            if not (_is_allowed_m0_metadata_file(resolved) and _is_allowed_m0_metadata_file(abs_unres)):
                _deny(
                    "M0_METADATA_ONLY allows read-only access ONLY to explicitly allowlisted clinical/metadata/header files "
                    "(expression matrices, counts, PDFs, and archives are blocked)."
                )
        elif stage in EXTERNAL_UNSEALED_STAGES:
            try:
                validate_freeze_lock(root)
            except FirewallViolationError as exc:
                _deny(str(exc))

            if stage in EXTERNAL_M6_STAGES and cohort in M7_ONLY_EXTERNAL_COHORTS:
                _deny(
                    f"Cohort '{cohort}' is restricted to M7/M8 per static_exposure_ledger.json and forbidden in stage M6."
                )

    # Rule 4: Raw Dev data is strictly read-only
    dev_dir = root / "data" / "raw" / "dev"
    if (_is_under(abs_unres, dev_dir) or _is_under(resolved, dev_dir)) and is_write_mode:
        _deny("data/raw/dev/ is immutable and strictly read-only.")

    # Always log cached SHA-256 on allowed regular-file reads in DEV/UNSEALED stages;
    # in M0_METADATA_ONLY honor compute_sha256=False to avoid unsolicited full-body reads.
    is_read = "r" in mode and not is_write_mode
    digest: Optional[str] = None
    size_bytes: Optional[int] = None
    if is_read and resolved.is_file():
        size_bytes = resolved.stat().st_size
        should_hash = (stage not in EXTERNAL_METADATA_ONLY_STAGES) or compute_sha256
        if should_hash:
            digest = _cached_file_sha256(resolved)

    _append_audit_record(
        log_path,
        stage=stage,
        mode=mode,
        requested_path=raw_str,
        resolved_path=str(resolved),
        allowed=True,
        reason="ALLOWED",
        file_sha256=digest,
        size_bytes=size_bytes,
    )
    return resolved


def guarded_open(
    path: str | os.PathLike[str],
    mode: str = "r",
    *,
    stage: str,
    repo_root: Optional[Path] = None,
    audit_log: Optional[Path] = None,
    compute_sha256: bool = True,
    **kwargs: Any,
) -> IO[Any]:
    """Anti-leakage guarded file opener with mandatory cached SHA-256 JSONL audit logging."""
    resolved = validate_path_access(
        path,
        stage=stage,
        mode=mode,
        repo_root=repo_root,
        audit_log=audit_log,
        compute_sha256=compute_sha256,
    )
    return open(resolved, mode, **kwargs)


_WRAPPER_EXECUTABLES = frozenset({"env", "nice", "nohup", "stdbuf", "timeout", "time", "exec", "command"})
_SHELL_EXECUTABLES = frozenset({"sh", "bash", "zsh", "dash", "ksh", "fish"})
_GIT_CMD_RE = re.compile(r"(?:^|[;&|(\s`'\"])(?:/[\w./-]*/)?git(?:\s|$|[;&|)'\"])", re.IGNORECASE)


def _command_invokes_git(tokens: Sequence[str]) -> bool:
    if not tokens:
        return False
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        base = Path(tok).name.lower()
        if base == "git":
            return True
        if base in _WRAPPER_EXECUTABLES:
            idx += 1
            while idx < len(tokens) and (
                tokens[idx].startswith("-") or ("=" in tokens[idx] and not tokens[idx].startswith("/"))
            ):
                if tokens[idx] in {"-u", "-C", "-S", "-n"} and idx + 1 < len(tokens):
                    idx += 2
                else:
                    idx += 1
            continue
        if base in _SHELL_EXECUTABLES:
            for j in range(idx + 1, len(tokens)):
                if _GIT_CMD_RE.search(tokens[j]):
                    return True
            break
        break

    joined = " ".join(tokens)
    return bool(_GIT_CMD_RE.search(joined))


def guarded_subprocess_run(
    cmd: Sequence[str] | str,
    *,
    stage: str,
    repo_root: Optional[Path] = None,
    audit_log: Optional[Path] = None,
    **kwargs: Any,
) -> subprocess.CompletedProcess[Any]:
    """Wrapper around subprocess.run that strictly blocks git invocations (including env/shell wrappers)."""
    if isinstance(cmd, str):
        try:
            tokens = shlex.split(cmd)
        except ValueError:
            tokens = cmd.strip().split()
    else:
        tokens = [str(c) for c in cmd]

    root = (repo_root or _default_repo_root()).resolve()
    log_path = audit_log or (root / "artifacts" / "audit_logs" / "firewall_access.jsonl")

    if _command_invokes_git(tokens):
        joined = " ".join(tokens)
        _append_audit_record(
            log_path,
            stage=stage,
            mode="exec",
            requested_path=joined,
            resolved_path=Path(tokens[0]).name if tokens else "git",
            allowed=False,
            reason="Prohibited git subprocess execution in production pipeline.",
        )
        raise FirewallViolationError(
            f"[FIREWALL BLOCKED][stage={stage}] git subprocess invocation is forbidden: {tokens}"
        )
    return subprocess.run(cmd, **kwargs)


@dataclass(frozen=True)
class LeakageViolation:
    file_path: str
    line_no: int
    rule_id: str
    message: str


_SUBPROCESS_FUNCS = frozenset({"run", "Popen", "check_output", "check_call", "call", "system", "popen"})
_PATH_JOIN_FUNCS = frozenset({"join", "Path", "PurePath", "PurePosixPath", "PosixPath"})
_FORBIDDEN_CACHE_MARKER = ".cache/crlm"


def _extract_string_literals(node: ast.AST) -> list[str]:
    vals: list[str] = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            vals.append(sub.value)
    return vals


def _docstring_constant_ids(tree: ast.AST) -> set[int]:
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                ids.add(id(node.body[0].value))
    return ids


def _segments_reference_legacy_cache(segments: Sequence[str]) -> bool:
    norm_segs = [s.replace("\\", "/").strip().strip("/").lower() for s in segments if s]
    if any(_FORBIDDEN_CACHE_MARKER in s for s in norm_segs):
        return True
    has_cache = any(s == ".cache" or s.endswith("/.cache") for s in norm_segs)
    has_crlm = any(s == "crlm" or s.startswith("crlm") or "/crlm" in s for s in norm_segs)
    return has_cache and has_crlm


def _collect_div_chain_literals(node: ast.BinOp) -> list[str]:
    parts: list[str] = []

    def _walk_div(cur: ast.AST) -> None:
        if isinstance(cur, ast.BinOp) and isinstance(cur.op, ast.Div):
            _walk_div(cur.left)
            _walk_div(cur.right)
        elif isinstance(cur, ast.Constant) and isinstance(cur.value, str):
            parts.append(cur.value)
        elif isinstance(cur, ast.JoinedStr):
            parts.extend(_extract_string_literals(cur))

    _walk_div(node)
    return parts


def scan_file_for_leakage_violations(path: Path) -> List[LeakageViolation]:
    """Static AST audit checking for git invocations (incl. env/shell wrappers) and legacy cache references."""
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    violations: list[LeakageViolation] = []
    doc_ids = _docstring_constant_ids(tree)
    reported: set[tuple[int, str]] = set()

    def _add(line_no: int, rule_id: str, message: str) -> None:
        key = (line_no, rule_id)
        if key not in reported:
            reported.add(key)
            violations.append(LeakageViolation(file_path=str(path), line_no=line_no, rule_id=rule_id, message=message))

    resolved_posix = path.resolve().as_posix()
    is_firewall_self = resolved_posix.endswith(
        ("crlm_v2/infra/firewall.py", "crlm_v2/infra/sandbox_runner.py")
    )

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn_name = (
                node.func.attr
                if isinstance(node.func, ast.Attribute)
                else (node.func.id if isinstance(node.func, ast.Name) else "")
            )
            if fn_name in _SUBPROCESS_FUNCS:
                lits = _extract_string_literals(node)
                if _command_invokes_git(lits):
                    _add(
                        node.lineno,
                        "PROHIBITED_GIT_SUBPROCESS",
                        f"Production code invokes git subprocess ({lits}); static configs must be used instead.",
                    )

            if not is_firewall_self and fn_name in _PATH_JOIN_FUNCS:
                lits = _extract_string_literals(node)
                if _segments_reference_legacy_cache(lits):
                    _add(
                        node.lineno,
                        "PROHIBITED_LEGACY_CACHE_REF",
                        f"Multi-segment path construction references prohibited legacy cache ({lits}).",
                    )

        if not is_firewall_self and isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            div_lits = _collect_div_chain_literals(node)
            if _segments_reference_legacy_cache(div_lits):
                _add(
                    node.lineno,
                    "PROHIBITED_LEGACY_CACHE_REF",
                    f"Pathlib '/' chain references prohibited legacy cache ({div_lits}).",
                )

        if (
            not is_firewall_self
            and isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in doc_ids
        ):
            norm = node.value.replace("\\", "/").lower()
            if _FORBIDDEN_CACHE_MARKER in norm:
                _add(
                    node.lineno,
                    "PROHIBITED_LEGACY_CACHE_REF",
                    f"Reference to prohibited legacy cache path '{node.value}'.",
                )
            if "git show main" in norm:
                _add(
                    node.lineno,
                    "PROHIBITED_GIT_MAIN_REF",
                    f"Reference to prohibited 'git show main' command: '{node.value}'.",
                )

    return violations


def scan_codebase_for_leakage_violations(roots: Iterable[Path] | Path) -> List[LeakageViolation]:
    """Recursively scan Python sources for git-main and legacy cache anti-leakage violations."""
    root_list = [roots] if isinstance(roots, Path) else list(roots)
    violations: list[LeakageViolation] = []
    for root in root_list:
        if root.is_file() and root.suffix == ".py":
            violations.extend(scan_file_for_leakage_violations(root))
            continue
        if not root.exists():
            continue
        for py_file in sorted(root.rglob("*.py")):
            if "__pycache__" in py_file.parts:
                continue
            violations.extend(scan_file_for_leakage_violations(py_file))
    return violations

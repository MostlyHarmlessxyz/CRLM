"""Cryptographic provenance DAG recorder, M0 external-audit schema validator, and stage-scoped verify_v2_integrity().

Implements Part 01 §1, Master Specification Test 16 & Part 06 §2.4:
- Enforces stage firewall validation BEFORE hashing any artifact or input in ProvenanceDAG.record_artifact().
- Uses file-locked (fcntl.flock) reload-merge-atomic-replace in ProvenanceDAG.save(), clearing pending dirty
  keys ONLY AFTER os.replace() succeeds (storage-failure retry safety).
- Supports stage-scoped verification (`allowed_stages` and `firewall_stage`) so M0/M1..M5 verification NEVER
  opens or hashes sealed external vault inputs recorded by later stages.
- Validates required M0 external feasibility & PaSCient decision schemas (rejecting empty `{}` or missing routes).
"""

from __future__ import annotations

import datetime as dt
import fcntl
import hashlib
import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set

from crlm_v2.infra.firewall import (
    ALL_VALID_STAGES,
    FirewallViolationError,
    validate_path_access,
)


DEFAULT_IGNORED_ARTIFACT_SUBDIRS = frozenset(
    {
        "v2_cache",
        "audit_logs",
        "audits",
        "__pycache__",
    }
)

DEFAULT_ARTIFACT_EXTENSIONS = frozenset(
    {
        ".csv",
        ".tsv",
        ".parquet",
        ".csv.gz",
        ".tsv.gz",
        ".parquet.gz",
        ".json",
        ".yaml",
        ".yml",
        ".txt",
        ".md",
        ".npy",
        ".npz",
        ".pt",
        ".pth",
        ".pkl",
        ".h5",
        ".h5ad",
        ".png",
        ".pdf",
        ".svg",
        ".gmt",
    }
)

VALID_RECOMMENDED_ROUTES = frozenset(
    {
        "DUAL_SOURCE_FEASIBLE",
        "EXTERNAL_DUAL_SOURCE_LEVEL1_UNREACHABLE_DOWNGRADE_TO_LEVEL2",
    }
)

VALID_PASCIENT_STATUSES = frozenset(
    {
        "UNAVAILABLE_AUTHOR_GATED",
        "AVAILABLE_PUBLIC_WEIGHTS",
    }
)

REQUIRED_VERIFIED_CEILING_KEYS = (
    "gse315534_n_pair_max",
    "gse225857_n_pair_max",
    "gse225857_n_quartet_max",
    "ext_e1_combined_n_pair_max",
    "ext_e1_combined_n_quartet_max",
    "ext_e1_min_one_sided_signflip_p",
    "ext_e1_min_holm_p_m3",
)


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file in streaming 1 MiB chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


_FileVersion = tuple[int, int, int, int, int]
_DigestCache = dict[Path, tuple[_FileVersion, str]]
_ReadAuthorizations = dict[tuple[str, Path], _FileVersion]


def _file_version(info: os.stat_result) -> _FileVersion:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _file_size_and_digest(path: Path, cache: _DigestCache) -> tuple[int, str]:
    info = path.stat()
    version = _file_version(info)
    entry = cache.get(path)
    if entry is None or entry[0] != version:
        entry = (version, sha256_file(path))
        cache[path] = entry
    return info.st_size, entry[1]


def _authorize_provenance_read(
    path: Path, stage: str, root: Path, authorizations: _ReadAuthorizations,
) -> None:
    try:
        version = _file_version(path.stat())
    except (FileNotFoundError, NotADirectoryError):
        version = None
    key = (stage, path)
    if version is not None and authorizations.get(key) == version:
        return
    validate_path_access(path, stage=stage, mode="r", repo_root=root, compute_sha256=False)
    if version is not None:
        authorizations[key] = version


def _rel_posix(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def validate_m0_extaudit_artifacts(repo_root: Path) -> Dict[str, Any]:
    """Strictly validate M0 external feasibility gate JSON, Markdown report, and PaSCient availability JSON.

    Prevents empty `{}` or schema-deficient files from passing M0 bootstrap or live Test 16.
    """
    root = repo_root.resolve()
    gate_path = root / "artifacts" / "m0" / "external_feasibility_gate.json"
    report_path = root / "artifacts" / "m0" / "external_feasibility_report.md"
    pascient_path = root / "artifacts" / "m0" / "pascient_availability.json"

    for req_p in (gate_path, report_path, pascient_path):
        if not req_p.is_file():
            raise FileNotFoundError(f"Missing mandatory M0 external audit artifact: {req_p}")

    # 1. Validate external_feasibility_gate.json
    try:
        gate = json.loads(gate_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Corrupt external_feasibility_gate.json: {exc}") from exc
    if not isinstance(gate, dict) or not gate:
        raise ValueError("external_feasibility_gate.json must be a non-empty JSON object.")

    gd = gate.get("gate_decision")
    if not isinstance(gd, dict):
        raise ValueError("external_feasibility_gate.json missing 'gate_decision' object.")

    route = gd.get("recommended_route")
    if route not in VALID_RECOMMENDED_ROUTES:
        raise ValueError(
            f"external_feasibility_gate.json invalid gate_decision.recommended_route={route!r}; "
            f"expected one of {sorted(VALID_RECOMMENDED_ROUTES)}."
        )
    if not isinstance(gd.get("level1_structurally_reachable"), bool):
        raise ValueError("external_feasibility_gate.json missing boolean gate_decision.level1_structurally_reachable.")
    if not isinstance(gd.get("rationale"), str) or not gd["rationale"].strip():
        raise ValueError("external_feasibility_gate.json missing non-empty gate_decision.rationale.")

    ceilings = gd.get("verified_ceilings")
    if not isinstance(ceilings, dict):
        raise ValueError("external_feasibility_gate.json missing gate_decision.verified_ceilings.")
    for k in REQUIRED_VERIFIED_CEILING_KEYS:
        val = ceilings.get(k)
        if not isinstance(val, (int, float)) or isinstance(val, bool):
            raise ValueError(f"external_feasibility_gate.json missing numeric verified_ceilings['{k}'].")

    # Arithmetic & logical consistency reconciliation across ceilings, reachability, and recommended_route
    n_pair_315 = ceilings["gse315534_n_pair_max"]
    n_pair_225 = ceilings["gse225857_n_pair_max"]
    n_pair_comb = ceilings["ext_e1_combined_n_pair_max"]
    n_q_315 = ceilings["gse315534_n_quartet_max"]
    n_q_225 = ceilings["gse225857_n_quartet_max"]
    n_q_comb = ceilings["ext_e1_combined_n_quartet_max"]
    p_min = float(ceilings["ext_e1_min_one_sided_signflip_p"])
    p_holm = float(ceilings["ext_e1_min_holm_p_m3"])

    if min(n_pair_315, n_pair_225, n_pair_comb, n_q_315, n_q_225, n_q_comb) < 0:
        raise ValueError("external_feasibility_gate.json contains negative ceiling counts.")
    if n_pair_comb != n_pair_315 + n_pair_225:
        raise ValueError(
            f"external_feasibility_gate.json pair ceiling mismatch: combined={n_pair_comb} != {n_pair_315} + {n_pair_225}."
        )
    if n_q_comb != n_q_315 + n_q_225:
        raise ValueError(
            f"external_feasibility_gate.json quartet ceiling mismatch: combined={n_q_comb} != {n_q_315} + {n_q_225}."
        )
    expected_p_min = (2.0 ** (-n_pair_comb)) if n_pair_comb > 0 else 1.0
    expected_p_holm = min(1.0, 3.0 * expected_p_min)
    if abs(p_min - expected_p_min) > 1e-12:
        raise ValueError(
            f"external_feasibility_gate.json ext_e1_min_one_sided_signflip_p={p_min} != expected {expected_p_min}."
        )
    if abs(p_holm - expected_p_holm) > 1e-12:
        raise ValueError(
            f"external_feasibility_gate.json ext_e1_min_holm_p_m3={p_holm} != expected {expected_p_holm}."
        )

    expected_reachable = bool(
        n_pair_315 >= 1 and n_pair_225 >= 1 and expected_p_holm < 0.05 and n_q_comb >= 3
    )
    if gd["level1_structurally_reachable"] is not expected_reachable:
        raise ValueError(
            f"external_feasibility_gate.json contradictory level1_structurally_reachable="
            f"{gd['level1_structurally_reachable']} vs computed {expected_reachable} from ceilings."
        )
    expected_route = (
        "DUAL_SOURCE_FEASIBLE"
        if expected_reachable
        else "EXTERNAL_DUAL_SOURCE_LEVEL1_UNREACHABLE_DOWNGRADE_TO_LEVEL2"
    )
    if route != expected_route:
        raise ValueError(
            f"external_feasibility_gate.json contradictory recommended_route={route!r} vs expected {expected_route!r}."
        )

    id_audit = gate.get("gse225857_identity_audit")
    if not isinstance(id_audit, dict):
        raise ValueError("external_feasibility_gate.json missing 'gse225857_identity_audit' object.")
    classifications = id_audit.get("code_classifications")
    if not isinstance(classifications, dict) or len(classifications) == 0:
        raise ValueError("external_feasibility_gate.json missing non-empty gse225857_identity_audit.code_classifications.")
    for code, entry in classifications.items():
        cls = entry.get("classification") if isinstance(entry, dict) else None
        if cls not in {"TRACEABLE_UNIQUE", "UNTRACEABLE_CODE_ONLY"}:
            raise ValueError(
                f"external_feasibility_gate.json invalid classification for '{code}': {cls!r}."
            )
    if not isinstance(id_audit.get("summary"), dict) or not id_audit["summary"]:
        raise ValueError("external_feasibility_gate.json missing non-empty gse225857_identity_audit.summary.")

    raw_feats = gate.get("gse225857_raw_per_library_features")
    if not isinstance(raw_feats, dict) or not raw_feats:
        raise ValueError("external_feasibility_gate.json missing required 'gse225857_raw_per_library_features' object.")
    if not isinstance(raw_feats.get("raw_per_library_feature_tables_public"), bool):
        raise ValueError(
            "external_feasibility_gate.json missing boolean gse225857_raw_per_library_features.raw_per_library_feature_tables_public."
        )
    if not isinstance(raw_feats.get("mandatory_m6_masking_policy"), str) or not raw_feats["mandatory_m6_masking_policy"].strip():
        raise ValueError(
            "external_feasibility_gate.json missing non-empty gse225857_raw_per_library_features.mandatory_m6_masking_policy."
        )

    surv_table = gate.get("binomial_quartet_survival_table")
    if not surv_table:
        raise ValueError("external_feasibility_gate.json missing non-empty binomial_quartet_survival_table.")

    # 2. Validate pascient_availability.json
    try:
        pasc = json.loads(pascient_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Corrupt pascient_availability.json: {exc}") from exc
    if not isinstance(pasc, dict) or not pasc:
        raise ValueError("pascient_availability.json must be a non-empty JSON object.")
    p_status = pasc.get("status")
    if p_status not in VALID_PASCIENT_STATUSES:
        raise ValueError(
            f"pascient_availability.json invalid status={p_status!r}; expected one of {sorted(VALID_PASCIENT_STATUSES)}."
        )
    if pasc.get("author_contact_performed") is not False:
        raise ValueError("pascient_availability.json must record author_contact_performed == False.")
    if not isinstance(pasc.get("public_weights_downloadable_without_author_contact"), bool):
        raise ValueError(
            "pascient_availability.json missing boolean public_weights_downloadable_without_author_contact."
        )

    # 3. Validate external_feasibility_report.md
    report_text = report_path.read_text(encoding="utf-8")
    if len(report_text.strip()) < 200:
        raise ValueError("external_feasibility_report.md is unexpectedly short or empty (<200 chars).")
    if route not in report_text:
        raise ValueError(
            f"external_feasibility_report.md does not cite gate_decision.recommended_route ('{route}')."
        )

    return {
        "recommended_route": route,
        "level1_structurally_reachable": gd["level1_structurally_reachable"],
        "ext_e1_combined_n_pair_max": ceilings["ext_e1_combined_n_pair_max"],
        "ext_e1_combined_n_quartet_max": ceilings["ext_e1_combined_n_quartet_max"],
        "pascient_status": p_status,
        "n_gse225857_codes_classified": len(classifications),
    }


@dataclass
class IntegrityIssue:
    code: str
    path: str
    detail: str


@dataclass
class IntegrityReport:
    ok: bool
    dag_path: str
    verified_nodes: int
    verified_inputs: int
    skipped_out_of_scope_nodes: int = 0
    issues: List[IntegrityIssue] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "ok": self.ok,
            "dag_path": self.dag_path,
            "verified_nodes": self.verified_nodes,
            "verified_inputs": self.verified_inputs,
            "skipped_out_of_scope_nodes": self.skipped_out_of_scope_nodes,
            "issues": [
                {"code": i.code, "path": i.path, "detail": i.detail}
                for i in self.issues
            ],
        }


class ProvenanceDAG:
    """Manage `provenance_dag.json` cryptographic lineage with firewall-guarded registration and atomic merge-saves."""

    def __init__(self, repo_root: Path, dag_path: Optional[Path] = None) -> None:
        self.repo_root = repo_root.resolve()
        self.dag_path = (dag_path or (self.repo_root / "artifacts" / "provenance_dag.json")).resolve()
        self.schema_version = "2.7.0"
        self.nodes: Dict[str, Dict[str, Any]] = {}
        self._dirty_keys: Set[str] = set()
        self._input_digests: _DigestCache = {}
        self._input_authorizations: _ReadAuthorizations = {}
        if self.dag_path.is_file():
            self.load()

    def load(self) -> None:
        with open(self.dag_path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        self.schema_version = payload.get("schema_version", "2.7.0")
        self.nodes = dict(payload.get("nodes", {}))

    def record_artifact(
        self,
        artifact_path: Path,
        *,
        stage: str,
        producer: str,
        inputs: Sequence[Path] = (),
        metadata: Optional[Dict[str, Any]] = None,
        allow_overwrite_digest: bool = True,
        staged_path: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """Validate stage firewall BEFORE hashing an artifact and its inputs, then register a node in the DAG."""
        if stage not in ALL_VALID_STAGES:
            raise FirewallViolationError(
                f"Unknown stage '{stage}' in ProvenanceDAG.record_artifact; refusing unvalidated registration."
            )

        rel_art = _rel_posix(artifact_path, self.repo_root)
        abs_art = (staged_path or artifact_path).resolve()
        if staged_path is not None:
            _rel_posix(abs_art, self.repo_root)
            validate_path_access(artifact_path, stage=stage, mode="w", repo_root=self.repo_root)
        # Enforce firewall BEFORE checking/reading bytes on disk
        validate_path_access(
            abs_art,
            stage=stage,
            mode="r",
            repo_root=self.repo_root,
            compute_sha256=False,
        )
        if not abs_art.is_file():
            raise FileNotFoundError(f"Cannot record non-existent artifact: {abs_art}")

        # Validate ALL inputs against the stage firewall BEFORE reading/hashing ANY input bytes!
        resolved_inputs: list[Path] = []
        for inp in inputs:
            abs_inp = inp.resolve()
            _rel_posix(abs_inp, self.repo_root)
            _authorize_provenance_read(abs_inp, stage, self.repo_root, self._input_authorizations)
            if not abs_inp.is_file():
                raise FileNotFoundError(f"Cannot record non-existent input: {abs_inp}")
            resolved_inputs.append(abs_inp)

        new_sha = sha256_file(abs_art)

        if not allow_overwrite_digest and rel_art in self.nodes:
            existing_sha = self.nodes[rel_art].get("sha256")
            if existing_sha and existing_sha != new_sha:
                raise RuntimeError(
                    f"Frozen artifact SHA-256 drift detected on '{rel_art}': "
                    f"locked={existing_sha}, disk={new_sha}. Refusing silent relock."
                )

        input_entries: list[dict[str, Any]] = []
        for abs_inp in resolved_inputs:
            rel_inp = _rel_posix(abs_inp, self.repo_root)
            if rel_inp == rel_art:
                raise ValueError(f"Self-referential provenance cycle on {rel_art}")
            size, digest = _file_size_and_digest(abs_inp, self._input_digests)
            input_entries.append(
                {
                    "path": rel_inp,
                    "sha256": digest,
                    "size_bytes": size,
                }
            )

        node = {
            "path": rel_art,
            "sha256": new_sha,
            "size_bytes": abs_art.stat().st_size,
            "stage": stage,
            "producer": producer,
            "inputs": input_entries,
            "recorded_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "metadata": metadata or {},
        }
        self.nodes[rel_art] = node
        self._dirty_keys.add(rel_art)
        return node

    def save(self) -> Path:
        """Atomically save provenance_dag.json under exclusive flock; clear dirty keys ONLY after os.replace succeeds."""
        self.dag_path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.dag_path.parent / f".{self.dag_path.name}.lock"

        with open(lock_path, "a+", encoding="utf-8") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                merged_nodes: Dict[str, Dict[str, Any]] = {}
                if self.dag_path.is_file():
                    with open(self.dag_path, "r", encoding="utf-8") as existing_fh:
                        existing_payload = json.load(existing_fh)
                    merged_nodes.update(existing_payload.get("nodes", {}))

                for key, node in self.nodes.items():
                    if key not in merged_nodes or key in self._dirty_keys:
                        merged_nodes[key] = node

                sorted_nodes = dict(sorted(merged_nodes.items()))
                payload = {
                    "schema_version": self.schema_version,
                    "updated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                    "node_count": len(sorted_nodes),
                    "nodes": sorted_nodes,
                }
                fd, tmp_name = tempfile.mkstemp(
                    dir=str(self.dag_path.parent),
                    prefix=f".{self.dag_path.name}.",
                    suffix=".tmp",
                )
                try:
                    with os.fdopen(fd, "w", encoding="utf-8") as tmp_fh:
                        json.dump(payload, tmp_fh, indent=2, sort_keys=True)
                        tmp_fh.write("\n")
                        tmp_fh.flush()
                        os.fsync(tmp_fh.fileno())
                    os.replace(tmp_name, self.dag_path)
                except Exception:
                    if os.path.exists(tmp_name):
                        os.unlink(tmp_name)
                    raise

                # Commit in-memory state & clear dirty keys ONLY after atomic os.replace() succeeds
                self.nodes = sorted_nodes
                self._dirty_keys.clear()
                self._input_authorizations.clear()
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

        return self.dag_path


def _check_dag_acyclicity(nodes: Dict[str, Dict[str, Any]]) -> List[IntegrityIssue]:
    issues: list[IntegrityIssue] = []
    visiting: Set[str] = set()
    visited: Set[str] = set()

    def _dfs(node_key: str) -> None:
        if node_key in visiting:
            issues.append(
                IntegrityIssue(
                    code="DAG_CYCLE",
                    path=node_key,
                    detail=f"Cycle detected in provenance DAG at '{node_key}'.",
                )
            )
            return
        if node_key in visited or node_key not in nodes:
            return
        visiting.add(node_key)
        for inp in nodes[node_key].get("inputs", []):
            inp_path = inp.get("path", "")
            if inp_path in nodes:
                _dfs(inp_path)
        visiting.remove(node_key)
        visited.add(node_key)

    for key in sorted(nodes.keys()):
        _dfs(key)
    return issues


def verify_v2_integrity(
    repo_root: Path,
    *,
    dag_path: Optional[Path] = None,
    scan_dirs: Optional[Sequence[Path]] = None,
    allowed_stages: Optional[Iterable[str]] = None,
    firewall_stage: Optional[str] = None,
    ignored_subdirs: Iterable[str] = DEFAULT_IGNORED_ARTIFACT_SUBDIRS,
    tracked_extensions: Iterable[str] = DEFAULT_ARTIFACT_EXTENSIONS,
    allowed_untracked_rel_paths: Optional[Iterable[str]] = None,
) -> IntegrityReport:
    """Verify repository provenance DAG with optional stage-scoping and firewall protection on disk reads."""
    root = repo_root.resolve()
    dag_file = (dag_path or (root / "artifacts" / "provenance_dag.json")).resolve()
    issues: list[IntegrityIssue] = []

    if not dag_file.is_file():
        issues.append(
            IntegrityIssue(
                code="MISSING_PROVENANCE_DAG",
                path=str(dag_file),
                detail="provenance_dag.json does not exist.",
            )
        )
        return IntegrityReport(
            ok=False,
            dag_path=str(dag_file),
            verified_nodes=0,
            verified_inputs=0,
            issues=issues,
        )

    try:
        with open(dag_file, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
    except Exception as exc:
        issues.append(
            IntegrityIssue(
                code="CORRUPT_PROVENANCE_DAG",
                path=str(dag_file),
                detail=f"Failed to parse JSON: {exc}",
            )
        )
        return IntegrityReport(
            ok=False,
            dag_path=str(dag_file),
            verified_nodes=0,
            verified_inputs=0,
            issues=issues,
        )

    nodes: Dict[str, Dict[str, Any]] = payload.get("nodes", {})
    if not isinstance(nodes, dict):
        issues.append(
            IntegrityIssue(
                code="MALFORMED_PROVENANCE_DAG",
                path=str(dag_file),
                detail="'nodes' must be a JSON object.",
            )
        )
        return IntegrityReport(
            ok=False,
            dag_path=str(dag_file),
            verified_nodes=0,
            verified_inputs=0,
            issues=issues,
        )

    issues.extend(_check_dag_acyclicity(nodes))

    stage_filter = set(allowed_stages) if allowed_stages is not None else None
    verified_nodes = 0
    verified_inputs = 0
    skipped_nodes = 0
    digests: _DigestCache = {}
    authorizations: _ReadAuthorizations = {}

    def _guard_read(abs_target: Path, rel_label: str) -> bool:
        if firewall_stage is None:
            return True
        try:
            _authorize_provenance_read(abs_target, firewall_stage, root, authorizations)
            return True
        except FirewallViolationError as exc:
            issues.append(
                IntegrityIssue(
                    code="FIREWALL_VIOLATION",
                    path=rel_label,
                    detail=str(exc),
                )
            )
            return False

    for rel_key, node in sorted(nodes.items()):
        if stage_filter is not None and node.get("stage") not in stage_filter:
            skipped_nodes += 1
            continue

        abs_path = (root / rel_key).resolve()
        if not _guard_read(abs_path, rel_key):
            continue

        if not abs_path.is_file():
            issues.append(
                IntegrityIssue(
                    code="MISSING_ARTIFACT",
                    path=rel_key,
                    detail="Registered artifact is missing on disk.",
                )
            )
            continue

        actual_size, actual_sha = _file_size_and_digest(abs_path, digests)
        expected_size = node.get("size_bytes")
        expected_sha = node.get("sha256")

        if expected_sha != actual_sha:
            issues.append(
                IntegrityIssue(
                    code="SHA256_MISMATCH",
                    path=rel_key,
                    detail=f"Tampering/drift detected: expected sha256={expected_sha}, actual={actual_sha}.",
                )
            )
            continue

        if expected_size is not None and int(expected_size) != actual_size:
            issues.append(
                IntegrityIssue(
                    code="SIZE_MISMATCH",
                    path=rel_key,
                    detail=f"Expected size_bytes={expected_size}, actual={actual_size}.",
                )
            )
            continue

        verified_nodes += 1

        for inp in node.get("inputs", []):
            inp_rel = inp.get("path", "")
            inp_sha_recorded = inp.get("sha256")
            inp_abs = (root / inp_rel).resolve()
            if not inp_abs.is_relative_to(root):
                issues.append(IntegrityIssue(
                    code="INPUT_OUTSIDE_REPO",
                    path=inp_rel,
                    detail=f"Input required by '{rel_key}' resolves outside the repository.",
                ))
                continue
            if not _guard_read(inp_abs, inp_rel):
                continue
            if not inp_abs.is_file():
                issues.append(
                    IntegrityIssue(
                        code="MISSING_INPUT",
                        path=inp_rel,
                        detail=f"Input required by '{rel_key}' is missing on disk.",
                    )
                )
                continue
            _, inp_sha_actual = _file_size_and_digest(inp_abs, digests)
            if inp_sha_recorded != inp_sha_actual:
                issues.append(
                    IntegrityIssue(
                        code="INPUT_SHA256_MISMATCH",
                        path=inp_rel,
                        detail=f"Input for '{rel_key}' modified: expected={inp_sha_recorded}, actual={inp_sha_actual}.",
                    )
                )
                continue
            if inp_rel in nodes and nodes[inp_rel].get("sha256") != inp_sha_recorded:
                issues.append(
                    IntegrityIssue(
                        code="DAG_EDGE_HASH_DRIFT",
                        path=inp_rel,
                        detail=f"DAG node hash for '{inp_rel}' disagrees with input hash recorded on '{rel_key}'.",
                    )
                )
                continue
            verified_inputs += 1

    ignored_set = set(ignored_subdirs)
    ext_set = {e.lower() for e in tracked_extensions}
    allowed_set: Set[str] = set(allowed_untracked_rel_paths or ())
    try:
        allowed_set.add(_rel_posix(dag_file, root))
    except ValueError:
        pass

    roots_to_scan = list(scan_dirs) if scan_dirs is not None else [root / "artifacts"]
    registered_keys = set(nodes.keys())

    for sdir in roots_to_scan:
        abs_sdir = sdir.resolve()
        if not abs_sdir.exists():
            continue
        for fpath in sorted(abs_sdir.rglob("*")):
            if not fpath.is_file():
                continue
            if fpath.name.startswith("."):
                continue
            rel_parts = fpath.relative_to(abs_sdir).parts
            if any(part in ignored_set for part in rel_parts):
                continue
            if fpath.suffix.lower() not in ext_set and "".join(fpath.suffixes[-2:]).lower() not in ext_set:
                continue
            try:
                rel_p = _rel_posix(fpath, root)
            except ValueError:
                rel_p = fpath.as_posix()
            if rel_p in allowed_set or rel_p in registered_keys:
                continue
            issues.append(
                IntegrityIssue(
                    code="ORPHAN_ARTIFACT",
                    path=rel_p,
                    detail="Untracked artifact file found outside provenance_dag.json (orphan file blocked).",
                )
            )

    return IntegrityReport(
        ok=len(issues) == 0,
        dag_path=str(dag_file),
        verified_nodes=verified_nodes,
        verified_inputs=verified_inputs,
        skipped_out_of_scope_nodes=skipped_nodes,
        issues=issues,
    )

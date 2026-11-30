"""M8 Full-Repository Cryptographic Provenance, Report Key-Binding & 16-Test Integrity Closure Wrapper.

Implements V2.7 Part 06 §1 & §2.4:
1. Full repository provenance DAG SHA-256 recomputation & ZERO-orphan check across `configs/` and
   `artifacts/` (`m0..m8`) via `crlm_v2.infra.provenance.verify_v2_integrity`, PLUS complete mandatory
   M7 (all 14 deliverables) & M8 (including `m8_stage_verification_16tests.json` and
   `m8_integrity_closure_report.json`) deliverable inventory + DAG-node verification (`P1-4`).
2. Strict cryptographic `FREEZE_LOCK.json` verification (`validate_freeze_lock`) + optional M0
   external audit schema check (`validate_m0_extaudit_artifacts`).
3. Programmatic M8 report key-value & semantic-slot verification (`verify_report_key_value_bindings`, `P1-5`):
   - Recomputes SHA-256 of EVERY source artifact cited in `final_metrics_key_value_ledger.json`.
   - Re-extracts EVERY scalar/string value via `source_locator` and asserts exact match to the ledger.
   - Verifies EVERY inline `` `{value}`<!-- @kv:{key} --> `` token in `CRLM_V2_FINAL_REPORT.md`,
     enforces exact per-key narrative/total occurrence counts, verifies exact contextual bullet-header ->
     key-slot grammar (blocking swapped `@kv:` bindings even when both values exist in the ledger!),
     and scans narrative bullets WITHOUT stripping arbitrary backticked spans so backticks NEVER hide
     unbound numeric claims!
4. Complete 16-test `M7_M8` acceptance verification (`Tests 1..16`, `required_test_files` verified
   against `configs/stage_test_dag.yaml`, and full dependency SHA-256 map including `tests/conftest.py`,
   all `tests/**/*.py`, `pyproject.toml`, `configs/*`, `src/crlm_v2`, and `scripts`, `P1-3`).
5. Static AST determinism & anti-leakage hygiene check (`src/crlm_v2` and `scripts`).
- ZERO eager module-level file reads; ZERO bare `open()`; ZERO `.read_text()`/`.write_text()`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import yaml

from crlm_v2.infra.determinism import scan_source_tree_for_determinism_violations
from crlm_v2.infra.firewall import (
    FirewallViolationError,
    guarded_open,
    scan_codebase_for_leakage_violations,
    validate_freeze_lock,
)
from crlm_v2.infra.provenance import (
    IntegrityReport,
    validate_m0_extaudit_artifacts,
    verify_v2_integrity as verify_provenance_dag_integrity,
)
from crlm_v2.infra.stage_verifier import verify_stage
from crlm_v2.reporting.build_tables_and_figures import (
    BULLET_HEADER_REGEX,
    EXPECTED_M7_REL_DELIVERABLES,
    EXPECTED_M8_BUILDER_REL_DELIVERABLES,
    EXPECTED_M8_REL_DELIVERABLES,
    KV_BINDING_REGEX,
    MASTER_SPECIFICATION_REL,
    REPORT_REGISTRY_HEADER,
    _collect_report_inputs,
    _render_report,
)


M7_M8_REQUIRED_TEST_IDS: List[int] = list(range(1, 17))
REPORT_ASSET_REF_REGEX = re.compile(r"`((?:tables|figures)/[A-Za-z0-9_.\-]+\.(?:csv|png))`")
UNBOUND_NUMBER_REGEX = re.compile(
    r"(?<![A-Za-z0-9_.\-/])[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?(?![A-Za-z0-9_.\-/])",
    re.IGNORECASE,
)

# Narrow fixed identifier allowlist ONLY for canonical cohort/file/stage names containing digits (`P1-5`:
# arbitrary backtick spans are NOT stripped, so backticked numbers like `` `Delta_Prop == 7` `` are caught!)
ALLOWED_FIXED_IDENTIFIER_TOKEN_REGEX = re.compile(
    r"(?:"
    r"datasets_v2\.yaml"
    r"|table_0[1-5](?:_[A-Za-z0-9_]+\.csv)?"
    r"|fig_0[1-2](?:_[A-Za-z0-9_]+\.png)?"
    r"|GSE\d+"
    r"|GSM\d+"
    r"|E-MTAB-\d+"
    r"|M131[TN]?"
    r"|M242T"
    r"|M397T"
    r"|PCA-32"
    r"|scGPT-512"
    r"|M[0-8](?:_M[0-8])?"
    r"|V2\.7"
    r"|Tier-[012]"
    r"|Level-[1234][a-z]?"
    r"|Ext-E[123][a-z]?"
    r"|C[123]"
    r"|F[12]"
    r")"
)

EXACT_BULLET_KEY_GRAMMAR: Mapping[str, Tuple[Tuple[str, ...], ...]] = {
    "Configured Cohorts (`datasets_v2.yaml`)": (("config.n_cohorts",),),
    "M5 Freeze Lock Stage": (("m5.freeze_lock_stage",),),
    "M5 Frozen Artifact Digests Locked": (("m5.n_frozen_artifacts",),),
    "M5 Nominated Candidate Family Size (`M_cand`)": (("m5.m_cand",),),
    "M5 Frozen L-R Family Size (`|F_LR|`)": (("m5.n_frozen_lr_axes",),),
    "M0 External Feasibility Route": (("m0.recommended_route",),),
    "M0 Level-1 Structurally Reachable": (("m0.level1_structurally_reachable",),),
    "M0 Ext-E1 Combined Max Tumor Pairs": (("m0.ext_e1_combined_n_pair_max",),),
    "M0 Ext-E1 Combined Max Quartets": (("m0.ext_e1_combined_n_quartet_max",),),
    "PaSCient Public Weight Availability": (("m0.pascient_status",),),
    "M1 Development Donors / Libraries": (("m1.n_dev_donors", "m1.n_dev_libraries"),),
    "M1 Development Clinical Tumor Pairs / Quartets": (("m1.n_dev_tumor_pairs", "m1.n_dev_quartets_clinical"),),
    "Development Four-Tissue Sampling & Historical Reference Concentration (`GSE164522` vs `ALL_DEV`)": (
        ("config.gse164522_sampling_quartet_donors", "config.all_dev_sampling_quartet_donors"),
        (
            "config.gse164522_sampling_quartet_donors",
            "config.all_dev_sampling_quartet_donors",
            "config.gse164522_legacy_author_myeloid_quartets",
            "config.all_dev_legacy_author_myeloid_quartets",
        ),
    ),
    "Development Quartet Source Concentration Disclosure (`GSE164522` vs `GSE245552`)": (
        ("config.gse164522_n_quartet_donors", "config.gse245552_n_quartet_donors"),
    ),
    "M2 Current Frozen Kleene Gate Quartet Eligibility (`GSE164522_ONLY` vs `ALL_DEV`)": (
        (
            "m2.tnk.gse164522_n_quartet",
            "m2.tnk.all_dev_n_quartet",
            "m2.tnk.all_dev_n_pair",
            "m2.myeloid.gse164522_n_quartet",
            "m2.myeloid.all_dev_n_quartet",
            "m2.myeloid.all_dev_n_pair",
            "m2.b_plasma.gse164522_n_quartet",
            "m2.b_plasma.all_dev_n_quartet",
            "m2.b_plasma.all_dev_n_pair",
        ),
    ),
    "M3 Reference Housekeeping Panel Status": (
        ("m3.hk_panel_status",),
        ("m3.hk_panel_status", "m3.n_hk200_genes"),
    ),
    "M4 Tier-1 Outer-Fold Predictions": (("m4.tier1_n_outer_predictions",),),
    "M4 Tier-2 Combined Baseline Predictions": (("m4.tier2_n_combined_predictions",),),
    "M6 External Adjudications Completed": (("m6.n_adjudications",),),
    "M6 External Prediction Rows": (("m6.n_external_prediction_rows",),),
    "M6 Spatial Cohort `GSE335552` Strictly Excluded": (("m6.gse335552_strictly_excluded",),),
    "M6 Branched Waterfall Rows (`table_03`)": (("m6.waterfall_n_rows",),),
    "M6 Eight-Dimension Metric Rows": (("m6.eight_dim_n_rows",),),
    "M6 Method Comparisons (`C1/C3`)": (("m6.n_c1_c3_comparisons",),),
    "M6 Normal Specificity Comparisons (`C2`)": (("m6.n_c2_comparisons",),),
    "M6 External Fine-Subpopulation State/Composition Decomposition Rows (`table_03`)": (("m6.subpop_decomp_n_rows",),),
    "M7 Execution Stage Tag": (("m7.stage",),),
    "M7 Pathway Explicit `G_gate` Background Size": (("m7.pathway.explicit_background_size",),),
    "M7 Pathway Evidence Layer": (("m7.pathway.evidence_layer",),),
    "M7 ORA Significant (FDR < @m7.pathway.fdr_threshold)": (("m7.pathway.fdr_threshold", "m7.pathway.n_ora_significant_fdr05"),),
    "M7 ORA Significant (`FDR` threshold)": (("m7.pathway.n_ora_significant_fdr05",),),
    "M7 Pre-Ranked GSEA Significant (FDR < @m7.pathway.fdr_threshold)": (("m7.pathway.fdr_threshold", "m7.pathway.n_gsea_significant_fdr05"),),
    "M7 Pre-Ranked GSEA Significant (`FDR` threshold)": (("m7.pathway.n_gsea_significant_fdr05",),),
    "M7 Frozen-Family LIANA+ Status": (("m7.liana.status",),),
    "M7 LIANA+ Frozen Axes / Estimable / Significant (FDR < @m7.liana.fdr_threshold)": (
        ("m7.liana.fdr_threshold", "m7.liana.n_frozen_axes", "m7.liana.n_estimable_axes", "m7.liana.n_significant_fdr05"),
    ),
    "M7 LIANA+ Frozen Axes / Estimable / Significant (`FDR` threshold)": (
        ("m7.liana.n_frozen_axes", "m7.liana.n_estimable_axes", "m7.liana.n_significant_fdr05"),
    ),
    "M7 LIANA+ Single-Library Fallback Prohibited in Main": (("m7.liana.single_lib_fallback_prohibited",),),
    "M7 `GSE335552` Xenium Slides Loaded": (("m7.spatial.n_slides_loaded",),),
    "M7 Disjoint Tile-Swap Slide-Axis Tests Executed": (("m7.spatial.n_disjoint_slide_axis_tests",),),
    "M7 Disjoint Unique Axes Tested": (("m7.spatial.n_disjoint_unique_axes_tested",),),
    "M7 Homotypic/Nested Descriptive Ring Rows (No Permutation)": (("m7.spatial.n_homotypic_ring_rows",),),
    "M7 Occupancy Mask Designation": (("m7.spatial.proxy_mask_name",),),
    "M7 Hepatocyte Parenchyma Marker Audit (`ALB/ASGR1/TTR`)": (
        ("m7.spatial.hepatocyte_roi_status", "m7.spatial.n_hepatocyte_markers_measured"),
    ),
    "M7 Adjacent Normal Liver (`M131N`) `EPCAM+` Cholangiocyte Disclosure": (
        ("m7.spatial.m131n_epcam_disclosure_flag", "m7.spatial.m131n_epcam_disclosure_note"),
    ),
    "M7 Falsifiable Wet-Lab Protocols Status": (("m7.wetlab.status",),),
    "M7 Wet-Lab Protocols Generated": (("m7.wetlab.n_protocols_generated",),),
}

CANDIDATE_BULLET_HEADER_RE = re.compile(r"^Candidate `([^`]+)` Summary & Boundary Note$")


def _validate_bullet_semantic_keys(header_clean: str, line_keys: Sequence[str]) -> Optional[str]:
    """Verify that `header_clean` binds ONLY its semantically designated key sequence (`P1-5`)."""
    kt = tuple(line_keys)
    if header_clean in EXACT_BULLET_KEY_GRAMMAR:
        allowed_seqs = EXACT_BULLET_KEY_GRAMMAR[header_clean]
        if kt not in allowed_seqs:
            return f"Bullet '{header_clean}' bound keys {list(kt)} != expected {list(allowed_seqs[0])}."
        return None

    if header_clean == "M3 Consensus Program Discovery":
        allowed_m3 = (
            "m3.n_stable_programs_total",
            "m3.n_stable_programs",
            "m3.stable.tnk",
            "m3.stable.myeloid",
            "m3.stable.b_plasma",
            "m3.n_bound_programs_total",
            "m3.n_bound_programs",
            "m3.bound.tnk",
            "m3.bound.myeloid",
            "m3.bound.b_plasma",
        )
        idx_pos = []
        for k in kt:
            if k not in allowed_m3:
                return f"Bullet '{header_clean}' contains foreign key '{k}'."
            idx_pos.append(allowed_m3.index(k))
        if not kt or idx_pos != sorted(idx_pos) or len(set(kt)) != len(kt):
            return f"Bullet '{header_clean}' has invalid/out-of-order M3 keys {list(kt)}."
        return None

    m_cand = CANDIDATE_BULLET_HEADER_RE.match(header_clean)
    if m_cand:
        cid = m_cand.group(1)
        ordered_cand = (
            f"m5.cand_{cid}.subpop_enum",
            f"m6.cand_{cid}.evidence_level",
            f"m6.cand_{cid}.f1_holm_p",
            f"m6.cand_{cid}.subpop_decomp_rows",
            f"m5.cand_{cid}.scientific_boundary_note",
        )
        if len(kt) < 2 or kt[0] != ordered_cand[0] or kt[-1] != ordered_cand[-1]:
            return (
                f"Candidate bullet for '{cid}' must start with '{ordered_cand[0]}' and end with "
                f"'{ordered_cand[-1]}', got {list(kt)}."
            )
        idx_pos = []
        for k in kt:
            if k not in ordered_cand:
                return f"Candidate bullet for '{cid}' contains foreign key '{k}'."
            idx_pos.append(ordered_cand.index(k))
        if idx_pos != sorted(idx_pos) or len(set(kt)) != len(kt):
            return f"Candidate bullet for '{cid}' has out-of-order keys {list(kt)}."
        return None

    return f"Unrecognized narrative report bullet header '{header_clean}'."


def _sha256_guarded(path: Path, *, stage: str, repo_root: Path) -> str:
    h = hashlib.sha256()
    with guarded_open(path, "rb", stage=stage, repo_root=repo_root, compute_sha256=False) as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _values_equal(a: Any, b: Any, *, float_tol: float = 1e-9) -> bool:
    if a is None and b is None:
        return True
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and (a is b)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        fa, fb = float(a), float(b)
        if math.isnan(fa) and math.isnan(fb):
            return True
        if math.isinf(fa) or math.isinf(fb):
            return fa == fb
        return abs(fa - fb) <= float(float_tol) * max(1.0, abs(fa), abs(fb))
    return str(a) == str(b)


def collect_m7_m8_tested_code_and_test_files(
    repo_root: Path,
    *,
    stage: str = "M7_M8",
) -> Tuple[List[str], Dict[str, str], List[Path]]:
    """Collect canonical `M7_M8` `required_test_files` and full dependency SHA-256 map (`P1-3`).

    Includes `pyproject.toml` / `pytest.ini` / `setup.cfg`, top-level `configs/*` files,
    ALL `tests/**/*.py` (including `tests/conftest.py` and shared fixtures!), `src/crlm_v2/**/*.py`,
    and `scripts/**/*.py` so mutating `tests/conftest.py` or pytest config invalidates cached verdicts!
    """
    root = repo_root.resolve()
    dag_cfg_p = (root / "configs" / "stage_test_dag.yaml").resolve()
    req_test_files: List[str] = []
    tracked_paths: List[Path] = []

    for root_cfg_name in ("pyproject.toml", "pytest.ini", "setup.cfg", "tox.ini"):
        rc_p = (root / root_cfg_name).resolve()
        if rc_p.is_file() and rc_p.is_relative_to(root):
            tracked_paths.append(rc_p)

    cfg_dir = (root / "configs").resolve()
    if cfg_dir.is_dir():
        for cf in sorted(cfg_dir.iterdir()):
            if cf.is_file() and not cf.name.startswith(".") and cf.suffix.lower() in {".yaml", ".yml", ".json", ".txt"}:
                tracked_paths.append(cf.resolve())

    if dag_cfg_p.is_file():
        with guarded_open(dag_cfg_p, "rb", stage=stage, repo_root=root, compute_sha256=True) as fh:
            dag_cfg = yaml.safe_load(fh.read().decode("utf-8")) or {}
        tracked_paths.append(dag_cfg_p)
        tests_map = dag_cfg.get("tests", {})
        req_ids = dag_cfg.get("stages", {}).get("M7_M8", {}).get("required_tests", M7_M8_REQUIRED_TEST_IDS)
        for tid in sorted(int(x) for x in req_ids):
            entry = tests_map.get(tid) or tests_map.get(str(tid)) or {}
            rel_t = str(entry.get("path", "")).strip()
            if rel_t:
                req_test_files.append(rel_t)
                tp = (root / rel_t).resolve()
                if tp.is_file() and tp.is_relative_to(root):
                    tracked_paths.append(tp)

    for code_dir in (root / "tests", root / "src" / "crlm_v2", root / "scripts"):
        if code_dir.is_dir():
            for py_f in sorted(code_dir.rglob("*.py")):
                if py_f.is_file() and "__pycache__" not in py_f.parts and ".pytest_cache" not in py_f.parts:
                    tracked_paths.append(py_f.resolve())

    tracked_paths.extend((root / "configs" / "ontologies").glob("*.gmt"))
    tracked_paths.append(root / MASTER_SPECIFICATION_REL)
    tracked_paths.append(root / "src" / "crlm_v2" / "qc" / "gse245552_shared_nuclear_genes.txt")

    uniq_paths = sorted({p.resolve() for p in tracked_paths if p.is_file() and p.is_relative_to(root)})
    sha_map = {
        p.relative_to(root).as_posix(): _sha256_guarded(p, stage=stage, repo_root=root)
        for p in uniq_paths
    }
    return sorted(set(req_test_files)), sha_map, uniq_paths


@dataclass
class ReportBindingVerificationResult:
    """Result of verifying `final_metrics_key_value_ledger.json` <-> `CRLM_V2_FINAL_REPORT.md` <-> sources."""

    ok: bool
    n_ledger_keys: int
    n_markdown_bindings_verified: int
    issues: List[Dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": bool(self.ok),
            "n_ledger_keys": int(self.n_ledger_keys),
            "n_markdown_bindings_verified": int(self.n_markdown_bindings_verified),
            "issues": list(self.issues),
        }


def verify_report_key_value_bindings(
    repo_root: Path,
    *,
    ledger_path: Optional[Path] = None,
    report_md_path: Optional[Path] = None,
    stage: str = "M7_M8",
    m5_dir: Optional[Path] = None,
    m6_dir: Optional[Path] = None,
    m7_dir: Optional[Path] = None,
) -> ReportBindingVerificationResult:
    """Verify 100% programmatic key-value & semantic-slot binding between M8 report, ledger JSON, and sources."""
    root = repo_root.resolve()
    lp = (ledger_path or (root / "artifacts" / "m8" / "final_metrics_key_value_ledger.json")).resolve()
    mp = (report_md_path or (root / "artifacts" / "m8" / "CRLM_V2_FINAL_REPORT.md")).resolve()
    issues: List[Dict[str, str]] = []

    if not lp.is_file():
        issues.append({"code": "MISSING_LEDGER", "path": str(lp), "detail": "M8 key-value ledger JSON missing."})
    if not mp.is_file():
        issues.append({"code": "MISSING_REPORT_MD", "path": str(mp), "detail": "M8 Markdown final report missing."})
    if issues:
        return ReportBindingVerificationResult(ok=False, n_ledger_keys=0, n_markdown_bindings_verified=0, issues=issues)

    with guarded_open(lp, "rb", stage=stage, repo_root=root, compute_sha256=True) as fh:
        ledger = json.loads(fh.read().decode("utf-8"))
    with guarded_open(mp, "rb", stage=stage, repo_root=root, compute_sha256=True) as fh:
        md_text = fh.read().decode("utf-8")

    entries = ledger.get("entries")
    if not isinstance(entries, Mapping) or len(entries) == 0:
        issues.append(
            {"code": "EMPTY_OR_MALFORMED_LEDGER", "path": str(lp), "detail": "Ledger missing non-empty 'entries' map."}
        )
        return ReportBindingVerificationResult(ok=False, n_ledger_keys=0, n_markdown_bindings_verified=0, issues=issues)

    try:
        canonical_m8 = root / "artifacts" / "m8"
        source_dirs = {}
        for name, supplied in (("m5", m5_dir), ("m6", m6_dir), ("m7", m7_dir)):
            default = (root / "artifacts" / name).resolve()
            chosen = (supplied or default).resolve()
            if not chosen.is_relative_to(root) or (mp.is_relative_to(canonical_m8) and chosen != default):
                raise ValueError(f"Invalid M8 source directory for {name}: {chosen}")
            source_dirs[f"{name}_dir"] = chosen
        expected_inputs = _collect_report_inputs(root, stage=stage, **source_dirs)
        expected_entries = expected_inputs.entries
        expected_report, _ = _render_report(expected_entries, expected_inputs.candidates)
    except (KeyError, ValueError, OSError, FirewallViolationError) as exc:
        issues.append({"code": "REPORT_SOURCE_CONTRACT_ERROR", "path": str(lp), "detail": str(exc)})
        return ReportBindingVerificationResult(False, len(entries), 0, issues)

    if md_text != expected_report:
        issues.append({
            "code": "REPORT_TEXT_DRIFT",
            "path": mp.name,
            "detail": "Markdown differs from the report rendered from the designated upstream sources.",
        })
    for key in sorted(expected_entries.keys() - entries.keys()):
        issues.append({"code": "MISSING_REPORT_SOURCE_KEY", "path": key, "detail": "Expected ledger field is absent."})

    verified_formatted: Dict[str, str] = {}

    for key, rec in sorted(entries.items()):
        if not isinstance(rec, Mapping):
            issues.append({"code": "MALFORMED_LEDGER_ENTRY", "path": key, "detail": "Ledger entry is not a mapping."})
            continue
        rel_src = str(rec.get("source_artifact", "")).strip()
        exp_sha = str(rec.get("source_sha256", "")).strip()
        locator = str(rec.get("source_locator", "")).strip()
        recorded_val = rec.get("value")
        recorded_fmt = str(rec.get("formatted", ""))

        expected = expected_entries.get(key)
        if expected is None or (rel_src, locator, rec.get("stage")) != (
            expected["source_artifact"], expected["source_locator"], expected["stage"]
        ):
            issues.append(
                {
                    "code": "REPORT_SOURCE_BINDING_MISMATCH",
                    "path": key,
                    "detail": f"Ledger field references unexpected source '{rel_src}' or locator '{locator}'.",
                }
            )
            continue

        actual_sha = expected["source_sha256"]
        if actual_sha != exp_sha:
            issues.append(
                {
                    "code": "SOURCE_SHA256_MISMATCH",
                    "path": rel_src,
                    "detail": f"Key '{key}' source SHA-256 mismatch: expected={exp_sha}, actual={actual_sha}.",
                }
            )
            continue

        actual_val = expected["value"]
        if not _values_equal(recorded_val, actual_val):
            issues.append(
                {
                    "code": "LEDGER_VALUE_DRIFT",
                    "path": key,
                    "detail": f"Ledger value={recorded_val!r} disagrees with live source value={actual_val!r}.",
                }
            )
            continue

        expected_fmt = expected["formatted"]
        if recorded_fmt != expected_fmt:
            issues.append(
                {
                    "code": "LEDGER_FORMAT_DRIFT",
                    "path": key,
                    "detail": f"Ledger formatted={recorded_fmt!r} != canonical {expected_fmt!r}.",
                }
            )
            continue

        verified_formatted[key] = expected_fmt

    if REPORT_REGISTRY_HEADER in md_text:
        narrative_text, _registry_text = md_text.split(REPORT_REGISTRY_HEADER, 1)
    else:
        narrative_text = md_text

    matches_all = KV_BINDING_REGEX.findall(md_text)
    matches_narrative = KV_BINDING_REGEX.findall(narrative_text)
    total_counts = Counter(md_key for _vis, md_key in matches_all)
    narrative_counts = Counter(md_key for _vis, md_key in matches_narrative)

    seen_keys: set[str] = set()
    n_verified_md = 0
    for visible_val, md_key in matches_all:
        seen_keys.add(md_key)
        if md_key not in entries:
            issues.append(
                {
                    "code": "UNKNOWN_REPORT_KV_KEY",
                    "path": md_key,
                    "detail": f"Report binds unknown key '{md_key}' not present in ledger JSON.",
                }
            )
            continue
        expected = expected_entries.get(md_key, {})
        exp_fmt = verified_formatted.get(md_key, str(expected.get("formatted", "")))
        if visible_val != exp_fmt:
            issues.append(
                {
                    "code": "REPORT_VALUE_TAMPERED",
                    "path": md_key,
                    "detail": (
                        f"Manual/post-hoc edit detected in CRLM_V2_FINAL_REPORT.md for '{md_key}': "
                        f"report shows {visible_val!r}, verified source ledger is {exp_fmt!r}."
                    ),
                }
            )
            continue
        n_verified_md += 1

    for mk, rec in sorted(entries.items()):
        if mk not in seen_keys:
            issues.append(
                {
                    "code": "LEDGER_KEY_UNBOUND_IN_REPORT",
                    "path": mk,
                    "detail": f"Ledger key '{mk}' has zero verifiable `<!-- @kv:{mk} -->` bindings in CRLM_V2_FINAL_REPORT.md.",
                }
            )
            continue
        if isinstance(rec, Mapping):
            exp_narr = rec.get("expected_narrative_occurrences")
            exp_tot = rec.get("expected_total_occurrences")
            if isinstance(exp_narr, int) and narrative_counts.get(mk, 0) != exp_narr:
                issues.append(
                    {
                        "code": "REPORT_MARKER_DELETED_OR_COUNT_MISMATCH",
                        "path": mk,
                        "detail": (
                            f"Key '{mk}' expected {exp_narr} narrative inline binding(s), "
                            f"found {narrative_counts.get(mk, 0)}."
                        ),
                    }
                )
            elif isinstance(exp_tot, int) and total_counts.get(mk, 0) != exp_tot:
                issues.append(
                    {
                        "code": "REPORT_MARKER_DELETED_OR_COUNT_MISMATCH",
                        "path": mk,
                        "detail": (
                            f"Key '{mk}' expected {exp_tot} total inline binding(s), "
                            f"found {total_counts.get(mk, 0)}."
                        ),
                    }
                )

    # P1-5: Verify candidate boundary note coverage, contextual bullet-slot placement (blocking swapped `@kv:` tags!),
    #       and scan narrative bullets WITHOUT stripping backticked spans so backticks never hide unbound numbers!
    cand_ids_in_ledger = sorted(
        {
            mk[len("m5.cand_") : -len(".subpop_enum")]
            for mk in entries.keys()
            if mk.startswith("m5.cand_") and mk.endswith(".subpop_enum")
        }
    )
    for cid in cand_ids_in_ledger:
        note_k = f"m5.cand_{cid}.scientific_boundary_note"
        if note_k not in entries or narrative_counts.get(note_k, 0) < 1:
            issues.append(
                {
                    "code": "MISSING_CANDIDATE_BOUNDARY_NOTE_BINDING",
                    "path": note_k,
                    "detail": f"Candidate '{cid}' scientific_boundary_note is not cryptographically bound in report narrative.",
                }
            )

    observed_slot_order: List[Dict[str, Any]] = []
    in_sec3_index = False
    for line_no, raw_line in enumerate(narrative_text.splitlines(), start=1):
        stripped = raw_line.strip()
        if stripped.startswith("## 3."):
            in_sec3_index = True
            continue
        if in_sec3_index or not stripped.startswith("- **"):
            continue

        m_bul = BULLET_HEADER_REGEX.match(stripped)
        if not m_bul:
            issues.append(
                {
                    "code": "MALFORMED_NARRATIVE_BULLET",
                    "path": f"{mp.name}:L{line_no}",
                    "detail": f"Malformed narrative bullet line: {stripped!r}",
                }
            )
            continue

        raw_hdr = m_bul.group(1)
        hdr_clean = KV_BINDING_REGEX.sub(lambda mo: f"@{mo.group(2)}", raw_hdr)
        line_keys = [mk for _vis, mk in KV_BINDING_REGEX.findall(stripped)]
        observed_slot_order.append({"bullet_header": hdr_clean, "keys": line_keys})

        grammar_err = _validate_bullet_semantic_keys(hdr_clean, line_keys)
        if grammar_err is not None:
            issues.append(
                {
                    "code": "REPORT_SEMANTIC_SLOT_SWAP",
                    "path": f"{mp.name}:L{line_no}",
                    "detail": grammar_err,
                }
            )

        # Remove ONLY verified `@kv:` tokens, known candidate ID header token, and narrow fixed stage/cohort IDs
        # (NEVER strip arbitrary backtick spans!)
        without_kv = KV_BINDING_REGEX.sub("", stripped)
        m_c_hdr = CANDIDATE_BULLET_HEADER_RE.match(hdr_clean)
        if m_c_hdr:
            cid_exact = m_c_hdr.group(1)
            without_kv = without_kv.replace(f"`{cid_exact}`", "", 1)
        without_fixed_ids = ALLOWED_FIXED_IDENTIFIER_TOKEN_REGEX.sub("", without_kv)
        stray_nums = UNBOUND_NUMBER_REGEX.findall(without_fixed_ids)
        if stray_nums:
            issues.append(
                {
                    "code": "UNBOUND_NUMERIC_LITERAL_IN_REPORT",
                    "path": f"{mp.name}:L{line_no}",
                    "detail": (
                        f"Unbound numeric literal(s) {stray_nums} detected in narrative report bullet "
                        f"(backticks do not exempt numbers; all values must use `@kv:` bindings): {stripped!r}"
                    ),
                }
            )

    expected_slot_order = ledger.get("narrative_bullet_slot_order")
    if isinstance(expected_slot_order, list) and observed_slot_order != expected_slot_order:
        issues.append(
            {
                "code": "REPORT_SEMANTIC_SLOT_SWAP",
                "path": mp.name,
                "detail": "Observed narrative bullet `@kv:` slot sequence disagrees with sealed ledger slot order.",
            }
        )

    return ReportBindingVerificationResult(
        ok=len(issues) == 0,
        n_ledger_keys=len(entries),
        n_markdown_bindings_verified=n_verified_md,
        issues=issues,
    )


def verify_expected_deliverable_inventory(
    repo_root: Path,
    *,
    report_md_path: Path,
    dag_path: Path,
    stage: str = "M7_M8",
    allowed_untracked_rel_paths: Optional[Iterable[str]] = None,
    require_closure_receipt: bool = True,
) -> List[Dict[str, str]]:
    """Verify every mandatory M8 & M7 deliverable + report-linked table/figure exists AND is in DAG (`P1-4`)."""
    root = repo_root.resolve()
    issues: List[Dict[str, str]] = []
    if not report_md_path.is_file() or not dag_path.is_file():
        return issues

    allowed_untracked = {str(p) for p in (allowed_untracked_rel_paths or ())}
    with guarded_open(dag_path, "rb", stage=stage, repo_root=root, compute_sha256=True) as fh:
        dag_obj = json.loads(fh.read().decode("utf-8"))
    dag_nodes = dag_obj.get("nodes", {}) if isinstance(dag_obj, Mapping) else {}

    m8_dir = report_md_path.resolve().parent
    m8_rel_list = (
        EXPECTED_M8_REL_DELIVERABLES
        if require_closure_receipt
        else (*EXPECTED_M8_BUILDER_REL_DELIVERABLES, "m8_stage_verification_16tests.json")
    )
    required_paths: set[Path] = {(m8_dir / rel).resolve() for rel in m8_rel_list}

    with guarded_open(report_md_path, "rb", stage=stage, repo_root=root, compute_sha256=True) as fh:
        md_text = fh.read().decode("utf-8")
    for rel_asset in REPORT_ASSET_REF_REGEX.findall(md_text):
        required_paths.add((m8_dir / rel_asset).resolve())

    # Discover M7 directory (canonical `artifacts/m7` AND any M7 source directory referenced in the ledger!)
    m7_dirs: set[Path] = set()
    canon_m7 = (root / "artifacts" / "m7").resolve()
    if canon_m7.is_dir():
        m7_dirs.add(canon_m7)
    ledger_p = (m8_dir / "final_metrics_key_value_ledger.json").resolve()
    if ledger_p.is_file():
        with guarded_open(ledger_p, "rb", stage=stage, repo_root=root, compute_sha256=False) as fh:
            led_obj = json.loads(fh.read().decode("utf-8"))
        for rec in (led_obj.get("entries", {}) or {}).values():
            if isinstance(rec, Mapping) and str(rec.get("stage", "")) == "M7_M8":
                s_rel = str(rec.get("source_artifact", "")).strip()
                if s_rel:
                    s_abs = (root / s_rel).resolve()
                    if s_abs.parent.is_dir() and s_abs.parent.is_relative_to(root):
                        m7_dirs.add(s_abs.parent)

    for m7_d in sorted(m7_dirs):
        for rel_m7 in EXPECTED_M7_REL_DELIVERABLES:
            required_paths.add((m7_d / rel_m7).resolve())

    for req_abs in sorted(required_paths):
        if not req_abs.is_relative_to(root):
            issues.append(
                {
                    "code": "DELIVERABLE_PATH_ESCAPE",
                    "path": str(req_abs),
                    "detail": "Expected deliverable resolves outside repo_root.",
                }
            )
            continue
        rel_str = req_abs.relative_to(root).as_posix()
        if not req_abs.is_file():
            issues.append(
                {
                    "code": "MISSING_EXPECTED_DELIVERABLE",
                    "path": rel_str,
                    "detail": f"Expected stage deliverable or report-linked asset '{rel_str}' is missing on disk.",
                }
            )
            continue
        if rel_str not in dag_nodes and rel_str not in allowed_untracked:
            issues.append(
                {
                    "code": "UNREGISTERED_DELIVERABLE_IN_DAG",
                    "path": rel_str,
                    "detail": f"Expected stage deliverable '{rel_str}' is missing from provenance_dag.json.",
                }
            )
    return issues


def verify_m7_m8_16test_report_dict(
    report: Mapping[str, Any],
    *,
    repo_root: Optional[Path] = None,
    stage: str = "M7_M8",
    require_code_sha_binding: Optional[bool] = None,
) -> List[Dict[str, str]]:
    """Validate that `verify-stage --target M7_M8` ran all 16 canonical tests and matches the FULL dependency set (`P1-3`)."""
    issues: List[Dict[str, str]] = []
    total_tests = report.get("total_tests")
    passed_tests = report.get("passed_tests")
    req_ids = report.get("required_test_ids", [])
    req_files = report.get("required_test_files")

    expected_files: Optional[List[str]] = None
    live_sha_map: Dict[str, str] = {}
    if repo_root is not None:
        root = repo_root.resolve()
        dag_cfg_p = (root / "configs" / "stage_test_dag.yaml").resolve()
        if dag_cfg_p.is_file():
            expected_files, live_sha_map, _ = collect_m7_m8_tested_code_and_test_files(root, stage=stage)

    eff_require_sha = (
        bool(require_code_sha_binding)
        if require_code_sha_binding is not None
        else bool(repo_root is not None and len(live_sha_map) > 0)
    )

    files_ok = isinstance(req_files, list) and len(req_files) >= len(M7_M8_REQUIRED_TEST_IDS)
    if files_ok and expected_files:
        norm_rep_files = sorted(str(Path(f).as_posix()) for f in req_files)
        if norm_rep_files != sorted(expected_files):
            files_ok = False

    if (
        report.get("stage") != "M7_M8"
        or report.get("passed") is not True
        or not isinstance(total_tests, int)
        or isinstance(total_tests, bool)
        or not isinstance(passed_tests, int)
        or isinstance(passed_tests, bool)
        or total_tests < len(M7_M8_REQUIRED_TEST_IDS)
        or passed_tests != total_tests
        or report.get("failed_tests") != 0
        or report.get("error_tests") != 0
        or report.get("skipped_tests") != 0
        or report.get("pytest_returncode") != 0
        or not isinstance(report.get("missing_canonical_tests"), list)
        or len(report.get("missing_canonical_tests", [])) != 0
        or not isinstance(report.get("missing_files", []), list)
        or len(report.get("missing_files", [])) != 0
        or not isinstance(report.get("placeholder_findings", []), list)
        or len(report.get("placeholder_findings", [])) != 0
        or not isinstance(report.get("zero_collected_files"), list)
        or len(report.get("zero_collected_files", [])) != 0
        or sorted(int(x) for x in req_ids) != M7_M8_REQUIRED_TEST_IDS
        or not files_ok
    ):
        issues.append(
            {
                "code": "STAGE_M7_M8_16TEST_GATE_FAILED",
                "path": "configs/stage_test_dag.yaml",
                "detail": (
                    f"M7_M8 16-test acceptance gate failed: stage={report.get('stage')!r}, "
                    f"passed={report.get('passed')!r}, passed_tests={passed_tests!r}/{total_tests!r}, "
                    f"failed={report.get('failed_tests')!r}, skipped={report.get('skipped_tests')!r}, "
                    f"files_ok={files_ok}, rc={report.get('pytest_returncode')!r}."
                ),
            }
        )
        return issues

    recorded_shas = report.get("input_code_and_test_sha256")
    if eff_require_sha and not isinstance(recorded_shas, Mapping):
        issues.append(
            {
                "code": "MISSING_16TEST_CODE_SHA_BINDING",
                "path": "artifacts/m8/m8_stage_verification_16tests.json",
                "detail": "16-test verification report is missing 'input_code_and_test_sha256' dependency bindings.",
            }
        )
        return issues

    if isinstance(recorded_shas, Mapping) and repo_root is not None:
        root = repo_root.resolve()
        if live_sha_map:
            missing_deps = sorted(set(live_sha_map.keys()) - set(str(k) for k in recorded_shas.keys()))
            extra_deps = sorted(set(str(k) for k in recorded_shas.keys()) - set(live_sha_map.keys()))
            if missing_deps or extra_deps:
                issues.append(
                    {
                        "code": "INCOMPLETE_16TEST_CODE_SHA_BINDING",
                        "path": (missing_deps or extra_deps)[0],
                        "detail": (
                            f"16-test dependency digest map disagrees with live dependency set: "
                            f"missing={missing_deps[:5]}, extra={extra_deps[:5]}."
                        ),
                    }
                )
        for rel_p, exp_sha in sorted(recorded_shas.items()):
            abs_p = (root / str(rel_p)).resolve()
            if not abs_p.is_relative_to(root) or not abs_p.is_file():
                issues.append(
                    {
                        "code": "STALE_16TEST_VERDICT_MISSING_FILE",
                        "path": str(rel_p),
                        "detail": f"Tested file '{rel_p}' bound to 16-test verdict is missing on disk.",
                    }
                )
                continue
            cur_sha = live_sha_map.get(str(rel_p)) or _sha256_guarded(abs_p, stage=stage, repo_root=root)
            if cur_sha != str(exp_sha):
                issues.append(
                    {
                        "code": "STALE_16TEST_VERDICT_CODE_DRIFT",
                        "path": str(rel_p),
                        "detail": (
                            f"Tested dependency '{rel_p}' changed after 16-test verification "
                            f"(recorded={exp_sha}, current={cur_sha})."
                        ),
                    }
                )
    return issues


@dataclass
class FullIntegrityClosureReport:
    """Complete M8 repository integrity closure verdict."""

    ok: bool
    dag_ok: bool
    freeze_lock_ok: bool
    m0_audit_ok: bool
    report_binding_ok: bool
    stage_m7_m8_tests_ok: bool
    ast_hygiene_ok: bool
    verified_dag_nodes: int
    verified_dag_inputs: int
    n_ledger_keys_verified: int
    n_markdown_bindings_verified: int
    issues: List[Dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": "2.7.0",
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "ok": bool(self.ok),
            "dag_ok": bool(self.dag_ok),
            "freeze_lock_ok": bool(self.freeze_lock_ok),
            "m0_audit_ok": bool(self.m0_audit_ok),
            "report_binding_ok": bool(self.report_binding_ok),
            "stage_m7_m8_tests_ok": bool(self.stage_m7_m8_tests_ok),
            "ast_hygiene_ok": bool(self.ast_hygiene_ok),
            "verified_dag_nodes": int(self.verified_dag_nodes),
            "verified_dag_inputs": int(self.verified_dag_inputs),
            "n_ledger_keys_verified": int(self.n_ledger_keys_verified),
            "n_markdown_bindings_verified": int(self.n_markdown_bindings_verified),
            "n_issues": len(self.issues),
            "issues": list(self.issues),
        }


def run_full_v2_integrity_closure(
    repo_root: Path,
    *,
    stage: str = "M7_M8",
    dag_path: Optional[Path] = None,
    scan_dirs: Optional[Sequence[Path]] = None,
    ledger_path: Optional[Path] = None,
    report_md_path: Optional[Path] = None,
    m5_dir: Optional[Path] = None,
    m6_dir: Optional[Path] = None,
    m7_dir: Optional[Path] = None,
    stage_verification_report: Optional[Mapping[str, Any]] = None,
    run_live_verify_stage: bool = False,
    require_freeze_lock: bool = True,
    require_m0_audit: bool = True,
    check_ast_hygiene: bool = True,
    require_closure_receipt: bool = True,
    allowed_untracked_rel_paths: Optional[Iterable[str]] = None,
    python_executable: Optional[str] = None,
) -> FullIntegrityClosureReport:
    """Execute full-repo M8 integrity closure (DAG SHA-256 + inventory + 0 orphans + report bindings + 16 tests + AST)."""
    root = repo_root.resolve()
    all_issues: List[Dict[str, str]] = []
    eff_dag_path = (dag_path or (root / "artifacts" / "provenance_dag.json")).resolve()
    eff_ledger_path = (ledger_path or (root / "artifacts" / "m8" / "final_metrics_key_value_ledger.json")).resolve()
    eff_report_md_path = (report_md_path or (root / "artifacts" / "m8" / "CRLM_V2_FINAL_REPORT.md")).resolve()

    # 1. Full DAG SHA-256 & zero-orphan check across configs/ + artifacts/ + mandatory M7/M8 deliverable inventory
    eff_scan_dirs = (
        list(scan_dirs)
        if scan_dirs is not None
        else [p for p in (root / "configs", root / "artifacts") if p.exists()]
    )
    dag_rep: IntegrityReport = verify_provenance_dag_integrity(
        root,
        dag_path=eff_dag_path,
        scan_dirs=eff_scan_dirs,
        firewall_stage=stage,
        allowed_untracked_rel_paths=allowed_untracked_rel_paths,
    )
    inv_issues = verify_expected_deliverable_inventory(
        root,
        report_md_path=eff_report_md_path,
        dag_path=eff_dag_path,
        stage=stage,
        allowed_untracked_rel_paths=allowed_untracked_rel_paths,
        require_closure_receipt=require_closure_receipt,
    )
    dag_ok = bool(dag_rep.ok) and len(inv_issues) == 0
    for iss in dag_rep.issues:
        all_issues.append({"code": iss.code, "path": iss.path, "detail": iss.detail})
    all_issues.extend(inv_issues)

    # 2. Cryptographic M5 FREEZE_LOCK.json check
    freeze_ok = True
    if require_freeze_lock:
        try:
            validate_freeze_lock(root)
        except FirewallViolationError as exc:
            freeze_ok = False
            all_issues.append(
                {
                    "code": "FREEZE_LOCK_INVALID",
                    "path": "artifacts/m5/FREEZE_LOCK.json",
                    "detail": str(exc),
                }
            )

    # 3. M0 external feasibility & PaSCient audit schema check
    m0_ok = True
    if require_m0_audit:
        try:
            validate_m0_extaudit_artifacts(root)
        except Exception as exc:
            m0_ok = False
            all_issues.append(
                {
                    "code": "M0_EXTAUDIT_INVALID",
                    "path": "artifacts/m0/external_feasibility_gate.json",
                    "detail": str(exc),
                }
            )

    # 4. M8 key-value ledger <-> CRLM_V2_FINAL_REPORT.md <-> source artifact & semantic-slot verification
    bind_res = verify_report_key_value_bindings(
        root,
        ledger_path=eff_ledger_path,
        report_md_path=eff_report_md_path,
        stage=stage,
        m5_dir=m5_dir,
        m6_dir=m6_dir,
        m7_dir=m7_dir,
    )
    all_issues.extend(bind_res.issues)

    # 5. Complete 16-test M7_M8 verification (enforcing full dependency SHA map on both cached & supplied verdicts!)
    tests_ok = True
    req_sha_bind = (root / "configs" / "stage_test_dag.yaml").is_file()
    if run_live_verify_stage:
        v_res = verify_stage(
            "M7_M8",
            repo_root=root,
            python_executable=python_executable,
            report_path=None,
        )
        t_issues = verify_m7_m8_16test_report_dict(
            v_res.to_dict(),
            repo_root=root,
            stage=stage,
            require_code_sha_binding=False,
        )
        if t_issues:
            tests_ok = False
            all_issues.extend(t_issues)
    elif stage_verification_report is not None:
        t_issues = verify_m7_m8_16test_report_dict(
            stage_verification_report,
            repo_root=root,
            stage=stage,
            require_code_sha_binding=req_sha_bind,
        )
        if t_issues:
            tests_ok = False
            all_issues.extend(t_issues)
    else:
        default_verif = (eff_report_md_path.parent / "m8_stage_verification_16tests.json").resolve()
        if not default_verif.is_file():
            default_verif = (root / "artifacts" / "m8" / "m8_stage_verification_16tests.json").resolve()
        if not default_verif.is_file():
            tests_ok = False
            all_issues.append(
                {
                    "code": "MISSING_M7_M8_16TEST_REPORT",
                    "path": "artifacts/m8/m8_stage_verification_16tests.json",
                    "detail": "Missing M7_M8 16-test stage verification report.",
                }
            )
        else:
            with guarded_open(default_verif, "rb", stage=stage, repo_root=root, compute_sha256=True) as fh:
                rep_dict = json.loads(fh.read().decode("utf-8"))
            t_issues = verify_m7_m8_16test_report_dict(
                rep_dict,
                repo_root=root,
                stage=stage,
                require_code_sha_binding=req_sha_bind,
            )
            if t_issues:
                tests_ok = False
                all_issues.extend(t_issues)

    # 6. Static AST determinism & anti-leakage hygiene check
    ast_ok = True
    if check_ast_hygiene:
        code_roots = [p for p in (root / "src" / "crlm_v2", root / "scripts") if p.exists()]
        if code_roots:
            det_v = scan_source_tree_for_determinism_violations(code_roots)
            leak_v = scan_codebase_for_leakage_violations(code_roots)
            for v in det_v:
                ast_ok = False
                all_issues.append(
                    {
                        "code": f"AST_DETERMINISM_{v.rule_id}",
                        "path": f"{v.file_path}:{v.line_no}",
                        "detail": v.message,
                    }
                )
            for v in leak_v:
                ast_ok = False
                all_issues.append(
                    {
                        "code": f"AST_LEAKAGE_{v.rule_id}",
                        "path": f"{v.file_path}:{v.line_no}",
                        "detail": v.message,
                    }
                )

    return FullIntegrityClosureReport(
        ok=len(all_issues) == 0,
        dag_ok=dag_ok,
        freeze_lock_ok=freeze_ok,
        m0_audit_ok=m0_ok,
        report_binding_ok=bind_res.ok,
        stage_m7_m8_tests_ok=tests_ok,
        ast_hygiene_ok=ast_ok,
        verified_dag_nodes=dag_rep.verified_nodes,
        verified_dag_inputs=dag_rep.verified_inputs,
        n_ledger_keys_verified=bind_res.n_ledger_keys,
        n_markdown_bindings_verified=bind_res.n_markdown_bindings_verified,
        issues=all_issues,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run full CRLM V2.7 M8 integrity closure check.")
    parser.add_argument("--repo-root", default=str(Path(__file__).resolve().parents[3]))
    parser.add_argument("--stage", default="M7_M8")
    parser.add_argument("--run-live-16-tests", action="store_true")
    parser.add_argument("--skip-m0-audit", action="store_true")
    parser.add_argument("--skip-ast-hygiene", action="store_true")
    args = parser.parse_args(argv)

    rep = run_full_v2_integrity_closure(
        Path(args.repo_root).resolve(),
        stage=str(args.stage),
        run_live_verify_stage=bool(args.run_live_16_tests),
        require_m0_audit=not bool(args.skip_m0_audit),
        check_ast_hygiene=not bool(args.skip_ast_hygiene),
    )
    print(json.dumps(rep.to_dict(), indent=2, sort_keys=True))
    return 0 if rep.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "EXPECTED_M7_REL_DELIVERABLES",
    "FullIntegrityClosureReport",
    "M7_M8_REQUIRED_TEST_IDS",
    "ReportBindingVerificationResult",
    "collect_m7_m8_tested_code_and_test_files",
    "run_full_v2_integrity_closure",
    "verify_expected_deliverable_inventory",
    "verify_m7_m8_16test_report_dict",
    "verify_report_key_value_bindings",
]

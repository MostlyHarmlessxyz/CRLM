"""M8 100% Programmatic Key-Value Ledger, Publication Tables, Summary Figures & Final Report Builder.

Implements V2.7 Part 06 §1 & §2.4:
- Enforces `assert_stage_sandbox_active(stage)` + `validate_freeze_lock(repo_root)` + descendant canonical
  `artifacts/m8/` immutability at the public `build_m8_tables_figures_and_report` entrypoint (`P0-4`).
- Generates `final_metrics_key_value_ledger.json` binding EVERY reported metric, threshold, and boundary note
  to its exact source artifact relative path, verified SHA-256 digest, deterministic `source_locator`, and
  exact contextual bullet/slot positions in `CRLM_V2_FINAL_REPORT.md` (`P1-5`).
- Generates programmatic publication tables (`tables/table_01..05_*.csv`) and summary figures
  (`figures/fig_01..02_*.png`, non-interactive `Agg` backend, plotting a declared non-overlapping external
  cohort slice while preserving `(protocol, model_name, representation)` deployment identity, `P1-9`),
  and returns exact per-artifact consumed provenance input sets (`P2-2`).
- Explicitly binds `GSE164522` clinical four-tissue sampling (`10/11`) and historical author-labeled myeloid
  at-least-fifty-cell (`5/6`) denominators alongside current M2 Kleene quartet counts (`P1-8`), actual M3
  per-lineage/total discovery schemas (`P1-6`), and M4/M6 stage completeness (`P1-7`).
- ZERO hardcoded results; ZERO eager module-level file reads; ZERO bare `open()`; ZERO `.read_text()`/`.write_text()`.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import yaml

from crlm_v2.infra.firewall import (
    FirewallViolationError,
    guarded_open,
    validate_freeze_lock,
    validate_path_access,
)
from crlm_v2.infra.sandbox_runner import assert_stage_sandbox_active
from crlm_v2.biology.subpop_spec import CANONICAL_LINEAGES


KV_BINDING_REGEX = re.compile(r"`([^`\n]+)`<!-- @kv:([A-Za-z0-9_.\-]+) -->")
BULLET_HEADER_REGEX = re.compile(r"^-\s+\*\*(.+?)\*\*:\s*(.*)$")
REPORT_REGISTRY_HEADER = "## 4. Complete Machine-Verifiable Key-Value Binding Registry"
MASTER_SPECIFICATION_REL = "docs/v2_plan/00_master_specification.md"

EXPECTED_M7_REL_DELIVERABLES: Tuple[str, ...] = (
    "m7_pathway_ora_results.csv",
    "m7_pathway_gsea_results.csv",
    "m7_pathway_enrichment_summary.json",
    "m7_liana_frozen_family_results.csv",
    "m7_liana_lesion_scores.csv",
    "exploratory_lr_single_lib_fallback.csv",
    "m7_liana_frozen_family_summary.json",
    "m7_xenium_spatial_disjoint_results.csv",
    "homotypic_or_nested_descriptive_ring_summary.csv",
    "m7_xenium_roi_and_panel_audit.json",
    "m7_xenium_spatial_summary.json",
    "wetlab_falsification_protocols.json",
    "wetlab_falsification_protocols.md",
    "m7_summary_report.json",
)

EXPECTED_M8_BUILDER_REL_DELIVERABLES: Tuple[str, ...] = (
    "final_metrics_key_value_ledger.json",
    "CRLM_V2_FINAL_REPORT.md",
    "tables/table_01_cohort_contracts_and_m0_feasibility.csv",
    "tables/table_02_m4_dev_benchmark_summary.csv",
    "tables/table_03_m5_m6_candidate_adjudication_and_waterfall.csv",
    "tables/table_04_m6_method_comparisons_c1_c2_c3.csv",
    "tables/table_05_m7_mechanism_pathway_lr_spatial_summary.csv",
    "figures/fig_01_external_metrics_overview.png",
    "figures/fig_02_candidate_waterfall_and_mechanism.png",
)

EXPECTED_M8_REL_DELIVERABLES: Tuple[str, ...] = (
    *EXPECTED_M8_BUILDER_REL_DELIVERABLES,
    "m8_stage_verification_16tests.json",
    "m8_integrity_closure_report.json",
)


def _sha256_guarded(path: Path, *, stage: str, repo_root: Path) -> str:
    h = hashlib.sha256()
    with guarded_open(path, "rb", stage=stage, repo_root=repo_root, compute_sha256=False) as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _read_json_guarded(path: Path, *, stage: str, repo_root: Path) -> Dict[str, Any]:
    with guarded_open(path, "rb", stage=stage, repo_root=repo_root, compute_sha256=True) as fh:
        return json.loads(fh.read().decode("utf-8"))


def _read_yaml_guarded(path: Path, *, stage: str, repo_root: Path) -> Dict[str, Any]:
    with guarded_open(path, "rb", stage=stage, repo_root=repo_root, compute_sha256=True) as fh:
        return yaml.safe_load(fh.read().decode("utf-8"))


def _read_csv_guarded(path: Path, *, stage: str, repo_root: Path) -> pd.DataFrame:
    resolved = validate_path_access(path, stage=stage, mode="rb", repo_root=repo_root, compute_sha256=True)
    return pd.read_csv(resolved)


def _json_clean(val: Any) -> Any:
    if isinstance(val, (float, np.floating)):
        f = float(val)
        if math.isnan(f):
            return None
        if math.isinf(f):
            return "+inf" if f > 0 else "-inf"
        return f
    if isinstance(val, (int, np.integer)) and not isinstance(val, bool):
        return int(val)
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, dict):
        return {str(k): _json_clean(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_json_clean(v) for v in val]
    return val


def format_bound_value(val: Any) -> str:
    """Canonical deterministic string formatter shared by report writer and integrity verifier."""
    if val is None:
        return "NA"
    if isinstance(val, (bool, np.bool_)):
        return "true" if bool(val) else "false"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        f = float(val)
        if math.isnan(f):
            return "NA"
        if math.isinf(f):
            return "+inf" if f > 0 else "-inf"
        if abs(f) > 0.0 and abs(f) < 1e-4:
            return f"{f:.3e}"
        return f"{f:.4f}"
    return str(val).replace("`", "'").replace("\n", " ").strip()


def _resolve_dotted_obj(obj: Any, path_expr: str) -> Any:
    cur = obj
    if not path_expr:
        return cur
    for part in path_expr.split("."):
        if isinstance(cur, Mapping):
            if part not in cur:
                raise KeyError(f"Key '{part}' not found while resolving '{path_expr}'")
            cur = cur[part]
        elif isinstance(cur, (list, tuple)):
            idx = int(part)
            cur = cur[idx]
        else:
            raise KeyError(f"Cannot descend into '{part}' on type {type(cur).__name__} for '{path_expr}'")
    return cur


def extract_locator_value(
    artifact_path: Path,
    locator: str,
    *,
    stage: str = "M7_M8",
    repo_root: Path,
) -> Any:
    """Deterministically re-extract a scalar value from `artifact_path` using `locator`.

    Supported locator grammars:
      - `json:<dot.path>` (or `json_len:<dot.path>`, `json_sum_dict:<dot.path>`)
      - `yaml:<dot.path>` (or `yaml_len:<dot.path>`, `yaml_sum:<p1>+<p2>`)
      - `csv_nrows`
      - `csv_fine_paired_state_count:<candidate_id>`
      - `csv_cell:<row_idx>:<col>`
      - `csv_lookup:<c1>=<v1>&<c2>=<v2>:<target_col>`
      - `csv_mean:<col>`
    """
    loc = str(locator).strip()
    if loc == "spec:all_dev_historical_author_myeloid_quartets":
        with guarded_open(artifact_path, "r", stage=stage, repo_root=repo_root, encoding="utf-8") as fh:
            matches = re.findall(r"旧作者髓系 ≥50 细胞下占 \d+/(\d+)", fh.read())
        if len(matches) != 1:
            raise ValueError("Expected one historical author-labeled myeloid quartet denominator.")
        return int(matches[0])
    if loc.startswith("json:"):
        data = _read_json_guarded(artifact_path, stage=stage, repo_root=repo_root)
        return _json_clean(_resolve_dotted_obj(data, loc[len("json:"):]))
    if loc.startswith("json_len:"):
        data = _read_json_guarded(artifact_path, stage=stage, repo_root=repo_root)
        target = _resolve_dotted_obj(data, loc[len("json_len:"):])
        return int(len(target))
    if loc.startswith("json_sum_dict:"):
        data = _read_json_guarded(artifact_path, stage=stage, repo_root=repo_root)
        target = _resolve_dotted_obj(data, loc[len("json_sum_dict:"):])
        if not isinstance(target, Mapping):
            raise ValueError(f"json_sum_dict target '{loc}' is not a mapping.")
        return int(sum(int(v) for v in target.values()))
    if loc.startswith("yaml:"):
        data = _read_yaml_guarded(artifact_path, stage=stage, repo_root=repo_root)
        return _json_clean(_resolve_dotted_obj(data, loc[len("yaml:"):]))
    if loc.startswith("yaml_len:"):
        data = _read_yaml_guarded(artifact_path, stage=stage, repo_root=repo_root)
        target = _resolve_dotted_obj(data, loc[len("yaml_len:"):])
        return int(len(target))
    if loc.startswith("yaml_sum:"):
        data = _read_yaml_guarded(artifact_path, stage=stage, repo_root=repo_root)
        parts = [p.strip() for p in loc[len("yaml_sum:"):].split("+") if p.strip()]
        total = 0
        for p_expr in parts:
            total += int(_resolve_dotted_obj(data, p_expr))
        return int(total)
    if loc == "csv_nrows":
        df = _read_csv_guarded(artifact_path, stage=stage, repo_root=repo_root)
        return int(len(df))
    if loc.startswith("csv_fine_paired_state_count:"):
        candidate_id = loc.split(":", 1)[1]
        df = _read_csv_guarded(artifact_path, stage=stage, repo_root=repo_root)
        fine = ~df["subpop_enum"].str.startswith("All_", na=True)
        paired = df["n_donors_state_pair"] > 0
        finite_state = np.isfinite(pd.to_numeric(df["mean_signed_D_T_within_subpop"], errors="coerce"))
        return int(((df["candidate_id"] == candidate_id) & fine & paired & finite_state).sum())
    if loc.startswith("csv_cell:"):
        rest = loc[len("csv_cell:"):]
        row_s, col = rest.split(":", 1)
        df = _read_csv_guarded(artifact_path, stage=stage, repo_root=repo_root)
        val = df.iloc[int(row_s)][col]
        if pd.isna(val):
            return None
        return _json_clean(val)
    if loc.startswith("csv_lookup:"):
        rest = loc[len("csv_lookup:"):]
        cond_str, target_col = rest.rsplit(":", 1)
        df = _read_csv_guarded(artifact_path, stage=stage, repo_root=repo_root)
        mask = pd.Series(True, index=df.index)
        for pair in cond_str.split("&"):
            c_name, c_val = pair.split("=", 1)
            if c_name not in df.columns:
                raise KeyError(f"Lookup column '{c_name}' missing in {artifact_path}")
            mask = mask & (df[c_name].astype(str) == c_val)
        sub = df[mask]
        if len(sub) == 0:
            raise KeyError(f"csv_lookup matched 0 rows for '{cond_str}' in {artifact_path}")
        val = sub.iloc[0][target_col]
        if pd.isna(val):
            return None
        return _json_clean(val)
    if loc.startswith("csv_mean:"):
        col = loc[len("csv_mean:"):]
        df = _read_csv_guarded(artifact_path, stage=stage, repo_root=repo_root)
        if col not in df.columns or len(df) == 0:
            return None
        vals = pd.to_numeric(df[col], errors="coerce").dropna()
        return None if len(vals) == 0 else float(vals.mean())
    raise ValueError(f"Unsupported source_locator syntax: {locator!r}")


@dataclass(frozen=True)
class M8ReportBuildResult:
    """All programmatic M8 tables, figures, key-value ledger, Markdown report, and per-artifact inputs."""

    output_dir: Path
    ledger_json_path: Path
    report_md_path: Path
    table_paths: Tuple[Path, ...]
    figure_paths: Tuple[Path, ...]
    input_artifact_paths: Tuple[Path, ...]
    inputs_by_artifact: Mapping[Path, Tuple[Path, ...]]
    n_bound_keys: int


def _register_kv(
    entries: Dict[str, Dict[str, Any]],
    *,
    key: str,
    stage_tag: str,
    artifact_path: Path,
    locator: str,
    repo_root: Path,
    firewall_stage: str,
    sha_cache: Dict[Path, str],
    accessed_inputs: set[Path],
    extra_bucket: Optional[set[Path]] = None,
) -> Dict[str, Any]:
    abs_p = artifact_path.resolve()
    rel_p = abs_p.relative_to(repo_root.resolve()).as_posix()
    if abs_p not in sha_cache:
        sha_cache[abs_p] = _sha256_guarded(abs_p, stage=firewall_stage, repo_root=repo_root)
    val = extract_locator_value(abs_p, locator, stage=firewall_stage, repo_root=repo_root)
    formatted = format_bound_value(val)
    rec = {
        "key": str(key),
        "stage": str(stage_tag),
        "value": val,
        "formatted": formatted,
        "source_artifact": rel_p,
        "source_sha256": sha_cache[abs_p],
        "source_locator": str(locator),
        "expected_narrative_occurrences": 0,
        "expected_total_occurrences": 0,
        "expected_narrative_slots": [],
    }
    entries[str(key)] = rec
    accessed_inputs.add(abs_p)
    if extra_bucket is not None:
        extra_bucket.add(abs_p)
    return rec


def _bind_narrative(entries: Dict[str, Dict[str, Any]], key: str) -> str:
    """Emit inline machine-verifiable Markdown binding token in narrative sections and increment expected count."""
    rec = entries[key]
    rec["expected_narrative_occurrences"] = int(rec.get("expected_narrative_occurrences", 0)) + 1
    fmt = str(rec["formatted"])
    return f"`{fmt}`<!-- @kv:{key} -->"


def _bind_registry(entries: Dict[str, Dict[str, Any]], key: str) -> str:
    """Emit inline binding token inside Section 4 registry table."""
    rec = entries[key]
    fmt = str(rec["formatted"])
    return f"`{fmt}`<!-- @kv:{key} -->"


def _write_csv_guarded(
    df: pd.DataFrame,
    out_path: Path,
    *,
    stage: str,
    repo_root: Path,
) -> Path:
    resolved = validate_path_access(out_path, stage=stage, mode="wb", repo_root=repo_root)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(resolved, index=False)
    return resolved


def prepare_external_overview_panel_series(
    m6_metrics_df: pd.DataFrame,
    metric_candidates: Sequence[str],
) -> Tuple[pd.Series, Optional[str], str]:
    """Select a single declared non-overlapping external population and preserve `(protocol, model, representation)` (`P1-9`).

    - When pooled `EXT_E1` rows exist in `cohort_id`, selects strictly `cohort_id == 'EXT_E1'` so constituent
      cohorts (`GSE315534`, `GSE225857`, `E-MTAB-11536`) are NEVER averaged together with their pool!
    - Preserves `(protocol, model_name, representation)` (plus `cohort_id` when plotting unpooled cohorts)
      in each bar label, averaging ONLY across disjoint lineages (`T_NK`, `Myeloid`, `B_Plasma`) within the
      exact same deployment!
    """
    if len(m6_metrics_df) == 0 or "model_name" not in m6_metrics_df.columns:
        return pd.Series(dtype=np.float64), None, "No rows"

    metric_col = next((c for c in metric_candidates if c in m6_metrics_df.columns), None)
    if metric_col is None:
        return pd.Series(dtype=np.float64), None, "No matching metric column"

    sub = m6_metrics_df.copy()
    if "cohort_id" in sub.columns:
        cohort_str = sub["cohort_id"].astype(str).str.strip()
        if bool((cohort_str == "EXT_E1").any()):
            sub = sub[cohort_str == "EXT_E1"].copy()
            pop_label = "Pooled EXT_E1"
            include_cohort_in_key = False
        else:
            pop_label = "Per-Cohort"
            include_cohort_in_key = int(cohort_str.nunique()) > 1
    else:
        pop_label = "Declared Slice"
        include_cohort_in_key = False

    sub["_metric_num"] = pd.to_numeric(sub[metric_col], errors="coerce")
    if "lineage" not in sub.columns:
        return pd.Series(dtype=np.float64), metric_col, pop_label

    has_proto = "protocol" in sub.columns
    has_rep = "representation" in sub.columns

    labels: List[str] = []
    for row in sub.itertuples(index=False):
        parts: List[str] = []
        if include_cohort_in_key:
            parts.append(str(getattr(row, "cohort_id")).strip())
        if has_proto:
            p_str = str(getattr(row, "protocol")).strip()
            if p_str:
                parts.append(p_str)
        m_str = str(getattr(row, "model_name")).strip()
        if has_rep:
            r_str = str(getattr(row, "representation")).strip()
            if r_str:
                m_str = f"{m_str} ({r_str})"
        parts.append(m_str)
        labels.append(" | ".join(parts))

    sub["_deploy_label"] = labels
    macro = {}
    for label, group in sub.groupby("_deploy_label", sort=True):
        values = group.set_index("lineage")["_metric_num"]
        if values.index.is_unique and set(values.index) == set(CANONICAL_LINEAGES) and np.isfinite(values).all():
            macro[label] = float(values.mean())
    return pd.Series(macro, dtype=np.float64), metric_col, pop_label


def _plot_external_metrics_overview(
    m6_metrics_df: pd.DataFrame,
    out_png: Path,
    *,
    stage: str,
    repo_root: Path,
) -> Path:
    """Programmatically plot M6 external 8-dim AUROC & Normal-FP overview (`P0-12` + `P1-9`)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    resolved = validate_path_access(out_png, stage=stage, mode="wb", repo_root=repo_root)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)

    grp_auroc, auroc_col, pop_auroc = prepare_external_overview_panel_series(
        m6_metrics_df,
        ("weighted_auroc", "auroc"),
    )
    if auroc_col is not None and len(grp_auroc) > 0:
        axes[0].barh(grp_auroc.index.tolist(), grp_auroc.values.tolist(), color="#2b6cb0")
        axes[0].set_xlim(0.0, 1.05)
        axes[0].axvline(0.5, linestyle="--", color="#718096", linewidth=1.0)
        axes[0].set_xlabel(f"Lineage-Macro {auroc_col} ({pop_auroc})")
        axes[0].set_title(f"External Tumor Discrimination ({pop_auroc})")
    elif auroc_col is not None:
        axes[0].text(0.5, 0.5, "No evaluable external AUROC rows", ha="center", va="center")
        axes[0].set_title("External Tumor Discrimination (AUROC)")
    else:
        axes[0].text(0.5, 0.5, "No external AUROC column/rows available", ha="center", va="center")
        axes[0].set_title("External Tumor Discrimination (AUROC)")

    grp_fp, fp_col, pop_fp = prepare_external_overview_panel_series(
        m6_metrics_df,
        (
            "norm_donor_organ_pos_rate_at_0",
            "norm_lesion_pos_rate_at_0",
            "normal_fp_rate_donor_organ_zero",
            "normal_fp_rate_lesion_zero",
        ),
    )
    if fp_col is not None and len(grp_fp) > 0:
        axes[1].barh(grp_fp.index.tolist(), grp_fp.values.tolist(), color="#c53030")
        axes[1].set_xlim(0.0, 1.05)
        axes[1].set_xlabel(f"Lineage-Macro {fp_col} ({pop_fp})")
        axes[1].set_title(f"Normal Organ Specificity ({pop_fp})")
    elif fp_col is not None:
        axes[1].text(0.5, 0.5, "No evaluable normal FP rows", ha="center", va="center")
        axes[1].set_title("Normal Organ Specificity")
    else:
        axes[1].text(0.5, 0.5, "No normal FP column/rows available", ha="center", va="center")
        axes[1].set_title("Normal Organ Specificity")

    fig.suptitle("CRLM V2.7 M6 External Evaluation Overview (Programmatic)", fontsize=12)
    fig.tight_layout()
    fig.savefig(resolved, dpi=150)
    plt.close(fig)
    return resolved


def _plot_mechanism_and_candidate_summary(
    *,
    n_candidates: int,
    n_ora_sig: int,
    n_gsea_sig: int,
    n_lr_frozen: int,
    n_lr_sig: int,
    n_spatial_slide_axis_tests: int,
    n_wetlab_protocols: int,
    out_png: Path,
    stage: str,
    repo_root: Path,
) -> Path:
    """Programmatically plot M5-M7 candidate confirmation & mechanism summary bar chart."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    resolved = validate_path_access(out_png, stage=stage, mode="wb", repo_root=repo_root)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    labels = [
        "M5 Nominated\nCandidates",
        "M7 ORA\nFDR<0.05",
        "M7 GSEA\nFDR<0.05",
        "M5 Frozen\nL-R Axes",
        "M7 L-R\nFDR<0.05",
        "M7 Xenium\nSlide-Axis Tests",
        "M7 Wet-Lab\nProtocols",
    ]
    counts = [
        int(n_candidates),
        int(n_ora_sig),
        int(n_gsea_sig),
        int(n_lr_frozen),
        int(n_lr_sig),
        int(n_spatial_slide_axis_tests),
        int(n_wetlab_protocols),
    ]
    colors = ["#2b6cb0", "#319795", "#2c7a7b", "#805ad5", "#6b46c1", "#d69e2e", "#2f855a"]

    fig, ax = plt.subplots(figsize=(10, 4.5), dpi=150)
    bars = ax.bar(labels, counts, color=colors)
    for bar, val in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.05 * max(max(counts), 1),
            str(val),
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_ylabel("Count")
    ax.set_ylim(0, max(counts) * 1.2 + 1)
    ax.set_title("CRLM V2.7 Candidate Freeze & M7 Mechanism/Spatial Summary (Programmatic)")
    fig.tight_layout()
    fig.savefig(resolved, dpi=150)
    plt.close(fig)
    return resolved


def _verify_custom_m5_dir_lock(dir_m5: Path, *, stage: str, repo_root: Path) -> None:
    """Verify frozen_artifact_sha256 digests when a non-canonical test passes a custom `m5_dir`."""
    lock_p = (dir_m5 / "FREEZE_LOCK.json").resolve()
    if not lock_p.is_file():
        raise FirewallViolationError(f"Missing FREEZE_LOCK.json in custom m5_dir '{dir_m5}'.")
    lock_obj = _read_json_guarded(lock_p, stage=stage, repo_root=repo_root)
    fmap = lock_obj.get("frozen_artifact_sha256", {})
    if not isinstance(fmap, Mapping) or len(fmap) == 0:
        raise FirewallViolationError(f"Invalid frozen_artifact_sha256 in '{lock_p}'.")
    for rel_k, exp_sha in sorted(fmap.items()):
        fname = Path(str(rel_k)).name
        cand = (dir_m5 / fname).resolve() if (dir_m5 / fname).is_file() else (repo_root / str(rel_k)).resolve()
        if not cand.is_file():
            raise FirewallViolationError(f"Frozen M5 artifact '{rel_k}' missing for '{lock_p}'.")
        act_sha = _sha256_guarded(cand, stage=stage, repo_root=repo_root)
        if act_sha != str(exp_sha):
            raise FirewallViolationError(
                f"Frozen M5 artifact '{rel_k}' SHA-256 drift: expected={exp_sha}, actual={act_sha}."
            )


@dataclass
class _ReportInputs:
    entries: Dict[str, Dict[str, Any]]
    candidates: Dict[str, Dict[str, Any]]
    accessed_paths: set[Path]
    table_rows: Tuple[List[Dict[str, Any]], ...]
    table_inputs: Tuple[set[Path], ...]
    figure_inputs: Tuple[set[Path], set[Path]]
    external_metrics: pd.DataFrame


def _collect_report_inputs(
    root: Path, *, stage: str, m5_dir: Path, m6_dir: Path, m7_dir: Path,
) -> _ReportInputs:
    """Read the designated upstream artifacts and derive the report bindings."""
    entries: Dict[str, Dict[str, Any]] = {}
    sha_cache: Dict[Path, str] = {}
    accessed_inputs: set[Path] = set()

    # Per-deliverable provenance input buckets (`P2-2`: zero cross-stage pollution!)
    t1_inputs: set[Path] = set()
    t2_inputs: set[Path] = set()
    t3_inputs: set[Path] = set()
    t4_inputs: set[Path] = set()
    t5_inputs: set[Path] = set()
    fig1_inputs: set[Path] = set()
    fig2_inputs: set[Path] = set()

    # 1. Configs, M0 Feasibility, M1 Splits, M2 Pair/Quartet Concentration & M3 Discovery
    datasets_yaml_p = (root / "configs" / "datasets_v2.yaml").resolve()
    ds_cfg: Dict[str, Any] = {}
    t1_rows: List[Dict[str, Any]] = []
    if datasets_yaml_p.is_file():
        ds_cfg = _read_yaml_guarded(datasets_yaml_p, stage=stage, repo_root=root) or {}
        _register_kv(
            entries,
            key="config.n_cohorts",
            stage_tag="M0",
            artifact_path=datasets_yaml_p,
            locator="yaml_len:cohorts",
            repo_root=root,
            firewall_stage=stage,
            sha_cache=sha_cache,
            accessed_inputs=accessed_inputs,
            extra_bucket=t1_inputs,
        )
        cohorts_cfg = ds_cfg.get("cohorts", {}) if isinstance(ds_cfg, Mapping) else {}
        c164 = cohorts_cfg.get("GSE164522", {}).get("clinical_ceilings", {}) if isinstance(cohorts_cfg, Mapping) else {}
        c245 = cohorts_cfg.get("GSE245552", {}).get("clinical_ceilings", {}) if isinstance(cohorts_cfg, Mapping) else {}
        # P1-8: Bind explicit 10/11 four-tissue sampling & 5/6 historical author-labeled myeloid >=50 quartet denominators!
        if "n_quartet_donors" in c164 and "n_quartet_donors" in c245:
            _register_kv(
                entries,
                key="config.gse164522_sampling_quartet_donors",
                stage_tag="M0",
                artifact_path=datasets_yaml_p,
                locator="yaml:cohorts.GSE164522.clinical_ceilings.n_quartet_donors",
                repo_root=root,
                firewall_stage=stage,
                sha_cache=sha_cache,
                accessed_inputs=accessed_inputs,
                extra_bucket=t1_inputs,
            )
            _register_kv(
                entries,
                key="config.all_dev_sampling_quartet_donors",
                stage_tag="M0",
                artifact_path=datasets_yaml_p,
                locator="yaml_sum:cohorts.GSE164522.clinical_ceilings.n_quartet_donors+cohorts.GSE245552.clinical_ceilings.n_quartet_donors",
                repo_root=root,
                firewall_stage=stage,
                sha_cache=sha_cache,
                accessed_inputs=accessed_inputs,
                extra_bucket=t1_inputs,
            )
            t1_rows.append(
                {
                    "section": "DEV_SAMPLING_CONCENTRATION",
                    "metric_name": "gse164522_of_all_dev_four_tissue_sampling_quartets",
                    "metric_value": f"{entries['config.gse164522_sampling_quartet_donors']['value']}/{entries['config.all_dev_sampling_quartet_donors']['value']}",
                    "n_pairs": None,
                    "n_quartets": entries["config.all_dev_sampling_quartet_donors"]["value"],
                }
            )
            leg_q = c164.get("legacy_author_label_ge50_reference_only", {}).get("quartets", {})
            if isinstance(leg_q, Mapping) and "Myeloid" in leg_q:
                _register_kv(
                    entries,
                    key="config.gse164522_legacy_author_myeloid_quartets",
                    stage_tag="M0",
                    artifact_path=datasets_yaml_p,
                    locator="yaml:cohorts.GSE164522.clinical_ceilings.legacy_author_label_ge50_reference_only.quartets.Myeloid",
                    repo_root=root,
                    firewall_stage=stage,
                    sha_cache=sha_cache,
                    accessed_inputs=accessed_inputs,
                    extra_bucket=t1_inputs,
                )
                _register_kv(
                    entries,
                    key="config.all_dev_legacy_author_myeloid_quartets",
                    stage_tag="M0",
                    artifact_path=root / MASTER_SPECIFICATION_REL,
                    locator="spec:all_dev_historical_author_myeloid_quartets",
                    repo_root=root,
                    firewall_stage=stage,
                    sha_cache=sha_cache,
                    accessed_inputs=accessed_inputs,
                    extra_bucket=t1_inputs,
                )
                t1_rows.append(
                    {
                        "section": "DEV_HISTORICAL_AUTHOR_MYELOID_GE50_REFERENCE",
                        "metric_name": "gse164522_of_all_dev_historical_author_myeloid_quartets",
                        "metric_value": f"{entries['config.gse164522_legacy_author_myeloid_quartets']['value']}/{entries['config.all_dev_legacy_author_myeloid_quartets']['value']}",
                        "n_pairs": None,
                        "n_quartets": entries["config.all_dev_legacy_author_myeloid_quartets"]["value"],
                    }
                )

    m0_gate_p = (root / "artifacts" / "m0" / "external_feasibility_gate.json").resolve()
    m0_pasc_p = (root / "artifacts" / "m0" / "pascient_availability.json").resolve()
    m1_splits_p = (root / "artifacts" / "m1" / "donor_splits.json").resolve()
    m2_counts_p = (root / "artifacts" / "m2" / "donor_pair_quartet_counts.csv").resolve()
    m3_sum_p = (root / "artifacts" / "m3" / "m3_summary_report.json").resolve()
    m3_disc_p = (root / "artifacts" / "m3" / "m3_discovered_programs.json").resolve()

    if m0_gate_p.is_file():
        for k, loc in (
            ("m0.recommended_route", "json:gate_decision.recommended_route"),
            ("m0.level1_structurally_reachable", "json:gate_decision.level1_structurally_reachable"),
            ("m0.ext_e1_combined_n_pair_max", "json:gate_decision.verified_ceilings.ext_e1_combined_n_pair_max"),
            ("m0.ext_e1_combined_n_quartet_max", "json:gate_decision.verified_ceilings.ext_e1_combined_n_quartet_max"),
        ):
            _register_kv(
                entries,
                key=k,
                stage_tag="M0",
                artifact_path=m0_gate_p,
                locator=loc,
                repo_root=root,
                firewall_stage=stage,
                sha_cache=sha_cache,
                accessed_inputs=accessed_inputs,
                extra_bucket=t1_inputs,
            )
        t1_rows.append(
            {
                "section": "M0_EXTERNAL_FEASIBILITY",
                "metric_name": "recommended_route",
                "metric_value": entries["m0.recommended_route"]["value"],
                "n_pairs": entries["m0.ext_e1_combined_n_pair_max"]["value"],
                "n_quartets": entries["m0.ext_e1_combined_n_quartet_max"]["value"],
            }
        )
    if m0_pasc_p.is_file():
        _register_kv(
            entries,
            key="m0.pascient_status",
            stage_tag="M0",
            artifact_path=m0_pasc_p,
            locator="json:status",
            repo_root=root,
            firewall_stage=stage,
            sha_cache=sha_cache,
            accessed_inputs=accessed_inputs,
        )

    if m1_splits_p.is_file():
        for k, loc in (
            ("m1.n_dev_donors", "json:n_donors_total"),
            ("m1.n_dev_libraries", "json:n_libraries_total"),
            ("m1.n_dev_tumor_pairs", "json:sampling_counts_all_dev.n_P_tum"),
            ("m1.n_dev_quartets_clinical", "json:sampling_counts_all_dev.n_Q"),
        ):
            _register_kv(
                entries,
                key=k,
                stage_tag="M1_M2",
                artifact_path=m1_splits_p,
                locator=loc,
                repo_root=root,
                firewall_stage=stage,
                sha_cache=sha_cache,
                accessed_inputs=accessed_inputs,
                extra_bucket=t1_inputs,
            )
        t1_rows.append(
            {
                "section": "M1_DEV_CLINICAL_SPLITS",
                "metric_name": "all_dev_donors_and_libraries",
                "metric_value": f"{entries['m1.n_dev_donors']['value']}_donors_{entries['m1.n_dev_libraries']['value']}_libs",
                "n_pairs": entries["m1.n_dev_tumor_pairs"]["value"],
                "n_quartets": entries["m1.n_dev_quartets_clinical"]["value"],
            }
        )

    if m2_counts_p.is_file():
        for lin_key, lin_name in (("tnk", "T_NK"), ("myeloid", "Myeloid"), ("b_plasma", "B_Plasma")):
            _register_kv(
                entries,
                key=f"m2.{lin_key}.all_dev_n_pair",
                stage_tag="M1_M2",
                artifact_path=m2_counts_p,
                locator=f"csv_lookup:protocol=ALL_DEV&partition=all&lineage={lin_name}:n_P_tum",
                repo_root=root,
                firewall_stage=stage,
                sha_cache=sha_cache,
                accessed_inputs=accessed_inputs,
                extra_bucket=t1_inputs,
            )
            _register_kv(
                entries,
                key=f"m2.{lin_key}.all_dev_n_quartet",
                stage_tag="M1_M2",
                artifact_path=m2_counts_p,
                locator=f"csv_lookup:protocol=ALL_DEV&partition=all&lineage={lin_name}:n_Q",
                repo_root=root,
                firewall_stage=stage,
                sha_cache=sha_cache,
                accessed_inputs=accessed_inputs,
                extra_bucket=t1_inputs,
            )
            _register_kv(
                entries,
                key=f"m2.{lin_key}.gse164522_n_quartet",
                stage_tag="M1_M2",
                artifact_path=m2_counts_p,
                locator=f"csv_lookup:protocol=GSE164522_ONLY&partition=all&lineage={lin_name}:n_Q",
                repo_root=root,
                firewall_stage=stage,
                sha_cache=sha_cache,
                accessed_inputs=accessed_inputs,
                extra_bucket=t1_inputs,
            )
            t1_rows.append(
                {
                    "section": f"M2_ELIGIBLE_COUNTS_{lin_name}",
                    "metric_name": "gse164522_quartets_of_all_dev",
                    "metric_value": f"{entries[f'm2.{lin_key}.gse164522_n_quartet']['value']}/{entries[f'm2.{lin_key}.all_dev_n_quartet']['value']}",
                    "n_pairs": entries[f"m2.{lin_key}.all_dev_n_pair"]["value"],
                    "n_quartets": entries[f"m2.{lin_key}.all_dev_n_quartet"]["value"],
                }
            )

    # P1-6: Support actual M3 writer schema (`n_stable_programs_by_lineage` + `n_bound_programs_by_lineage`
    #       + `m3_discovered_programs.json` totals) and render housekeeping status independently!
    if m3_disc_p.is_file():
        m3_d_obj = _read_json_guarded(m3_disc_p, stage=stage, repo_root=root)
        for k, f_name in (
            ("m3.n_stable_programs_total", "n_stable_programs_total"),
            ("m3.n_bound_programs_total", "n_bound_programs_total"),
        ):
            if f_name in m3_d_obj:
                _register_kv(
                    entries,
                    key=k,
                    stage_tag="M3",
                    artifact_path=m3_disc_p,
                    locator=f"json:{f_name}",
                    repo_root=root,
                    firewall_stage=stage,
                    sha_cache=sha_cache,
                    accessed_inputs=accessed_inputs,
                    extra_bucket=t1_inputs,
                )

    if m3_sum_p.is_file():
        m3_obj = _read_json_guarded(m3_sum_p, stage=stage, repo_root=root)
        accessed_inputs.add(m3_sum_p.resolve())
        t1_inputs.add(m3_sum_p.resolve())
        if isinstance(m3_obj.get("n_stable_programs_by_lineage"), Mapping):
            for lin_k, lin_name in (("tnk", "T_NK"), ("myeloid", "Myeloid"), ("b_plasma", "B_Plasma")):
                if lin_name in m3_obj["n_stable_programs_by_lineage"]:
                    _register_kv(
                        entries,
                        key=f"m3.stable.{lin_k}",
                        stage_tag="M3",
                        artifact_path=m3_sum_p,
                        locator=f"json:n_stable_programs_by_lineage.{lin_name}",
                        repo_root=root,
                        firewall_stage=stage,
                        sha_cache=sha_cache,
                        accessed_inputs=accessed_inputs,
                        extra_bucket=t1_inputs,
                    )
            if "m3.n_stable_programs_total" not in entries:
                _register_kv(
                    entries,
                    key="m3.n_stable_programs_total",
                    stage_tag="M3",
                    artifact_path=m3_sum_p,
                    locator="json_sum_dict:n_stable_programs_by_lineage",
                    repo_root=root,
                    firewall_stage=stage,
                    sha_cache=sha_cache,
                    accessed_inputs=accessed_inputs,
                    extra_bucket=t1_inputs,
                )
        elif "n_stable_programs" in m3_obj:
            _register_kv(
                entries,
                key="m3.n_stable_programs",
                stage_tag="M3",
                artifact_path=m3_sum_p,
                locator="json:n_stable_programs",
                repo_root=root,
                firewall_stage=stage,
                sha_cache=sha_cache,
                accessed_inputs=accessed_inputs,
                extra_bucket=t1_inputs,
            )

        if isinstance(m3_obj.get("n_bound_programs_by_lineage"), Mapping):
            for lin_k, lin_name in (("tnk", "T_NK"), ("myeloid", "Myeloid"), ("b_plasma", "B_Plasma")):
                if lin_name in m3_obj["n_bound_programs_by_lineage"]:
                    _register_kv(
                        entries,
                        key=f"m3.bound.{lin_k}",
                        stage_tag="M3",
                        artifact_path=m3_sum_p,
                        locator=f"json:n_bound_programs_by_lineage.{lin_name}",
                        repo_root=root,
                        firewall_stage=stage,
                        sha_cache=sha_cache,
                        accessed_inputs=accessed_inputs,
                        extra_bucket=t1_inputs,
                    )
            if "m3.n_bound_programs_total" not in entries:
                _register_kv(
                    entries,
                    key="m3.n_bound_programs_total",
                    stage_tag="M3",
                    artifact_path=m3_sum_p,
                    locator="json_sum_dict:n_bound_programs_by_lineage",
                    repo_root=root,
                    firewall_stage=stage,
                    sha_cache=sha_cache,
                    accessed_inputs=accessed_inputs,
                    extra_bucket=t1_inputs,
                )
        elif "n_bound_programs" in m3_obj:
            _register_kv(
                entries,
                key="m3.n_bound_programs",
                stage_tag="M3",
                artifact_path=m3_sum_p,
                locator="json:n_bound_programs",
                repo_root=root,
                firewall_stage=stage,
                sha_cache=sha_cache,
                accessed_inputs=accessed_inputs,
                extra_bucket=t1_inputs,
            )

        if "hk_panel_status" in m3_obj:
            _register_kv(
                entries,
                key="m3.hk_panel_status",
                stage_tag="M3",
                artifact_path=m3_sum_p,
                locator="json:hk_panel_status",
                repo_root=root,
                firewall_stage=stage,
                sha_cache=sha_cache,
                accessed_inputs=accessed_inputs,
                extra_bucket=t1_inputs,
            )
        if "n_hk200_genes" in m3_obj:
            _register_kv(
                entries,
                key="m3.n_hk200_genes",
                stage_tag="M3",
                artifact_path=m3_sum_p,
                locator="json:n_hk200_genes",
                repo_root=root,
                firewall_stage=stage,
                sha_cache=sha_cache,
                accessed_inputs=accessed_inputs,
                extra_bucket=t1_inputs,
            )
        for metric_name, key in (
            ("hk_panel_status", "m3.hk_panel_status"),
            ("n_stable_programs", "m3.n_stable_programs_total" if "m3.n_stable_programs_total" in entries else "m3.n_stable_programs"),
            ("n_bound_programs", "m3.n_bound_programs_total" if "m3.n_bound_programs_total" in entries else "m3.n_bound_programs"),
        ):
            if key not in entries:
                continue
            t1_rows.append(
                {
                    "section": "M3_PROGRAM_DISCOVERY",
                    "metric_name": metric_name,
                    "metric_value": entries[key]["value"],
                    "n_pairs": None,
                    "n_quartets": None,
                }
            )

    # 2. M4 Dev Benchmarks (isolated to t2_inputs for P2-2!)
    m4_t1_sum_p = (root / "artifacts" / "m4" / "tier1" / "tier1_summary_report.json").resolve()
    m4_t2_sum_p = (root / "artifacts" / "m4" / "tier2" / "tier2_summary_report.json").resolve()
    t2_rows: List[Dict[str, Any]] = []
    if m4_t1_sum_p.is_file():
        _register_kv(
            entries,
            key="m4.tier1_n_outer_predictions",
            stage_tag="M4_TIER0_TIER1",
            artifact_path=m4_t1_sum_p,
            locator="json:n_outer_prediction_rows",
            repo_root=root,
            firewall_stage=stage,
            sha_cache=sha_cache,
            accessed_inputs=accessed_inputs,
            extra_bucket=t2_inputs,
        )
        t1_obj = _read_json_guarded(m4_t1_sum_p, stage=stage, repo_root=root)
        for row in t1_obj.get("macro_avg_3lineages", []):
            t2_rows.append({"tier": "M4_TIER1", **dict(row)})
    if m4_t2_sum_p.is_file():
        _register_kv(
            entries,
            key="m4.tier2_n_combined_predictions",
            stage_tag="M4_TIER2",
            artifact_path=m4_t2_sum_p,
            locator="json:n_combined_prediction_rows",
            repo_root=root,
            firewall_stage=stage,
            sha_cache=sha_cache,
            accessed_inputs=accessed_inputs,
            extra_bucket=t2_inputs,
        )
        t2_obj = _read_json_guarded(m4_t2_sum_p, stage=stage, repo_root=root)
        for row in t2_obj.get("table_t1_macro_avg", []):
            t2_rows.append({"tier": "M4_TIER2_T1", **dict(row)})
        for row in t2_obj.get("table_t2_macro_avg", []):
            t2_rows.append({"tier": "M4_TIER2_T2", **dict(row)})

    # 3. M5 Freeze Lock & Nominated Candidates + Frozen L-R Family (mandatory!)
    lock_p = (m5_dir / "FREEZE_LOCK.json").resolve()
    cand_p = (m5_dir / "nominated_candidates.json").resolve()
    lr_p = (m5_dir / "frozen_lr_family.json").resolve()
    for req_m5 in (lock_p, cand_p, lr_p):
        if not req_m5.is_file():
            raise FileNotFoundError(f"Mandatory M5 artifact missing for M8 reporting: {req_m5}")

    _register_kv(
        entries,
        key="m5.freeze_lock_stage",
        stage_tag="M5_FREEZE",
        artifact_path=lock_p,
        locator="json:stage",
        repo_root=root,
        firewall_stage=stage,
        sha_cache=sha_cache,
        accessed_inputs=accessed_inputs,
    )
    _register_kv(
        entries,
        key="m5.n_frozen_artifacts",
        stage_tag="M5_FREEZE",
        artifact_path=lock_p,
        locator="json_len:frozen_artifact_sha256",
        repo_root=root,
        firewall_stage=stage,
        sha_cache=sha_cache,
        accessed_inputs=accessed_inputs,
    )
    _register_kv(
        entries,
        key="m5.m_cand",
        stage_tag="M5_FREEZE",
        artifact_path=cand_p,
        locator="json_len:candidates",
        repo_root=root,
        firewall_stage=stage,
        sha_cache=sha_cache,
        accessed_inputs=accessed_inputs,
        extra_bucket=t3_inputs,
    )
    t5_inputs.add(cand_p)
    fig2_inputs.add(cand_p)
    _register_kv(
        entries,
        key="m5.n_frozen_lr_axes",
        stage_tag="M5_FREEZE",
        artifact_path=lr_p,
        locator="json_len:axes",
        repo_root=root,
        firewall_stage=stage,
        sha_cache=sha_cache,
        accessed_inputs=accessed_inputs,
        extra_bucket=fig2_inputs,
    )

    cand_obj = _read_json_guarded(cand_p, stage=stage, repo_root=root)
    accessed_inputs.add(cand_p)
    cand_list = list(cand_obj.get("candidates", []))
    cand_by_id: Dict[str, Dict[str, Any]] = {}
    for idx_c, c_rec in enumerate(cand_list):
        cid = str(c_rec.get("candidate_id", f"CAND_{idx_c + 1}"))
        cand_by_id[cid] = dict(c_rec)
        _register_kv(
            entries,
            key=f"m5.cand_{cid}.subpop_enum",
            stage_tag="M5_FREEZE",
            artifact_path=cand_p,
            locator=f"json:candidates.{idx_c}.subpop_enum",
            repo_root=root,
            firewall_stage=stage,
            sha_cache=sha_cache,
            accessed_inputs=accessed_inputs,
            extra_bucket=t3_inputs,
        )
        # P1-5: Cryptographically bind the COMPLETE `scientific_boundary_note` to M5 source!
        _register_kv(
            entries,
            key=f"m5.cand_{cid}.scientific_boundary_note",
            stage_tag="M5_FREEZE",
            artifact_path=cand_p,
            locator=f"json:candidates.{idx_c}.scientific_boundary_note",
            repo_root=root,
            firewall_stage=stage,
            sha_cache=sha_cache,
            accessed_inputs=accessed_inputs,
            extra_bucket=t3_inputs,
        )

    # 4. M6 External Adjudication, Waterfall, Subpop Decomposition, Metrics & C1-C3 Comparisons
    m6_sum_p = (m6_dir / "m6_summary_report.json").resolve()
    m6_adj_p = (m6_dir / "m6_candidate_evidence_adjudication.json").resolve()
    m6_adj_csv_p = (m6_dir / "m6_candidate_evidence_adjudication.csv").resolve()
    m6_wf_csv_p = (m6_dir / "m6_branched_waterfall.csv").resolve()
    m6_decomp_csv_p = (m6_dir / "m6_external_subpop_decomposition.csv").resolve()
    m6_met_csv_p = (m6_dir / "m6_eight_dim_metrics.csv").resolve()
    m6_c13_p = (m6_dir / "m6_c1_c3_comparisons.json").resolve()
    m6_c2_csv_p = (m6_dir / "m6_c2_normal_fp_comparisons.csv").resolve()

    m6_metrics_df = pd.DataFrame()
    m6_decomp_df = pd.DataFrame()
    t3_rows: List[Dict[str, Any]] = []
    t4_rows: List[Dict[str, Any]] = []

    if m6_sum_p.is_file():
        for k, loc in (
            ("m6.n_external_prediction_rows", "json:n_external_prediction_rows"),
            ("m6.n_adjudications", "json:n_adjudications"),
            ("m6.gse335552_strictly_excluded", "json:gse335552_strictly_excluded"),
        ):
            _register_kv(
                entries,
                key=k,
                stage_tag="M6",
                artifact_path=m6_sum_p,
                locator=loc,
                repo_root=root,
                firewall_stage=stage,
                sha_cache=sha_cache,
                accessed_inputs=accessed_inputs,
            )

    if m6_adj_p.is_file():
        adj_obj = _read_json_guarded(m6_adj_p, stage=stage, repo_root=root)
        accessed_inputs.add(m6_adj_p)
        t3_inputs.add(m6_adj_p)
        for idx, item in enumerate(adj_obj.get("primary_hk200_adjudications", [])):
            cid = str(item.get("candidate_id", f"CAND_{idx + 1}"))
            _register_kv(
                entries,
                key=f"m6.cand_{cid}.evidence_level",
                stage_tag="M6",
                artifact_path=m6_adj_p,
                locator=f"json:primary_hk200_adjudications.{idx}.evidence_level",
                repo_root=root,
                firewall_stage=stage,
                sha_cache=sha_cache,
                accessed_inputs=accessed_inputs,
                extra_bucket=t3_inputs,
            )
            _register_kv(
                entries,
                key=f"m6.cand_{cid}.f1_holm_p",
                stage_tag="M6",
                artifact_path=m6_adj_p,
                locator=f"json:primary_hk200_adjudications.{idx}.f1_holm_p",
                repo_root=root,
                firewall_stage=stage,
                sha_cache=sha_cache,
                accessed_inputs=accessed_inputs,
                extra_bucket=t3_inputs,
            )
            t3_rows.append({"record_type": "ADJUDICATION", **dict(item)})
    elif m6_adj_csv_p.is_file():
        t3_df = _read_csv_guarded(m6_adj_csv_p, stage=stage, repo_root=root)
        accessed_inputs.add(m6_adj_csv_p)
        t3_inputs.add(m6_adj_csv_p)
        for r in t3_df.to_dict(orient="records"):
            t3_rows.append({"record_type": "ADJUDICATION", **r})

    if m6_wf_csv_p.is_file():
        _register_kv(
            entries,
            key="m6.waterfall_n_rows",
            stage_tag="M6",
            artifact_path=m6_wf_csv_p,
            locator="csv_nrows",
            repo_root=root,
            firewall_stage=stage,
            sha_cache=sha_cache,
            accessed_inputs=accessed_inputs,
            extra_bucket=t3_inputs,
        )
        wf_df = _read_csv_guarded(m6_wf_csv_p, stage=stage, repo_root=root)
        for r in wf_df.to_dict(orient="records"):
            t3_rows.append({"record_type": "WATERFALL_STEP", **r})

    if m6_decomp_csv_p.is_file():
        m6_decomp_df = _read_csv_guarded(m6_decomp_csv_p, stage=stage, repo_root=root)
        accessed_inputs.add(m6_decomp_csv_p)
        t3_inputs.add(m6_decomp_csv_p)
        _register_kv(
            entries,
            key="m6.subpop_decomp_n_rows",
            stage_tag="M6",
            artifact_path=m6_decomp_csv_p,
            locator="csv_nrows",
            repo_root=root,
            firewall_stage=stage,
            sha_cache=sha_cache,
            accessed_inputs=accessed_inputs,
            extra_bucket=t3_inputs,
        )
        for r in m6_decomp_df.to_dict(orient="records"):
            t3_rows.append({"record_type": "SUBPOP_DECOMPOSITION", **r})
        for cid, c_rec in sorted(cand_by_id.items()):
            is_all_c = bool(c_rec.get("is_lineage_all", str(c_rec.get("subpop_enum", "")).startswith("All_")))
            if is_all_c:
                _register_kv(
                    entries,
                    key=f"m6.cand_{cid}.subpop_decomp_rows",
                    stage_tag="M6",
                    artifact_path=m6_decomp_csv_p,
                    locator=f"csv_fine_paired_state_count:{cid}",
                    repo_root=root,
                    firewall_stage=stage,
                    sha_cache=sha_cache,
                    accessed_inputs=accessed_inputs,
                    extra_bucket=t3_inputs,
                )

    if m6_met_csv_p.is_file():
        m6_metrics_df = _read_csv_guarded(m6_met_csv_p, stage=stage, repo_root=root)
        accessed_inputs.add(m6_met_csv_p)
        fig1_inputs.add(m6_met_csv_p)
        _register_kv(
            entries,
            key="m6.eight_dim_n_rows",
            stage_tag="M6",
            artifact_path=m6_met_csv_p,
            locator="csv_nrows",
            repo_root=root,
            firewall_stage=stage,
            sha_cache=sha_cache,
            accessed_inputs=accessed_inputs,
            extra_bucket=fig1_inputs,
        )

    if m6_c13_p.is_file():
        _register_kv(
            entries,
            key="m6.n_c1_c3_comparisons",
            stage_tag="M6",
            artifact_path=m6_c13_p,
            locator="json_len:comparisons",
            repo_root=root,
            firewall_stage=stage,
            sha_cache=sha_cache,
            accessed_inputs=accessed_inputs,
            extra_bucket=t4_inputs,
        )
        c13_obj = _read_json_guarded(m6_c13_p, stage=stage, repo_root=root)
        for comp in c13_obj.get("comparisons", []):
            t4_rows.append({"comparison_type": "C1_C3", **dict(comp)})

    if m6_c2_csv_p.is_file():
        _register_kv(
            entries,
            key="m6.n_c2_comparisons",
            stage_tag="M6",
            artifact_path=m6_c2_csv_p,
            locator="csv_nrows",
            repo_root=root,
            firewall_stage=stage,
            sha_cache=sha_cache,
            accessed_inputs=accessed_inputs,
            extra_bucket=t4_inputs,
        )
        c2_df = _read_csv_guarded(m6_c2_csv_p, stage=stage, repo_root=root)
        for row in c2_df.to_dict(orient="records"):
            t4_rows.append({"comparison_type": "C2", **row})

    # 5. M7 Mechanism, LIANA+, Xenium Spatial & Wet-Lab Protocol Summaries
    m7_sum_p = (m7_dir / "m7_summary_report.json").resolve()
    m7_pw_p = (m7_dir / "m7_pathway_enrichment_summary.json").resolve()
    m7_lr_p = (m7_dir / "m7_liana_frozen_family_summary.json").resolve()
    m7_sp_p = (m7_dir / "m7_xenium_spatial_summary.json").resolve()
    m7_wl_p = (m7_dir / "wetlab_falsification_protocols.json").resolve()

    t5_rows: List[Dict[str, Any]] = []
    if m7_pw_p.is_file():
        pw_obj = _read_json_guarded(m7_pw_p, stage=stage, repo_root=root)
        fig2_inputs.add(m7_pw_p)
        for k, loc in (
            ("m7.pathway.explicit_background_size", "json:explicit_background_size"),
            ("m7.pathway.n_ora_significant_fdr05", "json:n_ora_significant_fdr05"),
            ("m7.pathway.n_gsea_significant_fdr05", "json:n_gsea_significant_fdr05"),
            ("m7.pathway.evidence_layer", "json:evidence_layer"),
        ):
            _register_kv(
                entries,
                key=k,
                stage_tag="M7_M8",
                artifact_path=m7_pw_p,
                locator=loc,
                repo_root=root,
                firewall_stage=stage,
                sha_cache=sha_cache,
                accessed_inputs=accessed_inputs,
                extra_bucket=t5_inputs,
            )
        if "fdr_threshold" in pw_obj:
            _register_kv(
                entries,
                key="m7.pathway.fdr_threshold",
                stage_tag="M7_M8",
                artifact_path=m7_pw_p,
                locator="json:fdr_threshold",
                repo_root=root,
                firewall_stage=stage,
                sha_cache=sha_cache,
                accessed_inputs=accessed_inputs,
                extra_bucket=t5_inputs,
            )
        t5_rows.append(
            {
                "module": "PATHWAY_ENRICHMENT",
                "metric_primary": entries["m7.pathway.n_gsea_significant_fdr05"]["value"],
                "metric_secondary": entries["m7.pathway.n_ora_significant_fdr05"]["value"],
                "status_or_layer": entries["m7.pathway.evidence_layer"]["value"],
            }
        )

    if m7_lr_p.is_file():
        lr_sum_obj = _read_json_guarded(m7_lr_p, stage=stage, repo_root=root)
        fig2_inputs.add(m7_lr_p)
        for k, loc in (
            ("m7.liana.status", "json:status"),
            ("m7.liana.n_frozen_axes", "json:n_frozen_axes"),
            ("m7.liana.n_estimable_axes", "json:n_estimable_axes"),
            ("m7.liana.n_significant_fdr05", "json:n_significant_fdr05"),
            ("m7.liana.single_lib_fallback_prohibited", "json:single_lib_fallback_prohibited_in_main"),
        ):
            _register_kv(
                entries,
                key=k,
                stage_tag="M7_M8",
                artifact_path=m7_lr_p,
                locator=loc,
                repo_root=root,
                firewall_stage=stage,
                sha_cache=sha_cache,
                accessed_inputs=accessed_inputs,
                extra_bucket=t5_inputs,
            )
        if "fdr_threshold" in lr_sum_obj:
            _register_kv(
                entries,
                key="m7.liana.fdr_threshold",
                stage_tag="M7_M8",
                artifact_path=m7_lr_p,
                locator="json:fdr_threshold",
                repo_root=root,
                firewall_stage=stage,
                sha_cache=sha_cache,
                accessed_inputs=accessed_inputs,
                extra_bucket=t5_inputs,
            )
        t5_rows.append(
            {
                "module": "LIANA_FROZEN_FAMILY_STRICT_DENOM",
                "metric_primary": entries["m7.liana.n_significant_fdr05"]["value"],
                "metric_secondary": entries["m7.liana.n_frozen_axes"]["value"],
                "status_or_layer": entries["m7.liana.status"]["value"],
            }
        )

    if m7_sp_p.is_file():
        m7_sp_obj = _read_json_guarded(m7_sp_p, stage=stage, repo_root=root)
        fig2_inputs.add(m7_sp_p)
        sp_tests_loc = (
            "json:n_disjoint_slide_axis_tests"
            if "n_disjoint_slide_axis_tests" in m7_sp_obj
            else "json:n_disjoint_axes_tested"
        )
        for k, loc in (
            ("m7.spatial.n_slides_loaded", "json:n_slides_loaded"),
            ("m7.spatial.n_disjoint_slide_axis_tests", sp_tests_loc),
            ("m7.spatial.n_homotypic_ring_rows", "json:n_homotypic_ring_rows"),
            ("m7.spatial.proxy_mask_name", "json:proxy_mask_name"),
        ):
            _register_kv(
                entries,
                key=k,
                stage_tag="M7_M8",
                artifact_path=m7_sp_p,
                locator=loc,
                repo_root=root,
                firewall_stage=stage,
                sha_cache=sha_cache,
                accessed_inputs=accessed_inputs,
                extra_bucket=t5_inputs,
            )
        if "n_disjoint_unique_axes_tested" in m7_sp_obj:
            _register_kv(
                entries,
                key="m7.spatial.n_disjoint_unique_axes_tested",
                stage_tag="M7_M8",
                artifact_path=m7_sp_p,
                locator="json:n_disjoint_unique_axes_tested",
                repo_root=root,
                firewall_stage=stage,
                sha_cache=sha_cache,
                accessed_inputs=accessed_inputs,
                extra_bucket=t5_inputs,
            )
        roi_parts = m7_sp_obj.get("roi_partitions", {})
        if isinstance(roi_parts, Mapping) and len(roi_parts) > 0:
            first_sid = sorted(roi_parts.keys())[0]
            _register_kv(
                entries,
                key="m7.spatial.hepatocyte_roi_status",
                stage_tag="M7_M8",
                artifact_path=m7_sp_p,
                locator=f"json:roi_partitions.{first_sid}.hepatocyte_roi_status",
                repo_root=root,
                firewall_stage=stage,
                sha_cache=sha_cache,
                accessed_inputs=accessed_inputs,
                extra_bucket=t5_inputs,
            )
            _register_kv(
                entries,
                key="m7.spatial.n_hepatocyte_markers_measured",
                stage_tag="M7_M8",
                artifact_path=m7_sp_p,
                locator=f"json:roi_partitions.{first_sid}.n_hepatocyte_markers_measured",
                repo_root=root,
                firewall_stage=stage,
                sha_cache=sha_cache,
                accessed_inputs=accessed_inputs,
                extra_bucket=t5_inputs,
            )
            nl_sids = [
                sid
                for sid, rmeta in sorted(roi_parts.items())
                if isinstance(rmeta, Mapping) and bool(rmeta.get("normal_cholangiocyte_epcam_disclosure"))
            ]
            if nl_sids:
                nl_sid = nl_sids[0]
                _register_kv(
                    entries,
                    key="m7.spatial.m131n_epcam_disclosure_flag",
                    stage_tag="M7_M8",
                    artifact_path=m7_sp_p,
                    locator=f"json:roi_partitions.{nl_sid}.normal_cholangiocyte_epcam_disclosure",
                    repo_root=root,
                    firewall_stage=stage,
                    sha_cache=sha_cache,
                    accessed_inputs=accessed_inputs,
                    extra_bucket=t5_inputs,
                )
                _register_kv(
                    entries,
                    key="m7.spatial.m131n_epcam_disclosure_note",
                    stage_tag="M7_M8",
                    artifact_path=m7_sp_p,
                    locator=f"json:roi_partitions.{nl_sid}.disclosure_note",
                    repo_root=root,
                    firewall_stage=stage,
                    sha_cache=sha_cache,
                    accessed_inputs=accessed_inputs,
                    extra_bucket=t5_inputs,
                )
        t5_rows.append(
            {
                "module": "XENIUM_GSE335552_SPATIAL",
                "metric_primary": entries["m7.spatial.n_disjoint_slide_axis_tests"]["value"],
                "metric_secondary": entries["m7.spatial.n_homotypic_ring_rows"]["value"],
                "status_or_layer": entries["m7.spatial.proxy_mask_name"]["value"],
            }
        )

    if m7_wl_p.is_file():
        fig2_inputs.add(m7_wl_p)
        for k, loc in (
            ("m7.wetlab.status", "json:status"),
            ("m7.wetlab.n_protocols_generated", "json:n_protocols_generated"),
        ):
            _register_kv(
                entries,
                key=k,
                stage_tag="M7_M8",
                artifact_path=m7_wl_p,
                locator=loc,
                repo_root=root,
                firewall_stage=stage,
                sha_cache=sha_cache,
                accessed_inputs=accessed_inputs,
                extra_bucket=t5_inputs,
            )
        t5_rows.append(
            {
                "module": "WETLAB_FALSIFICATION_PROTOCOLS",
                "metric_primary": entries["m7.wetlab.n_protocols_generated"]["value"],
                "metric_secondary": entries["m5.m_cand"]["value"],
                "status_or_layer": entries["m7.wetlab.status"]["value"],
            }
        )

    if m7_sum_p.is_file():
        _register_kv(
            entries,
            key="m7.stage",
            stage_tag="M7_M8",
            artifact_path=m7_sum_p,
            locator="json:stage",
            repo_root=root,
            firewall_stage=stage,
            sha_cache=sha_cache,
            accessed_inputs=accessed_inputs,
        )

    return _ReportInputs(
        entries, cand_by_id, accessed_inputs,
        (t1_rows, t2_rows, t3_rows, t4_rows, t5_rows),
        (t1_inputs, t2_inputs, t3_inputs, t4_inputs, t5_inputs),
        (fig1_inputs, fig2_inputs), m6_metrics_df,
    )


def _render_report(
    entries: Dict[str, Dict[str, Any]], cand_by_id: Mapping[str, Mapping[str, Any]],
) -> Tuple[str, List[Dict[str, Any]]]:
    """Render Markdown and record each binding's narrative positions."""
    md_lines: List[str] = [
        "# CRLM V2.7 Final Programmatic Integrity & Scientific Summary Report (`M8`)",
        "",
        "> Every numeric, threshold, boundary note, and categorical metric in this report is programmatically bound",
        "> to its frozen upstream source artifact and SHA-256 digest in `final_metrics_key_value_ledger.json`.",
        "> Any post-hoc manual edit, marker deletion, or tag swap triggers `verify_v2_integrity.py` failure.",
        "",
        "## 1. Executive Provenance, Development Concentration & Freeze Summary",
        "",
    ]
    if "config.n_cohorts" in entries:
        md_lines.append(f"- **Configured Cohorts (`datasets_v2.yaml`)**: {_bind_narrative(entries, 'config.n_cohorts')}")
    md_lines.extend(
        [
            f"- **M5 Freeze Lock Stage**: {_bind_narrative(entries, 'm5.freeze_lock_stage')}",
            f"- **M5 Frozen Artifact Digests Locked**: {_bind_narrative(entries, 'm5.n_frozen_artifacts')}",
            f"- **M5 Nominated Candidate Family Size (`M_cand`)**: {_bind_narrative(entries, 'm5.m_cand')}",
            f"- **M5 Frozen L-R Family Size (`|F_LR|`)**: {_bind_narrative(entries, 'm5.n_frozen_lr_axes')}",
        ]
    )
    if "m0.recommended_route" in entries:
        md_lines.extend(
            [
                f"- **M0 External Feasibility Route**: {_bind_narrative(entries, 'm0.recommended_route')}",
                f"- **M0 Level-1 Structurally Reachable**: {_bind_narrative(entries, 'm0.level1_structurally_reachable')}",
                f"- **M0 Ext-E1 Combined Max Tumor Pairs**: {_bind_narrative(entries, 'm0.ext_e1_combined_n_pair_max')}",
                f"- **M0 Ext-E1 Combined Max Quartets**: {_bind_narrative(entries, 'm0.ext_e1_combined_n_quartet_max')}",
            ]
        )
    if "m0.pascient_status" in entries:
        md_lines.append(f"- **PaSCient Public Weight Availability**: {_bind_narrative(entries, 'm0.pascient_status')}")
    if "m1.n_dev_donors" in entries:
        md_lines.extend(
            [
                f"- **M1 Development Donors / Libraries**: {_bind_narrative(entries, 'm1.n_dev_donors')} / {_bind_narrative(entries, 'm1.n_dev_libraries')}",
                f"- **M1 Development Clinical Tumor Pairs / Quartets**: {_bind_narrative(entries, 'm1.n_dev_tumor_pairs')} / {_bind_narrative(entries, 'm1.n_dev_quartets_clinical')}",
            ]
        )

    # P1-8: Explicit historical sampling (10/11) & author-labeled myeloid >=50 (5/6) disclosure separate from M2 Kleene counts!
    if "config.gse164522_sampling_quartet_donors" in entries:
        hist_parts = [
            f"clinical four-tissue sampling quartet donors {_bind_narrative(entries, 'config.gse164522_sampling_quartet_donors')} / {_bind_narrative(entries, 'config.all_dev_sampling_quartet_donors')}"
        ]
        if "config.gse164522_legacy_author_myeloid_quartets" in entries:
            hist_parts.append(
                f"historical author-labeled myeloid at-least-fifty-cell reference quartets {_bind_narrative(entries, 'config.gse164522_legacy_author_myeloid_quartets')} / {_bind_narrative(entries, 'config.all_dev_legacy_author_myeloid_quartets')}"
            )
        md_lines.append(
            "- **Development Four-Tissue Sampling & Historical Reference Concentration (`GSE164522` vs `ALL_DEV`)**: "
            + ", ".join(hist_parts)
            + "."
        )
    if "m2.tnk.all_dev_n_quartet" in entries:
        md_lines.append(
            "- **M2 Current Frozen Kleene Gate Quartet Eligibility (`GSE164522_ONLY` vs `ALL_DEV`)**: "
            f"`T_NK` quartets {_bind_narrative(entries, 'm2.tnk.gse164522_n_quartet')} / {_bind_narrative(entries, 'm2.tnk.all_dev_n_quartet')} "
            f"(pairs {_bind_narrative(entries, 'm2.tnk.all_dev_n_pair')}), "
            f"`Myeloid` quartets {_bind_narrative(entries, 'm2.myeloid.gse164522_n_quartet')} / {_bind_narrative(entries, 'm2.myeloid.all_dev_n_quartet')} "
            f"(pairs {_bind_narrative(entries, 'm2.myeloid.all_dev_n_pair')}), "
            f"`B_Plasma` quartets {_bind_narrative(entries, 'm2.b_plasma.gse164522_n_quartet')} / {_bind_narrative(entries, 'm2.b_plasma.all_dev_n_quartet')} "
            f"(pairs {_bind_narrative(entries, 'm2.b_plasma.all_dev_n_pair')})."
        )

    # P1-6: Render M3 consensus program discovery & housekeeping panel status independently across actual M3 schema!
    m3_disc_parts: List[str] = []
    if "m3.n_stable_programs_total" in entries:
        m3_disc_parts.append(f"total stable programs {_bind_narrative(entries, 'm3.n_stable_programs_total')}")
    elif "m3.n_stable_programs" in entries:
        m3_disc_parts.append(f"stable programs {_bind_narrative(entries, 'm3.n_stable_programs')}")
    if all(k in entries for k in ("m3.stable.tnk", "m3.stable.myeloid", "m3.stable.b_plasma")):
        m3_disc_parts.append(
            f"stable by lineage (`T_NK` {_bind_narrative(entries, 'm3.stable.tnk')}, "
            f"`Myeloid` {_bind_narrative(entries, 'm3.stable.myeloid')}, "
            f"`B_Plasma` {_bind_narrative(entries, 'm3.stable.b_plasma')})"
        )
    if "m3.n_bound_programs_total" in entries:
        m3_disc_parts.append(f"total bound programs {_bind_narrative(entries, 'm3.n_bound_programs_total')}")
    elif "m3.n_bound_programs" in entries:
        m3_disc_parts.append(f"bound programs {_bind_narrative(entries, 'm3.n_bound_programs')}")
    if all(k in entries for k in ("m3.bound.tnk", "m3.bound.myeloid", "m3.bound.b_plasma")):
        m3_disc_parts.append(
            f"bound by lineage (`T_NK` {_bind_narrative(entries, 'm3.bound.tnk')}, "
            f"`Myeloid` {_bind_narrative(entries, 'm3.bound.myeloid')}, "
            f"`B_Plasma` {_bind_narrative(entries, 'm3.bound.b_plasma')})"
        )
    if m3_disc_parts:
        md_lines.append(f"- **M3 Consensus Program Discovery**: {', '.join(m3_disc_parts)}")
    if "m3.hk_panel_status" in entries:
        hk_tail = (
            f" (selected reference panel genes {_bind_narrative(entries, 'm3.n_hk200_genes')})"
            if "m3.n_hk200_genes" in entries
            else ""
        )
        md_lines.append(f"- **M3 Reference Housekeeping Panel Status**: {_bind_narrative(entries, 'm3.hk_panel_status')}{hk_tail}")

    if "m4.tier1_n_outer_predictions" in entries:
        md_lines.append(f"- **M4 Tier-1 Outer-Fold Predictions**: {_bind_narrative(entries, 'm4.tier1_n_outer_predictions')}")
    if "m4.tier2_n_combined_predictions" in entries:
        md_lines.append(f"- **M4 Tier-2 Combined Baseline Predictions**: {_bind_narrative(entries, 'm4.tier2_n_combined_predictions')}")

    md_lines.extend(["", "## 2. External Confirmation, Decomposition & Mechanism Summary (`M6`–`M7`)", ""])
    if "m6.n_adjudications" in entries:
        md_lines.extend(
            [
                f"- **M6 External Adjudications Completed**: {_bind_narrative(entries, 'm6.n_adjudications')}",
                f"- **M6 External Prediction Rows**: {_bind_narrative(entries, 'm6.n_external_prediction_rows')}",
                f"- **M6 Spatial Cohort `GSE335552` Strictly Excluded**: {_bind_narrative(entries, 'm6.gse335552_strictly_excluded')}",
            ]
        )
    if "m6.waterfall_n_rows" in entries:
        md_lines.append(f"- **M6 Branched Waterfall Rows (`table_03`)**: {_bind_narrative(entries, 'm6.waterfall_n_rows')}")
    if "m6.eight_dim_n_rows" in entries:
        md_lines.append(f"- **M6 Eight-Dimension Metric Rows**: {_bind_narrative(entries, 'm6.eight_dim_n_rows')}")
    if "m6.n_c1_c3_comparisons" in entries:
        md_lines.append(f"- **M6 Method Comparisons (`C1/C3`)**: {_bind_narrative(entries, 'm6.n_c1_c3_comparisons')}")
    if "m6.n_c2_comparisons" in entries:
        md_lines.append(f"- **M6 Normal Specificity Comparisons (`C2`)**: {_bind_narrative(entries, 'm6.n_c2_comparisons')}")
    if "m6.subpop_decomp_n_rows" in entries:
        md_lines.append(
            f"- **M6 External Fine-Subpopulation State/Composition Decomposition Rows (`table_03`)**: "
            f"{_bind_narrative(entries, 'm6.subpop_decomp_n_rows')}"
        )

    for cid, c_rec in sorted(cand_by_id.items()):
        sub_key = f"m5.cand_{cid}.subpop_enum"
        note_key = f"m5.cand_{cid}.scientific_boundary_note"
        ev_key = f"m6.cand_{cid}.evidence_level"
        p_key = f"m6.cand_{cid}.f1_holm_p"
        dec_key = f"m6.cand_{cid}.subpop_decomp_rows"

        parts = [f"scope {_bind_narrative(entries, sub_key)}"]
        if ev_key in entries:
            parts.append(f"external adjudication {_bind_narrative(entries, ev_key)}")
        if p_key in entries:
            parts.append(f"Holm `F1` `p` {_bind_narrative(entries, p_key)}")
        is_all = bool(c_rec.get("is_lineage_all", str(c_rec.get("subpop_enum", "")).startswith("All_")))
        caveat = ""
        if is_all:
            if dec_key in entries:
                dec_cnt_val = int(entries[dec_key]["value"] or 0)
                dec_tok = _bind_narrative(entries, dec_key)
                if dec_cnt_val > 0:
                    caveat = (
                        f" (`All_<Lineage>` endpoint: may reflect internal subpopulation composition shifts, "
                        f"within-subpopulation state shifts, or both; `table_03` provides {dec_tok} evaluable "
                        f"fine-subpopulation decomposition row(s) for this candidate)"
                    )
                else:
                    caveat = (
                        f" (`All_<Lineage>` endpoint: may reflect internal subpopulation composition shifts, "
                        f"within-subpopulation state shifts, or both; `table_03` contains {dec_tok} evaluable "
                        f"fine-subpopulation decomposition rows for this candidate, leaving internal composition "
                        f"vs state contributions unresolved)"
                    )
            else:
                caveat = (
                    " (`All_<Lineage>` endpoint: may reflect internal subpopulation composition shifts, "
                    "within-subpopulation state shifts, or both; fine-subpopulation decomposition unavailable)"
                )
        md_lines.append(
            f"- **Candidate `{cid}` Summary & Boundary Note**: {', '.join(parts)}{caveat}; "
            f"boundary note: {_bind_narrative(entries, note_key)}"
        )

    if "m7.stage" in entries:
        md_lines.append(f"- **M7 Execution Stage Tag**: {_bind_narrative(entries, 'm7.stage')}")
    if "m7.pathway.explicit_background_size" in entries:
        ora_fdr_tok = (
            f"FDR < {_bind_narrative(entries, 'm7.pathway.fdr_threshold')}"
            if "m7.pathway.fdr_threshold" in entries
            else "`FDR` threshold"
        )
        gsea_fdr_tok = (
            f"FDR < {_bind_narrative(entries, 'm7.pathway.fdr_threshold')}"
            if "m7.pathway.fdr_threshold" in entries
            else "`FDR` threshold"
        )
        md_lines.extend(
            [
                f"- **M7 Pathway Explicit `G_gate` Background Size**: {_bind_narrative(entries, 'm7.pathway.explicit_background_size')}",
                f"- **M7 Pathway Evidence Layer**: {_bind_narrative(entries, 'm7.pathway.evidence_layer')}",
                f"- **M7 ORA Significant ({ora_fdr_tok})**: {_bind_narrative(entries, 'm7.pathway.n_ora_significant_fdr05')}",
                f"- **M7 Pre-Ranked GSEA Significant ({gsea_fdr_tok})**: {_bind_narrative(entries, 'm7.pathway.n_gsea_significant_fdr05')}",
            ]
        )
    if "m7.liana.status" in entries:
        lr_fdr_tok = (
            f"FDR < {_bind_narrative(entries, 'm7.liana.fdr_threshold')}"
            if "m7.liana.fdr_threshold" in entries
            else "`FDR` threshold"
        )
        md_lines.extend(
            [
                f"- **M7 Frozen-Family LIANA+ Status**: {_bind_narrative(entries, 'm7.liana.status')}",
                f"- **M7 LIANA+ Frozen Axes / Estimable / Significant ({lr_fdr_tok})**: "
                f"{_bind_narrative(entries, 'm7.liana.n_frozen_axes')} / {_bind_narrative(entries, 'm7.liana.n_estimable_axes')} / {_bind_narrative(entries, 'm7.liana.n_significant_fdr05')}",
                f"- **M7 LIANA+ Single-Library Fallback Prohibited in Main**: {_bind_narrative(entries, 'm7.liana.single_lib_fallback_prohibited')}",
            ]
        )
    if "m7.spatial.proxy_mask_name" in entries:
        md_lines.extend(
            [
                f"- **M7 `GSE335552` Xenium Slides Loaded**: {_bind_narrative(entries, 'm7.spatial.n_slides_loaded')}",
                f"- **M7 Disjoint Tile-Swap Slide-Axis Tests Executed**: {_bind_narrative(entries, 'm7.spatial.n_disjoint_slide_axis_tests')}",
            ]
        )
        if "m7.spatial.n_disjoint_unique_axes_tested" in entries:
            md_lines.append(
                f"- **M7 Disjoint Unique Axes Tested**: {_bind_narrative(entries, 'm7.spatial.n_disjoint_unique_axes_tested')}"
            )
        md_lines.extend(
            [
                f"- **M7 Homotypic/Nested Descriptive Ring Rows (No Permutation)**: {_bind_narrative(entries, 'm7.spatial.n_homotypic_ring_rows')}",
                f"- **M7 Occupancy Mask Designation**: {_bind_narrative(entries, 'm7.spatial.proxy_mask_name')} "
                "(coarse grid cell-occupancy proxy support only; does not claim microscopic necrosis absence without co-registered histology)",
            ]
        )
        if "m7.spatial.hepatocyte_roi_status" in entries:
            md_lines.append(
                f"- **M7 Hepatocyte Parenchyma Marker Audit (`ALB/ASGR1/TTR`)**: status "
                f"{_bind_narrative(entries, 'm7.spatial.hepatocyte_roi_status')} "
                f"(measured hepatocyte markers: {_bind_narrative(entries, 'm7.spatial.n_hepatocyte_markers_measured')})"
            )
        if "m7.spatial.m131n_epcam_disclosure_flag" in entries:
            md_lines.append(
                f"- **M7 Adjacent Normal Liver (`M131N`) `EPCAM+` Cholangiocyte Disclosure**: active "
                f"{_bind_narrative(entries, 'm7.spatial.m131n_epcam_disclosure_flag')} — "
                f"{_bind_narrative(entries, 'm7.spatial.m131n_epcam_disclosure_note')}"
            )
    if "m7.wetlab.status" in entries:
        md_lines.extend(
            [
                f"- **M7 Falsifiable Wet-Lab Protocols Status**: {_bind_narrative(entries, 'm7.wetlab.status')}",
                f"- **M7 Wet-Lab Protocols Generated**: {_bind_narrative(entries, 'm7.wetlab.n_protocols_generated')}",
            ]
        )

    # Record exact contextual bullet-header -> ordered key slots BEFORE appending Section 4 registry (`P1-5`)!
    narrative_slot_order: List[Dict[str, Any]] = []
    for raw_ln in md_lines:
        m_bul = BULLET_HEADER_REGEX.match(raw_ln.strip())
        if not m_bul:
            continue
        raw_hdr = m_bul.group(1)
        hdr_clean = KV_BINDING_REGEX.sub(lambda mo: f"@{mo.group(2)}", raw_hdr)
        line_keys = [mk for _vis, mk in KV_BINDING_REGEX.findall(raw_ln)]
        narrative_slot_order.append({"bullet_header": hdr_clean, "keys": line_keys})
        for slot_i, mk in enumerate(line_keys):
            if mk in entries:
                entries[mk]["expected_narrative_slots"].append(
                    {"bullet_header": hdr_clean, "slot_index": int(slot_i)}
                )

    md_lines.extend(
        [
            "",
            "## 3. Programmatic Tables & Figures Index",
            "",
            "- `tables/table_01_cohort_contracts_and_m0_feasibility.csv`",
            "- `tables/table_02_m4_dev_benchmark_summary.csv`",
            "- `tables/table_03_m5_m6_candidate_adjudication_and_waterfall.csv`",
            "- `tables/table_04_m6_method_comparisons_c1_c2_c3.csv`",
            "- `tables/table_05_m7_mechanism_pathway_lr_spatial_summary.csv`",
            "- `figures/fig_01_external_metrics_overview.png`",
            "- `figures/fig_02_candidate_waterfall_and_mechanism.png`",
            "",
            REPORT_REGISTRY_HEADER,
            "",
            "| Key | Bound Value | Stage | Source Artifact | Source Locator | SHA-256 Prefix |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for k in sorted(entries.keys()):
        rec = entries[k]
        rec["expected_total_occurrences"] = int(rec["expected_narrative_occurrences"]) + 1
        md_lines.append(
            f"| `{k}` | {_bind_registry(entries, k)} | `{rec['stage']}` | `{rec['source_artifact']}` | "
            f"`{rec['source_locator']}` | `{rec['source_sha256'][:12]}` |"
        )
    md_lines.append("")

    return "\n".join(md_lines), narrative_slot_order


def build_m8_tables_figures_and_report(
    repo_root: Path,
    *,
    stage: str = "M7_M8",
    output_dir: Optional[Path] = None,
    m7_dir: Optional[Path] = None,
    m6_dir: Optional[Path] = None,
    m5_dir: Optional[Path] = None,
    require_complete_m6_m7: Optional[bool] = None,
    allow_non_canonical_test_overrides: bool = False,
) -> M8ReportBuildResult:
    """Build 100% programmatic M8 tables, figures, key-value ledger, and Markdown report."""
    root = repo_root.resolve()

    # P0-4: Enforce OS stage sandbox + cryptographic M5 FREEZE_LOCK verification BEFORE any file writes/reads!
    assert_stage_sandbox_active("M7_M8", repo_root=root)
    if stage != "M7_M8":
        raise ValueError("M8 report building requires stage='M7_M8'.")
    validate_freeze_lock(root)

    canonical_out_dir = (root / "artifacts" / "m8").resolve()
    out_dir = (output_dir or canonical_out_dir).resolve()
    if not out_dir.is_relative_to(root):
        raise ValueError(f"M8 output_dir must reside inside repo_root={root}, got {out_dir}")

    # P0-4: Protect canonical `artifacts/m8` AND all descendants (`artifacts/m8/...`)!
    is_canonical_out = out_dir == canonical_out_dir or out_dir.is_relative_to(canonical_out_dir)
    canon_m5 = (root / "artifacts" / "m5").resolve()
    canon_m6 = (root / "artifacts" / "m6").resolve()
    canon_m7 = (root / "artifacts" / "m7").resolve()
    dir_m5 = (m5_dir or canon_m5).resolve()
    dir_m6 = (m6_dir or canon_m6).resolve()
    dir_m7 = (m7_dir or canon_m7).resolve()
    for label, d_p in (("m5_dir", dir_m5), ("m6_dir", dir_m6), ("m7_dir", dir_m7)):
        if not d_p.is_relative_to(root):
            raise ValueError(f"M8 {label} must reside inside repo_root={root}, got {d_p}")

    active_overrides: List[str] = []
    if allow_non_canonical_test_overrides:
        active_overrides.append("allow_non_canonical_test_overrides=True")
    if dir_m5 != canon_m5:
        active_overrides.append("custom_m5_dir")
    if dir_m6 != canon_m6:
        active_overrides.append("custom_m6_dir")
    if dir_m7 != canon_m7:
        active_overrides.append("custom_m7_dir")
    if require_complete_m6_m7 is False:
        active_overrides.append("require_complete_m6_m7=False")

    if is_canonical_out:
        if active_overrides:
            raise ValueError(
                f"Canonical M8 destination '{out_dir}' (under '{canonical_out_dir}') refuses non-canonical "
                f"overrides {active_overrides}."
            )
        eff_require_complete = True
    else:
        if active_overrides and not allow_non_canonical_test_overrides and require_complete_m6_m7 is not False:
            raise ValueError(
                f"Non-canonical M8 builder overrides {active_overrides} require allow_non_canonical_test_overrides=True."
            )
        eff_require_complete = bool(require_complete_m6_m7) if require_complete_m6_m7 is not None else (not bool(allow_non_canonical_test_overrides))

    if dir_m5 != canon_m5:
        _verify_custom_m5_dir_lock(dir_m5, stage=stage, repo_root=root)

    tables_dir = (out_dir / "tables").resolve()
    figures_dir = (out_dir / "figures").resolve()
    if not tables_dir.is_relative_to(out_dir) or not figures_dir.is_relative_to(out_dir):
        raise ValueError("M8 tables/figures subdirectories escape output_dir.")
    validate_path_access(out_dir, stage=stage, mode="w", repo_root=root)
    validate_path_access(tables_dir, stage=stage, mode="w", repo_root=root)
    validate_path_access(figures_dir, stage=stage, mode="w", repo_root=root)
    out_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # P1-7 & P1-4: Enforce complete stage prerequisites (incl. M4 Tier-1/Tier-2, M6 decomposition, all 14 M7 outputs)
    if eff_require_complete:
        req_upstream: List[Path] = [
            root / "configs" / "datasets_v2.yaml",
            dir_m5 / "FREEZE_LOCK.json",
            dir_m5 / "nominated_candidates.json",
            dir_m5 / "frozen_lr_family.json",
            dir_m6 / "m6_summary_report.json",
            dir_m6 / "m6_candidate_evidence_adjudication.json",
            dir_m6 / "m6_branched_waterfall.csv",
            dir_m6 / "m6_external_subpop_decomposition.csv",
            dir_m6 / "m6_eight_dim_metrics.csv",
            *[dir_m7 / rel_m7 for rel_m7 in EXPECTED_M7_REL_DELIVERABLES],
        ]
        if is_canonical_out:
            req_upstream.extend(
                [
                    root / "artifacts" / "m0" / "external_feasibility_gate.json",
                    root / "artifacts" / "m0" / "pascient_availability.json",
                    root / "artifacts" / "m1" / "donor_splits.json",
                    root / "artifacts" / "m2" / "donor_pair_quartet_counts.csv",
                    root / "artifacts" / "m3" / "m3_summary_report.json",
                    root / "artifacts" / "m3" / "m3_discovered_programs.json",
                    root / "artifacts" / "m4" / "tier1" / "tier1_summary_report.json",
                    root / "artifacts" / "m4" / "tier2" / "tier2_summary_report.json",
                    dir_m6 / "m6_c1_c3_comparisons.json",
                    dir_m6 / "m6_c2_normal_fp_comparisons.csv",
                ]
            )
        for req_p in req_upstream:
            if not req_p.is_file():
                raise FileNotFoundError(f"Mandatory upstream artifact missing for M8 closure: {req_p}")

    report_inputs = _collect_report_inputs(root, stage=stage, m5_dir=dir_m5, m6_dir=dir_m6, m7_dir=dir_m7)
    entries = report_inputs.entries
    t1_rows, t2_rows, t3_rows, t4_rows, t5_rows = report_inputs.table_rows
    t1_inputs, t2_inputs, t3_inputs, t4_inputs, t5_inputs = report_inputs.table_inputs
    fig1_inputs, fig2_inputs = report_inputs.figure_inputs

    # 6. Write 5 programmatic tables
    t1_p = _write_csv_guarded(
        pd.DataFrame(t1_rows) if t1_rows else pd.DataFrame(columns=["section", "metric_name", "metric_value", "n_pairs", "n_quartets"]),
        tables_dir / "table_01_cohort_contracts_and_m0_feasibility.csv",
        stage=stage,
        repo_root=root,
    )
    t2_p = _write_csv_guarded(
        pd.DataFrame(t2_rows) if t2_rows else pd.DataFrame(columns=["tier", "model_name"]),
        tables_dir / "table_02_m4_dev_benchmark_summary.csv",
        stage=stage,
        repo_root=root,
    )
    t3_p = _write_csv_guarded(
        pd.DataFrame(t3_rows) if t3_rows else pd.DataFrame(columns=["record_type", "candidate_id", "evidence_level", "f1_holm_p", "f2_status"]),
        tables_dir / "table_03_m5_m6_candidate_adjudication_and_waterfall.csv",
        stage=stage,
        repo_root=root,
    )
    t4_p = _write_csv_guarded(
        pd.DataFrame(t4_rows) if t4_rows else pd.DataFrame(columns=["comparison_type"]),
        tables_dir / "table_04_m6_method_comparisons_c1_c2_c3.csv",
        stage=stage,
        repo_root=root,
    )
    t5_p = _write_csv_guarded(
        pd.DataFrame(t5_rows) if t5_rows else pd.DataFrame(columns=["module", "metric_primary", "metric_secondary", "status_or_layer"]),
        tables_dir / "table_05_m7_mechanism_pathway_lr_spatial_summary.csv",
        stage=stage,
        repo_root=root,
    )
    table_paths = (t1_p, t2_p, t3_p, t4_p, t5_p)

    # 7. Generate 2 programmatic figures
    fig1_p = _plot_external_metrics_overview(
        report_inputs.external_metrics,
        figures_dir / "fig_01_external_metrics_overview.png",
        stage=stage,
        repo_root=root,
    )
    fig2_p = _plot_mechanism_and_candidate_summary(
        n_candidates=int(entries["m5.m_cand"]["value"] or 0),
        n_ora_sig=int(entries.get("m7.pathway.n_ora_significant_fdr05", {}).get("value") or 0),
        n_gsea_sig=int(entries.get("m7.pathway.n_gsea_significant_fdr05", {}).get("value") or 0),
        n_lr_frozen=int(entries["m5.n_frozen_lr_axes"]["value"] or 0),
        n_lr_sig=int(entries.get("m7.liana.n_significant_fdr05", {}).get("value") or 0),
        n_spatial_slide_axis_tests=int(entries.get("m7.spatial.n_disjoint_slide_axis_tests", {}).get("value") or 0),
        n_wetlab_protocols=int(entries.get("m7.wetlab.n_protocols_generated", {}).get("value") or 0),
        out_png=figures_dir / "fig_02_candidate_waterfall_and_mechanism.png",
        stage=stage,
        repo_root=root,
    )
    figure_paths = (fig1_p, fig2_p)

    # 8. Render 100% key-bound CRLM_V2_FINAL_REPORT.md FIRST so exact narrative slot positions & counts
    #    are sealed into `final_metrics_key_value_ledger.json`!
    report_markdown, narrative_slot_order = _render_report(entries, report_inputs.candidates)
    ledger_payload = {
        "schema_version": "2.7.0",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "binding_syntax": "`{formatted}`<!-- @kv:{key} -->",
        "n_bound_keys": len(entries),
        "narrative_bullet_slot_order": narrative_slot_order,
        "entries": dict(sorted(entries.items())),
    }
    ledger_path = validate_path_access(
        out_dir / "final_metrics_key_value_ledger.json", stage=stage, mode="w", repo_root=root
    )
    with guarded_open(ledger_path, "w", stage=stage, repo_root=root, encoding="utf-8") as fh:
        json.dump(ledger_payload, fh, indent=2, sort_keys=True)
        fh.write("\n")

    report_path = validate_path_access(
        out_dir / "CRLM_V2_FINAL_REPORT.md", stage=stage, mode="w", repo_root=root
    )
    with guarded_open(report_path, "w", stage=stage, repo_root=root, encoding="utf-8") as fh:
        fh.write(report_markdown)

    lock_p = (dir_m5 / "FREEZE_LOCK.json").resolve()
    m6_sum_p = (dir_m6 / "m6_summary_report.json").resolve()
    fallback_lock = (lock_p,)
    fallback_m6 = (m6_sum_p,) if m6_sum_p.is_file() else fallback_lock
    all_sorted_inputs = tuple(sorted(report_inputs.accessed_paths | {lock_p}))
    inputs_by_artifact: Dict[Path, Tuple[Path, ...]] = {
        t1_p.resolve(): tuple(sorted(t1_inputs)) if t1_inputs else fallback_lock,
        t2_p.resolve(): tuple(sorted(t2_inputs)) if t2_inputs else fallback_lock,
        t3_p.resolve(): tuple(sorted(t3_inputs)) if t3_inputs else fallback_lock,
        t4_p.resolve(): tuple(sorted(t4_inputs)) if t4_inputs else fallback_m6,
        t5_p.resolve(): tuple(sorted(t5_inputs)) if t5_inputs else fallback_lock,
        fig1_p.resolve(): tuple(sorted(fig1_inputs)) if fig1_inputs else fallback_m6,
        fig2_p.resolve(): tuple(sorted(fig2_inputs)) if fig2_inputs else fallback_lock,
        ledger_path.resolve(): all_sorted_inputs,
        report_path.resolve(): tuple(
            sorted({*all_sorted_inputs, *(p.resolve() for p in table_paths), *(p.resolve() for p in figure_paths), ledger_path.resolve()})
        ),
    }

    return M8ReportBuildResult(
        output_dir=out_dir,
        ledger_json_path=ledger_path,
        report_md_path=report_path,
        table_paths=table_paths,
        figure_paths=figure_paths,
        input_artifact_paths=all_sorted_inputs,
        inputs_by_artifact=inputs_by_artifact,
        n_bound_keys=len(entries),
    )


__all__ = [
    "BULLET_HEADER_REGEX",
    "EXPECTED_M7_REL_DELIVERABLES",
    "EXPECTED_M8_BUILDER_REL_DELIVERABLES",
    "EXPECTED_M8_REL_DELIVERABLES",
    "KV_BINDING_REGEX",
    "M8ReportBuildResult",
    "REPORT_REGISTRY_HEADER",
    "build_m8_tables_figures_and_report",
    "extract_locator_value",
    "format_bound_value",
    "prepare_external_overview_panel_series",
]

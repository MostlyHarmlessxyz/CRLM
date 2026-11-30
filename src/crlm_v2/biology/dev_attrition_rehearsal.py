"""M3 Dev 5-Level Full-Gate Attrition Rehearsal, M4 Model-Attribution NES Linkage, and Ranking Preview.

Implements V2.7 Master Specification §2.1.2, §2.2 item 1, and Part 03 §4 item 3:
1. Rehearses the exact 5-level confirmatory waterfall on Dev (`ALL_DEV`, `GSE245552`, `GSE164522`):
     Level 1 (Clinical upper bound) -> Level 2 (Traceable donors) ->
     Level 3 (Pure lineage >= 50 cells) -> Level 4 (Target subpop >= 20 cells AND complete frozen denom) ->
     Level 5A (F1 Tumor Pairs: n_pair, n_tie, n_nontie m, concordance) &
     Level 5B (F2 Complete Quartets: ties 100% retained, sum D_T, sum |D_N|, bg_ratio, Z_Q).
   Also outputs empirical single-tissue attrition `eta_hat` feeding M5's 2D power simulator.
2. Computes deterministic pre-ranked GSEA NES linkage (`|NES_model_attr|`) against M4 outer
   gene attributions (supporting both Tier-1 `tier1_gene_attributions.parquet` and optional
   Tier-2 `tier2_gene_attributions.parquet`), strictly seeded with
   `make_numpy_rng("fgsea", lineage, program_id)` per `configs/rng_adapters.yaml`.
3. Evaluates `known_225857_lit_dir` from static `configs/static_exposure_ledger.json` via
   `guarded_open` (ZERO eager module-level file reads!).
4. Computes Master §2.1.2 within-lineage candidate ranking preview (`Z_Q(Q_shared)` when
   `|Q_shared| >= 5`, else `|NES_model_attr|`, tie-broken by lexicographic `program_id`).
"""

from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from crlm_v2.biology.program_discovery_nmf import (
    DEV_MAX_BG_RATIO,
    DiscoveredStableProgram,
    SCOPE_MIN_SHARED_QUARTETS,
    SCOPE_STATUS_BOUND,
    ScopeBindingResult,
    ScopeDevEvaluation,
    TIE_TOL,
    compute_z_q,
)
from crlm_v2.biology.reference_panel_hk import (
    CONF_SCORE_NE_INCOMPLETE_PANEL,
    CONF_SCORE_NE_LOW_SUBPOP,
    CONF_SCORE_NE_UNMEASURABLE_SUBPOP,
    CONF_SCORE_NE_ZERO_DENOM,
    CONF_SCORE_OK,
    ConfirmatoryLesionScore,
    HK_STATUS_INSUFFICIENT,
    _extract_linear_subset_matrix,
    aggregate_confirmatory_scores_by_patient,
    score_confirmatory_program_lesion,
)
from crlm_v2.biology.subpop_spec import (
    BagSubpopEvaluation,
    CANONICAL_LINEAGES,
    CANONICAL_SUBPOP_ENUMS,
    SUBPOP_MEASURABLE,
    get_priority_rank,
    get_subpop_scientific_boundary_note,
    is_lineage_all_scope,
)
from crlm_v2.encoders.fold_pca import BagExpressionInput
from crlm_v2.infra.determinism import make_numpy_rng
from crlm_v2.infra.firewall import guarded_open, validate_path_access


NES_STATUS_OK = "OK"
NES_STATUS_MISSING_OR_INCOMPLETE = "MISSING_OR_INCOMPLETE_ATTRIBUTIONS"
NES_STATUS_NO_GENE_OVERLAP = "NO_PROGRAM_GENE_OVERLAP"
CANONICAL_JOINTDEV_OUTER_FOLDS: Tuple[str, ...] = (
    "outer_0",
    "outer_1",
    "outer_2",
    "outer_3",
    "outer_4",
)
F2_MIN_QUARTETS_CONFIRMATORY: int = 3


DEV_ATTRITION_AUDIT_COLUMNS: Tuple[Tuple[str, str], ...] = (
    ("entry_type", "object"),
    ("cohort_scope", "object"),
    ("lineage", "object"),
    ("program_id", "object"),
    ("subpop_enum", "object"),
    ("priority_rank", "int64"),
    ("is_lineage_all", "bool"),
    ("direction", "int64"),
    ("hk_panel_status", "object"),
    ("level1_clinical_donors", "int64"),
    ("level1_clinical_tumor_pairs", "int64"),
    ("level1_clinical_quartets", "int64"),
    ("level1_clinical_donor_tissues", "int64"),
    ("level1_clinical_lesions", "int64"),
    ("level2_traceable_donors", "int64"),
    ("level2_traceable_tumor_pairs", "int64"),
    ("level2_traceable_quartets", "int64"),
    ("level3_pure_ge50_donor_tissues", "int64"),
    ("level3_pure_ge50_lesions", "int64"),
    ("level3_pure_ge50_tumor_pairs", "int64"),
    ("level3_pure_ge50_quartets", "int64"),
    ("level4_subpop_ge20_full_denom_donor_tissues", "int64"),
    ("level4_subpop_ge20_full_denom_lesions", "int64"),
    ("level4_lesions_subpop_unmeasurable", "int64"),
    ("level4_lesions_subpop_lt20", "int64"),
    ("level4_lesions_incomplete_denom", "int64"),
    ("level4_lesions_zero_denom", "int64"),
    ("level4_tumor_pairs", "int64"),
    ("level4_quartets", "int64"),
    ("level5a_f1_n_pair", "int64"),
    ("level5a_f1_n_tie", "int64"),
    ("level5a_f1_n_nontie_m", "int64"),
    ("level5a_f1_n_concordant", "int64"),
    ("level5a_f1_nontie_concordance", "float64"),
    ("level5b_f2_n_quartet", "int64"),
    ("level5b_f2_n_quartet_gse164522", "int64"),
    ("level5b_f2_n_quartet_gse245552", "int64"),
    ("level5b_f2_sum_D_T", "float64"),
    ("level5b_f2_median_D_T", "float64"),
    ("level5b_f2_frac_dt_gt_abs_dn", "float64"),
    ("level5b_f2_sum_abs_D_N", "float64"),
    ("level5b_f2_bg_ratio", "float64"),
    ("level5b_f2_dev_pass", "bool"),
    ("level5b_f2_z_q", "float64"),
    ("empirical_tissue_survival_rate", "float64"),
    ("empirical_tissue_attrition_eta", "float64"),
    ("empirical_lesion_survival_rate", "float64"),
)

SUBPOP_DECOMPOSITION_COLUMNS: Tuple[Tuple[str, str], ...] = (
    ("program_id", "object"),
    ("lineage", "object"),
    ("bound_scope", "object"),
    ("direction", "int64"),
    ("cohort_scope", "object"),
    ("subpop_enum", "object"),
    ("priority_rank", "int64"),
    ("is_lineage_all", "bool"),
    ("n_donors_prop_pair", "int64"),
    ("mean_prop_PT", "float64"),
    ("mean_prop_LM", "float64"),
    ("mean_prop_NC", "float64"),
    ("mean_prop_NL", "float64"),
    ("mean_delta_prop_LM_minus_PT", "float64"),
    ("mean_delta_prop_NL_minus_NC", "float64"),
    ("n_lesions_state_ok", "int64"),
    ("n_donors_state_pair", "int64"),
    ("n_donors_state_quartet", "int64"),
    ("mean_state_PT", "float64"),
    ("mean_state_LM", "float64"),
    ("mean_state_NC", "float64"),
    ("mean_state_NL", "float64"),
    ("mean_raw_LM_minus_PT_within_subpop", "float64"),
    ("mean_signed_D_T_within_subpop", "float64"),
    ("mean_signed_D_N_within_subpop", "float64"),
    ("bg_ratio_within_subpop", "float64"),
)

PROGRAM_SCOPE_AUDIT_COLUMNS: Tuple[Tuple[str, str], ...] = (
    ("lineage", "object"),
    ("program_id", "object"),
    ("subpop_enum", "object"),
    ("priority_rank", "int64"),
    ("is_lineage_all", "bool"),
    ("is_valid_scope", "bool"),
    ("is_bound_scope", "bool"),
    ("binding_branch", "object"),
    ("fail_reasons", "object"),
    ("direction", "int64"),
    ("dev_paired_mean_raw", "float64"),
    ("mean_245_raw", "float64"),
    ("mean_164_raw", "float64"),
    ("n_pairs_245", "int64"),
    ("n_pairs_164", "int64"),
    ("n_pairs_total", "int64"),
    ("n_nontie_pairs", "int64"),
    ("nontie_concordance", "float64"),
    ("n_quartet_total", "int64"),
    ("n_quartet_164", "int64"),
    ("n_shared_quartet_cap", "int64"),
    ("sum_dt_q", "float64"),
    ("sum_abs_dn_q", "float64"),
    ("bg_ratio_q", "float64"),
    ("z_q_own", "float64"),
    ("z_q_on_shared", "float64"),
    ("rho_depth", "float64"),
    ("rho_ribo", "float64"),
    ("rho_hsp", "float64"),
)


# ---------------------------------------------------------------------------
# M4 Model-Attribution Pre-Ranked GSEA NES Linkage
# ---------------------------------------------------------------------------

def _json_num_full_precision(val: float) -> Optional[float | str]:
    """Serialize IEEE float64 at full precision, mapping NaN -> None and +/-inf -> strings."""
    if math.isnan(val):
        return None
    if math.isinf(val):
        return "+inf" if val > 0 else "-inf"
    return float(val)


@dataclass(frozen=True)
class ProgramAttributionNESResult:
    """Deterministic pre-ranked GSEA NES linkage of a program against M4 outer gene attributions."""

    program_id: str
    lineage: str
    attribution_source: str
    protocol: str
    model_name: str
    representation: str
    score_column: str
    n_ranked_genes: int
    n_program_genes_in_ranked: int
    n_perm: int
    es: float
    nes: float
    abs_nes: float
    p_value: float
    leading_edge_genes: Tuple[str, ...]
    status: str = NES_STATUS_OK
    n_outer_folds_observed: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "program_id": self.program_id,
            "lineage": self.lineage,
            "attribution_source": self.attribution_source,
            "protocol": self.protocol,
            "model_name": self.model_name,
            "representation": self.representation,
            "score_column": self.score_column,
            "status": self.status,
            "n_outer_folds_observed": int(self.n_outer_folds_observed),
            "n_ranked_genes": int(self.n_ranked_genes),
            "n_program_genes_in_ranked": int(self.n_program_genes_in_ranked),
            "n_perm": int(self.n_perm),
            "es": _json_num_full_precision(float(self.es)),
            "nes": _json_num_full_precision(float(self.nes)),
            "abs_nes": _json_num_full_precision(float(self.abs_nes)),
            "p_value": _json_num_full_precision(float(self.p_value)),
            "leading_edge_genes": list(self.leading_edge_genes),
        }


def _collapse_tier2_bag_attributions_to_fold(df2: pd.DataFrame) -> pd.DataFrame:
    """Convert Tier-2 per-bag gene attributions into Tier-1-compatible fold-level `diff_attr_LM_minus_PT`."""
    fold_cols = [
        "protocol",
        "outer_fold",
        "lineage",
        "representation",
        "model_name",
        "gene",
        "mean_gene_weight",
        "mean_attr_LM",
        "mean_attr_PT",
        "diff_attr_LM_minus_PT",
    ]
    if "diff_attr_LM_minus_PT" in df2.columns:
        return df2.copy()

    req_t2_cols = {
        "protocol",
        "outer_fold",
        "lineage",
        "representation",
        "model_name",
        "bag_key",
        "donor_uid",
        "tissue_type",
        "gene",
        "operator_gene_weight",
        "gene_attribution",
    }
    miss_cols = sorted(req_t2_cols - set(df2.columns))
    if miss_cols:
        raise ValueError(f"Tier-2 gene attributions missing required writer columns: {miss_cols}")
    if len(df2) == 0:
        return pd.DataFrame(columns=fold_cols)

    work = df2.copy()
    work["operator_gene_weight"] = pd.to_numeric(work["operator_gene_weight"], errors="coerce").astype(np.float64)
    work["gene_attribution"] = pd.to_numeric(work["gene_attribution"], errors="coerce").astype(np.float64)
    if not (bool(np.all(np.isfinite(work["operator_gene_weight"]))) and bool(np.all(np.isfinite(work["gene_attribution"])))):
        raise ValueError("Tier-2 gene attributions contain non-finite operator_gene_weight or gene_attribution.")

    grp_keys = ["protocol", "outer_fold", "lineage", "representation", "model_name", "gene"]
    merged = (
        work.groupby(grp_keys, sort=True)["operator_gene_weight"]
        .mean()
        .rename("mean_gene_weight")
        .reset_index()
    )
    lm_sub = work[work["tissue_type"].astype(str) == "LM"]
    if len(lm_sub) > 0:
        lm_df = lm_sub.groupby(grp_keys, sort=True)["gene_attribution"].mean().rename("mean_attr_LM").reset_index()
        merged = merged.merge(lm_df, on=grp_keys, how="left")
    else:
        merged["mean_attr_LM"] = 0.0
    pt_sub = work[work["tissue_type"].astype(str) == "PT"]
    if len(pt_sub) > 0:
        pt_df = pt_sub.groupby(grp_keys, sort=True)["gene_attribution"].mean().rename("mean_attr_PT").reset_index()
        merged = merged.merge(pt_df, on=grp_keys, how="left")
    else:
        merged["mean_attr_PT"] = 0.0
    merged["mean_attr_LM"] = merged["mean_attr_LM"].fillna(0.0).astype(np.float64)
    merged["mean_attr_PT"] = merged["mean_attr_PT"].fillna(0.0).astype(np.float64)
    merged["diff_attr_LM_minus_PT"] = merged["mean_attr_LM"] - merged["mean_attr_PT"]
    return merged[fold_cols]


def load_m4_outer_gene_attributions(
    repo_root: Path,
    *,
    stage: str = "M3",
    tier1_attr_rel: str = "artifacts/m4/tier1/tier1_gene_attributions.parquet",
    tier2_attr_rel: str = "artifacts/m4/tier2/tier2_gene_attributions.parquet",
) -> Tuple[pd.DataFrame, List[Path], str]:
    """Load M4 outer gene attributions (supporting both Tier-1 fold-level and Tier-2 per-bag parquets)."""
    root = repo_root.resolve()
    t1_path = (root / tier1_attr_rel).resolve()
    t2_path = (root / tier2_attr_rel).resolve()

    frames: List[pd.DataFrame] = []
    used_paths: List[Path] = []
    sources: List[str] = []

    if t1_path.is_file():
        validate_path_access(t1_path, stage=stage, mode="rb", repo_root=root, compute_sha256=True)
        df1 = pd.read_parquet(t1_path)
        df1["attribution_tier"] = "tier1"
        frames.append(df1)
        used_paths.append(t1_path)
        sources.append("tier1")

    if t2_path.is_file():
        validate_path_access(t2_path, stage=stage, mode="rb", repo_root=root, compute_sha256=True)
        df2_raw = pd.read_parquet(t2_path)
        df2 = _collapse_tier2_bag_attributions_to_fold(df2_raw)
        used_paths.append(t2_path)
        sources.append("tier2")
        if len(df2) > 0:
            df2["attribution_tier"] = "tier2"
            frames.append(df2)

    if not frames:
        raise FileNotFoundError(
            f"No M4 outer gene attributions found at {t1_path} or {t2_path}."
        )

    combined = pd.concat(frames, ignore_index=True)
    dedup_cols = [
        c
        for c in ("protocol", "outer_fold", "lineage", "representation", "model_name", "gene")
        if c in combined.columns
    ]
    if dedup_cols:
        combined = combined.drop_duplicates(subset=dedup_cols, keep="last").reset_index(drop=True)
    return combined, used_paths, "+".join(sources)


def _preranked_es_from_positions(
    hit_positions: np.ndarray,
    abs_weights: np.ndarray,
    n_total: int,
) -> Tuple[float, int]:
    """Compute weighted Subramanian et al. running-sum Enrichment Score and peak index."""
    n_hits = int(hit_positions.size)
    n_miss = n_total - n_hits
    if n_hits == 0 or n_miss <= 0:
        return 0.0, -1

    # Hit positions must be sorted ascending
    order = np.argsort(hit_positions)
    pos_sorted = hit_positions[order]
    w_hits = abs_weights[pos_sorted]
    nr = float(np.sum(w_hits))
    if nr <= 1e-15:
        hit_inc = np.full(n_hits, 1.0 / float(n_hits), dtype=np.float64)
    else:
        hit_inc = w_hits / nr
    miss_step = 1.0 / float(n_miss)

    # Evaluate running sum strictly at each hit arrival (before and after jump — exact extrema!)
    running = 0.0
    prev_pos = -1
    max_pos = 0.0
    min_neg = 0.0
    peak_pos_idx = -1
    peak_neg_idx = -1

    for idx_h in range(n_hits):
        p = int(pos_sorted[idx_h])
        n_misses_before = p - prev_pos - 1
        running -= float(n_misses_before) * miss_step
        if running < min_neg:
            min_neg = running
            peak_neg_idx = p
        running += float(hit_inc[idx_h])
        if running > max_pos:
            max_pos = running
            peak_pos_idx = p
        prev_pos = p

    # Trailing misses bring running sum to 0.0
    if max_pos >= abs(min_neg):
        return float(max_pos), peak_pos_idx
    return float(min_neg), peak_neg_idx


def compute_program_attribution_nes(
    *,
    program_id: str,
    lineage: str,
    program_genes: Sequence[str],
    gene_attributions_df: pd.DataFrame,
    attribution_source: str = "tier1",
    protocol: str = "JointDev_5Fold",
    model_name: str = "PairedBgMIL",
    representation: str = "PCA-32",
    score_column: str = "diff_attr_LM_minus_PT",
    expected_outer_folds: Sequence[str] = CANONICAL_JOINTDEV_OUTER_FOLDS,
    strict_missing_raise: bool = False,
    n_perm: int = 1000,
) -> ProgramAttributionNESResult:
    """Compute deterministic pre-ranked GSEA NES for `program_genes` against M4 outer gene attributions.

    Strictly uses `make_numpy_rng("fgsea", lineage, program_id)` per `configs/rng_adapters.yaml`.
    Strictly enforces exact filtering on `(lineage, protocol, model_name, representation)` and
    complete `expected_outer_folds` coverage (NEVER falls back to unrelated protocols/models or 0.0!).
    """
    required_cols = {
        "protocol",
        "outer_fold",
        "lineage",
        "representation",
        "model_name",
        "gene",
        score_column,
    }
    missing_cols = sorted(required_cols - set(gene_attributions_df.columns))
    if missing_cols:
        raise ValueError(
            f"gene_attributions_df is missing required columns {missing_cols}; "
            f"present={sorted(gene_attributions_df.columns.tolist())}"
        )

    exp_folds_set = {str(f) for f in expected_outer_folds}
    if not exp_folds_set:
        raise ValueError("expected_outer_folds must be non-empty.")

    sub = gene_attributions_df[
        (gene_attributions_df["lineage"].astype(str) == str(lineage))
        & (gene_attributions_df["protocol"].astype(str) == str(protocol))
        & (gene_attributions_df["model_name"].astype(str) == str(model_name))
        & (gene_attributions_df["representation"].astype(str) == str(representation))
    ].copy()

    raw_folds_set = set(sub["outer_fold"].astype(str).tolist())
    sub[score_column] = pd.to_numeric(sub[score_column], errors="coerce").astype(np.float64)
    sub = sub[np.isfinite(sub[score_column])].copy()

    observed_folds = sorted(set(sub["outer_fold"].astype(str).tolist()))
    observed_folds_set = set(observed_folds)
    missing_folds = sorted(exp_folds_set - observed_folds_set)
    unexpected_folds = sorted((raw_folds_set | observed_folds_set) - exp_folds_set)

    if len(sub) == 0 or observed_folds_set != exp_folds_set or raw_folds_set != exp_folds_set:
        msg = (
            f"Missing, incomplete, or unexpected M4 outer gene attributions for lineage={lineage!r}, "
            f"protocol={protocol!r}, model_name={model_name!r}, representation={representation!r}: "
            f"n_finite_rows={len(sub)}, finite_observed_folds={observed_folds}, "
            f"missing_folds={missing_folds}, unexpected_folds={unexpected_folds}."
        )
        if strict_missing_raise:
            raise ValueError(msg)
        return ProgramAttributionNESResult(
            program_id=program_id,
            lineage=lineage,
            attribution_source=attribution_source,
            protocol=protocol,
            model_name=model_name,
            representation=representation,
            score_column=score_column,
            n_ranked_genes=0,
            n_program_genes_in_ranked=0,
            n_perm=int(n_perm),
            es=float("nan"),
            nes=float("nan"),
            abs_nes=float("nan"),
            p_value=float("nan"),
            leading_edge_genes=(),
            status=NES_STATUS_MISSING_OR_INCOMPLETE,
            n_outer_folds_observed=len(observed_folds),
        )

    agg = (
        sub.groupby("gene", sort=True)[score_column]
        .mean()
        .reset_index()
    )
    agg["gene"] = agg["gene"].astype(str)
    agg[score_column] = agg[score_column].astype(np.float64)
    agg = agg[np.isfinite(agg[score_column])].copy()
    # Deterministic ranking: score descending, gene ascending
    agg = agg.sort_values([score_column, "gene"], ascending=[False, True], kind="mergesort").reset_index(drop=True)

    ranked_genes = agg["gene"].tolist()
    n_total = len(ranked_genes)
    abs_scores = np.abs(agg[score_column].to_numpy(dtype=np.float64))

    prog_set = set(str(g) for g in program_genes)
    hit_positions = np.asarray([i for i, g in enumerate(ranked_genes) if g in prog_set], dtype=np.int64)
    n_hits = int(hit_positions.size)

    if n_hits == 0 or n_hits >= n_total:
        msg = (
            f"Non-evaluable GSEA overlap for program={program_id!r} ({lineage}): "
            f"n_hits={n_hits}, n_total={n_total}."
        )
        if strict_missing_raise:
            raise ValueError(msg)
        return ProgramAttributionNESResult(
            program_id=program_id,
            lineage=lineage,
            attribution_source=attribution_source,
            protocol=protocol,
            model_name=model_name,
            representation=representation,
            score_column=score_column,
            n_ranked_genes=n_total,
            n_program_genes_in_ranked=n_hits,
            n_perm=int(n_perm),
            es=float("nan"),
            nes=float("nan"),
            abs_nes=float("nan"),
            p_value=float("nan"),
            leading_edge_genes=(),
            status=NES_STATUS_NO_GENE_OVERLAP,
            n_outer_folds_observed=len(observed_folds),
        )

    es_obs, peak_idx = _preranked_es_from_positions(hit_positions, abs_scores, n_total)
    if es_obs >= 0.0:
        le_genes = tuple(ranked_genes[int(p)] for p in hit_positions if int(p) <= peak_idx)
    else:
        le_genes = tuple(ranked_genes[int(p)] for p in hit_positions if int(p) >= peak_idx)

    rng = make_numpy_rng("fgsea", lineage, program_id)
    n_p = max(1, int(n_perm))
    null_es = np.empty(n_p, dtype=np.float64)
    for b in range(n_p):
        rand_pos = rng.choice(n_total, size=n_hits, replace=False)
        null_es[b], _ = _preranked_es_from_positions(rand_pos, abs_scores, n_total)

    if es_obs >= 0.0:
        pos_null = null_es[null_es > 0.0]
        denom = float(np.mean(pos_null)) if pos_null.size > 0 else float(np.mean(np.abs(null_es)))
    else:
        neg_null = null_es[null_es < 0.0]
        denom = float(np.mean(np.abs(neg_null))) if neg_null.size > 0 else float(np.mean(np.abs(null_es)))

    nes = (es_obs / denom) if denom > 1e-12 else 0.0
    n_extreme = int(np.sum(np.abs(null_es) >= (abs(es_obs) - 1e-15)))
    p_val = float(1 + n_extreme) / float(n_p + 1)

    return ProgramAttributionNESResult(
        program_id=program_id,
        lineage=lineage,
        attribution_source=attribution_source,
        protocol=protocol,
        model_name=model_name,
        representation=representation,
        score_column=score_column,
        n_ranked_genes=n_total,
        n_program_genes_in_ranked=n_hits,
        n_perm=n_p,
        es=float(es_obs),
        nes=float(nes),
        abs_nes=abs(float(nes)),
        p_value=float(p_val),
        leading_edge_genes=le_genes,
        status=NES_STATUS_OK,
        n_outer_folds_observed=len(observed_folds),
    )


# ---------------------------------------------------------------------------
# Static GSE225857 Literature Direction Exposure Check (configs/static_exposure_ledger.json)
# ---------------------------------------------------------------------------

def load_static_exposure_ledger(
    path: str | Path = "configs/static_exposure_ledger.json",
    *,
    stage: str = "M3",
    repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Load `configs/static_exposure_ledger.json` strictly through `guarded_open`."""
    ledger_path = Path(path)
    if not ledger_path.is_absolute() and repo_root is not None:
        ledger_path = repo_root / ledger_path
    with guarded_open(ledger_path, mode="rb", stage=stage, repo_root=repo_root, compute_sha256=True) as fh:
        payload = json.loads(fh.read().decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Malformed static_exposure_ledger.json at {ledger_path}")
    return payload


def check_known_225857_lit_dir(
    *,
    lineage: str,
    top_genes: Sequence[str],
    direction: Optional[int],
    exposure_ledger: Optional[Mapping[str, Any]] = None,
) -> Tuple[bool, str]:
    """Apply conservative `[KNOWN_225857_LIT_DIR]` flag per `configs/static_exposure_ledger.json`."""
    gene_set = set(str(g) for g in top_genes)
    reasons: List[str] = []

    if lineage == "Myeloid":
        if "SPP1" in gene_set:
            reasons.append("Myeloid_SPP1_in_top30(Wang2023_Fig3C_S5D)")
        if "CXCL9" in gene_set and direction == 1:
            reasons.append("Myeloid_CXCL9_dir_pos1(Wang2023_Fig3C)")
    elif lineage == "T_NK":
        if "CXCL13" in gene_set:
            reasons.append("T_NK_CXCL13_in_top30(Wang2023_Fig4CE)")

    if exposure_ledger is not None:
        for entry in exposure_ledger.get("known_literature_directions", []):
            if str(entry.get("lineage")) != lineage:
                continue
            for kg in entry.get("key_genes", []):
                if str(kg) in gene_set and not any(str(kg) in r for r in reasons):
                    reasons.append(f"{lineage}_{kg}_ledger_match")

    return (len(reasons) > 0), ";".join(reasons)


# ---------------------------------------------------------------------------
# Dev 5-Level Full-Gate Attrition Rehearsal Waterfall
# ---------------------------------------------------------------------------

def _donor_tissue_count(info: Mapping[str, Any]) -> int:
    """Count unique clinical `(donor, tissue)` units for a donor summary record."""
    if any(k in info for k in ("has_PT", "has_LM", "has_NC", "has_NL")):
        return sum(1 for k in ("has_PT", "has_LM", "has_NC", "has_NL") if bool(info.get(k, False)))
    if any(k in info for k in ("n_PT", "n_LM", "n_NC", "n_NL")):
        return sum(1 for k in ("n_PT", "n_LM", "n_NC", "n_NL") if int(info.get(k, 0)) > 0)
    if bool(info.get("is_quartet", False)):
        return 4
    if bool(info.get("is_tumor_pair", False)):
        return 2
    return int(info.get("n_libraries", 0))


def _clinical_counts_for_scope(
    donor_summary: Mapping[str, Mapping[str, Any]],
    cohort_scope: str,
) -> Tuple[int, int, int, int, int]:
    """Return `(n_donors, n_tumor_pairs, n_quartets, n_donor_tissues, n_lesions)` for cohort scope."""
    n_donors = 0
    n_pairs = 0
    n_quartets = 0
    n_donor_tissues = 0
    n_lesions = 0
    for _d, info in donor_summary.items():
        if cohort_scope != "ALL_DEV" and str(info.get("cohort_id")) != cohort_scope:
            continue
        n_donors += 1
        if bool(info.get("is_tumor_pair", False)):
            n_pairs += 1
        if bool(info.get("is_quartet", False)):
            n_quartets += 1
        n_donor_tissues += _donor_tissue_count(info)
        n_lesions += int(info.get("n_libraries", 0))
    return n_donors, n_pairs, n_quartets, n_donor_tissues, n_lesions


def _level3_counts_for_scope(
    lineage_bags: Sequence[BagExpressionInput],
    lineage: str,
    cohort_scope: str,
) -> Tuple[int, int, int, int]:
    """Return `(n_eligible_donor_tissues, n_eligible_lesions, n_tumor_pairs, n_quartets)` at Level 3 (`pure >= 50`)."""
    by_donor: Dict[str, set[str]] = {}
    n_lesions = 0
    for b in lineage_bags:
        if b.lineage != lineage or not b.is_eligible:
            continue
        if cohort_scope != "ALL_DEV" and b.cohort_id != cohort_scope:
            continue
        n_lesions += 1
        by_donor.setdefault(b.donor_uid, set()).add(b.tissue_type)

    n_donor_tissues = sum(len(ts) for ts in by_donor.values())
    n_pairs = sum(1 for ts in by_donor.values() if {"PT", "LM"}.issubset(ts))
    n_quartets = sum(1 for ts in by_donor.values() if {"PT", "LM", "NC", "NL"}.issubset(ts))
    return n_donor_tissues, n_lesions, n_pairs, n_quartets


def _build_rehearsal_row_from_lesions(
    *,
    entry_type: str,
    cohort_scope: str,
    lineage: str,
    program_id: str,
    subpop_enum: str,
    priority_rank: int,
    direction: int,
    hk_panel_status: str,
    donor_summary: Mapping[str, Mapping[str, Any]],
    lineage_bags: Sequence[BagExpressionInput],
    lesion_scores: Sequence[ConfirmatoryLesionScore],
) -> Dict[str, Any]:
    l1_don, l1_pair, l1_q, l1_dt, l1_les = _clinical_counts_for_scope(donor_summary, cohort_scope)
    l3_dt, l3_les, l3_pair, l3_q = _level3_counts_for_scope(lineage_bags, lineage, cohort_scope)

    scoped_ls = [
        ls
        for ls in lesion_scores
        if cohort_scope == "ALL_DEV" or ls.cohort_id == cohort_scope
    ]
    l4_ok_ls = [ls for ls in scoped_ls if ls.status == CONF_SCORE_OK]
    n_l4_ok = len(l4_ok_ls)
    n_l4_dt = len({(ls.donor_uid, ls.tissue_type) for ls in l4_ok_ls})
    n_unmeas = sum(1 for ls in scoped_ls if ls.status == CONF_SCORE_NE_UNMEASURABLE_SUBPOP)
    n_lt20 = sum(1 for ls in scoped_ls if ls.status == CONF_SCORE_NE_LOW_SUBPOP)
    n_incomp = sum(1 for ls in scoped_ls if ls.status == CONF_SCORE_NE_INCOMPLETE_PANEL)
    n_zero_d = sum(1 for ls in scoped_ls if ls.status == CONF_SCORE_NE_ZERO_DENOM)

    agg = aggregate_confirmatory_scores_by_patient(scoped_ls, direction=direction)
    donor_cohort = agg["donor_cohort"]
    dt_map: Dict[str, float] = agg["tumor_pair_dt"]
    dn_map: Dict[str, float] = agg["normal_pair_dn"]
    q_donors: List[str] = agg["quartet_donors"]

    n_pair_l4 = len(dt_map)
    n_q_l4 = len(q_donors)

    # Branch 5A (F1 Tumor Pairs) & Branch 5B (F2 Complete Quartets — exact Master §2.2 F2 criteria!)
    if entry_type == "BOUND_PROGRAM":
        dt_vals = list(dt_map.values())
        n_tie = sum(1 for v in dt_vals if abs(v) < TIE_TOL)
        nontie = [v for v in dt_vals if abs(v) >= TIE_TOL]
        m_nontie = len(nontie)
        n_conc = sum(1 for v in nontie if v > 0.0)
        conc_rate = float(n_conc) / float(m_nontie) if m_nontie > 0 else float("nan")

        # Branch 5B (F2 Complete Quartets — ties 100% retained!)
        q_dt = [dt_map[d] for d in q_donors]
        q_dn = [dn_map[d] for d in q_donors]
        sum_dt_q = float(sum(q_dt)) if q_donors else float("nan")
        median_dt_q = float(np.median(q_dt)) if q_donors else float("nan")
        n_dt_gt_abs_dn = sum(1 for dt_i, dn_i in zip(q_dt, q_dn) if dt_i > abs(dn_i))
        frac_dt_gt_abs_dn = float(n_dt_gt_abs_dn) / float(len(q_donors)) if q_donors else float("nan")
        sum_abs_dn_q = float(sum(abs(x) for x in q_dn)) if q_donors else float("nan")
        bg_ratio = (
            sum_abs_dn_q / sum_dt_q
            if (q_donors and math.isfinite(sum_dt_q) and sum_dt_q > 0.0)
            else float("nan")
        )
        # Exact Master Spec §2.2 F2 criteria:
        # |Q| >= 3, sum_Q D_T > 0, median_Q(D_T) > 0,
        # majority (strictly > 50%) with D_T > |D_N|, and sum_Q |D_N| < 0.50 * sum_Q D_T
        f2_pass = bool(
            len(q_donors) >= F2_MIN_QUARTETS_CONFIRMATORY
            and math.isfinite(sum_dt_q)
            and sum_dt_q > 0.0
            and math.isfinite(median_dt_q)
            and median_dt_q > 0.0
            and (n_dt_gt_abs_dn > 0.5 * float(len(q_donors)))
            and (sum_abs_dn_q < DEV_MAX_BG_RATIO * sum_dt_q)
        )
        u_q = [dt_map[d] - abs(dn_map[d]) for d in q_donors]
        z_q_val = compute_z_q(u_q) if len(u_q) >= 2 else float("nan")
    else:
        n_tie = 0
        m_nontie = 0
        n_conc = 0
        conc_rate = float("nan")
        sum_dt_q = float("nan")
        median_dt_q = float("nan")
        frac_dt_gt_abs_dn = float("nan")
        sum_abs_dn_q = float("nan")
        bg_ratio = float("nan")
        f2_pass = False
        z_q_val = float("nan")

    n_q_164 = sum(1 for d in q_donors if donor_cohort.get(d) == "GSE164522")
    n_q_245 = sum(1 for d in q_donors if donor_cohort.get(d) == "GSE245552")

    # Single-tissue survival / attrition on exact donor-tissue units (e.g. 75 Dev donor-tissues),
    # alongside lesion/library-level survival rate (e.g. 81 Dev libraries).
    surv_rate = float(n_l4_dt) / float(l1_dt) if l1_dt > 0 else float("nan")
    eta_hat = (1.0 - surv_rate) if math.isfinite(surv_rate) else float("nan")
    lesion_surv_rate = float(n_l4_ok) / float(l1_les) if l1_les > 0 else float("nan")

    return {
        "entry_type": entry_type,
        "cohort_scope": cohort_scope,
        "lineage": lineage,
        "program_id": program_id,
        "subpop_enum": subpop_enum,
        "priority_rank": int(priority_rank),
        "is_lineage_all": is_lineage_all_scope(lineage, subpop_enum),
        "direction": int(direction),
        "hk_panel_status": hk_panel_status,
        "level1_clinical_donors": int(l1_don),
        "level1_clinical_tumor_pairs": int(l1_pair),
        "level1_clinical_quartets": int(l1_q),
        "level1_clinical_donor_tissues": int(l1_dt),
        "level1_clinical_lesions": int(l1_les),
        "level2_traceable_donors": int(l1_don),
        "level2_traceable_tumor_pairs": int(l1_pair),
        "level2_traceable_quartets": int(l1_q),
        "level3_pure_ge50_donor_tissues": int(l3_dt),
        "level3_pure_ge50_lesions": int(l3_les),
        "level3_pure_ge50_tumor_pairs": int(l3_pair),
        "level3_pure_ge50_quartets": int(l3_q),
        "level4_subpop_ge20_full_denom_donor_tissues": int(n_l4_dt),
        "level4_subpop_ge20_full_denom_lesions": int(n_l4_ok),
        "level4_lesions_subpop_unmeasurable": int(n_unmeas),
        "level4_lesions_subpop_lt20": int(n_lt20),
        "level4_lesions_incomplete_denom": int(n_incomp),
        "level4_lesions_zero_denom": int(n_zero_d),
        "level4_tumor_pairs": int(n_pair_l4),
        "level4_quartets": int(n_q_l4),
        "level5a_f1_n_pair": int(n_pair_l4),
        "level5a_f1_n_tie": int(n_tie),
        "level5a_f1_n_nontie_m": int(m_nontie),
        "level5a_f1_n_concordant": int(n_conc),
        "level5a_f1_nontie_concordance": conc_rate,
        "level5b_f2_n_quartet": int(n_q_l4),
        "level5b_f2_n_quartet_gse164522": int(n_q_164),
        "level5b_f2_n_quartet_gse245552": int(n_q_245),
        "level5b_f2_sum_D_T": sum_dt_q,
        "level5b_f2_median_D_T": median_dt_q,
        "level5b_f2_frac_dt_gt_abs_dn": frac_dt_gt_abs_dn,
        "level5b_f2_sum_abs_D_N": sum_abs_dn_q,
        "level5b_f2_bg_ratio": bg_ratio,
        "level5b_f2_dev_pass": bool(f2_pass),
        "level5b_f2_z_q": z_q_val,
        "empirical_tissue_survival_rate": surv_rate,
        "empirical_tissue_attrition_eta": eta_hat,
        "empirical_lesion_survival_rate": lesion_surv_rate,
    }


def _baseline_lesion_gate_check(
    *,
    lineage_bags: Sequence[BagExpressionInput],
    subpop_evals_by_bag_key: Mapping[str, BagSubpopEvaluation],
    lineage: str,
    subpop_enum: str,
    hk_reference_genes: Sequence[str],
    hk_panel_status: str,
    min_subpop_cells: int = 20,
) -> List[ConfirmatoryLesionScore]:
    """Rehearse Level-4 subpopulation + hk200 denominator completeness AND per-cell L_c > 0."""
    out: List[ConfirmatoryLesionScore] = []
    hk_tuple = tuple(str(g) for g in hk_reference_genes)
    hk_ok = hk_panel_status != HK_STATUS_INSUFFICIENT and len(hk_tuple) > 0

    for bag in sorted(lineage_bags, key=lambda b: (b.cohort_id, b.donor_uid, b.tissue_type, b.library_uid)):
        if not bag.is_eligible or bag.lineage != lineage:
            continue
        ev = subpop_evals_by_bag_key[bag.bag_key]
        sp_status = ev.gate_result.subpop_status[subpop_enum]
        n_sp = int(ev.subpop_counts[subpop_enum])
        prop = float(ev.subpop_proportions[subpop_enum])
        n_valid = 0
        n_zero = 0

        if sp_status != SUBPOP_MEASURABLE:
            st = CONF_SCORE_NE_UNMEASURABLE_SUBPOP
            sc = float("nan")
            missing: Tuple[str, ...] = ()
        elif n_sp < int(min_subpop_cells):
            st = CONF_SCORE_NE_LOW_SUBPOP
            sc = float("nan")
            missing = ()
        elif not hk_ok:
            st = CONF_SCORE_NE_INCOMPLETE_PANEL
            sc = float("nan")
            missing = ("__HK_PANEL_INSUFFICIENT__",)
        else:
            lib_genes = [str(g) for g in bag.genes]
            g2i = {g: i for i, g in enumerate(lib_genes)}
            missing = tuple(g for g in hk_tuple if (g not in bag.measured_genes) or (g not in g2i))
            if missing:
                st = CONF_SCORE_NE_INCOMPLETE_PANEL
                sc = float("nan")
            else:
                sp_idx = np.flatnonzero(ev.gate_result.subpop_masks[subpop_enum])
                hk_cols = [g2i[g] for g in hk_tuple]
                sub_lin = _extract_linear_subset_matrix(
                    bag.matrix,
                    sp_idx,
                    hk_cols,
                    value_scale=bag.value_scale,
                )
                l_c = np.sum(sub_lin, axis=1)
                n_zero = int(np.sum(l_c <= 0.0))
                n_valid = int(sp_idx.size) - n_zero
                if n_zero > 0:
                    st = CONF_SCORE_NE_ZERO_DENOM
                    sc = float("nan")
                else:
                    st = CONF_SCORE_OK
                    sc = 0.0  # placeholder finite score for baseline gate-survival accounting only

        out.append(
            ConfirmatoryLesionScore(
                library_uid=bag.library_uid,
                cohort_id=bag.cohort_id,
                donor_uid=bag.donor_uid,
                tissue_type=bag.tissue_type,
                lesion_uid=bag.lesion_uid,
                lineage=lineage,
                subpop_enum=subpop_enum,
                program_id="__SUBPOP_BASELINE__",
                status=st,
                score=sc,
                n_lineage_cells=bag.n_cells,
                n_subpop_cells=n_sp,
                n_valid_denom_cells=n_valid,
                n_zero_denom_cells=n_zero,
                subpop_prop=prop,
                n_denom_genes=len(hk_tuple),
                missing_denom_genes=missing,
            )
        )
    return out


def rehearse_dev_five_gate_attrition(
    *,
    donor_splits: Mapping[str, Any],
    lineage_bags_by_lineage: Mapping[str, Sequence[BagExpressionInput]],
    subpop_evals_by_bag_key: Mapping[str, BagSubpopEvaluation],
    hk_reference_genes: Sequence[str],
    hk_panel_status: str,
    bound_programs: Sequence[Tuple[DiscoveredStableProgram, ScopeBindingResult, ScopeDevEvaluation]],
    subpop_cfg: Optional[Mapping[str, Any]] = None,
    n_workers: int = 1,
) -> pd.DataFrame:
    """Rehearse complete 5-level Dev gate attrition across all canonical subpops & bound programs."""
    if n_workers < 1:
        raise ValueError("n_workers must be >= 1")
    donor_summary: Mapping[str, Mapping[str, Any]] = donor_splits["donor_summary"]
    rows: List[Dict[str, Any]] = []

    # 1. Baseline canonical subpopulation attrition across all 3 lineages x canonical scopes
    def baseline_rows(task):
        lin, sp_enum = task
        bags = lineage_bags_by_lineage.get(lin, ())
        p_rank = get_priority_rank(lin, sp_enum, subpop_cfg=subpop_cfg)
        base_lesions = _baseline_lesion_gate_check(
            lineage_bags=bags,
            subpop_evals_by_bag_key=subpop_evals_by_bag_key,
            lineage=lin,
            subpop_enum=sp_enum,
            hk_reference_genes=hk_reference_genes,
            hk_panel_status=hk_panel_status,
        )
        return [
            _build_rehearsal_row_from_lesions(
                entry_type="SUBPOP_BASELINE",
                cohort_scope=scope,
                lineage=lin,
                program_id="__SUBPOP_BASELINE__",
                subpop_enum=sp_enum,
                priority_rank=p_rank,
                direction=1,
                hk_panel_status=hk_panel_status,
                donor_summary=donor_summary,
                lineage_bags=bags,
                lesion_scores=base_lesions,
            )
            for scope in ("ALL_DEV", "GSE245552", "GSE164522")
        ]

    tasks = [(lin, subpop) for lin in CANONICAL_LINEAGES for subpop in CANONICAL_SUBPOP_ENUMS[lin]]
    if n_workers == 1:
        rows.extend(row for task in tasks for row in baseline_rows(task))
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            rows.extend(row for batch in pool.map(baseline_rows, tasks) for row in batch)

    # 2. Bound program 5-level rehearsal with real confirmatory scores & F1/F2 branches
    for prog, binding, bound_eval in bound_programs:
        if binding.status != SCOPE_STATUS_BOUND or binding.bound_scope is None or binding.direction is None:
            continue
        bags = lineage_bags_by_lineage.get(prog.lineage, ())
        for scope in ("ALL_DEV", "GSE245552", "GSE164522"):
            rows.append(
                _build_rehearsal_row_from_lesions(
                    entry_type="BOUND_PROGRAM",
                    cohort_scope=scope,
                    lineage=prog.lineage,
                    program_id=prog.program_id,
                    subpop_enum=binding.bound_scope,
                    priority_rank=int(bound_eval.priority_rank),
                    direction=int(binding.direction),
                    hk_panel_status=hk_panel_status,
                    donor_summary=donor_summary,
                    lineage_bags=bags,
                    lesion_scores=bound_eval.lesion_scores,
                )
            )

    if not rows:
        return pd.DataFrame({col: pd.Series(dtype=dtype) for col, dtype in DEV_ATTRITION_AUDIT_COLUMNS})

    df = pd.DataFrame(rows)
    for col, dtype in DEV_ATTRITION_AUDIT_COLUMNS:
        df[col] = df[col].astype(dtype)
    return df


def build_program_scope_audit_table(
    all_scope_evals: Sequence[Tuple[DiscoveredStableProgram, ScopeBindingResult, Mapping[str, ScopeDevEvaluation]]],
) -> pd.DataFrame:
    """Build strictly typed per-(program, scope) Dev eligibility & binding audit DataFrame."""
    if not all_scope_evals:
        return pd.DataFrame({col: pd.Series(dtype=dtype) for col, dtype in PROGRAM_SCOPE_AUDIT_COLUMNS})

    rows: List[Dict[str, Any]] = []
    for prog, binding, eval_map in all_scope_evals:
        for sp_enum in CANONICAL_SUBPOP_ENUMS[prog.lineage]:
            ev = eval_map.get(sp_enum)
            if ev is None:
                continue
            rows.append(
                {
                    "lineage": prog.lineage,
                    "program_id": prog.program_id,
                    "subpop_enum": sp_enum,
                    "priority_rank": int(ev.priority_rank),
                    "is_lineage_all": is_lineage_all_scope(prog.lineage, sp_enum),
                    "is_valid_scope": bool(ev.is_valid),
                    "is_bound_scope": bool(binding.bound_scope == sp_enum),
                    "binding_branch": str(binding.branch),
                    "fail_reasons": ";".join(ev.fail_reasons),
                    "direction": int(ev.direction) if ev.direction is not None else 0,
                    "dev_paired_mean_raw": float(ev.dev_paired_mean_raw),
                    "mean_245_raw": float(ev.mean_245_raw),
                    "mean_164_raw": float(ev.mean_164_raw),
                    "n_pairs_245": int(ev.n_pairs_245),
                    "n_pairs_164": int(ev.n_pairs_164),
                    "n_pairs_total": int(ev.n_pairs_total),
                    "n_nontie_pairs": int(ev.n_nontie_pairs),
                    "nontie_concordance": float(ev.nontie_concordance),
                    "n_quartet_total": int(ev.n_quartet_total),
                    "n_quartet_164": int(ev.n_quartet_164),
                    "n_shared_quartet_cap": int(binding.n_shared_quartets),
                    "sum_dt_q": float(ev.sum_dt_q),
                    "sum_abs_dn_q": float(ev.sum_abs_dn_q),
                    "bg_ratio_q": float(ev.bg_ratio_q),
                    "z_q_own": float(ev.z_q_own),
                    "z_q_on_shared": float(binding.z_q_on_shared.get(sp_enum, float("nan"))),
                    "rho_depth": float(ev.rho_depth),
                    "rho_ribo": float(ev.rho_ribo),
                    "rho_hsp": float(ev.rho_hsp),
                }
            )

    df = pd.DataFrame(rows)
    for col, dtype in PROGRAM_SCOPE_AUDIT_COLUMNS:
        df[col] = df[col].astype(dtype)
    return df


def build_subpop_decomposition_table(
    *,
    bound_programs: Sequence[Tuple[DiscoveredStableProgram, ScopeBindingResult, ScopeDevEvaluation]],
    lineage_bags_by_lineage: Mapping[str, Sequence[BagExpressionInput]],
    subpop_evals_by_bag_key: Mapping[str, BagSubpopEvaluation],
    hk_reference_genes: Sequence[str],
    hk_panel_status: str,
    subpop_cfg: Optional[Mapping[str, Any]] = None,
) -> pd.DataFrame:
    """Decompose `All_<Lineage>` bound programs into composition vs within-subpopulation state shifts.

    Per Part 03 §2.2 & Master §2.1.1:
    For every bound program whose unique bound scope is `All_<Lineage>`, emits per-subpopulation:
      1. Patient-paired within-lineage proportion shift (`mean_delta_prop_LM_minus_PT`, `NL_minus_NC`)
      2. Patient-paired within-subpopulation confirmatory expression shift scored strictly on
         frozen `G_conf_denom^(p) = hk200 U P_p` (`mean_signed_D_T_within_subpop`, `bg_ratio_within_subpop`).
    """
    rows: List[Dict[str, Any]] = []
    hk_ok = hk_panel_status != HK_STATUS_INSUFFICIENT and len(hk_reference_genes) > 0

    for prog, binding, _bound_ev in bound_programs:
        if binding.status != SCOPE_STATUS_BOUND or binding.bound_scope is None or binding.direction not in (-1, 1):
            continue
        if not is_lineage_all_scope(prog.lineage, binding.bound_scope):
            continue

        lin = prog.lineage
        direction = int(binding.direction)
        bags = [b for b in lineage_bags_by_lineage.get(lin, ()) if b.is_eligible and b.lineage == lin]

        for sp_enum in CANONICAL_SUBPOP_ENUMS[lin]:
            p_rank = get_priority_rank(lin, sp_enum, subpop_cfg=subpop_cfg)
            # Precompute confirmatory scores once across all eligible Dev bags for (prog, sp_enum)
            sp_lesion_scores: List[ConfirmatoryLesionScore] = []
            if hk_ok:
                for bag in sorted(bags, key=lambda b: (b.cohort_id, b.donor_uid, b.tissue_type, b.library_uid)):
                    ev = subpop_evals_by_bag_key[bag.bag_key]
                    sp_idx = np.flatnonzero(ev.gate_result.subpop_masks[sp_enum])
                    sp_lesion_scores.append(
                        score_confirmatory_program_lesion(
                            matrix=bag.matrix,
                            genes=bag.genes,
                            measured_genes=bag.measured_genes,
                            value_scale=bag.value_scale,
                            subpop_cell_indices=sp_idx,
                            n_lineage_cells=bag.n_cells,
                            program_weights=prog.top_gene_weights,
                            hk_reference_genes=hk_reference_genes,
                            subpop_status=ev.gate_result.subpop_status[sp_enum],
                            library_uid=bag.library_uid,
                            cohort_id=bag.cohort_id,
                            donor_uid=bag.donor_uid,
                            tissue_type=bag.tissue_type,
                            lesion_uid=bag.lesion_uid,
                            lineage=lin,
                            subpop_enum=sp_enum,
                            program_id=prog.program_id,
                        )
                    )

            for cohort_scope in ("ALL_DEV", "GSE245552", "GSE164522"):
                # 1. Composition shift (collapse replicate libraries within lesion_uid before equal-weight lesion average)
                prop_by_lesion: Dict[Tuple[str, str, str], List[float]] = {}
                for bag_idx, bag in enumerate(bags):
                    if cohort_scope != "ALL_DEV" and bag.cohort_id != cohort_scope:
                        continue
                    ev = subpop_evals_by_bag_key[bag.bag_key]
                    if ev.gate_result.subpop_status[sp_enum] != SUBPOP_MEASURABLE:
                        continue
                    pr = float(ev.subpop_proportions[sp_enum])
                    if math.isfinite(pr):
                        l_key = str(bag.lesion_uid) if str(bag.lesion_uid) else (str(bag.library_uid) or f"__row_{bag_idx}__")
                        prop_by_lesion.setdefault((bag.donor_uid, bag.tissue_type, l_key), []).append(pr)

                prop_by_dt: Dict[Tuple[str, str], List[float]] = {}
                for (d_u, t_u, _l_u), rep_prs in prop_by_lesion.items():
                    prop_by_dt.setdefault((d_u, t_u), []).append(float(np.mean(rep_prs)))

                prop_dt_mean: Dict[Tuple[str, str], float] = {
                    k: float(np.mean(v)) for k, v in prop_by_dt.items()
                }
                donors_with_prop = sorted({d for d, _t in prop_dt_mean.keys()})
                prop_pt_vals = [v for (_d, t), v in prop_dt_mean.items() if t == "PT"]
                prop_lm_vals = [v for (_d, t), v in prop_dt_mean.items() if t == "LM"]
                prop_nc_vals = [v for (_d, t), v in prop_dt_mean.items() if t == "NC"]
                prop_nl_vals = [v for (_d, t), v in prop_dt_mean.items() if t == "NL"]
                delta_prop_tum = [
                    prop_dt_mean[(d, "LM")] - prop_dt_mean[(d, "PT")]
                    for d in donors_with_prop
                    if (d, "PT") in prop_dt_mean and (d, "LM") in prop_dt_mean
                ]
                delta_prop_norm = [
                    prop_dt_mean[(d, "NL")] - prop_dt_mean[(d, "NC")]
                    for d in donors_with_prop
                    if (d, "NC") in prop_dt_mean and (d, "NL") in prop_dt_mean
                ]

                # 2. Within-subpopulation confirmatory expression state shift
                scoped_ls = [
                    ls
                    for ls in sp_lesion_scores
                    if cohort_scope == "ALL_DEV" or ls.cohort_id == cohort_scope
                ]
                n_ls_ok = sum(1 for ls in scoped_ls if ls.status == CONF_SCORE_OK)
                agg = aggregate_confirmatory_scores_by_patient(scoped_ls, direction=direction)
                pt_scores: Dict[Tuple[str, str], float] = agg["donor_tissue_mean"]
                dt_map: Dict[str, float] = agg["tumor_pair_dt"]
                dn_map: Dict[str, float] = agg["normal_pair_dn"]
                q_donors: List[str] = agg["quartet_donors"]

                st_pt = [v for (_d, t), v in pt_scores.items() if t == "PT"]
                st_lm = [v for (_d, t), v in pt_scores.items() if t == "LM"]
                st_nc = [v for (_d, t), v in pt_scores.items() if t == "NC"]
                st_nl = [v for (_d, t), v in pt_scores.items() if t == "NL"]
                raw_diff_t = [float(direction) * v for v in dt_map.values()]
                q_sum_dt = float(sum(dt_map[d] for d in q_donors)) if q_donors else float("nan")
                q_sum_abs_dn = float(sum(abs(dn_map[d]) for d in q_donors)) if q_donors else float("nan")
                bg_ratio_sp = (
                    q_sum_abs_dn / q_sum_dt
                    if (q_donors and math.isfinite(q_sum_dt) and q_sum_dt > 0.0)
                    else float("nan")
                )

                rows.append(
                    {
                        "program_id": prog.program_id,
                        "lineage": lin,
                        "bound_scope": binding.bound_scope,
                        "direction": direction,
                        "cohort_scope": cohort_scope,
                        "subpop_enum": sp_enum,
                        "priority_rank": int(p_rank),
                        "is_lineage_all": is_lineage_all_scope(lin, sp_enum),
                        "n_donors_prop_pair": len(delta_prop_tum),
                        "mean_prop_PT": float(np.mean(prop_pt_vals)) if prop_pt_vals else float("nan"),
                        "mean_prop_LM": float(np.mean(prop_lm_vals)) if prop_lm_vals else float("nan"),
                        "mean_prop_NC": float(np.mean(prop_nc_vals)) if prop_nc_vals else float("nan"),
                        "mean_prop_NL": float(np.mean(prop_nl_vals)) if prop_nl_vals else float("nan"),
                        "mean_delta_prop_LM_minus_PT": float(np.mean(delta_prop_tum)) if delta_prop_tum else float("nan"),
                        "mean_delta_prop_NL_minus_NC": float(np.mean(delta_prop_norm)) if delta_prop_norm else float("nan"),
                        "n_lesions_state_ok": int(n_ls_ok),
                        "n_donors_state_pair": len(dt_map),
                        "n_donors_state_quartet": len(q_donors),
                        "mean_state_PT": float(np.mean(st_pt)) if st_pt else float("nan"),
                        "mean_state_LM": float(np.mean(st_lm)) if st_lm else float("nan"),
                        "mean_state_NC": float(np.mean(st_nc)) if st_nc else float("nan"),
                        "mean_state_NL": float(np.mean(st_nl)) if st_nl else float("nan"),
                        "mean_raw_LM_minus_PT_within_subpop": float(np.mean(raw_diff_t)) if raw_diff_t else float("nan"),
                        "mean_signed_D_T_within_subpop": float(np.mean(list(dt_map.values()))) if dt_map else float("nan"),
                        "mean_signed_D_N_within_subpop": float(np.mean(list(dn_map.values()))) if dn_map else float("nan"),
                        "bg_ratio_within_subpop": bg_ratio_sp,
                    }
                )

    if not rows:
        return pd.DataFrame({col: pd.Series(dtype=dtype) for col, dtype in SUBPOP_DECOMPOSITION_COLUMNS})
    df = pd.DataFrame(rows)
    for col, dtype in SUBPOP_DECOMPOSITION_COLUMNS:
        df[col] = df[col].astype(dtype)
    return df


# ---------------------------------------------------------------------------
# Master §2.1.2 Within-Lineage Candidate Ranking Preview (Turnkey Input for M5)
# ---------------------------------------------------------------------------

def rank_lineage_candidates_preview(
    *,
    lineage: str,
    bound_entries: Sequence[Tuple[DiscoveredStableProgram, ScopeBindingResult, ScopeDevEvaluation, ProgramAttributionNESResult]],
    exposure_ledger: Optional[Mapping[str, Any]] = None,
    min_shared_quartets: int = SCOPE_MIN_SHARED_QUARTETS,
) -> Dict[str, Any]:
    """Rank bound candidates within one lineage strictly per Master §2.1.2.

    - Shared Dev quartet intersection `Q_{l,shared} = cap_{p in C_l} Q_p`:
      * If `|Q_{l,shared}| >= 5`: rank descending by `(Z_Q^(p)(Q_{l,shared}), |NES_model_attr|, -lex_rank(program_id))`.
      * Else (`< 5`): rank descending by `(|NES_model_attr|, -lex_rank(program_id))`.
    - Requires valid finite `abs_nes` (`status == OK`) for every bound candidate (raises `ValueError` otherwise).
    - Preserves full IEEE float64 precision for `top_gene_weights` and summary metrics (so L1 sum == 1.0).
    - Marks top-1 candidate as `recommended_lineage_representative = True` (at most 1 per lineage).
    """
    valid_items = [
        item
        for item in bound_entries
        if item[1].status == SCOPE_STATUS_BOUND and item[1].bound_scope is not None and item[1].direction in (-1, 1)
    ]
    if not valid_items:
        return {
            "lineage": lineage,
            "n_bound_candidates": 0,
            "ranking_mode": "EMPTY_LINEAGE_FAMILY",
            "shared_quartet_donors": [],
            "n_shared_quartets": 0,
            "recommended_program_id": None,
            "ranked_candidates": [],
        }

    q_shared_set = set(valid_items[0][2].quartet_donors)
    for _p, _b, ev, _nes in valid_items[1:]:
        q_shared_set &= set(ev.quartet_donors)
    q_shared = sorted(q_shared_set)
    use_zq = len(q_shared) >= int(min_shared_quartets)

    # Deterministic lexicographic rank (0 = lexicographically smallest program_id -> largest -lex_rank)
    sorted_ids = sorted(item[0].program_id for item in valid_items)
    lex_rank_map = {pid: idx for idx, pid in enumerate(sorted_ids)}

    scored_rows: List[Tuple[Tuple[float, ...], Dict[str, Any]]] = []
    for prog, binding, ev, nes_res in valid_items:
        assert binding.bound_scope is not None and binding.direction is not None
        if (
            str(nes_res.program_id) != str(prog.program_id)
            or str(nes_res.lineage) != str(lineage)
            or str(prog.lineage) != str(lineage)
            or str(binding.program_id) != str(prog.program_id)
            or str(binding.lineage) != str(lineage)
        ):
            raise ValueError(
                f"Candidate/NES identity mismatch in rank_lineage_candidates_preview for lineage={lineage!r}: "
                f"prog=({prog.program_id!r}, {prog.lineage!r}), "
                f"binding=({binding.program_id!r}, {binding.lineage!r}), "
                f"nes=({nes_res.program_id!r}, {nes_res.lineage!r})."
            )
        if nes_res.status != NES_STATUS_OK or not math.isfinite(nes_res.abs_nes):
            raise ValueError(
                f"Cannot rank candidate {prog.program_id!r} in lineage {lineage!r}: "
                f"invalid or non-finite M4 attribution NES (status={nes_res.status!r}, abs_nes={nes_res.abs_nes!r})."
            )
        if use_zq:
            u_shared = [ev.quartet_dt_by_donor[d] - abs(ev.quartet_dn_by_donor[d]) for d in q_shared]
            z_q_sh = compute_z_q(u_shared)
            sort_key: Tuple[float, ...] = (
                float(z_q_sh),
                float(nes_res.abs_nes),
                -float(lex_rank_map[prog.program_id]),
            )
        else:
            z_q_sh = float("nan")
            sort_key = (
                float(nes_res.abs_nes),
                -float(lex_rank_map[prog.program_id]),
            )

        lit_flag, lit_reason = check_known_225857_lit_dir(
            lineage=lineage,
            top_genes=prog.top_genes,
            direction=binding.direction,
            exposure_ledger=exposure_ledger,
        )

        scored_rows.append(
            (
                sort_key,
                {
                    "program_id": prog.program_id,
                    "lineage": lineage,
                    "bound_scope": binding.bound_scope,
                    "binding_branch": binding.branch,
                    "priority_rank": int(ev.priority_rank),
                    "is_lineage_all": is_lineage_all_scope(lineage, binding.bound_scope),
                    "direction": int(binding.direction),
                    "min_cross_fold_cosine": _json_num_full_precision(float(prog.min_cross_fold_cosine)),
                    "top_genes": list(prog.top_genes),
                    "top_gene_weights": {g: float(w) for g, w in prog.top_gene_weights.items()},
                    "n_quartet_own": int(ev.n_quartet_total),
                    "n_quartet_164": int(ev.n_quartet_164),
                    "z_q_own": _json_num_full_precision(ev.z_q_own),
                    "z_q_on_lineage_shared": _json_num_full_precision(z_q_sh),
                    "model_attr_status": nes_res.status,
                    "model_attr_n_outer_folds": int(nes_res.n_outer_folds_observed),
                    "model_attr_es": _json_num_full_precision(float(nes_res.es)),
                    "model_attr_nes": _json_num_full_precision(float(nes_res.nes)),
                    "model_attr_abs_nes": _json_num_full_precision(float(nes_res.abs_nes)),
                    "model_attr_p_value": _json_num_full_precision(float(nes_res.p_value)),
                    "model_attr_source": nes_res.attribution_source,
                    "known_225857_lit_dir": bool(lit_flag),
                    "known_225857_lit_reason": lit_reason,
                    "scientific_boundary_note": get_subpop_scientific_boundary_note(lineage, binding.bound_scope),
                },
            )
        )

    scored_rows.sort(key=lambda pair: pair[0], reverse=True)
    ranked_dicts: List[Dict[str, Any]] = []
    for rank_idx, (_k, payload) in enumerate(scored_rows, start=1):
        payload["within_lineage_rank"] = rank_idx
        payload["recommended_lineage_representative"] = rank_idx == 1
        ranked_dicts.append(payload)

    return {
        "lineage": lineage,
        "n_bound_candidates": len(ranked_dicts),
        "ranking_mode": "ZQ_SHARED_PLUS_ABS_NES" if use_zq else "ABS_NES_ONLY_SHARED_LT5",
        "shared_quartet_donors": q_shared,
        "n_shared_quartets": len(q_shared),
        "recommended_program_id": ranked_dicts[0]["program_id"],
        "ranked_candidates": ranked_dicts,
    }


__all__ = [
    "CANONICAL_JOINTDEV_OUTER_FOLDS",
    "DEV_ATTRITION_AUDIT_COLUMNS",
    "F2_MIN_QUARTETS_CONFIRMATORY",
    "NES_STATUS_MISSING_OR_INCOMPLETE",
    "NES_STATUS_NO_GENE_OVERLAP",
    "NES_STATUS_OK",
    "PROGRAM_SCOPE_AUDIT_COLUMNS",
    "ProgramAttributionNESResult",
    "SUBPOP_DECOMPOSITION_COLUMNS",
    "build_program_scope_audit_table",
    "build_subpop_decomposition_table",
    "check_known_225857_lit_dir",
    "compute_program_attribution_nes",
    "load_m4_outer_gene_attributions",
    "load_static_exposure_ledger",
    "rank_lineage_candidates_preview",
    "rehearse_dev_five_gate_attrition",
]

"""M6 Methodological Comparisons C1, C2, C3 & Multi-Lesion Common-Lesion Task B Protocol.

Implements V2.7 Master Specification §1.3 item 5-6, §2.2 item 3 & Part 05 §3:
1. C1 (`PairedBgMIL vs MeanPool-Linear`) & C3 (`scGPT-512 vs PCA-32`):
   - Restricted strictly to common non-abstained external tumor lesions (`PT`, `LM`).
   - Primary estimate: lesion-weighted `Delta_AUROC = AUROC_A - AUROC_B` with source-stratified
     whole-donor cluster paired Bootstrap 95% CI (`B=10,000`, `make_numpy_rng("cluster_boot", ...)`).
   - Companion donor-pair swap permutation p-value MANDATORILY annotated with conditional
     exchangeability metadata (`Chung & Romano, 2013`; `exact_under_general_equal_auroc_null=False`).
2. C2 (`PairedBgMIL vs Paired-ABMIL` / `Paired-ABMIL-MatchedBgAblation` normal false-positive rate):
   - Routes STRICTLY to common evaluable external normal donors (`Ext-E1`: `GSE315534` `NC`,
     `GSE225857` `TRACEABLE_UNIQUE` `NC/NL`, and `E-MTAB-11536` `unstimulated` `LV` / `CL` / `CA`
     reported SEPARATELY — requiring explicit `organ_code` and `stimulation_condition` metadata for
     `E-MTAB-11536` and emitting all 3 organ rows including `0` evaluable donors!).
   - Reports BOTH working points with ZERO external threshold retuning (`external_threshold_retuned=False`):
       * `C2-Zero` (`s_bar >= 0.0`)
       * `C2-Sens75` (frozen M5 Dev OOF `tau_raw_sens75`)
     alongside achieved external `LM` sensitivity, paired whole-donor cluster bootstrap 95% CIs (`B=10,000`)
     for donor-organ normal rates & differences, AND exact Clopper-Pearson 95% CIs (+ 1-sided 95% UB)
     for independent per-donor normal false-positive proportions!
3. Multi-lesion Task B common-lesion intersection comparison (`Master §1.3 item 6`) resolving replicate
   libraries within `lesion_uid` first and reporting paired `Delta_D_T` donor-cluster 95% CIs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from crlm_v2.evaluation.metrics_eight_dims import clopper_pearson_ci, collapse_predictions_to_lesion_level
from crlm_v2.infra.determinism import make_numpy_rng
from crlm_v2.models.fit_operator import BagMeta, compute_lesion_weights


C1_C3_NULL_ASSUMPTION = "CONDITIONAL_EXCHANGEABILITY_OF_WITHIN_DONOR_PREDICTION_PAIRS"
C1_C3_EXCHANGEABILITY_CITATION = "Chung & Romano (2013), Annals of Statistics"
C1_C3_EXCHANGEABILITY_NOTE = (
    "Donor-level prediction-pair swap permutation tests the stronger null of conditional exchangeability "
    "of within-donor prediction pairs between Method A and Method B (Chung & Romano, 2013); it is NOT "
    "an exact finite-sample test under the general equal-AUROC null H0: AUROC_A == AUROC_B. Primary "
    "inference is the source-stratified whole-donor cluster paired Bootstrap 95% CI for Delta_AUROC."
)

C2_ZERO_INTERPRETATION_NOTE = (
    "C2-Zero compares normal false-positive rates strictly under each model's pre-frozen zero-point rule "
    "(s_bar >= 0.0; zero external threshold retuning); interpret jointly with C2-Sens75 and achieved external LM sensitivity."
)
C2_SENS75_INTERPRETATION_NOTE = (
    "C2-Sens75 compares normal false-positive rates under each model's pre-frozen Dev OOF 75%-sensitivity "
    "threshold tau_raw_sens75 locked in M5 (ZERO external threshold retuning), reporting actual achieved "
    "external LM sensitivity alongside normal false-positive rates."
)

VALID_NORMAL_TISSUES = frozenset({"NC", "NL", "LV", "CL", "CA"})
EMTAB_REQUIRED_ORGANS: Tuple[str, ...] = ("LV", "CL", "CA")

C2_COMPARISON_COLUMNS: Tuple[str, ...] = (
    "protocol",
    "representation",
    "working_point",
    "cohort_id",
    "organ_stratum",
    "lineage",
    "model_a",
    "model_b",
    "tau_a",
    "tau_b",
    "tau_source",
    "external_threshold_retuned",
    "n_common_normal_lesions",
    "n_common_normal_donor_organs",
    "n_common_normal_donors",
    "model_a_donor_fp_count",
    "model_a_donor_fp_rate",
    "model_a_donor_fp_cp_lo",
    "model_a_donor_fp_cp_hi",
    "model_a_donor_fp_cp_1s_ub",
    "model_b_donor_fp_count",
    "model_b_donor_fp_rate",
    "model_b_donor_fp_cp_lo",
    "model_b_donor_fp_cp_hi",
    "model_b_donor_fp_cp_1s_ub",
    "delta_donor_fp_rate_a_minus_b",
    "delta_donor_fp_ci_lo",
    "delta_donor_fp_ci_hi",
    "model_a_donor_organ_fp_rate",
    "model_a_donor_organ_fp_ci_lo",
    "model_a_donor_organ_fp_ci_hi",
    "model_b_donor_organ_fp_rate",
    "model_b_donor_organ_fp_ci_lo",
    "model_b_donor_organ_fp_ci_hi",
    "delta_donor_organ_fp_rate_a_minus_b",
    "delta_donor_organ_fp_ci_lo",
    "delta_donor_organ_fp_ci_hi",
    "model_a_lesion_fp_rate",
    "model_b_lesion_fp_rate",
    "model_a_achieved_ext_lm_sens",
    "model_b_achieved_ext_lm_sens",
    "interpretation_note",
)

TASK_B_COMMON_COLUMNS: Tuple[str, ...] = (
    "protocol",
    "cohort_scope",
    "lineage",
    "comparison_id",
    "method_a",
    "method_b",
    "n_common_paired_donors",
    "n_common_lesions_total",
    "mean_dt_a",
    "mean_dt_b",
    "mean_diff_dt_a_minus_b",
    "boot_diff_dt_ci_lo",
    "boot_diff_dt_ci_hi",
    "wins_a",
    "ties_a",
    "losses_a",
    "half_win_a",
    "nontie_concordance_a",
    "wins_b",
    "ties_b",
    "losses_b",
    "half_win_b",
    "nontie_concordance_b",
    "delta_half_win_a_minus_b",
    "delta_nontie_concordance_a_minus_b",
)


def _weighted_auroc_vectorized(
    y: np.ndarray,
    scores: np.ndarray,
    weights: np.ndarray,
) -> float:
    w_sum = float(np.sum(weights))
    if w_sum <= 0.0:
        return float("nan")
    pos = y >= 0.5
    neg = ~pos
    w_pos = float(np.sum(weights[pos]))
    w_neg = float(np.sum(weights[neg]))
    if w_pos <= 1e-15 or w_neg <= 1e-15:
        return float("nan")
    return float(np.clip(roc_auc_score(y.astype(np.int64), scores, sample_weight=weights / w_sum), 0.0, 1.0))


def _prepare_score_rank_matrices(
    y: np.ndarray,
    scores: np.ndarray,
    d2w: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    uniq_desc = np.unique(scores)[::-1]
    n_k = len(uniq_desc)
    s2k = {float(v): k for k, v in enumerate(uniq_desc)}
    n_rows = len(y)
    m_pos = np.zeros((n_rows, n_k), dtype=np.float64)
    m_neg = np.zeros((n_rows, n_k), dtype=np.float64)
    for j in range(n_rows):
        k = s2k[float(scores[j])]
        if y[j] >= 0.5:
            m_pos[j, k] = 1.0
        else:
            m_neg[j, k] = 1.0
    return d2w @ m_pos, d2w @ m_neg


def _batch_auroc_from_donor_counts(
    counts: np.ndarray,
    d_pos_k: np.ndarray,
    d_neg_k: np.ndarray,
) -> np.ndarray:
    pos_k = counts @ d_pos_k
    neg_k = counts @ d_neg_k
    tot_pos = np.sum(pos_k, axis=1)
    tot_neg = np.sum(neg_k, axis=1)
    dual = (tot_pos > 1e-15) & (tot_neg > 1e-15)
    out = np.full(counts.shape[0], np.nan, dtype=np.float64)
    if np.any(dual):
        pk = pos_k[dual]
        nk = neg_k[dual]
        tp = tot_pos[dual]
        tn = tot_neg[dual]
        cum_neg = np.cumsum(nk, axis=1)
        concordant = np.sum(pk * ((tn[:, None] - cum_neg) + 0.5 * nk), axis=1)
        out[dual] = np.clip(concordant / (tp * tn), 0.0, 1.0)
    return out


@dataclass(frozen=True)
class C1C3ComparisonResult:
    """C1 (`PairedBgMIL vs MeanPool`) or C3 (`scGPT vs PCA`) paired Delta_AUROC comparison result."""

    comparison_id: str
    method_a: str
    method_b: str
    cohort_scope: str
    lineage: str
    n_common_tumor_lesions: int
    n_common_tumor_donors: int
    source_strata_counts: Dict[str, int]
    auroc_a: float
    auroc_b: float
    delta_auroc: float
    boot_ci_lo: float
    boot_ci_hi: float
    n_boot_requested: int
    n_boot_valid: int
    stratified_by_source: bool
    swap_permutation_p_two_sided: Optional[float]
    swap_permutation_p_one_sided_a_gt_b: Optional[float]
    swap_permutation_n_reps: int
    permutation_metadata: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        def _f(v: Optional[float]) -> Optional[float]:
            if v is None or math.isnan(float(v)):
                return None
            return float(v)

        return {
            "comparison_id": self.comparison_id,
            "method_a": self.method_a,
            "method_b": self.method_b,
            "cohort_scope": self.cohort_scope,
            "lineage": self.lineage,
            "n_common_tumor_lesions": int(self.n_common_tumor_lesions),
            "n_common_tumor_donors": int(self.n_common_tumor_donors),
            "source_strata_counts": dict(self.source_strata_counts),
            "auroc_a": _f(self.auroc_a),
            "auroc_b": _f(self.auroc_b),
            "delta_auroc": _f(self.delta_auroc),
            "boot_ci_lo": _f(self.boot_ci_lo),
            "boot_ci_hi": _f(self.boot_ci_hi),
            "n_boot_requested": int(self.n_boot_requested),
            "n_boot_valid": int(self.n_boot_valid),
            "stratified_by_source": bool(self.stratified_by_source),
            "swap_permutation_p_two_sided": _f(self.swap_permutation_p_two_sided),
            "swap_permutation_p_one_sided_a_gt_b": _f(self.swap_permutation_p_one_sided_a_gt_b),
            "swap_permutation_n_reps": int(self.swap_permutation_n_reps),
            "permutation_metadata": dict(self.permutation_metadata),
        }


def compare_c1_c3_delta_auroc(
    df_method_a: pd.DataFrame,
    df_method_b: pd.DataFrame,
    *,
    comparison_id: str = "C1",
    method_a_name: str = "PairedBgMIL",
    method_b_name: str = "MeanPool-Linear",
    cohort_scope: str = "EXT_E1",
    lineage: str = "ALL",
    n_boot: int = 10000,
    run_swap_permutation: bool = True,
    n_perm: int = 5000,
    stratify_by_source: bool = True,
    seed_tokens: Tuple[object, ...] = (),
) -> C1C3ComparisonResult:
    """Compare Method A vs Method B on common evaluable tumor lesions via source-stratified donor-cluster bootstrap."""
    a_ok = df_method_a[
        (~df_method_a["is_abstained"].astype(bool)) & (df_method_a["tissue_type"].isin(["PT", "LM"]))
    ].copy()
    b_ok = df_method_b[
        (~df_method_b["is_abstained"].astype(bool)) & (df_method_b["tissue_type"].isin(["PT", "LM"]))
    ].copy()

    # Resolve replicate physical libraries within each method's lesion_uid FIRST (`P1-09` & `P1-10`),
    # THEN intersect on `(cohort_id, donor_uid, tissue_type, lesion_uid)`!
    les_join_cols = ["cohort_id", "donor_uid", "tissue_type", "lesion_uid"]
    if len(a_ok) > 0:
        a_les = (
            a_ok.groupby(les_join_cols, sort=True, as_index=False)
            .agg(
                s_bar_a=("s_bar", "mean"),
                lineage=("lineage", "first"),
            )
        )
    else:
        a_les = pd.DataFrame(columns=[*les_join_cols, "s_bar_a", "lineage"])

    if len(b_ok) > 0:
        b_les = (
            b_ok.groupby(les_join_cols, sort=True, as_index=False)
            .agg(s_bar_b=("s_bar", "mean"))
        )
    else:
        b_les = pd.DataFrame(columns=[*les_join_cols, "s_bar_b"])

    merged = pd.merge(
        a_les,
        b_les,
        on=les_join_cols,
        how="inner",
    ).sort_values(les_join_cols).reset_index(drop=True)
    if len(merged) > 0:
        merged["library_uid"] = merged["lesion_uid"].astype(str)
        merged["bag_key"] = (
            merged["cohort_id"].astype(str)
            + "::"
            + merged["donor_uid"].astype(str)
            + "::"
            + merged["tissue_type"].astype(str)
            + "::"
            + merged["lesion_uid"].astype(str)
            + "::"
            + merged["lineage"].astype(str)
        )

    perm_meta = {
        "null_assumption": C1_C3_NULL_ASSUMPTION,
        "citation": C1_C3_EXCHANGEABILITY_CITATION,
        "exact_under_general_equal_auroc_null": False,
        "primary_inference": "SOURCE_STRATIFIED_DONOR_CLUSTER_PAIRED_BOOTSTRAP_95CI",
        "interpretation_warning": C1_C3_EXCHANGEABILITY_NOTE,
    }

    if len(merged) == 0:
        return C1C3ComparisonResult(
            comparison_id=comparison_id,
            method_a=method_a_name,
            method_b=method_b_name,
            cohort_scope=cohort_scope,
            lineage=lineage,
            n_common_tumor_lesions=0,
            n_common_tumor_donors=0,
            source_strata_counts={},
            auroc_a=float("nan"),
            auroc_b=float("nan"),
            delta_auroc=float("nan"),
            boot_ci_lo=float("nan"),
            boot_ci_hi=float("nan"),
            n_boot_requested=int(n_boot),
            n_boot_valid=0,
            stratified_by_source=bool(stratify_by_source),
            swap_permutation_p_two_sided=None,
            swap_permutation_p_one_sided_a_gt_b=None,
            swap_permutation_n_reps=0,
            permutation_metadata=perm_meta,
        )

    metas = [
        BagMeta(
            bag_key=str(r.bag_key),
            cohort_id=str(r.cohort_id),
            donor_uid=str(r.donor_uid),
            tissue_type=str(r.tissue_type),
            lesion_uid=str(r.lesion_uid),
            library_uid=str(r.library_uid),
            lineage=str(r.lineage),
        )
        for r in merged.itertuples(index=False)
    ]
    w_raw = compute_lesion_weights(metas)
    w_norm = w_raw / float(np.sum(w_raw))
    y = (merged["tissue_type"] == "LM").astype(np.float64).to_numpy()
    s_a = merged["s_bar_a"].to_numpy(dtype=np.float64)
    s_b = merged["s_bar_b"].to_numpy(dtype=np.float64)

    auroc_a = _weighted_auroc_vectorized(y, s_a, w_norm)
    auroc_b = _weighted_auroc_vectorized(y, s_b, w_norm)
    delta_obs = (auroc_a - auroc_b) if (math.isfinite(auroc_a) and math.isfinite(auroc_b)) else float("nan")

    donor_cohort_pairs = (
        merged[["donor_uid", "cohort_id"]]
        .drop_duplicates(subset=["donor_uid"])
        .sort_values(["cohort_id", "donor_uid"])
    )
    donors_ordered = donor_cohort_pairs["donor_uid"].astype(str).tolist()
    donor_to_u = {d: i for i, d in enumerate(donors_ordered)}
    n_u = len(donors_ordered)

    strata_indices: Dict[str, np.ndarray] = {}
    for cid, grp in donor_cohort_pairs.groupby("cohort_id", sort=True):
        strata_indices[str(cid)] = np.asarray([donor_to_u[str(d)] for d in grp["donor_uid"]], dtype=np.int64)
    strata_counts = {cid: int(idx.size) for cid, idx in strata_indices.items()}

    d2w = np.zeros((n_u, len(y)), dtype=np.float64)
    for j, d_str in enumerate(merged["donor_uid"].astype(str)):
        d2w[donor_to_u[d_str], j] = w_norm[j]

    d_pos_a, d_neg_a = _prepare_score_rank_matrices(y, s_a, d2w)
    d_pos_b, d_neg_b = _prepare_score_rank_matrices(y, s_b, d2w)

    ci_lo = float("nan")
    ci_hi = float("nan")
    n_valid = 0

    if int(n_boot) > 0 and n_u >= 2 and math.isfinite(delta_obs):
        rng = make_numpy_rng("cluster_boot", comparison_id, cohort_scope, lineage, method_a_name, method_b_name, *seed_tokens)
        diffs_accum: List[np.ndarray] = []
        chunk_sz = 2000
        done = 0
        strata_list = list(strata_indices.values()) if stratify_by_source else [np.arange(n_u, dtype=np.int64)]

        while done < int(n_boot):
            cur = min(chunk_sz, int(n_boot) - done)
            done += cur
            counts = np.zeros((cur, n_u), dtype=np.float64)
            for s_idx in strata_list:
                n_s = int(s_idx.size)
                if n_s == 0:
                    continue
                local_draws = rng.integers(0, n_s, size=(cur, n_s))
                local_arange = np.arange(n_s, dtype=np.int64)
                local_cnt = (local_draws[:, :, None] == local_arange[None, None, :]).sum(axis=1).astype(np.float64)
                counts[:, s_idx] += local_cnt

            auc_a_b = _batch_auroc_from_donor_counts(counts, d_pos_a, d_neg_a)
            auc_b_b = _batch_auroc_from_donor_counts(counts, d_pos_b, d_neg_b)
            diff_b = auc_a_b - auc_b_b
            fin = diff_b[np.isfinite(diff_b)]
            if fin.size > 0:
                diffs_accum.append(fin)

        if diffs_accum:
            all_diffs = np.concatenate(diffs_accum)
            n_valid = int(all_diffs.size)
            ci_lo = float(np.percentile(all_diffs, 2.5))
            ci_hi = float(np.percentile(all_diffs, 97.5))

    p_perm_2s: Optional[float] = None
    p_perm_1s: Optional[float] = None
    actual_n_perm = 0
    if run_swap_permutation and math.isfinite(delta_obs) and n_u >= 1:
        row_u = np.asarray([donor_to_u[str(d)] for d in merged["donor_uid"].astype(str)], dtype=np.int64)
        if n_u <= 12:
            n_cfg = 1 << n_u
            actual_n_perm = n_cfg
            cnt_2s = 0
            cnt_1s = 0
            for mask_int in range(n_cfg):
                donor_swap = np.asarray([(mask_int >> u) & 1 for u in range(n_u)], dtype=bool)
                row_swap = donor_swap[row_u]
                sa_p = np.where(row_swap, s_b, s_a)
                sb_p = np.where(row_swap, s_a, s_b)
                d_p = _weighted_auroc_vectorized(y, sa_p, w_norm) - _weighted_auroc_vectorized(y, sb_p, w_norm)
                if math.isfinite(d_p):
                    if abs(d_p) >= abs(delta_obs) - 1e-15:
                        cnt_2s += 1
                    if d_p >= delta_obs - 1e-15:
                        cnt_1s += 1
            p_perm_2s = float(cnt_2s) / float(n_cfg)
            p_perm_1s = float(cnt_1s) / float(n_cfg)
        elif int(n_perm) > 0:
            actual_n_perm = int(n_perm)
            rng_p = make_numpy_rng(
                "cluster_boot",
                "swap_perm",
                comparison_id,
                cohort_scope,
                lineage,
                method_a_name,
                method_b_name,
                *seed_tokens,
            )
            cnt_2s = 0
            cnt_1s = 0
            for _ in range(actual_n_perm):
                donor_swap = rng_p.integers(0, 2, size=n_u).astype(bool)
                row_swap = donor_swap[row_u]
                sa_p = np.where(row_swap, s_b, s_a)
                sb_p = np.where(row_swap, s_a, s_b)
                d_p = _weighted_auroc_vectorized(y, sa_p, w_norm) - _weighted_auroc_vectorized(y, sb_p, w_norm)
                if math.isfinite(d_p):
                    if abs(d_p) >= abs(delta_obs) - 1e-15:
                        cnt_2s += 1
                    if d_p >= delta_obs - 1e-15:
                        cnt_1s += 1
            p_perm_2s = float(1 + cnt_2s) / float(actual_n_perm + 1)
            p_perm_1s = float(1 + cnt_1s) / float(actual_n_perm + 1)

    return C1C3ComparisonResult(
        comparison_id=comparison_id,
        method_a=method_a_name,
        method_b=method_b_name,
        cohort_scope=cohort_scope,
        lineage=lineage,
        n_common_tumor_lesions=int(len(merged)),
        n_common_tumor_donors=n_u,
        source_strata_counts=strata_counts,
        auroc_a=auroc_a,
        auroc_b=auroc_b,
        delta_auroc=delta_obs,
        boot_ci_lo=ci_lo,
        boot_ci_hi=ci_hi,
        n_boot_requested=int(n_boot),
        n_boot_valid=n_valid,
        stratified_by_source=bool(stratify_by_source),
        swap_permutation_p_two_sided=p_perm_2s,
        swap_permutation_p_one_sided_a_gt_b=p_perm_1s,
        swap_permutation_n_reps=actual_n_perm,
        permutation_metadata=perm_meta,
    )


@dataclass(frozen=True)
class C2NormalFPComparisonRow:
    """Single stratum row of C2 normal false-positive comparison at `C2-Zero` or `C2-Sens75`."""

    working_point: str
    cohort_id: str
    organ_stratum: str
    lineage: str
    model_a: str
    model_b: str
    tau_a: float
    tau_b: float
    tau_source: str
    external_threshold_retuned: bool
    n_common_normal_lesions: int
    n_common_normal_donor_organs: int
    n_common_normal_donors: int
    model_a_donor_fp_count: int
    model_a_donor_fp_rate: float
    model_a_donor_fp_cp_lo: float
    model_a_donor_fp_cp_hi: float
    model_a_donor_fp_cp_1s_ub: float
    model_b_donor_fp_count: int
    model_b_donor_fp_rate: float
    model_b_donor_fp_cp_lo: float
    model_b_donor_fp_cp_hi: float
    model_b_donor_fp_cp_1s_ub: float
    delta_donor_fp_rate_a_minus_b: float
    delta_donor_fp_ci_lo: float
    delta_donor_fp_ci_hi: float
    model_a_donor_organ_fp_rate: float
    model_a_donor_organ_fp_ci_lo: float
    model_a_donor_organ_fp_ci_hi: float
    model_b_donor_organ_fp_rate: float
    model_b_donor_organ_fp_ci_lo: float
    model_b_donor_organ_fp_ci_hi: float
    delta_donor_organ_fp_rate_a_minus_b: float
    delta_donor_organ_fp_ci_lo: float
    delta_donor_organ_fp_ci_hi: float
    model_a_lesion_fp_rate: float
    model_b_lesion_fp_rate: float
    model_a_achieved_ext_lm_sens: float
    model_b_achieved_ext_lm_sens: float
    interpretation_note: str

    def to_dict(self) -> Dict[str, Any]:
        def _f(v: float) -> Optional[float]:
            return None if math.isnan(float(v)) else float(v)

        return {
            "working_point": self.working_point,
            "cohort_id": self.cohort_id,
            "organ_stratum": self.organ_stratum,
            "lineage": self.lineage,
            "model_a": self.model_a,
            "model_b": self.model_b,
            "tau_a": float(self.tau_a),
            "tau_b": float(self.tau_b),
            "tau_source": self.tau_source,
            "external_threshold_retuned": bool(self.external_threshold_retuned),
            "n_common_normal_lesions": int(self.n_common_normal_lesions),
            "n_common_normal_donor_organs": int(self.n_common_normal_donor_organs),
            "n_common_normal_donors": int(self.n_common_normal_donors),
            "model_a_donor_fp_count": int(self.model_a_donor_fp_count),
            "model_a_donor_fp_rate": _f(self.model_a_donor_fp_rate),
            "model_a_donor_fp_cp_lo": _f(self.model_a_donor_fp_cp_lo),
            "model_a_donor_fp_cp_hi": _f(self.model_a_donor_fp_cp_hi),
            "model_a_donor_fp_cp_1s_ub": _f(self.model_a_donor_fp_cp_1s_ub),
            "model_b_donor_fp_count": int(self.model_b_donor_fp_count),
            "model_b_donor_fp_rate": _f(self.model_b_donor_fp_rate),
            "model_b_donor_fp_cp_lo": _f(self.model_b_donor_fp_cp_lo),
            "model_b_donor_fp_cp_hi": _f(self.model_b_donor_fp_cp_hi),
            "model_b_donor_fp_cp_1s_ub": _f(self.model_b_donor_fp_cp_1s_ub),
            "delta_donor_fp_rate_a_minus_b": _f(self.delta_donor_fp_rate_a_minus_b),
            "delta_donor_fp_ci_lo": _f(self.delta_donor_fp_ci_lo),
            "delta_donor_fp_ci_hi": _f(self.delta_donor_fp_ci_hi),
            "model_a_donor_organ_fp_rate": _f(self.model_a_donor_organ_fp_rate),
            "model_a_donor_organ_fp_ci_lo": _f(self.model_a_donor_organ_fp_ci_lo),
            "model_a_donor_organ_fp_ci_hi": _f(self.model_a_donor_organ_fp_ci_hi),
            "model_b_donor_organ_fp_rate": _f(self.model_b_donor_organ_fp_rate),
            "model_b_donor_organ_fp_ci_lo": _f(self.model_b_donor_organ_fp_ci_lo),
            "model_b_donor_organ_fp_ci_hi": _f(self.model_b_donor_organ_fp_ci_hi),
            "delta_donor_organ_fp_rate_a_minus_b": _f(self.delta_donor_organ_fp_rate_a_minus_b),
            "delta_donor_organ_fp_ci_lo": _f(self.delta_donor_organ_fp_ci_lo),
            "delta_donor_organ_fp_ci_hi": _f(self.delta_donor_organ_fp_ci_hi),
            "model_a_lesion_fp_rate": _f(self.model_a_lesion_fp_rate),
            "model_b_lesion_fp_rate": _f(self.model_b_lesion_fp_rate),
            "model_a_achieved_ext_lm_sens": _f(self.model_a_achieved_ext_lm_sens),
            "model_b_achieved_ext_lm_sens": _f(self.model_b_achieved_ext_lm_sens),
            "interpretation_note": self.interpretation_note,
        }


def _compute_achieved_lm_sensitivity(
    df_tum_common: pd.DataFrame,
    score_col: str,
    tau: float,
) -> float:
    if len(df_tum_common) == 0:
        return float("nan")
    metas = [
        BagMeta(
            bag_key=str(r.bag_key),
            cohort_id=str(r.cohort_id),
            donor_uid=str(r.donor_uid),
            tissue_type=str(r.tissue_type),
            lesion_uid=str(r.lesion_uid),
            library_uid=str(r.library_uid),
            lineage=str(r.lineage),
        )
        for r in df_tum_common.itertuples(index=False)
    ]
    w = compute_lesion_weights(metas)
    lm_mask = (df_tum_common["tissue_type"] == "LM").to_numpy(dtype=bool)
    w_lm = w[lm_mask]
    w_sum = float(np.sum(w_lm))
    if w_sum <= 0.0:
        return float("nan")
    s_lm = df_tum_common.loc[lm_mask, score_col].to_numpy(dtype=np.float64)
    return float(np.sum((w_lm / w_sum) * (s_lm >= float(tau))))


def _paired_donor_cluster_boot_c2(
    do_donors: Sequence[str],
    do_pos_a: np.ndarray,
    do_pos_b: np.ndarray,
    *,
    n_boot: int,
    seed_tokens: Tuple[object, ...],
) -> Dict[str, float]:
    out = {
        "a_do_lo": float("nan"),
        "a_do_hi": float("nan"),
        "b_do_lo": float("nan"),
        "b_do_hi": float("nan"),
        "d_do_lo": float("nan"),
        "d_do_hi": float("nan"),
        "d_don_lo": float("nan"),
        "d_don_hi": float("nan"),
    }
    uniq_d = sorted(set(str(d) for d in do_donors))
    n_d = len(uniq_d)
    if int(n_boot) <= 0 or n_d < 2:
        return out
    d_map = {d: i for i, d in enumerate(uniq_d)}
    d_n_org = np.zeros(n_d, dtype=np.float64)
    d_pa = np.zeros(n_d, dtype=np.float64)
    d_pb = np.zeros(n_d, dtype=np.float64)
    d_anya = np.zeros(n_d, dtype=np.float64)
    d_anyb = np.zeros(n_d, dtype=np.float64)
    for d_str, va, vb in zip(do_donors, do_pos_a, do_pos_b):
        i = d_map[str(d_str)]
        d_n_org[i] += 1.0
        d_pa[i] += float(va)
        d_pb[i] += float(vb)
        d_anya[i] = max(d_anya[i], float(va > 0))
        d_anyb[i] = max(d_anyb[i], float(vb > 0))

    rng = make_numpy_rng("cluster_boot", "c2_do", *seed_tokens)
    ra_l: List[np.ndarray] = []
    rb_l: List[np.ndarray] = []
    ddo_l: List[np.ndarray] = []
    ddon_l: List[np.ndarray] = []
    d_ar = np.arange(n_d, dtype=np.int64)
    chunk_sz = 2000
    done = 0
    while done < int(n_boot):
        cur = min(chunk_sz, int(n_boot) - done)
        done += cur
        draws = rng.integers(0, n_d, size=(cur, n_d))
        counts = (draws[:, :, None] == d_ar[None, None, :]).sum(axis=1).astype(np.float64)
        denom = counts @ d_n_org
        ok = denom > 0.0
        if np.any(ok):
            ra = (counts[ok] @ d_pa) / denom[ok]
            rb = (counts[ok] @ d_pb) / denom[ok]
            ra_l.append(ra)
            rb_l.append(rb)
            ddo_l.append(ra - rb)
        da = (counts @ d_anya) / float(n_d)
        db = (counts @ d_anyb) / float(n_d)
        ddon_l.append(da - db)

    if ra_l:
        va_all = np.concatenate(ra_l)
        vb_all = np.concatenate(rb_l)
        vdo_all = np.concatenate(ddo_l)
        out["a_do_lo"] = float(np.percentile(va_all, 2.5))
        out["a_do_hi"] = float(np.percentile(va_all, 97.5))
        out["b_do_lo"] = float(np.percentile(vb_all, 2.5))
        out["b_do_hi"] = float(np.percentile(vb_all, 97.5))
        out["d_do_lo"] = float(np.percentile(vdo_all, 2.5))
        out["d_do_hi"] = float(np.percentile(vdo_all, 97.5))
    if ddon_l:
        vdon_all = np.concatenate(ddon_l)
        out["d_don_lo"] = float(np.percentile(vdon_all, 2.5))
        out["d_don_hi"] = float(np.percentile(vdon_all, 97.5))
    return out


def _eval_c2_normal_stratum(
    df_sub: pd.DataFrame,
    *,
    working_point: str,
    cohort_id: str,
    organ_stratum: str,
    lineage: str,
    model_a_name: str,
    model_b_name: str,
    tau_a: float,
    tau_b: float,
    tau_source: str,
    sens_a: float,
    sens_b: float,
    note: str,
    n_boot: int,
    seed_tokens: Tuple[object, ...],
) -> C2NormalFPComparisonRow:
    n_les = int(len(df_sub))
    if n_les == 0:
        return C2NormalFPComparisonRow(
            working_point=working_point,
            cohort_id=cohort_id,
            organ_stratum=organ_stratum,
            lineage=lineage,
            model_a=model_a_name,
            model_b=model_b_name,
            tau_a=float(tau_a),
            tau_b=float(tau_b),
            tau_source=tau_source,
            external_threshold_retuned=False,
            n_common_normal_lesions=0,
            n_common_normal_donor_organs=0,
            n_common_normal_donors=0,
            model_a_donor_fp_count=0,
            model_a_donor_fp_rate=float("nan"),
            model_a_donor_fp_cp_lo=float("nan"),
            model_a_donor_fp_cp_hi=float("nan"),
            model_a_donor_fp_cp_1s_ub=float("nan"),
            model_b_donor_fp_count=0,
            model_b_donor_fp_rate=float("nan"),
            model_b_donor_fp_cp_lo=float("nan"),
            model_b_donor_fp_cp_hi=float("nan"),
            model_b_donor_fp_cp_1s_ub=float("nan"),
            delta_donor_fp_rate_a_minus_b=float("nan"),
            delta_donor_fp_ci_lo=float("nan"),
            delta_donor_fp_ci_hi=float("nan"),
            model_a_donor_organ_fp_rate=float("nan"),
            model_a_donor_organ_fp_ci_lo=float("nan"),
            model_a_donor_organ_fp_ci_hi=float("nan"),
            model_b_donor_organ_fp_rate=float("nan"),
            model_b_donor_organ_fp_ci_lo=float("nan"),
            model_b_donor_organ_fp_ci_hi=float("nan"),
            delta_donor_organ_fp_rate_a_minus_b=float("nan"),
            delta_donor_organ_fp_ci_lo=float("nan"),
            delta_donor_organ_fp_ci_hi=float("nan"),
            model_a_lesion_fp_rate=float("nan"),
            model_b_lesion_fp_rate=float("nan"),
            model_a_achieved_ext_lm_sens=sens_a,
            model_b_achieved_ext_lm_sens=sens_b,
            interpretation_note=note,
        )

    sa_les = df_sub["s_bar_a"].to_numpy(dtype=np.float64)
    sb_les = df_sub["s_bar_b"].to_numpy(dtype=np.float64)
    a_les_fp = float(np.mean(sa_les >= float(tau_a)))
    b_les_fp = float(np.mean(sb_les >= float(tau_b)))

    # Resolve replicate libraries within lesion_uid first, then donor x organ!
    les_grp = df_sub.groupby(["donor_uid", "organ_code", "lesion_uid"], sort=True)
    les_df = les_grp[["s_bar_a", "s_bar_b"]].mean().reset_index()
    do_grp = les_df.groupby(["donor_uid", "organ_code"], sort=True)
    do_sa = do_grp["s_bar_a"].mean().to_numpy(dtype=np.float64)
    do_sb = do_grp["s_bar_b"].mean().to_numpy(dtype=np.float64)
    do_pos_a = (do_sa >= float(tau_a)).astype(np.int64)
    do_pos_b = (do_sb >= float(tau_b)).astype(np.int64)
    n_do = int(len(do_pos_a))
    a_do_fp = float(np.mean(do_pos_a))
    b_do_fp = float(np.mean(do_pos_b))

    do_donors = [str(k[0]) for k in do_grp.groups.keys()]
    d_any_a: Dict[str, int] = {}
    d_any_b: Dict[str, int] = {}
    for d_str, va, vb in zip(do_donors, do_pos_a, do_pos_b):
        d_any_a[d_str] = max(d_any_a.get(d_str, 0), int(va))
        d_any_b[d_str] = max(d_any_b.get(d_str, 0), int(vb))
    n_don = len(d_any_a)
    a_cnt = int(sum(d_any_a.values()))
    b_cnt = int(sum(d_any_b.values()))
    a_rate = float(a_cnt) / float(n_don)
    b_rate = float(b_cnt) / float(n_don)
    a_lo, a_hi, a_ub = clopper_pearson_ci(a_cnt, n_don)
    b_lo, b_hi, b_ub = clopper_pearson_ci(b_cnt, n_don)

    boot_cis = _paired_donor_cluster_boot_c2(
        do_donors,
        do_pos_a,
        do_pos_b,
        n_boot=int(n_boot),
        seed_tokens=(working_point, cohort_id, organ_stratum, lineage, model_a_name, model_b_name, *seed_tokens),
    )

    return C2NormalFPComparisonRow(
        working_point=working_point,
        cohort_id=cohort_id,
        organ_stratum=organ_stratum,
        lineage=lineage,
        model_a=model_a_name,
        model_b=model_b_name,
        tau_a=float(tau_a),
        tau_b=float(tau_b),
        tau_source=tau_source,
        external_threshold_retuned=False,
        n_common_normal_lesions=n_les,
        n_common_normal_donor_organs=n_do,
        n_common_normal_donors=n_don,
        model_a_donor_fp_count=a_cnt,
        model_a_donor_fp_rate=a_rate,
        model_a_donor_fp_cp_lo=a_lo,
        model_a_donor_fp_cp_hi=a_hi,
        model_a_donor_fp_cp_1s_ub=a_ub,
        model_b_donor_fp_count=b_cnt,
        model_b_donor_fp_rate=b_rate,
        model_b_donor_fp_cp_lo=b_lo,
        model_b_donor_fp_cp_hi=b_hi,
        model_b_donor_fp_cp_1s_ub=b_ub,
        delta_donor_fp_rate_a_minus_b=a_rate - b_rate,
        delta_donor_fp_ci_lo=boot_cis["d_don_lo"],
        delta_donor_fp_ci_hi=boot_cis["d_don_hi"],
        model_a_donor_organ_fp_rate=a_do_fp,
        model_a_donor_organ_fp_ci_lo=boot_cis["a_do_lo"],
        model_a_donor_organ_fp_ci_hi=boot_cis["a_do_hi"],
        model_b_donor_organ_fp_rate=b_do_fp,
        model_b_donor_organ_fp_ci_lo=boot_cis["b_do_lo"],
        model_b_donor_organ_fp_ci_hi=boot_cis["b_do_hi"],
        delta_donor_organ_fp_rate_a_minus_b=a_do_fp - b_do_fp,
        delta_donor_organ_fp_ci_lo=boot_cis["d_do_lo"],
        delta_donor_organ_fp_ci_hi=boot_cis["d_do_hi"],
        model_a_lesion_fp_rate=a_les_fp,
        model_b_lesion_fp_rate=b_les_fp,
        model_a_achieved_ext_lm_sens=sens_a,
        model_b_achieved_ext_lm_sens=sens_b,
        interpretation_note=note,
    )


def _validate_and_filter_c2_input(
    df_in: pd.DataFrame,
    *,
    traceable_225857_donors: Optional[Sequence[str]],
) -> pd.DataFrame:
    """Enforce mandatory E-MTAB-11536 organ/stimulation metadata & GSE225857 traceability."""
    has_emtab = bool((df_in["cohort_id"].astype(str) == "E-MTAB-11536").any()) if len(df_in) > 0 else False
    if has_emtab:
        if "organ_code" not in df_in.columns or "stimulation_condition" not in df_in.columns:
            raise ValueError(
                "E-MTAB-11536 C2 routing requires explicit 'organ_code' (LV/CL/CA) and 'stimulation_condition' "
                "metadata columns; refusing to fabricate fallback values!"
            )
        em_rows = df_in[df_in["cohort_id"].astype(str) == "E-MTAB-11536"]
        stims = em_rows["stimulation_condition"].astype(str).str.strip()
        if (stims == "").any() or em_rows["stimulation_condition"].isna().any():
            raise ValueError("E-MTAB-11536 rows contain missing/empty stimulation_condition metadata!")
        unstim_em = em_rows[stims.str.lower() == "unstimulated"]
        bad_orgs = sorted(set(unstim_em["organ_code"].astype(str).tolist()) - set(EMTAB_REQUIRED_ORGANS))
        if bad_orgs:
            raise ValueError(
                f"E-MTAB-11536 unstimulated rows have invalid organ_code {bad_orgs}; expected {EMTAB_REQUIRED_ORGANS}!"
            )

    sub = df_in[~df_in["is_abstained"].astype(bool)].copy()
    if "organ_code" not in sub.columns:
        sub["organ_code"] = sub["tissue_type"].astype(str)
    else:
        oc = sub["organ_code"].astype(str).str.strip()
        sub["organ_code"] = np.where(oc == "", sub["tissue_type"].astype(str), oc)

    if traceable_225857_donors is not None:
        allow_225 = set(str(d) for d in traceable_225857_donors)
        # Fail-CLOSED: empty allow_225 admits ZERO GSE225857 donors!
        sub = sub[
            (sub["cohort_id"].astype(str) != "GSE225857")
            | sub["donor_uid"].astype(str).isin(allow_225)
            | sub["donor_uid"].astype(str).map(lambda s: s.split("::")[-1] in allow_225)
        ]
    elif "is_traceable_unique" in sub.columns:
        sub = sub[sub["is_traceable_unique"].astype(bool)]

    if "stimulation_condition" in sub.columns:
        sub = sub[
            (sub["cohort_id"].astype(str) != "E-MTAB-11536")
            | (sub["stimulation_condition"].astype(str).str.strip().str.lower() == "unstimulated")
        ]
    return sub


def compare_c2_normal_fp_dual_working_points(
    df_model_a: pd.DataFrame,
    df_model_b: pd.DataFrame,
    *,
    tau_sens75_a: float,
    tau_sens75_b: float,
    model_a_name: str = "PairedBgMIL",
    model_b_name: str = "Paired-ABMIL",
    lineage: str = "ALL",
    traceable_225857_donors: Optional[Sequence[str]] = None,
    n_boot: int = 10000,
    seed_tokens: Tuple[object, ...] = (),
) -> List[C2NormalFPComparisonRow]:
    """Compare normal FP rates at BOTH `C2-Zero` and `C2-Sens75` strictly on common evaluable normal donors."""
    if not (math.isfinite(float(tau_sens75_a)) and math.isfinite(float(tau_sens75_b))):
        raise ValueError("Frozen M5 Dev OOF tau_sens75_a and tau_sens75_b must be finite floats.")

    emtab_in_scope = bool(
        (len(df_model_a) > 0 and (df_model_a["cohort_id"].astype(str) == "E-MTAB-11536").any())
        or (len(df_model_b) > 0 and (df_model_b["cohort_id"].astype(str) == "E-MTAB-11536").any())
    )

    a_clean = _validate_and_filter_c2_input(df_model_a, traceable_225857_donors=traceable_225857_donors)
    b_clean = _validate_and_filter_c2_input(df_model_b, traceable_225857_donors=traceable_225857_donors)

    # Collapse technical library replicates within lesion FIRST (`P1-09` & `P1-10`) before intersecting lesions!
    c2_les_cols = ["cohort_id", "donor_uid", "tissue_type", "organ_code", "lesion_uid"]
    if len(a_clean) > 0:
        a_les = a_clean.groupby(c2_les_cols, sort=True, as_index=False).agg(
            s_bar_a=("s_bar", "mean"),
            lineage=("lineage", "first"),
        )
    else:
        a_les = pd.DataFrame(columns=[*c2_les_cols, "s_bar_a", "lineage"])

    if len(b_clean) > 0:
        b_les = b_clean.groupby(c2_les_cols, sort=True, as_index=False).agg(
            s_bar_b=("s_bar", "mean"),
        )
    else:
        b_les = pd.DataFrame(columns=[*c2_les_cols, "s_bar_b"])

    merged_all = pd.merge(
        a_les,
        b_les,
        on=c2_les_cols,
        how="inner",
    ).sort_values(c2_les_cols).reset_index(drop=True)
    if len(merged_all) > 0:
        merged_all["library_uid"] = merged_all["lesion_uid"].astype(str)
        merged_all["bag_key"] = (
            merged_all["cohort_id"].astype(str)
            + "::"
            + merged_all["donor_uid"].astype(str)
            + "::"
            + merged_all["tissue_type"].astype(str)
            + "::"
            + merged_all["lesion_uid"].astype(str)
            + "::"
            + merged_all["lineage"].astype(str)
        )

    tum_common = merged_all[merged_all["tissue_type"].isin(["PT", "LM"])].copy()
    sens_a_zero = _compute_achieved_lm_sensitivity(tum_common, "s_bar_a", 0.0)
    sens_b_zero = _compute_achieved_lm_sensitivity(tum_common, "s_bar_b", 0.0)
    sens_a_s75 = _compute_achieved_lm_sensitivity(tum_common, "s_bar_a", float(tau_sens75_a))
    sens_b_s75 = _compute_achieved_lm_sensitivity(tum_common, "s_bar_b", float(tau_sens75_b))

    norm_common = merged_all[
        merged_all["tissue_type"].isin(VALID_NORMAL_TISSUES) | merged_all["organ_code"].isin(VALID_NORMAL_TISSUES)
    ].copy()
    norm_common = norm_common[~norm_common["tissue_type"].isin(["PT", "LM"])].copy()

    cohorts_present = sorted(
        set(norm_common["cohort_id"].astype(str).unique().tolist())
        | ({"E-MTAB-11536"} if emtab_in_scope else set())
    )

    strata_slices: List[Tuple[str, str, pd.DataFrame]] = []
    for cid in cohorts_present:
        sub_c = norm_common[norm_common["cohort_id"].astype(str) == cid]
        if cid == "E-MTAB-11536":
            # MANDATORY: emit ALL THREE E-MTAB-11536 organ rows (LV, CL, CA) separately, even if 0 evaluable donors!
            for org in EMTAB_REQUIRED_ORGANS:
                sub_org = sub_c[sub_c["organ_code"].astype(str) == org]
                strata_slices.append((cid, org, sub_org))
        elif cid == "GSE225857":
            for org in ("NC", "NL"):
                sub_org = sub_c[sub_c["tissue_type"].astype(str) == org]
                if len(sub_org) > 0:
                    strata_slices.append((cid, org, sub_org))
            if len(sub_c) > 0:
                strata_slices.append((cid, "NC+NL", sub_c))
        else:
            organs_c = sorted(sub_c["organ_code"].astype(str).unique().tolist())
            for org in organs_c:
                sub_org = sub_c[sub_c["organ_code"].astype(str) == org]
                if len(sub_org) > 0:
                    strata_slices.append((cid, org, sub_org))
            if len(organs_c) > 1:
                strata_slices.append((cid, "+".join(organs_c), sub_c))

    if len(norm_common) > 0:
        strata_slices.append(("EXT_E1_ALL_NORMAL", "EXT_E1_NORMAL_POOLED", norm_common))

    rows: List[C2NormalFPComparisonRow] = []
    for wp, t_a, t_b, t_src, s_a, s_b, note in (
        ("C2-Zero", 0.0, 0.0, "FROZEN_M5_ZERO", sens_a_zero, sens_b_zero, C2_ZERO_INTERPRETATION_NOTE),
        (
            "C2-Sens75",
            float(tau_sens75_a),
            float(tau_sens75_b),
            "FROZEN_M5_DEV_OOF_SENS75",
            sens_a_s75,
            sens_b_s75,
            C2_SENS75_INTERPRETATION_NOTE,
        ),
    ):
        for cid, org_lbl, df_sl in strata_slices:
            rows.append(
                _eval_c2_normal_stratum(
                    df_sl,
                    working_point=wp,
                    cohort_id=cid,
                    organ_stratum=org_lbl,
                    lineage=lineage,
                    model_a_name=model_a_name,
                    model_b_name=model_b_name,
                    tau_a=t_a,
                    tau_b=t_b,
                    tau_source=t_src,
                    sens_a=s_a,
                    sens_b=s_b,
                    note=note,
                    n_boot=int(n_boot),
                    seed_tokens=seed_tokens,
                )
            )
    return rows


@dataclass(frozen=True)
class TaskBCommonLesionComparison:
    """Paired Task B comparison restricted to exact per-(donor, tissue) common non-abstained lesions."""

    method_a: str
    method_b: str
    n_common_paired_donors: int
    n_common_lesions_total: int
    mean_dt_a: float
    mean_dt_b: float
    mean_diff_dt_a_minus_b: float
    boot_diff_dt_ci_lo: float
    boot_diff_dt_ci_hi: float
    wins_a: int
    ties_a: int
    losses_a: int
    half_win_a: float
    nontie_concordance_a: float
    wins_b: int
    ties_b: int
    losses_b: int
    half_win_b: float
    nontie_concordance_b: float
    delta_half_win_a_minus_b: float
    delta_nontie_concordance_a_minus_b: float
    donor_dt_a: Dict[str, float]
    donor_dt_b: Dict[str, float]

    def to_dict(
        self,
        *,
        protocol: str = "",
        cohort_scope: str = "EXT_E1",
        lineage: str = "",
        comparison_id: str = "",
    ) -> Dict[str, Any]:
        def _f(v: float) -> Optional[float]:
            return None if math.isnan(float(v)) else float(v)

        return {
            "protocol": protocol,
            "cohort_scope": cohort_scope,
            "lineage": lineage,
            "comparison_id": comparison_id,
            "method_a": self.method_a,
            "method_b": self.method_b,
            "n_common_paired_donors": int(self.n_common_paired_donors),
            "n_common_lesions_total": int(self.n_common_lesions_total),
            "mean_dt_a": _f(self.mean_dt_a),
            "mean_dt_b": _f(self.mean_dt_b),
            "mean_diff_dt_a_minus_b": _f(self.mean_diff_dt_a_minus_b),
            "boot_diff_dt_ci_lo": _f(self.boot_diff_dt_ci_lo),
            "boot_diff_dt_ci_hi": _f(self.boot_diff_dt_ci_hi),
            "wins_a": int(self.wins_a),
            "ties_a": int(self.ties_a),
            "losses_a": int(self.losses_a),
            "half_win_a": _f(self.half_win_a),
            "nontie_concordance_a": _f(self.nontie_concordance_a),
            "wins_b": int(self.wins_b),
            "ties_b": int(self.ties_b),
            "losses_b": int(self.losses_b),
            "half_win_b": _f(self.half_win_b),
            "nontie_concordance_b": _f(self.nontie_concordance_b),
            "delta_half_win_a_minus_b": _f(self.delta_half_win_a_minus_b),
            "delta_nontie_concordance_a_minus_b": _f(self.delta_nontie_concordance_a_minus_b),
        }


def compare_task_b_common_lesions(
    df_method_a: pd.DataFrame,
    df_method_b: pd.DataFrame,
    *,
    method_a_name: str = "MethodA",
    method_b_name: str = "MethodB",
    tie_tol: float = 1e-12,
    n_boot: int = 10000,
    seed_tokens: Tuple[object, ...] = (),
) -> TaskBCommonLesionComparison:
    """Compare Task B `D_T` across two methods strictly on common non-abstained lesions `L_{i,t}^{A cap B}`."""
    a_ok = df_method_a[
        (~df_method_a["is_abstained"].astype(bool)) & (df_method_a["tissue_type"].isin(["PT", "LM"]))
    ]
    b_ok = df_method_b[
        (~df_method_b["is_abstained"].astype(bool)) & (df_method_b["tissue_type"].isin(["PT", "LM"]))
    ]
    # Resolve replicate libraries within each method's lesion_uid FIRST (`P1-10`),
    # THEN intersect on `(donor_uid, tissue_type, lesion_uid)`!
    tb_les_cols = ["donor_uid", "tissue_type", "lesion_uid"]
    if len(a_ok) > 0:
        a_les = a_ok.groupby(tb_les_cols, sort=True, as_index=False).agg(s_bar_a=("s_bar", "mean"))
    else:
        a_les = pd.DataFrame(columns=[*tb_les_cols, "s_bar_a"])
    if len(b_ok) > 0:
        b_les = b_ok.groupby(tb_les_cols, sort=True, as_index=False).agg(s_bar_b=("s_bar", "mean"))
    else:
        b_les = pd.DataFrame(columns=[*tb_les_cols, "s_bar_b"])

    les_means = pd.merge(
        a_les,
        b_les,
        on=tb_les_cols,
        how="inner",
    ).sort_values(tb_les_cols).reset_index(drop=True)

    dt_a: Dict[str, float] = {}
    dt_b: Dict[str, float] = {}
    n_les_used = 0

    if len(les_means) > 0:
        for donor, grp in les_means.groupby("donor_uid", sort=True):
            pt_g = grp[grp["tissue_type"] == "PT"]
            lm_g = grp[grp["tissue_type"] == "LM"]
            if len(pt_g) >= 1 and len(lm_g) >= 1:
                d_str = str(donor)
                dt_a[d_str] = float(lm_g["s_bar_a"].mean() - pt_g["s_bar_a"].mean())
                dt_b[d_str] = float(lm_g["s_bar_b"].mean() - pt_g["s_bar_b"].mean())
                n_les_used += int(len(pt_g) + len(lm_g))

    def _wtl(vals: Sequence[float]) -> Tuple[int, int, int, float, float]:
        n_p = len(vals)
        if n_p == 0:
            return 0, 0, 0, float("nan"), float("nan")
        w = sum(1 for v in vals if v >= tie_tol)
        t = sum(1 for v in vals if abs(v) < tie_tol)
        lo = sum(1 for v in vals if v <= -tie_tol)
        hw = float(w + 0.5 * t) / float(n_p)
        nt = float(w) / float(w + lo) if (w + lo) > 0 else float("nan")
        return w, t, lo, hw, nt

    donors_sorted = sorted(dt_a.keys())
    va = [dt_a[d] for d in donors_sorted]
    vb = [dt_b[d] for d in donors_sorted]
    wa, ta, la, hwa, nta = _wtl(va)
    wb, tb, lb, hwb, ntb = _wtl(vb)

    ci_lo = ci_hi = float("nan")
    if len(va) >= 2 and int(n_boot) > 0:
        diffs = np.asarray(va, dtype=np.float64) - np.asarray(vb, dtype=np.float64)
        rng = make_numpy_rng("cluster_boot", "task_b_common", method_a_name, method_b_name, *seed_tokens)
        idx = rng.integers(0, len(diffs), size=(int(n_boot), len(diffs)))
        b_means = np.mean(diffs[idx], axis=1)
        ci_lo = float(np.percentile(b_means, 2.5))
        ci_hi = float(np.percentile(b_means, 97.5))

    return TaskBCommonLesionComparison(
        method_a=method_a_name,
        method_b=method_b_name,
        n_common_paired_donors=len(va),
        n_common_lesions_total=n_les_used,
        mean_dt_a=float(np.mean(va)) if va else float("nan"),
        mean_dt_b=float(np.mean(vb)) if vb else float("nan"),
        mean_diff_dt_a_minus_b=float(np.mean(np.asarray(va) - np.asarray(vb))) if va else float("nan"),
        boot_diff_dt_ci_lo=ci_lo,
        boot_diff_dt_ci_hi=ci_hi,
        wins_a=wa,
        ties_a=ta,
        losses_a=la,
        half_win_a=hwa,
        nontie_concordance_a=nta,
        wins_b=wb,
        ties_b=tb,
        losses_b=lb,
        half_win_b=hwb,
        nontie_concordance_b=ntb,
        delta_half_win_a_minus_b=(hwa - hwb) if (math.isfinite(hwa) and math.isfinite(hwb)) else float("nan"),
        delta_nontie_concordance_a_minus_b=(nta - ntb) if (math.isfinite(nta) and math.isfinite(ntb)) else float("nan"),
        donor_dt_a=dt_a,
        donor_dt_b=dt_b,
    )


__all__ = [
    "C1C3ComparisonResult",
    "C1_C3_EXCHANGEABILITY_CITATION",
    "C1_C3_EXCHANGEABILITY_NOTE",
    "C1_C3_NULL_ASSUMPTION",
    "C2NormalFPComparisonRow",
    "C2_COMPARISON_COLUMNS",
    "C2_SENS75_INTERPRETATION_NOTE",
    "C2_ZERO_INTERPRETATION_NOTE",
    "EMTAB_REQUIRED_ORGANS",
    "TASK_B_COMMON_COLUMNS",
    "TaskBCommonLesionComparison",
    "VALID_NORMAL_TISSUES",
    "compare_c1_c3_delta_auroc",
    "compare_c2_normal_fp_dual_working_points",
    "compare_task_b_common_lesions",
]

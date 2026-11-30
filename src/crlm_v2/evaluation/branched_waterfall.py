"""M6 Dual-Branch Attrition Waterfall (Physical Fork After Step 4 for F1 vs F2).

Implements V2.7 Master Specification §2.2 item 1 & Part 05 §3 item 2:
- Common Trunk:
    Step 1: Clinical upper bound (donors, tumor_pairs, quartets, donor_tissues)
    Step 2: `TRACEABLE_UNIQUE` clinical identity gate (excluding untraceable codes like `s0816`)
    Step 3: Pure lineage bag `>= 50` cells (counting distinct `lesion_uid`s!)
    Step 4: Target subpopulation `>= 20` cells AND complete frozen `G_conf_denom` measured (`L_c > 0`),
            resolving replicate libraries within `lesion_uid` FIRST before `(donor, tissue)` mean!
- Physical Fork After Step 4 (mutually non-interfering branches!):
    * **Branch A (F1 Tumor Pairs)**:
        - `5A`: Eligible tumor-paired donors `n_pair` (includes ties; `mu_all_pairs` includes ties!)
        - `6A1`: Exact/near ties `n_tie` (`|Delta_i| < 1e-12`)
        - `6A2`: Non-tie paired donors `m_nontie` (`|Delta_i| >= 1e-12`) feeding F1 sign-flip & binomial tests
    * **Branch B (F2 Complete Quartets)**:
        - Directly extracts ALL Step-4 complete 4-tissue donors `Q_ext` (`n_Q_ext`),
          **STRICTLY RETAINING 100% OF F1-TIED DONORS** (`|D_T| < 1e-12` MUST NOT be dropped from F2!).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from crlm_v2.biology.reference_panel_hk import (
    CONF_SCORE_NE_INCOMPLETE_PANEL,
    CONF_SCORE_NE_LOW_SUBPOP,
    CONF_SCORE_NE_UNMEASURABLE_SUBPOP,
    CONF_SCORE_NE_ZERO_DENOM,
    CONF_SCORE_OK,
    ConfirmatoryLesionScore,
)
from crlm_v2.encoders.fold_pca import BagExpressionInput
from crlm_v2.evaluation.confirmatory_scorer import aggregate_confirmatory_scores_lesion_equal


WATERFALL_TIE_TOL: float = 1e-12

WATERFALL_FLAT_COLUMNS: Tuple[str, ...] = (
    "candidate_id",
    "program_id",
    "lineage",
    "subpop_enum",
    "cohort_scope",
    "step1_clinical_donors",
    "step1_clinical_tumor_pairs",
    "step1_clinical_quartets",
    "step1_clinical_donor_tissues",
    "step2_traceable_donors",
    "step2_traceable_tumor_pairs",
    "step2_traceable_quartets",
    "step2_traceable_donor_tissues",
    "step3_pure_ge50_donor_tissues",
    "step3_pure_ge50_lesions",
    "step3_pure_ge50_tumor_pairs",
    "step3_pure_ge50_quartets",
    "step4_subpop_ge20_full_denom_donor_tissues",
    "step4_subpop_ge20_full_denom_lesions",
    "step4_fail_subpop_unmeasurable",
    "step4_fail_subpop_lt20",
    "step4_fail_incomplete_denom",
    "step4_fail_zero_denom",
    "step4_tumor_pairs",
    "step4_quartets",
    "branch_a_n_pair",
    "branch_a_n_tie",
    "branch_a_m_nontie",
    "branch_a_n_concordant",
    "branch_a_mu_all_pairs",
    "branch_a_nontie_concordance",
    "branch_b_n_q_ext",
    "branch_b_n_ties_retained_in_f2",
    "f2_retains_all_step4_quartets_including_ties",
)


@dataclass(frozen=True)
class BranchedWaterfallResult:
    """Complete dual-branch attrition waterfall for one `(candidate, cohort_scope)`."""

    candidate_id: str
    program_id: str
    lineage: str
    subpop_enum: str
    cohort_scope: str
    step1_clinical_donors: int
    step1_clinical_tumor_pairs: int
    step1_clinical_quartets: int
    step1_clinical_donor_tissues: int
    step2_traceable_donors: int
    step2_traceable_tumor_pairs: int
    step2_traceable_quartets: int
    step2_traceable_donor_tissues: int
    step3_pure_ge50_donor_tissues: int
    step3_pure_ge50_lesions: int
    step3_pure_ge50_tumor_pairs: int
    step3_pure_ge50_quartets: int
    step4_subpop_ge20_full_denom_donor_tissues: int
    step4_subpop_ge20_full_denom_lesions: int
    step4_fail_subpop_unmeasurable: int
    step4_fail_subpop_lt20: int
    step4_fail_incomplete_denom: int
    step4_fail_zero_denom: int
    step4_tumor_pairs: int
    step4_quartets: int
    branch_a_n_pair: int
    branch_a_n_tie: int
    branch_a_m_nontie: int
    branch_a_n_concordant: int
    branch_a_mu_all_pairs: float
    branch_a_nontie_concordance: float
    branch_a_pair_donors: Tuple[str, ...]
    branch_a_all_pair_deltas: Tuple[float, ...]
    branch_a_nontie_deltas: Tuple[float, ...]
    branch_b_n_q_ext: int
    branch_b_n_ties_retained_in_f2: int
    branch_b_quartet_donors: Tuple[str, ...]
    branch_b_q_dt: Tuple[float, ...]
    branch_b_q_dn: Tuple[float, ...]

    def to_flat_dict(self) -> Dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "program_id": self.program_id,
            "lineage": self.lineage,
            "subpop_enum": self.subpop_enum,
            "cohort_scope": self.cohort_scope,
            "step1_clinical_donors": int(self.step1_clinical_donors),
            "step1_clinical_tumor_pairs": int(self.step1_clinical_tumor_pairs),
            "step1_clinical_quartets": int(self.step1_clinical_quartets),
            "step1_clinical_donor_tissues": int(self.step1_clinical_donor_tissues),
            "step2_traceable_donors": int(self.step2_traceable_donors),
            "step2_traceable_tumor_pairs": int(self.step2_traceable_tumor_pairs),
            "step2_traceable_quartets": int(self.step2_traceable_quartets),
            "step2_traceable_donor_tissues": int(self.step2_traceable_donor_tissues),
            "step3_pure_ge50_donor_tissues": int(self.step3_pure_ge50_donor_tissues),
            "step3_pure_ge50_lesions": int(self.step3_pure_ge50_lesions),
            "step3_pure_ge50_tumor_pairs": int(self.step3_pure_ge50_tumor_pairs),
            "step3_pure_ge50_quartets": int(self.step3_pure_ge50_quartets),
            "step4_subpop_ge20_full_denom_donor_tissues": int(self.step4_subpop_ge20_full_denom_donor_tissues),
            "step4_subpop_ge20_full_denom_lesions": int(self.step4_subpop_ge20_full_denom_lesions),
            "step4_fail_subpop_unmeasurable": int(self.step4_fail_subpop_unmeasurable),
            "step4_fail_subpop_lt20": int(self.step4_fail_subpop_lt20),
            "step4_fail_incomplete_denom": int(self.step4_fail_incomplete_denom),
            "step4_fail_zero_denom": int(self.step4_fail_zero_denom),
            "step4_tumor_pairs": int(self.step4_tumor_pairs),
            "step4_quartets": int(self.step4_quartets),
            "branch_a_n_pair": int(self.branch_a_n_pair),
            "branch_a_n_tie": int(self.branch_a_n_tie),
            "branch_a_m_nontie": int(self.branch_a_m_nontie),
            "branch_a_n_concordant": int(self.branch_a_n_concordant),
            "branch_a_mu_all_pairs": (
                None if math.isnan(self.branch_a_mu_all_pairs) else float(self.branch_a_mu_all_pairs)
            ),
            "branch_a_nontie_concordance": (
                None if math.isnan(self.branch_a_nontie_concordance) else float(self.branch_a_nontie_concordance)
            ),
            "branch_b_n_q_ext": int(self.branch_b_n_q_ext),
            "branch_b_n_ties_retained_in_f2": int(self.branch_b_n_ties_retained_in_f2),
            "f2_retains_all_step4_quartets_including_ties": bool(self.branch_b_n_q_ext == self.step4_quartets),
        }


def build_branched_waterfall_from_donor_deltas(
    *,
    tumor_pair_dt: Mapping[str, float],
    normal_pair_dn: Mapping[str, float],
    candidate_id: str = "CAND_1",
    program_id: str = "PROG_1",
    lineage: str = "Myeloid",
    subpop_enum: str = "All_Myeloid",
    cohort_scope: str = "EXT_E1",
    step1_clinical_donors: Optional[int] = None,
    step1_clinical_tumor_pairs: Optional[int] = None,
    step1_clinical_quartets: Optional[int] = None,
    step1_clinical_donor_tissues: Optional[int] = None,
    step2_traceable_donors: Optional[int] = None,
    step2_traceable_tumor_pairs: Optional[int] = None,
    step2_traceable_quartets: Optional[int] = None,
    step2_traceable_donor_tissues: Optional[int] = None,
    step3_pure_ge50_donor_tissues: Optional[int] = None,
    step3_pure_ge50_lesions: Optional[int] = None,
    step3_pure_ge50_tumor_pairs: Optional[int] = None,
    step3_pure_ge50_quartets: Optional[int] = None,
    step4_subpop_ge20_full_denom_donor_tissues: Optional[int] = None,
    step4_subpop_ge20_full_denom_lesions: Optional[int] = None,
    step4_fail_subpop_unmeasurable: int = 0,
    step4_fail_subpop_lt20: int = 0,
    step4_fail_incomplete_denom: int = 0,
    step4_fail_zero_denom: int = 0,
    tie_tol: float = WATERFALL_TIE_TOL,
) -> BranchedWaterfallResult:
    """Build exact physically forked F1/F2 waterfall directly from Step-4 donor-level `(D_T, D_N)` maps."""
    clean_dt = {str(d): float(v) for d, v in sorted(tumor_pair_dt.items()) if math.isfinite(float(v))}
    clean_dn = {str(d): float(v) for d, v in sorted(normal_pair_dn.items()) if math.isfinite(float(v))}

    pair_donors = tuple(sorted(clean_dt.keys()))
    all_pair_deltas = tuple(clean_dt[d] for d in pair_donors)
    n_pair = len(pair_donors)

    tie_donors = {d for d in pair_donors if abs(clean_dt[d]) < float(tie_tol)}
    nontie_deltas = tuple(clean_dt[d] for d in pair_donors if d not in tie_donors)
    n_tie = len(tie_donors)
    m_nontie = len(nontie_deltas)
    n_conc = sum(1 for v in nontie_deltas if v > 0.0)
    mu_all = float(np.mean(all_pair_deltas)) if n_pair > 0 else float("nan")
    nontie_conc = float(n_conc) / float(m_nontie) if m_nontie > 0 else float("nan")

    # Physical fork: Branch B takes ALL Step-4 quartets (100% ties retained!)
    q_donors = tuple(sorted(set(clean_dt.keys()) & set(clean_dn.keys())))
    q_dt = tuple(clean_dt[d] for d in q_donors)
    q_dn = tuple(clean_dn[d] for d in q_donors)
    n_q = len(q_donors)
    n_q_ties_retained = sum(1 for d in q_donors if d in tie_donors)

    all_donors_cnt = len(set(clean_dt.keys()) | set(clean_dn.keys()))
    default_dt_cnt = 2 * n_pair + 2 * len(clean_dn)

    return BranchedWaterfallResult(
        candidate_id=candidate_id,
        program_id=program_id,
        lineage=lineage,
        subpop_enum=subpop_enum,
        cohort_scope=cohort_scope,
        step1_clinical_donors=all_donors_cnt if step1_clinical_donors is None else int(step1_clinical_donors),
        step1_clinical_tumor_pairs=n_pair if step1_clinical_tumor_pairs is None else int(step1_clinical_tumor_pairs),
        step1_clinical_quartets=n_q if step1_clinical_quartets is None else int(step1_clinical_quartets),
        step1_clinical_donor_tissues=(
            default_dt_cnt if step1_clinical_donor_tissues is None else int(step1_clinical_donor_tissues)
        ),
        step2_traceable_donors=all_donors_cnt if step2_traceable_donors is None else int(step2_traceable_donors),
        step2_traceable_tumor_pairs=n_pair if step2_traceable_tumor_pairs is None else int(step2_traceable_tumor_pairs),
        step2_traceable_quartets=n_q if step2_traceable_quartets is None else int(step2_traceable_quartets),
        step2_traceable_donor_tissues=(
            default_dt_cnt if step2_traceable_donor_tissues is None else int(step2_traceable_donor_tissues)
        ),
        step3_pure_ge50_donor_tissues=(
            default_dt_cnt if step3_pure_ge50_donor_tissues is None else int(step3_pure_ge50_donor_tissues)
        ),
        step3_pure_ge50_lesions=(
            default_dt_cnt if step3_pure_ge50_lesions is None else int(step3_pure_ge50_lesions)
        ),
        step3_pure_ge50_tumor_pairs=n_pair if step3_pure_ge50_tumor_pairs is None else int(step3_pure_ge50_tumor_pairs),
        step3_pure_ge50_quartets=n_q if step3_pure_ge50_quartets is None else int(step3_pure_ge50_quartets),
        step4_subpop_ge20_full_denom_donor_tissues=(
            default_dt_cnt
            if step4_subpop_ge20_full_denom_donor_tissues is None
            else int(step4_subpop_ge20_full_denom_donor_tissues)
        ),
        step4_subpop_ge20_full_denom_lesions=(
            default_dt_cnt
            if step4_subpop_ge20_full_denom_lesions is None
            else int(step4_subpop_ge20_full_denom_lesions)
        ),
        step4_fail_subpop_unmeasurable=int(step4_fail_subpop_unmeasurable),
        step4_fail_subpop_lt20=int(step4_fail_subpop_lt20),
        step4_fail_incomplete_denom=int(step4_fail_incomplete_denom),
        step4_fail_zero_denom=int(step4_fail_zero_denom),
        step4_tumor_pairs=n_pair,
        step4_quartets=n_q,
        branch_a_n_pair=n_pair,
        branch_a_n_tie=n_tie,
        branch_a_m_nontie=m_nontie,
        branch_a_n_concordant=n_conc,
        branch_a_mu_all_pairs=mu_all,
        branch_a_nontie_concordance=nontie_conc,
        branch_a_pair_donors=pair_donors,
        branch_a_all_pair_deltas=all_pair_deltas,
        branch_a_nontie_deltas=nontie_deltas,
        branch_b_n_q_ext=n_q,
        branch_b_n_ties_retained_in_f2=n_q_ties_retained,
        branch_b_quartet_donors=q_donors,
        branch_b_q_dt=q_dt,
        branch_b_q_dn=q_dn,
    )


def build_branched_waterfall_from_lesions(
    *,
    candidate_id: str,
    program_id: str,
    lineage: str,
    subpop_enum: str,
    direction: int,
    cohort_scope: str,
    clinical_counts: Mapping[str, int],
    traceable_counts: Mapping[str, int],
    lineage_bags: Sequence[BagExpressionInput],
    lesion_scores: Sequence[ConfirmatoryLesionScore],
    tie_tol: float = WATERFALL_TIE_TOL,
) -> BranchedWaterfallResult:
    """Construct complete Steps 1->4 + physical F1/F2 fork waterfall from M2 bags & confirmatory scores.

    Counts distinct `(donor_uid, tissue_type, lesion_uid)` lesions and resolves replicate libraries
    within `lesion_uid` FIRST before `(donor_uid, tissue_type)` aggregation!
    """
    by_donor_s3: Dict[str, set[str]] = {}
    s3_distinct_lesions: set[Tuple[str, str, str]] = set()
    for b in lineage_bags:
        if b.lineage != lineage or not b.is_eligible:
            continue
        if cohort_scope != "EXT_E1_POOLED" and b.cohort_id != cohort_scope:
            continue
        les_id = str(b.lesion_uid) if str(b.lesion_uid) else str(b.library_uid)
        s3_distinct_lesions.add((b.donor_uid, b.tissue_type, les_id))
        by_donor_s3.setdefault(b.donor_uid, set()).add(b.tissue_type)

    s3_dt = sum(len(ts) for ts in by_donor_s3.values())
    s3_pairs = sum(1 for ts in by_donor_s3.values() if {"PT", "LM"}.issubset(ts))
    s3_quartets = sum(1 for ts in by_donor_s3.values() if {"PT", "LM", "NC", "NL"}.issubset(ts))

    scoped_ls = [
        ls
        for ls in lesion_scores
        if cohort_scope == "EXT_E1_POOLED" or ls.cohort_id == cohort_scope
    ]

    # Group Step-4 outcomes by distinct lesion_uid (if any library of a lesion passes, lesion passes Step 4;
    # otherwise classify failure by highest-priority status across replicate libraries of that lesion)
    les_statuses: Dict[Tuple[str, str, str], List[str]] = {}
    for ls in scoped_ls:
        les_id = str(ls.lesion_uid) if str(ls.lesion_uid) else str(ls.library_uid)
        les_statuses.setdefault((str(ls.donor_uid), str(ls.tissue_type), les_id), []).append(str(ls.status))

    s4_ok_lesions = {k for k, sts in les_statuses.items() if CONF_SCORE_OK in sts}
    s4_dt = len({(d, t) for d, t, _l in s4_ok_lesions})
    s4_lesions = len(s4_ok_lesions)

    fail_unmeas = fail_lt20 = fail_incomp = fail_zero = 0
    for k, sts in les_statuses.items():
        if k in s4_ok_lesions:
            continue
        st_set = set(sts)
        if CONF_SCORE_NE_INCOMPLETE_PANEL in st_set:
            fail_incomp += 1
        elif CONF_SCORE_NE_UNMEASURABLE_SUBPOP in st_set:
            fail_unmeas += 1
        elif CONF_SCORE_NE_LOW_SUBPOP in st_set:
            fail_lt20 += 1
        elif CONF_SCORE_NE_ZERO_DENOM in st_set:
            fail_zero += 1

    agg = aggregate_confirmatory_scores_lesion_equal(scoped_ls, direction=direction)
    return build_branched_waterfall_from_donor_deltas(
        tumor_pair_dt=agg["tumor_pair_dt"],
        normal_pair_dn=agg["normal_pair_dn"],
        candidate_id=candidate_id,
        program_id=program_id,
        lineage=lineage,
        subpop_enum=subpop_enum,
        cohort_scope=cohort_scope,
        step1_clinical_donors=int(clinical_counts.get("donors", 0)),
        step1_clinical_tumor_pairs=int(clinical_counts.get("tumor_pairs", 0)),
        step1_clinical_quartets=int(clinical_counts.get("quartets", 0)),
        step1_clinical_donor_tissues=int(clinical_counts.get("donor_tissues", 0)),
        step2_traceable_donors=int(traceable_counts.get("donors", 0)),
        step2_traceable_tumor_pairs=int(traceable_counts.get("tumor_pairs", 0)),
        step2_traceable_quartets=int(traceable_counts.get("quartets", 0)),
        step2_traceable_donor_tissues=int(traceable_counts.get("donor_tissues", 0)),
        step3_pure_ge50_donor_tissues=s3_dt,
        step3_pure_ge50_lesions=len(s3_distinct_lesions),
        step3_pure_ge50_tumor_pairs=s3_pairs,
        step3_pure_ge50_quartets=s3_quartets,
        step4_subpop_ge20_full_denom_donor_tissues=s4_dt,
        step4_subpop_ge20_full_denom_lesions=s4_lesions,
        step4_fail_subpop_unmeasurable=fail_unmeas,
        step4_fail_subpop_lt20=fail_lt20,
        step4_fail_incomplete_denom=fail_incomp,
        step4_fail_zero_denom=fail_zero,
        tie_tol=tie_tol,
    )


def waterfall_results_to_dataframe(results: Sequence[BranchedWaterfallResult]) -> pd.DataFrame:
    """Convert `BranchedWaterfallResult` objects to a tidy DataFrame (preserving named columns when empty!)."""
    if not results:
        return pd.DataFrame(columns=list(WATERFALL_FLAT_COLUMNS))
    return pd.DataFrame([r.to_flat_dict() for r in results], columns=list(WATERFALL_FLAT_COLUMNS))


__all__ = [
    "BranchedWaterfallResult",
    "WATERFALL_FLAT_COLUMNS",
    "WATERFALL_TIE_TOL",
    "build_branched_waterfall_from_donor_deltas",
    "build_branched_waterfall_from_lesions",
    "waterfall_results_to_dataframe",
]

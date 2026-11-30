"""M6 Strictly Top-Down 5-Branch Mutually Exclusive Neutral Evidence Adjudication State Machine.

Implements V2.7 Master Specification §0.2 & Part 05 §3 item 3 verbatim:
- Evaluates strictly top-down `if / elif / else` with ZERO branch overlap and 100% boundary coverage
  (zero values, all ties, dual negative, F2 fail with ties, single source, F2 not estimable, etc.).
- Enforces M0 `level1_structurally_reachable` ceiling during adjudication (`False` caps dual-positive
  Holm-significant hits at `Level-2a` and NEVER emits `Level-1`!).
- Uses neutral scientific labels ONLY:
    * `Level-2b [DUAL_POSITIVE_NOT_SIGNIFICANT]` (NEVER "underpowered")
    * `Level-4d [F2_BG_CRITERION_NOT_MET]` (NEVER "background dominates")
- Appends ` [KNOWN_225857_LIT_DIR]` suffix whenever `known_225857_lit_dir == True`.
- Exports orthogonal diagnostic columns `(f1_holm_p, f2_status, f2_fail_reason, aux_support)`, full F2
  subclause diagnostics, AND mandatory `All_<Lineage>` `scientific_boundary_note`!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from crlm_v2.evaluation.stats_f1_f2 import (
    F1_TIE_TOL,
    F2MultiplicativeResult,
    F2_FAIL_REASON_BG_CRITERION,
    F2_FAIL_REASON_NE_LT3,
    F2_FAIL_REASON_TUMOR_NONPOS,
    F2_STATUS_FAIL,
    F2_STATUS_NE,
    F2_STATUS_PASS,
    evaluate_f2_quartets,
    exact_sign_flip_test,
    holm_bonferroni_full_family,
)


EVIDENCE_LEVEL_1 = "Level-1 [DUAL_SOURCE_CONVERGENT_AND_BG_PASSED]"
EVIDENCE_LEVEL_2A = "Level-2a [DUAL_POSITIVE_HOLM_PASS_F2_NE]"
EVIDENCE_LEVEL_2B = "Level-2b [DUAL_POSITIVE_NOT_SIGNIFICANT]"
EVIDENCE_LEVEL_2C = "Level-2c [SINGLE_SOURCE_POSITIVE_ONLY]"
EVIDENCE_LEVEL_4A = "Level-4a [EXTERNAL_NO_ELIGIBLE_PAIRS]"
EVIDENCE_LEVEL_4B = "Level-4b [EXTERNAL_ALL_TIES_ZERO_SHIFT]"
EVIDENCE_LEVEL_4C = "Level-4c [F2_FAIL_TUMOR_DIRECTION_NONPOSITIVE_IN_Q]"
EVIDENCE_LEVEL_4D = "Level-4d [F2_BG_CRITERION_NOT_MET]"
EVIDENCE_LEVEL_4E = "Level-4e [DUAL_SOURCE_REVERSED_OR_NONPOSITIVE]"
EVIDENCE_LEVEL_4F = "Level-4f [CROSS_SOURCE_DISCORDANT_OR_ONE_NONPOSITIVE]"
EVIDENCE_LEVEL_4G = "Level-4g [SINGLE_SOURCE_REVERSED_OR_NONPOSITIVE]"

KNOWN_225857_LIT_DIR_SUFFIX = "[KNOWN_225857_LIT_DIR]"

ALL_CANONICAL_BASE_EVIDENCE_LEVELS = frozenset(
    {
        EVIDENCE_LEVEL_1,
        EVIDENCE_LEVEL_2A,
        EVIDENCE_LEVEL_2B,
        EVIDENCE_LEVEL_4A,
        EVIDENCE_LEVEL_4B,
        EVIDENCE_LEVEL_4C,
        EVIDENCE_LEVEL_4D,
        EVIDENCE_LEVEL_4E,
        EVIDENCE_LEVEL_4F,
        EVIDENCE_LEVEL_4G,
        EVIDENCE_LEVEL_2C,
    }
)

ADJUDICATION_TABLE_COLUMNS: Tuple[str, ...] = (
    "candidate_id",
    "program_id",
    "lineage",
    "subpop_enum",
    "is_lineage_all",
    "delta_prop_identically_zero",
    "branch_hit_id",
    "leaf_id",
    "hits_count",
    "base_level",
    "evidence_level",
    "known_225857_lit_dir",
    "level1_structurally_reachable",
    "f1_holm_p",
    "f1_raw_p_1s",
    "f1_raw_p_2s",
    "f1_binom_p_1s",
    "f2_status",
    "f2_fail_reason",
    "f2_failed_subclauses",
    "f2_sum_dt",
    "f2_median_dt",
    "f2_n_dt_gt_abs_dn",
    "f2_frac_dt_gt_abs_dn",
    "f2_sum_abs_dn",
    "f2_bg_ratio",
    "f2_n_ties_retained",
    "aux_support",
    "n_pair_src1",
    "n_pair_src2",
    "m_nontie_src1",
    "m_nontie_src2",
    "mu_src1",
    "mu_src2",
    "n_quartet_ext",
    "scientific_boundary_note",
)


def _opt_float(val: float) -> Optional[float]:
    return None if math.isnan(float(val)) else float(val)


@dataclass(frozen=True)
class EvidenceAdjudicationResult:
    """Unique single-hit Master §0.2 evidence adjudication record + F2 diagnostics & boundary note."""

    candidate_id: str
    branch_hit_id: int  # 1 | 2 | 3 | 4 | 5
    leaf_id: str  # 1a, 1b, 2, 3, 4a, 4b, 4c, 4d, 4e, 5a, 5b
    hits_count: int  # MUST ALWAYS BE 1
    base_level: str
    evidence_level: str  # base_level (+ " [KNOWN_225857_LIT_DIR]" if flagged)
    known_225857_lit_dir: bool
    level1_structurally_reachable: bool
    # Orthogonal numeric/status diagnostic columns (Master §0.2)
    f1_holm_p: float
    f1_raw_p_1s: float
    f1_raw_p_2s: float
    f1_binom_p_1s: float
    f2_status: str  # F2_PASS | F2_FAIL | F2_NE
    f2_fail_reason: str
    aux_support: str
    # Source-level summary metrics
    n_pair_src1: int
    n_pair_src2: int
    m_nontie_src1: int
    m_nontie_src2: int
    mu_src1: float
    mu_src2: float
    n_quartet_ext: int
    # Candidate metadata & detailed F2 subclauses
    program_id: str = ""
    lineage: str = ""
    subpop_enum: str = ""
    is_lineage_all: bool = False
    delta_prop_identically_zero: bool = False
    scientific_boundary_note: str = ""
    f2_failed_subclauses: Tuple[str, ...] = ()
    f2_sum_dt: float = float("nan")
    f2_median_dt: float = float("nan")
    f2_n_dt_gt_abs_dn: int = 0
    f2_frac_dt_gt_abs_dn: float = float("nan")
    f2_sum_abs_dn: float = float("nan")
    f2_bg_ratio: float = float("nan")
    f2_n_ties_retained: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "program_id": self.program_id,
            "lineage": self.lineage,
            "subpop_enum": self.subpop_enum,
            "is_lineage_all": bool(self.is_lineage_all),
            "delta_prop_identically_zero": bool(self.delta_prop_identically_zero),
            "branch_hit_id": int(self.branch_hit_id),
            "leaf_id": self.leaf_id,
            "hits_count": int(self.hits_count),
            "base_level": self.base_level,
            "evidence_level": self.evidence_level,
            "known_225857_lit_dir": bool(self.known_225857_lit_dir),
            "level1_structurally_reachable": bool(self.level1_structurally_reachable),
            "f1_holm_p": float(self.f1_holm_p),
            "f1_raw_p_1s": _opt_float(self.f1_raw_p_1s),
            "f1_raw_p_2s": _opt_float(self.f1_raw_p_2s),
            "f1_binom_p_1s": _opt_float(self.f1_binom_p_1s),
            "f2_status": self.f2_status,
            "f2_fail_reason": self.f2_fail_reason,
            "f2_failed_subclauses": ";".join(self.f2_failed_subclauses),
            "f2_sum_dt": _opt_float(self.f2_sum_dt),
            "f2_median_dt": _opt_float(self.f2_median_dt),
            "f2_n_dt_gt_abs_dn": int(self.f2_n_dt_gt_abs_dn),
            "f2_frac_dt_gt_abs_dn": _opt_float(self.f2_frac_dt_gt_abs_dn),
            "f2_sum_abs_dn": _opt_float(self.f2_sum_abs_dn),
            "f2_bg_ratio": _opt_float(self.f2_bg_ratio),
            "f2_n_ties_retained": int(self.f2_n_ties_retained),
            "aux_support": self.aux_support,
            "n_pair_src1": int(self.n_pair_src1),
            "n_pair_src2": int(self.n_pair_src2),
            "m_nontie_src1": int(self.m_nontie_src1),
            "m_nontie_src2": int(self.m_nontie_src2),
            "mu_src1": _opt_float(self.mu_src1),
            "mu_src2": _opt_float(self.mu_src2),
            "n_quartet_ext": int(self.n_quartet_ext),
            "scientific_boundary_note": self.scientific_boundary_note,
        }


def adjudicate_candidate_evidence_tree(
    *,
    source1_deltas: Sequence[float],
    source2_deltas: Sequence[float],
    f1_holm_p: float,
    n_quartet_ext: int,
    f2_status: Optional[str] = None,
    f2_passed: Optional[bool] = None,
    f2_tumor_nonpositive: bool = False,
    f2_fail_reason: Optional[str] = None,
    f2_result: Optional[F2MultiplicativeResult] = None,
    known_225857_lit_dir: bool = False,
    level1_structurally_reachable: bool = True,
    aux_support: str = "",
    candidate_id: str = "CAND_1",
    program_id: str = "",
    lineage: str = "",
    subpop_enum: str = "",
    is_lineage_all: bool = False,
    delta_prop_identically_zero: bool = False,
    scientific_boundary_note: str = "",
    f1_raw_p_1s: float = float("nan"),
    f1_raw_p_2s: float = float("nan"),
    f1_binom_p_1s: float = float("nan"),
    alpha: float = 0.05,
    tie_tol: float = F1_TIE_TOL,
) -> EvidenceAdjudicationResult:
    """Strict top-down 5-branch `if / elif / else` Master §0.2 neutral evidence adjudication machine."""
    s1 = [float(x) for x in source1_deltas if math.isfinite(float(x))]
    s2 = [float(x) for x in source2_deltas if math.isfinite(float(x))]
    n1, n2 = len(s1), len(s2)
    m1 = sum(1 for x in s1 if abs(x) >= float(tie_tol))
    m2 = sum(1 for x in s2 if abs(x) >= float(tie_tol))
    mu1 = float(np.mean([x if abs(x) >= tie_tol else 0.0 for x in s1])) if n1 else float("nan")
    mu2 = float(np.mean([x if abs(x) >= tie_tol else 0.0 for x in s2])) if n2 else float("nan")

    f2_subclauses: Tuple[str, ...] = ()
    f2_sum_dt = f2_med_dt = f2_frac_gt = f2_sum_abs_dn = f2_bg = float("nan")
    f2_n_gt = f2_n_ties = 0

    if f2_result is not None:
        eff_nq = int(f2_result.n_quartet)
        eff_f2_status = str(f2_result.f2_status)
        eff_f2_tum_nonpos = bool(f2_result.f2_tumor_nonpositive)
        eff_f2_reason = str(f2_result.f2_fail_reason)
        f2_subclauses = tuple(f2_result.failed_subclauses)
        f2_sum_dt = float(f2_result.sum_dt)
        f2_med_dt = float(f2_result.median_dt)
        f2_n_gt = int(f2_result.n_dt_gt_abs_dn)
        f2_frac_gt = float(f2_result.frac_dt_gt_abs_dn)
        f2_sum_abs_dn = float(f2_result.sum_abs_dn)
        f2_bg = float(f2_result.bg_ratio)
        f2_n_ties = int(f2_result.n_ties_retained)
    else:
        eff_nq = int(n_quartet_ext)
        eff_f2_tum_nonpos = bool(f2_tumor_nonpositive)
        if f2_status is not None:
            eff_f2_status = str(f2_status)
            if eff_f2_status not in {F2_STATUS_PASS, F2_STATUS_FAIL, F2_STATUS_NE}:
                raise ValueError(f"Invalid f2_status={eff_f2_status!r}")
        else:
            if f2_passed is not None and not isinstance(f2_passed, (bool, np.bool_)):
                raise TypeError(f"f2_passed must be bool, np.bool_, or None; got {type(f2_passed).__name__}")
            if eff_nq < 3 or f2_passed is None:
                eff_f2_status = F2_STATUS_NE
            elif bool(f2_passed) is True:
                eff_f2_status = F2_STATUS_PASS
            else:
                eff_f2_status = F2_STATUS_FAIL

        if f2_fail_reason is not None:
            eff_f2_reason = str(f2_fail_reason)
        elif eff_f2_status == F2_STATUS_PASS:
            eff_f2_reason = ""
        elif eff_f2_status == F2_STATUS_NE:
            eff_f2_reason = F2_FAIL_REASON_NE_LT3
        else:
            eff_f2_reason = F2_FAIL_REASON_TUMOR_NONPOS if eff_f2_tum_nonpos else F2_FAIL_REASON_BG_CRITERION

    # Enforce M0 `level1_structurally_reachable` ceiling during adjudication!
    lvl1_ok = bool(level1_structurally_reachable)
    if not lvl1_ok and eff_f2_status == F2_STATUS_PASS:
        eff_f2_status = F2_STATUS_NE
        eff_f2_reason = "M0_GATE_LEVEL1_STRUCTURALLY_UNREACHABLE"

    p_holm = float(f1_holm_p)
    if math.isnan(p_holm) or p_holm < 0.0 or p_holm > 1.0 + 1e-12:
        raise ValueError(f"Invalid f1_holm_p={f1_holm_p!r}; must be in [0, 1].")

    hits = 0
    branch_id = 0
    leaf_id = ""
    base_level = ""

    # Branch 1: External quartet F2 estimable (n_Q >= 3) AND F2 failed (highest-priority background veto!)
    if eff_nq >= 3 and eff_f2_status == F2_STATUS_FAIL:
        hits += 1
        branch_id = 1
        if eff_f2_tum_nonpos:
            leaf_id = "1a"
            base_level = EVIDENCE_LEVEL_4C
        else:
            leaf_id = "1b"
            base_level = EVIDENCE_LEVEL_4D

    # Branch 2: No eligible external tumor pairs in either source
    elif n1 == 0 and n2 == 0:
        hits += 1
        branch_id = 2
        leaf_id = "2"
        base_level = EVIDENCE_LEVEL_4A

    # Branch 3: Eligible tumor pairs exist, but ALL pairs are exact/near ties (m1 + m2 == 0)
    elif (m1 + m2) == 0:
        hits += 1
        branch_id = 3
        leaf_id = "3"
        base_level = EVIDENCE_LEVEL_4B

    # Branch 4: Both sources have >= 1 eligible tumor pair (including one source all-tied mu == 0)
    elif n1 >= 1 and n2 >= 1:
        hits += 1
        branch_id = 4
        if mu1 > 0.0 and mu2 > 0.0:
            if lvl1_ok and p_holm < float(alpha) and eff_nq >= 3 and eff_f2_status == F2_STATUS_PASS:
                leaf_id = "4a"
                base_level = EVIDENCE_LEVEL_1
            elif p_holm < float(alpha):
                leaf_id = "4b"
                base_level = EVIDENCE_LEVEL_2A
            else:
                leaf_id = "4c"
                base_level = EVIDENCE_LEVEL_2B
        elif mu1 <= 0.0 and mu2 <= 0.0:
            leaf_id = "4d"
            base_level = EVIDENCE_LEVEL_4E
        else:
            leaf_id = "4e"
            base_level = EVIDENCE_LEVEL_4F

    # Branch 5: Exactly one source s has n_pair_s >= 1, m_s >= 1 and the other has n_pair_{3-s} == 0
    else:
        hits += 1
        branch_id = 5
        mu_only = mu1 if n1 >= 1 else mu2
        if mu_only > 0.0:
            leaf_id = "5a"
            base_level = EVIDENCE_LEVEL_2C
        else:
            leaf_id = "5b"
            base_level = EVIDENCE_LEVEL_4G

    if hits != 1 or base_level not in ALL_CANONICAL_BASE_EVIDENCE_LEVELS:
        raise RuntimeError(f"Evidence tree invariant broken: hits={hits}, base_level={base_level!r}")

    final_level = f"{base_level} {KNOWN_225857_LIT_DIR_SUFFIX}" if bool(known_225857_lit_dir) else base_level

    return EvidenceAdjudicationResult(
        candidate_id=str(candidate_id),
        branch_hit_id=branch_id,
        leaf_id=leaf_id,
        hits_count=hits,
        base_level=base_level,
        evidence_level=final_level,
        known_225857_lit_dir=bool(known_225857_lit_dir),
        level1_structurally_reachable=lvl1_ok,
        f1_holm_p=p_holm,
        f1_raw_p_1s=float(f1_raw_p_1s),
        f1_raw_p_2s=float(f1_raw_p_2s),
        f1_binom_p_1s=float(f1_binom_p_1s),
        f2_status=eff_f2_status,
        f2_fail_reason=eff_f2_reason,
        aux_support=str(aux_support),
        n_pair_src1=n1,
        n_pair_src2=n2,
        m_nontie_src1=m1,
        m_nontie_src2=m2,
        mu_src1=mu1,
        mu_src2=mu2,
        n_quartet_ext=eff_nq,
        program_id=str(program_id),
        lineage=str(lineage),
        subpop_enum=str(subpop_enum),
        is_lineage_all=bool(is_lineage_all),
        delta_prop_identically_zero=bool(delta_prop_identically_zero),
        scientific_boundary_note=str(scientific_boundary_note),
        f2_failed_subclauses=f2_subclauses,
        f2_sum_dt=f2_sum_dt,
        f2_median_dt=f2_med_dt,
        f2_n_dt_gt_abs_dn=f2_n_gt,
        f2_frac_dt_gt_abs_dn=f2_frac_gt,
        f2_sum_abs_dn=f2_sum_abs_dn,
        f2_bg_ratio=f2_bg,
        f2_n_ties_retained=f2_n_ties,
    )


def adjudicate_candidate_family(
    candidate_inputs: Sequence[Mapping[str, Any]],
    *,
    level1_structurally_reachable: bool = True,
    alpha: float = 0.05,
    tie_tol: float = F1_TIE_TOL,
) -> List[EvidenceAdjudicationResult]:
    """Adjudicate an entire M5 candidate family (`M_cand in {0, 1, 2, 3}`) with full-M_cand Holm correction."""
    if not candidate_inputs:
        return []

    f1_results = []
    f2_results = []
    raw_p_list: List[float] = []

    for item in candidate_inputs:
        cid = str(item.get("candidate_id", "CAND"))
        s1 = list(item.get("source1_deltas", ()))
        s2 = list(item.get("source2_deltas", ()))
        f1_res = exact_sign_flip_test([*s1, *s2], tie_tol=tie_tol, seed_tokens=("family", cid))
        f2_res = evaluate_f2_quartets(item.get("q_dt", ()), item.get("q_dn", ()), tie_tol=tie_tol)
        f1_results.append(f1_res)
        f2_results.append(f2_res)
        raw_p_list.append(f1_res.p_one_sided)

    holm_ps = holm_bonferroni_full_family(raw_p_list, family_size=len(candidate_inputs))

    adjudications: List[EvidenceAdjudicationResult] = []
    for item, f1_res, f2_res, p_holm in zip(candidate_inputs, f1_results, f2_results, holm_ps):
        item_lvl1_ok = bool(item.get("level1_structurally_reachable", level1_structurally_reachable))
        adjudications.append(
            adjudicate_candidate_evidence_tree(
                source1_deltas=item.get("source1_deltas", ()),
                source2_deltas=item.get("source2_deltas", ()),
                f1_holm_p=p_holm,
                n_quartet_ext=f2_res.n_quartet,
                f2_result=f2_res,
                known_225857_lit_dir=bool(item.get("known_225857_lit_dir", False)),
                level1_structurally_reachable=item_lvl1_ok,
                aux_support=str(item.get("aux_support", "")),
                candidate_id=str(item.get("candidate_id", "CAND")),
                program_id=str(item.get("program_id", "")),
                lineage=str(item.get("lineage", "")),
                subpop_enum=str(item.get("subpop_enum", "")),
                is_lineage_all=bool(item.get("is_lineage_all", False)),
                delta_prop_identically_zero=bool(item.get("delta_prop_identically_zero", False)),
                scientific_boundary_note=str(item.get("scientific_boundary_note", "")),
                f1_raw_p_1s=f1_res.p_one_sided,
                f1_raw_p_2s=f1_res.p_two_sided,
                f1_binom_p_1s=f1_res.p_binomial_one_sided,
                alpha=alpha,
                tie_tol=tie_tol,
            )
        )
    return adjudications


def adjudications_to_dataframe(results: Sequence[EvidenceAdjudicationResult]) -> pd.DataFrame:
    """Convert `EvidenceAdjudicationResult` objects to DataFrame (preserving full column headers when empty!)."""
    if not results:
        return pd.DataFrame(columns=list(ADJUDICATION_TABLE_COLUMNS))
    return pd.DataFrame([r.to_dict() for r in results], columns=list(ADJUDICATION_TABLE_COLUMNS))


__all__ = [
    "ADJUDICATION_TABLE_COLUMNS",
    "ALL_CANONICAL_BASE_EVIDENCE_LEVELS",
    "EVIDENCE_LEVEL_1",
    "EVIDENCE_LEVEL_2A",
    "EVIDENCE_LEVEL_2B",
    "EVIDENCE_LEVEL_2C",
    "EVIDENCE_LEVEL_4A",
    "EVIDENCE_LEVEL_4B",
    "EVIDENCE_LEVEL_4C",
    "EVIDENCE_LEVEL_4D",
    "EVIDENCE_LEVEL_4E",
    "EVIDENCE_LEVEL_4F",
    "EVIDENCE_LEVEL_4G",
    "EvidenceAdjudicationResult",
    "KNOWN_225857_LIT_DIR_SUFFIX",
    "adjudicate_candidate_evidence_tree",
    "adjudicate_candidate_family",
    "adjudications_to_dataframe",
]

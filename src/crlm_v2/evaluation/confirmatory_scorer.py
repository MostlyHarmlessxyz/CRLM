"""M6 Frozen-Denominator Confirmatory Program Scorer & `All_<Lineage>` Subpopulation Decomposition.

Implements V2.7 Master Specification §0.1, §2.1 & Part 05 §3 item 1:
- Scores every frozen M5 candidate `j` strictly on:
    1. Primary frozen denominator `G_conf_denom^(j) = G_hk200 U P_j`
    2. Sensitivity frozen denominator `G_sens_denom^(j) = G_hk400 U P_j`
  resolving each denominator independently from its frozen candidate field and verifying any
  caller-supplied panel against the frozen denominator (zero silent `hk400 -> hk200` overwrite!).
- Resolves replicate libraries within `lesion_uid` FIRST before averaging distinct lesions equally
  within `(donor_uid, tissue_type)` (`aggregate_confirmatory_scores_lesion_equal`).
- Emits BOTH cohort-level fine-subpopulation decomposition (`build_external_subpop_decomposition_table`)
  AND patient-keyed `Delta_State` / `Delta_Prop` contrasts (`build_patient_level_state_prop_contrasts_table`)
  with mandatory `All_<Lineage>` `Delta_Prop == 0` interpretation boundary notes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from crlm_v2.biology.reference_panel_hk import (
    CONF_SCORE_OK,
    ConfirmatoryLesionScore,
    score_confirmatory_program_lesion,
)
from crlm_v2.biology.subpop_spec import (
    BagSubpopEvaluation,
    CANONICAL_SUBPOP_ENUMS,
    MIN_SUBPOP_CELLS_CONFIRMATORY,
    SUBPOP_MEASURABLE,
    get_priority_rank,
    get_subpop_scientific_boundary_note,
    is_lineage_all_scope,
)
from crlm_v2.encoders.fold_pca import BagExpressionInput
from crlm_v2.freeze.candidate_nominator import NominatedCandidate


PANEL_MODE_PRIMARY_HK200 = "primary_hk200"
PANEL_MODE_SENSITIVITY_HK400 = "sensitivity_hk400"

EXTERNAL_SUBPOP_DECOMP_COLUMNS: Tuple[Tuple[str, str], ...] = (
    ("candidate_id", "object"),
    ("program_id", "object"),
    ("lineage", "object"),
    ("bound_scope", "object"),
    ("direction", "int64"),
    ("panel_mode", "object"),
    ("mask_policy", "object"),
    ("cohort_id", "object"),
    ("subpop_enum", "object"),
    ("priority_rank", "int64"),
    ("is_lineage_all", "bool"),
    ("delta_prop_identically_zero", "bool"),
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
    ("mean_signed_D_T_within_subpop", "float64"),
    ("mean_signed_D_N_within_subpop", "float64"),
    ("bg_ratio_within_subpop", "float64"),
    ("scientific_boundary_note", "object"),
)

PATIENT_STATE_PROP_COLUMNS: Tuple[Tuple[str, str], ...] = (
    ("candidate_id", "object"),
    ("program_id", "object"),
    ("lineage", "object"),
    ("bound_scope", "object"),
    ("subpop_enum", "object"),
    ("is_bound_scope", "bool"),
    ("is_lineage_all", "bool"),
    ("delta_prop_identically_zero", "bool"),
    ("direction", "int64"),
    ("panel_mode", "object"),
    ("mask_policy", "object"),
    ("cohort_id", "object"),
    ("donor_uid", "object"),
    ("state_PT", "float64"),
    ("state_LM", "float64"),
    ("state_NC", "float64"),
    ("state_NL", "float64"),
    ("signed_D_T", "float64"),
    ("signed_D_N", "float64"),
    ("is_state_tumor_pair", "bool"),
    ("is_state_quartet", "bool"),
    ("prop_PT", "float64"),
    ("prop_LM", "float64"),
    ("prop_NC", "float64"),
    ("prop_NL", "float64"),
    ("delta_prop_LM_minus_PT", "float64"),
    ("delta_prop_NL_minus_NC", "float64"),
    ("scientific_boundary_note", "object"),
)


def aggregate_confirmatory_scores_lesion_equal(
    lesion_scores: Sequence[ConfirmatoryLesionScore],
    *,
    direction: int = 1,
) -> Dict[str, Any]:
    """Aggregate valid confirmatory scores by resolving replicate libraries within `lesion_uid` FIRST,
    then averaging distinct lesions equally within `(donor_uid, tissue_type)`.
    """
    if direction not in (-1, 1):
        raise ValueError(f"direction must be +1 or -1, got {direction}")

    by_lesion: Dict[Tuple[str, str, str], List[float]] = {}
    donor_cohort: Dict[str, str] = {}
    for ls in lesion_scores:
        if ls.status == CONF_SCORE_OK and math.isfinite(ls.score):
            les_id = str(ls.lesion_uid) if str(ls.lesion_uid) else str(ls.library_uid)
            by_lesion.setdefault((str(ls.donor_uid), str(ls.tissue_type), les_id), []).append(float(ls.score))
            donor_cohort[str(ls.donor_uid)] = str(ls.cohort_id)

    by_donor_tissue: Dict[Tuple[str, str], List[float]] = {}
    for (d_uid, t_type, _les_id), vals in sorted(by_lesion.items()):
        by_donor_tissue.setdefault((d_uid, t_type), []).append(float(np.mean(vals)))

    donor_tissue_mean = {k: float(np.mean(v)) for k, v in by_donor_tissue.items()}
    donors = sorted(donor_cohort.keys())

    tumor_pair_dt: Dict[str, float] = {}
    normal_pair_dn: Dict[str, float] = {}
    quartet_donors: List[str] = []

    for d in donors:
        has_pt = (d, "PT") in donor_tissue_mean
        has_lm = (d, "LM") in donor_tissue_mean
        has_nc = (d, "NC") in donor_tissue_mean
        has_nl = (d, "NL") in donor_tissue_mean
        if has_pt and has_lm:
            tumor_pair_dt[d] = float(direction) * (donor_tissue_mean[(d, "LM")] - donor_tissue_mean[(d, "PT")])
        if has_nc and has_nl:
            normal_pair_dn[d] = float(direction) * (donor_tissue_mean[(d, "NL")] - donor_tissue_mean[(d, "NC")])
        if has_pt and has_lm and has_nc and has_nl:
            quartet_donors.append(d)

    return {
        "donor_cohort": donor_cohort,
        "n_distinct_lesions_ok": len(by_lesion),
        "donor_tissue_mean": donor_tissue_mean,
        "tumor_pair_dt": tumor_pair_dt,
        "normal_pair_dn": normal_pair_dn,
        "quartet_donors": quartet_donors,
    }


@dataclass(frozen=True)
class ExternalCandidateScoreBundle:
    """Confirmatory primary (hk200) and sensitivity (hk400) scores for one candidate on external bags."""

    candidate_id: str
    program_id: str
    lineage: str
    subpop_enum: str
    is_lineage_all: bool
    delta_prop_identically_zero: bool
    direction: int
    known_225857_lit_dir: bool
    scientific_boundary_note: str
    mask_policy: str
    primary_lesion_scores: Tuple[ConfirmatoryLesionScore, ...]
    sensitivity_lesion_scores: Tuple[ConfirmatoryLesionScore, ...]
    primary_patient_agg: Dict[str, Any]
    sensitivity_patient_agg: Dict[str, Any]


def _extract_candidate_fields(
    candidate: NominatedCandidate | Mapping[str, Any],
    *,
    hk200_genes: Optional[Sequence[str]] = None,
    hk400_genes: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Resolve `hk200` and `hk400` INDEPENDENTLY from frozen candidate fields and verify caller panels."""
    if isinstance(candidate, NominatedCandidate):
        prog_set = set(candidate.top_gene_weights.keys())
        cand_hk200 = tuple(candidate.hk200_genes)
        cand_hk400 = tuple(candidate.hk400_genes)
        if hk200_genes is not None:
            caller_conf = set(str(g) for g in hk200_genes) | prog_set
            if caller_conf != set(candidate.g_conf_denom):
                raise ValueError(
                    f"Caller hk200_genes conflicts with frozen g_conf_denom for {candidate.candidate_id}!"
                )
        if hk400_genes is not None:
            caller_sens = set(str(g) for g in hk400_genes) | prog_set
            if caller_sens != set(candidate.g_sens_denom):
                raise ValueError(
                    f"Caller hk400_genes conflicts with frozen g_sens_denom for {candidate.candidate_id}!"
                )
        return {
            "candidate_id": candidate.candidate_id,
            "program_id": candidate.program_id,
            "lineage": candidate.lineage,
            "subpop_enum": candidate.subpop_enum,
            "direction": int(candidate.direction),
            "top_gene_weights": dict(candidate.top_gene_weights),
            "hk200_genes": cand_hk200,
            "hk400_genes": cand_hk400,
            "known_225857_lit_dir": bool(candidate.known_225857_lit_dir),
            "scientific_boundary_note": candidate.scientific_boundary_note,
        }

    lin = str(candidate["lineage"])
    sp_enum = str(candidate["subpop_enum"])
    top_w = {str(g): float(w) for g, w in candidate["top_gene_weights"].items()}
    prog_set = set(top_w.keys())

    raw_cand_hk200 = candidate.get("hk200_genes")
    raw_g_conf = candidate.get("g_conf_denom")
    cand_hk200: Tuple[str, ...] = ()
    if raw_cand_hk200:
        cand_hk200 = tuple(dict.fromkeys(str(g) for g in raw_cand_hk200))
    elif raw_g_conf:
        cand_hk200 = tuple(dict.fromkeys(str(g) for g in raw_g_conf if str(g) not in prog_set))

    raw_cand_hk400 = candidate.get("hk400_genes")
    raw_g_sens = candidate.get("g_sens_denom")
    cand_hk400: Tuple[str, ...] = ()
    if raw_cand_hk400:
        cand_hk400 = tuple(dict.fromkeys(str(g) for g in raw_cand_hk400))
    elif raw_g_sens:
        cand_hk400 = tuple(dict.fromkeys(str(g) for g in raw_g_sens if str(g) not in prog_set))

    # Validate caller-supplied panels against frozen candidate fields if both exist
    if hk200_genes is not None:
        caller_200 = tuple(dict.fromkeys(str(g) for g in hk200_genes))
        if raw_g_conf:
            if (set(caller_200) | prog_set) != set(str(g) for g in raw_g_conf):
                raise ValueError(
                    f"Caller hk200_genes conflicts with frozen g_conf_denom on {candidate.get('candidate_id')}!"
                )
        elif cand_hk200 and (set(caller_200) | prog_set) != (set(cand_hk200) | prog_set):
            raise ValueError(
                f"Caller hk200_genes conflicts with candidate hk200_genes on {candidate.get('candidate_id')}!"
            )
        resolved_hk200 = cand_hk200 if cand_hk200 else caller_200
    else:
        resolved_hk200 = cand_hk200

    if hk400_genes is not None:
        caller_400 = tuple(dict.fromkeys(str(g) for g in hk400_genes))
        if raw_g_sens:
            if (set(caller_400) | prog_set) != set(str(g) for g in raw_g_sens):
                raise ValueError(
                    f"Caller hk400_genes conflicts with frozen g_sens_denom on {candidate.get('candidate_id')}!"
                )
        elif cand_hk400 and (set(caller_400) | prog_set) != (set(cand_hk400) | prog_set):
            raise ValueError(
                f"Caller hk400_genes conflicts with candidate hk400_genes on {candidate.get('candidate_id')}!"
            )
        resolved_hk400 = cand_hk400 if cand_hk400 else caller_400
    else:
        resolved_hk400 = cand_hk400 if cand_hk400 else resolved_hk200

    if not resolved_hk200:
        raise ValueError(f"Candidate {candidate.get('candidate_id')} has no primary hk200_genes or g_conf_denom!")

    return {
        "candidate_id": str(candidate.get("candidate_id", candidate["program_id"])),
        "program_id": str(candidate["program_id"]),
        "lineage": lin,
        "subpop_enum": sp_enum,
        "direction": int(candidate["direction"]),
        "top_gene_weights": top_w,
        "hk200_genes": resolved_hk200,
        "hk400_genes": resolved_hk400,
        "known_225857_lit_dir": bool(candidate.get("known_225857_lit_dir", False)),
        "scientific_boundary_note": str(
            candidate.get("scientific_boundary_note") or get_subpop_scientific_boundary_note(lin, sp_enum)
        ),
    }


def score_frozen_candidate_on_external_bags(
    *,
    candidate: NominatedCandidate | Mapping[str, Any],
    lineage_bags: Sequence[BagExpressionInput],
    subpop_evals_by_bag_key: Mapping[str, BagSubpopEvaluation],
    hk200_genes: Optional[Sequence[str]] = None,
    hk400_genes: Optional[Sequence[str]] = None,
    allowed_donor_uids: Optional[FrozenSet[str] | set[str]] = None,
    mask_policy: str = "UNKNOWN_ZERO_MASKED_OUT",
    min_subpop_cells: int = MIN_SUBPOP_CELLS_CONFIRMATORY,
) -> ExternalCandidateScoreBundle:
    """Score one frozen M5 candidate on external pure-lineage bags under BOTH `hk200` and `hk400` panels."""
    cinfo = _extract_candidate_fields(candidate, hk200_genes=hk200_genes, hk400_genes=hk400_genes)
    lin = cinfo["lineage"]
    sp_enum = cinfo["subpop_enum"]
    direction = int(cinfo["direction"])
    is_all = is_lineage_all_scope(lin, sp_enum)

    primary_scores: List[ConfirmatoryLesionScore] = []
    sens_scores: List[ConfirmatoryLesionScore] = []

    ordered_bags = sorted(
        lineage_bags,
        key=lambda b: (b.cohort_id, b.donor_uid, b.tissue_type, b.lesion_uid, b.library_uid),
    )
    for bag in ordered_bags:
        if bag.lineage != lin or not bag.is_eligible:
            continue
        if allowed_donor_uids is not None and (
            bag.donor_uid not in allowed_donor_uids and bag.donor_uid.split("::")[-1] not in allowed_donor_uids
        ):
            continue
        ev = subpop_evals_by_bag_key.get(bag.bag_key)
        if ev is None:
            raise KeyError(
                f"Missing BagSubpopEvaluation for eligible external bag '{bag.bag_key}' "
                f"(candidate {cinfo['candidate_id']})."
            )
        sp_status = ev.gate_result.subpop_status[sp_enum]
        sp_idx = ev.get_subpop_indices(sp_enum)

        primary_scores.append(
            score_confirmatory_program_lesion(
                matrix=bag.matrix,
                genes=bag.genes.tolist(),
                measured_genes=bag.measured_genes,
                value_scale=bag.value_scale,
                subpop_cell_indices=sp_idx,
                n_lineage_cells=bag.n_cells,
                program_weights=cinfo["top_gene_weights"],
                hk_reference_genes=cinfo["hk200_genes"],
                subpop_status=sp_status,
                library_uid=bag.library_uid,
                cohort_id=bag.cohort_id,
                donor_uid=bag.donor_uid,
                tissue_type=bag.tissue_type,
                lesion_uid=bag.lesion_uid,
                lineage=lin,
                subpop_enum=sp_enum,
                program_id=cinfo["program_id"],
                min_subpop_cells=min_subpop_cells,
            )
        )
        sens_scores.append(
            score_confirmatory_program_lesion(
                matrix=bag.matrix,
                genes=bag.genes.tolist(),
                measured_genes=bag.measured_genes,
                value_scale=bag.value_scale,
                subpop_cell_indices=sp_idx,
                n_lineage_cells=bag.n_cells,
                program_weights=cinfo["top_gene_weights"],
                hk_reference_genes=cinfo["hk400_genes"],
                subpop_status=sp_status,
                library_uid=bag.library_uid,
                cohort_id=bag.cohort_id,
                donor_uid=bag.donor_uid,
                tissue_type=bag.tissue_type,
                lesion_uid=bag.lesion_uid,
                lineage=lin,
                subpop_enum=sp_enum,
                program_id=cinfo["program_id"],
                min_subpop_cells=min_subpop_cells,
            )
        )

    prim_agg = aggregate_confirmatory_scores_lesion_equal(primary_scores, direction=direction)
    sens_agg = aggregate_confirmatory_scores_lesion_equal(sens_scores, direction=direction)

    return ExternalCandidateScoreBundle(
        candidate_id=cinfo["candidate_id"],
        program_id=cinfo["program_id"],
        lineage=lin,
        subpop_enum=sp_enum,
        is_lineage_all=is_all,
        delta_prop_identically_zero=is_all,
        direction=direction,
        known_225857_lit_dir=cinfo["known_225857_lit_dir"],
        scientific_boundary_note=cinfo["scientific_boundary_note"],
        mask_policy=str(mask_policy),
        primary_lesion_scores=tuple(primary_scores),
        sensitivity_lesion_scores=tuple(sens_scores),
        primary_patient_agg=prim_agg,
        sensitivity_patient_agg=sens_agg,
    )


def _compute_lesion_equal_prop_by_donor_tissue(
    bags: Sequence[BagExpressionInput],
    subpop_evals_by_bag_key: Mapping[str, BagSubpopEvaluation],
    *,
    cohort_id: str,
    sp_enum: str,
) -> Dict[Tuple[str, str], float]:
    by_les: Dict[Tuple[str, str, str], List[float]] = {}
    for bag in bags:
        if bag.cohort_id != cohort_id:
            continue
        ev = subpop_evals_by_bag_key.get(bag.bag_key)
        if ev is None or ev.gate_result.subpop_status[sp_enum] != SUBPOP_MEASURABLE:
            continue
        pr = float(ev.subpop_proportions[sp_enum])
        if math.isfinite(pr):
            les_id = str(bag.lesion_uid) if str(bag.lesion_uid) else str(bag.library_uid)
            by_les.setdefault((bag.donor_uid, bag.tissue_type, les_id), []).append(pr)

    by_dt: Dict[Tuple[str, str], List[float]] = {}
    for (d_uid, t_type, _les_id), vals in sorted(by_les.items()):
        by_dt.setdefault((d_uid, t_type), []).append(float(np.mean(vals)))
    return {k: float(np.mean(v)) for k, v in by_dt.items()}


def build_external_subpop_decomposition_table(
    *,
    candidates: Sequence[NominatedCandidate | Mapping[str, Any]],
    lineage_bags_by_lineage: Mapping[str, Sequence[BagExpressionInput]],
    subpop_evals_by_bag_key: Mapping[str, BagSubpopEvaluation],
    hk200_genes: Optional[Sequence[str]] = None,
    hk400_genes: Optional[Sequence[str]] = None,
    panel_mode: str = PANEL_MODE_PRIMARY_HK200,
    mask_policy: str = "UNKNOWN_ZERO_MASKED_OUT",
    allowed_donor_uids_by_cohort: Optional[Mapping[str, FrozenSet[str] | set[str]]] = None,
    subpop_cfg: Optional[Mapping[str, Any]] = None,
    min_subpop_cells: int = MIN_SUBPOP_CELLS_CONFIRMATORY,
) -> pd.DataFrame:
    """Emit mandatory `All_<Lineage>` (and fine-subpop) composition vs within-subpop state decomposition table."""
    rows: List[Dict[str, Any]] = []

    for cand in candidates:
        cinfo = _extract_candidate_fields(cand, hk200_genes=hk200_genes, hk400_genes=hk400_genes)
        lin = cinfo["lineage"]
        bound_scope = cinfo["subpop_enum"]
        direction = int(cinfo["direction"])
        hk_ref = cinfo["hk200_genes"] if panel_mode == PANEL_MODE_PRIMARY_HK200 else cinfo["hk400_genes"]

        bags = [b for b in lineage_bags_by_lineage.get(lin, ()) if b.is_eligible and b.lineage == lin]
        if allowed_donor_uids_by_cohort is not None:
            filtered_bags = []
            for b in bags:
                if b.cohort_id in allowed_donor_uids_by_cohort:
                    allow = allowed_donor_uids_by_cohort[b.cohort_id]
                    if b.donor_uid in allow or b.donor_uid.split("::")[-1] in allow:
                        filtered_bags.append(b)
                else:
                    filtered_bags.append(b)
            bags = filtered_bags

        cohorts_present = sorted({b.cohort_id for b in bags})
        if not cohorts_present:
            continue

        for sp_enum in CANONICAL_SUBPOP_ENUMS[lin]:
            p_rank = get_priority_rank(lin, sp_enum, subpop_cfg=subpop_cfg)
            is_all = is_lineage_all_scope(lin, sp_enum)
            note = get_subpop_scientific_boundary_note(lin, sp_enum)

            sp_lesion_scores: List[ConfirmatoryLesionScore] = []
            for bag in sorted(bags, key=lambda b: (b.cohort_id, b.donor_uid, b.tissue_type, b.lesion_uid, b.library_uid)):
                ev = subpop_evals_by_bag_key.get(bag.bag_key)
                if ev is None:
                    continue
                sp_idx = ev.get_subpop_indices(sp_enum)
                sp_lesion_scores.append(
                    score_confirmatory_program_lesion(
                        matrix=bag.matrix,
                        genes=bag.genes.tolist(),
                        measured_genes=bag.measured_genes,
                        value_scale=bag.value_scale,
                        subpop_cell_indices=sp_idx,
                        n_lineage_cells=bag.n_cells,
                        program_weights=cinfo["top_gene_weights"],
                        hk_reference_genes=hk_ref,
                        subpop_status=ev.gate_result.subpop_status[sp_enum],
                        library_uid=bag.library_uid,
                        cohort_id=bag.cohort_id,
                        donor_uid=bag.donor_uid,
                        tissue_type=bag.tissue_type,
                        lesion_uid=bag.lesion_uid,
                        lineage=lin,
                        subpop_enum=sp_enum,
                        program_id=cinfo["program_id"],
                        min_subpop_cells=min_subpop_cells,
                    )
                )

            for cohort_id in cohorts_present:
                prop_dt_mean = _compute_lesion_equal_prop_by_donor_tissue(
                    bags, subpop_evals_by_bag_key, cohort_id=cohort_id, sp_enum=sp_enum
                )
                donors_p = sorted({d for d, _t in prop_dt_mean.keys()})
                d_prop_t = [
                    prop_dt_mean[(d, "LM")] - prop_dt_mean[(d, "PT")]
                    for d in donors_p
                    if (d, "PT") in prop_dt_mean and (d, "LM") in prop_dt_mean
                ]
                d_prop_n = [
                    prop_dt_mean[(d, "NL")] - prop_dt_mean[(d, "NC")]
                    for d in donors_p
                    if (d, "NC") in prop_dt_mean and (d, "NL") in prop_dt_mean
                ]

                scoped_ls = [ls for ls in sp_lesion_scores if ls.cohort_id == cohort_id]
                agg = aggregate_confirmatory_scores_lesion_equal(scoped_ls, direction=direction)
                n_ls_ok = int(agg["n_distinct_lesions_ok"])
                dt_means = agg["donor_tissue_mean"]
                dt_map = agg["tumor_pair_dt"]
                dn_map = agg["normal_pair_dn"]
                q_donors = agg["quartet_donors"]

                q_sum_dt = float(sum(dt_map[d] for d in q_donors)) if q_donors else float("nan")
                q_sum_abs_dn = float(sum(abs(dn_map[d]) for d in q_donors)) if q_donors else float("nan")
                bg_ratio = (
                    q_sum_abs_dn / q_sum_dt
                    if (q_donors and math.isfinite(q_sum_dt) and q_sum_dt > 0.0)
                    else float("nan")
                )

                rows.append(
                    {
                        "candidate_id": cinfo["candidate_id"],
                        "program_id": cinfo["program_id"],
                        "lineage": lin,
                        "bound_scope": bound_scope,
                        "direction": direction,
                        "panel_mode": str(panel_mode),
                        "mask_policy": str(mask_policy),
                        "cohort_id": cohort_id,
                        "subpop_enum": sp_enum,
                        "priority_rank": int(p_rank),
                        "is_lineage_all": bool(is_all),
                        "delta_prop_identically_zero": bool(is_all),
                        "n_donors_prop_pair": len(d_prop_t),
                        "mean_prop_PT": float(np.mean([v for (_d, t), v in prop_dt_mean.items() if t == "PT"]))
                        if any(t == "PT" for _d, t in prop_dt_mean)
                        else float("nan"),
                        "mean_prop_LM": float(np.mean([v for (_d, t), v in prop_dt_mean.items() if t == "LM"]))
                        if any(t == "LM" for _d, t in prop_dt_mean)
                        else float("nan"),
                        "mean_prop_NC": float(np.mean([v for (_d, t), v in prop_dt_mean.items() if t == "NC"]))
                        if any(t == "NC" for _d, t in prop_dt_mean)
                        else float("nan"),
                        "mean_prop_NL": float(np.mean([v for (_d, t), v in prop_dt_mean.items() if t == "NL"]))
                        if any(t == "NL" for _d, t in prop_dt_mean)
                        else float("nan"),
                        "mean_delta_prop_LM_minus_PT": (
                            0.0 if (is_all and d_prop_t) else (float(np.mean(d_prop_t)) if d_prop_t else float("nan"))
                        ),
                        "mean_delta_prop_NL_minus_NC": (
                            0.0 if (is_all and d_prop_n) else (float(np.mean(d_prop_n)) if d_prop_n else float("nan"))
                        ),
                        "n_lesions_state_ok": n_ls_ok,
                        "n_donors_state_pair": len(dt_map),
                        "n_donors_state_quartet": len(q_donors),
                        "mean_state_PT": float(np.mean([v for (_d, t), v in dt_means.items() if t == "PT"]))
                        if any(t == "PT" for _d, t in dt_means)
                        else float("nan"),
                        "mean_state_LM": float(np.mean([v for (_d, t), v in dt_means.items() if t == "LM"]))
                        if any(t == "LM" for _d, t in dt_means)
                        else float("nan"),
                        "mean_state_NC": float(np.mean([v for (_d, t), v in dt_means.items() if t == "NC"]))
                        if any(t == "NC" for _d, t in dt_means)
                        else float("nan"),
                        "mean_state_NL": float(np.mean([v for (_d, t), v in dt_means.items() if t == "NL"]))
                        if any(t == "NL" for _d, t in dt_means)
                        else float("nan"),
                        "mean_signed_D_T_within_subpop": float(np.mean(list(dt_map.values())))
                        if dt_map
                        else float("nan"),
                        "mean_signed_D_N_within_subpop": float(np.mean(list(dn_map.values())))
                        if dn_map
                        else float("nan"),
                        "bg_ratio_within_subpop": bg_ratio,
                        "scientific_boundary_note": note,
                    }
                )

    if not rows:
        return pd.DataFrame({col: pd.Series(dtype=dtype) for col, dtype in EXTERNAL_SUBPOP_DECOMP_COLUMNS})
    df = pd.DataFrame(rows)
    for col, dtype in EXTERNAL_SUBPOP_DECOMP_COLUMNS:
        df[col] = df[col].astype(dtype)
    return df


def build_patient_level_state_prop_contrasts_table(
    *,
    candidates: Sequence[NominatedCandidate | Mapping[str, Any]],
    lineage_bags_by_lineage: Mapping[str, Sequence[BagExpressionInput]],
    subpop_evals_by_bag_key: Mapping[str, BagSubpopEvaluation],
    hk200_genes: Optional[Sequence[str]] = None,
    hk400_genes: Optional[Sequence[str]] = None,
    panel_modes: Sequence[str] = (PANEL_MODE_PRIMARY_HK200, PANEL_MODE_SENSITIVITY_HK400),
    mask_policy_by_cohort: Optional[Mapping[str, str]] = None,
    allowed_donor_uids_by_cohort: Optional[Mapping[str, FrozenSet[str] | set[str]]] = None,
    min_subpop_cells: int = MIN_SUBPOP_CELLS_CONFIRMATORY,
) -> pd.DataFrame:
    """Export patient-keyed `Delta_State` (`signed_D_T`, `signed_D_N`) and `Delta_Prop` contrasts."""
    rows: List[Dict[str, Any]] = []
    mp_map = mask_policy_by_cohort or {}

    for cand in candidates:
        cinfo = _extract_candidate_fields(cand, hk200_genes=hk200_genes, hk400_genes=hk400_genes)
        lin = cinfo["lineage"]
        bound_scope = cinfo["subpop_enum"]
        direction = int(cinfo["direction"])

        bags = [b for b in lineage_bags_by_lineage.get(lin, ()) if b.is_eligible and b.lineage == lin]
        if allowed_donor_uids_by_cohort is not None:
            filtered = []
            for b in bags:
                if b.cohort_id in allowed_donor_uids_by_cohort:
                    allow = allowed_donor_uids_by_cohort[b.cohort_id]
                    if b.donor_uid in allow or b.donor_uid.split("::")[-1] in allow:
                        filtered.append(b)
                else:
                    filtered.append(b)
            bags = filtered

        cohorts_present = sorted({b.cohort_id for b in bags})
        if not cohorts_present:
            continue

        for p_mode in panel_modes:
            hk_ref = cinfo["hk200_genes"] if p_mode == PANEL_MODE_PRIMARY_HK200 else cinfo["hk400_genes"]
            for sp_enum in CANONICAL_SUBPOP_ENUMS[lin]:
                is_all = is_lineage_all_scope(lin, sp_enum)
                note = get_subpop_scientific_boundary_note(lin, sp_enum)

                sp_scores: List[ConfirmatoryLesionScore] = []
                for bag in sorted(bags, key=lambda b: (b.cohort_id, b.donor_uid, b.tissue_type, b.lesion_uid, b.library_uid)):
                    ev = subpop_evals_by_bag_key.get(bag.bag_key)
                    if ev is None:
                        continue
                    sp_idx = ev.get_subpop_indices(sp_enum)
                    sp_scores.append(
                        score_confirmatory_program_lesion(
                            matrix=bag.matrix,
                            genes=bag.genes.tolist(),
                            measured_genes=bag.measured_genes,
                            value_scale=bag.value_scale,
                            subpop_cell_indices=sp_idx,
                            n_lineage_cells=bag.n_cells,
                            program_weights=cinfo["top_gene_weights"],
                            hk_reference_genes=hk_ref,
                            subpop_status=ev.gate_result.subpop_status[sp_enum],
                            library_uid=bag.library_uid,
                            cohort_id=bag.cohort_id,
                            donor_uid=bag.donor_uid,
                            tissue_type=bag.tissue_type,
                            lesion_uid=bag.lesion_uid,
                            lineage=lin,
                            subpop_enum=sp_enum,
                            program_id=cinfo["program_id"],
                            min_subpop_cells=min_subpop_cells,
                        )
                    )

                for cohort_id in cohorts_present:
                    m_pol = mp_map.get(
                        cohort_id,
                        "RAW_FEATURE_LIST" if cohort_id == "GSE315534" else "UNKNOWN_ZERO_MASKED_OUT",
                    )
                    prop_dt = _compute_lesion_equal_prop_by_donor_tissue(
                        bags, subpop_evals_by_bag_key, cohort_id=cohort_id, sp_enum=sp_enum
                    )
                    scoped_ls = [ls for ls in sp_scores if ls.cohort_id == cohort_id]
                    agg = aggregate_confirmatory_scores_lesion_equal(scoped_ls, direction=direction)
                    st_dt = agg["donor_tissue_mean"]
                    dt_map = agg["tumor_pair_dt"]
                    dn_map = agg["normal_pair_dn"]
                    q_set = set(agg["quartet_donors"])

                    donors_all = sorted({d for d, _t in st_dt.keys()} | {d for d, _t in prop_dt.keys()})
                    for d_uid in donors_all:
                        p_pt = prop_dt.get((d_uid, "PT"), float("nan"))
                        p_lm = prop_dt.get((d_uid, "LM"), float("nan"))
                        p_nc = prop_dt.get((d_uid, "NC"), float("nan"))
                        p_nl = prop_dt.get((d_uid, "NL"), float("nan"))
                        dp_t = (
                            0.0
                            if (is_all and math.isfinite(p_pt) and math.isfinite(p_lm))
                            else ((p_lm - p_pt) if (math.isfinite(p_pt) and math.isfinite(p_lm)) else float("nan"))
                        )
                        dp_n = (
                            0.0
                            if (is_all and math.isfinite(p_nc) and math.isfinite(p_nl))
                            else ((p_nl - p_nc) if (math.isfinite(p_nc) and math.isfinite(p_nl)) else float("nan"))
                        )
                        rows.append(
                            {
                                "candidate_id": cinfo["candidate_id"],
                                "program_id": cinfo["program_id"],
                                "lineage": lin,
                                "bound_scope": bound_scope,
                                "subpop_enum": sp_enum,
                                "is_bound_scope": bool(sp_enum == bound_scope),
                                "is_lineage_all": bool(is_all),
                                "delta_prop_identically_zero": bool(is_all),
                                "direction": direction,
                                "panel_mode": str(p_mode),
                                "mask_policy": str(m_pol),
                                "cohort_id": cohort_id,
                                "donor_uid": d_uid,
                                "state_PT": st_dt.get((d_uid, "PT"), float("nan")),
                                "state_LM": st_dt.get((d_uid, "LM"), float("nan")),
                                "state_NC": st_dt.get((d_uid, "NC"), float("nan")),
                                "state_NL": st_dt.get((d_uid, "NL"), float("nan")),
                                "signed_D_T": dt_map.get(d_uid, float("nan")),
                                "signed_D_N": dn_map.get(d_uid, float("nan")),
                                "is_state_tumor_pair": bool(d_uid in dt_map),
                                "is_state_quartet": bool(d_uid in q_set),
                                "prop_PT": p_pt,
                                "prop_LM": p_lm,
                                "prop_NC": p_nc,
                                "prop_NL": p_nl,
                                "delta_prop_LM_minus_PT": dp_t,
                                "delta_prop_NL_minus_NC": dp_n,
                                "scientific_boundary_note": note,
                            }
                        )

    if not rows:
        return pd.DataFrame({col: pd.Series(dtype=dtype) for col, dtype in PATIENT_STATE_PROP_COLUMNS})
    df = pd.DataFrame(rows)
    for col, dtype in PATIENT_STATE_PROP_COLUMNS:
        df[col] = df[col].astype(dtype)
    return df


__all__ = [
    "EXTERNAL_SUBPOP_DECOMP_COLUMNS",
    "ExternalCandidateScoreBundle",
    "PANEL_MODE_PRIMARY_HK200",
    "PANEL_MODE_SENSITIVITY_HK400",
    "PATIENT_STATE_PROP_COLUMNS",
    "aggregate_confirmatory_scores_lesion_equal",
    "build_external_subpop_decomposition_table",
    "build_patient_level_state_prop_contrasts_table",
    "score_frozen_candidate_on_external_bags",
]

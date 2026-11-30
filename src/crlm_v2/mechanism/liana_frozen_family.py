"""M7 Strict Consistent-Denominator Frozen-Family LIANA+ Cell-Cell Communication.

Implements V2.7 Master Specification §3.1 item 1 & Part 06 §2.2:
1. Reads frozen L-R family `F_LR` (`0-30` axes) directly from M5 frozen manifest
   (`artifacts/m5/frozen_lr_family.json`, validated by `FREEZE_LOCK.json`). If `F_LR == []`,
   outputs a valid empty-family compliant report (NEVER fabricates post-hoc axes!).
2. MAIN TEST STRICTLY USES `G_lr_denom(a) = G_hk200 U L U R` WITH ZERO SINGLE-LIBRARY FALLBACK:
   Reuses canonical `score_lr_axis_strict_denom` (`crlm_v2.biology.reference_panel_hk`):
     - State 1: ANY gene in `G_lr_denom(a)` has `m_g == 0` (missing or unknown-zero) ->
       `NE_INCOMPLETE_LR_DENOM` (`NaN`); NEVER falls back to single-library `G_gate` in the main table!
       (Eliminates the `100 -> 50` cross-library denominator reversal artifact!)
     - State 2: `|G_send| < 10` or `|G_recv| < 10` (or unmeasurable subpop) ->
       `NE_LOW_SUBPOP` / `NE_UNMEASURABLE_SUBPOP` (`NaN`).
     - State 3: All genes measured + `>= 10` cells per side + every cell sum `L_c > 0` ->
       linear CP10k strictly over `G_lr_denom(a)` -> `sqrt(min_{g in L} mean_send * min_{h in R} mean_recv)`
       (measured zero expression yields `0.0` and is retained in family!).
3. Optional isolated exploratory single-library fallback scorer outputs ONLY to
   `exploratory_lr_single_lib_fallback.csv` marked `NON_CONFIRMATORY_EXPLORATORY_ONLY`,
   strictly isolated from main family statistics and BH correction!
4. Equal-weight lesion average per `(donor, tissue)`, exact closed-tail one-sided sign-flip test in
   frozen direction `dir_LR(a)` (+ companion two-sided `p` and binomial sign test `p`), and full-family
   BH correction retaining ALL unestimable (`m == 0`) axes as `p = 1.0` placeholders (0 axes at
   `FDR < 0.05` is a valid formal result!).
- ZERO eager module-level file reads; ZERO bare `open()`; ZERO `.read_text()`/`.write_text()`.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp

from crlm_v2.biology.reference_panel_hk import (
    LR_MIN_CELLS_PER_SIDE,
    LR_SCORE_NE_INCOMPLETE_DENOM,
    LR_SCORE_NE_LOW_SUBPOP,
    LR_SCORE_NE_UNMEASURABLE_SUBPOP,
    LR_SCORE_NE_ZERO_DENOM,
    LR_SCORE_OK,
    _extract_linear_subset_matrix,
    score_lr_axis_strict_denom,
)
from crlm_v2.biology.subpop_spec import (
    BagSubpopEvaluation,
    CANONICAL_SUBPOP_ENUMS,
    SUBPOP_MEASURABLE,
)
from crlm_v2.encoders.fold_pca import BagExpressionInput
from crlm_v2.evaluation.stats_f1_f2 import (
    F1SignFlipResult,
    exact_sign_flip_test,
)
from crlm_v2.infra.firewall import guarded_open
from crlm_v2.mechanism.pathway_enrichment import benjamini_hochberg_full_family


LR_MAIN_OK = "OK"
LR_MAIN_NE_INCOMPLETE_DENOM = "NE_INCOMPLETE_LR_DENOM"
LR_MAIN_NE_LOW_SUBPOP = "NE_LOW_SUBPOP"
LR_MAIN_NE_UNMEASURABLE_SUBPOP = "NE_UNMEASURABLE_SUBPOP"
LR_MAIN_NE_ZERO_DENOM = "NE_ZERO_LR_DENOM"

EXPLORATORY_ROLE_TAG = "NON_CONFIRMATORY_EXPLORATORY_ONLY"

_STATUS_MAP: Mapping[str, str] = {
    LR_SCORE_OK: LR_MAIN_OK,
    LR_SCORE_NE_INCOMPLETE_DENOM: LR_MAIN_NE_INCOMPLETE_DENOM,
    LR_SCORE_NE_LOW_SUBPOP: LR_MAIN_NE_LOW_SUBPOP,
    LR_SCORE_NE_UNMEASURABLE_SUBPOP: LR_MAIN_NE_UNMEASURABLE_SUBPOP,
    LR_SCORE_NE_ZERO_DENOM: LR_MAIN_NE_ZERO_DENOM,
}

_SUBPOP_TO_LINEAGE: Dict[str, str] = {
    sp_enum: lin
    for lin, enums in CANONICAL_SUBPOP_ENUMS.items()
    for sp_enum in enums
}


def _consistent_sign_flip_test(
    deltas: Sequence[float],
    *,
    tie_tol: float = 1e-12,
    tail_eps: float = 1e-15,
    exact_max_m: int = 20,
    mc_reps: int = 100_000,
    seed_tokens: Sequence[object] = ("default",),
) -> F1SignFlipResult:
    """Use the F1 sign sums and exact rational mean tolerance for frozen L–R axes."""
    result = exact_sign_flip_test(
        deltas,
        tie_tol=tie_tol,
        tail_eps=tail_eps,
        exact_max_m=exact_max_m,
        mc_reps=mc_reps,
        seed_tokens=seed_tokens,
    )
    if result.method == "MONTE_CARLO_SIGN_FLIP":
        return replace(result, method=f"MONTE_CARLO_B{result.n_configurations}")
    return result


MAIN_LR_RESULTS_COLUMNS: Tuple[str, ...] = (
    "axis_id",
    "sender_lineage",
    "sender_subpop",
    "receiver_lineage",
    "receiver_subpop",
    "ligand_genes",
    "receptor_genes",
    "n_g_lr_denom",
    "frozen_direction",
    "cohort_scope",
    "n_lesions_total",
    "n_lesions_ok",
    "n_lesions_ne_incomplete_denom",
    "n_lesions_ne_low_subpop",
    "n_lesions_ne_unmeasurable_subpop",
    "n_lesions_ne_zero_denom",
    "n_libraries_total",
    "n_libraries_ok",
    "n_pair",
    "n_tie",
    "m_nontie",
    "n_positive",
    "mu_all_pairs_oriented",
    "t_obs_nontie_oriented",
    "n_quartet",
    "sum_dt_q_oriented",
    "sum_abs_dn_q",
    "p_one_sided",
    "p_two_sided",
    "p_binomial_one_sided",
    "fdr_bh_one_sided",
    "fdr_bh_two_sided",
    "significant_fdr05",
    "is_estimable",
    "placeholder_p_used",
    "sign_flip_method",
    "used_single_lib_fallback",
)

LESION_LR_COLUMNS: Tuple[str, ...] = (
    "axis_id",
    "cohort_id",
    "donor_uid",
    "tissue_type",
    "lesion_uid",
    "library_uid",
    "n_libraries_in_lesion",
    "n_libraries_ok",
    "sender_subpop",
    "receiver_subpop",
    "status",
    "score",
    "ligand_min_mean_cp10k",
    "receptor_min_mean_cp10k",
    "n_sender_cells",
    "n_receiver_cells",
    "n_denom_genes",
    "n_missing_denom_genes",
    "used_single_lib_fallback",
)

LIBRARY_Invalid_BAG_STATUSES: FrozenSet[str] = frozenset(
    {
        "ABSTAIN_GATE_AXIS_LOW_COV",
        "LIBRARY_QC_FAILED",
    }
)


def is_lr_measurement_valid_bag(bag: BagExpressionInput) -> bool:
    """Return True iff `bag` comes from a measurement-valid library (`>= 10`-cell L-R rule is NOT overridden by M2's 50-cell MIL threshold!)."""
    return str(bag.bag_status) not in LIBRARY_Invalid_BAG_STATUSES

EXPLORATORY_FALLBACK_COLUMNS: Tuple[str, ...] = (
    "axis_id",
    "cohort_id",
    "donor_uid",
    "tissue_type",
    "lesion_uid",
    "library_uid",
    "sender_subpop",
    "receiver_subpop",
    "main_strict_status",
    "exploratory_status",
    "exploratory_single_lib_score",
    "n_single_lib_denom_genes",
    "analysis_role",
    "excluded_from_primary_family",
)


def _normalize_axis_record(ax: Mapping[str, Any], hk200_default: Sequence[str]) -> Dict[str, Any]:
    """Normalize M5 `FrozenLRAxis.to_dict()` (supporting canonical & legacy alias keys cleanly)."""
    s_sub = str(ax.get("sender_subpop") or ax.get("sender_scope") or "")
    r_sub = str(ax.get("receiver_subpop") or ax.get("receiver_scope") or "")
    if s_sub not in _SUBPOP_TO_LINEAGE:
        raise ValueError(f"Unknown sender_subpop={s_sub!r} in frozen L-R axis {ax.get('axis_id')!r}")
    if r_sub not in _SUBPOP_TO_LINEAGE:
        raise ValueError(f"Unknown receiver_subpop={r_sub!r} in frozen L-R axis {ax.get('axis_id')!r}")

    lig = tuple(dict.fromkeys(str(g) for g in ax["ligand_genes"]))
    rec = tuple(dict.fromkeys(str(g) for g in ax["receptor_genes"]))
    if not lig or not rec:
        raise ValueError(f"Empty ligand_genes or receptor_genes in axis {ax.get('axis_id')!r}")

    direction_raw = ax.get("direction") if ax.get("direction") is not None else ax.get("direction_dev")
    direction = int(direction_raw)
    if direction not in (-1, 1):
        raise ValueError(f"Invalid frozen L-R direction={direction!r} in axis {ax.get('axis_id')!r}")

    raw_denom = ax.get("g_lr_denom")
    if raw_denom:
        g_lr_denom = tuple(dict.fromkeys(str(g) for g in raw_denom))
        hk_for_axis = tuple(g for g in g_lr_denom if g not in set(lig) and g not in set(rec))
        if not hk_for_axis:
            hk_for_axis = tuple(dict.fromkeys(str(g) for g in hk200_default))
    else:
        hk_for_axis = tuple(dict.fromkeys(str(g) for g in hk200_default))
        g_lr_denom = tuple(dict.fromkeys([*hk_for_axis, *lig, *rec]))

    if not hk_for_axis:
        raise ValueError(f"Axis {ax.get('axis_id')!r} has empty hk200 reference genes in G_lr_denom.")

    return {
        "axis_id": str(ax["axis_id"]),
        "sender_lineage": str(ax.get("sender_lineage") or _SUBPOP_TO_LINEAGE[s_sub]),
        "sender_subpop": s_sub,
        "receiver_lineage": str(ax.get("receiver_lineage") or _SUBPOP_TO_LINEAGE[r_sub]),
        "receiver_subpop": r_sub,
        "ligand_genes": lig,
        "receptor_genes": rec,
        "hk_genes": hk_for_axis,
        "g_lr_denom": g_lr_denom,
        "direction": direction,
    }


def load_frozen_lr_family_manifest(
    repo_root: Path,
    *,
    stage: str = "M7_M8",
    lr_manifest_path: Optional[Path] = None,
    nominated_candidates_path: Optional[Path] = None,
) -> Tuple[List[Dict[str, Any]], Tuple[str, ...], Dict[str, Any], List[Path]]:
    """Load frozen `F_LR` manifest (`0-30` axes) & frozen `hk200` genes via `guarded_open`."""
    root = repo_root.resolve()
    if lr_manifest_path is not None:
        lr_p = Path(lr_manifest_path).resolve()
    else:
        canonical_p = (root / "artifacts" / "m5" / "frozen_lr_family.json").resolve()
        alias_p = (root / "artifacts" / "m5" / "m5_lr_family_manifest.json").resolve()
        lr_p = canonical_p if canonical_p.is_file() else alias_p

    with guarded_open(lr_p, "rb", stage=stage, repo_root=root, compute_sha256=True) as fh:
        lr_payload = json.loads(fh.read().decode("utf-8"))
    accessed: List[Path] = [lr_p]

    hk200: List[str] = [str(g) for g in lr_payload.get("hk200_genes", [])]
    cand_p = (
        Path(nominated_candidates_path).resolve()
        if nominated_candidates_path is not None
        else (root / "artifacts" / "m5" / "nominated_candidates.json").resolve()
    )
    if not hk200 and cand_p.is_file():
        with guarded_open(cand_p, "rb", stage=stage, repo_root=root, compute_sha256=True) as fh:
            cand_payload = json.loads(fh.read().decode("utf-8"))
        hk200 = [str(g) for g in cand_payload.get("hk200_genes", [])]
        accessed.append(cand_p)

    raw_axes = list(lr_payload.get("axes", []))
    norm_axes = [_normalize_axis_record(ax, hk200) for ax in raw_axes]
    return norm_axes, tuple(dict.fromkeys(hk200)), lr_payload, accessed


def score_library_pair_strict_denom(
    *,
    sender_bag: BagExpressionInput,
    receiver_bag: BagExpressionInput,
    sender_eval: BagSubpopEvaluation,
    receiver_eval: BagSubpopEvaluation,
    axis: Mapping[str, Any],
    min_cells_per_side: int = LR_MIN_CELLS_PER_SIDE,
    scale_factor: float = 10000.0,
) -> Dict[str, Any]:
    """Score one physical library on one frozen axis strictly via `score_lr_axis_strict_denom` (ZERO fallback!).

    Enforces exact Part 06 §2.2 state priority:
      1. State 1 (`NE_INCOMPLETE_LR_DENOM`): ANY gene in `G_lr_denom(a) = hk200 U L U R` has `m_g == 0`
         or is absent from matrix -> `NaN` immediately (NEVER falls back to single-library `G_gate`!).
      2. State 2 (`NE_UNMEASURABLE_SUBPOP` / `NE_LOW_SUBPOP`): subpop unmeasurable or `< 10` cells on either side -> `NaN`.
      3. State 3 (`OK` / `NE_ZERO_LR_DENOM`): all cells have `L_c > 0` on `G_lr_denom(a)` -> exact linear CP10k geometric mean.
    """
    ax_id = str(axis["axis_id"])
    s_sub = str(axis["sender_subpop"])
    r_sub = str(axis["receiver_subpop"])
    lig = tuple(axis["ligand_genes"])
    rec = tuple(axis["receptor_genes"])
    hk_genes = tuple(axis["hk_genes"])
    g_lr_denom = tuple(axis["g_lr_denom"])

    s_status = (
        LR_SCORE_NE_UNMEASURABLE_SUBPOP
        if str(sender_bag.bag_status) == "ABSTAIN_GATE_UNMEASURABLE"
        else str(sender_eval.gate_result.subpop_status.get(s_sub, LR_SCORE_NE_UNMEASURABLE_SUBPOP))
    )
    r_status = (
        LR_SCORE_NE_UNMEASURABLE_SUBPOP
        if str(receiver_bag.bag_status) == "ABSTAIN_GATE_UNMEASURABLE"
        else str(receiver_eval.gate_result.subpop_status.get(r_sub, LR_SCORE_NE_UNMEASURABLE_SUBPOP))
    )
    s_idx = np.zeros(0, dtype=np.int64) if s_status != SUBPOP_MEASURABLE else sender_eval.get_subpop_indices(s_sub)
    r_idx = np.zeros(0, dtype=np.int64) if r_status != SUBPOP_MEASURABLE else receiver_eval.get_subpop_indices(r_sub)

    if sender_bag is receiver_bag:
        res = score_lr_axis_strict_denom(
            matrix=sender_bag.matrix,
            genes=sender_bag.genes.tolist(),
            measured_genes=sender_bag.measured_genes,
            value_scale=sender_bag.value_scale,
            sender_cell_indices=s_idx,
            receiver_cell_indices=r_idx,
            ligand_genes=lig,
            receptor_genes=rec,
            hk_reference_genes=hk_genes,
            sender_subpop_status=s_status,
            receiver_subpop_status=r_status,
            library_uid=sender_bag.library_uid,
            axis_id=ax_id,
            sender_subpop=s_sub,
            receiver_subpop=r_sub,
            min_cells_per_side=min_cells_per_side,
            scale_factor=scale_factor,
        )
    else:
        s_genes = sender_bag.genes.tolist()
        r_genes = receiver_bag.genes.tolist()
        common_measured = sender_bag.measured_genes & receiver_bag.measured_genes

        # Check State 1 (incomplete denominator) FIRST, even if either subpop currently has 0 cells!
        s_g2i = {str(g): i for i, g in enumerate(s_genes)}
        r_g2i = {str(g): i for i, g in enumerate(r_genes)}
        missing_denom = tuple(
            g for g in g_lr_denom if (g not in common_measured) or (g not in s_g2i) or (g not in r_g2i)
        )
        if missing_denom:
            return {
                "axis_id": ax_id,
                "cohort_id": sender_bag.cohort_id,
                "donor_uid": sender_bag.donor_uid,
                "tissue_type": sender_bag.tissue_type,
                "lesion_uid": sender_bag.lesion_uid,
                "library_uid": sender_bag.library_uid,
                "sender_subpop": s_sub,
                "receiver_subpop": r_sub,
                "status": LR_MAIN_NE_INCOMPLETE_DENOM,
                "score": float("nan"),
                "ligand_min_mean_cp10k": float("nan"),
                "receptor_min_mean_cp10k": float("nan"),
                "n_sender_cells": int(s_idx.size),
                "n_receiver_cells": int(r_idx.size),
                "n_denom_genes": len(g_lr_denom),
                "n_missing_denom_genes": len(missing_denom),
                "used_single_lib_fallback": False,
            }

        if s_status != SUBPOP_MEASURABLE or r_status != SUBPOP_MEASURABLE:
            return {
                "axis_id": ax_id,
                "cohort_id": sender_bag.cohort_id,
                "donor_uid": sender_bag.donor_uid,
                "tissue_type": sender_bag.tissue_type,
                "lesion_uid": sender_bag.lesion_uid,
                "library_uid": sender_bag.library_uid,
                "sender_subpop": s_sub,
                "receiver_subpop": r_sub,
                "status": LR_MAIN_NE_UNMEASURABLE_SUBPOP,
                "score": float("nan"),
                "ligand_min_mean_cp10k": float("nan"),
                "receptor_min_mean_cp10k": float("nan"),
                "n_sender_cells": int(s_idx.size),
                "n_receiver_cells": int(r_idx.size),
                "n_denom_genes": len(g_lr_denom),
                "n_missing_denom_genes": 0,
                "used_single_lib_fallback": False,
            }

        if int(s_idx.size) < int(min_cells_per_side) or int(r_idx.size) < int(min_cells_per_side):
            return {
                "axis_id": ax_id,
                "cohort_id": sender_bag.cohort_id,
                "donor_uid": sender_bag.donor_uid,
                "tissue_type": sender_bag.tissue_type,
                "lesion_uid": sender_bag.lesion_uid,
                "library_uid": sender_bag.library_uid,
                "sender_subpop": s_sub,
                "receiver_subpop": r_sub,
                "status": LR_MAIN_NE_LOW_SUBPOP,
                "score": float("nan"),
                "ligand_min_mean_cp10k": float("nan"),
                "receptor_min_mean_cp10k": float("nan"),
                "n_sender_cells": int(s_idx.size),
                "n_receiver_cells": int(r_idx.size),
                "n_denom_genes": len(g_lr_denom),
                "n_missing_denom_genes": 0,
                "used_single_lib_fallback": False,
            }

        # Extract exact G_lr_denom columns from both bags (guaranteed present & identical order)
        s_cols = [s_g2i[g] for g in g_lr_denom]
        r_cols = [r_g2i[g] for g in g_lr_denom]
        s_mat = sender_bag.matrix[s_idx, :][:, s_cols].tocsr()
        r_mat = receiver_bag.matrix[r_idx, :][:, r_cols].tocsr()
        combined = sp.vstack([s_mat, r_mat], format="csr")
        n_s = int(s_mat.shape[0])
        n_r = int(r_mat.shape[0])
        res = score_lr_axis_strict_denom(
            matrix=combined,
            genes=list(g_lr_denom),
            measured_genes=frozenset(g_lr_denom),
            value_scale=sender_bag.value_scale,
            sender_cell_indices=np.arange(0, n_s, dtype=np.int64),
            receiver_cell_indices=np.arange(n_s, n_s + n_r, dtype=np.int64),
            ligand_genes=lig,
            receptor_genes=rec,
            hk_reference_genes=hk_genes,
            sender_subpop_status=s_status,
            receiver_subpop_status=r_status,
            library_uid=sender_bag.library_uid,
            axis_id=ax_id,
            sender_subpop=s_sub,
            receiver_subpop=r_sub,
            min_cells_per_side=min_cells_per_side,
            scale_factor=scale_factor,
        )

    mapped_status = _STATUS_MAP.get(res.status, res.status)
    return {
        "axis_id": ax_id,
        "cohort_id": sender_bag.cohort_id,
        "donor_uid": sender_bag.donor_uid,
        "tissue_type": sender_bag.tissue_type,
        "lesion_uid": sender_bag.lesion_uid,
        "library_uid": sender_bag.library_uid,
        "sender_subpop": s_sub,
        "receiver_subpop": r_sub,
        "status": mapped_status,
        "score": float(res.score),
        "ligand_min_mean_cp10k": float(res.ligand_min_mean_cp10k),
        "receptor_min_mean_cp10k": float(res.receptor_min_mean_cp10k),
        "n_sender_cells": int(res.n_sender_cells),
        "n_receiver_cells": int(res.n_receiver_cells),
        "n_denom_genes": int(res.n_denom_genes),
        "n_missing_denom_genes": len(res.missing_denom_genes),
        "used_single_lib_fallback": False,
    }


def score_lr_axis_exploratory_single_lib_fallback(
    *,
    sender_bag: BagExpressionInput,
    receiver_bag: BagExpressionInput,
    sender_eval: BagSubpopEvaluation,
    receiver_eval: BagSubpopEvaluation,
    axis: Mapping[str, Any],
    gate_axis_genes: Sequence[str],
    main_strict_status: str,
    min_cells_per_side: int = LR_MIN_CELLS_PER_SIDE,
    scale_factor: float = 10000.0,
) -> Dict[str, Any]:
    """ISOLATED EXPLORATORY-ONLY single-library `G_gate` denominator scorer (NEVER enters main family!).

    Exists solely to populate `exploratory_lr_single_lib_fallback.csv` marked
    `NON_CONFIRMATORY_EXPLORATORY_ONLY` per Part 06 §2.2.
    """
    ax_id = str(axis["axis_id"])
    s_sub = str(axis["sender_subpop"])
    r_sub = str(axis["receiver_subpop"])
    lig = tuple(axis["ligand_genes"])
    rec = tuple(axis["receptor_genes"])

    base = {
        "axis_id": ax_id,
        "cohort_id": sender_bag.cohort_id,
        "donor_uid": sender_bag.donor_uid,
        "tissue_type": sender_bag.tissue_type,
        "lesion_uid": sender_bag.lesion_uid,
        "library_uid": sender_bag.library_uid,
        "sender_subpop": s_sub,
        "receiver_subpop": r_sub,
        "main_strict_status": str(main_strict_status),
        "exploratory_status": "EXPLORATORY_NE",
        "exploratory_single_lib_score": float("nan"),
        "n_single_lib_denom_genes": 0,
        "analysis_role": EXPLORATORY_ROLE_TAG,
        "excluded_from_primary_family": True,
    }

    s_status = (
        LR_SCORE_NE_UNMEASURABLE_SUBPOP
        if str(sender_bag.bag_status) == "ABSTAIN_GATE_UNMEASURABLE"
        else str(sender_eval.gate_result.subpop_status.get(s_sub, LR_SCORE_NE_UNMEASURABLE_SUBPOP))
    )
    r_status = (
        LR_SCORE_NE_UNMEASURABLE_SUBPOP
        if str(receiver_bag.bag_status) == "ABSTAIN_GATE_UNMEASURABLE"
        else str(receiver_eval.gate_result.subpop_status.get(r_sub, LR_SCORE_NE_UNMEASURABLE_SUBPOP))
    )
    s_idx = np.zeros(0, dtype=np.int64) if s_status != SUBPOP_MEASURABLE else sender_eval.get_subpop_indices(s_sub)
    r_idx = np.zeros(0, dtype=np.int64) if r_status != SUBPOP_MEASURABLE else receiver_eval.get_subpop_indices(r_sub)
    if (
        s_status != SUBPOP_MEASURABLE
        or r_status != SUBPOP_MEASURABLE
        or int(s_idx.size) < int(min_cells_per_side)
        or int(r_idx.size) < int(min_cells_per_side)
    ):
        return base

    s_g2i = {str(g): i for i, g in enumerate(sender_bag.genes.tolist())}
    r_g2i = {str(g): i for i, g in enumerate(receiver_bag.genes.tolist())}
    common_measured = sender_bag.measured_genes & receiver_bag.measured_genes
    gate_set = frozenset(str(g) for g in gate_axis_genes)

    if any((g not in common_measured) or (g not in s_g2i) or (g not in r_g2i) for g in (*lig, *rec)):
        return base

    obs_gate = [g for g in dict.fromkeys([*gate_set, *lig, *rec]) if (g in common_measured and g in s_g2i and g in r_g2i)]
    if not obs_gate:
        return base

    obs_pos = {g: i for i, g in enumerate(obs_gate)}
    s_lin = _extract_linear_subset_matrix(
        sender_bag.matrix, s_idx, [s_g2i[g] for g in obs_gate], value_scale=sender_bag.value_scale
    )
    r_lin = _extract_linear_subset_matrix(
        receiver_bag.matrix, r_idx, [r_g2i[g] for g in obs_gate], value_scale=receiver_bag.value_scale
    )
    l_s = np.sum(s_lin, axis=1)
    l_r = np.sum(r_lin, axis=1)
    if np.any(l_s <= 0.0) or np.any(l_r <= 0.0):
        return base

    lig_cols = np.asarray([obs_pos[g] for g in lig], dtype=np.int64)
    rec_cols = np.asarray([obs_pos[g] for g in rec], dtype=np.int64)
    s_cp = float(scale_factor) * s_lin[:, lig_cols] / l_s[:, np.newaxis]
    r_cp = float(scale_factor) * r_lin[:, rec_cols] / l_r[:, np.newaxis]
    score = math.sqrt(max(0.0, float(np.min(np.mean(s_cp, axis=0)))) * max(0.0, float(np.min(np.mean(r_cp, axis=0)))))

    base["exploratory_status"] = "EXPLORATORY_SINGLE_LIB_OK"
    base["exploratory_single_lib_score"] = float(score)
    base["n_single_lib_denom_genes"] = len(obs_gate)
    return base


@dataclass
class FrozenLREvaluationBundle:
    """Complete M7 strict-denom frozen-family LIANA+ evaluation output."""

    status: str  # EMPTY_FROZEN_LR_FAMILY | VALID_ZERO_SIGNIFICANT_AXES | VALID_SIGNIFICANT_AXES_FOUND
    n_frozen_axes: int
    n_estimable_axes: int
    n_significant_fdr05: int
    main_family_df: pd.DataFrame
    lesion_scores_df: pd.DataFrame
    exploratory_fallback_df: pd.DataFrame
    summary: Dict[str, Any]


def evaluate_frozen_lr_family(
    *,
    frozen_axes: Sequence[Mapping[str, Any]],
    bags_by_lineage: Mapping[str, Sequence[BagExpressionInput]],
    subpop_evals_by_bag_key: Mapping[str, BagSubpopEvaluation],
    hk200_genes: Sequence[str],
    cohort_scope: str = "EXT_E1_POOLED",
    gate_axis_genes: Optional[Sequence[str]] = None,
    emit_exploratory_single_lib_fallback: bool = True,
    fdr_threshold: float = 0.05,
    min_cells_per_side: int = LR_MIN_CELLS_PER_SIDE,
    scale_factor: float = 10000.0,
) -> FrozenLREvaluationBundle:
    """Run strict-denom frozen-family LIANA+ test with full-family BH correction (ZERO main fallback!).

    If `frozen_axes` is empty `[]`, returns a valid empty-family compliant bundle.
    All unestimable (`m == 0`) axes remain in `main_family_df` with `p_one_sided = 1.0` placeholders
    so the BH denominator NEVER shrinks below `len(frozen_axes)`.
    """
    norm_axes = [_normalize_axis_record(ax, hk200_genes) for ax in frozen_axes]
    n_fam = len(norm_axes)

    if n_fam == 0:
        empty_main = pd.DataFrame(columns=list(MAIN_LR_RESULTS_COLUMNS))
        empty_les = pd.DataFrame(columns=list(LESION_LR_COLUMNS))
        empty_exp = pd.DataFrame(columns=list(EXPLORATORY_FALLBACK_COLUMNS))
        summary = {
            "schema_version": "2.7.0",
            "status": "EMPTY_FROZEN_LR_FAMILY",
            "cohort_scope": str(cohort_scope),
            "n_frozen_axes": 0,
            "n_estimable_axes": 0,
            "n_significant_fdr05": 0,
            "fdr_threshold": float(fdr_threshold),
            "single_lib_fallback_prohibited_in_main": True,
            "valid_formal_result": True,
            "note": "Frozen M5 L-R family is empty (0 axes); delivered compliant empty-family report without post-hoc axis fabrication.",
        }
        return FrozenLREvaluationBundle(
            status="EMPTY_FROZEN_LR_FAMILY",
            n_frozen_axes=0,
            n_estimable_axes=0,
            n_significant_fdr05=0,
            main_family_df=empty_main,
            lesion_scores_df=empty_les,
            exploratory_fallback_df=empty_exp,
            summary=summary,
        )

    # Index measurement-valid pure-lineage bags by (lineage, library_uid)
    # (M2's 50-cell MIL bag flag `ABSTAIN_LOW_CELL_COUNT` MUST NOT override M7's 10-cell L-R rule!)
    by_lin_lib: Dict[Tuple[str, str], BagExpressionInput] = {}
    all_lib_uids: set[str] = set()
    for lin, blist in bags_by_lineage.items():
        for b in blist:
            if is_lr_measurement_valid_bag(b):
                by_lin_lib[(str(lin), b.library_uid)] = b
                all_lib_uids.add(b.library_uid)
    sorted_lib_uids = sorted(all_lib_uids)

    _ne_priority = {
        LR_MAIN_NE_INCOMPLETE_DENOM: 0,
        LR_MAIN_NE_UNMEASURABLE_SUBPOP: 1,
        LR_MAIN_NE_LOW_SUBPOP: 2,
        LR_MAIN_NE_ZERO_DENOM: 3,
    }

    lesion_rows: List[Dict[str, Any]] = []
    exp_rows: List[Dict[str, Any]] = []
    axis_records: List[Dict[str, Any]] = []

    for ax in norm_axes:
        ax_id = ax["axis_id"]
        s_lin = ax["sender_lineage"]
        r_lin = ax["receiver_lineage"]
        dir_lr = int(ax["direction"])

        n_lib_total = 0
        n_lib_ok = 0
        libs_by_lesion: Dict[Tuple[str, str, str, str], List[Dict[str, Any]]] = {}

        for lib_uid in sorted_lib_uids:
            sb = by_lin_lib.get((s_lin, lib_uid))
            rb = by_lin_lib.get((r_lin, lib_uid))
            if sb is None or rb is None:
                continue
            se = subpop_evals_by_bag_key.get(sb.bag_key)
            re = subpop_evals_by_bag_key.get(rb.bag_key)
            if se is None or re is None:
                continue

            n_lib_total += 1
            lrow = score_library_pair_strict_denom(
                sender_bag=sb,
                receiver_bag=rb,
                sender_eval=se,
                receiver_eval=re,
                axis=ax,
                min_cells_per_side=min_cells_per_side,
                scale_factor=scale_factor,
            )
            les_key = (str(sb.cohort_id), str(sb.donor_uid), str(sb.tissue_type), str(sb.lesion_uid))
            libs_by_lesion.setdefault(les_key, []).append(lrow)

            st = lrow["status"]
            if st == LR_MAIN_OK and math.isfinite(float(lrow["score"])):
                n_lib_ok += 1
            elif st == LR_MAIN_NE_INCOMPLETE_DENOM:
                if emit_exploratory_single_lib_fallback and gate_axis_genes is not None:
                    exp_rows.append(
                        score_lr_axis_exploratory_single_lib_fallback(
                            sender_bag=sb,
                            receiver_bag=rb,
                            sender_eval=se,
                            receiver_eval=re,
                            axis=ax,
                            gate_axis_genes=gate_axis_genes,
                            main_strict_status=st,
                            min_cells_per_side=min_cells_per_side,
                            scale_factor=scale_factor,
                        )
                    )

        # Collapse replicate libraries within each physical lesion_uid FIRST!
        n_les_total = 0
        n_ok = 0
        n_ne_inc = 0
        n_ne_low = 0
        n_ne_unm = 0
        n_ne_z = 0
        by_dt: Dict[Tuple[str, str], List[float]] = {}

        for (cid, d_uid, t_type, les_uid), llist in sorted(libs_by_lesion.items()):
            n_les_total += 1
            ok_libs = [
                lr for lr in llist
                if lr["status"] == LR_MAIN_OK and math.isfinite(float(lr["score"]))
            ]
            lib_uids_joined = ";".join(str(lr["library_uid"]) for lr in llist)
            total_s_cells = sum(int(lr["n_sender_cells"]) for lr in llist)
            total_r_cells = sum(int(lr["n_receiver_cells"]) for lr in llist)

            if ok_libs:
                n_ok += 1
                les_score = float(np.mean([float(lr["score"]) for lr in ok_libs], dtype=np.float64))
                les_lig = float(np.mean([float(lr["ligand_min_mean_cp10k"]) for lr in ok_libs], dtype=np.float64))
                les_rec = float(np.mean([float(lr["receptor_min_mean_cp10k"]) for lr in ok_libs], dtype=np.float64))
                les_status = LR_MAIN_OK
                n_miss_d = 0
                by_dt.setdefault((d_uid, t_type), []).append(les_score)
            else:
                best_ne = min(llist, key=lambda lr: _ne_priority.get(str(lr["status"]), 99))
                les_status = str(best_ne["status"])
                les_score = float("nan")
                les_lig = float("nan")
                les_rec = float("nan")
                n_miss_d = max(int(lr["n_missing_denom_genes"]) for lr in llist)
                if les_status == LR_MAIN_NE_INCOMPLETE_DENOM:
                    n_ne_inc += 1
                elif les_status == LR_MAIN_NE_LOW_SUBPOP:
                    n_ne_low += 1
                elif les_status == LR_MAIN_NE_UNMEASURABLE_SUBPOP:
                    n_ne_unm += 1
                elif les_status == LR_MAIN_NE_ZERO_DENOM:
                    n_ne_z += 1

            lesion_rows.append(
                {
                    "axis_id": ax_id,
                    "cohort_id": cid,
                    "donor_uid": d_uid,
                    "tissue_type": t_type,
                    "lesion_uid": les_uid,
                    "library_uid": lib_uids_joined,
                    "n_libraries_in_lesion": len(llist),
                    "n_libraries_ok": len(ok_libs),
                    "sender_subpop": ax["sender_subpop"],
                    "receiver_subpop": ax["receiver_subpop"],
                    "status": les_status,
                    "score": les_score,
                    "ligand_min_mean_cp10k": les_lig,
                    "receptor_min_mean_cp10k": les_rec,
                    "n_sender_cells": total_s_cells,
                    "n_receiver_cells": total_r_cells,
                    "n_denom_genes": len(ax["g_lr_denom"]),
                    "n_missing_denom_genes": n_miss_d,
                    "used_single_lib_fallback": False,
                }
            )

        # Equal-weight lesion average across distinct lesion_uids per (donor, tissue) -> C_bar_{i,t}(a)
        dt_mean = {k: float(np.mean(v, dtype=np.float64)) for k, v in by_dt.items() if v}
        donors = sorted({k[0] for k in dt_mean.keys()})
        oriented_dts: List[float] = []
        q_dt: List[float] = []
        q_dn: List[float] = []
        for d in donors:
            has_pt = (d, "PT") in dt_mean
            has_lm = (d, "LM") in dt_mean
            if has_pt and has_lm:
                delta_t = float(dir_lr) * (dt_mean[(d, "LM")] - dt_mean[(d, "PT")])
                oriented_dts.append(delta_t)
                if (d, "NC") in dt_mean and (d, "NL") in dt_mean:
                    q_dt.append(delta_t)
                    q_dn.append(float(dir_lr) * (dt_mean[(d, "NL")] - dt_mean[(d, "NC")]))

        sf = _consistent_sign_flip_test(
            oriented_dts,
            seed_tokens=("liana_lr", cohort_scope, ax_id),
        )
        axis_records.append(
            {
                "axis_id": ax_id,
                "sender_lineage": s_lin,
                "sender_subpop": ax["sender_subpop"],
                "receiver_lineage": r_lin,
                "receiver_subpop": ax["receiver_subpop"],
                "ligand_genes": "+".join(ax["ligand_genes"]),
                "receptor_genes": "+".join(ax["receptor_genes"]),
                "n_g_lr_denom": len(ax["g_lr_denom"]),
                "frozen_direction": dir_lr,
                "cohort_scope": str(cohort_scope),
                "n_lesions_total": int(n_les_total),
                "n_lesions_ok": int(n_ok),
                "n_lesions_ne_incomplete_denom": int(n_ne_inc),
                "n_lesions_ne_low_subpop": int(n_ne_low),
                "n_lesions_ne_unmeasurable_subpop": int(n_ne_unm),
                "n_lesions_ne_zero_denom": int(n_ne_z),
                "n_libraries_total": int(n_lib_total),
                "n_libraries_ok": int(n_lib_ok),
                "n_pair": int(sf.n_pair),
                "n_tie": int(sf.n_tie),
                "m_nontie": int(sf.m_nontie),
                "n_positive": int(sf.n_positive),
                "mu_all_pairs_oriented": float(sf.mu_all_pairs),
                "t_obs_nontie_oriented": float(sf.t_obs_nontie),
                "n_quartet": len(q_dt),
                "sum_dt_q_oriented": float(np.sum(q_dt)) if q_dt else float("nan"),
                "sum_abs_dn_q": float(np.sum(np.abs(q_dn))) if q_dn else float("nan"),
                "p_one_sided": float(sf.p_one_sided),
                "p_two_sided": float(sf.p_two_sided),
                "p_binomial_one_sided": float(sf.p_binomial_one_sided),
                "fdr_bh_one_sided": 1.0,
                "fdr_bh_two_sided": 1.0,
                "significant_fdr05": False,
                "is_estimable": bool(sf.is_estimable),
                "placeholder_p_used": bool(sf.placeholder_p_used),
                "sign_flip_method": str(sf.method),
                "used_single_lib_fallback": False,
            }
        )

    # Full-family BH correction across ALL n_fam frozen axes (unestimable m==0 axes kept at p=1.0!)
    fdr_1s = benjamini_hochberg_full_family([r["p_one_sided"] for r in axis_records], family_size=n_fam)
    fdr_2s = benjamini_hochberg_full_family([r["p_two_sided"] for r in axis_records], family_size=n_fam)
    for rec, q1, q2 in zip(axis_records, fdr_1s, fdr_2s):
        rec["fdr_bh_one_sided"] = float(q1)
        rec["fdr_bh_two_sided"] = float(q2)
        rec["significant_fdr05"] = bool(rec["is_estimable"] and (q1 < float(fdr_threshold)))

    main_df = pd.DataFrame(axis_records, columns=list(MAIN_LR_RESULTS_COLUMNS))
    lesion_df = pd.DataFrame(lesion_rows, columns=list(LESION_LR_COLUMNS)) if lesion_rows else pd.DataFrame(columns=list(LESION_LR_COLUMNS))
    exp_df = pd.DataFrame(exp_rows, columns=list(EXPLORATORY_FALLBACK_COLUMNS)) if exp_rows else pd.DataFrame(columns=list(EXPLORATORY_FALLBACK_COLUMNS))

    n_est = int(sum(1 for r in axis_records if r["is_estimable"]))
    n_sig = int(sum(1 for r in axis_records if r["significant_fdr05"]))
    status = "VALID_SIGNIFICANT_AXES_FOUND" if n_sig > 0 else "VALID_ZERO_SIGNIFICANT_AXES"

    summary = {
        "schema_version": "2.7.0",
        "status": status,
        "cohort_scope": str(cohort_scope),
        "n_frozen_axes": int(n_fam),
        "n_estimable_axes": int(n_est),
        "n_unestimable_placeholder_axes": int(n_fam - n_est),
        "n_significant_fdr05": int(n_sig),
        "fdr_threshold": float(fdr_threshold),
        "single_lib_fallback_prohibited_in_main": True,
        "n_exploratory_fallback_rows_isolated": int(len(exp_df)),
        "valid_formal_result": True,
    }
    return FrozenLREvaluationBundle(
        status=status,
        n_frozen_axes=int(n_fam),
        n_estimable_axes=int(n_est),
        n_significant_fdr05=int(n_sig),
        main_family_df=main_df,
        lesion_scores_df=lesion_df,
        exploratory_fallback_df=exp_df,
        summary=summary,
    )


__all__ = [
    "EXPLORATORY_FALLBACK_COLUMNS",
    "EXPLORATORY_ROLE_TAG",
    "FrozenLREvaluationBundle",
    "LESION_LR_COLUMNS",
    "LR_MAIN_NE_INCOMPLETE_DENOM",
    "LR_MAIN_NE_LOW_SUBPOP",
    "LR_MAIN_NE_UNMEASURABLE_SUBPOP",
    "LR_MAIN_NE_ZERO_DENOM",
    "LR_MAIN_OK",
    "MAIN_LR_RESULTS_COLUMNS",
    "evaluate_frozen_lr_family",
    "is_lr_measurement_valid_bag",
    "load_frozen_lr_family_manifest",
    "score_library_pair_strict_denom",
    "score_lr_axis_exploratory_single_lib_fallback",
]

"""Strong Kleene three-valued logic (TRUE / FALSE / UNKNOWN) predicate engine.

Shared contract for M2 major-lineage gating (Part 02 §2.4) and M3 subpopulation
gating (Part 03 §2.1 & §2.2):
- For any marker set M with k_min(M) = min(2, |M|):
    |M_obs(b)| < k_min(M) => measurable = False, S_M(c) = NaN.
- Any inequality predicate (Geq, Lt, Gt, Leq) on an unmeasurable / NaN score ALWAYS
  returns KleeneTruth.UNKNOWN — NEVER evaluating `< thr` as TRUE on missing markers!
- Strong Kleene conjunction/disjunction/negation:
    TRUE  AND UNKNOWN = UNKNOWN
    FALSE AND UNKNOWN = FALSE
    TRUE  OR  UNKNOWN = TRUE
    FALSE OR  UNKNOWN = UNKNOWN
    NOT UNKNOWN       = UNKNOWN
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import scipy.sparse as sp


class KleeneTruth(IntEnum):
    """Strong Kleene three-valued truth constants."""

    FALSE = 0
    TRUE = 1
    UNKNOWN = 2


# ---------------------------------------------------------------------------
# Scalar strong Kleene operators
# ---------------------------------------------------------------------------

def kleene_not(a: KleeneTruth) -> KleeneTruth:
    if a == KleeneTruth.TRUE:
        return KleeneTruth.FALSE
    if a == KleeneTruth.FALSE:
        return KleeneTruth.TRUE
    return KleeneTruth.UNKNOWN


def kleene_and(a: KleeneTruth, b: KleeneTruth) -> KleeneTruth:
    if a == KleeneTruth.FALSE or b == KleeneTruth.FALSE:
        return KleeneTruth.FALSE
    if a == KleeneTruth.TRUE and b == KleeneTruth.TRUE:
        return KleeneTruth.TRUE
    return KleeneTruth.UNKNOWN


def kleene_or(a: KleeneTruth, b: KleeneTruth) -> KleeneTruth:
    if a == KleeneTruth.TRUE or b == KleeneTruth.TRUE:
        return KleeneTruth.TRUE
    if a == KleeneTruth.FALSE and b == KleeneTruth.FALSE:
        return KleeneTruth.FALSE
    return KleeneTruth.UNKNOWN


# ---------------------------------------------------------------------------
# Vectorized strong Kleene operators (np.int8 arrays with values 0/1/2)
# ---------------------------------------------------------------------------

def _as_kleene_array(arr: np.ndarray | Sequence[int] | KleeneTruth) -> np.ndarray:
    out = np.asarray(arr, dtype=np.int8)
    return out


def kleene_not_vec(a: np.ndarray) -> np.ndarray:
    arr = _as_kleene_array(a)
    out = np.full(arr.shape, int(KleeneTruth.UNKNOWN), dtype=np.int8)
    out[arr == int(KleeneTruth.TRUE)] = int(KleeneTruth.FALSE)
    out[arr == int(KleeneTruth.FALSE)] = int(KleeneTruth.TRUE)
    return out


def kleene_and_vec(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    arr_a = _as_kleene_array(a)
    arr_b = _as_kleene_array(b)
    shape = np.broadcast_shapes(arr_a.shape, arr_b.shape)
    out = np.full(shape, int(KleeneTruth.UNKNOWN), dtype=np.int8)
    both_true = (arr_a == int(KleeneTruth.TRUE)) & (arr_b == int(KleeneTruth.TRUE))
    either_false = (arr_a == int(KleeneTruth.FALSE)) | (arr_b == int(KleeneTruth.FALSE))
    out[both_true] = int(KleeneTruth.TRUE)
    out[either_false] = int(KleeneTruth.FALSE)
    return out


def kleene_or_vec(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    arr_a = _as_kleene_array(a)
    arr_b = _as_kleene_array(b)
    shape = np.broadcast_shapes(arr_a.shape, arr_b.shape)
    out = np.full(shape, int(KleeneTruth.UNKNOWN), dtype=np.int8)
    either_true = (arr_a == int(KleeneTruth.TRUE)) | (arr_b == int(KleeneTruth.TRUE))
    both_false = (arr_a == int(KleeneTruth.FALSE)) & (arr_b == int(KleeneTruth.FALSE))
    out[both_false] = int(KleeneTruth.FALSE)
    out[either_true] = int(KleeneTruth.TRUE)
    return out


def kleene_all_vec(arrays: Sequence[np.ndarray], n_cells: Optional[int] = None) -> np.ndarray:
    """Conjunction across a sequence of Kleene truth vectors (empty -> all TRUE)."""
    if not arrays:
        if n_cells is None:
            raise ValueError("n_cells must be provided when reducing an empty predicate list")
        return np.full(n_cells, int(KleeneTruth.TRUE), dtype=np.int8)
    acc = _as_kleene_array(arrays[0]).copy()
    for nxt in arrays[1:]:
        acc = kleene_and_vec(acc, nxt)
    return acc


def kleene_any_vec(arrays: Sequence[np.ndarray], n_cells: Optional[int] = None) -> np.ndarray:
    """Disjunction across a sequence of Kleene truth vectors (empty -> all FALSE)."""
    if not arrays:
        if n_cells is None:
            raise ValueError("n_cells must be provided when reducing an empty predicate list")
        return np.full(n_cells, int(KleeneTruth.FALSE), dtype=np.int8)
    acc = _as_kleene_array(arrays[0]).copy()
    for nxt in arrays[1:]:
        acc = kleene_or_vec(acc, nxt)
    return acc


# ---------------------------------------------------------------------------
# Three-valued inequality predicates (NaN / unmeasurable ALWAYS -> UNKNOWN)
# ---------------------------------------------------------------------------

def _eval_ineq(
    scores: np.ndarray,
    threshold: float,
    op: str,
    *,
    measurable: Optional[bool] = None,
) -> np.ndarray:
    arr = np.asarray(scores, dtype=np.float64)
    out = np.full(arr.shape, int(KleeneTruth.UNKNOWN), dtype=np.int8)
    if measurable is False:
        return out
    finite_valid = ~np.isnan(arr)
    if not np.any(finite_valid):
        return out
    vals = arr[finite_valid]
    if op == "Geq":
        cond = vals >= threshold
    elif op == "Lt":
        cond = vals < threshold
    elif op == "Gt":
        cond = vals > threshold
    elif op == "Leq":
        cond = vals <= threshold
    else:
        raise ValueError(f"Unsupported Kleene inequality op: {op!r}")
    out[finite_valid] = np.where(cond, int(KleeneTruth.TRUE), int(KleeneTruth.FALSE)).astype(np.int8)
    return out


def kleene_geq(
    scores: np.ndarray, threshold: float, *, measurable: Optional[bool] = None
) -> np.ndarray:
    return _eval_ineq(scores, threshold, "Geq", measurable=measurable)


def kleene_lt(
    scores: np.ndarray, threshold: float, *, measurable: Optional[bool] = None
) -> np.ndarray:
    return _eval_ineq(scores, threshold, "Lt", measurable=measurable)


def kleene_gt(
    scores: np.ndarray, threshold: float, *, measurable: Optional[bool] = None
) -> np.ndarray:
    return _eval_ineq(scores, threshold, "Gt", measurable=measurable)


def kleene_leq(
    scores: np.ndarray, threshold: float, *, measurable: Optional[bool] = None
) -> np.ndarray:
    return _eval_ineq(scores, threshold, "Leq", measurable=measurable)


# ---------------------------------------------------------------------------
# Marker-set scoring under library mask m_g(b)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MarkerScoreResult:
    """Measurability and cell-level arithmetic mean score S_M(c) for one marker set."""

    name: str
    markers: tuple[str, ...]
    observed_markers: tuple[str, ...]
    k_min: int
    measurable: bool
    scores: np.ndarray  # float64 shape (n_cells,); all NaN when measurable is False


def score_marker_set(
    matrix: sp.spmatrix | np.ndarray,
    gene_to_idx: Mapping[str, int],
    measured_genes: set[str] | frozenset[str],
    markers: Sequence[str],
    *,
    name: str = "",
    k_min: Optional[int] = None,
) -> MarkerScoreResult:
    """Compute S_M(c) on gate-normalized expression matrix under library mask m_g(b).

    A marker is observed iff it is BOTH measured in `measured_genes` (`m_g(b) = 1`) AND
    physically present in `gene_to_idx` (never synthesizing 0.0 from absent matrix columns!).
    If |M_obs(b)| < min(2, |M|) (or explicit k_min), sets measurable=False and scores=NaN.
    """
    marker_tuple = tuple(str(g) for g in markers)
    k_req = min(2, len(marker_tuple)) if k_min is None else int(k_min)
    observed = tuple(g for g in marker_tuple if g in measured_genes and g in gene_to_idx)
    n_cells = int(matrix.shape[0])

    if len(observed) < k_req or len(observed) == 0:
        return MarkerScoreResult(
            name=name,
            markers=marker_tuple,
            observed_markers=observed,
            k_min=k_req,
            measurable=False,
            scores=np.full(n_cells, np.nan, dtype=np.float64),
        )

    present_cols = [gene_to_idx[g] for g in observed]
    sub = matrix[:, present_cols]
    if sp.issparse(sub):
        row_sum = np.asarray(sub.sum(axis=1), dtype=np.float64).ravel()
    else:
        row_sum = np.asarray(sub, dtype=np.float64).sum(axis=1).ravel()
    scores = row_sum / float(len(observed))

    return MarkerScoreResult(
        name=name,
        markers=marker_tuple,
        observed_markers=observed,
        k_min=k_req,
        measurable=True,
        scores=scores,
    )


def evaluate_predicate_spec(
    pred_spec: Mapping[str, Any],
    marker_results: Mapping[str, MarkerScoreResult],
) -> np.ndarray:
    """Evaluate a YAML predicate dict {'op': 'Geq'|'Lt', 'marker_set': name, 'threshold': tau}."""
    op = str(pred_spec["op"])
    mset = str(pred_spec["marker_set"])
    thr = float(pred_spec["threshold"])
    if mset not in marker_results:
        raise KeyError(f"Marker set {mset!r} missing from marker_results")
    res = marker_results[mset]
    return _eval_ineq(res.scores, thr, op, measurable=res.measurable)


# ---------------------------------------------------------------------------
# Shared M3 Subpopulation three-valued gating evaluator (Part 03 §2.1 & §2.2)
# ---------------------------------------------------------------------------

SUBPOP_MEASURABLE = "SUBPOP_MEASURABLE"
SUBPOP_UNMEASURABLE = "SUBPOP_UNMEASURABLE"
SUBPOP_AMBIGUOUS = "subpop_ambiguous"


@dataclass
class SubpopGateResult:
    """Library- and cell-level three-valued subpopulation gating output for one lineage."""

    lineage: str
    n_cells: int
    marker_results: dict[str, MarkerScoreResult]
    subpop_status: dict[str, str]  # subpop_enum -> SUBPOP_MEASURABLE | SUBPOP_UNMEASURABLE
    missing_required_sets: dict[str, list[str]]
    precondition_truth: dict[str, np.ndarray]  # subpop_enum -> KleeneTruth int8 array
    subpop_masks: dict[str, np.ndarray]  # subpop_enum -> bool array (False when UNMEASURABLE)
    disjoint_labels: np.ndarray  # per-cell mutually exclusive label among sibling subpops / subpop_ambiguous / SUBPOP_UNMEASURABLE


def evaluate_subpop_gates_kleene(
    matrix: sp.spmatrix | np.ndarray,
    gene_to_idx: Mapping[str, int],
    measured_genes: set[str] | frozenset[str],
    lineage: str,
    subpop_gates_cfg: Mapping[str, Any],
) -> SubpopGateResult:
    """Evaluate frozen three-valued subpopulation gates from configs/frozen_subpop_gates.yaml.

    Implements Part 03 §2.1-2.2 strictly:
    - Any missing positive, negative-exclusion, or sibling competition marker set in R(G)
      marks subpop G as SUBPOP_UNMEASURABLE for the library (zero false negative assignments!).
    - Precondition predicates evaluate strictly under strong Kleene K3; UNKNOWN NEVER
      satisfies a negative `< threshold` exclusion predicate.
    - Sibling subpops enforce mutual exclusivity via competitive score >= 0.50 and
      lead over every other sibling competitive score >= 0.20.
    """
    lineages_cfg = subpop_gates_cfg.get("lineages", subpop_gates_cfg)
    if lineage not in lineages_cfg:
        raise KeyError(f"Lineage {lineage!r} not found in frozen_subpop_gates config")

    lcfg = lineages_cfg[lineage]
    n_cells = int(matrix.shape[0])
    min_comp_default = float(lcfg.get("min_competitive_score", 0.50))
    sibling_margin = float(lcfg.get("sibling_margin", 0.20))

    # 1. Score all declared marker sets for this lineage under m_g(b)
    marker_results: dict[str, MarkerScoreResult] = {}
    for ms_name, ms_spec in lcfg["marker_sets"].items():
        marker_results[ms_name] = score_marker_set(
            matrix=matrix,
            gene_to_idx=gene_to_idx,
            measured_genes=measured_genes,
            markers=ms_spec["markers"],
            name=ms_name,
            k_min=ms_spec.get("k_min"),
        )

    sibling_subpops: list[str] = list(lcfg["sibling_competitive_subpops"])
    subpops_cfg: Mapping[str, Any] = lcfg["subpopulations"]

    subpop_status: dict[str, str] = {}
    missing_required_sets: dict[str, list[str]] = {}
    precondition_truth: dict[str, np.ndarray] = {}
    subpop_masks: dict[str, np.ndarray] = {}

    # Pre-collect sibling competitive score arrays
    sibling_comp_scores: dict[str, MarkerScoreResult] = {}
    for sib in sibling_subpops:
        comp_name = subpops_cfg[sib]["competitive_marker_set"]
        sibling_comp_scores[sib] = marker_results[comp_name]

    # 2. Evaluate each subpopulation
    disjoint_labels = np.full(n_cells, SUBPOP_AMBIGUOUS, dtype=object)
    any_sibling_measurable = False

    for sp_name, sp_spec in subpops_cfg.items():
        if sp_spec.get("is_lineage_all", False):
            subpop_status[sp_name] = SUBPOP_MEASURABLE
            missing_required_sets[sp_name] = []
            precondition_truth[sp_name] = np.full(n_cells, int(KleeneTruth.TRUE), dtype=np.int8)
            subpop_masks[sp_name] = np.ones(n_cells, dtype=bool)
            continue

        # Always evaluate Kleene preconditions so callers/tests can inspect UNKNOWN directly
        precond_specs = sp_spec.get("preconditions", [])
        pred_arrays = [evaluate_predicate_spec(p, marker_results) for p in precond_specs]
        pre_truth = kleene_all_vec(pred_arrays, n_cells=n_cells)
        precondition_truth[sp_name] = pre_truth

        # Library-level measurability check over R(G) (positive + negative + sibling sets)
        req_sets = list(sp_spec.get("required_marker_sets", []))
        # Also defensively include competitive_marker_set & all precondition marker sets
        comp_name = sp_spec["competitive_marker_set"]
        for extra in [comp_name] + [p["marker_set"] for p in precond_specs]:
            if extra not in req_sets:
                req_sets.append(extra)

        missing = [rs for rs in req_sets if not marker_results[rs].measurable]
        missing_required_sets[sp_name] = missing

        if missing:
            subpop_status[sp_name] = SUBPOP_UNMEASURABLE
            subpop_masks[sp_name] = np.zeros(n_cells, dtype=bool)
            continue

        any_sibling_measurable = True
        subpop_status[sp_name] = SUBPOP_MEASURABLE
        comp_min = float(sp_spec.get("competitive_min", min_comp_default))
        own_scores = sibling_comp_scores[sp_name].scores

        other_sibs = [s for s in sibling_subpops if s != sp_name]
        if other_sibs:
            other_stack = np.vstack([sibling_comp_scores[s].scores for s in other_sibs])
            second_best = np.max(other_stack, axis=0)
        else:
            second_best = np.zeros(n_cells, dtype=np.float64)

        mask = (
            (pre_truth == int(KleeneTruth.TRUE))
            & (own_scores >= comp_min)
            & ((own_scores - second_best) >= sibling_margin)
        )
        subpop_masks[sp_name] = mask
        disjoint_labels[mask] = sp_name

    if not any_sibling_measurable:
        disjoint_labels[:] = SUBPOP_UNMEASURABLE

    return SubpopGateResult(
        lineage=lineage,
        n_cells=n_cells,
        marker_results=marker_results,
        subpop_status=subpop_status,
        missing_required_sets=missing_required_sets,
        precondition_truth=precondition_truth,
        subpop_masks=subpop_masks,
        disjoint_labels=disjoint_labels,
    )

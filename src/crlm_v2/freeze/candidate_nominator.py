"""M5 Within-Lineage Candidate Nomination & Reference Panel Binding (0-3 candidates).

Implements V2.7 Master Specification §0.2, §2.1.2 & Part 05 §2 item 2:
- Reads M3 outputs (`artifacts/m3/hk_reference_panels.json`, `artifacts/m3/m3_discovered_programs.json`),
  `configs/static_exposure_ledger.json`, and M4 locked outer gene attributions (optional verification).
- If M3 returned `REFERENCE_PANEL_INSUFFICIENT_CANDIDATES` (or `< 200` hk200 genes), legitimately
  nominates an empty family (`M_cand = 0`, `nominated_candidates = []`).
- Within each canonical lineage `l in {T_NK, Myeloid, B_Plasma}`, computes the shared Dev quartet
  intersection `Q_{l,shared} = intersection_{p in C_l} Q_p`:
    * If `|Q_{l,shared}| >= 5`: selects max by `(Z_Q(Q_{l,shared}), |NES_model_attr|, -lex_rank(program_id))`
      using exact Master §2.1.2 zero-variance-safe `Z_Q` where `Z_Q(0, 0) == 0.0`.
    * If `|Q_{l,shared}| < 5`: selects max by `(|NES_model_attr|, -lex_rank(program_id))`.
  At most 1 representative per lineage (`0 <= M_cand <= 3`).
- Freezes for every nominated candidate `j`:
    * Canonical `SubpopulationSpec` enum `G_j`, `is_lineage_all`, `delta_prop_identically_zero`,
      and mandatory scientific interpretation boundary note.
    * Exact full-precision float64 30-gene L1 weights (`sum == 1.0`), `dir_j in {+1, -1}`.
    * Primary frozen denominator `G_conf_denom = hk200 U P_j` and sensitivity denominator
      `G_sens_denom = hk400 U P_j`.
    * Conservative `known_225857_lit_dir: bool` matching `configs/static_exposure_ledger.json`.
- ZERO eager module-level file reads; all file I/O routed strictly through `guarded_open`.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from crlm_v2.biology.dev_attrition_rehearsal import (
    check_known_225857_lit_dir,
    load_static_exposure_ledger,
)
from crlm_v2.biology.program_discovery_nmf import (
    SCOPE_MIN_SHARED_QUARTETS,
    ZQ_MEAN_TOL,
    ZQ_SD_TOL,
    compute_z_q,
)
from crlm_v2.biology.reference_panel_hk import (
    HK_PRIMARY_SIZE,
    HK_STATUS_INSUFFICIENT,
    HK_STATUS_OK_400,
    HK_STATUS_OK_PARTIAL_SENS,
)
from crlm_v2.biology.subpop_spec import (
    CANONICAL_LINEAGES,
    CANONICAL_SUBPOP_ENUMS,
    get_gate_exclusion_genes,
    get_subpop_scientific_boundary_note,
    is_lineage_all_scope,
)
from crlm_v2.infra.firewall import guarded_open, validate_path_access


NOMINATION_STATUS_OK = "NOMINATED"
NOMINATION_STATUS_EMPTY_HK_INSUFFICIENT = "EMPTY_FAMILY_REFERENCE_PANEL_INSUFFICIENT_CANDIDATES"
NOMINATION_STATUS_EMPTY_NO_BOUND = "EMPTY_FAMILY_NO_BOUND_CANDIDATES"


def compute_z_q_from_mean_sd(mean_u: float, sd_u: float) -> float:
    """Exact Master §2.1.2 zero-variance-safe Z_Q from precomputed `(mean_u, sd_u)`.

    Guarantees:
      - `sd_u > 1e-8` -> `mean_u / sd_u`
      - `sd_u <= 1e-8` and `|mean_u| <= 1e-12` -> `0.0` (so `Z_Q(0, 0) == 0.0`)
      - `sd_u <= 1e-8` and `|mean_u| > 1e-12` -> `+inf * sign(mean_u)`
    """
    mu = float(mean_u)
    sd = float(sd_u)
    if not (math.isfinite(mu) and math.isfinite(sd)) or sd < 0.0:
        return float("nan")
    if sd > ZQ_SD_TOL:
        return mu / sd
    if abs(mu) <= ZQ_MEAN_TOL:
        return 0.0
    return math.copysign(math.inf, mu)


def _json_safe_float(val: Optional[float]) -> Optional[float | str]:
    if val is None:
        return None
    if isinstance(val, str):
        if val in {"+inf", "-inf"}:
            return val
        val = float(val)
    f = float(val)
    if math.isnan(f):
        return None
    if math.isinf(f):
        return "+inf" if f > 0 else "-inf"
    return f


def _parse_optional_float(val: Any) -> float:
    if val is None:
        return float("nan")
    if isinstance(val, str):
        s = val.strip().lower()
        if s in {"+inf", "inf", "infinity"}:
            return math.inf
        if s in {"-inf", "-infinity"}:
            return -math.inf
        if s in {"nan", "none", ""}:
            return float("nan")
    return float(val)


@dataclass(frozen=True)
class CandidateNominationInput:
    """Single bound candidate program entering M5 within-lineage nomination."""

    program_id: str
    lineage: str
    subpop_enum: str
    direction: int  # +1 | -1
    top_genes: Tuple[str, ...]
    top_gene_weights: Dict[str, float]  # exact float64 L1-normalized
    model_attr_abs_nes: float
    quartet_donors: Tuple[str, ...] = ()
    quartet_dt_by_donor: Dict[str, float] = field(default_factory=dict)
    quartet_dn_by_donor: Dict[str, float] = field(default_factory=dict)
    precomputed_z_q_on_shared: Optional[float] = None
    precomputed_shared_quartet_donors: Tuple[str, ...] = ()
    z_q_own: float = float("nan")
    model_attr_nes: float = float("nan")
    model_attr_es: float = float("nan")
    model_attr_p_value: float = float("nan")
    model_attr_source: str = ""
    min_cross_fold_cosine: float = float("nan")
    binding_branch: str = ""


@dataclass(frozen=True)
class NominatedCandidate:
    """Frozen M5 confirmatory candidate `j` (0-3 total, <=1 per canonical lineage)."""

    candidate_id: str
    program_id: str
    lineage: str
    subpop_enum: str
    is_lineage_all: bool
    delta_prop_identically_zero: bool
    direction: int  # +1 | -1
    top_genes: Tuple[str, ...]
    top_gene_weights: Dict[str, float]
    hk200_genes: Tuple[str, ...]
    hk400_genes: Tuple[str, ...]
    g_conf_denom: Tuple[str, ...]  # hk200 U P_j
    g_sens_denom: Tuple[str, ...]  # hk400 U P_j
    known_225857_lit_dir: bool
    known_225857_lit_reason: str
    scientific_boundary_note: str
    ranking_mode: str
    n_shared_quartets: int
    shared_quartet_donors: Tuple[str, ...]
    z_q_on_lineage_shared: float
    z_q_own: float
    model_attr_nes: float
    model_attr_abs_nes: float
    model_attr_es: float
    model_attr_p_value: float
    model_attr_source: str
    min_cross_fold_cosine: float
    binding_branch: str
    candidate_sha256: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "program_id": self.program_id,
            "lineage": self.lineage,
            "subpop_enum": self.subpop_enum,
            "is_lineage_all": bool(self.is_lineage_all),
            "delta_prop_identically_zero": bool(self.delta_prop_identically_zero),
            "direction": int(self.direction),
            "top_genes": list(self.top_genes),
            "top_gene_weights": {str(g): float(w) for g, w in self.top_gene_weights.items()},
            "n_program_genes": len(self.top_genes),
            "n_hk200": len(self.hk200_genes),
            "n_hk400": len(self.hk400_genes),
            "n_g_conf_denom": len(self.g_conf_denom),
            "n_g_sens_denom": len(self.g_sens_denom),
            "g_conf_denom": list(self.g_conf_denom),
            "g_sens_denom": list(self.g_sens_denom),
            "known_225857_lit_dir": bool(self.known_225857_lit_dir),
            "known_225857_lit_reason": str(self.known_225857_lit_reason),
            "scientific_boundary_note": str(self.scientific_boundary_note),
            "ranking_mode": str(self.ranking_mode),
            "n_shared_quartets": int(self.n_shared_quartets),
            "shared_quartet_donors": list(self.shared_quartet_donors),
            "z_q_on_lineage_shared": _json_safe_float(self.z_q_on_lineage_shared),
            "z_q_own": _json_safe_float(self.z_q_own),
            "model_attr_nes": _json_safe_float(self.model_attr_nes),
            "model_attr_abs_nes": _json_safe_float(self.model_attr_abs_nes),
            "model_attr_es": _json_safe_float(self.model_attr_es),
            "model_attr_p_value": _json_safe_float(self.model_attr_p_value),
            "model_attr_source": str(self.model_attr_source),
            "min_cross_fold_cosine": _json_safe_float(self.min_cross_fold_cosine),
            "binding_branch": str(self.binding_branch),
            "candidate_sha256": str(self.candidate_sha256),
        }


@dataclass(frozen=True)
class NominationResult:
    """Complete M5 candidate nomination manifest (`M_cand in {0, 1, 2, 3}`)."""

    status: str
    hk_panel_status: str
    m_cand: int
    hk200_genes: Tuple[str, ...]
    hk400_genes: Tuple[str, ...]
    candidates: Tuple[NominatedCandidate, ...]
    lineage_selection_audit: Dict[str, Dict[str, Any]]
    source_m3_paths: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": "2.7.0",
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "status": self.status,
            "hk_panel_status": self.hk_panel_status,
            "m_cand": int(self.m_cand),
            "n_hk200": len(self.hk200_genes),
            "n_hk400_sensitivity": len(self.hk400_genes),
            "hk200_genes": list(self.hk200_genes),
            "hk400_genes": list(self.hk400_genes),
            "candidates": [c.to_dict() for c in self.candidates],
            "lineage_selection_audit": self.lineage_selection_audit,
            "source_m3_paths": list(self.source_m3_paths),
        }


def _compute_candidate_sha256(
    *,
    program_id: str,
    lineage: str,
    subpop_enum: str,
    direction: int,
    top_gene_weights: Mapping[str, float],
    g_conf_denom: Sequence[str],
    g_sens_denom: Sequence[str],
    known_225857_lit_dir: bool,
) -> str:
    payload = {
        "program_id": str(program_id),
        "lineage": str(lineage),
        "subpop_enum": str(subpop_enum),
        "direction": int(direction),
        "top_gene_weights": {str(g): repr(float(top_gene_weights[g])) for g in sorted(top_gene_weights.keys())},
        "g_conf_denom": list(g_conf_denom),
        "g_sens_denom": list(g_sens_denom),
        "known_225857_lit_dir": bool(known_225857_lit_dir),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _validate_candidate_invariants(
    *,
    lineage: str,
    subpop_enum: str,
    direction: int,
    top_genes: Sequence[str],
    top_gene_weights: Mapping[str, float],
    hk200_genes: Sequence[str],
    hk400_genes: Sequence[str],
    expected_top_n: Optional[int] = None,
) -> Tuple[Tuple[str, ...], Dict[str, float], Tuple[str, ...], Tuple[str, ...]]:
    if lineage not in CANONICAL_SUBPOP_ENUMS:
        raise ValueError(f"Non-canonical lineage in candidate nomination: {lineage!r}")
    if subpop_enum not in CANONICAL_SUBPOP_ENUMS[lineage]:
        raise ValueError(
            f"Non-canonical SubpopulationSpec enum {subpop_enum!r} for lineage {lineage!r}; "
            f"expected one of {CANONICAL_SUBPOP_ENUMS[lineage]}."
        )
    if direction not in (-1, 1):
        raise ValueError(f"Invalid candidate direction {direction!r}; must be +1 or -1.")

    genes_t = tuple(str(g) for g in top_genes)
    if not genes_t or len(set(genes_t)) != len(genes_t):
        raise ValueError(f"Candidate top_genes must be non-empty unique symbols, got len={len(genes_t)}")
    if expected_top_n is not None and len(genes_t) != int(expected_top_n):
        raise ValueError(f"Candidate must have exact {expected_top_n} genes, got {len(genes_t)}")

    gate_excl = get_gate_exclusion_genes(lineage)
    leaked_gate = sorted(set(genes_t) & gate_excl)
    if leaked_gate:
        raise ValueError(
            f"Candidate program for lineage {lineage!r} contains gate-exclusion genes {leaked_gate}!"
        )

    if set(str(k) for k in top_gene_weights.keys()) != set(genes_t):
        raise ValueError("Candidate top_gene_weights keys do not match top_genes exactly.")
    w_clean = {g: float(top_gene_weights[g]) for g in genes_t}
    w_arr = np.asarray([w_clean[g] for g in genes_t], dtype=np.float64)
    if np.any(w_arr < 0.0) or not np.all(np.isfinite(w_arr)):
        raise ValueError("Candidate top_gene_weights must be finite and non-negative.")
    w_sum = float(np.sum(w_arr))
    if abs(w_sum - 1.0) > 1e-6:
        raise ValueError(f"Candidate top_gene_weights must be L1-normalized (sum={w_sum:.12f}).")

    g_conf = tuple(dict.fromkeys([*(str(g) for g in hk200_genes), *genes_t]))
    g_sens = tuple(dict.fromkeys([*(str(g) for g in hk400_genes), *genes_t]))
    return genes_t, w_clean, g_conf, g_sens


def nominate_candidates_from_records(
    *,
    candidates_by_lineage: Mapping[str, Sequence[CandidateNominationInput]],
    hk_panel_status: str,
    hk200_genes: Sequence[str],
    hk400_genes: Sequence[str],
    exposure_ledger: Optional[Mapping[str, Any]] = None,
    min_shared_quartets: int = SCOPE_MIN_SHARED_QUARTETS,
    min_hk200_size: int = HK_PRIMARY_SIZE,
    expected_top_n: Optional[int] = None,
    source_m3_paths: Sequence[str] = (),
) -> NominationResult:
    """Deterministic Master §2.1.2 within-lineage candidate nomination from structured records.

    - If `hk_panel_status == REFERENCE_PANEL_INSUFFICIENT_CANDIDATES` or `len(hk200_genes) < min_hk200_size`,
      returns legitimate empty family (`M_cand == 0`).
    - Within each lineage `l`:
        * Computes `Q_{l,shared} = intersection_{p in C_l} Q_p` (from per-donor quartet dicts when supplied,
          else from M3's `precomputed_shared_quartet_donors`).
        * If `|Q_{l,shared}| >= 5`: ranks descending by `(Z_Q(Q_{l,shared}), |NES_model_attr|, -lex_rank(program_id))`.
        * Else: ranks descending by `(|NES_model_attr|, -lex_rank(program_id))`.
        * Nominates at most 1 representative per lineage (`0 <= M_cand <= 3`).
    """
    hk200_t = tuple(dict.fromkeys(str(g) for g in hk200_genes))
    hk400_t = tuple(dict.fromkeys(str(g) for g in hk400_genes)) if hk400_genes else hk200_t

    empty_audit: Dict[str, Dict[str, Any]] = {}
    if hk_panel_status == HK_STATUS_INSUFFICIENT or len(hk200_t) < int(min_hk200_size):
        for lin in CANONICAL_LINEAGES:
            empty_audit[lin] = {
                "n_bound_candidates": 0,
                "ranking_mode": "CLOSED_HK_PANEL_INSUFFICIENT",
                "n_shared_quartets": 0,
                "shared_quartet_donors": [],
                "nominated_program_id": None,
                "ranked_program_ids": [],
            }
        return NominationResult(
            status=NOMINATION_STATUS_EMPTY_HK_INSUFFICIENT,
            hk_panel_status=str(hk_panel_status),
            m_cand=0,
            hk200_genes=(),
            hk400_genes=(),
            candidates=(),
            lineage_selection_audit=empty_audit,
            source_m3_paths=tuple(source_m3_paths),
        )

    nominated: List[NominatedCandidate] = []
    lineage_audit: Dict[str, Dict[str, Any]] = {}

    for lin in CANONICAL_LINEAGES:
        items = list(candidates_by_lineage.get(lin, ()))
        if not items:
            lineage_audit[lin] = {
                "n_bound_candidates": 0,
                "ranking_mode": "EMPTY_LINEAGE_FAMILY",
                "n_shared_quartets": 0,
                "shared_quartet_donors": [],
                "nominated_program_id": None,
                "ranked_program_ids": [],
            }
            continue

        for it in items:
            if it.lineage != lin:
                raise ValueError(f"Lineage mismatch in candidate list for {lin!r}: got {it.lineage!r}")
            if not math.isfinite(float(it.model_attr_abs_nes)):
                raise ValueError(
                    f"Candidate {it.program_id!r} ({lin}) has non-finite |NES_model_attr|={it.model_attr_abs_nes!r}"
                )

        # Compute exact Q_{l,shared} from per-donor maps when available on all candidates
        all_have_per_donor_q = all(
            len(it.quartet_dt_by_donor) > 0 and len(it.quartet_dn_by_donor) > 0 for it in items
        )
        if all_have_per_donor_q:
            q_shared_set = set(it_d for it_d in items[0].quartet_dt_by_donor.keys() if it_d in items[0].quartet_dn_by_donor)
            for it in items[1:]:
                it_q = set(it.quartet_dt_by_donor.keys()) & set(it.quartet_dn_by_donor.keys())
                q_shared_set &= it_q
            q_shared = tuple(sorted(q_shared_set))
        else:
            # Use precomputed shared donor list exported by M3
            q_shared_set_opt: Optional[set[str]] = None
            for it in items:
                ds = set(it.precomputed_shared_quartet_donors) if it.precomputed_shared_quartet_donors else set(it.quartet_donors)
                if q_shared_set_opt is None:
                    q_shared_set_opt = ds
                else:
                    q_shared_set_opt &= ds
            q_shared = tuple(sorted(q_shared_set_opt or ()))

        use_zq = len(q_shared) >= int(min_shared_quartets)

        # Exact lexicographic rank: smallest program_id gets rank 0 -> largest -lex_rank
        sorted_ids = sorted(it.program_id for it in items)
        if len(set(sorted_ids)) != len(sorted_ids):
            raise ValueError(f"Duplicate program_id entries inside lineage {lin!r}: {sorted_ids}")
        lex_rank = {pid: idx for idx, pid in enumerate(sorted_ids)}

        scored: List[Tuple[Tuple[float, ...], float, CandidateNominationInput]] = []
        for it in items:
            if use_zq:
                if all_have_per_donor_q:
                    u_shared = [
                        float(it.quartet_dt_by_donor[d]) - abs(float(it.quartet_dn_by_donor[d]))
                        for d in q_shared
                    ]
                    z_q_sh = compute_z_q(u_shared)
                else:
                    if it.precomputed_z_q_on_shared is None or math.isnan(float(it.precomputed_z_q_on_shared)):
                        raise ValueError(
                            f"Candidate {it.program_id!r} ({lin}) missing Z_Q(Q_shared) when |Q_shared|={len(q_shared)} >= 5"
                        )
                    z_q_sh = float(it.precomputed_z_q_on_shared)
                if math.isnan(z_q_sh):
                    raise ValueError(
                        f"Candidate {it.program_id!r} ({lin}) produced NaN Z_Q(Q_shared) on |Q_shared|={len(q_shared)}"
                    )
                sort_key: Tuple[float, ...] = (
                    float(z_q_sh),
                    float(it.model_attr_abs_nes),
                    -float(lex_rank[it.program_id]),
                )
            else:
                z_q_sh = float("nan")
                sort_key = (
                    float(it.model_attr_abs_nes),
                    -float(lex_rank[it.program_id]),
                )
            scored.append((sort_key, z_q_sh, it))

        scored.sort(key=lambda tup: tup[0], reverse=True)
        _win_key, win_zq, winner = scored[0]

        top_genes, top_weights, g_conf, g_sens = _validate_candidate_invariants(
            lineage=lin,
            subpop_enum=winner.subpop_enum,
            direction=int(winner.direction),
            top_genes=winner.top_genes,
            top_gene_weights=winner.top_gene_weights,
            hk200_genes=hk200_t,
            hk400_genes=hk400_t,
            expected_top_n=expected_top_n,
        )
        lit_flag, lit_reason = check_known_225857_lit_dir(
            lineage=lin,
            top_genes=top_genes,
            direction=int(winner.direction),
            exposure_ledger=exposure_ledger,
        )
        is_all = is_lineage_all_scope(lin, winner.subpop_enum)
        note = get_subpop_scientific_boundary_note(lin, winner.subpop_enum)
        cand_id = f"CAND_{len(nominated) + 1}"
        cand_sha = _compute_candidate_sha256(
            program_id=winner.program_id,
            lineage=lin,
            subpop_enum=winner.subpop_enum,
            direction=int(winner.direction),
            top_gene_weights=top_weights,
            g_conf_denom=g_conf,
            g_sens_denom=g_sens,
            known_225857_lit_dir=lit_flag,
        )

        nominated.append(
            NominatedCandidate(
                candidate_id=cand_id,
                program_id=winner.program_id,
                lineage=lin,
                subpop_enum=winner.subpop_enum,
                is_lineage_all=is_all,
                delta_prop_identically_zero=is_all,
                direction=int(winner.direction),
                top_genes=top_genes,
                top_gene_weights=top_weights,
                hk200_genes=hk200_t,
                hk400_genes=hk400_t,
                g_conf_denom=g_conf,
                g_sens_denom=g_sens,
                known_225857_lit_dir=bool(lit_flag),
                known_225857_lit_reason=str(lit_reason),
                scientific_boundary_note=note,
                ranking_mode="ZQ_SHARED_PLUS_ABS_NES" if use_zq else "ABS_NES_ONLY_SHARED_LT5",
                n_shared_quartets=len(q_shared),
                shared_quartet_donors=q_shared,
                z_q_on_lineage_shared=float(win_zq),
                z_q_own=float(winner.z_q_own),
                model_attr_nes=float(winner.model_attr_nes),
                model_attr_abs_nes=float(winner.model_attr_abs_nes),
                model_attr_es=float(winner.model_attr_es),
                model_attr_p_value=float(winner.model_attr_p_value),
                model_attr_source=str(winner.model_attr_source),
                min_cross_fold_cosine=float(winner.min_cross_fold_cosine),
                binding_branch=str(winner.binding_branch),
                candidate_sha256=cand_sha,
            )
        )

        lineage_audit[lin] = {
            "n_bound_candidates": len(scored),
            "ranking_mode": "ZQ_SHARED_PLUS_ABS_NES" if use_zq else "ABS_NES_ONLY_SHARED_LT5",
            "n_shared_quartets": len(q_shared),
            "shared_quartet_donors": list(q_shared),
            "nominated_program_id": winner.program_id,
            "nominated_candidate_id": cand_id,
            "nominated_subpop_enum": winner.subpop_enum,
            "ranked_program_ids": [tup[2].program_id for tup in scored],
            "ranked_scores": [
                {
                    "program_id": tup[2].program_id,
                    "subpop_enum": tup[2].subpop_enum,
                    "z_q_on_lineage_shared": _json_safe_float(tup[1]),
                    "model_attr_abs_nes": _json_safe_float(tup[2].model_attr_abs_nes),
                    "lex_rank": int(lex_rank[tup[2].program_id]),
                }
                for tup in scored
            ],
        }

    status = NOMINATION_STATUS_OK if nominated else NOMINATION_STATUS_EMPTY_NO_BOUND
    return NominationResult(
        status=status,
        hk_panel_status=str(hk_panel_status),
        m_cand=len(nominated),
        hk200_genes=hk200_t,
        hk400_genes=hk400_t,
        candidates=tuple(nominated),
        lineage_selection_audit=lineage_audit,
        source_m3_paths=tuple(source_m3_paths),
    )


def nominate_candidates_from_m3(
    repo_root: Path,
    *,
    stage: str = "M5_FREEZE",
    m3_dir: Optional[Path] = None,
    ledger_path: Optional[Path] = None,
    min_shared_quartets: int = SCOPE_MIN_SHARED_QUARTETS,
    expected_top_n: int = 30,
) -> NominationResult:
    """Load M3 artifacts (`hk_reference_panels.json`, `m3_discovered_programs.json`) and nominate `0-3` M5 candidates."""
    root = repo_root.resolve()
    m3_base = (m3_dir or (root / "artifacts" / "m3")).resolve()
    hk_path = m3_base / "hk_reference_panels.json"
    progs_path = m3_base / "m3_discovered_programs.json"
    led_path = (ledger_path or (root / "configs" / "static_exposure_ledger.json")).resolve()

    with guarded_open(hk_path, "rb", stage=stage, repo_root=root, compute_sha256=True) as fh:
        hk_payload = json.loads(fh.read().decode("utf-8"))
    with guarded_open(progs_path, "rb", stage=stage, repo_root=root, compute_sha256=True) as fh:
        progs_payload = json.loads(fh.read().decode("utf-8"))
    exposure_ledger = load_static_exposure_ledger(led_path, stage=stage, repo_root=root)

    if not isinstance(hk_payload, Mapping) or "status" not in hk_payload:
        raise ValueError(
            f"Malformed M3 hk_reference_panels.json at {hk_path}: missing required 'status' field!"
        )
    hk_status = str(hk_payload["status"])
    valid_hk_statuses = {HK_STATUS_OK_400, HK_STATUS_OK_PARTIAL_SENS, HK_STATUS_INSUFFICIENT}
    if hk_status not in valid_hk_statuses:
        raise ValueError(
            f"Malformed M3 hk_reference_panels.json at {hk_path}: unrecognized status={hk_status!r} "
            f"(expected one of {sorted(valid_hk_statuses)})."
        )
    raw_hk200 = hk_payload.get("hk200_genes")
    raw_hk400 = hk_payload.get("hk400_genes")
    if not isinstance(raw_hk200, list) or not isinstance(raw_hk400, list):
        raise ValueError(
            f"Malformed M3 hk_reference_panels.json at {hk_path}: 'hk200_genes' and 'hk400_genes' must be lists!"
        )
    hk200_genes = [str(g) for g in raw_hk200]
    hk400_genes = [str(g) for g in raw_hk400]
    if hk_status != HK_STATUS_INSUFFICIENT and len(set(hk200_genes)) < int(HK_PRIMARY_SIZE):
        raise ValueError(
            f"Malformed M3 hk_reference_panels.json at {hk_path}: status={hk_status!r} requires >= {HK_PRIMARY_SIZE} "
            f"hk200_genes, got {len(set(hk200_genes))}."
        )

    if (
        not isinstance(progs_payload, Mapping)
        or "hk_panel_status" not in progs_payload
        or not isinstance(progs_payload.get("confirmatory_family_closed_due_to_hk"), bool)
        or not isinstance(progs_payload.get("lineage_rankings"), Mapping)
    ):
        raise ValueError(
            f"Malformed M3 m3_discovered_programs.json at {progs_path}: missing required "
            "'hk_panel_status', boolean 'confirmatory_family_closed_due_to_hk', or 'lineage_rankings' mapping!"
        )
    progs_hk_status = str(progs_payload["hk_panel_status"])
    if progs_hk_status != hk_status:
        raise ValueError(
            f"Inconsistent M3 HK status between hk_reference_panels.json ({hk_status!r}) and "
            f"m3_discovered_programs.json ({progs_hk_status!r})!"
        )
    if progs_payload["confirmatory_family_closed_due_to_hk"] is True:
        if hk_status != HK_STATUS_INSUFFICIENT:
            raise ValueError(
                "M3 m3_discovered_programs.json sets confirmatory_family_closed_due_to_hk=True while "
                f"hk_panel_status={hk_status!r} != {HK_STATUS_INSUFFICIENT!r}!"
            )
        hk_status = HK_STATUS_INSUFFICIENT

    lineage_rankings = progs_payload["lineage_rankings"]
    missing_lin_keys = [lin for lin in CANONICAL_LINEAGES if lin not in lineage_rankings]
    if missing_lin_keys:
        raise ValueError(
            f"Malformed M3 m3_discovered_programs.json at {progs_path}: missing canonical lineage_rankings "
            f"entries for {missing_lin_keys}!"
        )
    by_lin: Dict[str, List[CandidateNominationInput]] = {lin: [] for lin in CANONICAL_LINEAGES}

    for lin in CANONICAL_LINEAGES:
        lin_info = lineage_rankings[lin]
        if (
            not isinstance(lin_info, Mapping)
            or not isinstance(lin_info.get("ranked_candidates"), list)
            or not isinstance(lin_info.get("shared_quartet_donors"), list)
        ):
            raise ValueError(
                f"Malformed M3 lineage_rankings[{lin!r}] at {progs_path}: requires 'ranked_candidates' and "
                "'shared_quartet_donors' lists!"
            )
        shared_q = tuple(str(d) for d in lin_info["shared_quartet_donors"])
        for rec in lin_info["ranked_candidates"]:
            rec_lin = str(rec.get("lineage", lin))
            if rec_lin != lin:
                raise ValueError(
                    f"M3 lineage_rankings[{lin!r}] contains mismatched candidate lineage {rec_lin!r} "
                    f"for program {rec.get('program_id')!r}."
                )
            attr_st = str(rec.get("model_attr_status", "OK"))
            if attr_st != "OK":
                raise ValueError(
                    f"M3 candidate {rec.get('program_id')!r} ({lin}) has non-OK model_attr_status={attr_st!r}."
                )
            top_genes = tuple(str(g) for g in rec["top_genes"])
            raw_w = rec["top_gene_weights"]
            top_w = {str(g): float(raw_w[g]) for g in top_genes}
            by_lin[lin].append(
                CandidateNominationInput(
                    program_id=str(rec["program_id"]),
                    lineage=lin,
                    subpop_enum=str(rec["bound_scope"]),
                    direction=int(rec["direction"]),
                    top_genes=top_genes,
                    top_gene_weights=top_w,
                    model_attr_abs_nes=_parse_optional_float(rec.get("model_attr_abs_nes")),
                    quartet_donors=shared_q,
                    precomputed_z_q_on_shared=_parse_optional_float(rec.get("z_q_on_lineage_shared")),
                    precomputed_shared_quartet_donors=shared_q,
                    z_q_own=_parse_optional_float(rec.get("z_q_own")),
                    model_attr_nes=_parse_optional_float(rec.get("model_attr_nes")),
                    model_attr_es=_parse_optional_float(rec.get("model_attr_es")),
                    model_attr_p_value=_parse_optional_float(rec.get("model_attr_p_value")),
                    model_attr_source=str(rec.get("model_attr_source", "")),
                    min_cross_fold_cosine=_parse_optional_float(rec.get("min_cross_fold_cosine")),
                    binding_branch=str(rec.get("binding_branch", "")),
                )
            )

    rel_sources = []
    for p in (hk_path, progs_path, led_path):
        try:
            rel_sources.append(p.relative_to(root).as_posix())
        except ValueError:
            rel_sources.append(p.as_posix())

    return nominate_candidates_from_records(
        candidates_by_lineage=by_lin,
        hk_panel_status=hk_status,
        hk200_genes=hk200_genes,
        hk400_genes=hk400_genes,
        exposure_ledger=exposure_ledger,
        min_shared_quartets=min_shared_quartets,
        expected_top_n=expected_top_n,
        source_m3_paths=rel_sources,
    )


def save_nominated_candidates(
    result: NominationResult,
    output_path: Path,
    *,
    stage: str = "M5_FREEZE",
    repo_root: Optional[Path] = None,
) -> Path:
    """Persist `artifacts/m5/nominated_candidates.json` strictly through `guarded_open`."""
    out_p = Path(output_path).resolve()
    validate_path_access(out_p, stage=stage, mode="wb", repo_root=repo_root)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with guarded_open(out_p, "w", stage=stage, repo_root=repo_root, encoding="utf-8") as fh:
        json.dump(result.to_dict(), fh, indent=2, sort_keys=True)
        fh.write("\n")
    return out_p


__all__ = [
    "CandidateNominationInput",
    "NOMINATION_STATUS_EMPTY_HK_INSUFFICIENT",
    "NOMINATION_STATUS_EMPTY_NO_BOUND",
    "NOMINATION_STATUS_OK",
    "NominatedCandidate",
    "NominationResult",
    "compute_z_q",
    "compute_z_q_from_mean_sd",
    "nominate_candidates_from_m3",
    "nominate_candidates_from_records",
    "save_nominated_candidates",
]

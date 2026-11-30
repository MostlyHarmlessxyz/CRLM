"""M5 Deterministic Dev L-R Communication Family Generator (`nominate_lr_family_from_dev()`).

Implements V2.7 Master Specification §3.1 item 1 & Part 05 §2 item 5:
1. Empty-candidate pass-through: if `M_cand == 0`, returns empty frozen family `F_LR = []`
   (legal deliverable; M7 will NEVER fabricate post-hoc axes).
2. Candidate pool construction:
   - Enforces Dev-only cohort purity (`GSE245552`, `GSE164522` ONLY; rejects any external cohort!).
   - Reads frozen `configs/ontologies/omnipath_ligrecextra_human.tsv`, requiring a verified SHA-256
     pin in `configs/allowed_ontologies.json` when `verify_sha256=True`, and filtering
     `is_directed == True` AND `consensus_direction == True`.
   - Parses multi-subunit complexes (`_` separator in OmniPath `COMPLEX:` symbols) and requires
     ALL subunits `L U R <= G_gate`.
   - Constructs ordered `(G_send, G_recv)` pairs where >= 1 side is in nominated candidate scopes
     `{G_j}` and the other side is in `{All_T_NK, All_Myeloid, All_B_Plasma}` or another nominated
     scope `{G_j}`.
   - HARD gate-gene tautology exclusion: excludes any `(G_send, G_recv, L, R)` where
     `(L U R) cap (GateGenes(l_send) U GateGenes(l_recv)) != empty`.
3. Consistent-denominator Dev screening (`G_lr_denom(a) = G_hk200 U L U R`):
   - Reuses canonical `score_lr_axis_strict_denom` (ZERO single-library fallback!) across Dev
     (`GSE245552 + GSE164522`), enforcing ALL 4 Part 05 §2.5 gates:
       (1) Single-cell nonzero detection >= 10% computed strictly on the **axis-eligible library pool**
           (both sender & receiver measurable with `>= 10` cells AND complete `G_lr_denom(a)` measured)
           for EVERY subunit of L in sender and EVERY subunit of R in receiver;
       (2) Complete Dev 4-tissue quartets `|Q_dev(a) cap GSE164522| >= 5`;
       (3) `GSE245552` & `GSE164522` tumor-pair means have the same strictly nonzero sign AND
           pooled non-tie concordance >= 70% (locks `dir_LR = sign(mu_dev)`);
       (4) Dev quartets satisfy `sum D_T^LR > 0` AND `sum |D_N^LR| < 0.50 * sum D_T^LR`.
   - Resolves replicate libraries within `lesion_uid` FIRST before averaging distinct lesions equally
     within `(donor_uid, tissue_type)`.
4. Exact truncation to `<= 30` axes (`1 <= max_axes <= 30`):
   - Computes `Z_Q_LR(a)` on shared `GSE164522` quartets (or own `Q_dev(a)` if shared `< 5`) and
     truncates to top `max_axes` (`<= 30`) by `(Z_Q_LR(a), |mu_dev(a)|, -lex_rank(axis_id))` descending.
- ZERO eager module-level file reads; validates write paths via `validate_path_access` BEFORE `mkdir()`.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import io
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp

from crlm_v2.biology.program_discovery_nmf import (
    DEV_MAX_BG_RATIO,
    DEV_MIN_164_QUARTETS,
    DEV_MIN_NONTIE_CONCORDANCE,
    SCOPE_MIN_SHARED_QUARTETS,
    TIE_TOL,
    compute_z_q,
)
from crlm_v2.biology.reference_panel_hk import (
    LR_MIN_CELLS_PER_SIDE,
    LR_SCORE_OK,
    score_lr_axis_strict_denom,
)
from crlm_v2.biology.subpop_spec import (
    BagSubpopEvaluation,
    CANONICAL_LINEAGES,
    CANONICAL_SUBPOP_ENUMS,
    LINEAGE_ALL_ENUM,
    SUBPOP_MEASURABLE,
    get_gate_exclusion_genes,
)
from crlm_v2.encoders.fold_pca import BagExpressionInput
from crlm_v2.freeze.candidate_nominator import NominatedCandidate
from crlm_v2.infra.firewall import EXTERNAL_COHORT_IDS, guarded_open, validate_path_access


ALLOWED_DEV_COHORTS: FrozenSet[str] = frozenset({"GSE245552", "GSE164522"})
MAX_FROZEN_LR_AXES: int = 30
LR_MIN_SC_DETECTION_RATE: float = 0.10

LR_STATUS_OK = "FROZEN_LR_FAMILY"
LR_STATUS_EMPTY_NO_CANDIDATES = "EMPTY_PASSTHROUGH_NO_CANDIDATES"
LR_STATUS_EMPTY_NO_PASSING_AXES = "EMPTY_NO_AXES_PASSED_DEV_GATES"
LR_VALID_BAG_STATUSES: FrozenSet[str] = frozenset({"ELIGIBLE", "ABSTAIN_LOW_CELL_COUNT"})


def is_lr_measurement_valid_bag(
    bag: BagExpressionInput,
    *,
    min_cells: int = LR_MIN_CELLS_PER_SIDE,
) -> bool:
    """Return True iff `bag` passed M2 measurement/purity gates with `>= min_cells` (`10`) cells.

    Part 05 §2.5 / §3.1 specifies `>= 10` cells per endpoint subpopulation for L-R scoring rather
    than the 50-cell classifier floor (`ABSTAIN_LOW_CELL_COUNT` bags with `10..49` pure cells remain
    measurement-valid for L-R endpoint checks, while `ABSTAIN_GATE_UNMEASURABLE` and
    `ABSTAIN_GATE_AXIS_LOW_COV` bags remain strictly excluded).
    """
    return bool(
        int(bag.n_cells) >= int(min_cells)
        and str(bag.bag_status) in LR_VALID_BAG_STATUSES
    )


_SUBPOP_TO_LINEAGE: Dict[str, str] = {
    sp_enum: lin
    for lin, enums in CANONICAL_SUBPOP_ENUMS.items()
    for sp_enum in enums
}


def resolve_lineage_for_subpop(subpop_enum: str) -> str:
    """Map canonical SubpopulationSpec enum -> canonical lineage (`T_NK` | `Myeloid` | `B_Plasma`)."""
    if subpop_enum not in _SUBPOP_TO_LINEAGE:
        raise ValueError(f"Unknown canonical subpop_enum: {subpop_enum!r}")
    return _SUBPOP_TO_LINEAGE[subpop_enum]


def _json_safe_float(val: float) -> Optional[float | str]:
    f = float(val)
    if math.isnan(f):
        return None
    if math.isinf(f):
        return "+inf" if f > 0 else "-inf"
    return f


def _parse_bool_str(val: Any) -> bool:
    return str(val).strip().lower() in {"true", "1", "t", "yes"}


def _parse_complex_genesymbol(raw_symbol: str, raw_uniprot: str = "") -> Tuple[str, ...]:
    """Parse OmniPath genesymbol field (splitting `_`-delimited COMPLEX subunits cleanly)."""
    sym = str(raw_symbol).strip()
    if not sym:
        return ()
    if "_" in sym and (str(raw_uniprot).startswith("COMPLEX:") or "_" in sym):
        parts = [p.strip() for p in sym.split("_") if p.strip()]
        return tuple(dict.fromkeys(parts))
    return (sym,)


@dataclass(frozen=True)
class OmniPathInteraction:
    """Single consensus-directed OmniPath ligand-receptor interaction (complex-aware)."""

    ligand_genes: Tuple[str, ...]
    receptor_genes: Tuple[str, ...]
    source_id: str = ""
    target_id: str = ""
    curation_effort: int = 0

    @property
    def all_genes(self) -> FrozenSet[str]:
        return frozenset(self.ligand_genes) | frozenset(self.receptor_genes)


@dataclass(frozen=True)
class FrozenLRAxis:
    """Frozen M5 communication axis `a = (G_send, G_recv, L, R)` locked for M6/M7 evaluation."""

    axis_id: str
    sender_lineage: str
    sender_subpop: str
    receiver_lineage: str
    receiver_subpop: str
    ligand_genes: Tuple[str, ...]
    receptor_genes: Tuple[str, ...]
    g_lr_denom: Tuple[str, ...]  # exact G_hk200 U L U R
    direction: int  # +1 | -1 locked from Dev
    external_primary_test: str  # ONE_SIDED_EXACT_SIGN_FLIP_DIR_POS1 | ..._DIR_NEG1
    dev_paired_mean_raw: float
    mean_245_raw: float
    mean_164_raw: float
    n_pairs_245: int
    n_pairs_164: int
    n_pairs_total: int
    n_nontie_pairs: int
    nontie_concordance: float
    n_quartet_total: int
    n_quartet_164: int
    sum_dt_q: float
    sum_abs_dn_q: float
    bg_ratio_q: float
    z_q_lr_ranking: float
    z_q_lr_own: float
    min_ligand_sc_det_rate: float
    min_receptor_sc_det_rate: float
    rank_in_family: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "axis_id": self.axis_id,
            "rank_in_family": int(self.rank_in_family),
            "sender_lineage": self.sender_lineage,
            "sender_subpop": self.sender_subpop,
            "receiver_lineage": self.receiver_lineage,
            "receiver_subpop": self.receiver_subpop,
            "ligand_genes": list(self.ligand_genes),
            "receptor_genes": list(self.receptor_genes),
            "n_g_lr_denom": len(self.g_lr_denom),
            "g_lr_denom": list(self.g_lr_denom),
            "direction": int(self.direction),
            "external_primary_test": self.external_primary_test,
            "companion_two_sided_p_required": True,
            "dev_paired_mean_raw": _json_safe_float(self.dev_paired_mean_raw),
            "mean_245_raw": _json_safe_float(self.mean_245_raw),
            "mean_164_raw": _json_safe_float(self.mean_164_raw),
            "n_pairs_245": int(self.n_pairs_245),
            "n_pairs_164": int(self.n_pairs_164),
            "n_pairs_total": int(self.n_pairs_total),
            "n_nontie_pairs": int(self.n_nontie_pairs),
            "nontie_concordance": _json_safe_float(self.nontie_concordance),
            "n_quartet_total": int(self.n_quartet_total),
            "n_quartet_164": int(self.n_quartet_164),
            "sum_dt_q": _json_safe_float(self.sum_dt_q),
            "sum_abs_dn_q": _json_safe_float(self.sum_abs_dn_q),
            "bg_ratio_q": _json_safe_float(self.bg_ratio_q),
            "z_q_lr_ranking": _json_safe_float(self.z_q_lr_ranking),
            "z_q_lr_own": _json_safe_float(self.z_q_lr_own),
            "min_ligand_sc_det_rate": _json_safe_float(self.min_ligand_sc_det_rate),
            "min_receptor_sc_det_rate": _json_safe_float(self.min_receptor_sc_det_rate),
        }


@dataclass(frozen=True)
class LRFamilyNominationResult:
    """Complete frozen M5 L-R communication family deliverable (`0 <= len(axes) <= 30`)."""

    status: str
    m_cand_input: int
    n_omnipath_consensus_in_g_gate: int
    n_ordered_subpop_pairs: int
    n_candidate_axes_before_gate_excl: int
    n_excluded_gate_gene_tautology: int
    n_candidate_axes_after_gate_excl: int
    n_passed_det10_gate: int
    n_passed_all_dev_gates: int
    truncated_to_max_30: bool
    ranking_quartet_mode: str
    shared_164_quartet_donors: Tuple[str, ...]
    axes: Tuple[FrozenLRAxis, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": "2.7.0",
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "status": self.status,
            "m_cand_input": int(self.m_cand_input),
            "max_frozen_axes": MAX_FROZEN_LR_AXES,
            "n_frozen_axes": len(self.axes),
            "n_omnipath_consensus_in_g_gate": int(self.n_omnipath_consensus_in_g_gate),
            "n_ordered_subpop_pairs": int(self.n_ordered_subpop_pairs),
            "n_candidate_axes_before_gate_excl": int(self.n_candidate_axes_before_gate_excl),
            "n_excluded_gate_gene_tautology": int(self.n_excluded_gate_gene_tautology),
            "n_candidate_axes_after_gate_excl": int(self.n_candidate_axes_after_gate_excl),
            "n_passed_det10_gate": int(self.n_passed_det10_gate),
            "n_passed_all_dev_gates": int(self.n_passed_all_dev_gates),
            "truncated_to_max_30": bool(self.truncated_to_max_30),
            "ranking_quartet_mode": self.ranking_quartet_mode,
            "shared_164_quartet_donors": list(self.shared_164_quartet_donors),
            "axes": [ax.to_dict() for ax in self.axes],
        }


def load_frozen_omnipath_interactions(
    repo_root: Path,
    *,
    gate_axis_genes: Sequence[str],
    stage: str = "M5_FREEZE",
    omnipath_tsv_path: Optional[Path] = None,
    allowed_ontologies_path: Optional[Path] = None,
    verify_sha256: bool = True,
) -> List[OmniPathInteraction]:
    """Load consensus-directed human OmniPath L-R pairs strictly within `G_gate` via `guarded_open`."""
    root = repo_root.resolve()
    ont_json = (allowed_ontologies_path or (root / "configs" / "allowed_ontologies.json")).resolve()
    tsv_path = (
        omnipath_tsv_path or (root / "configs" / "ontologies" / "omnipath_ligrecextra_human.tsv")
    ).resolve()

    expected_sha: Optional[str] = None
    if verify_sha256:
        if not ont_json.is_file():
            raise FileNotFoundError(
                f"verify_sha256=True requires allowed_ontologies.json at {ont_json}, but file is missing!"
            )
        with guarded_open(ont_json, "rb", stage=stage, repo_root=root, compute_sha256=True) as fh:
            ont_cfg = json.loads(fh.read().decode("utf-8"))
        omni_meta = ont_cfg.get("ontologies", {}).get("omnipath_ligrecextra_human", {})
        expected_sha = str(omni_meta.get("sha256", "")).strip()
        if len(expected_sha) != 64:
            raise ValueError(
                f"verify_sha256=True requires a 64-hex SHA-256 pin for 'omnipath_ligrecextra_human' in {ont_json}!"
            )

    with guarded_open(tsv_path, "rb", stage=stage, repo_root=root, compute_sha256=True) as fh:
        raw_bytes = fh.read()

    if verify_sha256:
        assert expected_sha is not None
        actual_sha = hashlib.sha256(raw_bytes).hexdigest()
        if actual_sha != expected_sha:
            raise ValueError(
                f"OmniPath TSV SHA-256 drift at {tsv_path}: expected={expected_sha}, actual={actual_sha}"
            )

    gate_set = frozenset(str(g) for g in gate_axis_genes)
    reader = csv.DictReader(io.StringIO(raw_bytes.decode("utf-8")), delimiter="\t")

    dedup: Dict[Tuple[Tuple[str, ...], Tuple[str, ...]], OmniPathInteraction] = {}
    for row in reader:
        if not (_parse_bool_str(row.get("is_directed")) and _parse_bool_str(row.get("consensus_direction"))):
            continue
        lig = _parse_complex_genesymbol(row.get("source_genesymbol", ""), row.get("source", ""))
        rec = _parse_complex_genesymbol(row.get("target_genesymbol", ""), row.get("target", ""))
        if not lig or not rec:
            continue
        if not (set(lig).issubset(gate_set) and set(rec).issubset(gate_set)):
            continue
        effort_raw = row.get("curation_effort", "0")
        effort = int(float(effort_raw)) if str(effort_raw).strip() else 0
        key = (lig, rec)
        prev = dedup.get(key)
        if prev is None or effort > prev.curation_effort:
            dedup[key] = OmniPathInteraction(
                ligand_genes=lig,
                receptor_genes=rec,
                source_id=str(row.get("source", "")),
                target_id=str(row.get("target", "")),
                curation_effort=effort,
            )

    return [dedup[k] for k in sorted(dedup.keys())]


def build_ordered_subpop_pairs(
    nominated_scopes: Sequence[str],
) -> List[Tuple[str, str]]:
    """Construct deterministic ordered `(G_send, G_recv)` pairs per Part 05 §2 item 5."""
    nom_unique = sorted(set(str(s) for s in nominated_scopes))
    if not nom_unique:
        return []
    for s in nom_unique:
        resolve_lineage_for_subpop(s)
    partner_pool = sorted(set(LINEAGE_ALL_ENUM.values()) | set(nom_unique))
    pairs: set[Tuple[str, str]] = set()
    for g_nom in nom_unique:
        for g_other in partner_pool:
            pairs.add((g_nom, g_other))
            pairs.add((g_other, g_nom))
    return sorted(pairs)


def _precompute_per_library_subpop_nonzero_counts(
    *,
    subpop_enums: Sequence[str],
    dev_bags_by_library: Mapping[str, Mapping[str, BagExpressionInput]],
    subpop_evals_by_bag_key: Mapping[str, BagSubpopEvaluation],
    candidate_genes: FrozenSet[str],
    min_cells_per_side: int = LR_MIN_CELLS_PER_SIDE,
) -> Dict[Tuple[str, str], Tuple[int, FrozenSet[str], Dict[str, int]]]:
    """Precompute `(n_subpop_cells, measured_present_genes, nz_counts_by_gene)` per `(library_uid, subpop_enum)`.

    Used to evaluate Gate 1 (`>= 10%` single-cell nonzero detection) strictly on the **axis-eligible
    library pool** where BOTH endpoints are measurable with `>= min_cells_per_side` AND the complete
    `G_lr_denom(a) = hk200 U L U R` is measured in that library.
    """
    out: Dict[Tuple[str, str], Tuple[int, FrozenSet[str], Dict[str, int]]] = {}
    cand_set = set(candidate_genes)

    for sp_enum in sorted(set(subpop_enums)):
        lin = resolve_lineage_for_subpop(sp_enum)
        for lib_uid in sorted(dev_bags_by_library.keys()):
            bag = dev_bags_by_library[lib_uid].get(lin)
            if bag is None or not is_lr_measurement_valid_bag(bag, min_cells=min_cells_per_side):
                continue
            ev = subpop_evals_by_bag_key.get(bag.bag_key)
            if ev is None or ev.gate_result.subpop_status.get(sp_enum) != SUBPOP_MEASURABLE:
                continue
            idx = ev.get_subpop_indices(sp_enum)
            n_c = int(idx.size)
            if n_c < int(min_cells_per_side):
                continue

            lib_genes = [str(g) for g in bag.genes]
            lib_gene_set = set(lib_genes)
            meas_present = frozenset(g for g in bag.measured_genes if g in lib_gene_set)

            present_pairs = [(i, g) for i, g in enumerate(lib_genes) if (g in cand_set and g in meas_present)]
            nz_map: Dict[str, int] = {}
            if present_pairs:
                col_indices = np.asarray([p[0] for p in present_pairs], dtype=np.int64)
                col_names = [p[1] for p in present_pairs]
                if sp.issparse(bag.matrix):
                    sub = bag.matrix[idx, :][:, col_indices].tocsc()
                    if sub.nnz > 0 and np.any(sub.data <= 0):
                        pos_per_col = np.asarray((sub > 0).sum(axis=0)).ravel()
                    else:
                        pos_per_col = np.diff(sub.indptr)
                else:
                    sub_arr = np.asarray(bag.matrix)[np.ix_(idx, col_indices)]
                    pos_per_col = np.sum(sub_arr > 0, axis=0).ravel()
                for g, cnt in zip(col_names, pos_per_col):
                    ic = int(cnt)
                    if ic > 0:
                        nz_map[g] = ic

            out[(lib_uid, sp_enum)] = (n_c, meas_present, nz_map)

    return out


def _canonical_axis_id(
    sender_subpop: str,
    receiver_subpop: str,
    ligand_genes: Sequence[str],
    receptor_genes: Sequence[str],
) -> str:
    return f"{sender_subpop}__{receiver_subpop}__{'+'.join(ligand_genes)}__{'+'.join(receptor_genes)}"


def score_library_lr_axis_pair(
    *,
    sender_bag: BagExpressionInput,
    receiver_bag: BagExpressionInput,
    sender_eval: BagSubpopEvaluation,
    receiver_eval: BagSubpopEvaluation,
    sender_subpop: str,
    receiver_subpop: str,
    ligand_genes: Sequence[str],
    receptor_genes: Sequence[str],
    hk200_genes: Sequence[str],
    axis_id: str,
    min_cells_per_side: int = LR_MIN_CELLS_PER_SIDE,
) -> float:
    """Evaluate strict-denom L-R score using canonical `score_lr_axis_strict_denom` (ZERO fallback!)."""
    s_status = sender_eval.gate_result.subpop_status.get(sender_subpop, "SUBPOP_UNMEASURABLE")
    r_status = receiver_eval.gate_result.subpop_status.get(receiver_subpop, "SUBPOP_UNMEASURABLE")
    s_idx = sender_eval.get_subpop_indices(sender_subpop)
    r_idx = receiver_eval.get_subpop_indices(receiver_subpop)

    if sender_bag is receiver_bag:
        res = score_lr_axis_strict_denom(
            matrix=sender_bag.matrix,
            genes=sender_bag.genes.tolist(),
            measured_genes=sender_bag.measured_genes,
            value_scale=sender_bag.value_scale,
            sender_cell_indices=s_idx,
            receiver_cell_indices=r_idx,
            ligand_genes=ligand_genes,
            receptor_genes=receptor_genes,
            hk_reference_genes=hk200_genes,
            sender_subpop_status=s_status,
            receiver_subpop_status=r_status,
            library_uid=sender_bag.library_uid,
            axis_id=axis_id,
            sender_subpop=sender_subpop,
            receiver_subpop=receiver_subpop,
            min_cells_per_side=min_cells_per_side,
        )
        return float(res.score) if res.status == LR_SCORE_OK else float("nan")

    s_genes = sender_bag.genes.tolist()
    r_genes = receiver_bag.genes.tolist()
    if s_genes == r_genes:
        if int(s_idx.size) == 0 or int(r_idx.size) == 0:
            return float("nan")
        s_mat = sender_bag.matrix[s_idx, :].tocsr()
        r_mat = receiver_bag.matrix[r_idx, :].tocsr()
        combined = sp.vstack([s_mat, r_mat], format="csr")
        n_s = int(s_mat.shape[0])
        n_r = int(r_mat.shape[0])
        common_measured = sender_bag.measured_genes & receiver_bag.measured_genes
        res = score_lr_axis_strict_denom(
            matrix=combined,
            genes=s_genes,
            measured_genes=common_measured,
            value_scale=sender_bag.value_scale,
            sender_cell_indices=np.arange(0, n_s, dtype=np.int64),
            receiver_cell_indices=np.arange(n_s, n_s + n_r, dtype=np.int64),
            ligand_genes=ligand_genes,
            receptor_genes=receptor_genes,
            hk_reference_genes=hk200_genes,
            sender_subpop_status=s_status,
            receiver_subpop_status=r_status,
            library_uid=sender_bag.library_uid,
            axis_id=axis_id,
            sender_subpop=sender_subpop,
            receiver_subpop=receiver_subpop,
            min_cells_per_side=min_cells_per_side,
        )
        return float(res.score) if res.status == LR_SCORE_OK else float("nan")

    common_genes = sorted(set(s_genes) & set(r_genes))
    if not common_genes or int(s_idx.size) == 0 or int(r_idx.size) == 0:
        return float("nan")
    s_g2i = {g: i for i, g in enumerate(s_genes)}
    r_g2i = {g: i for i, g in enumerate(r_genes)}
    s_sub = sender_bag.matrix[s_idx, :][:, [s_g2i[g] for g in common_genes]].tocsr()
    r_sub = receiver_bag.matrix[r_idx, :][:, [r_g2i[g] for g in common_genes]].tocsr()
    combined = sp.vstack([s_sub, r_sub], format="csr")
    n_s = int(s_sub.shape[0])
    n_r = int(r_sub.shape[0])
    res = score_lr_axis_strict_denom(
        matrix=combined,
        genes=common_genes,
        measured_genes=sender_bag.measured_genes & receiver_bag.measured_genes,
        value_scale=sender_bag.value_scale,
        sender_cell_indices=np.arange(0, n_s, dtype=np.int64),
        receiver_cell_indices=np.arange(n_s, n_s + n_r, dtype=np.int64),
        ligand_genes=ligand_genes,
        receptor_genes=receptor_genes,
        hk_reference_genes=hk200_genes,
        sender_subpop_status=s_status,
        receiver_subpop_status=r_status,
        library_uid=sender_bag.library_uid,
        axis_id=axis_id,
        sender_subpop=sender_subpop,
        receiver_subpop=receiver_subpop,
        min_cells_per_side=min_cells_per_side,
    )
    return float(res.score) if res.status == LR_SCORE_OK else float("nan")


def nominate_lr_family_from_dev(
    *,
    nominated_candidates: Sequence[NominatedCandidate | str],
    dev_bags: Sequence[BagExpressionInput],
    subpop_evals_by_bag_key: Mapping[str, BagSubpopEvaluation],
    hk200_genes: Sequence[str],
    gate_axis_genes: Sequence[str],
    omnipath_interactions: Optional[Sequence[OmniPathInteraction]] = None,
    repo_root: Optional[Path] = None,
    stage: str = "M5_FREEZE",
    subpop_cfg: Optional[Mapping[str, Any]] = None,
    min_sc_det_rate: float = LR_MIN_SC_DETECTION_RATE,
    min_164_quartets: int = DEV_MIN_164_QUARTETS,
    min_nontie_concordance: float = DEV_MIN_NONTIE_CONCORDANCE,
    max_bg_ratio: float = DEV_MAX_BG_RATIO,
    max_axes: int = MAX_FROZEN_LR_AXES,
    min_cells_per_side: int = LR_MIN_CELLS_PER_SIDE,
) -> LRFamilyNominationResult:
    """Deterministic M5 Dev L-R family nomination (`<= 30` frozen axes, strict `G_lr_denom = hk200 U L U R`)."""
    if int(max_axes) < 1 or int(max_axes) > MAX_FROZEN_LR_AXES:
        raise ValueError(f"max_axes must lie in [1, {MAX_FROZEN_LR_AXES}], got {max_axes!r}")

    # Enforce strict Dev-only cohort purity on ALL input bags (even when M_cand == 0)!
    for bag in dev_bags:
        if bag.cohort_id in EXTERNAL_COHORT_IDS or bag.cohort_id not in ALLOWED_DEV_COHORTS:
            raise ValueError(
                f"ANTI-LEAKAGE BLOCK: non-Dev cohort {bag.cohort_id!r} passed to nominate_lr_family_from_dev!"
            )

    m_cand = len(nominated_candidates)
    if m_cand == 0:
        return LRFamilyNominationResult(
            status=LR_STATUS_EMPTY_NO_CANDIDATES,
            m_cand_input=0,
            n_omnipath_consensus_in_g_gate=0,
            n_ordered_subpop_pairs=0,
            n_candidate_axes_before_gate_excl=0,
            n_excluded_gate_gene_tautology=0,
            n_candidate_axes_after_gate_excl=0,
            n_passed_det10_gate=0,
            n_passed_all_dev_gates=0,
            truncated_to_max_30=False,
            ranking_quartet_mode="EMPTY_NO_CANDIDATES",
            shared_164_quartet_donors=(),
            axes=(),
        )

    hk200_t = tuple(dict.fromkeys(str(g) for g in hk200_genes))
    if not hk200_t:
        raise ValueError("hk200_genes must be non-empty when nominating L-R family with M_cand >= 1.")
    hk200_set = frozenset(hk200_t)

    gate_set = frozenset(str(g) for g in gate_axis_genes)
    if omnipath_interactions is None:
        if repo_root is None:
            raise ValueError("Either omnipath_interactions or repo_root must be supplied.")
        interactions = load_frozen_omnipath_interactions(
            repo_root,
            gate_axis_genes=gate_axis_genes,
            stage=stage,
            verify_sha256=True,
        )
    else:
        interactions = [
            it
            for it in omnipath_interactions
            if set(it.ligand_genes).issubset(gate_set) and set(it.receptor_genes).issubset(gate_set)
        ]

    nominated_scopes: List[str] = []
    for item in nominated_candidates:
        if isinstance(item, NominatedCandidate):
            nominated_scopes.append(item.subpop_enum)
        else:
            nominated_scopes.append(str(item))

    ordered_pairs = build_ordered_subpop_pairs(nominated_scopes)

    dev_bags_by_lib: Dict[str, Dict[str, BagExpressionInput]] = {}
    for bag in dev_bags:
        if is_lr_measurement_valid_bag(bag, min_cells=min_cells_per_side) and bag.lineage in CANONICAL_LINEAGES:
            dev_bags_by_lib.setdefault(bag.library_uid, {})[bag.lineage] = bag

    gate_excl_by_lin: Dict[str, FrozenSet[str]] = {
        lin: get_gate_exclusion_genes(lin, subpop_cfg=subpop_cfg) for lin in CANONICAL_LINEAGES
    }

    n_before_excl = len(ordered_pairs) * len(interactions)
    n_excluded_gate = 0
    candidate_specs: List[Tuple[str, str, str, str, OmniPathInteraction]] = []
    relevant_genes: set[str] = set()
    relevant_subpops: set[str] = set()

    for g_send, g_recv in ordered_pairs:
        l_send = resolve_lineage_for_subpop(g_send)
        l_recv = resolve_lineage_for_subpop(g_recv)
        banned_genes = gate_excl_by_lin[l_send] | gate_excl_by_lin[l_recv]
        for inter in interactions:
            if inter.all_genes & banned_genes:
                n_excluded_gate += 1
                continue
            candidate_specs.append((g_send, g_recv, l_send, l_recv, inter))
            relevant_genes.update(inter.ligand_genes)
            relevant_genes.update(inter.receptor_genes)
            relevant_subpops.add(g_send)
            relevant_subpops.add(g_recv)

    lib_subpop_stats = _precompute_per_library_subpop_nonzero_counts(
        subpop_enums=sorted(relevant_subpops),
        dev_bags_by_library=dev_bags_by_lib,
        subpop_evals_by_bag_key=subpop_evals_by_bag_key,
        candidate_genes=frozenset(relevant_genes),
        min_cells_per_side=min_cells_per_side,
    )

    # Pre-index pair-eligible libraries where BOTH endpoints are measurable (>= min_cells_per_side)
    # AND hk200_set is completely measured & present in both bags
    eligible_libs_for_pair: Dict[
        Tuple[str, str],
        List[Tuple[str, BagExpressionInput, BagExpressionInput, BagSubpopEvaluation, BagSubpopEvaluation, FrozenSet[str]]],
    ] = {}
    for g_send, g_recv in ordered_pairs:
        l_send = resolve_lineage_for_subpop(g_send)
        l_recv = resolve_lineage_for_subpop(g_recv)
        lib_list = []
        for lib_uid in sorted(dev_bags_by_lib.keys()):
            st_s = lib_subpop_stats.get((lib_uid, g_send))
            st_r = lib_subpop_stats.get((lib_uid, g_recv))
            if st_s is None or st_r is None:
                continue
            common_meas = st_s[1] & st_r[1]
            if not hk200_set.issubset(common_meas):
                continue
            b_s = dev_bags_by_lib[lib_uid][l_send]
            b_r = dev_bags_by_lib[lib_uid][l_recv]
            ev_s = subpop_evals_by_bag_key[b_s.bag_key]
            ev_r = subpop_evals_by_bag_key[b_r.bag_key]
            lib_list.append((lib_uid, b_s, b_r, ev_s, ev_r, common_meas))
        eligible_libs_for_pair[(g_send, g_recv)] = lib_list

    n_passed_det10 = 0
    passing_records: List[Dict[str, Any]] = []

    for g_send, g_recv, l_send, l_recv, inter in candidate_specs:
        base_pair_libs = eligible_libs_for_pair.get((g_send, g_recv), [])
        if not base_pair_libs:
            continue

        lr_genes = inter.all_genes
        # Axis-eligible library pool: BOTH endpoints >= min_cells_per_side AND complete G_lr_denom measured!
        axis_libs = [entry for entry in base_pair_libs if lr_genes.issubset(entry[5])]
        if not axis_libs:
            continue

        # Gate 1: >= 10% single-cell nonzero detection on the exact axis-eligible measured library pool!
        tot_send_cells = 0
        tot_recv_cells = 0
        lig_nz = {g: 0 for g in inter.ligand_genes}
        rec_nz = {g: 0 for g in inter.receptor_genes}
        for lib_uid, _bs, _br, _evs, _evr, _cm in axis_libs:
            ns_lib, _ms, s_nz = lib_subpop_stats[(lib_uid, g_send)]
            nr_lib, _mr, r_nz = lib_subpop_stats[(lib_uid, g_recv)]
            tot_send_cells += ns_lib
            tot_recv_cells += nr_lib
            for g in inter.ligand_genes:
                lig_nz[g] += s_nz.get(g, 0)
            for g in inter.receptor_genes:
                rec_nz[g] += r_nz.get(g, 0)

        if tot_send_cells <= 0 or tot_recv_cells <= 0:
            continue
        min_lig_det = min(float(lig_nz[g]) / float(tot_send_cells) for g in inter.ligand_genes)
        min_rec_det = min(float(rec_nz[g]) / float(tot_recv_cells) for g in inter.receptor_genes)
        if min_lig_det < float(min_sc_det_rate) - 1e-12 or min_rec_det < float(min_sc_det_rate) - 1e-12:
            continue
        n_passed_det10 += 1

        axis_id = _canonical_axis_id(g_send, g_recv, inter.ligand_genes, inter.receptor_genes)

        # Score each axis-eligible Dev library; resolve replicate libraries within lesion_uid FIRST,
        # then average distinct lesions equally within (donor_uid, tissue_type)!
        by_lesion: Dict[Tuple[str, str, str], List[float]] = {}
        donor_cohort: Dict[str, str] = {}
        for _lib_uid, b_s, b_r, ev_s, ev_r, _cm in axis_libs:
            sc = score_library_lr_axis_pair(
                sender_bag=b_s,
                receiver_bag=b_r,
                sender_eval=ev_s,
                receiver_eval=ev_r,
                sender_subpop=g_send,
                receiver_subpop=g_recv,
                ligand_genes=inter.ligand_genes,
                receptor_genes=inter.receptor_genes,
                hk200_genes=hk200_t,
                axis_id=axis_id,
                min_cells_per_side=min_cells_per_side,
            )
            if math.isfinite(sc):
                by_lesion.setdefault((b_s.donor_uid, b_s.tissue_type, b_s.lesion_uid), []).append(sc)
                donor_cohort[b_s.donor_uid] = b_s.cohort_id

        by_dt: Dict[Tuple[str, str], List[float]] = {}
        for (d_uid, t_type, _les_uid), l_vals in sorted(by_lesion.items()):
            by_dt.setdefault((d_uid, t_type), []).append(float(np.mean(l_vals)))
        dt_mean = {k: float(np.mean(v)) for k, v in by_dt.items()}
        donors = sorted(donor_cohort.keys())

        raw_dt: Dict[str, float] = {}
        raw_dn: Dict[str, float] = {}
        q_donors: List[str] = []
        for d in donors:
            has_pt = (d, "PT") in dt_mean
            has_lm = (d, "LM") in dt_mean
            has_nc = (d, "NC") in dt_mean
            has_nl = (d, "NL") in dt_mean
            if has_pt and has_lm:
                raw_dt[d] = dt_mean[(d, "LM")] - dt_mean[(d, "PT")]
            if has_nc and has_nl:
                raw_dn[d] = dt_mean[(d, "NL")] - dt_mean[(d, "NC")]
            if has_pt and has_lm and has_nc and has_nl:
                q_donors.append(d)

        # Gate 2: |Q_dev(a) cap GSE164522| >= 5
        q_164 = [d for d in q_donors if donor_cohort.get(d) == "GSE164522"]
        if len(q_164) < int(min_164_quartets):
            continue

        # Gate 3: 245 & 164 tumor-pair means strictly nonzero same sign & pooled non-tie concordance >= 70%
        dt_245 = [v for d, v in raw_dt.items() if donor_cohort.get(d) == "GSE245552"]
        dt_164 = [v for d, v in raw_dt.items() if donor_cohort.get(d) == "GSE164522"]
        if not dt_245 or not dt_164:
            continue
        mean_245 = float(np.mean(dt_245))
        mean_164 = float(np.mean(dt_164))
        mean_dev = float(np.mean(list(raw_dt.values())))
        if not (
            math.isfinite(mean_245)
            and math.isfinite(mean_164)
            and math.isfinite(mean_dev)
            and mean_245 != 0.0
            and mean_164 != 0.0
            and mean_dev != 0.0
            and (mean_245 * mean_164 > 0.0)
        ):
            continue

        dir_lr = 1 if mean_dev > 0.0 else -1
        oriented_dt_all = {d: float(dir_lr) * v for d, v in raw_dt.items()}
        nontie_vals = [v for v in oriented_dt_all.values() if abs(v) >= TIE_TOL]
        if not nontie_vals:
            continue
        nontie_conc = float(sum(1 for v in nontie_vals if v > 0.0)) / float(len(nontie_vals))
        if nontie_conc < float(min_nontie_concordance) - 1e-12:
            continue

        # Gate 4: sum_{Q_dev} D_T^LR > 0 and sum_{Q_dev} |D_N^LR| < 0.50 * sum_{Q_dev} D_T^LR
        oriented_q_dt = {d: float(dir_lr) * raw_dt[d] for d in q_donors}
        oriented_q_dn = {d: float(dir_lr) * raw_dn[d] for d in q_donors}
        sum_dt_q = float(sum(oriented_q_dt.values()))
        sum_abs_dn_q = float(sum(abs(v) for v in oriented_q_dn.values()))
        if not (sum_dt_q > 0.0 and sum_abs_dn_q < float(max_bg_ratio) * sum_dt_q):
            continue
        bg_ratio_q = sum_abs_dn_q / sum_dt_q

        u_own = [oriented_q_dt[d] - abs(oriented_q_dn[d]) for d in q_donors]
        z_q_own = compute_z_q(u_own)

        g_lr_denom = tuple(dict.fromkeys([*hk200_t, *inter.ligand_genes, *inter.receptor_genes]))
        passing_records.append(
            {
                "axis_id": axis_id,
                "sender_lineage": l_send,
                "sender_subpop": g_send,
                "receiver_lineage": l_recv,
                "receiver_subpop": g_recv,
                "ligand_genes": inter.ligand_genes,
                "receptor_genes": inter.receptor_genes,
                "g_lr_denom": g_lr_denom,
                "direction": dir_lr,
                "dev_paired_mean_raw": mean_dev,
                "mean_245_raw": mean_245,
                "mean_164_raw": mean_164,
                "n_pairs_245": len(dt_245),
                "n_pairs_164": len(dt_164),
                "n_pairs_total": len(raw_dt),
                "n_nontie_pairs": len(nontie_vals),
                "nontie_concordance": nontie_conc,
                "q_donors": tuple(q_donors),
                "q_164_donors": tuple(q_164),
                "oriented_q_dt": oriented_q_dt,
                "oriented_q_dn": oriented_q_dn,
                "sum_dt_q": sum_dt_q,
                "sum_abs_dn_q": sum_abs_dn_q,
                "bg_ratio_q": bg_ratio_q,
                "z_q_own": z_q_own,
                "min_lig_det": min_lig_det,
                "min_rec_det": min_rec_det,
            }
        )

    if not passing_records:
        return LRFamilyNominationResult(
            status=LR_STATUS_EMPTY_NO_PASSING_AXES,
            m_cand_input=m_cand,
            n_omnipath_consensus_in_g_gate=len(interactions),
            n_ordered_subpop_pairs=len(ordered_pairs),
            n_candidate_axes_before_gate_excl=n_before_excl,
            n_excluded_gate_gene_tautology=n_excluded_gate,
            n_candidate_axes_after_gate_excl=len(candidate_specs),
            n_passed_det10_gate=n_passed_det10,
            n_passed_all_dev_gates=0,
            truncated_to_max_30=False,
            ranking_quartet_mode="NONE",
            shared_164_quartet_donors=(),
            axes=(),
        )

    shared_164_set = set(passing_records[0]["q_164_donors"])
    for rec in passing_records[1:]:
        shared_164_set &= set(rec["q_164_donors"])
    shared_164 = tuple(sorted(shared_164_set))
    use_shared_164 = len(shared_164) >= int(SCOPE_MIN_SHARED_QUARTETS)
    ranking_mode = "SHARED_GSE164522_QUARTETS" if use_shared_164 else "INDIVIDUAL_Q_DEV_FALLBACK"

    sorted_axis_ids = sorted(rec["axis_id"] for rec in passing_records)
    lex_rank_map = {aid: idx for idx, aid in enumerate(sorted_axis_ids)}

    scored: List[Tuple[Tuple[float, float, float], float, Dict[str, Any]]] = []
    for rec in passing_records:
        if use_shared_164:
            u_rank = [rec["oriented_q_dt"][d] - abs(rec["oriented_q_dn"][d]) for d in shared_164]
            z_q_rank = compute_z_q(u_rank)
        else:
            z_q_rank = float(rec["z_q_own"])
        if math.isnan(z_q_rank):
            z_q_rank = 0.0
        sort_key = (
            float(z_q_rank),
            abs(float(rec["dev_paired_mean_raw"])),
            -float(lex_rank_map[rec["axis_id"]]),
        )
        scored.append((sort_key, z_q_rank, rec))

    scored.sort(key=lambda t: t[0], reverse=True)
    truncated = len(scored) > int(max_axes)
    kept = scored[: int(max_axes)]

    frozen_axes: List[FrozenLRAxis] = []
    for rank_i, (_k, z_q_rank, rec) in enumerate(kept, start=1):
        d_lr = int(rec["direction"])
        test_label = (
            "ONE_SIDED_EXACT_SIGN_FLIP_DIR_POS1"
            if d_lr == 1
            else "ONE_SIDED_EXACT_SIGN_FLIP_DIR_NEG1"
        )
        frozen_axes.append(
            FrozenLRAxis(
                axis_id=str(rec["axis_id"]),
                sender_lineage=str(rec["sender_lineage"]),
                sender_subpop=str(rec["sender_subpop"]),
                receiver_lineage=str(rec["receiver_lineage"]),
                receiver_subpop=str(rec["receiver_subpop"]),
                ligand_genes=tuple(rec["ligand_genes"]),
                receptor_genes=tuple(rec["receptor_genes"]),
                g_lr_denom=tuple(rec["g_lr_denom"]),
                direction=d_lr,
                external_primary_test=test_label,
                dev_paired_mean_raw=float(rec["dev_paired_mean_raw"]),
                mean_245_raw=float(rec["mean_245_raw"]),
                mean_164_raw=float(rec["mean_164_raw"]),
                n_pairs_245=int(rec["n_pairs_245"]),
                n_pairs_164=int(rec["n_pairs_164"]),
                n_pairs_total=int(rec["n_pairs_total"]),
                n_nontie_pairs=int(rec["n_nontie_pairs"]),
                nontie_concordance=float(rec["nontie_concordance"]),
                n_quartet_total=len(rec["q_donors"]),
                n_quartet_164=len(rec["q_164_donors"]),
                sum_dt_q=float(rec["sum_dt_q"]),
                sum_abs_dn_q=float(rec["sum_abs_dn_q"]),
                bg_ratio_q=float(rec["bg_ratio_q"]),
                z_q_lr_ranking=float(z_q_rank),
                z_q_lr_own=float(rec["z_q_own"]),
                min_ligand_sc_det_rate=float(rec["min_lig_det"]),
                min_receptor_sc_det_rate=float(rec["min_rec_det"]),
                rank_in_family=rank_i,
            )
        )

    return LRFamilyNominationResult(
        status=LR_STATUS_OK,
        m_cand_input=m_cand,
        n_omnipath_consensus_in_g_gate=len(interactions),
        n_ordered_subpop_pairs=len(ordered_pairs),
        n_candidate_axes_before_gate_excl=n_before_excl,
        n_excluded_gate_gene_tautology=n_excluded_gate,
        n_candidate_axes_after_gate_excl=len(candidate_specs),
        n_passed_det10_gate=n_passed_det10,
        n_passed_all_dev_gates=len(passing_records),
        truncated_to_max_30=truncated,
        ranking_quartet_mode=ranking_mode,
        shared_164_quartet_donors=shared_164,
        axes=tuple(frozen_axes),
    )


def save_frozen_lr_family(
    result: LRFamilyNominationResult,
    output_path: Path,
    *,
    stage: str = "M5_FREEZE",
    repo_root: Optional[Path] = None,
) -> Path:
    """Persist `artifacts/m5/frozen_lr_family.json` strictly through firewall BEFORE `mkdir()`."""
    out_p = Path(output_path).resolve()
    validate_path_access(out_p, stage=stage, mode="wb", repo_root=repo_root)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with guarded_open(out_p, "w", stage=stage, repo_root=repo_root, encoding="utf-8") as fh:
        json.dump(result.to_dict(), fh, indent=2, sort_keys=True)
        fh.write("\n")
    return out_p


__all__ = [
    "ALLOWED_DEV_COHORTS",
    "FrozenLRAxis",
    "LRFamilyNominationResult",
    "LR_MIN_SC_DETECTION_RATE",
    "LR_STATUS_EMPTY_NO_CANDIDATES",
    "LR_STATUS_EMPTY_NO_PASSING_AXES",
    "LR_STATUS_OK",
    "LR_VALID_BAG_STATUSES",
    "MAX_FROZEN_LR_AXES",
    "OmniPathInteraction",
    "build_ordered_subpop_pairs",
    "is_lr_measurement_valid_bag",
    "load_frozen_omnipath_interactions",
    "nominate_lr_family_from_dev",
    "resolve_lineage_for_subpop",
    "save_frozen_lr_family",
    "score_library_lr_axis_pair",
]

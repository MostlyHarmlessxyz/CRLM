"""M3 Three-Valued SubpopulationSpec and canonical enum/priority registry.

Implements V2.7 Master Specification §0.1 & §2.1 and Part 03 §2.1-2.2:
- Single repository-wide canonical subpopulation enum names and frozen static priority ranks:
    T_NK:     [1] All_T_NK, [2] CD8_T, [3] CD4_Conv, [4] Treg_FOXP3, [5] NK_CD3neg
    Myeloid:  [1] All_Myeloid, [2] Macrophage_Core, [3] Monocyte_Core, [4] cDC_Core
    B_Plasma: [1] All_B_Plasma, [2] Plasma_MZB1, [3] B_Cell_MS4A1
- Reuses strong Kleene three-valued logic (`TRUE / FALSE / UNKNOWN`) from
  `crlm_v2.qc.kleene_predicates` so unmeasured negative-exclusion markers NEVER satisfy
  `< 0.25` or `< 0.50` and instead mark the library `SUBPOP_UNMEASURABLE`.
- Enforces mutual-exclusion margin >= 0.20 over competing sibling primary scores when all
  required marker sets R(G) are measurable (else `subpop_ambiguous`).
- Exports exact per-lineage gate-exclusion gene sets (strictly excluded from NMF discovery
  and from `hk200`/`hk400` reference panels) and explicit `All_<Lineage>` interpretation notes.
- ZERO eager module-level file reads (all config loading goes through `guarded_open`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, FrozenSet, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import yaml

from crlm_v2.encoders.fold_pca import BagExpressionInput, normalize_bag_on_gene_axis
from crlm_v2.infra.firewall import guarded_open
from crlm_v2.qc.kleene_predicates import (
    KleeneTruth,
    SUBPOP_AMBIGUOUS,
    SUBPOP_MEASURABLE,
    SUBPOP_UNMEASURABLE,
    SubpopGateResult,
    evaluate_subpop_gates_kleene,
)


CANONICAL_LINEAGES: Tuple[str, ...] = ("T_NK", "Myeloid", "B_Plasma")

CANONICAL_SUBPOP_ENUMS: Mapping[str, Tuple[str, ...]] = {
    "T_NK": ("All_T_NK", "CD8_T", "CD4_Conv", "Treg_FOXP3", "NK_CD3neg"),
    "Myeloid": ("All_Myeloid", "Macrophage_Core", "Monocyte_Core", "cDC_Core"),
    "B_Plasma": ("All_B_Plasma", "Plasma_MZB1", "B_Cell_MS4A1"),
}

LINEAGE_ALL_ENUM: Mapping[str, str] = {
    "T_NK": "All_T_NK",
    "Myeloid": "All_Myeloid",
    "B_Plasma": "All_B_Plasma",
}

FROZEN_SUBPOP_PRIORITY_RANKS: Mapping[str, Mapping[str, int]] = {
    "T_NK": {
        "All_T_NK": 1,
        "CD8_T": 2,
        "CD4_Conv": 3,
        "Treg_FOXP3": 4,
        "NK_CD3neg": 5,
    },
    "Myeloid": {
        "All_Myeloid": 1,
        "Macrophage_Core": 2,
        "Monocyte_Core": 3,
        "cDC_Core": 4,
    },
    "B_Plasma": {
        "All_B_Plasma": 1,
        "Plasma_MZB1": 2,
        "B_Cell_MS4A1": 3,
    },
}

# Exact lineage gate-exclusion gene sets from Part 03 §2.2 & configs/frozen_subpop_gates.yaml
LINEAGE_GATE_EXCLUSION_GENES: Mapping[str, FrozenSet[str]] = {
    "T_NK": frozenset(
        {
            "CD3D",
            "CD3E",
            "CD3G",
            "TRAC",
            "CD2",
            "CD8A",
            "CD8B",
            "CD4",
            "CD40LG",
            "IL7R",
            "FOXP3",
            "IL2RA",
            "CTLA4",
            "KLRD1",
            "KLRF1",
            "NCAM1",
            "GNLY",
            "NKG7",
            "PRF1",
        }
    ),
    "Myeloid": frozenset(
        {
            "LYZ",
            "CSF1R",
            "C1QA",
            "C1QB",
            "C1QC",
            "AIF1",
            "HLA-DRA",
            "CD68",
            "FCER1A",
            "MRC1",
            "MSR1",
            "FCN1",
            "S100A8",
            "S100A9",
            "S100A12",
            "VCAN",
            "CD1C",
            "CLEC10A",
            "CLEC9A",
            "XCR1",
            "LAMP3",
        }
    ),
    "B_Plasma": frozenset(
        {
            "CD79A",
            "CD79B",
            "MS4A1",
            "CD19",
            "BANK1",
            "MZB1",
            "XBP1",
            "SDC1",
            "TNFRSF17",
            "JCHAIN",
        }
    ),
}

# Additional non-target exclusion-compartment gate markers from configs/frozen_lineage_gate.yaml
M2_EXCLUSION_COMPARTMENT_MARKERS: FrozenSet[str] = frozenset(
    {
        "TPSAB1",
        "TPSB2",
        "CPA3",
        "MS4A2",
        "CSF3R",
        "FCGR3B",
        "CXCR2",
        "CMTM2",
        "HLA-DRA",
        "CD74",
        "EPCAM",
        "KRT8",
        "KRT18",
        "KRT19",
        "COL1A1",
        "COL1A2",
        "DCN",
        "PECAM1",
        "VWF",
        "CLDN5",
    }
)

ALL_SUBPOP_GATE_EXCLUSION_GENES: FrozenSet[str] = frozenset().union(
    *LINEAGE_GATE_EXCLUSION_GENES.values()
)
ALL_M2_M3_GATE_GENES: FrozenSet[str] = ALL_SUBPOP_GATE_EXCLUSION_GENES | M2_EXCLUSION_COMPARTMENT_MARKERS

MIN_SUBPOP_CELLS_CONFIRMATORY: int = 20

SUBPOP_AUDIT_COLUMNS: Tuple[Tuple[str, str], ...] = (
    ("cohort_id", "object"),
    ("donor_uid", "object"),
    ("tissue_type", "object"),
    ("lesion_uid", "object"),
    ("library_uid", "object"),
    ("lineage", "object"),
    ("subpop_enum", "object"),
    ("priority_rank", "int64"),
    ("is_lineage_all", "bool"),
    ("gate_axis_cov", "float64"),
    ("n_lineage_cells", "int64"),
    ("subpop_status", "object"),
    ("missing_required_sets", "object"),
    ("n_subpop_cells", "int64"),
    ("n_subpop_ambiguous", "int64"),
    ("subpop_prop", "float64"),
    ("eligible_ge_20", "bool"),
)


@dataclass(frozen=True)
class SubpopulationSpec:
    """Validated frozen subpopulation specification for one canonical lineage."""

    lineage: str
    all_enum: str
    subpop_enums: Tuple[str, ...]
    sibling_subpops: Tuple[str, ...]
    priority_ranks: Mapping[str, int]
    gate_exclusion_genes: FrozenSet[str]
    min_competitive_score: float
    sibling_margin: float
    min_subpop_cells_confirmatory: int
    raw_lineage_config: Mapping[str, Any]


@dataclass
class BagSubpopEvaluation:
    """Three-valued subpopulation gating summary and masks for one pure-lineage bag."""

    bag_key: str
    cohort_id: str
    donor_uid: str
    tissue_type: str
    lesion_uid: str
    library_uid: str
    lineage: str
    n_lineage_cells: int
    gate_axis_cov: float
    gate_result: SubpopGateResult
    subpop_counts: Dict[str, int]
    subpop_proportions: Dict[str, float]
    subpop_eligible_ge_20: Dict[str, bool]
    n_subpop_ambiguous: int

    def get_subpop_indices(self, subpop_enum: str) -> np.ndarray:
        """Return int64 cell row indices within the bag belonging to `subpop_enum`."""
        if subpop_enum not in self.gate_result.subpop_masks:
            raise KeyError(f"Unknown subpop_enum {subpop_enum!r} for lineage {self.lineage!r}")
        if self.gate_result.subpop_status[subpop_enum] != SUBPOP_MEASURABLE:
            return np.zeros(0, dtype=np.int64)
        return np.flatnonzero(self.gate_result.subpop_masks[subpop_enum]).astype(np.int64)


def validate_frozen_subpop_gates_config(cfg: Mapping[str, Any]) -> None:
    """Strictly verify canonical enum names, priority ranks, and exclusion sets in frozen_subpop_gates.yaml."""
    if str(cfg.get("logic_system")) != "kleene_three_valued":
        raise ValueError(f"Expected logic_system='kleene_three_valued', got {cfg.get('logic_system')!r}")
    if cfg.get("unknown_never_satisfies_lt") is not True:
        raise ValueError("frozen_subpop_gates.yaml must set unknown_never_satisfies_lt=true")

    lineages = cfg.get("lineages")
    if not isinstance(lineages, Mapping):
        raise ValueError("frozen_subpop_gates.yaml missing 'lineages' mapping")

    for lin in CANONICAL_LINEAGES:
        if lin not in lineages:
            raise ValueError(f"frozen_subpop_gates.yaml missing canonical lineage {lin!r}")
        lcfg = lineages[lin]
        expected_enums = CANONICAL_SUBPOP_ENUMS[lin]
        subpops = lcfg.get("subpopulations", {})
        if tuple(subpops.keys()) != expected_enums:
            raise ValueError(
                f"Lineage {lin!r} subpopulation enum mismatch: expected {expected_enums}, got {tuple(subpops.keys())}"
            )
        if lcfg.get("all_enum") != LINEAGE_ALL_ENUM[lin]:
            raise ValueError(
                f"Lineage {lin!r} all_enum mismatch: expected {LINEAGE_ALL_ENUM[lin]!r}, got {lcfg.get('all_enum')!r}"
            )
        for sp_enum, exp_rank in FROZEN_SUBPOP_PRIORITY_RANKS[lin].items():
            got_rank = int(subpops[sp_enum]["priority_rank"])
            if got_rank != exp_rank:
                raise ValueError(
                    f"Lineage {lin!r} subpop {sp_enum!r} priority_rank={got_rank} != frozen {exp_rank}"
                )
        got_excl = frozenset(str(g) for g in lcfg.get("gate_exclusion_genes", []))
        if got_excl != LINEAGE_GATE_EXCLUSION_GENES[lin]:
            raise ValueError(
                f"Lineage {lin!r} gate_exclusion_genes mismatch vs Part 03 §2.2 specification: "
                f"missing={sorted(LINEAGE_GATE_EXCLUSION_GENES[lin] - got_excl)}, "
                f"extra={sorted(got_excl - LINEAGE_GATE_EXCLUSION_GENES[lin])}"
            )


def load_frozen_subpop_gates_config(
    path: str | Path = "configs/frozen_subpop_gates.yaml",
    *,
    stage: str = "M3",
    repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Load and validate static `configs/frozen_subpop_gates.yaml` via firewall `guarded_open`."""
    cfg_path = Path(path)
    if not cfg_path.is_absolute() and repo_root is not None:
        cfg_path = repo_root / cfg_path
    with guarded_open(cfg_path, mode="rb", stage=stage, repo_root=repo_root, compute_sha256=True) as fh:
        cfg = yaml.safe_load(fh.read().decode("utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"Malformed frozen_subpop_gates.yaml at {cfg_path}")
    validate_frozen_subpop_gates_config(cfg)
    return cfg


def build_subpop_specs(subpop_cfg: Mapping[str, Any]) -> Dict[str, SubpopulationSpec]:
    """Construct validated `SubpopulationSpec` objects for all three canonical lineages."""
    validate_frozen_subpop_gates_config(subpop_cfg)
    min_cells = int(subpop_cfg.get("min_subpop_cells_confirmatory", MIN_SUBPOP_CELLS_CONFIRMATORY))
    specs: Dict[str, SubpopulationSpec] = {}
    for lin in CANONICAL_LINEAGES:
        lcfg = subpop_cfg["lineages"][lin]
        subpops_cfg = lcfg["subpopulations"]
        ranks = {sp: int(subpops_cfg[sp]["priority_rank"]) for sp in CANONICAL_SUBPOP_ENUMS[lin]}
        specs[lin] = SubpopulationSpec(
            lineage=lin,
            all_enum=str(lcfg["all_enum"]),
            subpop_enums=CANONICAL_SUBPOP_ENUMS[lin],
            sibling_subpops=tuple(str(s) for s in lcfg["sibling_competitive_subpops"]),
            priority_ranks=ranks,
            gate_exclusion_genes=frozenset(str(g) for g in lcfg["gate_exclusion_genes"]),
            min_competitive_score=float(lcfg.get("min_competitive_score", 0.50)),
            sibling_margin=float(lcfg.get("sibling_margin", 0.20)),
            min_subpop_cells_confirmatory=min_cells,
            raw_lineage_config=lcfg,
        )
    return specs


def get_priority_rank(
    lineage: str,
    subpop_enum: str,
    subpop_cfg: Optional[Mapping[str, Any]] = None,
) -> int:
    """Return frozen static priority rank (1..5; smaller = higher priority) for `(lineage, subpop_enum)`."""
    if subpop_cfg is not None:
        return int(subpop_cfg["lineages"][lineage]["subpopulations"][subpop_enum]["priority_rank"])
    if lineage not in FROZEN_SUBPOP_PRIORITY_RANKS or subpop_enum not in FROZEN_SUBPOP_PRIORITY_RANKS[lineage]:
        raise KeyError(f"Unknown (lineage={lineage!r}, subpop_enum={subpop_enum!r})")
    return int(FROZEN_SUBPOP_PRIORITY_RANKS[lineage][subpop_enum])


def is_lineage_all_scope(lineage: str, subpop_enum: str) -> bool:
    """Return True iff `subpop_enum` is the lineage-wide scope (`All_T_NK`, `All_Myeloid`, `All_B_Plasma`)."""
    if lineage not in LINEAGE_ALL_ENUM:
        raise KeyError(f"Unknown canonical lineage: {lineage!r}")
    return subpop_enum == LINEAGE_ALL_ENUM[lineage]


def get_gate_exclusion_genes(
    lineage: str,
    subpop_cfg: Optional[Mapping[str, Any]] = None,
) -> FrozenSet[str]:
    """Return exact gate-exclusion gene set for `lineage` (excluded from NMF discovery)."""
    if subpop_cfg is not None:
        return frozenset(str(g) for g in subpop_cfg["lineages"][lineage]["gate_exclusion_genes"])
    if lineage not in LINEAGE_GATE_EXCLUSION_GENES:
        raise KeyError(f"Unknown canonical lineage: {lineage!r}")
    return LINEAGE_GATE_EXCLUSION_GENES[lineage]


def get_all_gate_exclusion_genes(
    subpop_cfg: Optional[Mapping[str, Any]] = None,
    *,
    include_m2_exclusion_compartments: bool = True,
) -> FrozenSet[str]:
    """Return union of gate-exclusion genes across all lineages (and optionally M2 exclusion classes)."""
    if subpop_cfg is not None:
        union_genes: set[str] = set()
        for lin in CANONICAL_LINEAGES:
            union_genes.update(str(g) for g in subpop_cfg["lineages"][lin]["gate_exclusion_genes"])
        base = frozenset(union_genes)
    else:
        base = ALL_SUBPOP_GATE_EXCLUSION_GENES
    if include_m2_exclusion_compartments:
        return base | M2_EXCLUSION_COMPARTMENT_MARKERS
    return base


def get_subpop_scientific_boundary_note(lineage: str, subpop_enum: str) -> str:
    """Return mandatory scientific interpretation boundary note per Master §0.1 & Part 03 §2.1 item 3."""
    if is_lineage_all_scope(lineage, subpop_enum):
        return (
            f"Primary endpoint is mean program expression change relative to the frozen reference panel "
            f"within predefined gated population '{subpop_enum}'. Because '{subpop_enum}' spans the full "
            f"'{lineage}' lineage (within-lineage Delta_Prop == 0 identically), this mean shift may reflect "
            f"both internal subpopulation composition shifts and within-subpopulation transcriptional state shifts; "
            f"interpret alongside descriptive subpopulation proportion and within-subpopulation state breakdowns."
        )
    return (
        f"Primary endpoint is mean program expression change relative to the frozen reference panel "
        f"within predefined Kleene-gated subpopulation '{subpop_enum}' (secondary endpoint: within-{lineage} "
        f"proportion shift Delta_Prop)."
    )


def evaluate_bag_subpopulations(
    bag: BagExpressionInput,
    gate_axis_genes: Sequence[str],
    subpop_cfg: Mapping[str, Any],
    *,
    min_subpop_cells: int = MIN_SUBPOP_CELLS_CONFIRMATORY,
    scale_factor: float = 10000.0,
) -> BagSubpopEvaluation:
    """Evaluate three-valued frozen M3 subpopulation gates on one pure-lineage bag.

    Computes gate-dedicated `log1p_cp10k` strictly over `G_gate cap {g: m_g(b) = 1}`
    (handling `raw_counts`, `linear_cp10k`, and `log1p_cp10k` via exact `expm1`) and
    delegates Kleene K3 predicate & mutual-exclusion evaluation to
    `crlm_v2.qc.kleene_predicates.evaluate_subpop_gates_kleene`.
    """
    if bag.lineage not in CANONICAL_SUBPOP_ENUMS:
        raise ValueError(f"Unsupported lineage for M3 subpop gating: {bag.lineage!r}")

    unique_gate = list(dict.fromkeys(str(g) for g in gate_axis_genes))
    if not unique_gate:
        raise ValueError("gate_axis_genes must be non-empty")

    x_gate, obs_genes, _axis_pos = normalize_bag_on_gene_axis(
        bag,
        unique_gate,
        scale_factor=scale_factor,
    )
    obs_gene_to_idx = {g: i for i, g in enumerate(obs_genes)}
    obs_measured_set = frozenset(obs_genes)
    gate_axis_cov = float(len(obs_measured_set)) / float(len(unique_gate))

    gate_res = evaluate_subpop_gates_kleene(
        matrix=x_gate,
        gene_to_idx=obs_gene_to_idx,
        measured_genes=obs_measured_set,
        lineage=bag.lineage,
        subpop_gates_cfg=subpop_cfg,
    )

    n_lin = int(bag.n_cells)
    subpop_counts: Dict[str, int] = {}
    subpop_props: Dict[str, float] = {}
    subpop_elig: Dict[str, bool] = {}

    for sp_enum in CANONICAL_SUBPOP_ENUMS[bag.lineage]:
        status = gate_res.subpop_status[sp_enum]
        if status != SUBPOP_MEASURABLE:
            subpop_counts[sp_enum] = 0
            subpop_props[sp_enum] = float("nan")
            subpop_elig[sp_enum] = False
        else:
            cnt = int(np.sum(gate_res.subpop_masks[sp_enum]))
            subpop_counts[sp_enum] = cnt
            if n_lin > 0:
                subpop_props[sp_enum] = 1.0 if is_lineage_all_scope(bag.lineage, sp_enum) else float(cnt) / float(n_lin)
            else:
                subpop_props[sp_enum] = float("nan")
            subpop_elig[sp_enum] = bool(cnt >= int(min_subpop_cells))

    n_ambig = int(np.sum(gate_res.disjoint_labels == SUBPOP_AMBIGUOUS)) if n_lin > 0 else 0

    return BagSubpopEvaluation(
        bag_key=bag.bag_key,
        cohort_id=bag.cohort_id,
        donor_uid=bag.donor_uid,
        tissue_type=bag.tissue_type,
        lesion_uid=bag.lesion_uid,
        library_uid=bag.library_uid,
        lineage=bag.lineage,
        n_lineage_cells=n_lin,
        gate_axis_cov=gate_axis_cov,
        gate_result=gate_res,
        subpop_counts=subpop_counts,
        subpop_proportions=subpop_props,
        subpop_eligible_ge_20=subpop_elig,
        n_subpop_ambiguous=n_ambig,
    )


def build_subpop_library_audit_table(
    evaluations: Sequence[BagSubpopEvaluation],
    *,
    subpop_cfg: Optional[Mapping[str, Any]] = None,
) -> pd.DataFrame:
    """Build strictly typed per-(library, lineage, subpop_enum) M3 subpopulation audit table."""
    if not evaluations:
        return pd.DataFrame(
            {col: pd.Series(dtype=dtype) for col, dtype in SUBPOP_AUDIT_COLUMNS}
        )

    rows: list[dict[str, Any]] = []
    ordered = sorted(
        evaluations,
        key=lambda e: (e.cohort_id, e.donor_uid, e.tissue_type, e.lesion_uid, e.library_uid, e.lineage),
    )
    for ev in ordered:
        for sp_enum in CANONICAL_SUBPOP_ENUMS[ev.lineage]:
            missing = ev.gate_result.missing_required_sets.get(sp_enum, [])
            rows.append(
                {
                    "cohort_id": ev.cohort_id,
                    "donor_uid": ev.donor_uid,
                    "tissue_type": ev.tissue_type,
                    "lesion_uid": ev.lesion_uid,
                    "library_uid": ev.library_uid,
                    "lineage": ev.lineage,
                    "subpop_enum": sp_enum,
                    "priority_rank": get_priority_rank(ev.lineage, sp_enum, subpop_cfg=subpop_cfg),
                    "is_lineage_all": is_lineage_all_scope(ev.lineage, sp_enum),
                    "gate_axis_cov": round(float(ev.gate_axis_cov), 6),
                    "n_lineage_cells": int(ev.n_lineage_cells),
                    "subpop_status": str(ev.gate_result.subpop_status[sp_enum]),
                    "missing_required_sets": ";".join(missing),
                    "n_subpop_cells": int(ev.subpop_counts[sp_enum]),
                    "n_subpop_ambiguous": int(ev.n_subpop_ambiguous),
                    "subpop_prop": float(ev.subpop_proportions[sp_enum]),
                    "eligible_ge_20": bool(ev.subpop_eligible_ge_20[sp_enum]),
                }
            )
    df = pd.DataFrame(rows)
    for col, dtype in SUBPOP_AUDIT_COLUMNS:
        df[col] = df[col].astype(dtype)
    return df


__all__ = [
    "ALL_M2_M3_GATE_GENES",
    "ALL_SUBPOP_GATE_EXCLUSION_GENES",
    "BagSubpopEvaluation",
    "CANONICAL_LINEAGES",
    "CANONICAL_SUBPOP_ENUMS",
    "FROZEN_SUBPOP_PRIORITY_RANKS",
    "KleeneTruth",
    "LINEAGE_ALL_ENUM",
    "LINEAGE_GATE_EXCLUSION_GENES",
    "M2_EXCLUSION_COMPARTMENT_MARKERS",
    "MIN_SUBPOP_CELLS_CONFIRMATORY",
    "SUBPOP_AMBIGUOUS",
    "SUBPOP_AUDIT_COLUMNS",
    "SUBPOP_MEASURABLE",
    "SUBPOP_UNMEASURABLE",
    "SubpopGateResult",
    "SubpopulationSpec",
    "build_subpop_library_audit_table",
    "build_subpop_specs",
    "evaluate_bag_subpopulations",
    "evaluate_subpop_gates_kleene",
    "get_all_gate_exclusion_genes",
    "get_gate_exclusion_genes",
    "get_priority_rank",
    "get_subpop_scientific_boundary_note",
    "is_lineage_all_scope",
    "load_frozen_subpop_gates_config",
    "validate_frozen_subpop_gates_config",
]

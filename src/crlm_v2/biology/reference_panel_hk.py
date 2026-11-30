"""M3 Reference Panel (hk200 / hk400), Confirmatory Program Scorer, and Strict-Denom L-R Scorer.

Implements V2.7 Master Specification §0.2, §2.1, §3.1, Part 03 §4, and Part 06 §2.2:
1. Housekeeping reference panel (`hk200` primary, `hk400` sensitivity):
   - Candidate universe: `G_gate` minus all gate-exclusion genes, union of stable program genes
     `U_r P_r`, ribosomal (`RPS*/RPL*`), mitochondrial (`MT-*`), and heat-shock/stress genes.
   - Requires 100% library-level detection (`m_g(b) == 1` and `sum_{c in b} x_{cg} > 0`) across
     all required Dev libraries (all 39 GSE245552 libraries & all GSE164522 quartet libraries).
   - Steps down mean single-cell detection rate `35% -> 25% -> 15% -> 10%`, stopping at the first
     step with `N_pool >= 400`.
     * At `10%` if `200 <= N_pool < 400`: `hk200 = top 200`, sensitivity = all `N_pool`.
     * At `10%` if `N_pool < 200`: hard stop `REFERENCE_PANEL_INSUFFICIENT_CANDIDATES` (NEVER pad/shrink).
   - Sorts by cross-tissue instability `Instab(g) = delta_{T,g} + delta_{N,g}` ascending (tie-break
     lexicographically by gene name) and emits read-only diagnostic `hk_panel_stability_diagnostic.csv`
     with ZERO subjective "must be close to 0" gate.
2. Canonical Confirmatory Program Scorer on frozen `G_conf_denom^(p) = G_hk200 U P_p`:
   - Requires measurable subpop, `|G_p(i,t,l)| >= 20`, `m_g == 1` for EVERY gene in `G_conf_denom^(p)`,
     and `L_c = sum_{g in G_conf_denom^(p)} c_{cg} > 0`.
   - Applies exact `expm1` subset renormalization to `1e4` then `log1p` on continuous `log1p_cp10k`
     inputs (exact algebraic cancellation of prior cell scaling factors).
   - Missing or unknown-zero denominator gene -> `CONFIRMATORY_SCORE_NE_INCOMPLETE_PANEL` (`NaN`).
3. Canonical Strict-Denom L-R Scorer on frozen `G_lr_denom(a) = G_hk200 U L U R`:
   - Requires `m_g == 1` for EVERY gene in `G_lr_denom(a)` AND `|G_send| >= 10` AND `|G_recv| >= 10`.
   - NEVER falls back to single-library `G_gate` in the primary scorer: any missing denominator gene
     (ligand, receptor, or hk200 reference gene) returns `NaN` with `LR_SCORE_NE_INCOMPLETE_DENOM`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp

from crlm_v2.biology.subpop_spec import (
    ALL_M2_M3_GATE_GENES,
    MIN_SUBPOP_CELLS_CONFIRMATORY,
    SUBPOP_MEASURABLE,
    SUBPOP_UNMEASURABLE,
)
from crlm_v2.qc.library_qc import DEFAULT_STRESS_GENES


# ---------------------------------------------------------------------------
# Status constants & panel parameters
# ---------------------------------------------------------------------------

HK_DETECTION_STEPS: Tuple[float, ...] = (0.35, 0.25, 0.15, 0.10)
HK_PRIMARY_SIZE: int = 200
HK_SENSITIVITY_SIZE: int = 400

HK_STATUS_OK_400 = "OK_HK200_AND_HK400"
HK_STATUS_OK_PARTIAL_SENS = "OK_HK200_PARTIAL_SENSITIVITY"
HK_STATUS_INSUFFICIENT = "REFERENCE_PANEL_INSUFFICIENT_CANDIDATES"
HK_DIAGNOSTIC_ROLE = "READ_ONLY_DIAGNOSTIC_NO_SUBJECTIVE_ZERO_GATE"

CONF_SCORE_OK = "OK"
CONF_SCORE_NE_INCOMPLETE_PANEL = "CONFIRMATORY_SCORE_NE_INCOMPLETE_PANEL"
CONF_SCORE_NE_LOW_SUBPOP = "CONFIRMATORY_SCORE_NE_LOW_SUBPOP"
CONF_SCORE_NE_UNMEASURABLE_SUBPOP = SUBPOP_UNMEASURABLE
CONF_SCORE_NE_ZERO_DENOM = "CONFIRMATORY_SCORE_NE_ZERO_DENOM"

LR_SCORE_OK = "OK"
LR_SCORE_NE_INCOMPLETE_DENOM = "LR_SCORE_NE_INCOMPLETE_DENOM"
LR_SCORE_NE_LOW_SUBPOP = "LR_SCORE_NE_LOW_SUBPOP"
LR_SCORE_NE_UNMEASURABLE_SUBPOP = SUBPOP_UNMEASURABLE
LR_SCORE_NE_ZERO_DENOM = "LR_SCORE_NE_ZERO_DENOM"
LR_MIN_CELLS_PER_SIDE: int = 10

_STRESS_GENE_SET: FrozenSet[str] = frozenset(DEFAULT_STRESS_GENES)

HK_DIAGNOSTIC_COLUMNS: Tuple[Tuple[str, str], ...] = (
    ("row_type", "object"),
    ("gene", "object"),
    ("panel_membership", "object"),
    ("rank_instab", "int64"),
    ("library_detection_rate", "float64"),
    ("mean_sc_detection_rate", "float64"),
    ("delta_T_abs", "float64"),
    ("delta_N_abs", "float64"),
    ("instability_sum", "float64"),
    ("signed_delta_T_mean", "float64"),
    ("signed_delta_N_mean", "float64"),
    ("selected_detection_step", "float64"),
    ("n_pool_at_selected_step", "int64"),
    ("n_quartet_donors", "int64"),
    ("panel_status", "object"),
    ("diagnostic_role", "object"),
)


def is_ribosomal_gene(gene: str) -> bool:
    """Return True for RPS*/RPL* ribosomal genes."""
    g = str(gene)
    return g.startswith("RPS") or g.startswith("RPL")


def is_heat_shock_gene(gene: str) -> bool:
    """Return True strictly for heat-shock protein family genes (`HSP*`, `DNAJ*`) per Part 03 §4.1."""
    g = str(gene)
    return g.startswith("HSP") or g.startswith("DNAJ")


def is_hsp_or_stress_gene(gene: str) -> bool:
    """Return True for heat-shock (`HSP*`, `DNAJ*`) and frozen dissociation stress genes (for confounder audit)."""
    g = str(gene)
    return is_heat_shock_gene(g) or (g in _STRESS_GENE_SET)


def is_excluded_from_hk_panel(
    gene: str,
    *,
    excluded_gate_genes: FrozenSet[str] = ALL_M2_M3_GATE_GENES,
    excluded_program_genes: FrozenSet[str] = frozenset(),
) -> bool:
    """Return True iff `gene` is barred from the hk200/hk400 candidate pool per Part 03 §4.1.

    Excludes ONLY the frozen Part 03 §4.1 sets: gate genes, union of stable program genes,
    `RPS*/RPL*`, `MT-*`, and heat-shock (`HSP*`/`DNAJ*`) genes — NOT non-HSP immediate-early genes (e.g. `FOS`).
    """
    g = str(gene)
    return (
        g.startswith("MT-")
        or is_ribosomal_gene(g)
        or is_heat_shock_gene(g)
        or (g in excluded_gate_genes)
        or (g in excluded_program_genes)
    )


# ---------------------------------------------------------------------------
# Housekeeping reference panel construction (hk200 / hk400)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LibraryExpressionMatrix:
    """Library-level expression input (cells x genes) + static single-library mask."""

    cohort_id: str
    donor_uid: str
    tissue_type: str  # "PT" | "LM" | "NC" | "NL"
    lesion_uid: str
    library_uid: str
    genes: np.ndarray  # (n_genes,) str
    matrix: sp.csr_matrix  # (n_cells, n_genes) raw_counts | linear_cp10k | log1p_cp10k
    value_scale: str
    measured_genes: FrozenSet[str]


@dataclass
class HKPanelResult:
    """Output of M3 hk200 / hk400 step-down construction and read-only stability diagnostic."""

    status: str  # OK_HK200_AND_HK400 | OK_HK200_PARTIAL_SENSITIVITY | REFERENCE_PANEL_INSUFFICIENT_CANDIDATES
    hk200_genes: Tuple[str, ...]
    hk400_genes: Tuple[str, ...]  # Sensitivity panel: top 400 (or N_pool when 200 <= N_pool < 400; empty if < 200)
    selected_step: Optional[float]
    n_pool_at_selected_step: int
    step_pool_sizes: Dict[str, int]
    n_libraries_checked: int
    n_quartet_donors: int
    delta_T_hk200: float
    delta_N_hk200: float
    signed_delta_T_hk200: float
    signed_delta_N_hk200: float
    delta_T_hk400: float
    delta_N_hk400: float
    signed_delta_T_hk400: float
    signed_delta_N_hk400: float
    diagnostic_df: pd.DataFrame
    diagnostic_role: str = HK_DIAGNOSTIC_ROLE

    def to_metadata_dict(self) -> Dict[str, Any]:
        def _f(v: float) -> Optional[float]:
            return None if (math.isnan(v) or math.isinf(v)) else float(v)

        return {
            "status": self.status,
            "diagnostic_role": self.diagnostic_role,
            "selected_detection_step": self.selected_step,
            "n_pool_at_selected_step": int(self.n_pool_at_selected_step),
            "step_pool_sizes": dict(self.step_pool_sizes),
            "n_libraries_checked": int(self.n_libraries_checked),
            "n_quartet_donors": int(self.n_quartet_donors),
            "n_hk200": len(self.hk200_genes),
            "n_hk400_sensitivity": len(self.hk400_genes),
            "delta_T_hk200": _f(self.delta_T_hk200),
            "delta_N_hk200": _f(self.delta_N_hk200),
            "signed_delta_T_hk200": _f(self.signed_delta_T_hk200),
            "signed_delta_N_hk200": _f(self.signed_delta_N_hk200),
            "delta_T_hk400": _f(self.delta_T_hk400),
            "delta_N_hk400": _f(self.delta_N_hk400),
            "signed_delta_T_hk400": _f(self.signed_delta_T_hk400),
            "signed_delta_N_hk400": _f(self.signed_delta_N_hk400),
            "hk200_genes": list(self.hk200_genes),
            "hk400_genes": list(self.hk400_genes),
        }


def _empty_hk_diagnostic_df() -> pd.DataFrame:
    return pd.DataFrame({col: pd.Series(dtype=dtype) for col, dtype in HK_DIAGNOSTIC_COLUMNS})


def select_hk_panels_from_gene_stats(
    gene_stats: pd.DataFrame,
    *,
    excluded_gate_genes: FrozenSet[str] = ALL_M2_M3_GATE_GENES,
    excluded_program_genes: FrozenSet[str] = frozenset(),
    detection_steps: Sequence[float] = HK_DETECTION_STEPS,
    primary_size: int = HK_PRIMARY_SIZE,
    sensitivity_size: int = HK_SENSITIVITY_SIZE,
    n_libraries_checked: int = 0,
    n_quartet_donors: int = 0,
) -> HKPanelResult:
    """Select `hk200` and `hk400`/sensitivity panels from pre-aggregated per-gene statistics.

    Required columns in `gene_stats`:
      `gene`, `library_detection_rate`, `mean_sc_detection_rate`,
      `delta_T_abs`, `delta_N_abs`, `signed_delta_T_mean`, `signed_delta_N_mean`.

    Enforces Part 03 §4 step-down `35% -> 25% -> 15% -> 10%` and hard stop
    `REFERENCE_PANEL_INSUFFICIENT_CANDIDATES` if `< 200` candidates survive at `10%`.
    """
    required_cols = {
        "gene",
        "library_detection_rate",
        "mean_sc_detection_rate",
        "delta_T_abs",
        "delta_N_abs",
    }
    missing_cols = required_cols - set(gene_stats.columns)
    if missing_cols:
        raise ValueError(f"gene_stats missing required columns: {sorted(missing_cols)}")

    df = gene_stats.copy()
    if "signed_delta_T_mean" not in df.columns:
        df["signed_delta_T_mean"] = np.nan
    if "signed_delta_N_mean" not in df.columns:
        df["signed_delta_N_mean"] = np.nan

    # Exclude barred genes and require strict 100% library-level detection
    if len(df) > 0:
        keep_mask = [
            not is_excluded_from_hk_panel(
                str(g),
                excluded_gate_genes=excluded_gate_genes,
                excluded_program_genes=excluded_program_genes,
            )
            for g in df["gene"]
        ]
        df = df.loc[keep_mask].copy()
        df = df[df["library_detection_rate"].astype(np.float64) >= (1.0 - 1e-12)].copy()
        df = df[
            np.isfinite(df["delta_T_abs"].astype(np.float64))
            & np.isfinite(df["delta_N_abs"].astype(np.float64))
        ].copy()

    step_pool_sizes: Dict[str, int] = {}
    selected_step: Optional[float] = None
    selected_pool = df.iloc[0:0].copy()

    for step in detection_steps:
        thr = float(step)
        sub = df[df["mean_sc_detection_rate"].astype(np.float64) >= (thr - 1e-12)].copy()
        step_key = f"ge_{int(round(thr * 100))}pct"
        step_pool_sizes[step_key] = int(len(sub))
        if selected_step is None and len(sub) >= sensitivity_size:
            selected_step = thr
            selected_pool = sub

    # If no step reached >= 400, evaluate final (lowest) step
    if selected_step is None and len(detection_steps) > 0:
        final_thr = float(detection_steps[-1])
        selected_step = final_thr
        selected_pool = df[df["mean_sc_detection_rate"].astype(np.float64) >= (final_thr - 1e-12)].copy()

    n_pool = int(len(selected_pool))

    if n_pool < primary_size:
        summary_row = pd.DataFrame(
            [
                {
                    "row_type": "PANEL_SUMMARY",
                    "gene": "__INSUFFICIENT_CANDIDATES__",
                    "panel_membership": "NONE",
                    "rank_instab": 0,
                    "library_detection_rate": float("nan"),
                    "mean_sc_detection_rate": float("nan"),
                    "delta_T_abs": float("nan"),
                    "delta_N_abs": float("nan"),
                    "instability_sum": float("nan"),
                    "signed_delta_T_mean": float("nan"),
                    "signed_delta_N_mean": float("nan"),
                    "selected_detection_step": float(selected_step) if selected_step is not None else float("nan"),
                    "n_pool_at_selected_step": n_pool,
                    "n_quartet_donors": int(n_quartet_donors),
                    "panel_status": HK_STATUS_INSUFFICIENT,
                    "diagnostic_role": HK_DIAGNOSTIC_ROLE,
                }
            ]
        )
        for col, dtype in HK_DIAGNOSTIC_COLUMNS:
            summary_row[col] = summary_row[col].astype(dtype)
        return HKPanelResult(
            status=HK_STATUS_INSUFFICIENT,
            hk200_genes=(),
            hk400_genes=(),
            selected_step=selected_step,
            n_pool_at_selected_step=n_pool,
            step_pool_sizes=step_pool_sizes,
            n_libraries_checked=int(n_libraries_checked),
            n_quartet_donors=int(n_quartet_donors),
            delta_T_hk200=float("nan"),
            delta_N_hk200=float("nan"),
            signed_delta_T_hk200=float("nan"),
            signed_delta_N_hk200=float("nan"),
            delta_T_hk400=float("nan"),
            delta_N_hk400=float("nan"),
            signed_delta_T_hk400=float("nan"),
            signed_delta_N_hk400=float("nan"),
            diagnostic_df=summary_row,
        )

    selected_pool["delta_T_abs"] = selected_pool["delta_T_abs"].astype(np.float64)
    selected_pool["delta_N_abs"] = selected_pool["delta_N_abs"].astype(np.float64)
    selected_pool["instability_sum"] = selected_pool["delta_T_abs"] + selected_pool["delta_N_abs"]
    selected_pool["gene"] = selected_pool["gene"].astype(str)
    selected_pool = selected_pool.sort_values(
        ["instability_sum", "gene"],
        ascending=[True, True],
        kind="mergesort",
    ).reset_index(drop=True)

    status = HK_STATUS_OK_400 if n_pool >= sensitivity_size else HK_STATUS_OK_PARTIAL_SENS
    n_sens = min(sensitivity_size, n_pool)
    hk200_df = selected_pool.iloc[:primary_size].copy()
    hk400_df = selected_pool.iloc[:n_sens].copy()

    hk200_genes = tuple(hk200_df["gene"].tolist())
    hk400_genes = tuple(hk400_df["gene"].tolist())

    dT_200 = float(hk200_df["delta_T_abs"].mean())
    dN_200 = float(hk200_df["delta_N_abs"].mean())
    sdT_200 = float(hk200_df["signed_delta_T_mean"].mean())
    sdN_200 = float(hk200_df["signed_delta_N_mean"].mean())

    dT_400 = float(hk400_df["delta_T_abs"].mean())
    dN_400 = float(hk400_df["delta_N_abs"].mean())
    sdT_400 = float(hk400_df["signed_delta_T_mean"].mean())
    sdN_400 = float(hk400_df["signed_delta_N_mean"].mean())

    diag_rows: list[dict[str, Any]] = [
        {
            "row_type": "PANEL_SUMMARY",
            "gene": "__HK200_PRIMARY__",
            "panel_membership": "hk200",
            "rank_instab": 0,
            "library_detection_rate": 1.0,
            "mean_sc_detection_rate": float(hk200_df["mean_sc_detection_rate"].mean()),
            "delta_T_abs": dT_200,
            "delta_N_abs": dN_200,
            "instability_sum": dT_200 + dN_200,
            "signed_delta_T_mean": sdT_200,
            "signed_delta_N_mean": sdN_200,
            "selected_detection_step": float(selected_step),
            "n_pool_at_selected_step": n_pool,
            "n_quartet_donors": int(n_quartet_donors),
            "panel_status": status,
            "diagnostic_role": HK_DIAGNOSTIC_ROLE,
        },
        {
            "row_type": "PANEL_SUMMARY",
            "gene": "__HK400_SENSITIVITY__",
            "panel_membership": "hk400_sensitivity",
            "rank_instab": 0,
            "library_detection_rate": 1.0,
            "mean_sc_detection_rate": float(hk400_df["mean_sc_detection_rate"].mean()),
            "delta_T_abs": dT_400,
            "delta_N_abs": dN_400,
            "instability_sum": dT_400 + dN_400,
            "signed_delta_T_mean": sdT_400,
            "signed_delta_N_mean": sdN_400,
            "selected_detection_step": float(selected_step),
            "n_pool_at_selected_step": n_pool,
            "n_quartet_donors": int(n_quartet_donors),
            "panel_status": status,
            "diagnostic_role": HK_DIAGNOSTIC_ROLE,
        },
    ]

    for idx, row in enumerate(hk400_df.itertuples(index=False), start=1):
        diag_rows.append(
            {
                "row_type": "GENE",
                "gene": str(row.gene),
                "panel_membership": "hk200_and_hk400" if idx <= primary_size else "hk400_only",
                "rank_instab": idx,
                "library_detection_rate": float(row.library_detection_rate),
                "mean_sc_detection_rate": float(row.mean_sc_detection_rate),
                "delta_T_abs": float(row.delta_T_abs),
                "delta_N_abs": float(row.delta_N_abs),
                "instability_sum": float(row.instability_sum),
                "signed_delta_T_mean": float(row.signed_delta_T_mean),
                "signed_delta_N_mean": float(row.signed_delta_N_mean),
                "selected_detection_step": float(selected_step),
                "n_pool_at_selected_step": n_pool,
                "n_quartet_donors": int(n_quartet_donors),
                "panel_status": status,
                "diagnostic_role": HK_DIAGNOSTIC_ROLE,
            }
        )

    diag_df = pd.DataFrame(diag_rows)
    for col, dtype in HK_DIAGNOSTIC_COLUMNS:
        diag_df[col] = diag_df[col].astype(dtype)

    return HKPanelResult(
        status=status,
        hk200_genes=hk200_genes,
        hk400_genes=hk400_genes,
        selected_step=selected_step,
        n_pool_at_selected_step=n_pool,
        step_pool_sizes=step_pool_sizes,
        n_libraries_checked=int(n_libraries_checked),
        n_quartet_donors=int(n_quartet_donors),
        delta_T_hk200=dT_200,
        delta_N_hk200=dN_200,
        signed_delta_T_hk200=sdT_200,
        signed_delta_N_hk200=sdN_200,
        delta_T_hk400=dT_400,
        delta_N_hk400=dN_400,
        signed_delta_T_hk400=sdT_400,
        signed_delta_N_hk400=sdN_400,
        diagnostic_df=diag_df,
    )


def _library_gate_log1p_means(
    lib: LibraryExpressionMatrix,
    gate_axis_genes: Sequence[str],
    target_genes: Sequence[str],
    *,
    scale_factor: float = 10000.0,
) -> np.ndarray:
    """Compute per-gene mean `log1p_cp10k` over `G_gate cap {m_g(b)=1}` for `target_genes`."""
    n_cells = int(lib.matrix.shape[0])
    n_tgt = len(target_genes)
    if n_cells == 0 or n_tgt == 0:
        return np.full(n_tgt, np.nan, dtype=np.float64)

    lib_genes = [str(g) for g in lib.genes]
    g2i = {g: i for i, g in enumerate(lib_genes)}
    measured = lib.measured_genes

    gate_cols = [g2i[g] for g in gate_axis_genes if g in measured and g in g2i]
    if not gate_cols:
        return np.full(n_tgt, np.nan, dtype=np.float64)

    sub_gate = lib.matrix[:, gate_cols].astype(np.float64, copy=True).tocsr()
    sub_gate.eliminate_zeros()
    if lib.value_scale == "log1p_cp10k" and sub_gate.nnz > 0:
        np.expm1(sub_gate.data, out=sub_gate.data)
    elif lib.value_scale not in {"raw_counts", "linear_cp10k", "log1p_cp10k"}:
        raise ValueError(f"Unsupported value_scale={lib.value_scale!r} in {lib.library_uid}")

    row_sums = np.asarray(sub_gate.sum(axis=1), dtype=np.float64).ravel()
    inv_scale = np.zeros_like(row_sums)
    pos = row_sums > 0.0
    inv_scale[pos] = float(scale_factor) / row_sums[pos]

    tgt_cols = [g2i[g] for g in target_genes]
    sub_tgt = lib.matrix[:, tgt_cols].astype(np.float64, copy=True).tocsr()
    sub_tgt.eliminate_zeros()
    if lib.value_scale == "log1p_cp10k" and sub_tgt.nnz > 0:
        np.expm1(sub_tgt.data, out=sub_tgt.data)

    if sub_tgt.nnz > 0:
        row_nnz = np.diff(sub_tgt.indptr)
        sub_tgt.data *= np.repeat(inv_scale, row_nnz)
        np.log1p(sub_tgt.data, out=sub_tgt.data)

    col_means = np.asarray(sub_tgt.sum(axis=0), dtype=np.float64).ravel() / float(n_cells)
    return col_means


def build_hk_reference_panels(
    libraries: Sequence[LibraryExpressionMatrix],
    gate_axis_genes: Sequence[str],
    *,
    excluded_gate_genes: FrozenSet[str] = ALL_M2_M3_GATE_GENES,
    excluded_program_genes: FrozenSet[str] = frozenset(),
    expected_library_uids: Optional[Sequence[str]] = None,
    require_full_dev_manifest: bool = False,
    detection_steps: Sequence[float] = HK_DETECTION_STEPS,
    primary_size: int = HK_PRIMARY_SIZE,
    sensitivity_size: int = HK_SENSITIVITY_SIZE,
    scale_factor: float = 10000.0,
) -> HKPanelResult:
    """Construct `hk200` and `hk400`/sensitivity panels directly from Dev library matrices.

    1. Candidate universe = `G_gate` excluding gate genes, union of stable program genes
       `excluded_program_genes`, `RPS/RPL`, `MT-`, and heat-shock (`HSP*/DNAJ*`) genes.
    2. Validates manifest completeness (`expected_library_uids`, and when `require_full_dev_manifest=True`,
       exact 39 GSE245552 + 42 GSE164522 = 81 Dev libraries) and requires 100% library-level
       detection (`m_g(b) == 1` and total expression > 0 across EVERY required library).
    3. Computes mean single-cell detection rate across libraries and steps down
       `35% -> 25% -> 15% -> 10%`.
    4. Computes cross-tissue instability `Instab(g) = delta_{T,g} + delta_{N,g}` across all
       quartet donors (donors possessing all 4 tissues `PT, LM, NC, NL` among `libraries`)
       on `G_gate`-normalized `log1p_cp10k`.
    """
    unique_gate = list(dict.fromkeys(str(g) for g in gate_axis_genes))

    supplied_uids_list = [str(lib.library_uid) for lib in libraries]
    if len(set(supplied_uids_list)) != len(supplied_uids_list):
        raise ValueError("Duplicate library_uid entries passed to build_hk_reference_panels.")
    supplied_uid_set = set(supplied_uids_list)

    if expected_library_uids is not None:
        exp_set = set(str(u) for u in expected_library_uids)
        missing_uids = sorted(exp_set - supplied_uid_set)
        extra_uids = sorted(supplied_uid_set - exp_set)
        if missing_uids or extra_uids:
            raise ValueError(
                f"HK panel library manifest mismatch: missing={missing_uids[:5]} (n={len(missing_uids)}), "
                f"extra={extra_uids[:5]} (n={len(extra_uids)})."
            )

    if require_full_dev_manifest:
        n_245 = sum(1 for lib in libraries if lib.cohort_id == "GSE245552")
        n_164 = sum(1 for lib in libraries if lib.cohort_id == "GSE164522")
        if len(libraries) != 81 or n_245 != 39 or n_164 != 42:
            raise ValueError(
                f"Full Dev HK manifest requires exact 81 libraries (39 GSE245552 + 42 GSE164522), "
                f"got total={len(libraries)} (GSE245552={n_245}, GSE164522={n_164})."
            )

    if not libraries:
        return select_hk_panels_from_gene_stats(
            pd.DataFrame(
                columns=[
                    "gene",
                    "library_detection_rate",
                    "mean_sc_detection_rate",
                    "delta_T_abs",
                    "delta_N_abs",
                    "signed_delta_T_mean",
                    "signed_delta_N_mean",
                ]
            ),
            excluded_gate_genes=excluded_gate_genes,
            excluded_program_genes=excluded_program_genes,
            detection_steps=detection_steps,
            primary_size=primary_size,
            sensitivity_size=sensitivity_size,
            n_libraries_checked=0,
            n_quartet_donors=0,
        )

    # Start with candidate genes inside G_gate after static exclusions
    cand_set = {
        g
        for g in unique_gate
        if not is_excluded_from_hk_panel(
            g,
            excluded_gate_genes=excluded_gate_genes,
            excluded_program_genes=excluded_program_genes,
        )
    }

    # Require static measurement m_g(b) == 1 AND library total > 0 in EVERY library (100% lib detection)
    n_libs = len(libraries)
    sc_det_accum: Dict[str, float] = {}
    surviving = set(cand_set)

    # Pass 1: intersect measured & physically present & library-detected genes and accumulate sc det rates
    for lib in libraries:
        n_cells = int(lib.matrix.shape[0])
        if n_cells == 0:
            surviving.clear()
            break
        lib_genes = [str(g) for g in lib.genes]
        g2i = {g: i for i, g in enumerate(lib_genes)}
        measured = lib.measured_genes

        still_present = [g for g in sorted(surviving) if g in measured and g in g2i]
        if not still_present:
            surviving.clear()
            break

        col_idx = np.asarray([g2i[g] for g in still_present], dtype=np.int64)
        sub = lib.matrix[:, col_idx].tocsc()
        # Count strictly positive entries per column
        nnz_per_col = np.diff(sub.indptr)
        # Guard against explicit stored zeros in sparse data
        if sub.nnz > 0 and np.any(sub.data <= 0):
            pos_counts = np.asarray((sub > 0).sum(axis=0)).ravel()
        else:
            pos_counts = nnz_per_col

        next_surviving: set[str] = set()
        for g, cnt in zip(still_present, pos_counts):
            if int(cnt) > 0:
                next_surviving.add(g)
                sc_det_accum[g] = sc_det_accum.get(g, 0.0) + (float(cnt) / float(n_cells))
        surviving = next_surviving

    surviving_sorted = sorted(surviving)
    if len(surviving_sorted) < int(primary_size):
        step_pool_sizes: Dict[str, int] = {}
        for step in detection_steps:
            thr = float(step)
            step_key = f"ge_{int(round(thr * 100))}pct"
            cnt = sum(1 for g in surviving_sorted if (sc_det_accum[g] / float(n_libs)) >= (thr - 1e-12))
            step_pool_sizes[step_key] = int(cnt)
        final_thr = float(detection_steps[-1]) if detection_steps else float("nan")
        n_pool_final = step_pool_sizes.get(f"ge_{int(round(final_thr * 100))}pct", len(surviving_sorted)) if detection_steps else len(surviving_sorted)
        summary_row = pd.DataFrame(
            [
                {
                    "row_type": "PANEL_SUMMARY",
                    "gene": "__INSUFFICIENT_CANDIDATES__",
                    "panel_membership": "NONE",
                    "rank_instab": 0,
                    "library_detection_rate": float("nan"),
                    "mean_sc_detection_rate": float("nan"),
                    "delta_T_abs": float("nan"),
                    "delta_N_abs": float("nan"),
                    "instability_sum": float("nan"),
                    "signed_delta_T_mean": float("nan"),
                    "signed_delta_N_mean": float("nan"),
                    "selected_detection_step": final_thr,
                    "n_pool_at_selected_step": int(n_pool_final),
                    "n_quartet_donors": 0,
                    "panel_status": HK_STATUS_INSUFFICIENT,
                    "diagnostic_role": HK_DIAGNOSTIC_ROLE,
                }
            ]
        )
        for col, dtype in HK_DIAGNOSTIC_COLUMNS:
            summary_row[col] = summary_row[col].astype(dtype)
        return HKPanelResult(
            status=HK_STATUS_INSUFFICIENT,
            hk200_genes=(),
            hk400_genes=(),
            selected_step=final_thr if detection_steps else None,
            n_pool_at_selected_step=int(n_pool_final),
            step_pool_sizes=step_pool_sizes,
            n_libraries_checked=n_libs,
            n_quartet_donors=0,
            delta_T_hk200=float("nan"),
            delta_N_hk200=float("nan"),
            signed_delta_T_hk200=float("nan"),
            signed_delta_N_hk200=float("nan"),
            delta_T_hk400=float("nan"),
            delta_N_hk400=float("nan"),
            signed_delta_T_hk400=float("nan"),
            signed_delta_N_hk400=float("nan"),
            diagnostic_df=summary_row,
        )

    mean_sc_det = {g: sc_det_accum[g] / float(n_libs) for g in surviving_sorted}

    # Identify quartet donors (donors having all 4 tissues PT, LM, NC, NL)
    donor_tissues: Dict[str, set[str]] = {}
    for lib in libraries:
        donor_tissues.setdefault(lib.donor_uid, set()).add(lib.tissue_type)
    quartet_donors = sorted(
        d for d, ts in donor_tissues.items() if {"PT", "LM", "NC", "NL"}.issubset(ts)
    )
    if not quartet_donors:
        raise ValueError("Cannot compute cross-tissue instability Instab(g) with 0 quartet donors.")

    # Compute per-library G_gate log1p_cp10k means ONLY for surviving genes on quartet donors,
    # collapsing technical replicate libraries within lesion_uid before equal-weight lesion averaging!
    quartet_set = set(quartet_donors)
    lesion_means: Dict[Tuple[str, str, str], List[np.ndarray]] = {}
    for lib_idx, lib in enumerate(libraries):
        if lib.donor_uid not in quartet_set or lib.tissue_type not in {"PT", "LM", "NC", "NL"}:
            continue
        vec = _library_gate_log1p_means(
            lib,
            unique_gate,
            surviving_sorted,
            scale_factor=scale_factor,
        )
        l_key = str(lib.lesion_uid) if str(lib.lesion_uid) else (str(lib.library_uid) or f"__row_{lib_idx}__")
        lesion_means.setdefault((lib.donor_uid, lib.tissue_type, l_key), []).append(vec)

    dt_means: Dict[Tuple[str, str], List[np.ndarray]] = {}
    for (d_u, t_u, _l_u), vecs in lesion_means.items():
        dt_means.setdefault((d_u, t_u), []).append(np.mean(vecs, axis=0))

    n_genes = len(surviving_sorted)
    abs_dT_sum = np.zeros(n_genes, dtype=np.float64)
    abs_dN_sum = np.zeros(n_genes, dtype=np.float64)
    sgn_dT_sum = np.zeros(n_genes, dtype=np.float64)
    sgn_dN_sum = np.zeros(n_genes, dtype=np.float64)

    for d in quartet_donors:
        pt = np.mean(dt_means[(d, "PT")], axis=0)
        lm = np.mean(dt_means[(d, "LM")], axis=0)
        nc = np.mean(dt_means[(d, "NC")], axis=0)
        nl = np.mean(dt_means[(d, "NL")], axis=0)
        diff_t = lm - pt
        diff_n = nl - nc
        abs_dT_sum += np.abs(diff_t)
        abs_dN_sum += np.abs(diff_n)
        sgn_dT_sum += diff_t
        sgn_dN_sum += diff_n

    n_q = float(len(quartet_donors))
    stats_df = pd.DataFrame(
        {
            "gene": surviving_sorted,
            "library_detection_rate": np.ones(n_genes, dtype=np.float64),
            "mean_sc_detection_rate": np.asarray([mean_sc_det[g] for g in surviving_sorted], dtype=np.float64),
            "delta_T_abs": abs_dT_sum / n_q,
            "delta_N_abs": abs_dN_sum / n_q,
            "signed_delta_T_mean": sgn_dT_sum / n_q,
            "signed_delta_N_mean": sgn_dN_sum / n_q,
        }
    )
    return select_hk_panels_from_gene_stats(
        stats_df,
        excluded_gate_genes=excluded_gate_genes,
        excluded_program_genes=excluded_program_genes,
        detection_steps=detection_steps,
        primary_size=primary_size,
        sensitivity_size=sensitivity_size,
        n_libraries_checked=n_libs,
        n_quartet_donors=len(quartet_donors),
    )


# ---------------------------------------------------------------------------
# Canonical Confirmatory Program Scorer on Frozen G_conf_denom^(p) = hk U P_p
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ConfirmatoryLesionScore:
    """Single-lesion confirmatory program score under frozen G_conf_denom^(p)."""

    library_uid: str
    cohort_id: str
    donor_uid: str
    tissue_type: str
    lesion_uid: str
    lineage: str
    subpop_enum: str
    program_id: str
    status: str
    score: float  # NaN when status != CONF_SCORE_OK
    n_lineage_cells: int
    n_subpop_cells: int
    n_valid_denom_cells: int
    n_zero_denom_cells: int
    subpop_prop: float
    n_denom_genes: int
    missing_denom_genes: Tuple[str, ...] = ()


def _extract_linear_subset_matrix(
    matrix: sp.spmatrix | np.ndarray,
    row_indices: np.ndarray,
    col_indices: Sequence[int],
    *,
    value_scale: str,
) -> np.ndarray:
    """Extract dense float64 linear expression submatrix for `(row_indices, col_indices)`."""
    col_arr = np.asarray(col_indices, dtype=np.int64)
    if sp.issparse(matrix):
        sub = matrix[row_indices, :][:, col_arr].toarray().astype(np.float64, copy=False)
    else:
        sub = np.asarray(matrix, dtype=np.float64)[np.ix_(row_indices, col_arr)].copy()

    if value_scale == "log1p_cp10k":
        np.expm1(sub, out=sub)
        np.maximum(sub, 0.0, out=sub)
    elif value_scale not in {"raw_counts", "linear_cp10k"}:
        raise ValueError(f"Unsupported value_scale={value_scale!r}")
    return sub


def score_confirmatory_program_lesion(
    *,
    matrix: sp.spmatrix | np.ndarray,
    genes: Sequence[str],
    measured_genes: set[str] | FrozenSet[str],
    value_scale: str,
    subpop_cell_indices: np.ndarray,
    n_lineage_cells: int,
    program_weights: Mapping[str, float],
    hk_reference_genes: Sequence[str],
    subpop_status: str = SUBPOP_MEASURABLE,
    library_uid: str = "",
    cohort_id: str = "",
    donor_uid: str = "",
    tissue_type: str = "",
    lesion_uid: str = "",
    lineage: str = "",
    subpop_enum: str = "",
    program_id: str = "",
    min_subpop_cells: int = MIN_SUBPOP_CELLS_CONFIRMATORY,
    scale_factor: float = 10000.0,
) -> ConfirmatoryLesionScore:
    """Compute canonical confirmatory program score on frozen `G_conf_denom^(p) = G_hk U P_p`.

    Hard contracts (Master §2.1 & Test 10):
    - Subpop must be `SUBPOP_MEASURABLE` and have `|G_p(i,t,l)| >= 20`.
    - EVERY gene in `G_conf_denom^(p)` MUST satisfy `m_g == 1` AND be present in `genes`;
      if ANY gene is missing or masked unknown-zero, returns `NaN` with
      `CONFIRMATORY_SCORE_NE_INCOMPLETE_PANEL` (zero silent fallback!).
    - Every scored cell must have `L_c = sum_{g in G_conf_denom^(p)} c_{cg} > 0`
      (and at least `min_subpop_cells` cells must have `L_c > 0`).
    - On continuous `log1p_cp10k` inputs (e.g. GSE164522), applies `expm1` first and
      renormalizes within `G_conf_denom^(p)` to `1e4` then `log1p`, cancelling prior
      cell scaling factors algebraically.
    """
    if not program_weights:
        raise ValueError("program_weights must be non-empty")
    if not hk_reference_genes:
        raise ValueError("hk_reference_genes must be non-empty")

    prog_genes = list(program_weights.keys())
    w_arr = np.asarray([float(program_weights[g]) for g in prog_genes], dtype=np.float64)
    if np.any(w_arr < 0.0) or not np.all(np.isfinite(w_arr)) or abs(float(w_arr.sum()) - 1.0) > 1e-5:
        raise ValueError(
            f"program_weights must be non-negative finite L1-normalized weights (sum={float(w_arr.sum()):.6f})"
        )

    denom_genes = list(dict.fromkeys([*(str(g) for g in hk_reference_genes), *(str(g) for g in prog_genes)]))
    n_denom = len(denom_genes)
    idx_arr = np.asarray(subpop_cell_indices, dtype=np.int64).ravel()
    n_subpop = int(idx_arr.size)
    n_lin = int(n_lineage_cells)
    subpop_prop = (
        float(n_subpop) / float(n_lin)
        if (subpop_status == SUBPOP_MEASURABLE and n_lin > 0)
        else float("nan")
    )

    if subpop_status != SUBPOP_MEASURABLE:
        return ConfirmatoryLesionScore(
            library_uid=library_uid,
            cohort_id=cohort_id,
            donor_uid=donor_uid,
            tissue_type=tissue_type,
            lesion_uid=lesion_uid,
            lineage=lineage,
            subpop_enum=subpop_enum,
            program_id=program_id,
            status=CONF_SCORE_NE_UNMEASURABLE_SUBPOP,
            score=float("nan"),
            n_lineage_cells=n_lin,
            n_subpop_cells=0,
            n_valid_denom_cells=0,
            n_zero_denom_cells=0,
            subpop_prop=float("nan"),
            n_denom_genes=n_denom,
        )

    if n_subpop < int(min_subpop_cells):
        return ConfirmatoryLesionScore(
            library_uid=library_uid,
            cohort_id=cohort_id,
            donor_uid=donor_uid,
            tissue_type=tissue_type,
            lesion_uid=lesion_uid,
            lineage=lineage,
            subpop_enum=subpop_enum,
            program_id=program_id,
            status=CONF_SCORE_NE_LOW_SUBPOP,
            score=float("nan"),
            n_lineage_cells=n_lin,
            n_subpop_cells=n_subpop,
            n_valid_denom_cells=0,
            n_zero_denom_cells=0,
            subpop_prop=subpop_prop,
            n_denom_genes=n_denom,
        )

    lib_g2i = {str(g): i for i, g in enumerate(genes)}
    missing_denom = tuple(g for g in denom_genes if (g not in measured_genes) or (g not in lib_g2i))
    if missing_denom:
        return ConfirmatoryLesionScore(
            library_uid=library_uid,
            cohort_id=cohort_id,
            donor_uid=donor_uid,
            tissue_type=tissue_type,
            lesion_uid=lesion_uid,
            lineage=lineage,
            subpop_enum=subpop_enum,
            program_id=program_id,
            status=CONF_SCORE_NE_INCOMPLETE_PANEL,
            score=float("nan"),
            n_lineage_cells=n_lin,
            n_subpop_cells=n_subpop,
            n_valid_denom_cells=0,
            n_zero_denom_cells=0,
            subpop_prop=subpop_prop,
            n_denom_genes=n_denom,
            missing_denom_genes=missing_denom,
        )

    denom_cols = [lib_g2i[g] for g in denom_genes]
    denom_pos = {g: i for i, g in enumerate(denom_genes)}
    prog_local_cols = np.asarray([denom_pos[g] for g in prog_genes], dtype=np.int64)

    sub_lin = _extract_linear_subset_matrix(
        matrix,
        idx_arr,
        denom_cols,
        value_scale=value_scale,
    )
    l_c = np.sum(sub_lin, axis=1)
    valid_mask = l_c > 0.0
    n_valid = int(np.sum(valid_mask))
    n_zero = n_subpop - n_valid

    # Master Spec §2.1: HARD requirement that EVERY gated cell in G_p(i,t,l) has L_c > 0 (NEVER drop zero-denom cells!)
    if n_zero > 0 or n_valid == 0:
        return ConfirmatoryLesionScore(
            library_uid=library_uid,
            cohort_id=cohort_id,
            donor_uid=donor_uid,
            tissue_type=tissue_type,
            lesion_uid=lesion_uid,
            lineage=lineage,
            subpop_enum=subpop_enum,
            program_id=program_id,
            status=CONF_SCORE_NE_ZERO_DENOM,
            score=float("nan"),
            n_lineage_cells=n_lin,
            n_subpop_cells=n_subpop,
            n_valid_denom_cells=n_valid,
            n_zero_denom_cells=n_zero,
            subpop_prop=subpop_prop,
            n_denom_genes=n_denom,
        )

    prog_lin = sub_lin[:, prog_local_cols]
    l_valid = l_c[:, np.newaxis]
    x_log = np.log1p(float(scale_factor) * prog_lin / l_valid)
    cell_scores = x_log @ w_arr
    lesion_mean = float(np.mean(cell_scores))

    return ConfirmatoryLesionScore(
        library_uid=library_uid,
        cohort_id=cohort_id,
        donor_uid=donor_uid,
        tissue_type=tissue_type,
        lesion_uid=lesion_uid,
        lineage=lineage,
        subpop_enum=subpop_enum,
        program_id=program_id,
        status=CONF_SCORE_OK,
        score=lesion_mean,
        n_lineage_cells=n_lin,
        n_subpop_cells=n_subpop,
        n_valid_denom_cells=n_valid,
        n_zero_denom_cells=n_zero,
        subpop_prop=subpop_prop,
        n_denom_genes=n_denom,
    )


def score_program_naive_single_lib_denom_diagnostic_only(
    *,
    matrix: sp.spmatrix | np.ndarray,
    genes: Sequence[str],
    measured_genes: set[str] | FrozenSet[str],
    value_scale: str,
    subpop_cell_indices: np.ndarray,
    program_weights: Mapping[str, float],
    scale_factor: float = 10000.0,
) -> float:
    """DIAGNOSTIC-ONLY naive single-library denominator scorer (PROHIBITED in primary inference).

    Provided strictly to demonstrate cross-source single-library denominator reversal bugs
    (Test 10) vs frozen `G_conf_denom^(p)`.
    """
    idx_arr = np.asarray(subpop_cell_indices, dtype=np.int64).ravel()
    if idx_arr.size == 0:
        return float("nan")
    lib_g2i = {str(g): i for i, g in enumerate(genes)}
    obs_cols = [lib_g2i[str(g)] for g in genes if str(g) in measured_genes]
    prog_genes = list(program_weights.keys())
    if not obs_cols or any((g not in measured_genes or g not in lib_g2i) for g in prog_genes):
        return float("nan")
    w_arr = np.asarray([float(program_weights[g]) for g in prog_genes], dtype=np.float64)

    sub_all = _extract_linear_subset_matrix(matrix, idx_arr, obs_cols, value_scale=value_scale)
    l_lib = np.sum(sub_all, axis=1)
    valid = l_lib > 0.0
    if not np.any(valid):
        return float("nan")

    obs_gene_names = [str(g) for g in genes if str(g) in measured_genes]
    obs_pos = {g: i for i, g in enumerate(obs_gene_names)}
    prog_local = np.asarray([obs_pos[g] for g in prog_genes], dtype=np.int64)
    prog_lin = sub_all[valid][:, prog_local]
    x_log = np.log1p(float(scale_factor) * prog_lin / l_lib[valid][:, np.newaxis])
    return float(np.mean(x_log @ w_arr))


def aggregate_confirmatory_scores_by_patient(
    lesion_scores: Sequence[ConfirmatoryLesionScore],
    *,
    direction: int = 1,
) -> Dict[str, Any]:
    """Aggregate valid confirmatory scores via lesion-first replicate collapse then equal-weight lesion averaging.

    1. Technical replicate libraries sharing the same `(donor_uid, tissue_type, lesion_uid)` are averaged
       into a single collapsed lesion score first (falling back to `library_uid` only if `lesion_uid` is empty).
    2. Collapsed distinct lesions within `(donor_uid, tissue_type)` are averaged with equal lesion weight.
    """
    if direction not in (-1, 1):
        raise ValueError(f"direction must be +1 or -1, got {direction}")

    by_lesion: Dict[Tuple[str, str, str], List[float]] = {}
    donor_cohort: Dict[str, str] = {}
    for idx, ls in enumerate(lesion_scores):
        if ls.status == CONF_SCORE_OK and math.isfinite(ls.score):
            lesion_key = str(ls.lesion_uid) if str(ls.lesion_uid) else (str(ls.library_uid) or f"__row_{idx}__")
            by_lesion.setdefault((ls.donor_uid, ls.tissue_type, lesion_key), []).append(float(ls.score))
            donor_cohort[ls.donor_uid] = ls.cohort_id

    lesion_mean: Dict[Tuple[str, str, str], float] = {
        k: float(np.mean(v)) for k, v in by_lesion.items()
    }
    by_donor_tissue: Dict[Tuple[str, str], List[float]] = {}
    for (d_u, t_u, _l_u), l_val in sorted(lesion_mean.items()):
        by_donor_tissue.setdefault((d_u, t_u), []).append(l_val)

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
        "lesion_mean": lesion_mean,
        "donor_tissue_mean": donor_tissue_mean,
        "tumor_pair_dt": tumor_pair_dt,
        "normal_pair_dn": normal_pair_dn,
        "quartet_donors": quartet_donors,
    }


def adjudicate_dual_source_sign_level(
    source1_deltas: Sequence[float],
    source2_deltas: Sequence[float],
    *,
    f1_holm_p: float = 1.0,
    n_quartet_ext: int = 0,
    f2_passed: Optional[bool] = None,
    f2_tumor_nonpositive: bool = False,
    tie_tol: float = 1e-12,
) -> str:
    """Exact Master §0.2 top-down mutually exclusive evidence-level classifier (for M3/Test 10 & M6 parity)."""
    s1 = [float(x) for x in source1_deltas if math.isfinite(float(x))]
    s2 = [float(x) for x in source2_deltas if math.isfinite(float(x))]
    n1, n2 = len(s1), len(s2)
    m1 = sum(1 for x in s1 if abs(x) >= tie_tol)
    m2 = sum(1 for x in s2 if abs(x) >= tie_tol)

    if f2_passed is not None and not isinstance(f2_passed, (bool, np.bool_)):
        raise TypeError(f"f2_passed must be bool, np.bool_, or None; got {type(f2_passed).__name__}: {f2_passed!r}")
    f2_explicit_true = (f2_passed is not None) and (bool(f2_passed) is True)
    f2_explicit_false = (f2_passed is not None) and (bool(f2_passed) is False)

    # Branch 1: External quartet F2 veto (handles Python bool AND np.bool_(False)!)
    if n_quartet_ext >= 3 and f2_explicit_false:
        if bool(f2_tumor_nonpositive):
            return "Level-4c [F2_FAIL_TUMOR_DIRECTION_NONPOSITIVE_IN_Q]"
        return "Level-4d [F2_BG_CRITERION_NOT_MET]"

    # Branch 2: No eligible external tumor pairs
    if n1 == 0 and n2 == 0:
        return "Level-4a [EXTERNAL_NO_ELIGIBLE_PAIRS]"

    # Branch 3: Eligible pairs exist but all ties
    if (m1 + m2) == 0:
        return "Level-4b [EXTERNAL_ALL_TIES_ZERO_SHIFT]"

    # Branch 4: Both sources have >= 1 eligible tumor pair
    if n1 >= 1 and n2 >= 1:
        mu1 = float(np.mean(s1))
        mu2 = float(np.mean(s2))
        if mu1 > 0.0 and mu2 > 0.0:
            if f1_holm_p < 0.05 and n_quartet_ext >= 3 and f2_explicit_true:
                return "Level-1 [DUAL_SOURCE_CONVERGENT_AND_BG_PASSED]"
            if f1_holm_p < 0.05:
                return "Level-2a [DUAL_POSITIVE_HOLM_PASS_F2_NE]"
            return "Level-2b [DUAL_POSITIVE_NOT_SIGNIFICANT]"
        if mu1 <= 0.0 and mu2 <= 0.0:
            return "Level-4e [DUAL_SOURCE_REVERSED_OR_NONPOSITIVE]"
        return "Level-4f [CROSS_SOURCE_DISCORDANT_OR_ONE_NONPOSITIVE]"

    # Branch 5: Exactly one source has eligible pairs
    mu_only = float(np.mean(s1)) if n1 >= 1 else float(np.mean(s2))
    if mu_only > 0.0:
        return "Level-2c [SINGLE_SOURCE_POSITIVE_ONLY]"
    return "Level-4g [SINGLE_SOURCE_REVERSED_OR_NONPOSITIVE]"


# ---------------------------------------------------------------------------
# Canonical Strict-Denom L-R Scorer on Frozen G_lr_denom(a) = hk200 U L U R
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StrictDenomLRScore:
    """Single-lesion L-R communication score strictly on frozen `G_lr_denom(a) = G_hk200 U L U R`."""

    library_uid: str
    axis_id: str
    sender_subpop: str
    receiver_subpop: str
    ligand_genes: Tuple[str, ...]
    receptor_genes: Tuple[str, ...]
    status: str  # OK | LR_SCORE_NE_INCOMPLETE_DENOM | LR_SCORE_NE_LOW_SUBPOP | SUBPOP_UNMEASURABLE | LR_SCORE_NE_ZERO_DENOM
    score: float  # NaN whenever status != LR_SCORE_OK
    ligand_min_mean_cp10k: float
    receptor_min_mean_cp10k: float
    n_sender_cells: int
    n_receiver_cells: int
    n_denom_genes: int
    missing_denom_genes: Tuple[str, ...] = ()
    used_single_lib_fallback: bool = False  # ALWAYS False in primary strict-denom scorer!


def score_lr_axis_strict_denom(
    *,
    matrix: sp.spmatrix | np.ndarray,
    genes: Sequence[str],
    measured_genes: set[str] | FrozenSet[str],
    value_scale: str,
    sender_cell_indices: np.ndarray,
    receiver_cell_indices: np.ndarray,
    ligand_genes: Sequence[str],
    receptor_genes: Sequence[str],
    hk_reference_genes: Sequence[str],
    sender_subpop_status: str = SUBPOP_MEASURABLE,
    receiver_subpop_status: str = SUBPOP_MEASURABLE,
    library_uid: str = "",
    axis_id: str = "",
    sender_subpop: str = "",
    receiver_subpop: str = "",
    min_cells_per_side: int = LR_MIN_CELLS_PER_SIDE,
    scale_factor: float = 10000.0,
) -> StrictDenomLRScore:
    """Compute primary L-R communication score strictly on frozen `G_lr_denom(a) = G_hk200 U L U R`.

    Hard anti-artifact contract (Master §3.1, Part 06 §2.2, Test 12):
    - If ANY gene in `G_lr_denom(a)` (any ligand subunit, any receptor subunit, OR any `hk200`
      reference gene) satisfies `m_g == 0` or is absent from `genes`, IMMEDIATELY returns
      `score = NaN` and `status = LR_SCORE_NE_INCOMPLETE_DENOM`.
    - NEVER falls back to single-library `G_gate` in the primary scorer!
    - Requires measurable sender & receiver subpops AND `|G_send| >= 10` AND `|G_recv| >= 10`.
    - Computes linear CP10k strictly over `G_lr_denom(a)` and returns geometric mean
      `sqrt(min_{g in L} mean_send(x_g) * min_{h in R} mean_recv(x_h))`.
    """
    lig_tuple = tuple(dict.fromkeys(str(g) for g in ligand_genes))
    rec_tuple = tuple(dict.fromkeys(str(g) for g in receptor_genes))
    if not lig_tuple or not rec_tuple:
        raise ValueError("Both ligand_genes and receptor_genes must be non-empty")
    if not hk_reference_genes:
        raise ValueError("hk_reference_genes must be non-empty")

    denom_genes = list(dict.fromkeys([*(str(g) for g in hk_reference_genes), *lig_tuple, *rec_tuple]))
    n_denom = len(denom_genes)

    send_idx = np.asarray(sender_cell_indices, dtype=np.int64).ravel()
    recv_idx = np.asarray(receiver_cell_indices, dtype=np.int64).ravel()
    n_send = int(send_idx.size)
    n_recv = int(recv_idx.size)

    # State 1 (highest priority per Part 06 §2.2): complete frozen denominator check (ZERO fallback!)
    lib_g2i = {str(g): i for i, g in enumerate(genes)}
    missing_denom = tuple(g for g in denom_genes if (g not in measured_genes) or (g not in lib_g2i))
    if missing_denom:
        return StrictDenomLRScore(
            library_uid=library_uid,
            axis_id=axis_id,
            sender_subpop=sender_subpop,
            receiver_subpop=receiver_subpop,
            ligand_genes=lig_tuple,
            receptor_genes=rec_tuple,
            status=LR_SCORE_NE_INCOMPLETE_DENOM,
            score=float("nan"),
            ligand_min_mean_cp10k=float("nan"),
            receptor_min_mean_cp10k=float("nan"),
            n_sender_cells=n_send,
            n_receiver_cells=n_recv,
            n_denom_genes=n_denom,
            missing_denom_genes=missing_denom,
            used_single_lib_fallback=False,
        )

    # State 2: Subpopulation measurability & cell-count gate (>= 10 cells per side)
    if sender_subpop_status != SUBPOP_MEASURABLE or receiver_subpop_status != SUBPOP_MEASURABLE:
        return StrictDenomLRScore(
            library_uid=library_uid,
            axis_id=axis_id,
            sender_subpop=sender_subpop,
            receiver_subpop=receiver_subpop,
            ligand_genes=lig_tuple,
            receptor_genes=rec_tuple,
            status=LR_SCORE_NE_UNMEASURABLE_SUBPOP,
            score=float("nan"),
            ligand_min_mean_cp10k=float("nan"),
            receptor_min_mean_cp10k=float("nan"),
            n_sender_cells=n_send,
            n_receiver_cells=n_recv,
            n_denom_genes=n_denom,
            used_single_lib_fallback=False,
        )

    if n_send < int(min_cells_per_side) or n_recv < int(min_cells_per_side):
        return StrictDenomLRScore(
            library_uid=library_uid,
            axis_id=axis_id,
            sender_subpop=sender_subpop,
            receiver_subpop=receiver_subpop,
            ligand_genes=lig_tuple,
            receptor_genes=rec_tuple,
            status=LR_SCORE_NE_LOW_SUBPOP,
            score=float("nan"),
            ligand_min_mean_cp10k=float("nan"),
            receptor_min_mean_cp10k=float("nan"),
            n_sender_cells=n_send,
            n_receiver_cells=n_recv,
            n_denom_genes=n_denom,
            used_single_lib_fallback=False,
        )

    # State 3: Same-denominator linear CP10k and complex-aware geometric mean
    denom_cols = [lib_g2i[g] for g in denom_genes]
    denom_pos = {g: i for i, g in enumerate(denom_genes)}
    lig_local = np.asarray([denom_pos[g] for g in lig_tuple], dtype=np.int64)
    rec_local = np.asarray([denom_pos[g] for g in rec_tuple], dtype=np.int64)

    send_lin = _extract_linear_subset_matrix(matrix, send_idx, denom_cols, value_scale=value_scale)
    recv_lin = _extract_linear_subset_matrix(matrix, recv_idx, denom_cols, value_scale=value_scale)

    l_send = np.sum(send_lin, axis=1)
    l_recv = np.sum(recv_lin, axis=1)
    v_send = l_send > 0.0
    v_recv = l_recv > 0.0
    n_zero_send = n_send - int(np.sum(v_send))
    n_zero_recv = n_recv - int(np.sum(v_recv))

    # Part 06 §2.2: HARD requirement that EVERY gated sender & receiver cell has L_c > 0 (NEVER drop zero-denom cells!)
    if n_zero_send > 0 or n_zero_recv > 0:
        return StrictDenomLRScore(
            library_uid=library_uid,
            axis_id=axis_id,
            sender_subpop=sender_subpop,
            receiver_subpop=receiver_subpop,
            ligand_genes=lig_tuple,
            receptor_genes=rec_tuple,
            status=LR_SCORE_NE_ZERO_DENOM,
            score=float("nan"),
            ligand_min_mean_cp10k=float("nan"),
            receptor_min_mean_cp10k=float("nan"),
            n_sender_cells=n_send,
            n_receiver_cells=n_recv,
            n_denom_genes=n_denom,
            used_single_lib_fallback=False,
        )

    send_cp10k = float(scale_factor) * send_lin[:, lig_local] / l_send[:, np.newaxis]
    recv_cp10k = float(scale_factor) * recv_lin[:, rec_local] / l_recv[:, np.newaxis]

    lig_min_mean = float(np.min(np.mean(send_cp10k, axis=0)))
    rec_min_mean = float(np.min(np.mean(recv_cp10k, axis=0)))
    comm_score = math.sqrt(max(0.0, lig_min_mean) * max(0.0, rec_min_mean))

    return StrictDenomLRScore(
        library_uid=library_uid,
        axis_id=axis_id,
        sender_subpop=sender_subpop,
        receiver_subpop=receiver_subpop,
        ligand_genes=lig_tuple,
        receptor_genes=rec_tuple,
        status=LR_SCORE_OK,
        score=comm_score,
        ligand_min_mean_cp10k=lig_min_mean,
        receptor_min_mean_cp10k=rec_min_mean,
        n_sender_cells=n_send,
        n_receiver_cells=n_recv,
        n_denom_genes=n_denom,
        used_single_lib_fallback=False,
    )


__all__ = [
    "CONF_SCORE_NE_INCOMPLETE_PANEL",
    "CONF_SCORE_NE_LOW_SUBPOP",
    "CONF_SCORE_NE_UNMEASURABLE_SUBPOP",
    "CONF_SCORE_NE_ZERO_DENOM",
    "CONF_SCORE_OK",
    "ConfirmatoryLesionScore",
    "HKPanelResult",
    "HK_DETECTION_STEPS",
    "HK_DIAGNOSTIC_COLUMNS",
    "HK_DIAGNOSTIC_ROLE",
    "HK_PRIMARY_SIZE",
    "HK_SENSITIVITY_SIZE",
    "HK_STATUS_INSUFFICIENT",
    "HK_STATUS_OK_400",
    "HK_STATUS_OK_PARTIAL_SENS",
    "LR_MIN_CELLS_PER_SIDE",
    "LR_SCORE_NE_INCOMPLETE_DENOM",
    "LR_SCORE_NE_LOW_SUBPOP",
    "LR_SCORE_NE_UNMEASURABLE_SUBPOP",
    "LR_SCORE_NE_ZERO_DENOM",
    "LR_SCORE_OK",
    "LibraryExpressionMatrix",
    "StrictDenomLRScore",
    "adjudicate_dual_source_sign_level",
    "aggregate_confirmatory_scores_by_patient",
    "build_hk_reference_panels",
    "is_excluded_from_hk_panel",
    "is_heat_shock_gene",
    "is_hsp_or_stress_gene",
    "is_ribosomal_gene",
    "score_confirmatory_program_lesion",
    "score_lr_axis_strict_denom",
    "score_program_naive_single_lib_denom_diagnostic_only",
    "select_hk_panels_from_gene_stats",
]

"""Symmetric single-library QC, dissociation stress scoring, and seed32 Scrublet.

V2.7 Hard Anti-Leakage & Symmetry Contracts (Master Spec §1.2, Part 02 §2.3):
1. Gate-axis coverage pre-check: if |G_gate cap {g: m_g(b)=1}| / |G_gate| < 0.80,
   the entire library abstains with `ABSTAIN_GATE_AXIS_LOW_COV`.
2. GSE245552 (ALL 39 libraries: PT, LM, NC, NL):
   - Subset strictly to the shared 29,569 nuclear genes BEFORE computing CP10k denominator,
     n_genes_nuclear, total_counts_nuclear, pct_stress, or running Scrublet.
   - Apply IDENTICAL symmetric MT-free QC (`n_genes_nuclear >= 250`, within-library
     two-sided `MAD <= 4.0`, extreme `pct_stress` filter, `Scrublet` seeded strictly with
     `derive_seed32("scrublet", library_uid)`). NEVER enable `pct_mt <= 20%` on normal
     libraries alone!
3. GSE164522 (continuous linear_cp10k):
   - NEVER run Scrublet and NEVER fabricate `log_UMI`!
   - Apply symmetric `n_genes_nuclear >= 250`, within-library two-sided `MAD <= 4.0` on
     `log1p(n_genes_nuclear)` ONLY, and extreme `pct_stress` filter.
4. External full-MT raw-count cohorts (M6 reuse):
   - Additionally apply symmetric `pct_counts_mt <= 20.0%` on linear full counts when
     `apply_mt_filter=True`.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp

from crlm_v2.infra.determinism import derive_seed32
from crlm_v2.io.hgnc_aligner import AlignedLibraryData
from crlm_v2.io.library_mask import LibraryMask
from crlm_v2.io.readers import _guarded_open_file

GSE245552_SHARED_NUCLEAR_GENES_PATH = Path(__file__).resolve().with_name(
    "gse245552_shared_nuclear_genes.txt"
)
GSE245552_SHARED_NUCLEAR_GENES_SHA256 = (
    "9b81e0d87018049281750fde69e13cdb9159ca7f0d5ec3f667f9cdeba18d71a4"
)
GSE245552_SHARED_NUCLEAR_GENES_COUNT = 29497


def load_gse245552_shared_nuclear_genes(
    path: Path | None = None,
    *,
    stage: str = "M1_M2",
) -> frozenset[str]:
    """Load the static frozen GSE245552 29,497 aligned shared nuclear gene panel (single-library independent)."""
    target = path or GSE245552_SHARED_NUCLEAR_GENES_PATH
    with _guarded_open_file(target, mode="rb", stage=stage) as fh:
        raw_bytes = fh.read()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    if path is None and digest != GSE245552_SHARED_NUCLEAR_GENES_SHA256:
        raise ValueError(
            f"Frozen GSE245552 shared nuclear gene list SHA-256 mismatch: "
            f"expected {GSE245552_SHARED_NUCLEAR_GENES_SHA256}, got {digest}"
        )
    genes = [line.strip() for line in raw_bytes.decode("utf-8").splitlines() if line.strip()]
    gene_set = frozenset(genes)
    if path is None and len(gene_set) != GSE245552_SHARED_NUCLEAR_GENES_COUNT:
        raise ValueError(
            f"Expected {GSE245552_SHARED_NUCLEAR_GENES_COUNT} static GSE245552 nuclear genes, got {len(gene_set)}"
        )
    if any(g.startswith("MT-") for g in gene_set):
        raise ValueError("Frozen GSE245552 shared nuclear gene list must not contain MT- genes")
    return gene_set


# Frozen canonical dissociation / heat-shock stress panel (30 nuclear genes)
DEFAULT_STRESS_GENES: tuple[str, ...] = (
    "HSPA1A",
    "HSPA1B",
    "HSP90AA1",
    "HSP90AB1",
    "HSPA6",
    "HSPA8",
    "HSPB1",
    "HSPD1",
    "HSPE1",
    "HSPH1",
    "DNAJB1",
    "DNAJA1",
    "BAG3",
    "FOS",
    "FOSB",
    "JUN",
    "JUNB",
    "JUND",
    "EGR1",
    "ATF3",
    "IER2",
    "DUSP1",
    "PPP1R15A",
    "NFKBIA",
    "ZFP36",
    "SOCS3",
    "BTG2",
    "RHOB",
    "NR4A1",
    "GADD45B",
)

LIB_STATUS_OK = "OK"
LIB_STATUS_LOW_GATE_COV = "ABSTAIN_GATE_AXIS_LOW_COV"

# Mutually exclusive cell-level QC fate labels
QC_FATE_PASS = "qc_pass"
QC_FATE_LOW_GATE_COV = "abstain_gate_axis_low_cov"
QC_FATE_LOW_GENES = "qc_low_genes"
QC_FATE_MAD_OUTLIER = "qc_mad_outlier"
QC_FATE_EXTREME_STRESS = "qc_extreme_stress"
QC_FATE_HIGH_MT = "qc_high_mt"
QC_FATE_SCRUBLET_DOUBLET = "qc_scrublet_doublet"


@dataclass(frozen=True)
class LibraryQCConfig:
    min_gate_axis_coverage: float = 0.80
    min_genes_nuclear: int = 250
    within_library_mad_max: float = 4.0
    stress_pct_floor: float = 20.0
    stress_pct_hard_max: float = 35.0
    apply_mt_filter: bool = False  # Strictly False for GSE245552 & GSE164522; True only for full-MT external raw-count cohorts
    mt_pct_max: float = 20.0
    scrublet_enabled: bool = True  # Automatically enforced False on continuous libraries
    scrublet_expected_doublet_rate: float = 0.06
    scrublet_fallback_threshold: float = 0.25
    scrublet_min_cells: int = 100
    stress_genes: tuple[str, ...] = DEFAULT_STRESS_GENES
    master_seed: int = 20260201


@dataclass
class LibraryQCResult:
    library_uid: str
    cohort_id: str
    donor_uid: str
    tissue_type: str
    lesion_uid: str
    library_status: str  # OK | ABSTAIN_GATE_AXIS_LOW_COV
    gate_axis_cov: float
    n_gate_axis_measured: int
    n_gate_axis_total: int
    n_raw_barcodes: int
    n_qc_pass: int
    qc_fates: np.ndarray  # shape (n_raw_barcodes,), mutually exclusive QC fate strings
    qc_pass_mask: np.ndarray  # shape (n_raw_barcodes,), bool
    cell_metrics: pd.DataFrame
    scrublet_status: str
    scrublet_seed32: Optional[int]
    scrublet_threshold: Optional[float]
    stress_threshold_used: Optional[float]
    n_nuclear_genes_used: int
    qc_fate_counts: dict[str, int] = field(default_factory=dict)


def _two_sided_mad_outliers(
    values: np.ndarray,
    alive_mask: np.ndarray,
    mad_max: float,
) -> np.ndarray:
    """Two-sided robust MAD outlier mask computed strictly within alive cells of a single library."""
    out = np.zeros(len(values), dtype=bool)
    v = values[alive_mask]
    if v.size < 3:
        return out
    med = float(np.median(v))
    mad_scaled = 1.4826 * float(np.median(np.abs(v - med)))
    if mad_scaled <= 1e-12:
        return out
    out[alive_mask] = np.abs(values[alive_mask] - med) > (mad_max * mad_scaled)
    return out


def _run_scrublet_deterministic(
    counts_csr: sp.csr_matrix,
    *,
    library_uid: str,
    seed32: int,
    expected_doublet_rate: float,
    fallback_threshold: float,
) -> tuple[np.ndarray, np.ndarray, Optional[float], str]:
    """Run Scrublet on raw integer counts strictly using 32-bit unsigned seed."""
    if not (0 <= seed32 <= (1 << 32) - 1):
        raise ValueError(f"Scrublet seed must be in [0, 2**32 - 1], got {seed32}")

    n_cells = counts_csr.shape[0]
    n_pcs = min(30, max(2, n_cells // 5), max(2, counts_csr.shape[1] - 1))

    # Prefer standalone scrublet package; fallback to scanpy.pp.scrublet if installed
    try:
        import scrublet as scr  # type: ignore

        scrub = scr.Scrublet(
            counts_csr.tocsc(),
            expected_doublet_rate=expected_doublet_rate,
            random_state=seed32,
        )
        # use_approx_neighbors=False uses deterministic exact sklearn kNN without annoy
        scores, predicted = scrub.scrub_doublets(
            min_counts=2,
            min_cells=3,
            min_gene_variability_pctl=85,
            n_prin_comps=n_pcs,
            use_approx_neighbors=False,
            verbose=False,
        )
        scores_arr = np.asarray(scores, dtype=np.float64)
        if predicted is None or scrub.threshold_ is None:
            predicted_arr = scores_arr > fallback_threshold
            return (
                scores_arr,
                predicted_arr.astype(bool),
                float(fallback_threshold),
                f"scrublet_pkg_fallback_thr_{fallback_threshold:.2f}",
            )
        return (
            scores_arr,
            np.asarray(predicted, dtype=bool),
            float(scrub.threshold_),
            "scrublet_pkg_auto",
        )
    except ImportError:
        pass

    # Fallback: scanpy's built-in Scrublet implementation (also strictly seeded with seed32)
    import anndata as ad
    import scanpy as sc

    adata = ad.AnnData(X=counts_csr.astype(np.float32, copy=False))
    sc.pp.scrublet(
        adata,
        expected_doublet_rate=expected_doublet_rate,
        n_prin_comps=n_pcs,
        knn_dist_metric="euclidean",
        random_state=seed32,
        verbose=False,
    )
    scores_arr = adata.obs["doublet_score"].to_numpy(dtype=np.float64)
    if "predicted_doublet" in adata.obs and adata.obs["predicted_doublet"].notna().all():
        pred_arr = adata.obs["predicted_doublet"].to_numpy(dtype=bool)
        thr = float(adata.uns.get("scrublet", {}).get("threshold", fallback_threshold))
        return scores_arr, pred_arr, thr, "scanpy_scrublet_auto"

    pred_arr = scores_arr > fallback_threshold
    return (
        scores_arr,
        pred_arr.astype(bool),
        float(fallback_threshold),
        f"scanpy_scrublet_fallback_thr_{fallback_threshold:.2f}",
    )


def run_library_qc(
    aligned_lib: AlignedLibraryData,
    mask: LibraryMask,
    *,
    gate_axis_genes: Sequence[str],
    config: Optional[LibraryQCConfig] = None,
    symmetric_nuclear_genes: Optional[set[str] | frozenset[str]] = None,
) -> LibraryQCResult:
    """Execute symmetric single-library QC on one HGNC-aligned physical capture library.

    Parameters
    ----------
    aligned_lib : AlignedLibraryData
        Single physical library (`raw_counts` or `linear_cp10k`).
    mask : LibraryMask
        Single-library independent measurement mask `m_g(b)`.
    gate_axis_genes : Sequence[str]
        Frozen static `G_gate` gene list from `configs/gate_axis_g_gate.txt`.
    config : LibraryQCConfig
        QC thresholds and policy flags.
    symmetric_nuclear_genes : set[str] | frozenset[str] | None
        For GSE245552 (all 39 libraries: PT, LM, NC, NL), the shared 29,569 nuclear gene
        set to subset BEFORE computing CP10k denominator, QC metrics, and Scrublet.
    """
    cfg = config or LibraryQCConfig()
    n_cells = aligned_lib.n_cells
    genes_arr = aligned_lib.genes.astype(str)
    is_raw_counts = aligned_lib.value_scale == "raw_counts"

    # Hard anti-leakage / scale-integrity guard: NEVER run Scrublet on continuous GSE164522!
    if cfg.scrublet_enabled and not is_raw_counts:
        raise ValueError(
            f"Scrublet cannot be enabled on non-raw-count library {aligned_lib.library_uid} "
            f"(value_scale={aligned_lib.value_scale!r}); set scrublet_enabled=False for GSE164522."
        )

    # 1. Gate-axis coverage pre-check (single-library independent)
    gate_set = list(dict.fromkeys(str(g) for g in gate_axis_genes))
    if not gate_set:
        raise ValueError("gate_axis_genes must be non-empty")
    n_gate_measured = sum(1 for g in gate_set if mask.is_measured(g))
    gate_cov = float(n_gate_measured) / float(len(gate_set))

    if gate_cov < cfg.min_gate_axis_coverage:
        qc_fates = np.full(n_cells, QC_FATE_LOW_GATE_COV, dtype=object)
        cell_df = pd.DataFrame(
            {
                "barcode": aligned_lib.barcodes.astype(str),
                "n_genes_nuclear": np.zeros(n_cells, dtype=np.int32),
                "total_counts_nuclear": np.full(n_cells, np.nan, dtype=np.float64),
                "pct_stress": np.full(n_cells, np.nan, dtype=np.float64),
                "pct_counts_mt": np.full(n_cells, np.nan, dtype=np.float64),
                "scrublet_score": np.full(n_cells, np.nan, dtype=np.float64),
                "qc_fate": qc_fates,
            }
        )
        return LibraryQCResult(
            library_uid=aligned_lib.library_uid,
            cohort_id=aligned_lib.cohort_id,
            donor_uid=aligned_lib.donor_uid,
            tissue_type=aligned_lib.tissue_type,
            lesion_uid=aligned_lib.lesion_uid,
            library_status=LIB_STATUS_LOW_GATE_COV,
            gate_axis_cov=gate_cov,
            n_gate_axis_measured=n_gate_measured,
            n_gate_axis_total=len(gate_set),
            n_raw_barcodes=n_cells,
            n_qc_pass=0,
            qc_fates=qc_fates,
            qc_pass_mask=np.zeros(n_cells, dtype=bool),
            cell_metrics=cell_df,
            scrublet_status="skipped_low_gate_axis_cov",
            scrublet_seed32=None,
            scrublet_threshold=None,
            stress_threshold_used=None,
            n_nuclear_genes_used=0,
            qc_fate_counts={QC_FATE_LOW_GATE_COV: n_cells},
        )

    # 2. Construct symmetric nuclear matrix BEFORE computing QC metrics & CP10k denominator
    measured_col_mask = np.fromiter(
        (mask.is_measured(g) for g in genes_arr), dtype=bool, count=len(genes_arr)
    )
    is_mt_gene = np.fromiter(
        (g.startswith("MT-") for g in genes_arr), dtype=bool, count=len(genes_arr)
    )

    if symmetric_nuclear_genes is not None:
        in_sym_nuc = np.fromiter(
            (g in symmetric_nuclear_genes for g in genes_arr), dtype=bool, count=len(genes_arr)
        )
        nuclear_col_mask = measured_col_mask & in_sym_nuc & (~is_mt_gene)
    else:
        nuclear_col_mask = measured_col_mask & (~is_mt_gene)

    nuclear_col_idx = np.flatnonzero(nuclear_col_mask)
    nuclear_genes = genes_arr[nuclear_col_idx]
    nuclear_mat = aligned_lib.matrix[:, nuclear_col_idx].tocsr()
    nuclear_mat.eliminate_zeros()

    # Per-cell n_genes_nuclear (strictly nonzero counts/linear values in nuclear subset)
    n_genes_nuclear = np.diff(nuclear_mat.indptr).astype(np.int32)

    # Row sum on nuclear matrix (raw integer UMI sum for raw_counts; linear CP10k nuclear sum for stress denom only)
    nuclear_linear_sum = np.asarray(nuclear_mat.sum(axis=1), dtype=np.float64).ravel()
    if is_raw_counts:
        total_counts_nuclear = nuclear_linear_sum.copy()
    else:
        # NEVER fabricate log_UMI or fake integer total counts on continuous GSE164522!
        total_counts_nuclear = np.full(n_cells, np.nan, dtype=np.float64)

    # Linear pct_stress over nuclear denominator
    stress_set = set(cfg.stress_genes)
    stress_local_idx = np.flatnonzero(
        np.fromiter((g in stress_set for g in nuclear_genes), dtype=bool, count=len(nuclear_genes))
    )
    if stress_local_idx.size > 0:
        stress_sum = np.asarray(nuclear_mat[:, stress_local_idx].sum(axis=1), dtype=np.float64).ravel()
        pct_stress = np.divide(
            100.0 * stress_sum,
            nuclear_linear_sum,
            out=np.zeros(n_cells, dtype=np.float64),
            where=nuclear_linear_sum > 0,
        )
    else:
        pct_stress = np.zeros(n_cells, dtype=np.float64)

    # Diagnostic pct_counts_mt on full linear matrix (enforced ONLY when cfg.apply_mt_filter=True)
    mt_col_idx = np.flatnonzero(measured_col_mask & is_mt_gene)
    if mt_col_idx.size > 0:
        full_measured_mat = aligned_lib.matrix[:, np.flatnonzero(measured_col_mask)]
        full_sum = np.asarray(full_measured_mat.sum(axis=1), dtype=np.float64).ravel()
        mt_sum = np.asarray(aligned_lib.matrix[:, mt_col_idx].sum(axis=1), dtype=np.float64).ravel()
        pct_counts_mt = np.divide(
            100.0 * mt_sum,
            full_sum,
            out=np.zeros(n_cells, dtype=np.float64),
            where=full_sum > 0,
        )
    else:
        pct_counts_mt = np.full(n_cells, np.nan, dtype=np.float64)

    # 3. Mutually exclusive sequential QC filter cascade
    qc_fates = np.full(n_cells, QC_FATE_PASS, dtype=object)

    # Step 3a: n_genes_nuclear >= 250
    fail_low_genes = n_genes_nuclear < cfg.min_genes_nuclear
    qc_fates[fail_low_genes] = QC_FATE_LOW_GENES

    # Step 3b: within-library two-sided MAD <= 4.0
    alive = qc_fates == QC_FATE_PASS
    log_genes = np.log1p(n_genes_nuclear.astype(np.float64))
    fail_mad = _two_sided_mad_outliers(log_genes, alive, cfg.within_library_mad_max)
    if is_raw_counts:
        log_umi = np.log1p(total_counts_nuclear)
        fail_mad = fail_mad | _two_sided_mad_outliers(log_umi, alive, cfg.within_library_mad_max)
    qc_fates[fail_mad] = QC_FATE_MAD_OUTLIER

    # Step 3c: extreme dissociation / heat-shock pct_stress filter (upper tail only)
    alive = qc_fates == QC_FATE_PASS
    n_alive_stress = int(np.sum(alive))
    stress_thr_used: Optional[float] = None
    if n_alive_stress >= 3:
        s_vals = pct_stress[alive]
        s_med = float(np.median(s_vals))
        s_mad = 1.4826 * float(np.median(np.abs(s_vals - s_med)))
        adaptive_thr = max(cfg.stress_pct_floor, s_med + cfg.within_library_mad_max * s_mad)
        stress_thr_used = float(min(cfg.stress_pct_hard_max, adaptive_thr))
        fail_stress = alive & (pct_stress > stress_thr_used)
        qc_fates[fail_stress] = QC_FATE_EXTREME_STRESS
    elif n_alive_stress > 0:
        # Still enforce hard stress ceiling even when < 3 alive cells remain
        stress_thr_used = float(cfg.stress_pct_hard_max)
        fail_stress = alive & (pct_stress > stress_thr_used)
        qc_fates[fail_stress] = QC_FATE_EXTREME_STRESS

    # Step 3d: symmetric MT filter (ONLY for external full-MT raw-count cohorts when explicitly enabled)
    if cfg.apply_mt_filter:
        if mt_col_idx.size == 0:
            raise ValueError(
                f"apply_mt_filter=True requested for library {aligned_lib.library_uid}, "
                "but 0 measured MT- genes exist in this library."
            )
        alive = qc_fates == QC_FATE_PASS
        fail_mt = alive & np.isfinite(pct_counts_mt) & (pct_counts_mt > cfg.mt_pct_max)
        qc_fates[fail_mt] = QC_FATE_HIGH_MT

    # Step 3e: Scrublet doublet filter (strictly raw-count libraries ONLY, 32-bit deterministic seed)
    scrublet_scores = np.full(n_cells, np.nan, dtype=np.float64)
    scrublet_seed32: Optional[int] = None
    scrublet_thr: Optional[float] = None
    scrublet_status = "disabled_continuous_cohort" if not is_raw_counts else "disabled_by_config"

    if cfg.scrublet_enabled and is_raw_counts:
        alive_idx = np.flatnonzero(qc_fates == QC_FATE_PASS)
        scrublet_seed32 = int(
            derive_seed32("scrublet", aligned_lib.library_uid, master_seed=cfg.master_seed)
        )
        if alive_idx.size < cfg.scrublet_min_cells:
            scrublet_status = f"skipped_lt_{cfg.scrublet_min_cells}_cells"
        else:
            sub_counts = nuclear_mat[alive_idx, :].tocsr()
            sc_scores, sc_pred, scrublet_thr, scrublet_status = _run_scrublet_deterministic(
                sub_counts,
                library_uid=aligned_lib.library_uid,
                seed32=scrublet_seed32,
                expected_doublet_rate=cfg.scrublet_expected_doublet_rate,
                fallback_threshold=cfg.scrublet_fallback_threshold,
            )
            scrublet_scores[alive_idx] = sc_scores
            qc_fates[alive_idx[sc_pred]] = QC_FATE_SCRUBLET_DOUBLET

    qc_pass_mask = qc_fates == QC_FATE_PASS
    n_qc_pass = int(np.sum(qc_pass_mask))

    # Count every mutually exclusive QC fate & assert exact barcode conservation
    fate_counts: dict[str, int] = {}
    for fate_name in (
        QC_FATE_LOW_GATE_COV,
        QC_FATE_LOW_GENES,
        QC_FATE_MAD_OUTLIER,
        QC_FATE_EXTREME_STRESS,
        QC_FATE_HIGH_MT,
        QC_FATE_SCRUBLET_DOUBLET,
        QC_FATE_PASS,
    ):
        fate_counts[fate_name] = int(np.sum(qc_fates == fate_name))
    assert sum(fate_counts.values()) == n_cells, (
        f"QC barcode conservation failed for {aligned_lib.library_uid}: "
        f"{sum(fate_counts.values())} != {n_cells}"
    )

    cell_df = pd.DataFrame(
        {
            "barcode": aligned_lib.barcodes.astype(str),
            "n_genes_nuclear": n_genes_nuclear,
            "total_counts_nuclear": total_counts_nuclear,
            "pct_stress": pct_stress,
            "pct_counts_mt": pct_counts_mt,
            "scrublet_score": scrublet_scores,
            "qc_fate": qc_fates,
        }
    )

    return LibraryQCResult(
        library_uid=aligned_lib.library_uid,
        cohort_id=aligned_lib.cohort_id,
        donor_uid=aligned_lib.donor_uid,
        tissue_type=aligned_lib.tissue_type,
        lesion_uid=aligned_lib.lesion_uid,
        library_status=LIB_STATUS_OK,
        gate_axis_cov=gate_cov,
        n_gate_axis_measured=n_gate_measured,
        n_gate_axis_total=len(gate_set),
        n_raw_barcodes=n_cells,
        n_qc_pass=n_qc_pass,
        qc_fates=qc_fates,
        qc_pass_mask=qc_pass_mask,
        cell_metrics=cell_df,
        scrublet_status=scrublet_status,
        scrublet_seed32=scrublet_seed32,
        scrublet_threshold=scrublet_thr,
        stress_threshold_used=stress_thr_used,
        n_nuclear_genes_used=int(nuclear_col_idx.size),
        qc_fate_counts=fate_counts,
    )

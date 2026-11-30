"""M7 `GSE335552` Xenium H5 + `cells.parquet.gz` Spatial Colocalization with 15um Occupancy Proxy Mask.

Implements V2.7 Master Specification §3.1 item 2 & Part 06 §2.3:
1. Paired Dual-File Loading & Strict Bijective `cell_id` Alignment:
   - Reads `*_cell_feature_matrix.h5` (`feature_type == b"Gene Expression"`, verifying canonical 4-slide
     gene counts `462 / 462 / 319 / 462` and 4-slide intersection `309`).
   - Reads paired `*_cells.parquet.gz` (handling both gzip-wrapped `.parquet.gz` and raw `.parquet`
     strictly through `guarded_open` + `pyarrow.parquet`) extracting `(cell_id, x_centroid, y_centroid)`.
   - Reorders deterministically on matching sets and asserts `list(h5_cell_ids) == list(parquet_cell_ids)`;
     raises `ValueError` immediately on any missing, extra, or duplicate `cell_id`.
2. Measured-Marker ROI Naming & Normal Cholangiocyte Disclosure:
   - Checks `ALB`, `ASGR1`, `TTR` measurement -> sets `hepatocyte_roi_status = "UNESTIMABLE_NO_MARKERS"`
     when `0/3` are measured.
   - Partitions `EPCAM+_epithelial_enriched` vs `EPCAM-_ACTA2+_stromal_enriched`, explicitly emitting
     `normal_cholangiocyte_epcam_disclosure = True` on adjacent normal liver `M131N` (`NL`).
3. `15 um` Cell-Occupancy Proxy Mask & Exact `60 um` Core inside `120 um` Support Frame Geometry:
   - Tiles slide into `150 um x 150 um` grid (`[0, 150]^2` local coordinates).
   - Defines `cell_occupancy_proxy_mask_15um` (`10 x 10` subgrids per tile; occupied iff `>= 1` QC-pass cell).
   - Central sender core strictly `[45, 105]^2 um` (`60 x 60 um`) whose `30 um` disk lies mathematically
     inside central `[15, 135]^2 um` (`120 x 120 um`) support frame (`8 x 8 = 64` subgrids).
   - Keeps ONLY tiles with `100%` (`64/64`) support-frame proxy mask coverage AND `>= 5` receiver cells.
4. Explicit Self-Exclusion (`cell_id(r) != cell_id(s)`) & Disjoint-Subpop Tile-Swap Permutation:
   - Neighborhood `N_30(s) = {r in G_recv : cell_id(r) != cell_id(s) and ||x_r - x_s||_2 <= 30 um}`.
   - Stratified rigid tile receiver-field permutation (`EPCAM+` proportion tertile x receiver-count tertile;
     only strata with `>= 8` tiles permuted via `make_numpy_rng("xenium_perm", slide_id, axis_id)`,
     `B = 1,000`, `p = (b + 1) / 1001`, across-slide BH) executes STRICTLY for disjoint subpopulations
     (`G_send cap G_recv == empty`).
   - Overlapping, homotypic, or nested pairs (e.g. `Macrophage_Core` vs `All_Myeloid`, `All_Myeloid` vs
     `All_Myeloid`) are REFUSED tile permutation and routed EXCLUSIVELY to
     `homotypic_or_nested_descriptive_ring_summary.csv` (`0 <= d <= 30 um` vs `30 < d <= 100 um`,
     explicitly excluding self `r != s`, NO tile-swap p-value!).
- ZERO eager module-level file reads; ZERO bare `open()`; ZERO `.read_text()`/`.write_text()`.
"""

from __future__ import annotations

import gzip
import io
import math
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import scipy.sparse as sp
from scipy.spatial import cKDTree

from crlm_v2.biology.subpop_spec import (
    CANONICAL_LINEAGES,
    CANONICAL_SUBPOP_ENUMS,
    LINEAGE_ALL_ENUM,
    SUBPOP_MEASURABLE,
)
from crlm_v2.infra.determinism import make_numpy_rng
from crlm_v2.infra.firewall import guarded_open, validate_path_access
from crlm_v2.mechanism.pathway_enrichment import benjamini_hochberg_full_family
from crlm_v2.qc.kleene_predicates import (
    KleeneTruth,
    MarkerScoreResult,
    evaluate_predicate_spec,
    evaluate_subpop_gates_kleene,
    kleene_all_vec,
    score_marker_set,
)


CELL_OCCUPANCY_PROXY_MASK_NAME: str = "cell_occupancy_proxy_mask_15um"
PROXY_MASK_SCOPE_DISCLAIMER: str = (
    "Occupancy verified strictly via 15 um coarse cell-occupancy proxy mask (cell_occupancy_proxy_mask_15um); "
    "does NOT claim absence of microscopic necrosis/empty voids without co-registered H&E/IMC histology masks."
)
HEPATOCYTE_MARKERS: Tuple[str, ...] = ("ALB", "ASGR1", "TTR")
HEPATOCYTE_ROI_UNESTIMABLE: str = "UNESTIMABLE_NO_MARKERS"
EPCAM_ROI_LABEL: str = "EPCAM+_epithelial_enriched"
STROMAL_ROI_LABEL: str = "EPCAM-_ACTA2+_stromal_enriched"
OTHER_ROI_LABEL: str = "other_or_double_negative"
NORMAL_CHOLANGIOCYTE_DISCLOSURE_TEXT: str = (
    "Adjacent normal liver (M131N / NL) natively expresses EPCAM in normal cholangiocytes/biliary epithelium; "
    "EPCAM+_epithelial_enriched MUST NOT be interpreted as tumor epithelium."
)

TILE_SIZE_UM: float = 150.0
PROXY_SUBGRID_UM: float = 15.0
SUBGRIDS_PER_SIDE: int = 10
SUPPORT_SUBGRID_START: int = 1  # [15, 135) um -> indices 1..8 (8 x 8 = 64 subgrids)
SUPPORT_SUBGRID_END: int = 9
SUPPORT_FRAME_MIN_UM: float = 15.0
SUPPORT_FRAME_MAX_UM: float = 135.0
SUPPORT_FRAME_REQUIRED_SUBGRIDS: int = 64
SENDER_CORE_MIN_UM: float = 45.0
SENDER_CORE_MAX_UM: float = 105.0
NEIGHBORHOOD_RADIUS_UM: float = 30.0
OUTER_RING_RADIUS_UM: float = 100.0
MIN_RECEIVER_CELLS_PER_TILE: int = 5
MIN_INTERIOR_SENDERS: int = 20
MIN_TILES_PER_STRATUM: int = 8
SPATIAL_PERM_DEFAULT_REPS: int = 1000

CANONICAL_GSE335552_SLIDES: Mapping[str, Mapping[str, Any]] = {
    "GSM9815454_tumor1_M242T": {"donor": "M242", "tissue": "LM", "expected_n_genes": 462},
    "GSM9815455_tumor2_M131T": {"donor": "M131", "tissue": "LM", "expected_n_genes": 462},
    "GSM9815456_tumor3_M397T": {"donor": "M397", "tissue": "LM", "expected_n_genes": 319},
    "GSM9815457_AdjNormal_M131N": {"donor": "M131", "tissue": "NL", "expected_n_genes": 462},
}
CANONICAL_GSE335552_SHARED_GENES: int = 309

_SUBPOP_TO_LINEAGE: Dict[str, str] = {
    sp_enum: lin
    for lin, enums in CANONICAL_SUBPOP_ENUMS.items()
    for sp_enum in enums
}


def _decode_str_array(arr: np.ndarray) -> np.ndarray:
    out: List[str] = []
    for item in arr:
        if isinstance(item, (bytes, np.bytes_)):
            out.append(item.decode("utf-8"))
        else:
            out.append(str(item))
    return np.asarray(out, dtype=object)


@dataclass
class XeniumSlideData:
    """Strictly aligned paired Xenium `.h5` counts + `cells.parquet.gz` micron coordinates."""

    slide_id: str
    donor_id: str
    tissue_type: str  # "LM" | "NL"
    cell_ids: np.ndarray  # (n_cells,) str object, bijectively aligned H5 == Parquet
    x_centroid: np.ndarray  # (n_cells,) float64 microns
    y_centroid: np.ndarray  # (n_cells,) float64 microns
    genes: np.ndarray  # (n_genes,) str object ("Gene Expression" only)
    gene_ids: np.ndarray  # (n_genes,) str object
    matrix: sp.csr_matrix  # (n_cells, n_genes) non-negative counts
    measured_genes: FrozenSet[str]
    qc_pass_mask: np.ndarray  # (n_cells,) bool
    h5_path: str
    parquet_path: str
    was_reordered_to_align: bool

    @property
    def n_cells(self) -> int:
        return int(self.matrix.shape[0])

    @property
    def n_genes(self) -> int:
        return int(self.matrix.shape[1])


def _read_parquet_table_guarded(
    parquet_path: Path,
    *,
    stage: str,
    repo_root: Optional[Path] = None,
) -> pa.Table:
    """Read `.parquet` or gzip-wrapped `.parquet.gz` strictly via `guarded_open`."""
    with guarded_open(parquet_path, "rb", stage=stage, repo_root=repo_root, compute_sha256=True) as fh:
        raw_bytes = fh.read()
    if len(raw_bytes) >= 2 and raw_bytes[:2] == b"\x1f\x8b":
        with gzip.GzipFile(fileobj=io.BytesIO(raw_bytes), mode="rb") as gz:
            pq_bytes = gz.read()
        return pq.read_table(pa.BufferReader(pq_bytes))
    return pq.read_table(pa.BufferReader(raw_bytes))


def load_aligned_xenium_slide(
    *,
    slide_id: str,
    h5_path: str | Path,
    cells_parquet_path: str | Path,
    donor_id: str = "",
    tissue_type: str = "LM",
    stage: str = "M7_M8",
    repo_root: Optional[Path] = None,
    min_total_counts: float = 1.0,
    min_genes_detected: int = 1,
) -> XeniumSlideData:
    """Load paired Xenium `.h5` (`feature_type == b'Gene Expression'`) & `cells.parquet.gz` with strict bijective alignment."""
    h5_p = Path(h5_path)
    pq_p = Path(cells_parquet_path)

    # Enforce firewall BEFORE touching HDF5 C library
    resolved_h5 = validate_path_access(
        h5_p, stage=stage, mode="rb", repo_root=repo_root, compute_sha256=True
    )
    with h5py.File(resolved_h5, "r") as hf:
        if "matrix" not in hf:
            raise ValueError(f"Xenium H5 missing 'matrix' group: {resolved_h5}")
        grp = hf["matrix"]
        data = grp["data"][:]
        indices = grp["indices"][:]
        indptr = grp["indptr"][:]
        shape = tuple(int(x) for x in grp["shape"][:])
        h5_barcodes = _decode_str_array(grp["barcodes"][:])

        fgrp = grp["features"]
        raw_gene_ids = _decode_str_array(fgrp["id"][:])
        raw_gene_names = _decode_str_array(fgrp["name"][:]) if "name" in fgrp else raw_gene_ids.copy()
        if "feature_type" not in fgrp:
            raise ValueError(f"Xenium H5 missing 'matrix/features/feature_type': {resolved_h5}")
        raw_ftypes = fgrp["feature_type"][:]

    # Filter strictly to feature_type == b"Gene Expression" (accepting bytes or str HDF5 encoding)
    keep_mask = np.asarray(
        [
            (ft == b"Gene Expression")
            if isinstance(ft, (bytes, np.bytes_))
            else (str(ft) == "Gene Expression")
            for ft in raw_ftypes
        ],
        dtype=bool,
    )
    if not np.any(keep_mask):
        raise ValueError(f"Xenium H5 contains 0 'Gene Expression' features: {resolved_h5}")

    mat_csc = sp.csc_matrix((data, indices, indptr), shape=shape)
    mat_csr = mat_csc.T.tocsr()
    if mat_csr.shape[0] != len(h5_barcodes):
        raise ValueError(
            f"Xenium H5 n_cells ({mat_csr.shape[0]}) != len(barcodes) ({len(h5_barcodes)}) in {resolved_h5}"
        )

    keep_idx = np.flatnonzero(keep_mask)
    mat_csr = mat_csr[:, keep_idx].tocsr()
    if mat_csr.nnz > 0 and (np.any(mat_csr.data < 0) or not np.all(np.isfinite(mat_csr.data))):
        raise ValueError(f"Xenium H5 contains negative or non-finite expression counts: {resolved_h5}")
    genes = raw_gene_names[keep_idx]
    gene_ids = raw_gene_ids[keep_idx]

    # Check duplicate barcodes in H5
    h5_id_list = [str(b) for b in h5_barcodes.tolist()]
    if len(set(h5_id_list)) != len(h5_id_list):
        raise ValueError(f"Duplicate cell_id entries in Xenium H5 barcodes for slide '{slide_id}'.")

    # Read paired cells.parquet.gz via guarded_open
    tbl = _read_parquet_table_guarded(pq_p, stage=stage, repo_root=repo_root)
    pq_df = tbl.to_pandas()
    req_cols = {"cell_id", "x_centroid", "y_centroid"}
    miss_cols = sorted(req_cols - set(pq_df.columns))
    if miss_cols:
        raise ValueError(
            f"Xenium cells parquet missing required columns {miss_cols}: {pq_p}"
        )

    pq_raw_ids = pq_df["cell_id"].to_numpy()
    pq_id_list = [
        x.decode("utf-8") if isinstance(x, (bytes, np.bytes_)) else str(x)
        for x in pq_raw_ids.tolist()
    ]
    if len(set(pq_id_list)) != len(pq_id_list):
        raise ValueError(f"Duplicate cell_id entries in cells parquet for slide '{slide_id}'.")

    # Strict bijective set equality check
    h5_set = set(h5_id_list)
    pq_set = set(pq_id_list)
    if h5_set != pq_set:
        missing_in_pq = sorted(h5_set - pq_set)
        extra_in_pq = sorted(pq_set - h5_set)
        raise ValueError(
            f"Bijective cell_id alignment FAILED for slide '{slide_id}': "
            f"missing_in_parquet={len(missing_in_pq)} (sample={missing_in_pq[:5]}), "
            f"extra_in_parquet={len(extra_in_pq)} (sample={extra_in_pq[:5]})."
        )

    was_reordered = h5_id_list != pq_id_list
    pq_pos = {cid: idx for idx, cid in enumerate(pq_id_list)}
    reorder_idx = np.asarray([pq_pos[cid] for cid in h5_id_list], dtype=np.int64)

    aligned_pq_ids = [pq_id_list[i] for i in reorder_idx]
    if h5_id_list != aligned_pq_ids:  # pragma: no cover - strict bijective invariant
        raise ValueError(f"Post-reorder bijective alignment assertion failed on slide '{slide_id}'.")

    x_coord = pd.to_numeric(pq_df["x_centroid"], errors="coerce").to_numpy(dtype=np.float64)[reorder_idx]
    y_coord = pd.to_numeric(pq_df["y_centroid"], errors="coerce").to_numpy(dtype=np.float64)[reorder_idx]
    if not (np.all(np.isfinite(x_coord)) and np.all(np.isfinite(y_coord))):
        raise ValueError(f"Non-finite (x_centroid, y_centroid) coordinates in slide '{slide_id}'.")

    # QC-pass mask on targeted Xenium panel
    row_sums = np.asarray(mat_csr.sum(axis=1), dtype=np.float64).ravel()
    row_nnz = np.diff(mat_csr.indptr)
    if mat_csr.nnz > 0 and np.any(mat_csr.data <= 0):
        genes_det = np.asarray((mat_csr > 0).sum(axis=1)).ravel()
    else:
        genes_det = row_nnz
    qc_pass = (row_sums >= float(min_total_counts)) & (genes_det >= int(min_genes_detected))

    return XeniumSlideData(
        slide_id=str(slide_id),
        donor_id=str(donor_id),
        tissue_type=str(tissue_type),
        cell_ids=np.asarray(h5_id_list, dtype=object),
        x_centroid=x_coord,
        y_centroid=y_coord,
        genes=genes,
        gene_ids=gene_ids,
        matrix=mat_csr,
        measured_genes=frozenset(str(g) for g in genes.tolist()),
        qc_pass_mask=qc_pass.astype(bool),
        h5_path=str(resolved_h5),
        parquet_path=str(pq_p.resolve()),
        was_reordered_to_align=bool(was_reordered),
    )


def verify_gse335552_panel_contract(slides: Sequence[XeniumSlideData]) -> Dict[str, Any]:
    """Verify exact 4-slide `GSE335552` gene counts (`462 / 462 / 319 / 462`) and `309`-gene intersection."""
    expected_ids = set(CANONICAL_GSE335552_SLIDES.keys())
    if len(slides) != len(expected_ids):
        raise ValueError(
            f"GSE335552 panel contract requires exactly {len(expected_ids)} slides; got {len(slides)}."
        )
    slide_ids = [str(s.slide_id) for s in slides]
    if len(set(slide_ids)) != len(slide_ids):
        raise ValueError(f"GSE335552 panel contract received duplicate slide_id entries: {slide_ids}")
    by_id = {str(s.slide_id): s for s in slides}
    missing_slides = sorted(expected_ids - set(by_id.keys()))
    extra_slides = sorted(set(by_id.keys()) - expected_ids)
    if missing_slides or extra_slides:
        raise ValueError(
            f"GSE335552 slide set mismatch: missing={missing_slides}, unexpected={extra_slides}."
        )

    per_slide_counts: Dict[str, int] = {}
    shared: Optional[set[str]] = None
    for sid, spec in sorted(CANONICAL_GSE335552_SLIDES.items()):
        sl = by_id[sid]
        n_g = sl.n_genes
        exp_g = int(spec["expected_n_genes"])
        if n_g != exp_g:
            raise ValueError(
                f"GSE335552 slide '{sid}' gene count mismatch: observed={n_g}, expected={exp_g}."
            )
        per_slide_counts[sid] = n_g
        gset = set(sl.measured_genes)
        shared = gset if shared is None else (shared & gset)

    shared_sorted = sorted(shared or ())
    if len(shared_sorted) != CANONICAL_GSE335552_SHARED_GENES:
        raise ValueError(
            f"GSE335552 4-slide shared panel intersection mismatch: "
            f"observed={len(shared_sorted)}, expected={CANONICAL_GSE335552_SHARED_GENES}."
        )
    return {
        "per_slide_gene_counts": per_slide_counts,
        "shared_panel_intersection_count": len(shared_sorted),
        "shared_panel_genes": shared_sorted,
    }


def compute_slide_log1p_cp10k(
    slide: XeniumSlideData,
    *,
    scale_factor: float = 10000.0,
) -> sp.csr_matrix:
    """Compute per-cell `log1p(1e4 * c / L_c)` over the slide's measured Gene Expression panel."""
    mat = slide.matrix.astype(np.float64, copy=True).tocsr()
    row_sums = np.asarray(mat.sum(axis=1), dtype=np.float64).ravel()
    inv_scale = np.zeros_like(row_sums)
    pos = row_sums > 0.0
    inv_scale[pos] = float(scale_factor) / row_sums[pos]
    if mat.nnz > 0:
        row_nnz = np.diff(mat.indptr)
        mat.data *= np.repeat(inv_scale, row_nnz)
        np.log1p(mat.data, out=mat.data)
    return mat


@dataclass(frozen=True)
class XeniumROIPartition:
    """Measured-marker ROI partition & mandatory hepatocyte / normal-cholangiocyte disclosures."""

    slide_id: str
    tissue_type: str
    hepatocyte_markers_measured: Dict[str, bool]
    n_hepatocyte_markers_measured: int
    hepatocyte_roi_status: str  # UNESTIMABLE_NO_MARKERS when 0/3
    epcam_measured: bool
    acta2_measured: bool
    epcam_region_label: str  # EPCAM+_epithelial_enriched
    stromal_region_label: str  # EPCAM-_ACTA2+_stromal_enriched
    normal_cholangiocyte_epcam_disclosure: bool
    disclosure_note: str
    epcam_pos_mask: np.ndarray  # (n_cells,) bool
    stromal_mask: np.ndarray  # (n_cells,) bool
    roi_labels: np.ndarray  # (n_cells,) object
    n_epcam_pos: int
    n_stromal: int
    n_other: int

    def to_metadata_dict(self) -> Dict[str, Any]:
        return {
            "slide_id": self.slide_id,
            "tissue_type": self.tissue_type,
            "hepatocyte_markers_measured": dict(self.hepatocyte_markers_measured),
            "n_hepatocyte_markers_measured": int(self.n_hepatocyte_markers_measured),
            "hepatocyte_roi_status": self.hepatocyte_roi_status,
            "epcam_measured": bool(self.epcam_measured),
            "acta2_measured": bool(self.acta2_measured),
            "epcam_region_label": self.epcam_region_label,
            "stromal_region_label": self.stromal_region_label,
            "normal_cholangiocyte_epcam_disclosure": bool(self.normal_cholangiocyte_epcam_disclosure),
            "disclosure_note": self.disclosure_note,
            "n_epcam_pos": int(self.n_epcam_pos),
            "n_stromal": int(self.n_stromal),
            "n_other": int(self.n_other),
        }


def partition_xenium_measured_rois(
    slide: XeniumSlideData,
    *,
    epcam_min_count: float = 1.0,
    acta2_min_count: float = 1.0,
) -> XeniumROIPartition:
    """Partition slide ROIs strictly by measured markers (`EPCAM`, `ACTA2`) & verify `ALB/ASGR1/TTR` status."""
    hep_meas = {g: (g in slide.measured_genes) for g in HEPATOCYTE_MARKERS}
    n_hep = sum(1 for v in hep_meas.values() if v)
    hep_status = HEPATOCYTE_ROI_UNESTIMABLE if n_hep == 0 else f"PARTIAL_OR_FULL_MEASURED_{n_hep}_OF_3"

    g2i = {str(g): i for i, g in enumerate(slide.genes.tolist())}
    has_epcam = "EPCAM" in g2i
    has_acta2 = "ACTA2" in g2i

    n_cells = slide.n_cells
    epcam_pos = np.zeros(n_cells, dtype=bool)
    acta2_pos = np.zeros(n_cells, dtype=bool)
    if has_epcam:
        col_ep = slide.matrix[:, g2i["EPCAM"]].toarray().ravel().astype(np.float64)
        epcam_pos = slide.qc_pass_mask & (col_ep >= float(epcam_min_count))
    if has_acta2:
        col_ac = slide.matrix[:, g2i["ACTA2"]].toarray().ravel().astype(np.float64)
        acta2_pos = slide.qc_pass_mask & (col_ac >= float(acta2_min_count))

    # Require BOTH EPCAM and ACTA2 to be measured before calling definite `EPCAM-_ACTA2+` stromal cells!
    stromal_mask = (
        (slide.qc_pass_mask & (~epcam_pos) & acta2_pos)
        if (has_epcam and has_acta2)
        else np.zeros(n_cells, dtype=bool)
    )
    epcam_label_eff = EPCAM_ROI_LABEL if has_epcam else "UNESTIMABLE_EPCAM_UNMEASURED"
    stromal_label_eff = STROMAL_ROI_LABEL if (has_epcam and has_acta2) else "UNESTIMABLE_EPCAM_OR_ACTA2_UNMEASURED"
    labels = np.full(n_cells, OTHER_ROI_LABEL, dtype=object)
    if has_epcam:
        labels[epcam_pos] = epcam_label_eff
    if has_epcam and has_acta2:
        labels[stromal_mask] = stromal_label_eff

    is_normal_liver = (
        str(slide.tissue_type).upper() == "NL"
        or "M131N" in str(slide.slide_id)
        or "AdjNormal" in str(slide.slide_id)
    )
    disclosure_note = (
        NORMAL_CHOLANGIOCYTE_DISCLOSURE_TEXT
        if is_normal_liver
        else "EPCAM+_epithelial_enriched named strictly by measured EPCAM marker status."
    )

    return XeniumROIPartition(
        slide_id=slide.slide_id,
        tissue_type=slide.tissue_type,
        hepatocyte_markers_measured=hep_meas,
        n_hepatocyte_markers_measured=int(n_hep),
        hepatocyte_roi_status=hep_status,
        epcam_measured=has_epcam,
        acta2_measured=has_acta2,
        epcam_region_label=epcam_label_eff,
        stromal_region_label=stromal_label_eff,
        normal_cholangiocyte_epcam_disclosure=bool(is_normal_liver),
        disclosure_note=disclosure_note,
        epcam_pos_mask=epcam_pos,
        stromal_mask=stromal_mask,
        roi_labels=labels,
        n_epcam_pos=int(np.sum(epcam_pos)),
        n_stromal=int(np.sum(stromal_mask)),
        n_other=int(np.sum(slide.qc_pass_mask & (~epcam_pos) & (~stromal_mask))),
    )


@dataclass(frozen=True)
class TileProxyMaskInfo:
    """Per-`150 um x 150 um` tile summary under `cell_occupancy_proxy_mask_15um`."""

    tile_key: Tuple[int, int]
    origin_x: float
    origin_y: float
    n_qc_cells: int
    n_support_subgrids_occupied: int  # out of 64 (8 x 8 inside [15, 135]^2)
    support_coverage_fraction: float  # 1.0 iff 64/64 occupied
    passes_support_proxy_mask: bool
    epcam_pos_proportion: float
    qc_cell_indices: np.ndarray  # global cell indices in this tile


def compute_tile_occupancy_proxy_mask(
    *,
    x_centroid: np.ndarray,
    y_centroid: np.ndarray,
    qc_pass_mask: np.ndarray,
    epcam_pos_mask: Optional[np.ndarray] = None,
    tile_size_um: float = TILE_SIZE_UM,
    subgrid_um: float = PROXY_SUBGRID_UM,
) -> Tuple[Dict[Tuple[int, int], TileProxyMaskInfo], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Partition slide into `150 um` tiles and evaluate `cell_occupancy_proxy_mask_15um` (`64/64` in `[15, 135]^2`)."""
    x = np.asarray(x_centroid, dtype=np.float64)
    y = np.asarray(y_centroid, dtype=np.float64)
    qc = np.asarray(qc_pass_mask, dtype=bool)
    ep = np.zeros_like(qc) if epcam_pos_mask is None else np.asarray(epcam_pos_mask, dtype=bool)

    tile_ix = np.floor(x / float(tile_size_um)).astype(np.int64)
    tile_iy = np.floor(y / float(tile_size_um)).astype(np.int64)
    local_x = x - tile_ix.astype(np.float64) * float(tile_size_um)
    local_y = y - tile_iy.astype(np.float64) * float(tile_size_um)

    n_sub = int(round(float(tile_size_um) / float(subgrid_um)))
    sub_ix = np.clip(np.floor(local_x / float(subgrid_um)).astype(np.int64), 0, n_sub - 1)
    sub_iy = np.clip(np.floor(local_y / float(subgrid_um)).astype(np.int64), 0, n_sub - 1)

    qc_indices = np.flatnonzero(qc)
    cells_by_tile: Dict[Tuple[int, int], List[int]] = {}
    for idx in qc_indices.tolist():
        key = (int(tile_ix[idx]), int(tile_iy[idx]))
        cells_by_tile.setdefault(key, []).append(idx)

    tiles: Dict[Tuple[int, int], TileProxyMaskInfo] = {}
    for key in sorted(cells_by_tile.keys()):
        c_arr = np.asarray(cells_by_tile[key], dtype=np.int64)
        occ = np.zeros((n_sub, n_sub), dtype=bool)
        occ[sub_ix[c_arr], sub_iy[c_arr]] = True
        support_occ = occ[SUPPORT_SUBGRID_START:SUPPORT_SUBGRID_END, SUPPORT_SUBGRID_START:SUPPORT_SUBGRID_END]
        n_sup = int(np.sum(support_occ))
        cov = float(n_sup) / float(SUPPORT_FRAME_REQUIRED_SUBGRIDS)
        ep_prop = float(np.mean(ep[c_arr])) if c_arr.size > 0 else 0.0
        tiles[key] = TileProxyMaskInfo(
            tile_key=key,
            origin_x=float(key[0]) * float(tile_size_um),
            origin_y=float(key[1]) * float(tile_size_um),
            n_qc_cells=int(c_arr.size),
            n_support_subgrids_occupied=n_sup,
            support_coverage_fraction=cov,
            passes_support_proxy_mask=bool(n_sup == SUPPORT_FRAME_REQUIRED_SUBGRIDS),
            epcam_pos_proportion=ep_prop,
            qc_cell_indices=c_arr,
        )

    return tiles, tile_ix, tile_iy, local_x, local_y


def classify_structural_subpop_scope(
    sender_subpop: str,
    receiver_subpop: str,
) -> Tuple[bool, str]:
    """Classify structural disjointness (`True` unless same-subpop homotypic or same-lineage `All_<Lineage>` nested)."""
    if str(sender_subpop) == str(receiver_subpop):
        return False, "HOMOTYPIC_SAME_SUBPOP"

    s_lin = _SUBPOP_TO_LINEAGE.get(str(sender_subpop))
    r_lin = _SUBPOP_TO_LINEAGE.get(str(receiver_subpop))
    if s_lin is not None and r_lin is not None and s_lin == r_lin:
        all_enum = LINEAGE_ALL_ENUM[s_lin]
        if str(sender_subpop) == all_enum or str(receiver_subpop) == all_enum:
            return False, "NESTED_PARENT_CHILD_SAME_LINEAGE"

    return True, "STRICTLY_DISJOINT"


def check_subpop_disjointness(
    *,
    sender_subpop: str,
    receiver_subpop: str,
    sender_cell_ids: Sequence[str] | np.ndarray,
    receiver_cell_ids: Sequence[str] | np.ndarray,
) -> Tuple[bool, str, int]:
    """Verify strict disjointness (`G_send cap G_recv == empty`) structurally AND empirically."""
    s_set = set(str(c) for c in sender_cell_ids)
    r_set = set(str(c) for c in receiver_cell_ids)
    n_overlap = len(s_set & r_set)

    struct_disjoint, struct_reason = classify_structural_subpop_scope(sender_subpop, receiver_subpop)
    if not struct_disjoint:
        return False, struct_reason, n_overlap

    if n_overlap > 0:
        return False, "EMPIRICAL_CELL_ID_OVERLAP", n_overlap

    return True, "STRICTLY_DISJOINT", 0


def _assign_tertiles(values: np.ndarray) -> np.ndarray:
    """Assign deterministic tertiles `{0, 1, 2}` safely even under ties or constant arrays."""
    v = np.asarray(values, dtype=np.float64)
    n = int(v.size)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    uniq = np.unique(v)
    if uniq.size <= 1:
        return np.zeros(n, dtype=np.int64)
    if uniq.size <= 3:
        lookup = {val: i for i, val in enumerate(uniq.tolist())}
        return np.asarray([lookup[val] for val in v.tolist()], dtype=np.int64)
    q1, q2 = np.quantile(v, [1.0 / 3.0, 2.0 / 3.0])
    bins = np.zeros(n, dtype=np.int64)
    bins[v > q1] = 1
    bins[v > q2] = 2
    return bins


def compute_self_excluded_r30(
    *,
    sender_coords: np.ndarray,
    sender_cell_ids: np.ndarray,
    receiver_coords: np.ndarray,
    receiver_cell_ids: np.ndarray,
    receiver_expr: np.ndarray,
    radius_um: float = NEIGHBORHOOD_RADIUS_UM,
    min_radius_excl_um: Optional[float] = None,
    recv_tree: Optional[cKDTree] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-sender mean receiver expression in neighborhood strictly excluding `cell_id(r) == cell_id(s)`."""
    n_s = int(sender_coords.shape[0])
    r_mean = np.zeros(n_s, dtype=np.float64)
    n_nbr = np.zeros(n_s, dtype=np.int64)
    if n_s == 0 or receiver_coords.shape[0] == 0:
        return r_mean, n_nbr

    r_max = float(radius_um)
    r_min = None if min_radius_excl_um is None else float(min_radius_excl_um)
    tree = recv_tree if recv_tree is not None else cKDTree(receiver_coords)
    nbr_lists = tree.query_ball_point(sender_coords, r=r_max)

    for i in range(n_s):
        cand = nbr_lists[i]
        if not cand:
            continue
        s_cid = sender_cell_ids[i]
        sx = float(sender_coords[i, 0])
        sy = float(sender_coords[i, 1])
        valid_j: List[int] = []
        for j in cand:
            if receiver_cell_ids[j] == s_cid:
                continue
            dist = math.hypot(float(receiver_coords[j, 0]) - sx, float(receiver_coords[j, 1]) - sy)
            if dist > r_max:
                continue
            if r_min is not None and dist <= r_min:
                continue
            valid_j.append(j)
        if valid_j:
            n_nbr[i] = len(valid_j)
            r_mean[i] = float(np.mean(receiver_expr[valid_j], dtype=np.float64))
    return r_mean, n_nbr


_compute_self_excluded_r30 = compute_self_excluded_r30


def _extract_complex_cell_expression(
    norm_matrix: sp.csr_matrix,
    gene_to_idx: Mapping[str, int],
    genes_tuple: Sequence[str],
) -> np.ndarray:
    """Compute per-cell complex expression `min_{g in complex} x_{c,g}`."""
    cols = [gene_to_idx[g] for g in genes_tuple]
    if len(cols) == 1:
        return norm_matrix[:, cols[0]].toarray().ravel().astype(np.float64)
    sub = norm_matrix[:, cols].toarray().astype(np.float64)
    return np.min(sub, axis=1)


@dataclass(frozen=True)
class XeniumSpatialAxisResult:
    """Result of disjoint-subpop `GSE335552` Xenium tile-swap spatial colocalization test."""

    slide_id: str
    donor_id: str
    tissue_type: str
    axis_id: str
    sender_subpop: str
    receiver_subpop: str
    ligand_genes: Tuple[str, ...]
    receptor_genes: Tuple[str, ...]
    proxy_mask_name: str
    proxy_mask_disclaimer: str
    subpops_disjoint: bool
    disjoint_reason: str
    routing: str  # DISJOINT_TILE_PERMUTATION | HOMOTYPIC_OR_NESTED_DESCRIPTIVE_RING_ONLY
    status: str
    tile_permutation_executed: bool
    n_tiles_total: int
    n_tiles_proxy_covered_64_of_64: int
    n_tiles_eligible_pool: int
    n_strata_ge_8_tiles: int
    n_tiles_in_permutable_strata: int
    n_interior_senders: int
    t_sp_obs: float
    perm_mean: float
    perm_sd: float
    n_perm: int
    n_perm_ge_obs: int
    p_value_mc: float
    fdr_bh: float = float("nan")
    n_interior_senders_all_eligible: int = 0
    t_sp_all_eligible_descriptive: float = float("nan")
    hepatocyte_roi_status: str = HEPATOCYTE_ROI_UNESTIMABLE
    epcam_region_label: str = EPCAM_ROI_LABEL
    normal_cholangiocyte_epcam_disclosure: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "slide_id": self.slide_id,
            "donor_id": self.donor_id,
            "tissue_type": self.tissue_type,
            "axis_id": self.axis_id,
            "sender_subpop": self.sender_subpop,
            "receiver_subpop": self.receiver_subpop,
            "ligand_genes": "+".join(self.ligand_genes),
            "receptor_genes": "+".join(self.receptor_genes),
            "proxy_mask_name": self.proxy_mask_name,
            "proxy_mask_disclaimer": self.proxy_mask_disclaimer,
            "subpops_disjoint": bool(self.subpops_disjoint),
            "disjoint_reason": self.disjoint_reason,
            "routing": self.routing,
            "status": self.status,
            "tile_permutation_executed": bool(self.tile_permutation_executed),
            "n_tiles_total": int(self.n_tiles_total),
            "n_tiles_proxy_covered_64_of_64": int(self.n_tiles_proxy_covered_64_of_64),
            "n_tiles_eligible_pool": int(self.n_tiles_eligible_pool),
            "n_strata_ge_8_tiles": int(self.n_strata_ge_8_tiles),
            "n_tiles_in_permutable_strata": int(self.n_tiles_in_permutable_strata),
            "n_interior_senders": int(self.n_interior_senders),
            "n_interior_senders_all_eligible": int(self.n_interior_senders_all_eligible),
            "t_sp_obs": float(self.t_sp_obs),
            "t_sp_all_eligible_descriptive": float(self.t_sp_all_eligible_descriptive),
            "perm_mean": float(self.perm_mean),
            "perm_sd": float(self.perm_sd),
            "n_perm": int(self.n_perm),
            "n_perm_ge_obs": int(self.n_perm_ge_obs),
            "p_value_mc": float(self.p_value_mc),
            "fdr_bh": float(self.fdr_bh),
            "hepatocyte_roi_status": self.hepatocyte_roi_status,
            "epcam_region_label": self.epcam_region_label,
            "normal_cholangiocyte_epcam_disclosure": bool(self.normal_cholangiocyte_epcam_disclosure),
        }


XENIUM_DISJOINT_TABLE_COLUMNS: Tuple[str, ...] = (
    "slide_id",
    "donor_id",
    "tissue_type",
    "axis_id",
    "sender_subpop",
    "receiver_subpop",
    "ligand_genes",
    "receptor_genes",
    "proxy_mask_name",
    "proxy_mask_disclaimer",
    "subpops_disjoint",
    "disjoint_reason",
    "routing",
    "status",
    "tile_permutation_executed",
    "n_tiles_total",
    "n_tiles_proxy_covered_64_of_64",
    "n_tiles_eligible_pool",
    "n_strata_ge_8_tiles",
    "n_tiles_in_permutable_strata",
    "n_interior_senders",
    "n_interior_senders_all_eligible",
    "t_sp_obs",
    "t_sp_all_eligible_descriptive",
    "perm_mean",
    "perm_sd",
    "n_perm",
    "n_perm_ge_obs",
    "p_value_mc",
    "fdr_bh",
    "hepatocyte_roi_status",
    "epcam_region_label",
    "normal_cholangiocyte_epcam_disclosure",
)


@dataclass(frozen=True)
class XeniumHomotypicRingSummary:
    """Descriptive self-excluded ring summary (`0 < d <= 30` vs `30 < d <= 100 um`) for overlapping/homotypic pairs."""

    slide_id: str
    donor_id: str
    tissue_type: str
    axis_id: str
    sender_subpop: str
    receiver_subpop: str
    ligand_genes: Tuple[str, ...]
    receptor_genes: Tuple[str, ...]
    disjoint_reason: str
    n_overlap_cells: int
    proxy_mask_name: str
    n_interior_senders: int
    mean_inner_r30_excl_self: float
    mean_outer_r30_100_excl_self: float
    t_inner_0_30_excl_self: float
    t_outer_30_100_excl_self: float
    delta_inner_minus_outer: float
    mean_inner_neighbors: float
    mean_outer_neighbors: float
    status: str = "HOMOTYPIC_OR_NESTED_DESCRIPTIVE_RING_ONLY"
    tile_permutation_executed: bool = False
    p_value_omitted_by_protocol: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "slide_id": self.slide_id,
            "donor_id": self.donor_id,
            "tissue_type": self.tissue_type,
            "axis_id": self.axis_id,
            "sender_subpop": self.sender_subpop,
            "receiver_subpop": self.receiver_subpop,
            "ligand_genes": "+".join(self.ligand_genes),
            "receptor_genes": "+".join(self.receptor_genes),
            "disjoint_reason": self.disjoint_reason,
            "status": self.status,
            "n_overlap_cells": int(self.n_overlap_cells),
            "proxy_mask_name": self.proxy_mask_name,
            "n_interior_senders": int(self.n_interior_senders),
            "mean_inner_r30_excl_self": float(self.mean_inner_r30_excl_self),
            "mean_outer_r30_100_excl_self": float(self.mean_outer_r30_100_excl_self),
            "t_inner_0_30_excl_self": float(self.t_inner_0_30_excl_self),
            "t_outer_30_100_excl_self": float(self.t_outer_30_100_excl_self),
            "delta_inner_minus_outer": float(self.delta_inner_minus_outer),
            "mean_inner_neighbors": float(self.mean_inner_neighbors),
            "mean_outer_neighbors": float(self.mean_outer_neighbors),
            "tile_permutation_executed": False,
            "p_value_omitted_by_protocol": True,
        }


XENIUM_HOMOTYPIC_RING_COLUMNS: Tuple[str, ...] = (
    "slide_id",
    "donor_id",
    "tissue_type",
    "axis_id",
    "sender_subpop",
    "receiver_subpop",
    "ligand_genes",
    "receptor_genes",
    "disjoint_reason",
    "status",
    "n_overlap_cells",
    "proxy_mask_name",
    "n_interior_senders",
    "mean_inner_r30_excl_self",
    "mean_outer_r30_100_excl_self",
    "t_inner_0_30_excl_self",
    "t_outer_30_100_excl_self",
    "delta_inner_minus_outer",
    "mean_inner_neighbors",
    "mean_outer_neighbors",
    "tile_permutation_executed",
    "p_value_omitted_by_protocol",
)


def make_unestimable_spatial_axis_result(
    *,
    slide: XeniumSlideData,
    axis_id: str,
    sender_subpop: str,
    receiver_subpop: str,
    ligand_genes: Sequence[str],
    receptor_genes: Sequence[str],
    status: str,
    roi_partition: Optional[XeniumROIPartition] = None,
    empirical_disjoint: Optional[Tuple[bool, str, int]] = None,
) -> Tuple[XeniumSpatialAxisResult, Optional[XeniumHomotypicRingSummary]]:
    """Build scope-preserving unestimable result (`SLIDE_SPATIAL_MISSING_GENES` or `SLIDE_SPATIAL_UNMEASURABLE_SUBPOP`)."""
    lig_t = tuple(dict.fromkeys(str(g) for g in ligand_genes))
    rec_t = tuple(dict.fromkeys(str(g) for g in receptor_genes))
    roi = roi_partition if roi_partition is not None else partition_xenium_measured_rois(slide)
    if empirical_disjoint is not None:
        eff_disjoint, eff_reason, eff_overlap = (
            bool(empirical_disjoint[0]),
            str(empirical_disjoint[1]),
            int(empirical_disjoint[2]),
        )
    else:
        eff_disjoint, eff_reason = classify_structural_subpop_scope(sender_subpop, receiver_subpop)
        eff_overlap = 0
    routing = (
        "DISJOINT_TILE_PERMUTATION"
        if eff_disjoint
        else "HOMOTYPIC_OR_NESTED_DESCRIPTIVE_RING_ONLY"
    )
    ring: Optional[XeniumHomotypicRingSummary] = None
    if not eff_disjoint:
        ring = XeniumHomotypicRingSummary(
            slide_id=slide.slide_id,
            donor_id=slide.donor_id,
            tissue_type=slide.tissue_type,
            axis_id=str(axis_id),
            sender_subpop=str(sender_subpop),
            receiver_subpop=str(receiver_subpop),
            ligand_genes=lig_t,
            receptor_genes=rec_t,
            disjoint_reason=eff_reason,
            n_overlap_cells=eff_overlap,
            proxy_mask_name=CELL_OCCUPANCY_PROXY_MASK_NAME,
            n_interior_senders=0,
            mean_inner_r30_excl_self=float("nan"),
            mean_outer_r30_100_excl_self=float("nan"),
            t_inner_0_30_excl_self=float("nan"),
            t_outer_30_100_excl_self=float("nan"),
            delta_inner_minus_outer=float("nan"),
            mean_inner_neighbors=float("nan"),
            mean_outer_neighbors=float("nan"),
            status=str(status),
        )
    res = XeniumSpatialAxisResult(
        slide_id=slide.slide_id,
        donor_id=slide.donor_id,
        tissue_type=slide.tissue_type,
        axis_id=str(axis_id),
        sender_subpop=str(sender_subpop),
        receiver_subpop=str(receiver_subpop),
        ligand_genes=lig_t,
        receptor_genes=rec_t,
        proxy_mask_name=CELL_OCCUPANCY_PROXY_MASK_NAME,
        proxy_mask_disclaimer=PROXY_MASK_SCOPE_DISCLAIMER,
        subpops_disjoint=bool(eff_disjoint),
        disjoint_reason=eff_reason if not eff_disjoint else f"{eff_reason}_{status}",
        routing=routing,
        status=str(status),
        tile_permutation_executed=False,
        n_tiles_total=0,
        n_tiles_proxy_covered_64_of_64=0,
        n_tiles_eligible_pool=0,
        n_strata_ge_8_tiles=0,
        n_tiles_in_permutable_strata=0,
        n_interior_senders=0,
        t_sp_obs=float("nan"),
        perm_mean=float("nan"),
        perm_sd=float("nan"),
        n_perm=0,
        n_perm_ge_obs=0,
        p_value_mc=float("nan"),
        n_interior_senders_all_eligible=0,
        t_sp_all_eligible_descriptive=float("nan"),
        hepatocyte_roi_status=roi.hepatocyte_roi_status,
        epcam_region_label=roi.epcam_region_label,
        normal_cholangiocyte_epcam_disclosure=roi.normal_cholangiocyte_epcam_disclosure,
    )
    return res, ring


def _tile_exchange_row(job):
    u, targets, observed, sender, receivers = job
    coords, ids, ligand = sender
    row = np.zeros(len(targets), dtype=np.float64)
    if coords.shape[0] == 0:
        return row
    for i, v in enumerate(targets):
        if u == v:
            row[i] = observed
        else:
            recv_coords, recv_ids, recv_expr, recv_tree = receivers[v]
            r30, _ = _compute_self_excluded_r30(
                sender_coords=coords,
                sender_cell_ids=ids,
                receiver_coords=recv_coords,
                receiver_cell_ids=recv_ids,
                receiver_expr=recv_expr,
                radius_um=NEIGHBORHOOD_RADIUS_UM,
                recv_tree=recv_tree,
            )
            row[i] = float(np.sum(ligand * r30, dtype=np.float64))
    return row


def _sum_tile_exchange_draws(perms, obs_row, senders, receivers, executor):
    b_perm, m_st = perms.shape
    if m_st <= b_perm:
        targets = [range(m_st)] * m_st
    else:
        indices = [np.unique(perms[:, u], return_inverse=True) for u in range(m_st)]
        targets = [target for target, _ in indices]

    jobs = [(u, targets[u], obs_row[u], senders[u], receivers) for u in range(m_st)]
    rows = map(_tile_exchange_row, jobs) if executor is None else executor.map(_tile_exchange_row, jobs, chunksize=4)

    if m_st <= b_perm:
        phi = np.vstack(list(rows))
        u_idx = np.arange(m_st, dtype=np.int64)[np.newaxis, :]
        draw_rows = phi[u_idx, perms]
    else:
        draw_rows = np.empty(perms.shape, dtype=np.float64)
        for u, (row, (_, draw_idx)) in enumerate(zip(rows, indices, strict=True)):
            draw_rows[:, u] = row[draw_idx]
    return np.sum(draw_rows, axis=1, dtype=np.float64)


def run_xenium_spatial_axis_test(
    *,
    slide: XeniumSlideData,
    axis_id: str,
    sender_subpop: str,
    receiver_subpop: str,
    ligand_genes: Sequence[str],
    receptor_genes: Sequence[str],
    sender_mask: np.ndarray,
    receiver_mask: np.ndarray,
    roi_partition: Optional[XeniumROIPartition] = None,
    norm_matrix: Optional[sp.csr_matrix] = None,
    n_perm: int = SPATIAL_PERM_DEFAULT_REPS,
    min_receiver_per_tile: int = MIN_RECEIVER_CELLS_PER_TILE,
    min_interior_senders: int = MIN_INTERIOR_SENDERS,
    min_tiles_per_stratum: int = MIN_TILES_PER_STRATUM,
    n_workers: int = 1,
    executor: Optional[ProcessPoolExecutor] = None,
) -> Tuple[XeniumSpatialAxisResult, Optional[XeniumHomotypicRingSummary]]:
    """Execute Part 06 §2.3 spatial colocalization test with `r != s` self-exclusion & `15 um` occupancy proxy mask."""
    if n_workers < 1:
        raise ValueError("n_workers must be >= 1")
    lig_t = tuple(dict.fromkeys(str(g) for g in ligand_genes))
    rec_t = tuple(dict.fromkeys(str(g) for g in receptor_genes))
    roi = roi_partition if roi_partition is not None else partition_xenium_measured_rois(slide)

    # Compute empirical cell overlap BEFORE missing-gene return so overlap routing & count are never erased (P2-1)
    s_mask = np.asarray(sender_mask, dtype=bool) & slide.qc_pass_mask
    r_mask = np.asarray(receiver_mask, dtype=bool) & slide.qc_pass_mask
    s_all_idx = np.flatnonzero(s_mask)
    r_all_idx = np.flatnonzero(r_mask)
    is_disjoint, disjoint_reason, n_overlap = check_subpop_disjointness(
        sender_subpop=sender_subpop,
        receiver_subpop=receiver_subpop,
        sender_cell_ids=slide.cell_ids[s_all_idx],
        receiver_cell_ids=slide.cell_ids[r_all_idx],
    )

    g2i = {str(g): i for i, g in enumerate(slide.genes.tolist())}
    if any(g not in g2i for g in (*lig_t, *rec_t)):
        return make_unestimable_spatial_axis_result(
            slide=slide,
            axis_id=str(axis_id),
            sender_subpop=str(sender_subpop),
            receiver_subpop=str(receiver_subpop),
            ligand_genes=lig_t,
            receptor_genes=rec_t,
            status="SLIDE_SPATIAL_MISSING_GENES",
            roi_partition=roi,
            empirical_disjoint=(is_disjoint, disjoint_reason, n_overlap),
        )

    x_norm = norm_matrix if norm_matrix is not None else compute_slide_log1p_cp10k(slide)
    x_lig = _extract_complex_cell_expression(x_norm, g2i, lig_t)
    x_rec = _extract_complex_cell_expression(x_norm, g2i, rec_t)

    tiles, tile_ix, tile_iy, local_x, local_y = compute_tile_occupancy_proxy_mask(
        x_centroid=slide.x_centroid,
        y_centroid=slide.y_centroid,
        qc_pass_mask=slide.qc_pass_mask,
        epcam_pos_mask=roi.epcam_pos_mask,
    )
    n_tiles_total = len(tiles)
    proxy_tiles = {k: info for k, info in tiles.items() if info.passes_support_proxy_mask}
    n_proxy_64 = len(proxy_tiles)

    # Identify per-tile eligible receiver pools (`64/64` proxy coverage AND `>= 5` receiver cells)
    recv_by_tile: Dict[Tuple[int, int], List[int]] = {}
    for idx in r_all_idx.tolist():
        key = (int(tile_ix[idx]), int(tile_iy[idx]))
        if key in proxy_tiles:
            recv_by_tile.setdefault(key, []).append(idx)

    eligible_tile_keys = sorted(
        k for k in proxy_tiles.keys() if len(recv_by_tile.get(k, ())) >= int(min_receiver_per_tile)
    )
    eligible_tile_set = set(eligible_tile_keys)

    # Interior sender core strictly [45, 105]^2 inside eligible proxy-covered tiles
    core_senders_by_tile: Dict[Tuple[int, int], List[int]] = {k: [] for k in eligible_tile_keys}
    all_core_senders: List[int] = []
    for idx in s_all_idx.tolist():
        key = (int(tile_ix[idx]), int(tile_iy[idx]))
        if key not in eligible_tile_set:
            continue
        lx = float(local_x[idx])
        ly = float(local_y[idx])
        if SENDER_CORE_MIN_UM <= lx <= SENDER_CORE_MAX_UM and SENDER_CORE_MIN_UM <= ly <= SENDER_CORE_MAX_UM:
            core_senders_by_tile[key].append(idx)
            all_core_senders.append(idx)

    n_int_senders_all = len(all_core_senders)

    # Branch A: Overlapping / homotypic / nested subpops -> REFUSE tile permutation, emit descriptive ring summary!
    if not is_disjoint:
        if n_int_senders_all > 0 and r_all_idx.size > 0:
            s_arr = np.asarray(all_core_senders, dtype=np.int64)
            s_coords = np.column_stack([slide.x_centroid[s_arr], slide.y_centroid[s_arr]])
            r_coords = np.column_stack([slide.x_centroid[r_all_idx], slide.y_centroid[r_all_idx]])
            r_tree = cKDTree(r_coords)
            # Descriptive inner ring strictly `0 < d <= 30 um` AND `cell_id(r) != cell_id(s)`!
            r_inner, n_in = _compute_self_excluded_r30(
                sender_coords=s_coords,
                sender_cell_ids=slide.cell_ids[s_arr],
                receiver_coords=r_coords,
                receiver_cell_ids=slide.cell_ids[r_all_idx],
                receiver_expr=x_rec[r_all_idx],
                radius_um=NEIGHBORHOOD_RADIUS_UM,
                min_radius_excl_um=0.0,
                recv_tree=r_tree,
            )
            r_outer, n_out = _compute_self_excluded_r30(
                sender_coords=s_coords,
                sender_cell_ids=slide.cell_ids[s_arr],
                receiver_coords=r_coords,
                receiver_cell_ids=slide.cell_ids[r_all_idx],
                receiver_expr=x_rec[r_all_idx],
                radius_um=OUTER_RING_RADIUS_UM,
                min_radius_excl_um=NEIGHBORHOOD_RADIUS_UM,
                recv_tree=r_tree,
            )
            s_lig_vals = x_lig[s_arr]
            t_inner = float(np.mean(s_lig_vals * r_inner, dtype=np.float64))
            t_outer = float(np.mean(s_lig_vals * r_outer, dtype=np.float64))
            ring_summary = XeniumHomotypicRingSummary(
                slide_id=slide.slide_id,
                donor_id=slide.donor_id,
                tissue_type=slide.tissue_type,
                axis_id=str(axis_id),
                sender_subpop=str(sender_subpop),
                receiver_subpop=str(receiver_subpop),
                ligand_genes=lig_t,
                receptor_genes=rec_t,
                disjoint_reason=disjoint_reason,
                n_overlap_cells=int(n_overlap),
                proxy_mask_name=CELL_OCCUPANCY_PROXY_MASK_NAME,
                n_interior_senders=n_int_senders_all,
                mean_inner_r30_excl_self=float(np.mean(r_inner, dtype=np.float64)),
                mean_outer_r30_100_excl_self=float(np.mean(r_outer, dtype=np.float64)),
                t_inner_0_30_excl_self=t_inner,
                t_outer_30_100_excl_self=t_outer,
                delta_inner_minus_outer=t_inner - t_outer,
                mean_inner_neighbors=float(np.mean(n_in, dtype=np.float64)),
                mean_outer_neighbors=float(np.mean(n_out, dtype=np.float64)),
                status="HOMOTYPIC_OR_NESTED_DESCRIPTIVE_RING_ONLY",
            )
        else:
            ring_summary = XeniumHomotypicRingSummary(
                slide_id=slide.slide_id,
                donor_id=slide.donor_id,
                tissue_type=slide.tissue_type,
                axis_id=str(axis_id),
                sender_subpop=str(sender_subpop),
                receiver_subpop=str(receiver_subpop),
                ligand_genes=lig_t,
                receptor_genes=rec_t,
                disjoint_reason=disjoint_reason,
                n_overlap_cells=int(n_overlap),
                proxy_mask_name=CELL_OCCUPANCY_PROXY_MASK_NAME,
                n_interior_senders=n_int_senders_all,
                mean_inner_r30_excl_self=float("nan"),
                mean_outer_r30_100_excl_self=float("nan"),
                t_inner_0_30_excl_self=float("nan"),
                t_outer_30_100_excl_self=float("nan"),
                delta_inner_minus_outer=float("nan"),
                mean_inner_neighbors=float("nan"),
                mean_outer_neighbors=float("nan"),
                status="HOMOTYPIC_OR_NESTED_DESCRIPTIVE_RING_ONLY",
            )

        res = XeniumSpatialAxisResult(
            slide_id=slide.slide_id,
            donor_id=slide.donor_id,
            tissue_type=slide.tissue_type,
            axis_id=str(axis_id),
            sender_subpop=str(sender_subpop),
            receiver_subpop=str(receiver_subpop),
            ligand_genes=lig_t,
            receptor_genes=rec_t,
            proxy_mask_name=CELL_OCCUPANCY_PROXY_MASK_NAME,
            proxy_mask_disclaimer=PROXY_MASK_SCOPE_DISCLAIMER,
            subpops_disjoint=False,
            disjoint_reason=disjoint_reason,
            routing="HOMOTYPIC_OR_NESTED_DESCRIPTIVE_RING_ONLY",
            status="HOMOTYPIC_OR_NESTED_DESCRIPTIVE_RING_ONLY",
            tile_permutation_executed=False,
            n_tiles_total=n_tiles_total,
            n_tiles_proxy_covered_64_of_64=n_proxy_64,
            n_tiles_eligible_pool=len(eligible_tile_keys),
            n_strata_ge_8_tiles=0,
            n_tiles_in_permutable_strata=0,
            n_interior_senders=n_int_senders_all,
            t_sp_obs=ring_summary.t_inner_0_30_excl_self,
            perm_mean=float("nan"),
            perm_sd=float("nan"),
            n_perm=0,
            n_perm_ge_obs=0,
            p_value_mc=float("nan"),
            n_interior_senders_all_eligible=n_int_senders_all,
            t_sp_all_eligible_descriptive=ring_summary.t_inner_0_30_excl_self,
            hepatocyte_roi_status=roi.hepatocyte_roi_status,
            epcam_region_label=roi.epcam_region_label,
            normal_cholangiocyte_epcam_disclosure=roi.normal_cholangiocyte_epcam_disclosure,
        )
        return res, ring_summary

    # Branch B: Strictly disjoint subpopulations!
    # 1. Pre-pack local coordinates & expressions per eligible tile + wider slide descriptive statistic
    tile_sender_coords: Dict[Tuple[int, int], np.ndarray] = {}
    tile_sender_ids: Dict[Tuple[int, int], np.ndarray] = {}
    tile_sender_lig: Dict[Tuple[int, int], np.ndarray] = {}
    tile_recv_coords: Dict[Tuple[int, int], np.ndarray] = {}
    tile_recv_ids: Dict[Tuple[int, int], np.ndarray] = {}
    tile_recv_expr: Dict[Tuple[int, int], np.ndarray] = {}
    tile_recv_tree: Dict[Tuple[int, int], cKDTree] = {}
    obs_sum_by_tile: Dict[Tuple[int, int], float] = {}

    for k in eligible_tile_keys:
        r_idx = np.asarray(recv_by_tile[k], dtype=np.int64)
        rc = np.column_stack([local_x[r_idx], local_y[r_idx]])
        rid = slide.cell_ids[r_idx]
        rexp = x_rec[r_idx]
        rtree = cKDTree(rc)
        tile_recv_coords[k] = rc
        tile_recv_ids[k] = rid
        tile_recv_expr[k] = rexp
        tile_recv_tree[k] = rtree

        s_list = core_senders_by_tile[k]
        if s_list:
            s_idx = np.asarray(s_list, dtype=np.int64)
            sc = np.column_stack([local_x[s_idx], local_y[s_idx]])
            sid = slide.cell_ids[s_idx]
            slig = x_lig[s_idx]
            tile_sender_coords[k] = sc
            tile_sender_ids[k] = sid
            tile_sender_lig[k] = slig
            r30_vals, _ = _compute_self_excluded_r30(
                sender_coords=sc,
                sender_cell_ids=sid,
                receiver_coords=rc,
                receiver_cell_ids=rid,
                receiver_expr=rexp,
                radius_um=NEIGHBORHOOD_RADIUS_UM,
                recv_tree=rtree,
            )
            obs_sum_by_tile[k] = float(np.sum(slig * r30_vals, dtype=np.float64))
        else:
            tile_sender_coords[k] = np.empty((0, 2), dtype=np.float64)
            tile_sender_ids[k] = np.empty(0, dtype=object)
            tile_sender_lig[k] = np.empty(0, dtype=np.float64)
            obs_sum_by_tile[k] = 0.0

    t_sp_all_desc = (
        float(
            np.sum(
                np.asarray([obs_sum_by_tile[k] for k in eligible_tile_keys], dtype=np.float64),
                dtype=np.float64,
            )
        )
        / float(n_int_senders_all)
        if n_int_senders_all > 0
        else float("nan")
    )

    # 2. Form exchangeable strata (`>= 8` tiles) FIRST, then evaluate the 20-sender gate, T_sp_obs, and null
    #    STRICTLY on exchangeable strata (no non-exchangeable fixed_offset_sum!).
    ep_props = np.asarray([proxy_tiles[k].epcam_pos_proportion for k in eligible_tile_keys], dtype=np.float64)
    rc_counts = np.asarray([len(recv_by_tile[k]) for k in eligible_tile_keys], dtype=np.float64)
    ep_tertile = _assign_tertiles(ep_props)
    rc_tertile = _assign_tertiles(rc_counts)

    strata: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for k, et, rt in zip(eligible_tile_keys, ep_tertile.tolist(), rc_tertile.tolist()):
        strata.setdefault((int(et), int(rt)), []).append(k)

    permutable_strata = {
        st_key: sorted(tlist)
        for st_key, tlist in sorted(strata.items())
        if len(tlist) >= int(min_tiles_per_stratum)
    }
    n_strata_perm = len(permutable_strata)
    n_tiles_perm = sum(len(v) for v in permutable_strata.values())
    n_exch_senders = sum(
        len(core_senders_by_tile[k])
        for st_key in sorted(permutable_strata.keys())
        for k in permutable_strata[st_key]
    )

    if n_strata_perm == 0:
        no_stratum_status = (
            "SLIDE_SPATIAL_NE"
            if n_int_senders_all < int(min_interior_senders)
            else "DESCRIPTIVE_ONLY_STRATUM_LT_8_TILES"
        )
        return (
            XeniumSpatialAxisResult(
                slide_id=slide.slide_id,
                donor_id=slide.donor_id,
                tissue_type=slide.tissue_type,
                axis_id=str(axis_id),
                sender_subpop=str(sender_subpop),
                receiver_subpop=str(receiver_subpop),
                ligand_genes=lig_t,
                receptor_genes=rec_t,
                proxy_mask_name=CELL_OCCUPANCY_PROXY_MASK_NAME,
                proxy_mask_disclaimer=PROXY_MASK_SCOPE_DISCLAIMER,
                subpops_disjoint=True,
                disjoint_reason=disjoint_reason,
                routing="DISJOINT_TILE_PERMUTATION",
                status=no_stratum_status,
                tile_permutation_executed=False,
                n_tiles_total=n_tiles_total,
                n_tiles_proxy_covered_64_of_64=n_proxy_64,
                n_tiles_eligible_pool=len(eligible_tile_keys),
                n_strata_ge_8_tiles=0,
                n_tiles_in_permutable_strata=0,
                n_interior_senders=0,
                t_sp_obs=float("nan") if no_stratum_status == "SLIDE_SPATIAL_NE" else t_sp_all_desc,
                perm_mean=float("nan"),
                perm_sd=float("nan"),
                n_perm=0,
                n_perm_ge_obs=0,
                p_value_mc=float("nan"),
                n_interior_senders_all_eligible=n_int_senders_all,
                t_sp_all_eligible_descriptive=t_sp_all_desc,
                hepatocyte_roi_status=roi.hepatocyte_roi_status,
                epcam_region_label=roi.epcam_region_label,
                normal_cholangiocyte_epcam_disclosure=roi.normal_cholangiocyte_epcam_disclosure,
            ),
            None,
        )

    if n_exch_senders < int(min_interior_senders):
        return (
            XeniumSpatialAxisResult(
                slide_id=slide.slide_id,
                donor_id=slide.donor_id,
                tissue_type=slide.tissue_type,
                axis_id=str(axis_id),
                sender_subpop=str(sender_subpop),
                receiver_subpop=str(receiver_subpop),
                ligand_genes=lig_t,
                receptor_genes=rec_t,
                proxy_mask_name=CELL_OCCUPANCY_PROXY_MASK_NAME,
                proxy_mask_disclaimer=PROXY_MASK_SCOPE_DISCLAIMER,
                subpops_disjoint=True,
                disjoint_reason=disjoint_reason,
                routing="DISJOINT_TILE_PERMUTATION",
                status="SLIDE_SPATIAL_NE",
                tile_permutation_executed=False,
                n_tiles_total=n_tiles_total,
                n_tiles_proxy_covered_64_of_64=n_proxy_64,
                n_tiles_eligible_pool=len(eligible_tile_keys),
                n_strata_ge_8_tiles=n_strata_perm,
                n_tiles_in_permutable_strata=n_tiles_perm,
                n_interior_senders=n_exch_senders,
                t_sp_obs=float("nan"),
                perm_mean=float("nan"),
                perm_sd=float("nan"),
                n_perm=0,
                n_perm_ge_obs=0,
                p_value_mc=float("nan"),
                n_interior_senders_all_eligible=n_int_senders_all,
                t_sp_all_eligible_descriptive=t_sp_all_desc,
                hepatocyte_roi_status=roi.hepatocyte_roi_status,
                epcam_region_label=roi.epcam_region_label,
                normal_cholangiocyte_epcam_disclosure=roi.normal_cholangiocyte_epcam_disclosure,
            ),
            None,
        )

    # 3. Rigid tile receiver-field permutation strictly via make_numpy_rng("xenium_perm", slide_id, axis_id)
    #    Compute BOTH observed total AND null totals through the EXACT same per-stratum float64 NumPy reduction!
    b_perm = max(1, int(n_perm))
    rng = make_numpy_rng("xenium_perm", str(slide.slide_id), str(axis_id))

    obs_exch_total = 0.0
    perm_totals = np.zeros(b_perm, dtype=np.float64)

    def stratum_draws(pool):
        for st_key in sorted(permutable_strata):
            tiles = permutable_strata[st_key]
            obs_row = np.asarray([obs_sum_by_tile[k] for k in tiles], dtype=np.float64)
            perms = np.asarray([rng.permutation(len(tiles)) for _ in range(b_perm)])
            senders = [(tile_sender_coords[k], tile_sender_ids[k], tile_sender_lig[k]) for k in tiles]
            receivers = [(tile_recv_coords[k], tile_recv_ids[k], tile_recv_expr[k], tile_recv_tree[k]) for k in tiles]
            yield float(np.sum(obs_row, dtype=np.float64)), _sum_tile_exchange_draws(
                perms, obs_row, senders, receivers, pool,
            )

    pool_context = (
        ProcessPoolExecutor(max_workers=n_workers, mp_context=multiprocessing.get_context("spawn"))
        if executor is None and n_workers > 1 else nullcontext(executor)
    )
    with pool_context as pool:
        for observed, draws in stratum_draws(pool):
            obs_exch_total += observed
            perm_totals += draws

    t_sp_obs = float(obs_exch_total) / float(n_exch_senders)
    perm_t_sp = perm_totals / float(n_exch_senders)
    max_scale = max(1.0, abs(t_sp_obs), float(np.max(np.abs(perm_t_sp))) if perm_t_sp.size > 0 else 0.0)
    tie_tol = max(1e-12, 64.0 * float(np.finfo(np.float64).eps) * max_scale)
    n_ge = int(np.sum(perm_t_sp >= (t_sp_obs - tie_tol)))
    p_mc = float(n_ge + 1) / float(b_perm + 1)

    res = XeniumSpatialAxisResult(
        slide_id=slide.slide_id,
        donor_id=slide.donor_id,
        tissue_type=slide.tissue_type,
        axis_id=str(axis_id),
        sender_subpop=str(sender_subpop),
        receiver_subpop=str(receiver_subpop),
        ligand_genes=lig_t,
        receptor_genes=rec_t,
        proxy_mask_name=CELL_OCCUPANCY_PROXY_MASK_NAME,
        proxy_mask_disclaimer=PROXY_MASK_SCOPE_DISCLAIMER,
        subpops_disjoint=True,
        disjoint_reason=disjoint_reason,
        routing="DISJOINT_TILE_PERMUTATION",
        status="OK_PERMUTATION_TESTED",
        tile_permutation_executed=True,
        n_tiles_total=n_tiles_total,
        n_tiles_proxy_covered_64_of_64=n_proxy_64,
        n_tiles_eligible_pool=len(eligible_tile_keys),
        n_strata_ge_8_tiles=n_strata_perm,
        n_tiles_in_permutable_strata=n_tiles_perm,
        n_interior_senders=n_exch_senders,
        t_sp_obs=t_sp_obs,
        perm_mean=float(np.mean(perm_t_sp, dtype=np.float64)),
        perm_sd=float(np.std(perm_t_sp, ddof=1)) if b_perm > 1 else 0.0,
        n_perm=b_perm,
        n_perm_ge_obs=n_ge,
        p_value_mc=p_mc,
        n_interior_senders_all_eligible=n_int_senders_all,
        t_sp_all_eligible_descriptive=t_sp_all_desc,
        hepatocyte_roi_status=roi.hepatocyte_roi_status,
        epcam_region_label=roi.epcam_region_label,
        normal_cholangiocyte_epcam_disclosure=roi.normal_cholangiocyte_epcam_disclosure,
    )
    return res, None


def gate_xenium_subpopulations_kleene(
    slide: XeniumSlideData,
    *,
    lineage_gate_cfg: Mapping[str, Any],
    subpop_cfg: Mapping[str, Any],
    norm_matrix: Optional[sp.csr_matrix] = None,
) -> Dict[str, Tuple[str, np.ndarray]]:
    """Assign Kleene three-valued major-lineage & immune subpopulations on a targeted Xenium slide."""
    x_norm = norm_matrix if norm_matrix is not None else compute_slide_log1p_cp10k(slide)
    g2i = {str(g): i for i, g in enumerate(slide.genes.tolist())}
    n_cells = slide.n_cells

    marker_results: Dict[str, MarkerScoreResult] = {}
    for mname, mspec in lineage_gate_cfg["marker_sets"].items():
        marker_results[str(mname)] = score_marker_set(
            matrix=x_norm,
            gene_to_idx=g2i,
            measured_genes=slide.measured_genes,
            markers=mspec["markers"],
            name=str(mname),
            k_min=int(mspec.get("k_min", min(2, len(mspec["markers"])))),
        )

    def _nanmax_pair(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        both_nan = np.isnan(a) & np.isnan(b)
        out_arr = np.fmax(a, b)
        out_arr[both_nan] = np.nan
        return out_arr

    c7_scores: Dict[str, np.ndarray] = {
        "T_NK": _nanmax_pair(marker_results["T"].scores, marker_results["NK"].scores),
        "Mye": marker_results["Mye"].scores,
        "B": marker_results["B"].scores,
        "Mast": marker_results["Mast"].scores,
        "Neu": marker_results["Neu"].scores,
        "Epi": marker_results["Epi"].scores,
        "StrEndo": marker_results["StrEndo"].scores,
    }
    tnk_veto = _nanmax_pair(marker_results["T"].scores, marker_results["NK_veto"].scores)
    veto_map = {
        "TNK_veto": tnk_veto,
        "Mye": c7_scores["Mye"],
        "B": c7_scores["B"],
        "Epi": c7_scores["Epi"],
        "StrEndo": c7_scores["StrEndo"],
    }

    tie_order = list(lineage_gate_cfg.get("tie_break_order", ["Epi", "StrEndo", "Mast", "Neu", "T_NK", "Mye", "B"]))
    excl_classes = set(lineage_gate_cfg.get("exclusion_classes", ["Epi", "StrEndo", "Mast", "Neu"]))
    canon_map = dict(lineage_gate_cfg.get("canonical_lineage_map", {"T_NK": "T_NK", "Mye": "Myeloid", "B": "B_Plasma"}))

    steps_cfg = lineage_gate_cfg.get("steps", {})
    low_sig_thr = float(steps_cfg.get("step1_low_signal", {}).get("threshold", 0.50))
    veto_thr = float(steps_cfg.get("step2_doublet_veto", {}).get("threshold", 1.00))
    margin_thr = float(steps_cfg.get("step4_purity_margin", {}).get("margin", 0.25))

    # Step 1: low signal
    c7_mat = np.column_stack([c7_scores[k] for k in tie_order]) if n_cells > 0 else np.empty((0, len(tie_order)))
    any_obs = np.any(np.isfinite(c7_mat), axis=1) if n_cells > 0 else np.zeros(0, dtype=bool)
    filled = np.where(np.isfinite(c7_mat), c7_mat, -np.inf)
    max_val = np.max(filled, axis=1) if n_cells > 0 else np.zeros(0, dtype=np.float64)
    win_idx = np.argmax(filled, axis=1) if n_cells > 0 else np.zeros(0, dtype=np.int64)

    # Step 2: doublet veto across 5 major compartments
    veto_mat = np.column_stack([veto_map[k] for k in ("TNK_veto", "Mye", "B", "Epi", "StrEndo")]) if n_cells > 0 else np.empty((0, 5))
    n_high_veto = np.sum(np.isfinite(veto_mat) & (veto_mat >= veto_thr), axis=1) if n_cells > 0 else np.zeros(0, dtype=np.int64)
    is_veto = n_high_veto >= 2

    # Step 3: additional Kleene neutrophil rule
    neu_rule_preds = steps_cfg.get("step3_exclusion_routing", {}).get("additional_neu_rule", {}).get("predicates", [])
    if neu_rule_preds and n_cells > 0:
        neu_extra = kleene_all_vec([evaluate_predicate_spec(p, marker_results) for p in neu_rule_preds], n_cells=n_cells) == int(KleeneTruth.TRUE)
    else:
        neu_extra = np.zeros(n_cells, dtype=bool)

    # Step 4: purity margin vs second-best observed class
    assigned_canon = np.full(n_cells, "", dtype=object)
    for c_i in range(n_cells):
        if not slide.qc_pass_mask[c_i] or not any_obs[c_i]:
            continue
        if max_val[c_i] < low_sig_thr or is_veto[c_i] or neu_extra[c_i]:
            continue
        w_cls = tie_order[int(win_idx[c_i])]
        if w_cls in excl_classes or w_cls not in canon_map:
            continue
        other_vals = [float(c7_mat[c_i, j]) for j in range(len(tie_order)) if j != int(win_idx[c_i]) and math.isfinite(float(c7_mat[c_i, j]))]
        second_best = max(other_vals) if other_vals else 0.0
        if (float(max_val[c_i]) - second_best) >= margin_thr:
            assigned_canon[c_i] = canon_map[w_cls]

    target_measurable = {
        "T_NK": bool(marker_results["T"].measurable or marker_results["NK"].measurable),
        "Myeloid": bool(marker_results["Mye"].measurable),
        "B_Plasma": bool(marker_results["B"].measurable),
    }

    out: Dict[str, Tuple[str, np.ndarray]] = {}
    for lin in CANONICAL_LINEAGES:
        lin_idx = np.flatnonzero(assigned_canon == lin)
        if not target_measurable.get(lin, False):
            for sp_enum in CANONICAL_SUBPOP_ENUMS[lin]:
                out[sp_enum] = ("SUBPOP_UNMEASURABLE", np.zeros(n_cells, dtype=bool))
            continue

        # Always evaluate Kleene subpopulation marker measurability even when `lin_idx.size == 0`!
        sub_x = x_norm[lin_idx, :].tocsr()
        sp_res = evaluate_subpop_gates_kleene(
            matrix=sub_x,
            gene_to_idx=g2i,
            measured_genes=slide.measured_genes,
            lineage=lin,
            subpop_gates_cfg=subpop_cfg,
        )
        for sp_enum in CANONICAL_SUBPOP_ENUMS[lin]:
            st = str(sp_res.subpop_status[sp_enum])
            full_mask = np.zeros(n_cells, dtype=bool)
            if st == SUBPOP_MEASURABLE and lin_idx.size > 0:
                full_mask[lin_idx[sp_res.subpop_masks[sp_enum]]] = True
            out[sp_enum] = (st, full_mask)
    return out


def apply_across_slide_bh_to_spatial_results(
    results: Sequence[XeniumSpatialAxisResult],
) -> List[XeniumSpatialAxisResult]:
    """Apply Benjamini-Hochberg FDR across all tested disjoint `(slide, axis)` permutation p-values."""
    tested_idx = [
        i
        for i, r in enumerate(results)
        if r.tile_permutation_executed and math.isfinite(r.p_value_mc)
    ]
    if not tested_idx:
        return list(results)

    q_vals = benjamini_hochberg_full_family([results[i].p_value_mc for i in tested_idx])
    q_map = {idx: qv for idx, qv in zip(tested_idx, q_vals)}

    updated: List[XeniumSpatialAxisResult] = []
    for i, r in enumerate(results):
        if i in q_map:
            updated.append(
                XeniumSpatialAxisResult(
                    **{**r.__dict__, "fdr_bh": float(q_map[i])}
                )
            )
        else:
            updated.append(r)
    return updated


__all__ = [
    "CANONICAL_GSE335552_SHARED_GENES",
    "CANONICAL_GSE335552_SLIDES",
    "CELL_OCCUPANCY_PROXY_MASK_NAME",
    "EPCAM_ROI_LABEL",
    "HEPATOCYTE_MARKERS",
    "HEPATOCYTE_ROI_UNESTIMABLE",
    "MIN_INTERIOR_SENDERS",
    "MIN_RECEIVER_CELLS_PER_TILE",
    "MIN_TILES_PER_STRATUM",
    "NEIGHBORHOOD_RADIUS_UM",
    "NORMAL_CHOLANGIOCYTE_DISCLOSURE_TEXT",
    "OTHER_ROI_LABEL",
    "OUTER_RING_RADIUS_UM",
    "PROXY_MASK_SCOPE_DISCLAIMER",
    "PROXY_SUBGRID_UM",
    "SENDER_CORE_MAX_UM",
    "SENDER_CORE_MIN_UM",
    "SPATIAL_PERM_DEFAULT_REPS",
    "STROMAL_ROI_LABEL",
    "SUPPORT_FRAME_MAX_UM",
    "SUPPORT_FRAME_MIN_UM",
    "SUPPORT_FRAME_REQUIRED_SUBGRIDS",
    "TILE_SIZE_UM",
    "TileProxyMaskInfo",
    "XENIUM_DISJOINT_TABLE_COLUMNS",
    "XENIUM_HOMOTYPIC_RING_COLUMNS",
    "XeniumHomotypicRingSummary",
    "XeniumROIPartition",
    "XeniumSlideData",
    "XeniumSpatialAxisResult",
    "apply_across_slide_bh_to_spatial_results",
    "check_subpop_disjointness",
    "classify_structural_subpop_scope",
    "compute_self_excluded_r30",
    "compute_slide_log1p_cp10k",
    "compute_tile_occupancy_proxy_mask",
    "gate_xenium_subpopulations_kleene",
    "load_aligned_xenium_slide",
    "make_unestimable_spatial_axis_result",
    "partition_xenium_measured_rois",
    "run_xenium_spatial_axis_test",
    "verify_gse335552_panel_contract",
]

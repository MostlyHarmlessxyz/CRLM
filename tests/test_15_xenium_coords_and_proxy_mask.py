"""Test 15 (M7_M8): Adversarial, mutation-hardened & independently hand-verified acceptance tests for Part 06 (M7-M8).

Adheres strictly to Anti-Test-Cheating & Mutation-Falsification principles (#110 & Round-1 Audit P0-14):
- ZERO mirror/tautological assertions reusing production logic to synthesize expected values:
  * Xenium `T_sp`, `R_30(s)`, `r != s` self-exclusion, `0 < d <= 30` inner-ring strict exclusion of `d == 0`,
    and `60um-in-120um` geometry are cross-checked against independent raw-coordinate Euclidean ground truth.
  * Spatial permutation `p_value_mc` is verified on BOTH an 8-identical-tile tie fixture (`b = 1000, p = 1.0`)
    AND an independently enumerable 8-tile combinatorial swap fixture (`pi[0]` exact rule, killing `b = 0`,
    strict `>` tail, and broken receiver-field translation simultaneously!), plus 8-empty-exchangeable +
    1-singleton-20-sender gate (`SLIDE_SPATIAL_NE`) and multi-value across-slide BH (`[0.01, 0.04, 0.50]`).
  * Strict-denom LIANA+ (`100 -> 50` fallback rejection, `ABSTAIN_LOW_CELL_COUNT` 12-cell M2 bags retained,
    post-collapse `n_lesions_total = 11` vs `n_libraries_total = 12`, finite exploratory HK-missing scores
    strictly isolated from family aggregation, and full-family BH) is verified against exact rational truth.
  * Explicit `G_gate` ORA (`math.comb`), full-gate 5-fold `PairedBgMIL` embedding (`0.0` for unselected folds),
    and tie-invariant GSEA (`0.0` zero-weight ties -> `ES = 0, p = 1, q = 1`; mixed-tie symbol invariance)
    are verified against independent arithmetic references.
  * End-to-end producer-shaped M6 -> M7 -> M8 handoff (19-column `m6_external_bags_index.parquet`, positive M0
    `crlm_patients` filter, `GSE225857` clinical ID remapping, twice-run M8 idempotence, marker-deletion &
    unbound-threshold detection, deliverable inventory enforcement, and 16-test code-SHA binding).
"""

from __future__ import annotations

import ast
import gzip
import hashlib
import importlib.util
import io
import json
import math
import shutil
from fractions import Fraction
from itertools import groupby, product
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import scipy.sparse as sp
import yaml

from crlm_v2.biology.subpop_spec import BagSubpopEvaluation, SUBPOP_MEASURABLE
from crlm_v2.encoders.fold_pca import BagExpressionInput
from crlm_v2.infra.determinism import (
    make_numpy_rng,
    scan_source_tree_for_determinism_violations,
)
from crlm_v2.infra.firewall import (
    FirewallViolationError,
    M5_REQUIRED_FROZEN_ARTIFACTS,
    M5_REQUIRED_TEST_IDS,
    scan_codebase_for_leakage_violations,
)
from crlm_v2.infra.provenance import ProvenanceDAG, sha256_file, verify_v2_integrity
from crlm_v2.infra.sandbox_runner import SandboxIsolationError
from crlm_v2.io.library_mask import (
    MASK_MODE_CONSERVATIVE_NONZERO,
    MASK_MODE_EXPLORATORY_HEADER,
    MASK_MODE_RAW_FEATURES,
)
from crlm_v2.mechanism.liana_frozen_family import (
    EXPLORATORY_ROLE_TAG,
    LR_MAIN_NE_INCOMPLETE_DENOM,
    LR_MAIN_NE_LOW_SUBPOP,
    LR_MAIN_OK,
    _consistent_sign_flip_test,
    evaluate_frozen_lr_family,
    score_library_pair_strict_denom,
    score_lr_axis_exploratory_single_lib_fallback,
)
from crlm_v2.mechanism.pathway_enrichment import (
    EVIDENCE_LAYER_DEV_BIOLOGICAL_ANNOTATION,
    PathwayCollection,
    benjamini_hochberg_full_family,
    load_verified_gmt_collections,
    run_explicit_background_ora,
    run_explicit_background_preranked_gsea,
    run_m7_pathway_enrichment_suite,
)
from crlm_v2.mechanism.wetlab_hypothesis_spec import (
    evaluate_organ_background_vitro_decision,
    generate_wetlab_falsification_protocols,
    save_wetlab_falsification_protocols,
)
from crlm_v2.mechanism.xenium_h5_spatial import (
    CANONICAL_GSE335552_SHARED_GENES,
    CANONICAL_GSE335552_SLIDES,
    CELL_OCCUPANCY_PROXY_MASK_NAME,
    EPCAM_ROI_LABEL,
    HEPATOCYTE_ROI_UNESTIMABLE,
    STROMAL_ROI_LABEL,
    XENIUM_DISJOINT_TABLE_COLUMNS,
    XENIUM_HOMOTYPIC_RING_COLUMNS,
    XeniumSlideData,
    apply_across_slide_bh_to_spatial_results,
    compute_self_excluded_r30,
    compute_tile_occupancy_proxy_mask,
    gate_xenium_subpopulations_kleene,
    load_aligned_xenium_slide,
    partition_xenium_measured_rois,
    run_xenium_spatial_axis_test,
    verify_gse335552_panel_contract,
)
from crlm_v2.qc.kleene_predicates import SubpopGateResult
from crlm_v2.reporting.build_tables_and_figures import MASTER_SPECIFICATION_REL, build_m8_tables_figures_and_report
from crlm_v2.reporting.verify_v2_integrity import (
    M7_M8_REQUIRED_TEST_IDS,
    collect_m7_m8_tested_code_and_test_files,
    run_full_v2_integrity_closure,
    verify_m7_m8_16test_report_dict,
    verify_report_key_value_bindings,
)


def _write_gzipped_cells_parquet(path: Path, df: pd.DataFrame) -> Path:
    """Write a genuine gzip-wrapped `*_cells.parquet.gz` file mirroring GEO GSE335552."""
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), buf)
    with gzip.open(path, "wb") as gz:
        gz.write(buf.getvalue())
    return path


def _independent_bruteforce_t_sp(
    *,
    cell_ids: Sequence[str],
    x: Sequence[float],
    y: Sequence[float],
    counts_mat: np.ndarray,
    lig_col: int,
    rec_col: int,
    sender_mask: np.ndarray,
    receiver_mask: np.ndarray,
    eligible_tile_keys: set[Tuple[int, int]],
    radius_um: float = 30.0,
) -> Tuple[int, float]:
    """Completely independent brute-force O(N^2) ground-truth reference for `T_sp` (zero shared production code)."""
    row_sums = counts_mat.sum(axis=1).astype(np.float64)
    x_lig = np.log1p(10000.0 * counts_mat[:, lig_col].astype(np.float64) / row_sums)
    x_rec = np.log1p(10000.0 * counts_mat[:, rec_col].astype(np.float64) / row_sums)

    recv_indices = [i for i in range(len(cell_ids)) if bool(receiver_mask[i])]
    products: List[float] = []
    for s in range(len(cell_ids)):
        if not bool(sender_mask[s]):
            continue
        tix = int(math.floor(x[s] / 150.0))
        tiy = int(math.floor(y[s] / 150.0))
        if (tix, tiy) not in eligible_tile_keys:
            continue
        lx = x[s] - tix * 150.0
        ly = y[s] - tiy * 150.0
        if not (45.0 <= lx <= 105.0 and 45.0 <= ly <= 105.0):
            continue
        nbr_vals: List[float] = []
        for r in recv_indices:
            if cell_ids[r] == cell_ids[s]:
                continue  # strict r != s self-exclusion
            d = math.hypot(x[r] - x[s], y[r] - y[s])
            if d <= radius_um:
                nbr_vals.append(float(x_rec[r]))
        r30 = (sum(nbr_vals) / float(len(nbr_vals))) if nbr_vals else 0.0
        products.append(float(x_lig[s]) * r30)

    return len(products), (sum(products) / float(len(products))) if products else float("nan")


def _independent_bruteforce_es(
    ranked_genes: Sequence[str],
    gene_scores: Dict[str, float],
    pathway_genes: set[str],
) -> float:
    """Completely independent O(N) gene-by-gene Subramanian running-sum ES reference on distinct scores."""
    n_tot = len(ranked_genes)
    hits = [g in pathway_genes for g in ranked_genes]
    n_hits = sum(1 for h in hits if h)
    n_miss = n_tot - n_hits
    nr = sum(abs(gene_scores[g]) for g, h in zip(ranked_genes, hits) if h)
    if nr <= 1e-15:
        return 0.0
    running = 0.0
    max_pos = 0.0
    min_neg = 0.0
    for g, is_hit in zip(ranked_genes, hits):
        if is_hit:
            running += abs(gene_scores[g]) / nr
        else:
            running -= 1.0 / float(n_miss)
        if running > max_pos:
            max_pos = running
        if running < min_neg:
            min_neg = running
    return max_pos if max_pos >= abs(min_neg) else min_neg


def _independent_exact_hypergeom_p(k_ov: int, n_bg: int, k_pw: int, n_q: int) -> float:
    """Completely independent exact upper-tail hypergeometric p-value via `math.comb`."""
    denom = math.comb(n_bg, n_q)
    upper = min(k_pw, n_q)
    num = sum(math.comb(k_pw, j) * math.comb(n_bg - k_pw, n_q - j) for j in range(k_ov, upper + 1))
    return float(num) / float(denom)


def _populate_tile_with_support_subgrids(
    *,
    tile_ix: int,
    tile_iy: int,
    n_senders_core: int,
    n_receivers_in_tile: int,
    colocalize_receivers_with_senders: bool,
    omit_one_support_subgrid: bool = False,
    epcam_pos_fraction: float = 0.0,
    sender_lig_count: int = 25,
    recv_high_count: int = 40,
    cell_id_prefix: str = "T",
) -> Tuple[List[str], List[float], List[float], List[int], List[int], List[int], List[int], List[int]]:
    """Build synthetic cells for one 150x150 um tile with exact 15 um subgrid occupancy control."""
    ox = float(tile_ix) * 150.0
    oy = float(tile_iy) * 150.0

    cids: List[str] = []
    xs: List[float] = []
    ys: List[float] = []
    ligs: List[int] = []
    recs: List[int] = []
    epcams: List[int] = []
    is_s: List[int] = []
    is_r: List[int] = []

    counter = 0
    n_epcam_bg = int(round(64 * epcam_pos_fraction))
    bg_idx = 0
    for sx in range(1, 9):
        for sy in range(1, 9):
            if omit_one_support_subgrid and sx == 1 and sy == 1:
                continue
            counter += 1
            cids.append(f"{cell_id_prefix}_{tile_ix}_{tile_iy}_bg_{counter}")
            xs.append(ox + sx * 15.0 + 7.5)
            ys.append(oy + sy * 15.0 + 7.5)
            ligs.append(0)
            recs.append(0)
            epcams.append(5 if bg_idx < n_epcam_bg else 0)
            is_s.append(0)
            is_r.append(0)
            bg_idx += 1

    for k in range(n_senders_core):
        counter += 1
        cids.append(f"{cell_id_prefix}_{tile_ix}_{tile_iy}_s_{counter}")
        high_cluster = (tile_ix % 2 == 0)
        if colocalize_receivers_with_senders:
            if high_cluster:
                xs.append(ox + 50.0 + (k % 3) * 1.5)
                ys.append(oy + 50.0 + (k // 3) * 1.5)
            else:
                xs.append(ox + 98.0 + (k % 3) * 1.5)
                ys.append(oy + 98.0 + (k // 3) * 1.5)
            ligs.append(sender_lig_count)
        else:
            xs.append(ox + 75.0 + (k % 3) * 1.5)
            ys.append(oy + 75.0 + (k // 3) * 1.5)
            ligs.append(sender_lig_count)
        recs.append(0)
        epcams.append(0)
        is_s.append(1)
        is_r.append(0)

    for k in range(n_receivers_in_tile):
        counter += 1
        cids.append(f"{cell_id_prefix}_{tile_ix}_{tile_iy}_r_{counter}")
        high_cluster = (tile_ix % 2 == 0)
        if colocalize_receivers_with_senders:
            if k < max(1, n_receivers_in_tile // 2):
                if high_cluster:
                    xs.append(ox + 53.0 + (k % 2) * 1.0)
                    ys.append(oy + 53.0 + (k // 2) * 1.0)
                else:
                    xs.append(ox + 101.0 + (k % 2) * 1.0)
                    ys.append(oy + 101.0 + (k // 2) * 1.0)
                recs.append(recv_high_count)
            else:
                if high_cluster:
                    xs.append(ox + 100.0 + (k % 2) * 1.0)
                    ys.append(oy + 100.0 + (k // 2) * 1.0)
                else:
                    xs.append(ox + 50.0 + (k % 2) * 1.0)
                    ys.append(oy + 50.0 + (k // 2) * 1.0)
                recs.append(0)
        else:
            xs.append(ox + 80.0 + (k % 3) * 2.0)
            ys.append(oy + 80.0 + (k // 3) * 2.0)
            recs.append(recv_high_count)
        ligs.append(0)
        epcams.append(0)
        is_s.append(0)
        is_r.append(1)

    return cids, xs, ys, ligs, recs, epcams, is_s, is_r


@pytest.mark.stage_m7
def test_xenium_coords_self_exclusion_and_occupancy_proxy(
    repo_root: Path,
    tmp_path: Path,
    make_synthetic_h5_matrix: Callable[..., Path],
) -> None:
    """Canonical Test 15: REAL `.h5` + shuffled `.parquet.gz` bijective alignment, `r!=s` self-exclusion,
    `0 < d <= 30` inner-ring `d==0` exclusion, `60um`-in-`120um` `15um` proxy mask containment, 8-identical-tile
    tie invariance (`b=1000, p=1.0`), 8-tile combinatorial swap `p` ground truth (killing broken translation,
    `b=0`, and strict `>`), exchangeable-sender gate (`P0-2`), empirical cell-ID overlap routing on distinct names,
    multi-value across-slide BH, M131N `EPCAM+` disclosure wording, unmeasured-EPCAM ROI guard, and 0-row Kleene gating.
    """
    # ------------------------------------------------------------------
    # 1. REAL `.h5` + shuffled gzip `cells.parquet.gz` bijective alignment & M131N disclosure wording
    # ------------------------------------------------------------------
    genes_m131n = ["SPP1", "CD44", "EPCAM", "ACTA2", "HK_CTRL", "NEG_PROBE_1"]
    ftypes_m131n = [
        "Gene Expression",
        "Gene Expression",
        "Gene Expression",
        "Gene Expression",
        "Gene Expression",
        "Negative Control Probe",
    ]
    barcodes_h5 = ["C_001", "C_002", "C_003", "C_004"]
    counts_m131n = np.array(
        [
            [10, 0, 8, 0, 5, 99],  # EPCAM+
            [0, 12, 0, 9, 5, 88],  # EPCAM- / ACTA2+
            [4, 4, 0, 0, 5, 77],   # other
            [0, 0, 6, 7, 5, 66],   # EPCAM+
        ],
        dtype=np.int32,
    )
    h5_m131n = make_synthetic_h5_matrix(
        tmp_path / "GSM9815457_AdjNormal_M131N_cell_feature_matrix.h5",
        genes=genes_m131n,
        barcodes=barcodes_h5,
        counts_cells_by_genes=counts_m131n,
        feature_types=ftypes_m131n,
    )
    pq_shuffled_df = pd.DataFrame(
        {
            "cell_id": ["C_003", "C_001", "C_004", "C_002"],
            "x_centroid": [30.0, 10.0, 40.0, 20.0],
            "y_centroid": [300.0, 100.0, 400.0, 200.0],
        }
    )
    pq_m131n = _write_gzipped_cells_parquet(
        tmp_path / "GSM9815457_AdjNormal_M131N_cells.parquet.gz",
        pq_shuffled_df,
    )

    slide_m131n = load_aligned_xenium_slide(
        slide_id="GSM9815457_AdjNormal_M131N",
        h5_path=h5_m131n,
        cells_parquet_path=pq_m131n,
        donor_id="M131",
        tissue_type="NL",
        stage="M7_M8",
        repo_root=tmp_path,
    )
    assert slide_m131n.was_reordered_to_align is True
    assert list(slide_m131n.cell_ids) == barcodes_h5
    assert np.allclose(slide_m131n.x_centroid, [10.0, 20.0, 30.0, 40.0])
    assert np.allclose(slide_m131n.y_centroid, [100.0, 200.0, 300.0, 400.0])
    assert "NEG_PROBE_1" not in slide_m131n.measured_genes
    assert slide_m131n.n_genes == 5

    # Missing, extra/mismatched, and duplicate cell_id MUST raise ValueError
    pq_missing = _write_gzipped_cells_parquet(tmp_path / "missing.parquet.gz", pq_shuffled_df.iloc[:3].copy())
    with pytest.raises(ValueError, match="Bijective cell_id alignment FAILED"):
        load_aligned_xenium_slide(
            slide_id="bad_missing", h5_path=h5_m131n, cells_parquet_path=pq_missing, stage="M7_M8", repo_root=tmp_path
        )

    pq_extra_df = pq_shuffled_df.copy()
    pq_extra_df.loc[0, "cell_id"] = "C_ROGUE"
    pq_extra = _write_gzipped_cells_parquet(tmp_path / "extra.parquet.gz", pq_extra_df)
    with pytest.raises(ValueError, match="Bijective cell_id alignment FAILED"):
        load_aligned_xenium_slide(
            slide_id="bad_extra", h5_path=h5_m131n, cells_parquet_path=pq_extra, stage="M7_M8", repo_root=tmp_path
        )

    pq_dup_df = pd.concat([pq_shuffled_df.iloc[:3], pq_shuffled_df.iloc[[0]]], ignore_index=True)
    pq_dup = _write_gzipped_cells_parquet(tmp_path / "dup.parquet.gz", pq_dup_df)
    with pytest.raises(ValueError, match="Duplicate cell_id"):
        load_aligned_xenium_slide(
            slide_id="bad_dup", h5_path=h5_m131n, cells_parquet_path=pq_dup, stage="M7_M8", repo_root=tmp_path
        )

    roi_m131n = partition_xenium_measured_rois(slide_m131n)
    assert roi_m131n.n_hepatocyte_markers_measured == 0
    assert roi_m131n.hepatocyte_roi_status == HEPATOCYTE_ROI_UNESTIMABLE
    assert roi_m131n.epcam_region_label == EPCAM_ROI_LABEL
    assert roi_m131n.stromal_region_label == STROMAL_ROI_LABEL
    assert roi_m131n.normal_cholangiocyte_epcam_disclosure is True
    # Verify actual emitted disclosure text (kills deleting wording while keeping flag=True!)
    assert "cholangiocytes" in roi_m131n.disclosure_note
    assert "EPCAM" in roi_m131n.disclosure_note
    assert "M131N" in roi_m131n.disclosure_note
    assert "tumor epithelium" in roi_m131n.disclosure_note
    assert roi_m131n.n_epcam_pos == 2
    assert roi_m131n.n_stromal == 1
    assert roi_m131n.n_other == 1

    # P1-9: Unmeasured EPCAM MUST NOT classify ACTA2+ cells as definite `EPCAM-_ACTA2+`!
    no_epcam_slide = XeniumSlideData(
        slide_id="NO_EPCAM_TEST",
        donor_id="M1",
        tissue_type="LM",
        cell_ids=np.asarray(["NE1", "NE2"], dtype=object),
        x_centroid=np.asarray([10.0, 20.0], dtype=np.float64),
        y_centroid=np.asarray([10.0, 20.0], dtype=np.float64),
        genes=np.asarray(["ACTA2", "HK_CTRL"], dtype=object),
        gene_ids=np.asarray(["ACTA2", "HK_CTRL"], dtype=object),
        matrix=sp.csr_matrix(np.array([[15, 10], [0, 10]], dtype=np.int32)),
        measured_genes=frozenset({"ACTA2", "HK_CTRL"}),
        qc_pass_mask=np.ones(2, dtype=bool),
        h5_path="",
        parquet_path="",
        was_reordered_to_align=False,
    )
    roi_no_epcam = partition_xenium_measured_rois(no_epcam_slide)
    assert roi_no_epcam.epcam_measured is False
    assert roi_no_epcam.n_stromal == 0

    # ------------------------------------------------------------------
    # 2. Public-API `r != s` self-exclusion AND `0 < d <= 30` inner-ring `d == 0` exclusion (`P0-11`)
    # ------------------------------------------------------------------
    lone_cids: List[str] = []
    lone_x: List[float] = []
    lone_y: List[float] = []
    lone_l: List[int] = []
    lone_r: List[int] = []
    lone_is_sr: List[int] = []
    for sx in range(1, 9):
        for sy in range(1, 9):
            lone_cids.append(f"LONE_BG_{sx}_{sy}")
            lone_x.append(sx * 15.0 + 7.5)
            lone_y.append(sy * 15.0 + 7.5)
            lone_l.append(0)
            lone_r.append(0)
            lone_is_sr.append(0)
    # 1 dual-positive sender/receiver cell at (50, 50) + 5 distinct co-located receivers at EXACT (50.0, 50.0) (`d == 0.0`!)
    lone_cids.append("DUAL_SELF_ONLY")
    lone_x.append(50.0)
    lone_y.append(50.0)
    lone_l.append(50)
    lone_r.append(50)
    lone_is_sr.append(1)
    for k in range(5):
        lone_cids.append(f"EXACT_ZERO_DIST_RECV_{k}")
        lone_x.append(50.0)
        lone_y.append(50.0)
        lone_l.append(0)
        lone_r.append(50)
        lone_is_sr.append(1)

    lone_counts = np.column_stack(
        [np.asarray(lone_l, dtype=np.int32), np.asarray(lone_r, dtype=np.int32), np.full(len(lone_cids), 10, dtype=np.int32)]
    )
    lone_h5 = make_synthetic_h5_matrix(
        tmp_path / "lone_self_excl.h5",
        genes=["SPP1", "CD44", "HK_CTRL"],
        barcodes=lone_cids,
        counts_cells_by_genes=lone_counts,
    )
    lone_pq = _write_gzipped_cells_parquet(
        tmp_path / "lone_self_excl_cells.parquet.gz",
        pd.DataFrame({"cell_id": lone_cids[::-1], "x_centroid": lone_x[::-1], "y_centroid": lone_y[::-1]}),
    )
    lone_slide = load_aligned_xenium_slide(
        slide_id="LONE_SELF_EXCL",
        h5_path=lone_h5,
        cells_parquet_path=lone_pq,
        stage="M7_M8",
        repo_root=tmp_path,
    )
    s_only_mask = np.asarray([cid == "DUAL_SELF_ONLY" for cid in lone_cids], dtype=bool)
    sr_mask = np.asarray(lone_is_sr, dtype=bool)
    # Descriptive inner ring (`0 < d <= 30`) MUST exclude BOTH `r == s` AND distinct cells at `d == 0.0`!
    res_self_only, ring_self_only = run_xenium_spatial_axis_test(
        slide=lone_slide,
        axis_id="SELF_AND_ZERO_DIST_EXCL_TEST",
        sender_subpop="Macrophage_Core",
        receiver_subpop="All_Myeloid",
        ligand_genes=("SPP1",),
        receptor_genes=("CD44",),
        sender_mask=s_only_mask,
        receiver_mask=sr_mask,
        n_perm=100,
    )
    assert res_self_only.tile_permutation_executed is False
    assert ring_self_only is not None
    assert ring_self_only.n_interior_senders == 1
    assert ring_self_only.mean_inner_neighbors == 0.0
    assert ring_self_only.mean_inner_r30_excl_self == 0.0
    assert ring_self_only.t_inner_0_30_excl_self == 0.0

    # Direct `d <= 30` disk (`min_radius_excl_um=None`) verification of `cell_id(r) != cell_id(s)` vs distinct cell at `d == 0`:
    # - Same `cell_id` ("C_SELF") at (50, 50) MUST be excluded even with `min_radius_excl_um=None`!
    # - Distinct `cell_id` ("C_DISTINCT_AT_0") at (50, 50) IS included in `d <= 30` disk (`min_radius_excl_um=None`),
    #   and excluded in `0 < d <= 30` inner ring (`min_radius_excl_um=0.0`)!
    r_disk_self, n_disk_self = compute_self_excluded_r30(
        sender_coords=np.array([[50.0, 50.0]], dtype=np.float64),
        sender_cell_ids=np.asarray(["C_SELF"], dtype=object),
        receiver_coords=np.array([[50.0, 50.0]], dtype=np.float64),
        receiver_cell_ids=np.asarray(["C_SELF"], dtype=object),
        receiver_expr=np.array([9.5], dtype=np.float64),
        radius_um=30.0,
        min_radius_excl_um=None,
    )
    assert int(n_disk_self[0]) == 0 and float(r_disk_self[0]) == 0.0
    r_disk_other, n_disk_other = compute_self_excluded_r30(
        sender_coords=np.array([[50.0, 50.0]], dtype=np.float64),
        sender_cell_ids=np.asarray(["C_SELF"], dtype=object),
        receiver_coords=np.array([[50.0, 50.0]], dtype=np.float64),
        receiver_cell_ids=np.asarray(["C_DISTINCT_AT_0"], dtype=object),
        receiver_expr=np.array([9.5], dtype=np.float64),
        radius_um=30.0,
        min_radius_excl_um=None,
    )
    assert int(n_disk_other[0]) == 1 and math.isclose(float(r_disk_other[0]), 9.5, abs_tol=1e-12)

    # ------------------------------------------------------------------
    # 3. P0-1 Tie Fixture (8 identical receiver fields, 24 senders -> b == 1000, p == 1.0!)
    #    AND P0-2 Exchangeable-Sender Gate (8 empty exchangeable tiles + 1 singleton 20-sender tile -> NE!)
    # ------------------------------------------------------------------
    tie_cids: List[str] = []
    tie_x: List[float] = []
    tie_y: List[float] = []
    tie_l: List[int] = []
    tie_r: List[int] = []
    tie_ep: List[int] = []
    tie_is_s: List[int] = []
    tie_is_r: List[int] = []
    for t_ix in range(8):
        cids, xs, ys, ligs, recs, epcs, is_s, is_r = _populate_tile_with_support_subgrids(
            tile_ix=t_ix,
            tile_iy=0,
            n_senders_core=3,
            n_receivers_in_tile=6,
            colocalize_receivers_with_senders=False,  # IDENTICAL local geometry across all 8 tiles!
            sender_lig_count=37,
            recv_high_count=29,
            cell_id_prefix="IDENT8",
        )
        tie_cids.extend(cids); tie_x.extend(xs); tie_y.extend(ys); tie_l.extend(ligs)
        tie_rec_list = recs
        tie_r.extend(tie_rec_list); tie_ep.extend(epcs); tie_is_s.extend(is_s); tie_is_r.extend(is_r)

    tie_slide = XeniumSlideData(
        slide_id="IDENTICAL_8_TILES",
        donor_id="M1",
        tissue_type="LM",
        cell_ids=np.asarray(tie_cids, dtype=object),
        x_centroid=np.asarray(tie_x, dtype=np.float64),
        y_centroid=np.asarray(tie_y, dtype=np.float64),
        genes=np.asarray(["SPP1", "CD44", "EPCAM", "HK_CTRL"], dtype=object),
        gene_ids=np.asarray(["SPP1", "CD44", "EPCAM", "HK_CTRL"], dtype=object),
        matrix=sp.csr_matrix(
            np.column_stack([tie_l, tie_r, tie_ep, np.full(len(tie_cids), 11, dtype=np.int32)])
        ),
        measured_genes=frozenset({"SPP1", "CD44", "EPCAM", "HK_CTRL"}),
        qc_pass_mask=np.ones(len(tie_cids), dtype=bool),
        h5_path="",
        parquet_path="",
        was_reordered_to_align=False,
    )
    tie_job = dict(
        slide=tie_slide,
        axis_id="AX_TIE_8",
        sender_subpop="Macrophage_Core",
        receiver_subpop="CD8_T",
        ligand_genes=("SPP1",),
        receptor_genes=("CD44",),
        sender_mask=np.asarray(tie_is_s, dtype=bool),
        receiver_mask=np.asarray(tie_is_r, dtype=bool),
        n_perm=1000,
    )
    res_tie, _ = run_xenium_spatial_axis_test(**tie_job)
    res_tie_parallel, _ = run_xenium_spatial_axis_test(**tie_job, n_workers=2)
    assert json.dumps(res_tie_parallel.to_dict()) == json.dumps(res_tie.to_dict())
    assert res_tie.status == "OK_PERMUTATION_TESTED"
    assert res_tie.t_sp_obs > 0.0
    # Kills P0-1 AND kills broken receiver-field translation (off-diagonal swaps would drop to 0 if untranslated!)
    assert res_tie.n_perm_ge_obs == 1000
    assert math.isclose(res_tie.p_value_mc, 1.0, rel_tol=0.0, abs_tol=1e-15)
    assert math.isclose(res_tie.perm_mean, res_tie.t_sp_obs, rel_tol=0.0, abs_tol=1e-12)

    # P0-2 Probe: 8 exchangeable tiles (`epcam_pos_fraction=0.0`) have ZERO senders;
    # 1 singleton non-exchangeable tile `(8, 0)` (`epcam_pos_fraction=0.75`) has all 20 senders -> MUST be SLIDE_SPATIAL_NE!
    p02_cids: List[str] = []
    p02_x: List[float] = []
    p02_y: List[float] = []
    p02_l: List[int] = []
    p02_r: List[int] = []
    p02_ep: List[int] = []
    p02_is_s: List[int] = []
    p02_is_r: List[int] = []
    for t_ix in range(8):
        cids, xs, ys, ligs, recs, epcs, is_s, is_r = _populate_tile_with_support_subgrids(
            tile_ix=t_ix, tile_iy=0, n_senders_core=0, n_receivers_in_tile=6,
            colocalize_receivers_with_senders=False, epcam_pos_fraction=0.0, cell_id_prefix="EXCH0",
        )
        p02_cids.extend(cids); p02_x.extend(xs); p02_y.extend(ys); p02_l.extend(ligs)
        p02_r.extend(recs); p02_ep.extend(epcs); p02_is_s.extend(is_s); p02_is_r.extend(is_r)
    cids, xs, ys, ligs, recs, epcs, is_s, is_r = _populate_tile_with_support_subgrids(
        tile_ix=8, tile_iy=0, n_senders_core=22, n_receivers_in_tile=12,
        colocalize_receivers_with_senders=False, epcam_pos_fraction=0.75, cell_id_prefix="SINGLE22",
    )
    p02_cids.extend(cids); p02_x.extend(xs); p02_y.extend(ys); p02_l.extend(ligs)
    p02_r.extend(recs); p02_ep.extend(epcs); p02_is_s.extend(is_s); p02_is_r.extend(is_r)
    p02_slide = XeniumSlideData(
        slide_id="P02_SINGLETON_SENDERS",
        donor_id="M1",
        tissue_type="LM",
        cell_ids=np.asarray(p02_cids, dtype=object),
        x_centroid=np.asarray(p02_x, dtype=np.float64),
        y_centroid=np.asarray(p02_y, dtype=np.float64),
        genes=np.asarray(["SPP1", "CD44", "EPCAM", "HK_CTRL"], dtype=object),
        gene_ids=np.asarray(["SPP1", "CD44", "EPCAM", "HK_CTRL"], dtype=object),
        matrix=sp.csr_matrix(
            np.column_stack([p02_l, p02_r, p02_ep, np.full(len(p02_cids), 10, dtype=np.int32)])
        ),
        measured_genes=frozenset({"SPP1", "CD44", "EPCAM", "HK_CTRL"}),
        qc_pass_mask=np.ones(len(p02_cids), dtype=bool),
        h5_path="",
        parquet_path="",
        was_reordered_to_align=False,
    )
    res_p02, _ = run_xenium_spatial_axis_test(
        slide=p02_slide,
        axis_id="AX_P02",
        sender_subpop="Macrophage_Core",
        receiver_subpop="CD8_T",
        ligand_genes=("SPP1",),
        receptor_genes=("CD44",),
        sender_mask=np.asarray(p02_is_s, dtype=bool),
        receiver_mask=np.asarray(p02_is_r, dtype=bool),
        n_perm=200,
    )
    assert res_p02.status == "SLIDE_SPATIAL_NE"
    assert res_p02.tile_permutation_executed is False
    assert res_p02.n_interior_senders == 0
    assert res_p02.n_interior_senders_all_eligible == 22
    assert math.isnan(res_p02.p_value_mc)

    # ------------------------------------------------------------------
    # 4. Independently Enumerable 8-Tile Swap Fixture (`P0-14`):
    #    - 8 tiles (0..7), 3 senders per tile (24 senders total).
    #    - Tile 0 senders have L=30; tiles 1..7 senders have L=0 (so ONLY pi[0] contributes!).
    #    - Receiver fields: tiles {0, 1} have R=10 (tie with obs!); tiles {2, 3} have R=80 (> obs!);
    #      tiles {4, 5, 6, 7} have R=0 (< obs!).
    #    Kills `force b=0`, kills strict `>` tail (`{2,3}` vs `{0,1,2,3}`), AND kills broken translation!
    # ------------------------------------------------------------------
    comb_cids: List[str] = []
    comb_x: List[float] = []
    comb_y: List[float] = []
    comb_l: List[int] = []
    comb_r: List[int] = []
    comb_ep: List[int] = []
    comb_is_s: List[int] = []
    comb_is_r: List[int] = []
    tile_r_levels = [10, 10, 80, 80, 0, 0, 0, 0]
    for t_ix, r_val in enumerate(tile_r_levels):
        cids, xs, ys, ligs, recs, epcs, is_s, is_r = _populate_tile_with_support_subgrids(
            tile_ix=t_ix,
            tile_iy=0,
            n_senders_core=3,
            n_receivers_in_tile=6,
            colocalize_receivers_with_senders=False,
            sender_lig_count=(30 if t_ix == 0 else 0),
            recv_high_count=r_val,
            cell_id_prefix="COMB8",
        )
        comb_cids.extend(cids); comb_x.extend(xs); comb_y.extend(ys); comb_l.extend(ligs)
        comb_r.extend(recs); comb_ep.extend(epcs); comb_is_s.extend(is_s); comb_is_r.extend(is_r)

    comb_slide = XeniumSlideData(
        slide_id="COMBINATORIAL_8_SLIDE",
        donor_id="M2",
        tissue_type="LM",
        cell_ids=np.asarray(comb_cids, dtype=object),
        x_centroid=np.asarray(comb_x, dtype=np.float64),
        y_centroid=np.asarray(comb_y, dtype=np.float64),
        genes=np.asarray(["SPP1", "CD44", "EPCAM", "HK_CTRL"], dtype=object),
        gene_ids=np.asarray(["SPP1", "CD44", "EPCAM", "HK_CTRL"], dtype=object),
        matrix=sp.csr_matrix(
            np.column_stack([comb_l, comb_r, comb_ep, np.full(len(comb_cids), 10, dtype=np.int32)])
        ),
        measured_genes=frozenset({"SPP1", "CD44", "EPCAM", "HK_CTRL"}),
        qc_pass_mask=np.ones(len(comb_cids), dtype=bool),
        h5_path="",
        parquet_path="",
        was_reordered_to_align=False,
    )
    b_comb = 400
    indep_rng = make_numpy_rng("xenium_perm", "COMBINATORIAL_8_SLIDE", "AX_COMB")
    indep_perms = [indep_rng.permutation(8) for _ in range(b_comb)]
    expected_b_closed_tail = sum(1 for p in indep_perms if int(p[0]) in {0, 1, 2, 3})
    expected_b_strict_gt = sum(1 for p in indep_perms if int(p[0]) in {2, 3})
    assert expected_b_closed_tail > expected_b_strict_gt + 50
    expected_p_comb = float(expected_b_closed_tail + 1) / float(b_comb + 1)

    res_comb, _ = run_xenium_spatial_axis_test(
        slide=comb_slide,
        axis_id="AX_COMB",
        sender_subpop="Macrophage_Core",
        receiver_subpop="CD8_T",
        ligand_genes=("SPP1",),
        receptor_genes=("CD44",),
        sender_mask=np.asarray(comb_is_s, dtype=bool),
        receiver_mask=np.asarray(comb_is_r, dtype=bool),
        n_perm=b_comb,
    )
    assert res_comb.n_perm_ge_obs == expected_b_closed_tail
    assert math.isclose(res_comb.p_value_mc, expected_p_comb, rel_tol=0.0, abs_tol=1e-15)

    # ------------------------------------------------------------------
    # 5. 12-tile geometric containment, brute-force T_sp parity, empirical cell_id overlap on distinct names,
    #    and non-identity multi-value across-slide BH!
    # ------------------------------------------------------------------
    all_cids: List[str] = []
    all_x: List[float] = []
    all_y: List[float] = []
    all_lig: List[int] = []
    all_rec: List[int] = []
    all_epc: List[int] = []
    all_is_s: List[int] = []
    all_is_r: List[int] = []

    for t_ix in range(10):
        cids, xs, ys, ligs, recs, epcs, is_s, is_r = _populate_tile_with_support_subgrids(
            tile_ix=t_ix, tile_iy=0, n_senders_core=3, n_receivers_in_tile=(4 if t_ix == 0 else 6),
            colocalize_receivers_with_senders=True, cell_id_prefix="ELIG",
        )
        all_cids.extend(cids); all_x.extend(xs); all_y.extend(ys); all_lig.extend(ligs)
        all_rec.extend(recs); all_epc.extend(epcs); all_is_s.extend(is_s); all_is_r.extend(is_r)

    all_cids.extend(["CORNER_IN_45_45", "OUTSIDE_CORE_44_9", "RECV_EXACT_30UM", "RECV_OUTSIDE_30_1UM"])
    all_x.extend([45.0, 44.9, 15.0, 14.9])
    all_y.extend([45.0, 50.0, 45.0, 45.0])
    all_lig.extend([25, 25, 0, 0])
    all_rec.extend([0, 0, 60, 999])
    all_epc.extend([0, 0, 0, 0])
    all_is_s.extend([1, 1, 0, 0])
    all_is_r.extend([0, 0, 1, 1])

    cids, xs, ys, ligs, recs, epcs, is_s, is_r = _populate_tile_with_support_subgrids(
        tile_ix=10, tile_iy=0, n_senders_core=4, n_receivers_in_tile=8,
        colocalize_receivers_with_senders=True, omit_one_support_subgrid=True, cell_id_prefix="HOLE63",
    )
    all_cids.extend(cids); all_x.extend(xs); all_y.extend(ys); all_lig.extend(ligs)
    all_rec.extend(recs); all_epc.extend(epcs); all_is_s.extend(is_s); all_is_r.extend(is_r)

    cids, xs, ys, ligs, recs, epcs, is_s, is_r = _populate_tile_with_support_subgrids(
        tile_ix=11, tile_iy=0, n_senders_core=4, n_receivers_in_tile=4,
        colocalize_receivers_with_senders=True, omit_one_support_subgrid=False, cell_id_prefix="LOWRECV4",
    )
    all_cids.extend(cids); all_x.extend(xs); all_y.extend(ys); all_lig.extend(ligs)
    all_rec.extend(recs); all_epc.extend(epcs); all_is_s.extend(is_s); all_is_r.extend(is_r)

    n_tot = len(all_cids)
    mat_counts = np.column_stack(
        [
            np.asarray(all_lig, dtype=np.int32),
            np.asarray(all_rec, dtype=np.int32),
            np.asarray(all_epc, dtype=np.int32),
            np.full(n_tot, 10, dtype=np.int32),
            np.full(n_tot, 7, dtype=np.int32),
        ]
    )
    slide_h5 = make_synthetic_h5_matrix(
        tmp_path / "GSM9815454_tumor1_M242T_cell_feature_matrix.h5",
        genes=["SPP1", "CD44", "EPCAM", "HK_CTRL", "NEG_CTRL_X"],
        barcodes=all_cids,
        counts_cells_by_genes=mat_counts,
        feature_types=["Gene Expression", "Gene Expression", "Gene Expression", "Gene Expression", "Negative Control Probe"],
    )
    shuf_order = make_numpy_rng("test15_shuffle_pq", 1).permutation(n_tot)
    slide_pq = _write_gzipped_cells_parquet(
        tmp_path / "GSM9815454_tumor1_M242T_cells.parquet.gz",
        pd.DataFrame(
            {
                "cell_id": [all_cids[i] for i in shuf_order],
                "x_centroid": [all_x[i] for i in shuf_order],
                "y_centroid": [all_y[i] for i in shuf_order],
            }
        ),
    )
    syn_slide = load_aligned_xenium_slide(
        slide_id="GSM9815454_tumor1_M242T",
        h5_path=slide_h5,
        cells_parquet_path=slide_pq,
        donor_id="M242",
        tissue_type="LM",
        stage="M7_M8",
        repo_root=tmp_path,
    )
    tiles_info, *_ = compute_tile_occupancy_proxy_mask(
        x_centroid=syn_slide.x_centroid,
        y_centroid=syn_slide.y_centroid,
        qc_pass_mask=syn_slide.qc_pass_mask,
    )
    assert tiles_info[(10, 0)].n_support_subgrids_occupied == 63
    assert tiles_info[(10, 0)].passes_support_proxy_mask is False

    sender_mask = np.asarray(all_is_s, dtype=bool)
    recv_mask = np.asarray(all_is_r, dtype=bool)
    expected_n_core, expected_t_sp = _independent_bruteforce_t_sp(
        cell_ids=all_cids,
        x=all_x,
        y=all_y,
        counts_mat=mat_counts[:, :4],
        lig_col=0,
        rec_col=1,
        sender_mask=sender_mask,
        receiver_mask=recv_mask,
        eligible_tile_keys={(t, 0) for t in range(10)},
        radius_um=30.0,
    )
    assert expected_n_core == 31

    res_disjoint_1, ring_none = run_xenium_spatial_axis_test(
        slide=syn_slide,
        axis_id="Macrophage_Core__CD8_T__SPP1__CD44",
        sender_subpop="Macrophage_Core",
        receiver_subpop="CD8_T",
        ligand_genes=("SPP1",),
        receptor_genes=("CD44",),
        sender_mask=sender_mask,
        receiver_mask=recv_mask,
        n_perm=200,
    )
    assert ring_none is None
    assert res_disjoint_1.tile_permutation_executed is True
    assert res_disjoint_1.n_tiles_eligible_pool == 10
    assert res_disjoint_1.n_interior_senders == expected_n_core
    assert math.isclose(res_disjoint_1.t_sp_obs, expected_t_sp, rel_tol=0.0, abs_tol=1e-12)
    assert res_disjoint_1.p_value_mc < 0.05

    # Mutation kill: empirical cell_id overlap between DIFFERENTLY NAMED subpopulations MUST refuse tile swap!
    overlap_recv_mask = recv_mask.copy()
    first_sender_idx = int(np.flatnonzero(sender_mask)[0])
    overlap_recv_mask[first_sender_idx] = True
    res_emp_ov, ring_emp_ov = run_xenium_spatial_axis_test(
        slide=syn_slide,
        axis_id="EMPIRICAL_OVERLAP_DISTINCT_NAMES",
        sender_subpop="Macrophage_Core",
        receiver_subpop="CD8_T",  # Structurally distinct names, but 1 shared cell_id!
        ligand_genes=("SPP1",),
        receptor_genes=("CD44",),
        sender_mask=sender_mask,
        receiver_mask=overlap_recv_mask,
        n_perm=200,
    )
    assert res_emp_ov.subpops_disjoint is False
    assert res_emp_ov.disjoint_reason == "EMPIRICAL_CELL_ID_OVERLAP"
    assert res_emp_ov.tile_permutation_executed is False
    assert math.isnan(res_emp_ov.p_value_mc)
    assert ring_emp_ov is not None and ring_emp_ov.n_overlap_cells == 1

    # P2-1 Regression: Missing ligand gene MUST NOT erase known empirical cell overlap or routing!
    res_miss_homo, ring_miss_homo = run_xenium_spatial_axis_test(
        slide=syn_slide,
        axis_id="MISSING_LIG_HOMOTYPIC",
        sender_subpop="All_Myeloid",
        receiver_subpop="All_Myeloid",
        ligand_genes=("UNMEASURED_LIG_X",),
        receptor_genes=("CD44",),
        sender_mask=sender_mask,
        receiver_mask=sender_mask,
        n_perm=50,
    )
    assert res_miss_homo.status == "SLIDE_SPATIAL_MISSING_GENES"
    assert res_miss_homo.subpops_disjoint is False
    assert ring_miss_homo is not None and ring_miss_homo.n_overlap_cells == int(np.sum(sender_mask & syn_slide.qc_pass_mask))

    res_miss_emp, ring_miss_emp = run_xenium_spatial_axis_test(
        slide=syn_slide,
        axis_id="MISSING_LIG_EMPIRICAL_OVERLAP",
        sender_subpop="Macrophage_Core",
        receiver_subpop="CD8_T",
        ligand_genes=("UNMEASURED_LIG_X",),
        receptor_genes=("CD44",),
        sender_mask=sender_mask,
        receiver_mask=overlap_recv_mask,
        n_perm=50,
    )
    assert res_miss_emp.status == "SLIDE_SPATIAL_MISSING_GENES"
    assert res_miss_emp.subpops_disjoint is False
    assert ring_miss_emp is not None and ring_miss_emp.n_overlap_cells == 1

    # Mutation kill: Multi-value across-slide BH (`0.01, 0.04, 0.50` -> `0.03, 0.06, 0.50` != identity!)
    r_bh_1 = type(res_disjoint_1)(**{**res_disjoint_1.__dict__, "slide_id": "S1", "p_value_mc": 0.01})
    r_bh_2 = type(res_disjoint_1)(**{**res_disjoint_1.__dict__, "slide_id": "S2", "p_value_mc": 0.04})
    r_bh_3 = type(res_disjoint_1)(**{**res_disjoint_1.__dict__, "slide_id": "S3", "p_value_mc": 0.50})
    r_bh_ne = type(res_disjoint_1)(
        **{**res_disjoint_1.__dict__, "slide_id": "S_NE", "tile_permutation_executed": False, "p_value_mc": float("nan")}
    )
    bh_multi = apply_across_slide_bh_to_spatial_results([r_bh_1, r_bh_2, r_bh_3, r_bh_ne])
    assert math.isclose(bh_multi[0].fdr_bh, 0.03, abs_tol=1e-12)
    assert math.isclose(bh_multi[1].fdr_bh, 0.06, abs_tol=1e-12)
    assert math.isclose(bh_multi[2].fdr_bh, 0.50, abs_tol=1e-12)
    assert math.isnan(bh_multi[3].fdr_bh)

    # ------------------------------------------------------------------
    # 6. Kleene three-valued gating on Xenium targeted panel (INCLUDING 0-row lineage slice `P1-9`!)
    # ------------------------------------------------------------------
    lin_cfg = yaml.safe_load((repo_root / "configs" / "frozen_lineage_gate.yaml").read_text(encoding="utf-8"))
    sub_cfg = yaml.safe_load((repo_root / "configs" / "frozen_subpop_gates.yaml").read_text(encoding="utf-8"))
    # Panel has CD3D, CD3E, LYZ, CSF1R, C1QA, C1QB, CD68, MRC1, HK1 (0 assigned T cells AND omits CD4/FOXP3/IL2RA!)
    zero_t_genes = ["CD3D", "CD3E", "LYZ", "CSF1R", "C1QA", "C1QB", "CD68", "MRC1", "HK1"]
    zero_t_counts = np.array([[0, 0, 25, 25, 25, 25, 25, 25, 10]], dtype=np.int32)
    zero_t_slide = XeniumSlideData(
        slide_id="KLEENE_ZERO_T_ROW",
        donor_id="M1",
        tissue_type="LM",
        cell_ids=np.asarray(["M_ONLY"], dtype=object),
        x_centroid=np.asarray([10.0], dtype=np.float64),
        y_centroid=np.asarray([10.0], dtype=np.float64),
        genes=np.asarray(zero_t_genes, dtype=object),
        gene_ids=np.asarray(zero_t_genes, dtype=object),
        matrix=sp.csr_matrix(zero_t_counts),
        measured_genes=frozenset(zero_t_genes),
        qc_pass_mask=np.ones(1, dtype=bool),
        h5_path="",
        parquet_path="",
        was_reordered_to_align=False,
    )
    gated_zero_t = gate_xenium_subpopulations_kleene(zero_t_slide, lineage_gate_cfg=lin_cfg, subpop_cfg=sub_cfg)
    assert gated_zero_t["All_T_NK"][0] == SUBPOP_MEASURABLE
    assert gated_zero_t["CD4_Conv"][0] == "SUBPOP_UNMEASURABLE"
    assert gated_zero_t["CD8_T"][0] == "SUBPOP_UNMEASURABLE"


@pytest.mark.stage_m7
def test_strict_denom_liana_rejects_single_lib_100_to_50_fallback_and_keeps_full_bh_family() -> None:
    """Hand-derived verification of strict-denom LIANA+: 100->50 rejection, `ABSTAIN_LOW_CELL_COUNT` 12-cell bags
    retained (`P0-8`), post-collapse `n_lesions_total=11` vs `n_libraries_total=12` (`P1-8`), finite exploratory
    HK-missing scores strictly isolated from family aggregation (`P0-14`), and full-family BH.
    """
    hk_genes = [f"HK_{i:03d}" for i in range(10)]
    extra_bg = [f"EXTRA_{i:03d}" for i in range(10)]
    all_genes = [*hk_genes, "LIG_A", "LIG_B", "REC_A", "REC_B", *extra_bg]

    def _make_bag_and_eval(
        *,
        donor_uid: str,
        tissue_type: str,
        library_uid: str,
        lineage: str = "Myeloid",
        subpop: str = "All_Myeloid",
        n_cells: int = 12,
        hk_per_gene: int = 96,
        lig_a: int = 10,
        lig_b: int = 10,
        rec_a: int = 10,
        rec_b: int = 10,
        extra_bg_count: int = 0,
        missing_genes: Sequence[str] = (),
        m2_is_eligible: Optional[bool] = None,
        m2_bag_status: Optional[str] = None,
    ) -> Tuple[BagExpressionInput, BagSubpopEvaluation]:
        row = [hk_per_gene] * 10 + [lig_a, lig_b, rec_a, rec_b] + [extra_bg_count] * 10
        mat = sp.csr_matrix(np.tile(np.asarray(row, dtype=np.int32), (n_cells, 1)))
        meas = set(all_genes) - set(missing_genes)
        elig = (n_cells >= 50) if m2_is_eligible is None else bool(m2_is_eligible)
        bstat = ("ELIGIBLE" if elig else "ABSTAIN_LOW_CELL_COUNT") if m2_bag_status is None else str(m2_bag_status)
        bag = BagExpressionInput(
            cohort_id="GSE225857",
            donor_uid=donor_uid,
            tissue_type=tissue_type,
            lesion_uid=f"{donor_uid}_{tissue_type}_{library_uid}",
            library_uid=library_uid,
            lineage=lineage,
            barcodes=np.asarray([f"{library_uid}_c{i}" for i in range(n_cells)], dtype=object),
            genes=np.asarray(all_genes, dtype=object),
            matrix=mat,
            value_scale="raw_counts",
            measured_genes=frozenset(meas),
            is_eligible=elig,
            bag_status=bstat,
        )
        gate_res = SubpopGateResult(
            lineage=lineage,
            n_cells=n_cells,
            marker_results={},
            subpop_status={subpop: SUBPOP_MEASURABLE},
            missing_required_sets={},
            precondition_truth={},
            subpop_masks={subpop: np.ones(n_cells, dtype=bool)},
            disjoint_labels=np.full(n_cells, subpop, dtype=object),
        )
        ev = BagSubpopEvaluation(
            bag_key=bag.bag_key,
            cohort_id=bag.cohort_id,
            donor_uid=bag.donor_uid,
            tissue_type=bag.tissue_type,
            lesion_uid=bag.lesion_uid,
            library_uid=bag.library_uid,
            lineage=lineage,
            n_lineage_cells=n_cells,
            gate_axis_cov=1.0,
            gate_result=gate_res,
            subpop_counts={subpop: n_cells},
            subpop_proportions={subpop: 1.0},
            subpop_eligible_ge_20={subpop: n_cells >= 20},
            n_subpop_ambiguous=0,
        )
        return bag, ev

    # 1. Multi-subunit complex exact hand-derived math (`sqrt(40 * 90) == 60.0`)
    b_s_cplx, e_s_cplx = _make_bag_and_eval(
        donor_uid="DC", tissue_type="PT", library_uid="L_CPLX", lineage="Myeloid", subpop="All_Myeloid",
        hk_per_gene=95, lig_a=16, lig_b=4, rec_a=21, rec_b=9, extra_bg_count=200,
    )
    b_r_cplx, e_r_cplx = _make_bag_and_eval(
        donor_uid="DC", tissue_type="PT", library_uid="L_CPLX", lineage="T_NK", subpop="All_T_NK",
        hk_per_gene=95, lig_a=16, lig_b=4, rec_a=21, rec_b=9, extra_bg_count=200,
    )
    axis_complex = {
        "axis_id": "AX_COMPLEX_CROSS_LIN",
        "sender_lineage": "Myeloid",
        "sender_subpop": "All_Myeloid",
        "receiver_lineage": "T_NK",
        "receiver_subpop": "All_T_NK",
        "ligand_genes": ("LIG_A", "LIG_B"),
        "receptor_genes": ("REC_A", "REC_B"),
        "hk_genes": tuple(hk_genes),
        "g_lr_denom": tuple([*hk_genes, "LIG_A", "LIG_B", "REC_A", "REC_B"]),
        "direction": 1,
    }
    res_cplx = score_library_pair_strict_denom(
        sender_bag=b_s_cplx, receiver_bag=b_r_cplx, sender_eval=e_s_cplx, receiver_eval=e_r_cplx, axis=axis_complex
    )
    assert res_cplx["status"] == LR_MAIN_OK
    assert math.isclose(res_cplx["score"], 60.0, rel_tol=0.0, abs_tol=1e-12)

    # 2. Exact 100 -> 50 single-lib fallback artifact elimination + State 1 > State 2 priority
    axis_1 = {
        "axis_id": "AX_1_MISSING_HK",
        "sender_lineage": "Myeloid",
        "sender_subpop": "All_Myeloid",
        "receiver_lineage": "Myeloid",
        "receiver_subpop": "All_Myeloid",
        "ligand_genes": ("LIG_A",),
        "receptor_genes": ("REC_A",),
        "hk_genes": tuple(hk_genes),
        "g_lr_denom": tuple([*hk_genes, "LIG_A", "REC_A"]),
        "direction": 1,
    }
    b_pt, e_pt = _make_bag_and_eval(
        donor_uid="D1", tissue_type="PT", library_uid="L_PT", hk_per_gene=98, lig_a=10, lig_b=0, rec_a=10, rec_b=0
    )
    b_lm_miss, e_lm_miss = _make_bag_and_eval(
        donor_uid="D1", tissue_type="LM", library_uid="L_LM_MISS", hk_per_gene=98, lig_a=10, lig_b=0, rec_a=10, rec_b=0,
        extra_bg_count=100, missing_genes=("HK_000",),
    )
    res_pt = score_library_pair_strict_denom(sender_bag=b_pt, receiver_bag=b_pt, sender_eval=e_pt, receiver_eval=e_pt, axis=axis_1)
    res_lm = score_library_pair_strict_denom(sender_bag=b_lm_miss, receiver_bag=b_lm_miss, sender_eval=e_lm_miss, receiver_eval=e_lm_miss, axis=axis_1)
    assert res_pt["status"] == LR_MAIN_OK and math.isclose(res_pt["score"], 100.0, abs_tol=1e-12)
    assert res_lm["status"] == LR_MAIN_NE_INCOMPLETE_DENOM and math.isnan(res_lm["score"])

    exp_lm = score_lr_axis_exploratory_single_lib_fallback(
        sender_bag=b_lm_miss, receiver_bag=b_lm_miss, sender_eval=e_lm_miss, receiver_eval=e_lm_miss,
        axis=axis_1, gate_axis_genes=all_genes, main_strict_status=res_lm["status"],
    )
    expected_exp_score = 10000.0 * 10.0 / float(9 * 98 + 10 + 10 + 10 * 100)
    assert exp_lm["analysis_role"] == EXPLORATORY_ROLE_TAG
    assert math.isclose(exp_lm["exploratory_single_lib_score"], expected_exp_score, abs_tol=1e-12)

    b_low9, e_low9 = _make_bag_and_eval(donor_uid="D2", tissue_type="PT", library_uid="L_LOW9", n_cells=9, hk_per_gene=98)
    b_both, e_both = _make_bag_and_eval(
        donor_uid="D2", tissue_type="LM", library_uid="L_BOTH", n_cells=5, hk_per_gene=98, missing_genes=("HK_000",)
    )
    assert score_library_pair_strict_denom(sender_bag=b_low9, receiver_bag=b_low9, sender_eval=e_low9, receiver_eval=e_low9, axis=axis_1)["status"] == LR_MAIN_NE_LOW_SUBPOP
    assert score_library_pair_strict_denom(sender_bag=b_both, receiver_bag=b_both, sender_eval=e_both, receiver_eval=e_both, axis=axis_1)["status"] == LR_MAIN_NE_INCOMPLETE_DENOM

    b_zero, e_zero = _make_bag_and_eval(donor_uid="DZ", tissue_type="PT", library_uid="L_ZERO", hk_per_gene=99, lig_a=0, rec_a=10)
    res_zero = score_library_pair_strict_denom(sender_bag=b_zero, receiver_bag=b_zero, sender_eval=e_zero, receiver_eval=e_zero, axis=axis_1)
    assert res_zero["status"] == LR_MAIN_OK and res_zero["score"] == 0.0

    # 3. Family aggregation on 12-cell M2 `ABSTAIN_LOW_CELL_COUNT` bags (`is_eligible=False`, P0-8!)
    #    + post-collapse lesion count (11 distinct lesions across 12 libraries + 2 trap libraries = 13 lesions / 14 libraries, P1-8!)
    #    + finite exploratory score trap (`D_TRAP`: PT complete=100.0, LM missing `HK_000` with FINITE exploratory score=900.0;
    #      kills ANY leakage of exploratory scores into family lesion aggregation, P0-14!)
    bags_fam: List[BagExpressionInput] = []
    evals_fam: Dict[str, BagSubpopEvaluation] = {}
    for d_i in range(5):
        b_p, e_p = _make_bag_and_eval(
            donor_uid=f"D{d_i}", tissue_type="PT", library_uid=f"D{d_i}_PT",
            n_cells=12, m2_is_eligible=False, m2_bag_status="ABSTAIN_LOW_CELL_COUNT",
            hk_per_gene=98, lig_a=10, lig_b=0, rec_a=10, rec_b=0,
        )
        bags_fam.append(b_p); evals_fam[b_p.bag_key] = e_p
        if d_i == 0:
            b_l1a, e_l1a = _make_bag_and_eval(
                donor_uid="D0", tissue_type="LM", library_uid="D0_LM_A_rep1",
                n_cells=12, m2_is_eligible=False, m2_bag_status="ABSTAIN_LOW_CELL_COUNT",
                hk_per_gene=96, lig_a=20, lig_b=0, rec_a=20, rec_b=0,
            )
            b_l1b, e_l1b = _make_bag_and_eval(
                donor_uid="D0", tissue_type="LM", library_uid="D0_LM_A_rep2",
                n_cells=12, m2_is_eligible=False, m2_bag_status="ABSTAIN_LOW_CELL_COUNT",
                hk_per_gene=96, lig_a=20, lig_b=0, rec_a=20, rec_b=0,
            )
            b_l1a = BagExpressionInput(**{**b_l1a.__dict__, "lesion_uid": "D0_LM_LESION_A"})
            b_l1b = BagExpressionInput(**{**b_l1b.__dict__, "lesion_uid": "D0_LM_LESION_A"})
            e_l1a.lesion_uid = "D0_LM_LESION_A"
            e_l1b.lesion_uid = "D0_LM_LESION_A"
            b_l2, e_l2 = _make_bag_and_eval(
                donor_uid="D0", tissue_type="LM", library_uid="D0_LM_B",
                n_cells=12, m2_is_eligible=False, m2_bag_status="ABSTAIN_LOW_CELL_COUNT",
                hk_per_gene=92, lig_a=40, lig_b=0, rec_a=40, rec_b=0,
            )
            bags_fam.extend([b_l1a, b_l1b, b_l2])
            evals_fam[b_l1a.bag_key] = e_l1a; evals_fam[b_l1b.bag_key] = e_l1b; evals_fam[b_l2.bag_key] = e_l2
        else:
            b_l, e_l = _make_bag_and_eval(
                donor_uid=f"D{d_i}", tissue_type="LM", library_uid=f"D{d_i}_LM",
                n_cells=12, m2_is_eligible=False, m2_bag_status="ABSTAIN_LOW_CELL_COUNT",
                hk_per_gene=96, lig_a=20, lig_b=0, rec_a=20, rec_b=0,
            )
            bags_fam.append(b_l); evals_fam[b_l.bag_key] = e_l

    # Add D_TRAP: PT complete (score=100.0), LM missing ONLY `HK_000` with huge L=90, R=90 (finite exploratory score ~833.33!)
    b_trap_pt, e_trap_pt = _make_bag_and_eval(
        donor_uid="D_TRAP", tissue_type="PT", library_uid="D_TRAP_PT",
        n_cells=12, m2_is_eligible=False, m2_bag_status="ABSTAIN_LOW_CELL_COUNT",
        hk_per_gene=98, lig_a=10, lig_b=0, rec_a=10, rec_b=0,
    )
    b_trap_lm, e_trap_lm = _make_bag_and_eval(
        donor_uid="D_TRAP", tissue_type="LM", library_uid="D_TRAP_LM_HK_MISS",
        n_cells=12, m2_is_eligible=False, m2_bag_status="ABSTAIN_LOW_CELL_COUNT",
        hk_per_gene=100, lig_a=90, lig_b=0, rec_a=90, rec_b=0, missing_genes=("HK_000",),
    )
    bags_fam.extend([b_trap_pt, b_trap_lm])
    evals_fam[b_trap_pt.bag_key] = e_trap_pt
    evals_fam[b_trap_lm.bag_key] = e_trap_lm

    axis_est = {**axis_1, "axis_id": "AX_ESTIMABLE"}
    # Second axis misses HK_999 (absent from measured_genes on ALL bags, while LIG_A & REC_A ARE measured -> ALL 14 libraries produce finite exploratory scores!)
    axis_hk_unest = {
        **axis_1,
        "axis_id": "AX_HK_MISS_FINITE_EXPLORATORY",
        "hk_genes": tuple([*hk_genes, "HK_999_UNMEASURED"]),
        "g_lr_denom": tuple([*hk_genes, "HK_999_UNMEASURED", "LIG_A", "REC_A"]),
    }
    bundle = evaluate_frozen_lr_family(
        frozen_axes=[axis_est, axis_hk_unest],
        bags_by_lineage={"Myeloid": bags_fam},
        subpop_evals_by_bag_key=evals_fam,
        hk200_genes=hk_genes,
        gate_axis_genes=all_genes,
    )
    # Exploratory CSV MUST contain finite scores for BOTH D_TRAP_LM_HK_MISS and all 14 libraries on AX_HK_MISS_FINITE_EXPLORATORY!
    fin_exp = bundle.exploratory_fallback_df[bundle.exploratory_fallback_df["exploratory_single_lib_score"].notna()]
    assert len(fin_exp) == 15
    assert float(fin_exp["exploratory_single_lib_score"].max()) > 800.0

    # Main family MUST remain 100% immune to those finite exploratory scores!
    assert bundle.n_frozen_axes == 2 and bundle.n_estimable_axes == 1 and bundle.n_significant_fdr05 == 0
    row_est = bundle.main_family_df.set_index("axis_id").loc["AX_ESTIMABLE"]
    # Post-collapse lesion counts: 5*2 + 1 (D0 extra LM lesion) + 2 (D_TRAP PT+LM) = 13 distinct lesions across 14 libraries!
    assert int(row_est["n_lesions_total"]) == 13
    assert int(row_est["n_libraries_total"]) == 14
    assert int(row_est["n_lesions_ok"]) == 12
    assert int(row_est["n_libraries_ok"]) == 13
    assert int(row_est["n_lesions_ne_incomplete_denom"]) == 1
    assert int(row_est["n_pair"]) == 5  # D_TRAP strictly excluded from pairs!
    assert math.isclose(float(row_est["mu_all_pairs_oriented"]), 120.0, abs_tol=1e-9)
    assert math.isclose(float(row_est["p_one_sided"]), 1.0 / 32.0, abs_tol=1e-12)
    assert math.isclose(float(row_est["fdr_bh_one_sided"]), 2.0 / 32.0, abs_tol=1e-12)

    row_unest = bundle.main_family_df.set_index("axis_id").loc["AX_HK_MISS_FINITE_EXPLORATORY"]
    assert int(row_unest["n_pair"]) == 0
    assert bool(row_unest["is_estimable"]) is False
    assert bool(row_unest["placeholder_p_used"]) is True and float(row_unest["p_one_sided"]) == 1.0

    empty_bundle = evaluate_frozen_lr_family(
        frozen_axes=[], bags_by_lineage={"Myeloid": bags_fam}, subpop_evals_by_bag_key=evals_fam, hk200_genes=hk_genes
    )
    assert empty_bundle.status == "EMPTY_FROZEN_LR_FAMILY" and empty_bundle.n_frozen_axes == 0

    # P0-1 Regression: Exact 3-donor `[1190.476190476191, 2083.333333333333, 5833.333333333333]` sign-flip ULP check!
    sf_ulp = _consistent_sign_flip_test([1190.476190476191, 2083.333333333333, 5833.333333333333])
    assert math.isclose(sf_ulp.p_one_sided, 0.125, rel_tol=0.0, abs_tol=1e-15)
    assert math.isclose(sf_ulp.p_two_sided, 0.25, rel_tol=0.0, abs_tol=1e-15)

    signed_deltas = [1190.476190476191, -2083.333333333333, 5833.333333333333, 6.4144e-12]
    exact_deltas = list(map(Fraction.from_float, signed_deltas))
    observed = sum(exact_deltas) / len(exact_deltas)
    means = [
        sum(sign * delta for sign, delta in zip(signs, exact_deltas)) / len(exact_deltas)
        for signs in product((-1, 1), repeat=len(exact_deltas))
    ]
    tol = Fraction(1, 10**15)
    signed = _consistent_sign_flip_test(signed_deltas)
    assert signed.n_positive == 3
    assert signed.p_one_sided == sum(mean >= observed - tol for mean in means) / len(means)
    assert signed.p_two_sided == sum(abs(mean) >= abs(observed) - tol for mean in means) / len(means)

    rounding = _consistent_sign_flip_test([5453.595294985156, 5342.751476540688, 5695.093203032658, 249.8831360926979])
    assert (rounding.p_one_sided, rounding.p_two_sided) == (1 / 16, 2 / 16)

    # Full 6-library / 3-donor / 200-HK-gene / 10-cell `evaluate_frozen_lr_family` producing those exact 3 deltas!
    hk200_ulp = [f"HK200_{i:03d}" for i in range(200)]
    ulp_genes = [*hk200_ulp, "LIG_U", "REC_U"]
    ulp_myeloid: List[BagExpressionInput] = []
    ulp_tnk: List[BagExpressionInput] = []
    ulp_evals: Dict[str, BagSubpopEvaluation] = {}
    # (hk_vec_sum, lig_or_rec_count):
    # Donor U1 LM: denom = 185 + 25 = 210 -> 10000 * 25 / 210 = 1190.4761904761906
    # Donor U2 LM: denom = 190 + 50 = 240 -> 10000 * 50 / 240 = 2083.3333333333335
    # Donor U3 LM: denom = 50 + 70  = 120 -> 10000 * 70 / 120 = 5833.333333333333
    for d_uid, pt, lm in (
        ("U1", (200, 0), (185, 25)),
        ("U2", (200, 0), (190, 50)),
        ("U3", (200, 0), (50, 70)),
        ("U4", (200, 0), (200, 86)),
        ("U5", (20_000_001, 20_000_000), (20_000_002, 20_000_001)),
    ):
        for tissue, (hk_sum, lr_cnt) in (("PT", pt), ("LM", lm)):
            quotient, remainder = divmod(hk_sum, len(hk200_ulp))
            hk_row = [quotient + (i < remainder) for i in range(len(hk200_ulp))]
            for lin_u, sp_u, l_val, r_val, dst in (
                ("Myeloid", "All_Myeloid", lr_cnt, 0, ulp_myeloid),
                ("T_NK", "All_T_NK", 0, lr_cnt, ulp_tnk),
            ):
                lib_u = f"{d_uid}_{tissue}"
                mat_u = sp.csr_matrix(np.tile(np.asarray([*hk_row, l_val, r_val], dtype=np.int32), (10, 1)))
                b_u = BagExpressionInput(
                    cohort_id="GSE315534",
                    donor_uid=d_uid,
                    tissue_type=tissue,
                    lesion_uid=lib_u,
                    library_uid=lib_u,
                    lineage=lin_u,
                    barcodes=np.asarray([f"{lib_u}_{lin_u}_{c}" for c in range(10)], dtype=object),
                    genes=np.asarray(ulp_genes, dtype=object),
                    matrix=mat_u,
                    value_scale="raw_counts",
                    measured_genes=frozenset(ulp_genes),
                    is_eligible=False,
                    bag_status="ABSTAIN_LOW_CELL_COUNT",
                )
                gr_u = SubpopGateResult(
                    lineage=lin_u,
                    n_cells=10,
                    marker_results={},
                    subpop_status={sp_u: SUBPOP_MEASURABLE},
                    missing_required_sets={},
                    precondition_truth={},
                    subpop_masks={sp_u: np.ones(10, dtype=bool)},
                    disjoint_labels=np.full(10, sp_u, dtype=object),
                )
                ev_u = BagSubpopEvaluation(
                    bag_key=b_u.bag_key,
                    cohort_id=b_u.cohort_id,
                    donor_uid=b_u.donor_uid,
                    tissue_type=b_u.tissue_type,
                    lesion_uid=b_u.lesion_uid,
                    library_uid=b_u.library_uid,
                    lineage=lin_u,
                    n_lineage_cells=10,
                    gate_axis_cov=1.0,
                    gate_result=gr_u,
                    subpop_counts={sp_u: 10},
                    subpop_proportions={sp_u: 1.0},
                    subpop_eligible_ge_20={sp_u: False},
                    n_subpop_ambiguous=0,
                )
                dst.append(b_u)
                ulp_evals[b_u.bag_key] = ev_u

    axis = {
        "axis_id": "AX_CP10K",
        "sender_lineage": "Myeloid",
        "sender_subpop": "All_Myeloid",
        "receiver_lineage": "T_NK",
        "receiver_subpop": "All_T_NK",
        "ligand_genes": ("LIG_U",),
        "receptor_genes": ("REC_U",),
        "hk_genes": tuple(hk200_ulp),
        "g_lr_denom": tuple(ulp_genes),
        "direction": 1,
    }
    ulp_bundle = evaluate_frozen_lr_family(
        frozen_axes=[axis],
        bags_by_lineage={"Myeloid": ulp_myeloid[:6], "T_NK": ulp_tnk[:6]},
        subpop_evals_by_bag_key=ulp_evals,
        hk200_genes=hk200_ulp,
        emit_exploratory_single_lib_fallback=False,
    )
    ulp_row = ulp_bundle.main_family_df.set_index("axis_id").loc["AX_CP10K"]
    assert math.isclose(float(ulp_row["p_one_sided"]), 0.125, rel_tol=0.0, abs_tol=1e-15)
    assert math.isclose(float(ulp_row["p_two_sided"]), 0.25, rel_tol=0.0, abs_tol=1e-15)
    assert math.isclose(float(ulp_row["fdr_bh_one_sided"]), 0.125, rel_tol=0.0, abs_tol=1e-15)
    assert bool(ulp_row["significant_fdr05"]) is False

    mixed_bundle = evaluate_frozen_lr_family(
        frozen_axes=[axis],
        bags_by_lineage={"Myeloid": ulp_myeloid, "T_NK": ulp_tnk},
        subpop_evals_by_bag_key=ulp_evals,
        hk200_genes=hk200_ulp,
        emit_exploratory_single_lib_fallback=False,
    )
    mixed = mixed_bundle.main_family_df.iloc[0]
    assert mixed["m_nontie"] == mixed["n_positive"] == 5
    assert (mixed["p_one_sided"], mixed["p_two_sided"], mixed["fdr_bh_one_sided"]) == (0.03125, 0.0625, 0.03125)
    assert mixed_bundle.n_significant_fdr05 == 1


@pytest.mark.stage_m7
def test_explicit_g_gate_pathway_ora_gsea_and_gmt_sha256_check(repo_root: Path, tmp_path: Path) -> None:
    """Verify real GMT SHA-256 checks + 1-byte tamper failure, independent `math.comb` ORA parity,
    distinct-score brute-force GSEA ES parity, tie-block symbol invariance (`P0-10`), and full-gate 5-fold
    PairedBgMIL zero-filled mean (`P0-9` + `P1-6` + `P1-7`).
    """
    cols, accessed = load_verified_gmt_collections(repo_root, stage="M7_M8")
    assert set(cols.keys()) == {"msigdb_hallmark", "msigdb_reactome", "msigdb_gobp"}
    assert len(cols["msigdb_hallmark"].gene_sets) == 50
    assert len(accessed) == 4
    resource_repo = tmp_path / "test_verdict_resources"
    resources = [
        path for path in accessed if path.suffix == ".gmt"
    ] + [repo_root / "src/crlm_v2/qc/gse245552_shared_nuclear_genes.txt"]
    for resource in resources:
        fixture = resource_repo / resource.relative_to(repo_root)
        fixture.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(resource, fixture)
    _, original_hashes, _ = collect_m7_m8_tested_code_and_test_files(resource_repo)
    for resource in resources:
        relative = resource.relative_to(repo_root)
        fixture = resource_repo / relative
        assert original_hashes[relative.as_posix()] == sha256_file(resource)
        fixture.write_bytes(fixture.read_bytes() + b"\n")
    _, changed_hashes, _ = collect_m7_m8_tested_code_and_test_files(resource_repo)
    assert {key for key in original_hashes if original_hashes[key] != changed_hashes[key]} == set(original_hashes)

    iso = tmp_path / "iso_gmt"
    (iso / "configs" / "ontologies").mkdir(parents=True)
    gmt_p = iso / "configs" / "ontologies" / "toy.gmt"
    gmt_bytes = b"PW_A\tdesc\tG0000\tG0001\tG0002\tG0003\tG0004\n"
    gmt_p.write_bytes(gmt_bytes)
    (iso / "configs" / "allowed_ontologies.json").write_text(
        json.dumps(
            {
                "schema_version": "2.7.0",
                "ontologies": {
                    "toy_col": {
                        "format": "gmt",
                        "local_rel_path": "configs/ontologies/toy.gmt",
                        "name": "Toy",
                        "non_crlm_general_purpose": True,
                        "sha256": hashlib.sha256(gmt_bytes).hexdigest(),
                        "version": "v1",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    loaded_ok, _ = load_verified_gmt_collections(iso, stage="M7_M8", ontology_ids=("toy_col",))
    assert "PW_A" in loaded_ok["toy_col"].gene_sets
    gmt_p.write_bytes(gmt_bytes + b" ")
    with pytest.raises(ValueError, match="SHA-256 drift"):
        load_verified_gmt_collections(iso, stage="M7_M8", ontology_ids=("toy_col",))
    gmt_p.write_bytes(gmt_bytes)

    bg_100 = [f"G{i:04d}" for i in range(100)]
    bg_1000 = [f"G{i:04d}" for i in range(1000)]
    pw_col = PathwayCollection(
        collection_id="toy_hallmark",
        name="Toy Hallmark",
        version="v1",
        local_rel_path="toy.gmt",
        sha256="0" * 64,
        gene_sets={"PW_ENRICHED": frozenset(bg_100[:10]), "PW_NULL": frozenset(bg_100[50:60])},
    )
    ora_100 = run_explicit_background_ora(
        target_id="PROG_1", target_type="M5_CANDIDATE_CONSENSUS_LOADING", lineage="Myeloid",
        query_genes=bg_100[:8], background_genes=bg_100, collection=pw_col, min_set_size=5, max_set_size=50,
    )
    ora_1000 = run_explicit_background_ora(
        target_id="PROG_1", target_type="M5_CANDIDATE_CONSENSUS_LOADING", lineage="Myeloid",
        query_genes=bg_100[:8], background_genes=bg_1000, collection=pw_col, min_set_size=5, max_set_size=50,
    )
    p_100 = float(ora_100.set_index("pathway_name").loc["PW_ENRICHED", "p_value"])
    p_1000 = float(ora_1000.set_index("pathway_name").loc["PW_ENRICHED", "p_value"])
    assert math.isclose(p_100, _independent_exact_hypergeom_p(8, 100, 10, 8), abs_tol=1e-14)
    assert math.isclose(p_1000, _independent_exact_hypergeom_p(8, 1000, 10, 8), abs_tol=1e-18)
    assert p_1000 < p_100 * 1e-6

    scores = {g: float(100 - i) for i, g in enumerate(bg_100)}
    gsea_1 = run_explicit_background_preranked_gsea(
        target_id="PROG_1", target_type="PAIREDBGMIL_PCA32_GENE_ATTRIBUTION", lineage="Myeloid",
        gene_scores=scores, background_genes=bg_100, collection=pw_col, n_perm=500, min_set_size=5, max_set_size=50,
    )
    indep_es = _independent_bruteforce_es(bg_100, scores, set(bg_100[:10]))
    enr_row = gsea_1.set_index("pathway_name").loc["PW_ENRICHED"]
    assert math.isclose(float(enr_row["es"]), indep_es, rel_tol=0.0, abs_tol=1e-12)
    assert bool(enr_row["significant_fdr05"]) is True

    # P0-10 Regression: 40 positive genes + 160 tied zeros (`AAAA_..` vs `ZZZZ_..` alphabetical symbols!)
    pos_40 = [f"POS_{i:03d}" for i in range(40)]
    zero_a = [f"AAAA_{i:03d}" for i in range(80)]
    zero_z = [f"ZZZZ_{i:03d}" for i in range(80)]
    tie_bg = [*pos_40, *zero_a, *zero_z]
    tie_scores = {g: (float(100 - i) if g.startswith("POS_") else 0.0) for i, g in enumerate(tie_bg)}
    tie_col = PathwayCollection(
        collection_id="tie_probe",
        name="Tie Probe",
        version="v1",
        local_rel_path="tie.gmt",
        sha256="0" * 64,
        gene_sets={
            "PW_ALL_ZERO_A": frozenset(zero_a[:20]),
            "PW_ALL_ZERO_Z": frozenset(zero_z[-20:]),
            "PW_MIXED_A": frozenset([pos_40[0], *zero_a[:19]]),
            "PW_MIXED_Z": frozenset([pos_40[0], *zero_z[-19:]]),
        },
    )
    tie_gsea = run_explicit_background_preranked_gsea(
        target_id="TIE_TARGET",
        target_type="M5_CANDIDATE_CONSENSUS_LOADING",
        lineage="Myeloid",
        gene_scores=tie_scores,
        background_genes=tie_bg,
        collection=tie_col,
        n_perm=400,
        min_set_size=5,
        max_set_size=50,
    ).set_index("pathway_name")
    assert float(tie_gsea.loc["PW_ALL_ZERO_A", "es"]) == 0.0
    assert float(tie_gsea.loc["PW_ALL_ZERO_Z", "es"]) == 0.0
    assert float(tie_gsea.loc["PW_ALL_ZERO_A", "p_value"]) == 1.0
    assert float(tie_gsea.loc["PW_ALL_ZERO_Z", "p_value"]) == 1.0
    assert float(tie_gsea.loc["PW_ALL_ZERO_A", "fdr_bh"]) == 1.0
    assert float(tie_gsea.loc["PW_ALL_ZERO_Z", "fdr_bh"]) == 1.0
    assert math.isclose(
        float(tie_gsea.loc["PW_MIXED_A", "es"]),
        float(tie_gsea.loc["PW_MIXED_Z", "es"]),
        rel_tol=0.0,
        abs_tol=1e-15,
    )
    assert math.isclose(
        float(tie_gsea.loc["PW_MIXED_A", "p_value"]),
        float(tie_gsea.loc["PW_MIXED_Z", "p_value"]),
        rel_tol=0.0,
        abs_tol=1e-15,
    )

    # R2 Survivor 1 Kill: NONZERO equal-score tie block (`l_b=5, m_b=15, n_total=30, k=5, n_miss=25`):
    # Both `PW_NZ_TIE_FIRST` (`hits=[5..9]`) and `PW_NZ_TIE_LAST` (`hits=[15..19]`) MUST give `ES == +0.4`
    # (`1.0 - (20 - 5)/25 = 0.4`), whereas splitting tie blocks into singletons gives `+0.8` and `-0.6`!
    nz_top5 = [f"TOP_{i:02d}" for i in range(5)]
    nz_tie_a = [f"AAAA_NZ_{i:02d}" for i in range(5)]
    nz_tie_m = [f"MMMM_NZ_{i:02d}" for i in range(5)]
    nz_tie_z = [f"ZZZZ_NZ_{i:02d}" for i in range(5)]
    nz_bot10 = [f"BOT_{i:02d}" for i in range(10)]
    nz_bg = [*nz_top5, *nz_tie_a, *nz_tie_m, *nz_tie_z, *nz_bot10]
    nz_scores = {
        **{g: 20.0 for g in nz_top5},
        **{g: 10.0 for g in [*nz_tie_a, *nz_tie_m, *nz_tie_z]},
        **{g: 1.0 for g in nz_bot10},
    }
    nz_col = PathwayCollection(
        collection_id="nz_tie_probe",
        name="Nonzero Tie Probe",
        version="v1",
        local_rel_path="nz_tie.gmt",
        sha256="0" * 64,
        gene_sets={
            "PW_NZ_TIE_FIRST": frozenset(nz_tie_a),
            "PW_NZ_TIE_LAST": frozenset(nz_tie_z),
        },
    )
    nz_gsea = run_explicit_background_preranked_gsea(
        target_id="NZ_TIE_TARGET",
        target_type="M5_CANDIDATE_CONSENSUS_LOADING",
        lineage="Myeloid",
        gene_scores=nz_scores,
        background_genes=nz_bg,
        collection=nz_col,
        n_perm=200,
        min_set_size=5,
        max_set_size=25,
    ).set_index("pathway_name")
    assert math.isclose(float(nz_gsea.loc["PW_NZ_TIE_FIRST", "es"]), 0.4, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(float(nz_gsea.loc["PW_NZ_TIE_LAST", "es"]), 0.4, rel_tol=0.0, abs_tol=1e-12)
    ranked = sorted(nz_bg, key=lambda gene: (-nz_scores[gene], gene))
    blocks = [list(block) for _, block in groupby(ranked, key=nz_scores.__getitem__)]
    rng = make_numpy_rng("fgsea", "NZ_TIE_TARGET")
    null_abs = []
    for _ in range(200):
        hits = {ranked[i] for i in rng.choice(30, size=5, replace=False)}
        weight_sum = sum(int(nz_scores[gene]) for gene in hits)
        running, peak = Fraction(0), Fraction(0)
        for block in blocks:
            block_hits = hits.intersection(block)
            running += Fraction(sum(int(nz_scores[gene]) for gene in block_hits), weight_sum)
            running -= Fraction(len(block) - len(block_hits), 25)
            peak = max(peak, abs(running))
        null_abs.append(peak)
    expected_null_tail = (1 + sum(value >= Fraction(2, 5) for value in null_abs)) / 201
    assert nz_gsea.loc["PW_NZ_TIE_FIRST", "p_value"] == expected_null_tail
    assert nz_gsea.loc["PW_NZ_TIE_LAST", "p_value"] == expected_null_tail

    # P0-9, P1-6, P1-7 + R2 Survivor 2 & Survivor 3 Kill:
    # - `PW_ONE_FOLD` (`G0000..G0004`, exported ONLY in `outer_0` with `5.0`) -> 5-fold zero-filled mean = `1.0` (`ranks 5..9` -> `ES = 1 - 5/95`)!
    # - `PW_FIVE_FOLDS` (`G0005..G0009`, exported in ALL 5 folds with `2.0`) -> 5-fold mean = `2.0` (`ranks 0..4` -> `ES = 1.0`)!
    #   (Averaging only across exporting folds flips `PW_ONE_FOLD` to `5.0 > 2.0` -> `ES = 1.0`, instantly killed!)
    # - Two collections (`toy_col` with `k_max = 10` vs `toy_col_b` with `k_max = 20`) BOTH contain `PW_MOD_SHARED`
    #   (`G0025..G0029`, moderate rank): shared program-level `fgsea` matrix guarantees bitwise-equal `nes` & `p_value`,
    #   killing BOTH collection-specific RNG seeds AND disabling `shared_sample_matrix`!
    gmt_a_bytes = (
        "PW_ONE_FOLD\tdesc\t" + "\t".join(bg_100[:5]) + "\n"
        "PW_FIVE_FOLDS\tdesc\t" + "\t".join(bg_100[5:10]) + "\n"
        "PW_MOD_SHARED\tdesc\t" + "\t".join(bg_100[25:30]) + "\n"
        "PW_CAP10\tdesc\t" + "\t".join(bg_100[40:50]) + "\n"
    ).encode("utf-8")
    gmt_p.write_bytes(gmt_a_bytes)
    gmt_b_p = iso / "configs" / "ontologies" / "toy_b.gmt"
    gmt_b_bytes = (
        "PW_ONE_FOLD\tdesc\t" + "\t".join(bg_100[:5]) + "\n"
        "PW_MOD_SHARED\tdesc\t" + "\t".join(bg_100[25:30]) + "\n"
        "PW_CAP20\tdesc\t" + "\t".join(bg_100[40:60]) + "\n"
    ).encode("utf-8")
    gmt_b_p.write_bytes(gmt_b_bytes)
    (iso / "configs" / "allowed_ontologies.json").write_text(
        json.dumps(
            {
                "schema_version": "2.7.0",
                "ontologies": {
                    "toy_col": {
                        "format": "gmt",
                        "local_rel_path": "configs/ontologies/toy.gmt",
                        "name": "Toy A",
                        "non_crlm_general_purpose": True,
                        "sha256": hashlib.sha256(gmt_a_bytes).hexdigest(),
                        "version": "v1",
                    },
                    "toy_col_b": {
                        "format": "gmt",
                        "local_rel_path": "configs/ontologies/toy_b.gmt",
                        "name": "Toy B",
                        "non_crlm_general_purpose": True,
                        "sha256": hashlib.sha256(gmt_b_bytes).hexdigest(),
                        "version": "v1",
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    (iso / "configs" / "gate_axis_g_gate.txt").write_text("\n".join(bg_100) + "\n", encoding="utf-8")
    attr_rows: List[Dict[str, Any]] = []
    for lin in ("T_NK", "Myeloid", "B_Plasma"):
        for f_i in range(5):
            if f_i == 0:
                for g in bg_100[:5]:
                    attr_rows.append(
                        {
                            "protocol": "JointDev_5Fold",
                            "outer_fold": f"outer_{f_i}",
                            "lineage": lin,
                            "representation": "PCA-32",
                            "model_name": "PairedBgMIL",
                            "gene": g,
                            "diff_attr_LM_minus_PT": 5.0,
                        }
                    )
            for g in bg_100[5:10]:
                attr_rows.append(
                    {
                        "protocol": "JointDev_5Fold",
                        "outer_fold": f"outer_{f_i}",
                        "lineage": lin,
                        "representation": "PCA-32",
                        "model_name": "PairedBgMIL",
                        "gene": g,
                        "diff_attr_LM_minus_PT": 2.0,
                    }
                )
    loadings_df = pd.DataFrame({"gene": bg_100, "Myeloid_P1": [float(100 - i) for i in range(100)]})
    ora_s, gsea_s, sum_s, _ = run_m7_pathway_enrichment_suite(
        repo_root=iso,
        nominated_candidates=[{"candidate_id": "C1", "program_id": "Myeloid_P1", "lineage": "Myeloid", "top_genes": bg_100[:5]}],
        program_full_loadings_df=loadings_df,
        paired_bg_mil_attributions_df=pd.DataFrame(attr_rows),
        ontology_ids=("toy_col", "toy_col_b"),
        n_perm=250,
        strict_canonical_inputs=True,
    )
    assert sum_s["explicit_background_size"] == 100
    pbg_rows = gsea_s[gsea_s["target_type"] == "PAIREDBGMIL_PCA32_GENE_ATTRIBUTION"]
    assert set(pbg_rows["background_size"].tolist()) == {100}

    # Survivor 2 assertion: verify exact 5-fold zero-filled ranking (`PW_FIVE_FOLDS` mean=2.0 > `PW_ONE_FOLD` mean=1.0)!
    pbg_my_a = pbg_rows[(pbg_rows["lineage"] == "Myeloid") & (pbg_rows["collection_id"] == "toy_col")].set_index("pathway_name")
    assert math.isclose(float(pbg_my_a.loc["PW_FIVE_FOLDS", "es"]), 1.0, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(float(pbg_my_a.loc["PW_ONE_FOLD", "es"]), 1.0 - 5.0 / 95.0, rel_tol=0.0, abs_tol=1e-12)
    attr_shared = pbg_rows[(pbg_rows["lineage"] == "Myeloid") & (pbg_rows["pathway_name"] == "PW_ONE_FOLD")]
    attr_shared = attr_shared.set_index("collection_id")
    assert attr_shared.loc["toy_col", "nes"] == attr_shared.loc["toy_col_b", "nes"] != 0.0
    assert attr_shared.loc["toy_col", "p_value"] == attr_shared.loc["toy_col_b", "p_value"]

    # Survivor 3 assertion: verify shared `fgsea` sample matrix across `toy_col` (k_max=10) and `toy_col_b` (k_max=20)!
    cand_mod = gsea_s[
        (gsea_s["target_id"] == "Myeloid_P1") & (gsea_s["pathway_name"] == "PW_MOD_SHARED")
    ].set_index("collection_id")
    assert math.isclose(
        float(cand_mod.loc["toy_col", "nes"]),
        float(cand_mod.loc["toy_col_b", "nes"]),
        rel_tol=0.0,
        abs_tol=1e-15,
    )
    assert math.isclose(
        float(cand_mod.loc["toy_col", "p_value"]),
        float(cand_mod.loc["toy_col_b", "p_value"]),
        rel_tol=0.0,
        abs_tol=1e-15,
    )

    # P1-6: Missing nominated column in `program_full_loadings_df` MUST fail closed in canonical mode!
    with pytest.raises(ValueError, match="Missing_Prog"):
        run_m7_pathway_enrichment_suite(
            repo_root=iso,
            nominated_candidates=[{"candidate_id": "C_BAD", "program_id": "Missing_Prog", "lineage": "Myeloid", "top_genes": bg_100[:5]}],
            program_full_loadings_df=loadings_df,
            paired_bg_mil_attributions_df=pd.DataFrame(attr_rows),
            ontology_ids=("toy_col",),
            n_perm=50,
            strict_canonical_inputs=True,
        )


def _load_script_module(script_path: Path, mod_name: str):
    spec = importlib.util.spec_from_file_location(mod_name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_synthetic_m5_m6_m7_repo(root: Path) -> None:
    (root / "configs").mkdir(parents=True, exist_ok=True)
    (root / "artifacts" / "m0").mkdir(parents=True, exist_ok=True)
    (root / "artifacts" / "m0" / "pascient_availability.json").write_text(
        '{"status":"UNAVAILABLE_AUTHOR_GATED"}\n', encoding="utf-8",
    )
    (root / "artifacts" / "m3").mkdir(parents=True, exist_ok=True)
    (root / "artifacts" / "m4" / "tier1").mkdir(parents=True, exist_ok=True)
    (root / "artifacts" / "m4" / "tier2").mkdir(parents=True, exist_ok=True)
    (root / "artifacts" / "m5").mkdir(parents=True, exist_ok=True)
    (root / "artifacts" / "m6").mkdir(parents=True, exist_ok=True)
    (root / "artifacts" / "m7").mkdir(parents=True, exist_ok=True)
    (root / "tests").mkdir(parents=True, exist_ok=True)
    spec_path = root / MASTER_SPECIFICATION_REL
    spec_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path(__file__).resolve().parents[1] / MASTER_SPECIFICATION_REL, spec_path)

    (root / "configs" / "datasets_v2.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": "2.7.0",
                "cohorts": {
                    "GSE245552": {"clinical_ceilings": {"n_quartet_donors": 1}},
                    "GSE164522": {
                        "clinical_ceilings": {
                            "n_quartet_donors": 10,
                            "legacy_author_label_ge50_reference_only": {
                                "quartets": {"T_NK": 10, "Myeloid": 5, "B_Plasma": 10}
                            },
                        }
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    (root / "tests" / "conftest.py").write_text(
        "import pytest\n\n"
        "@pytest.fixture\n"
        "def shared_iso_tag(tmp_path):\n"
        "    p = tmp_path / 'shared_tag.txt'\n"
        "    p.write_text('ok', encoding='utf-8')\n"
        "    return p.read_text(encoding='utf-8')\n",
        encoding="utf-8",
    )
    stub_tests: Dict[int, Dict[str, Any]] = {}
    for tid in range(1, 17):
        rel_t = f"tests/test_{tid:02d}_stub.py"
        (root / rel_t).write_text(
            f"def test_stub_{tid}(tmp_path, shared_iso_tag):\n"
            f"    fp = tmp_path / 'v_{tid}.txt'\n"
            f"    fp.write_text(str({tid}) + '_' + shared_iso_tag, encoding='utf-8')\n"
            f"    assert fp.read_text(encoding='utf-8') == '{tid}_ok'\n",
            encoding="utf-8",
        )
        stub_tests[tid] = {"id": tid, "canonical_name": f"test_stub_{tid}", "path": rel_t, "owner_stage": "M7_M8"}
    (root / "configs" / "stage_test_dag.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": "2.7.0",
                "tests": stub_tests,
                "stages": {"M7_M8": {"depends_on": [], "required_tests": list(range(1, 17))}},
            }
        ),
        encoding="utf-8",
    )

    # Writer-shaped M3 artifacts (`n_stable_programs_by_lineage` / `n_bound_programs_by_lineage`, P1-6!)
    (root / "artifacts" / "m3" / "m3_discovered_programs.json").write_text(
        json.dumps(
            {
                "schema_version": "2.7.0",
                "n_stable_programs_total": 6,
                "n_bound_programs_total": 2,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    (root / "artifacts" / "m3" / "m3_summary_report.json").write_text(
        json.dumps(
            {
                "schema_version": "2.7.0",
                "stage": "M3",
                "hk_panel_status": "HK200_SELECTED_OK",
                "n_hk200_genes": 200,
                "n_stable_programs_by_lineage": {"T_NK": 2, "Myeloid": 3, "B_Plasma": 1},
                "n_bound_programs_by_lineage": {"T_NK": 1, "Myeloid": 1, "B_Plasma": 0},
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    # M4 Tier-1 & Tier-2 summaries (`P1-7` & `P2-2`: isolated inputs for `table_02`!)
    (root / "artifacts" / "m4" / "tier1" / "tier1_summary_report.json").write_text(
        json.dumps(
            {
                "schema_version": "2.7.0",
                "n_outer_prediction_rows": 312,
                "macro_avg_3lineages": [{"model_name": "PairedBgMIL", "representation": "PCA-32", "weighted_auroc": 0.84}],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    (root / "artifacts" / "m4" / "tier2" / "tier2_summary_report.json").write_text(
        json.dumps(
            {
                "schema_version": "2.7.0",
                "n_combined_prediction_rows": 624,
                "table_t1_macro_avg": [{"model_name": "AttnMIL_T1", "weighted_auroc": 0.78}],
                "table_t2_macro_avg": [{"model_name": "MeanPoolLogReg", "weighted_auroc": 0.75}],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    m5_payloads = {
        "artifacts/m5/m5_stage_verification.json": {
            "stage": "M5_FREEZE",
            "passed": True,
            "required_test_ids": list(M5_REQUIRED_TEST_IDS),
            "total_tests": len(M5_REQUIRED_TEST_IDS),
            "passed_tests": len(M5_REQUIRED_TEST_IDS),
            "failed_tests": 0,
            "error_tests": 0,
            "skipped_tests": 0,
            "pytest_returncode": 0,
            "missing_canonical_tests": [],
            "missing_files": [],
            "placeholder_findings": [],
            "zero_collected_files": [],
        },
        "artifacts/m5/nominated_candidates.json": {
            "schema_version": "2.7.0",
            "hk200_genes": ["HK1"],
            "candidates": [
                {
                    "candidate_id": "CAND_1",
                    "program_id": "Myeloid_P1",
                    "lineage": "Myeloid",
                    "subpop_enum": "All_Myeloid",
                    "is_lineage_all": True,
                    "n_g_conf_denom": 203,
                    "direction": 1,
                    "top_genes": ["SPP1", "FN1", "APOE"],
                    "known_225857_lit_dir": True,
                    "scientific_boundary_note": "Lineage-wide shift on All_Myeloid (Delta_Prop == 0).",
                }
            ],
        },
        "artifacts/m5/frozen_lr_family.json": {"schema_version": "2.7.0", "axes": []},
        "artifacts/m5/deployed_models_manifest.json": {"schema_version": "2.7.0", "bundles": []},
        "artifacts/m5/power_simulation_2d.json": {"schema_version": "2.7.0", "n_simulations": 10000},
    }
    digests = {}
    for rel, obj in m5_payloads.items():
        p = root / rel
        p.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        digests[rel] = sha256_file(p)
    assert tuple(m5_payloads.keys()) == M5_REQUIRED_FROZEN_ARTIFACTS
    (root / "artifacts" / "m5" / "FREEZE_LOCK.json").write_text(
        json.dumps(
            {
                "schema_version": "2.7.0",
                "stage": "M5_FREEZE",
                "stage_verification_passed": True,
                "required_test_ids": list(M5_REQUIRED_TEST_IDS),
                "frozen_artifact_sha256": digests,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    m6_adj = {
        "schema_version": "2.7.0",
        "m_cand": 1,
        "primary_hk200_adjudications": [
            {
                "candidate_id": "CAND_1",
                "evidence_level": "Level-2a [DUAL_POSITIVE_HOLM_PASS_F2_NE] [KNOWN_225857_LIT_DIR]",
                "f1_holm_p": 0.015625,
                "f2_status": "F2_NE",
                "n_pair_src1": 3,
                "n_pair_src2": 4,
                "n_quartet_ext": 2,
            }
        ],
    }
    (root / "artifacts" / "m6" / "m6_candidate_evidence_adjudication.json").write_text(
        json.dumps(m6_adj, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (root / "artifacts" / "m6" / "m6_branched_waterfall.csv").write_text(
        "candidate_id,step_name,n_donors,n_pairs\nCAND_1,STEP1_ENROLLED,9,9\nCAND_1,STEP2_TRACEABLE,9,9\n",
        encoding="utf-8",
    )
    (root / "artifacts" / "m6" / "m6_external_subpop_decomposition.csv").write_text(
        "candidate_id,subpop_enum,n_donors_state_pair,n_donors_state_quartet,mean_signed_D_T_within_subpop\n"
        "CAND_1,All_Myeloid,3,0,0.2\n"
        "CAND_1,Macrophage_Core,2,0,0.45\n"
        "CAND_1,DC_Mature,0,0,\n"
        "CAND_1,Monocyte_Inflammatory,3,0,inf\n",
        encoding="utf-8",
    )
    # P1-9 + R2 Survivor 4: Include constituent GSE315534 row (`0.10` / `0.80`) AND two distinct `PairedBgMIL`
    # deployments (`PCA-32`: `0.50` / `0.90` vs `scGPT-512`: `0.90` / `0.10`) on `EXT_E1`!
    (root / "artifacts" / "m6" / "m6_eight_dim_metrics.csv").write_text(
        "protocol,cohort_id,lineage,model_name,representation,weighted_auroc,norm_donor_organ_pos_rate_at_0\n"
        "JointDev_5Fold,GSE315534,Myeloid,PairedBgMIL,PCA-32,0.1000,0.8000\n"
        "JointDev_5Fold,EXT_E1,Myeloid,PairedBgMIL,PCA-32,0.5000,0.9000\n"
        "JointDev_5Fold,EXT_E1,T_NK,PairedBgMIL,PCA-32,0.5000,0.9000\n"
        "JointDev_5Fold,EXT_E1,B_Plasma,PairedBgMIL,PCA-32,0.5000,0.9000\n"
        "JointDev_5Fold,EXT_E1,Myeloid,PairedBgMIL,scGPT-512,0.9000,0.1000\n"
        "JointDev_5Fold,EXT_E1,T_NK,PairedBgMIL,scGPT-512,0.9000,0.1000\n"
        "JointDev_5Fold,EXT_E1,B_Plasma,PairedBgMIL,scGPT-512,0.9000,0.1000\n"
        "JointDev_5Fold,EXT_E1,Myeloid,Incomplete,PCA-32,0.9000,0.1000\n"
        "JointDev_5Fold,EXT_E1,T_NK,Incomplete,PCA-32,,\n"
        "JointDev_5Fold,EXT_E1,B_Plasma,Incomplete,PCA-32,,\n",
        encoding="utf-8",
    )
    (root / "artifacts" / "m6" / "m6_summary_report.json").write_text(
        json.dumps(
            {"schema_version": "2.7.0", "n_external_prediction_rows": 24, "n_adjudications": 1, "gse335552_strictly_excluded": True},
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    # All 14 mandatory M7 writer outputs (`P1-4`)
    (root / "artifacts" / "m7" / "m7_pathway_ora_results.csv").write_text("target_id,pathway_name,fdr_bh\n", encoding="utf-8")
    (root / "artifacts" / "m7" / "m7_pathway_gsea_results.csv").write_text("target_id,pathway_name,fdr_bh\n", encoding="utf-8")
    (root / "artifacts" / "m7" / "m7_pathway_enrichment_summary.json").write_text(
        json.dumps(
            {
                "explicit_background_size": 18906,
                "fdr_threshold": 0.05,
                "n_ora_significant_fdr05": 2,
                "n_gsea_significant_fdr05": 3,
                "evidence_layer": EVIDENCE_LAYER_DEV_BIOLOGICAL_ANNOTATION,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    (root / "artifacts" / "m7" / "m7_liana_frozen_family_results.csv").write_text("axis_id,p_one_sided\n", encoding="utf-8")
    (root / "artifacts" / "m7" / "m7_liana_lesion_scores.csv").write_text("axis_id,lesion_uid,score\n", encoding="utf-8")
    (root / "artifacts" / "m7" / "exploratory_lr_single_lib_fallback.csv").write_text("axis_id,analysis_role\n", encoding="utf-8")
    (root / "artifacts" / "m7" / "m7_liana_frozen_family_summary.json").write_text(
        json.dumps(
            {
                "status": "EMPTY_FROZEN_LR_FAMILY",
                "fdr_threshold": 0.05,
                "n_frozen_axes": 0,
                "n_estimable_axes": 0,
                "n_significant_fdr05": 0,
                "single_lib_fallback_prohibited_in_main": True,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    (root / "artifacts" / "m7" / "m7_xenium_spatial_disjoint_results.csv").write_text(
        ",".join(XENIUM_DISJOINT_TABLE_COLUMNS) + "\n",
        encoding="utf-8",
    )
    (root / "artifacts" / "m7" / "homotypic_or_nested_descriptive_ring_summary.csv").write_text(
        ",".join(XENIUM_HOMOTYPIC_RING_COLUMNS) + "\n",
        encoding="utf-8",
    )
    (root / "artifacts" / "m7" / "m7_xenium_roi_and_panel_audit.json").write_text(
        json.dumps({"schema_version": "2.7.0", "proxy_mask_name": CELL_OCCUPANCY_PROXY_MASK_NAME}, indent=2) + "\n",
        encoding="utf-8",
    )
    (root / "artifacts" / "m7" / "m7_xenium_spatial_summary.json").write_text(
        json.dumps(
            {
                "n_slides_loaded": 4,
                "n_disjoint_slide_axis_tests": 0,
                "n_disjoint_unique_axes_tested": 0,
                "n_homotypic_ring_rows": 0,
                "proxy_mask_name": CELL_OCCUPANCY_PROXY_MASK_NAME,
                "roi_partitions": {
                    "GSM9815457_AdjNormal_M131N": {
                        "hepatocyte_roi_status": HEPATOCYTE_ROI_UNESTIMABLE,
                        "n_hepatocyte_markers_measured": 0,
                        "normal_cholangiocyte_epcam_disclosure": True,
                        "disclosure_note": "Adjacent normal liver (M131N / NL) natively expresses EPCAM in normal cholangiocytes.",
                    }
                },
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    # P1-10: Verify signed primary functional endpoint & directional organ-background rule (`D_T=+1, D_N=-0.6` != reproduction!)
    opp_sign_dec = evaluate_organ_background_vitro_decision(
        d_t_oriented=1.0,
        d_n_oriented=-0.6,
        signed_ratio_ci_low=-0.65,
        abs_ratio_ci_low=0.55,
    )
    assert opp_sign_dec["reproduces_tumor_shift"] is False
    assert opp_sign_dec["decision"] == "F2_BG_CRITERION_NOT_MET_OPPOSITE_SIGN_SHIFT"
    same_sign_subdom = evaluate_organ_background_vitro_decision(
        d_t_oriented=1.0,
        d_n_oriented=0.6,
        signed_ratio_ci_low=0.55,
        signed_ratio_ci_high=0.8,
        abs_ratio_ci_low=0.55,
    )
    assert same_sign_subdom["reproduces_tumor_shift"] is True
    assert same_sign_subdom["background_dominant"] is False
    assert same_sign_subdom["decision"] == "F2_BG_THRESHOLD_EXCEEDED_SUBDOMINANT"
    for ratio, upper in ((0.6, None), (1.2, 1.5)):
        unresolved = evaluate_organ_background_vitro_decision(
            d_t_oriented=1.0, d_n_oriented=ratio, signed_ratio_ci_low=0.55,
            signed_ratio_ci_high=upper, abs_ratio_ci_low=0.55,
        )
        assert unresolved["decision"] == "F2_BG_THRESHOLD_EXCEEDED_DOMINANCE_UNRESOLVED"
        assert unresolved["background_dominant"] is None

    for ratio, upper, expected in (
        (0.6, None, "INCONCLUSIVE_UNDERPOWERED"),
        (0.6, 0.8, "INCONCLUSIVE_UNDERPOWERED"),
        (0.45, 0.49, "PASS_METASTASIS_SPECIFIC_BEYOND_ORGAN_BG"),
    ):
        decision = evaluate_organ_background_vitro_decision(
            d_t_oriented=1.0, d_n_oriented=ratio, signed_ratio_ci_low=0.4,
            abs_ratio_ci_low=0.4, abs_ratio_ci_high=upper,
        )
        assert decision["decision"] == expected

    wl_bundle = generate_wetlab_falsification_protocols(
        nominated_candidates=m5_payloads["artifacts/m5/nominated_candidates.json"]["candidates"],
        m6_adjudications=m6_adj["primary_hk200_adjudications"],
    )
    assert wl_bundle["status"] == "FALSIFIABLE_PROTOCOLS_GENERATED"
    p0 = wl_bundle["protocols"][0]
    assert "G_conf_denom = hk200 U P_j" in p0["quantitative_readouts"]["primary_molecular_readout"]
    assert p0["quantitative_readouts"]["primary_signed_functional_endpoint_id"].startswith("F_func_")
    assert "INCONCLUSIVE_UNDERPOWERED" in p0["negative_falsification_criteria"][0]
    assert "F2_BG_CRITERION_NOT_MET_OPPOSITE_SIGN_SHIFT" in p0["negative_falsification_criteria"][1]
    assert "NEVER constitutes normal-organ reproduction" in p0["negative_falsification_criteria"][1]
    assert "ONLY the cell-intrinsic reprogramming sub-hypothesis is falsified" in p0["negative_falsification_criteria"][2]
    negative_candidate = {
        **m5_payloads["artifacts/m5/nominated_candidates.json"]["candidates"][0],
        "lineage": "T_NK", "subpop_enum": "All_T_NK", "direction": -1,
    }
    negative_card = generate_wetlab_falsification_protocols(
        nominated_candidates=[negative_candidate], m6_adjudications=m6_adj["primary_hk200_adjudications"],
    )["protocols"][0]
    criterion = negative_card["negative_falsification_criteria"][0]
    assert "attenuation (decrease toward zero) of the oriented LM-vs-PT shift" in criterion
    save_wetlab_falsification_protocols(
        wl_bundle,
        json_path=root / "artifacts" / "m7" / "wetlab_falsification_protocols.json",
        md_path=root / "artifacts" / "m7" / "wetlab_falsification_protocols.md",
        stage="M7_M8",
        repo_root=root,
    )
    (root / "artifacts" / "m7" / "m7_summary_report.json").write_text(
        json.dumps({"schema_version": "2.7.0", "stage": "M7_M8"}, indent=2) + "\n",
        encoding="utf-8",
    )

    dag = ProvenanceDAG(root)
    for fp in sorted((root / "configs").rglob("*")) + sorted((root / "artifacts").rglob("*")) + sorted((root / "tests").rglob("*")):
        if fp.is_file() and fp.name != "provenance_dag.json" and not fp.name.startswith("."):
            if "audit_logs" in fp.parts or "v2_cache" in fp.parts:
                continue
            dag.record_artifact(fp, stage="M7_M8", producer="test_setup")
    dag.save()


@pytest.mark.stage_m7
def test_m7_m8_sandbox_guard_immutability_report_bindings_and_ast_hygiene(
    repo_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify M7/M8 + public M8 builder fail closed outside sandbox & on tampered `FREEZE_LOCK.json` (`P0-4`),
    enforce descendant canonical guard, run live 16-test verification (`P0-5` negative failing-test kill!),
    draw separate non-overlapping deployment bars in `fig_01` (`P1-9` + R2 Survivor 4), track `tests/conftest.py`
    in 16-test dependency map (`P1-3`), enforce all 14 M7 + M8 receipt deliverables (`P1-4`), catch swapped `@kv:`
    tags & backticked unbound numbers (`P1-5`), render M3 per-lineage discovery (`P1-6`) + `10/11` & `5/6` (`P1-8`),
    isolate `table_02` provenance inputs (`P2-2`), and pass strict AST checks.
    """
    import matplotlib.axes
    import matplotlib.image as mpimg

    m7_mod = _load_script_module(repo_root / "scripts" / "m7_run_mechanism_and_spatial.py", "m7_script_testmod")
    m8_mod = _load_script_module(repo_root / "scripts" / "m8_verify_and_package_report.py", "m8_script_testmod")

    monkeypatch.delenv("CRLM_SANDBOX_ACTIVE", raising=False)
    monkeypatch.delenv("CRLM_SANDBOX_STAGE", raising=False)
    opened_before_guard: List[str] = []
    real_open = open

    def _spy_open(file, *args, **kwargs):
        opened_before_guard.append(str(file))
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr("builtins.open", _spy_open)
    with pytest.raises(SandboxIsolationError):
        m7_mod.run_m7_mechanism_and_spatial(tmp_path)
    with pytest.raises(SandboxIsolationError):
        m7_mod.main(["--repo-root", str(tmp_path)])
    with pytest.raises(SandboxIsolationError):
        m8_mod.run_m8_verify_and_package_report(tmp_path)
    with pytest.raises(SandboxIsolationError):
        m8_mod.main(["--repo-root", str(tmp_path)])
    with pytest.raises(SandboxIsolationError):
        build_m8_tables_figures_and_report(tmp_path)
    monkeypatch.setattr("builtins.open", real_open)
    assert opened_before_guard == [], f"Premature file opens before SandboxIsolationError: {opened_before_guard}"

    iso = tmp_path / "iso_m8"
    _make_synthetic_m5_m6_m7_repo(iso)
    monkeypatch.setenv("CRLM_SANDBOX_ACTIVE", "1")
    monkeypatch.setenv("CRLM_SANDBOX_MODE", "bwrap")
    monkeypatch.setenv("CRLM_REPO_ROOT", str(iso))
    monkeypatch.setenv("CRLM_SANDBOX_STAGE", "M6")
    with pytest.raises(SandboxIsolationError, match="M7_M8"):
        build_m8_tables_figures_and_report(iso, stage="M6")
    assert not (iso / "artifacts" / "m8").exists()
    monkeypatch.setenv("CRLM_SANDBOX_STAGE", "M7_M8")

    # P0-4: Public `build_m8_tables_figures_and_report` MUST reject tampered M5 `nominated_candidates.json`
    # when `FREEZE_LOCK.json` was not updated, AND protect canonical descendants `artifacts/m8/subdir`!
    cand_file = iso / "artifacts" / "m5" / "nominated_candidates.json"
    orig_cand_bytes = cand_file.read_bytes()
    cand_file.write_text(json.dumps({"schema_version": "2.7.0", "hk200_genes": ["HK1"], "candidates": []}), encoding="utf-8")
    with pytest.raises((FirewallViolationError, SandboxIsolationError), match="FREEZE_LOCK.json SHA-256 mismatch"):
        build_m8_tables_figures_and_report(
            iso,
            output_dir=iso / "artifacts" / "m8_tamper_probe",
            allow_non_canonical_test_overrides=True,
        )
    cand_file.write_bytes(orig_cand_bytes)

    with pytest.raises(ValueError, match="canonical"):
        m7_mod.run_m7_mechanism_and_spatial(iso, allow_non_canonical_test_overrides=True)
    with pytest.raises(ValueError, match="canonical"):
        m8_mod.run_m8_verify_and_package_report(iso, allow_non_canonical_test_overrides=True)
    with pytest.raises(ValueError, match="Canonical M8 destination"):
        build_m8_tables_figures_and_report(
            iso,
            output_dir=iso / "artifacts" / "m8" / "nested_child",
            allow_non_canonical_test_overrides=True,
        )
    with pytest.raises(FileNotFoundError, match="Mandatory upstream artifact missing"):
        build_m8_tables_figures_and_report(iso, output_dir=iso / "artifacts" / "m8")

    # P0-13 + R2 Survivor 4 (`fig_01` bar draws & `P1-9` deployment preservation):
    # Spy `Axes.barh` while calling through to real matplotlib so the real PNG is drawn & saved!
    orig_barh = matplotlib.axes.Axes.barh
    barh_calls: List[Tuple[List[str], List[float]]] = []

    def _spy_barh(self_ax, y_labels, widths, *args, **kwargs):
        barh_calls.append(([str(x) for x in y_labels], [round(float(w), 4) for w in widths]))
        return orig_barh(self_ax, y_labels, widths, *args, **kwargs)

    monkeypatch.setattr(matplotlib.axes.Axes, "barh", _spy_barh)
    non_canon_m8 = iso / "artifacts" / "m8_test_run"
    closure_run1 = m8_mod.run_m8_verify_and_package_report(
        iso,
        output_dir=non_canon_m8,
        run_live_verify_stage=True,
        require_m0_audit=False,
        check_ast_hygiene=False,
        register_provenance=True,
        allow_non_canonical_test_overrides=True,
    )
    monkeypatch.setattr(matplotlib.axes.Axes, "barh", orig_barh)
    assert closure_run1["ok"] is True and closure_run1["dag_ok"] is True

    # R2 Survivor 4 + P1-9 assertions: BOTH panels must draw 2 separate bars (`[0.5, 0.9]` and `[0.9, 0.1]`),
    # excluding constituent GSE315534 (`0.10`) and NEVER collapsing PCA-32 + scGPT-512 into `0.7`!
    assert len(barh_calls) == 2, f"Expected 2 Axes.barh calls (AUROC + Normal FP), got {len(barh_calls)}"
    assert barh_calls[0][1] == [0.5, 0.9]
    assert barh_calls[1][1] == [0.9, 0.1]
    assert any("PCA-32" in lbl for lbl in barh_calls[0][0]) and any("scGPT-512" in lbl for lbl in barh_calls[0][0])

    # Also verify rendered `fig_01_external_metrics_overview.png` pixels directly (`#2b6cb0` blue + `#c53030` red)!
    fig1_arr = mpimg.imread(non_canon_m8 / "figures" / "fig_01_external_metrics_overview.png")[..., :3]
    blue_px = int(
        np.sum(
            (np.abs(fig1_arr[..., 0] - (43.0 / 255.0)) < 0.04)
            & (np.abs(fig1_arr[..., 1] - (108.0 / 255.0)) < 0.04)
            & (np.abs(fig1_arr[..., 2] - (176.0 / 255.0)) < 0.04)
        )
    )
    red_px = int(
        np.sum(
            (np.abs(fig1_arr[..., 0] - (197.0 / 255.0)) < 0.04)
            & (np.abs(fig1_arr[..., 1] - (48.0 / 255.0)) < 0.04)
            & (np.abs(fig1_arr[..., 2] - (48.0 / 255.0)) < 0.04)
        )
    )
    assert blue_px > 200 and red_px > 200, f"Missing drawn bar pixels in fig_01: blue={blue_px}, red={red_px}"

    closure_run2 = m8_mod.run_m8_verify_and_package_report(
        iso,
        output_dir=non_canon_m8,
        run_live_verify_stage=True,
        require_m0_audit=False,
        check_ast_hygiene=False,
        register_provenance=True,
        allow_non_canonical_test_overrides=True,
    )
    assert closure_run2["ok"] is True and closure_run2["dag_ok"] is True and closure_run2["report_binding_ok"] is True

    # P1-6, P1-8, P1-12, P1-13, P2-2: Verify M3 paragraph, 10/11 & 5/6 historical denominators, waterfall/decomp, and isolated table_02 DAG edges!
    t3_written = pd.read_csv(non_canon_m8 / "tables" / "table_03_m5_m6_candidate_adjudication_and_waterfall.csv")
    assert set(t3_written["record_type"].tolist()) == {"ADJUDICATION", "WATERFALL_STEP", "SUBPOP_DECOMPOSITION"}
    rep_md = non_canon_m8 / "CRLM_V2_FINAL_REPORT.md"
    orig_md = rep_md.read_text(encoding="utf-8")
    assert "cholangiocytes" in orig_md and "UNESTIMABLE_NO_MARKERS" in orig_md and "All_<Lineage>" in orig_md
    assert "M3 Consensus Program Discovery" in orig_md and "M3 Reference Housekeeping Panel Status" in orig_md
    assert "config.gse164522_sampling_quartet_donors" in orig_md and "config.gse164522_legacy_author_myeloid_quartets" in orig_md
    assert "`1`<!-- @kv:m6.cand_CAND_1.subpop_decomp_rows --> evaluable fine-subpopulation" in orig_md
    assert (t3_written["record_type"] == "SUBPOP_DECOMPOSITION").sum() == 4
    ledger_path = non_canon_m8 / "final_metrics_key_value_ledger.json"
    ledger_original = ledger_path.read_text(encoding="utf-8")
    ledger_entries = json.loads(ledger_original)["entries"]
    historical = ledger_entries["config.all_dev_legacy_author_myeloid_quartets"]
    assert historical["value"] == 6 and historical["source_artifact"] == MASTER_SPECIFICATION_REL
    table_01 = pd.read_csv(non_canon_m8 / "tables" / "table_01_cohort_contracts_and_m0_feasibility.csv")
    program_rows = table_01[table_01["section"] == "M3_PROGRAM_DISCOVERY"].set_index("metric_name")
    assert set(program_rows.index) == {"hk_panel_status", "n_stable_programs", "n_bound_programs"}
    assert program_rows[["n_pairs", "n_quartets"]].isna().all().all()

    dag_p = iso / "artifacts" / "provenance_dag.json"
    orig_dag_bytes = dag_p.read_bytes()
    dag_sealed = json.loads(orig_dag_bytes.decode("utf-8"))
    table_prefix = (non_canon_m8 / "tables").relative_to(iso).as_posix()
    t1_inputs = dag_sealed["nodes"][f"{table_prefix}/table_01_cohort_contracts_and_m0_feasibility.csv"]["inputs"]
    t3_inputs = dag_sealed["nodes"][f"{table_prefix}/table_03_m5_m6_candidate_adjudication_and_waterfall.csv"]["inputs"]
    assert "artifacts/m0/pascient_availability.json" not in {entry["path"] for entry in t1_inputs}
    assert "artifacts/m5/FREEZE_LOCK.json" not in {entry["path"] for entry in t3_inputs}
    t2_rel = (non_canon_m8 / "tables" / "table_02_m4_dev_benchmark_summary.csv").relative_to(iso).as_posix()
    t2_inps = [str(x["path"]) for x in dag_sealed["nodes"][t2_rel]["inputs"]]
    assert set(t2_inps) == {
        "artifacts/m4/tier1/tier1_summary_report.json",
        "artifacts/m4/tier2/tier2_summary_report.json",
    }

    # P0-5 / R2 Survivor 5 Kill: On a clean isolated repo where 1 inner test (`tests/test_07_stub.py`) fails
    # (and its DAG SHA is valid so ONLY live `verify_stage` fails!), live M8 MUST fail closed!
    iso_fail = tmp_path / "iso_m8_fail_probe"
    _make_synthetic_m5_m6_m7_repo(iso_fail)
    stub_07_fail = iso_fail / "tests" / "test_07_stub.py"
    passing_stub = stub_07_fail.read_bytes()
    stub_07_fail.write_text(
        "def test_stub_7(tmp_path, shared_iso_tag):\n"
        "    fp = tmp_path / 'v_7.txt'\n"
        "    fp.write_text('7_' + shared_iso_tag, encoding='utf-8')\n"
        "    assert fp.read_text(encoding='utf-8') == '999_deliberate_fail'\n",
        encoding="utf-8",
    )
    dag_fail_setup = ProvenanceDAG(iso_fail)
    dag_fail_setup.record_artifact(stub_07_fail, stage="M7_M8", producer="test_setup")
    dag_fail_setup.save()
    monkeypatch.setenv("CRLM_REPO_ROOT", str(iso_fail))
    fail_probe_m8 = iso_fail / "artifacts" / "m8_live_fail_probe"
    with pytest.raises(RuntimeError, match="STAGE_M7_M8_16TEST_GATE_FAILED"):
        m8_mod.run_m8_verify_and_package_report(
            iso_fail,
            output_dir=fail_probe_m8,
            run_live_verify_stage=True,
            require_m0_audit=False,
            check_ast_hygiene=False,
            register_provenance=True,
            allow_non_canonical_test_overrides=True,
        )
    verif_fail_json = json.loads((fail_probe_m8 / "m8_stage_verification_16tests.json").read_text(encoding="utf-8"))
    assert verif_fail_json["passed"] is False and int(verif_fail_json["failed_tests"]) == 1
    assert not (fail_probe_m8 / "m8_integrity_closure_report.json").exists()
    stub_07_fail.write_bytes(passing_stub)
    dag_retry = ProvenanceDAG(iso_fail)
    dag_retry.record_artifact(stub_07_fail, stage="M7_M8", producer="test_setup")
    dag_retry.save()
    retried = m8_mod.run_m8_verify_and_package_report(
        iso_fail, output_dir=fail_probe_m8, run_live_verify_stage=True, require_m0_audit=False,
        check_ast_hygiene=False, register_provenance=True, allow_non_canonical_test_overrides=True,
    )
    assert retried["ok"] is True
    monkeypatch.setenv("CRLM_REPO_ROOT", str(iso))

    # P1-3: Modifying `tests/conftest.py` ALONE (and partial SHA maps!) MUST fail cached 16-test verification!
    assert verify_m7_m8_16test_report_dict({"stage": "M7_M8", "passed": True, "required_test_ids": list(range(1, 17)), "total_tests": 16, "passed_tests": 16, "failed_tests": 0, "error_tests": 0, "skipped_tests": 0, "pytest_returncode": 0, "missing_canonical_tests": [], "missing_files": [], "placeholder_findings": [], "zero_collected_files": []}, repo_root=iso) != []
    conftest_f = iso / "tests" / "conftest.py"
    orig_conftest = conftest_f.read_text(encoding="utf-8")
    conftest_f.write_text(orig_conftest + "\n# conftest fixture mutation\n", encoding="utf-8")
    stale_conftest_closure = run_full_v2_integrity_closure(
        iso,
        stage="M7_M8",
        scan_dirs=[non_canon_m8],
        ledger_path=non_canon_m8 / "final_metrics_key_value_ledger.json",
        report_md_path=rep_md,
        run_live_verify_stage=False,
        require_m0_audit=False,
        check_ast_hygiene=False,
    )
    assert stale_conftest_closure.ok is False and stale_conftest_closure.stage_m7_m8_tests_ok is False
    assert any(iss["code"] == "STALE_16TEST_VERDICT_CODE_DRIFT" for iss in stale_conftest_closure.issues)
    conftest_f.write_text(orig_conftest, encoding="utf-8")

    # Partial `input_code_and_test_sha256` omitting `tests/conftest.py` MUST fail supplied verdict check!
    full_verif_dict = json.loads((non_canon_m8 / "m8_stage_verification_16tests.json").read_text(encoding="utf-8"))
    partial_shas = {k: v for k, v in full_verif_dict["input_code_and_test_sha256"].items() if k != "tests/conftest.py"}
    partial_verif = {**full_verif_dict, "input_code_and_test_sha256": partial_shas}
    partial_issues = verify_m7_m8_16test_report_dict(partial_verif, repo_root=iso)
    assert any(iss["code"] == "INCOMPLETE_16TEST_CODE_SHA_BINDING" for iss in partial_issues)

    # P1-4: Removing `m7_pathway_ora_results.csv` + its DAG node OR `m8_integrity_closure_report.json` + its DAG node MUST fail!
    for victim_path in (
        iso / "artifacts" / "m7" / "m7_pathway_ora_results.csv",
        non_canon_m8 / "m8_integrity_closure_report.json",
    ):
        vic_bytes = victim_path.read_bytes()
        vic_rel = victim_path.relative_to(iso).as_posix()
        dag_json = json.loads(orig_dag_bytes.decode("utf-8"))
        dag_json["nodes"].pop(vic_rel, None)
        for nk in list(dag_json["nodes"].keys()):
            dag_json["nodes"][nk]["inputs"] = [
                inp for inp in dag_json["nodes"][nk].get("inputs", []) if str(inp.get("path", "")) != vic_rel
            ]
        victim_path.unlink()
        dag_p.write_text(json.dumps(dag_json, indent=2), encoding="utf-8")
        miss_closure = run_full_v2_integrity_closure(
            iso,
            stage="M7_M8",
            scan_dirs=[iso / "artifacts" / "m5"],
            ledger_path=non_canon_m8 / "final_metrics_key_value_ledger.json",
            report_md_path=rep_md,
            run_live_verify_stage=False,
            require_m0_audit=False,
            check_ast_hygiene=False,
        )
        assert miss_closure.ok is False and miss_closure.dag_ok is False
        assert any(iss["code"] == "MISSING_EXPECTED_DELIVERABLE" for iss in miss_closure.issues)
        victim_path.write_bytes(vic_bytes)
        dag_p.write_bytes(orig_dag_bytes)

    # P1-5a: Swapping two complete, individually valid `@kv:` bindings (`m5.m_cand` <-> `m5.n_frozen_lr_axes`) MUST FAIL!
    tok_cand = "`1`<!-- @kv:m5.m_cand -->"
    tok_lr = "`0`<!-- @kv:m5.n_frozen_lr_axes -->"
    swapped_md = (
        orig_md.replace(tok_cand, "__SWAP_TMP__", 1)
        .replace(tok_lr, tok_cand, 1)
        .replace("__SWAP_TMP__", tok_lr, 1)
    )
    assert swapped_md != orig_md
    rep_md.write_text(swapped_md, encoding="utf-8")
    bind_swap = verify_report_key_value_bindings(
        iso, ledger_path=non_canon_m8 / "final_metrics_key_value_ledger.json", report_md_path=rep_md, stage="M7_M8"
    )
    assert bind_swap.ok is False and any(iss["code"] == "REPORT_SEMANTIC_SLOT_SWAP" for iss in bind_swap.issues)

    for tampered in (
        orig_md.replace("## 3.", "External AUROC was 0.999.\n\n## 3.", 1),
        orig_md.replace("evaluable fine-subpopulation", "unevaluable fine-subpopulation", 1),
    ):
        assert tampered != orig_md
        rep_md.write_text(tampered, encoding="utf-8")
        result = verify_report_key_value_bindings(iso, ledger_path=ledger_path, report_md_path=rep_md)
        assert not result.ok and any(issue["code"] == "REPORT_TEXT_DRIFT" for issue in result.issues)
    rebound = json.loads(ledger_original)
    target = rebound["entries"]["m5.m_cand"]
    wrong_source = rebound["entries"]["m5.n_frozen_lr_axes"]
    for field in ("source_artifact", "source_locator", "source_sha256", "value", "formatted"):
        target[field] = wrong_source[field]
    ledger_path.write_text(json.dumps(rebound), encoding="utf-8")
    rep_md.write_text(orig_md.replace(tok_cand, "`0`<!-- @kv:m5.m_cand -->"), encoding="utf-8")
    result = verify_report_key_value_bindings(iso, ledger_path=ledger_path, report_md_path=rep_md)
    assert not result.ok and any(issue["code"] == "REPORT_SOURCE_BINDING_MISMATCH" for issue in result.issues)
    ledger_path.write_text(ledger_original, encoding="utf-8")

    # P1-5b: Backticked unbound numeric claim `` `Delta_Prop == 7` `` MUST FAIL (`UNBOUND_NUMERIC_LITERAL_IN_REPORT`)!
    backtick_num_md = orig_md.replace(
        "coarse grid cell-occupancy proxy support only",
        "coarse grid `Delta_Prop == 7` proxy support only",
        1,
    )
    assert backtick_num_md != orig_md
    rep_md.write_text(backtick_num_md, encoding="utf-8")
    bind_bt = verify_report_key_value_bindings(
        iso, ledger_path=non_canon_m8 / "final_metrics_key_value_ledger.json", report_md_path=rep_md, stage="M7_M8"
    )
    assert bind_bt.ok is False and any(iss["code"] == "UNBOUND_NUMERIC_LITERAL_IN_REPORT" for iss in bind_bt.issues)

    # P1-1a: Deleting a narrative inline marker (`<!-- @kv:... -->`) and replacing with `99999` MUST FAIL!
    marker_deleted_md = orig_md.replace(
        "`18906`<!-- @kv:m7.pathway.explicit_background_size -->",
        "99999",
        1,
    )
    rep_md.write_text(marker_deleted_md, encoding="utf-8")
    bind_del = verify_report_key_value_bindings(
        iso, ledger_path=non_canon_m8 / "final_metrics_key_value_ledger.json", report_md_path=rep_md, stage="M7_M8"
    )
    assert bind_del.ok is False
    assert any(
        iss["code"] in {"REPORT_MARKER_DELETED_OR_COUNT_MISMATCH", "UNBOUND_NUMERIC_LITERAL_IN_REPORT"}
        for iss in bind_del.issues
    )

    # P1-1b: Changing bound FDR threshold `0.0500` to `0.5000` MUST FAIL!
    fdr_tampered_md = orig_md.replace(
        "`0.0500`<!-- @kv:m7.pathway.fdr_threshold -->",
        "`0.5000`<!-- @kv:m7.pathway.fdr_threshold -->",
        1,
    )
    rep_md.write_text(fdr_tampered_md, encoding="utf-8")
    bind_fdr = verify_report_key_value_bindings(
        iso, ledger_path=non_canon_m8 / "final_metrics_key_value_ledger.json", report_md_path=rep_md, stage="M7_M8"
    )
    assert bind_fdr.ok is False and any(iss["code"] == "REPORT_VALUE_TAMPERED" for iss in bind_fdr.issues)
    rep_md.write_text(orig_md, encoding="utf-8")

    # Tamper 1 byte in upstream source artifact -> SOURCE_SHA256_MISMATCH!
    pw_src = iso / "artifacts" / "m7" / "m7_pathway_enrichment_summary.json"
    orig_pw = pw_src.read_bytes()
    pw_src.write_bytes(orig_pw + b" ")
    bind_src = verify_report_key_value_bindings(
        iso, ledger_path=non_canon_m8 / "final_metrics_key_value_ledger.json", report_md_path=rep_md, stage="M7_M8"
    )
    assert bind_src.ok is False and any(iss["code"] == "SOURCE_SHA256_MISMATCH" for iss in bind_src.issues)
    pw_src.write_bytes(orig_pw)

    # Strict AST audit across ALL 10 M7-M8 production files
    owned_prod_files = [
        repo_root / "src" / "crlm_v2" / "mechanism" / "__init__.py",
        repo_root / "src" / "crlm_v2" / "mechanism" / "pathway_enrichment.py",
        repo_root / "src" / "crlm_v2" / "mechanism" / "liana_frozen_family.py",
        repo_root / "src" / "crlm_v2" / "mechanism" / "xenium_h5_spatial.py",
        repo_root / "src" / "crlm_v2" / "mechanism" / "wetlab_hypothesis_spec.py",
        repo_root / "src" / "crlm_v2" / "reporting" / "__init__.py",
        repo_root / "src" / "crlm_v2" / "reporting" / "build_tables_and_figures.py",
        repo_root / "src" / "crlm_v2" / "reporting" / "verify_v2_integrity.py",
        repo_root / "scripts" / "m7_run_mechanism_and_spatial.py",
        repo_root / "scripts" / "m8_verify_and_package_report.py",
    ]
    assert scan_source_tree_for_determinism_violations(owned_prod_files) == []
    assert scan_codebase_for_leakage_violations(owned_prod_files) == []

    banned_path_methods = {"read_text", "write_text", "read_bytes", "write_bytes"}
    io_violations: List[str] = []
    for pf in owned_prod_files:
        tree = ast.parse(pf.read_text(encoding="utf-8"), filename=str(pf))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id == "open":
                    io_violations.append(f"{pf.name}:{node.lineno}: bare open()")
                elif isinstance(node.func, ast.Attribute) and node.func.attr in banned_path_methods:
                    io_violations.append(f"{pf.name}:{node.lineno}: .{node.func.attr}()")
    assert io_violations == [], f"Prohibited unguarded file I/O calls found: {io_violations}"


@pytest.mark.stage_m7
def test_m7_script_end_to_end_synthetic_sandbox_and_panel_contract(
    repo_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make_synthetic_h5_matrix: Callable[..., Path],
) -> None:
    """Verify 4-slide GSE335552 panel contract, canonical `artifacts/m6_unsealed_staging/primary/` index handoff
    (`P0-2`), valid auxiliary `GSE203608` (`conservative_nonzero_only`) non-interference (`P0-3`),
    `--nonmet-315534-donors` canonical override rejection (`P1-1`), missing payload `mask_mode` rejection (`P1-2`),
    unified spatial CSV schemas (`P1-11`), Dev-only provenance isolation on pathway outputs (`P1-5`),
    and negative H5 rejection.
    """
    shared_309 = [f"SH_{i:03d}" for i in range(CANONICAL_GSE335552_SHARED_GENES)]
    extra_153 = [f"EX462_{i:03d}" for i in range(462 - CANONICAL_GSE335552_SHARED_GENES)]
    extra_10_m397 = [f"EX319_{i:03d}" for i in range(319 - CANONICAL_GSE335552_SHARED_GENES)]
    slides_4: List[XeniumSlideData] = []
    for sid, spec in sorted(CANONICAL_GSE335552_SLIDES.items()):
        glist = [*shared_309, *extra_10_m397] if int(spec["expected_n_genes"]) == 319 else [*shared_309, *extra_153]
        slides_4.append(
            XeniumSlideData(
                slide_id=sid,
                donor_id=str(spec["donor"]),
                tissue_type=str(spec["tissue"]),
                cell_ids=np.asarray(["C1"], dtype=object),
                x_centroid=np.asarray([10.0], dtype=np.float64),
                y_centroid=np.asarray([10.0], dtype=np.float64),
                genes=np.asarray(glist, dtype=object),
                gene_ids=np.asarray(glist, dtype=object),
                matrix=sp.csr_matrix(np.ones((1, len(glist)), dtype=np.int32)),
                measured_genes=frozenset(glist),
                qc_pass_mask=np.ones(1, dtype=bool),
                h5_path="",
                parquet_path="",
                was_reordered_to_align=False,
            )
        )
    contract = verify_gse335552_panel_contract(slides_4)
    assert contract["shared_panel_intersection_count"] == 309

    bad_inter_slides = list(slides_4)
    m397_i = [i for i, s in enumerate(bad_inter_slides) if s.slide_id == "GSM9815456_tumor3_M397T"][0]
    m397 = bad_inter_slides[m397_i]
    g_308 = ["PRIVATE_SWAP_GENE", *m397.genes[1:].tolist()]
    bad_inter_slides[m397_i] = XeniumSlideData(
        **{**m397.__dict__, "genes": np.asarray(g_308, dtype=object), "gene_ids": np.asarray(g_308, dtype=object), "measured_genes": frozenset(g_308)}
    )
    assert bad_inter_slides[m397_i].n_genes == 319
    with pytest.raises(ValueError, match="shared panel intersection mismatch"):
        verify_gse335552_panel_contract(bad_inter_slides)

    with pytest.raises(ValueError, match="requires exactly 4 slides"):
        verify_gse335552_panel_contract([*slides_4, slides_4[0]])

    iso = tmp_path / "iso_m7_e2e"
    _make_synthetic_m5_m6_m7_repo(iso)
    for rel_cfg in ("configs/frozen_lineage_gate.yaml", "configs/frozen_subpop_gates.yaml"):
        (iso / rel_cfg).write_bytes((repo_root / rel_cfg).read_bytes())

    syn_genes = [f"G{i:03d}" for i in range(30)] + ["SPP1", "CD44", "FN1", "APOE", "EPCAM", "ACTA2", "HK1", "HK2"]
    (iso / "configs" / "gate_axis_g_gate.txt").write_text("\n".join(syn_genes) + "\n", encoding="utf-8")
    (iso / "configs" / "ontologies").mkdir(parents=True, exist_ok=True)
    gmt_p = iso / "configs" / "ontologies" / "syn_hallmark.gmt"
    gmt_bytes = ("SYN_PW_1\tdesc\t" + "\t".join(["SPP1", "FN1", "APOE", "G000", "G001", "G002"]) + "\n").encode("utf-8")
    gmt_p.write_bytes(gmt_bytes)
    (iso / "configs" / "allowed_ontologies.json").write_text(
        json.dumps(
            {
                "schema_version": "2.7.0",
                "ontologies": {
                    "syn_hallmark": {
                        "format": "gmt",
                        "local_rel_path": "configs/ontologies/syn_hallmark.gmt",
                        "name": "Synthetic Hallmark",
                        "non_crlm_general_purpose": True,
                        "sha256": hashlib.sha256(gmt_bytes).hexdigest(),
                        "version": "v1",
                    }
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    lr_nonempty = {
        "schema_version": "2.7.0",
        "hk200_genes": ["HK1", "HK2"],
        "axes": [
            {
                "axis_id": "AX_DISJ_SPP1_CD44",
                "sender_lineage": "Myeloid",
                "sender_subpop": "All_Myeloid",
                "receiver_lineage": "T_NK",
                "receiver_subpop": "All_T_NK",
                "ligand_genes": ["SPP1"],
                "receptor_genes": ["CD44"],
                "g_lr_denom": ["HK1", "HK2", "SPP1", "CD44"],
                "direction": 1,
            },
            {
                "axis_id": "AX_HOMO_UNEST",
                "sender_lineage": "Myeloid",
                "sender_subpop": "All_Myeloid",
                "receiver_lineage": "Myeloid",
                "receiver_subpop": "All_Myeloid",
                "ligand_genes": ["UNMEASURED_XENIUM_GENE"],
                "receptor_genes": ["CD44"],
                "g_lr_denom": ["HK1", "HK2", "UNMEASURED_XENIUM_GENE", "CD44"],
                "direction": 1,
            },
        ],
    }
    lr_f = iso / "artifacts" / "m5" / "frozen_lr_family.json"
    lr_f.write_text(json.dumps(lr_nonempty, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    lock_f = iso / "artifacts" / "m5" / "FREEZE_LOCK.json"
    lock_obj = json.loads(lock_f.read_text(encoding="utf-8"))
    lock_obj["frozen_artifact_sha256"]["artifacts/m5/frozen_lr_family.json"] = sha256_file(lr_f)
    lock_f.write_text(json.dumps(lock_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    (iso / "artifacts" / "m0").mkdir(parents=True, exist_ok=True)
    (iso / "artifacts" / "m0" / "external_feasibility_gate.json").write_text(
        json.dumps(
            {
                "gse225857_identity_audit": {
                    "code_classifications": {
                        "s0107": {"classification": "TRACEABLE_UNIQUE", "clinical_patient_id": "P0107"},
                        "s0999": {"classification": "TRACEABLE_UNIQUE", "clinical_patient_id": ""},
                        "s0816": {"classification": "UNTRACEABLE_EXCLUDED", "clinical_patient_id": ""},
                    }
                },
                "public_download_availability": {
                    "GSE315534": {"crlm_patients": ["P1", "P2", "P3"]}
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # P0-2 & P0-3: Write 19-column M6 external bags index at ACTUAL M6 writer location
    # (`artifacts/m6_unsealed_staging/primary/m6_external_bags_index.parquet`) AND include a valid auxiliary
    # `GSE203608` pooled bag with `mask_mode = conservative_nonzero_only`!
    bags_dir = iso / "artifacts" / "m6_unsealed_staging" / "primary"
    bags_dir.mkdir(parents=True, exist_ok=True)
    bag_genes = ["HK1", "HK2", "SPP1", "CD44", "G000"]
    meas_sha = hashlib.sha256("\n".join(sorted(bag_genes)).encode("utf-8")).hexdigest()
    idx_rows: List[Dict[str, Any]] = []

    def _write_m6_shaped_bag(cohort: str, donor: str, tissue: str, lib_uid: str, lin: str, lig_c: int, rec_c: int) -> Path:
        mmode = (
            MASK_MODE_CONSERVATIVE_NONZERO
            if cohort in {"GSE225857", "GSE203608"}
            else MASK_MODE_RAW_FEATURES
        )
        b_key = f"{cohort}::{donor}::{tissue}::{lib_uid}::{lin}"
        slug = b_key.replace("::", "__")
        meta_p = bags_dir / f"{slug}.meta.json"
        mat_p = bags_dir / f"{slug}.matrix.npz"
        mat = sp.csr_matrix(np.tile(np.array([45, 45, lig_c, rec_c, 5], dtype=np.int32), (12, 1)))
        sp.save_npz(mat_p, mat)
        meta_p.write_text(
            json.dumps(
                {
                    "bag_key": b_key,
                    "cohort_id": cohort,
                    "donor_uid": donor,
                    "tissue_type": tissue,
                    "lesion_uid": f"{donor}_{tissue}",
                    "library_uid": lib_uid,
                    "lineage": lin,
                    "mask_mode": mmode,
                    "barcodes": [f"{slug}_c{i}" for i in range(12)],
                    "genes": bag_genes,
                    "value_scale": "raw_counts",
                    "measured_genes": bag_genes,
                }
            ),
            encoding="utf-8",
        )
        idx_rows.append(
            {
                "bag_key": b_key,
                "cohort_id": cohort,
                "donor_uid": donor,
                "tissue_type": tissue,
                "organ_code": tissue,
                "stimulation_condition": "unstimulated",
                "mask_mode": mmode,
                "annotation_version": "v1",
                "sample_type": tissue,
                "is_mss_pair": True,
                "treatment_group": "naive",
                "lesion_uid": f"{donor}_{tissue}",
                "library_uid": lib_uid,
                "lineage": lin,
                "is_eligible": False,
                "bag_status": "ABSTAIN_LOW_CELL_COUNT",
                "mask_sha256": meas_sha,
                "meta_rel_path": meta_p.relative_to(iso).as_posix(),
                "matrix_rel_path": mat_p.relative_to(iso).as_posix(),
            }
        )
        return meta_p

    first_primary_meta_p: Optional[Path] = None
    for lin in ("Myeloid", "T_NK"):
        mp_225 = _write_m6_shaped_bag("GSE225857", "s0107", "PT", "LIB_225_PT", lin, 5, 5)
        if first_primary_meta_p is None:
            first_primary_meta_p = mp_225
        _write_m6_shaped_bag("GSE225857", "P0107", "LM", "LIB_225_LM", lin, 20, 20)
        _write_m6_shaped_bag("GSE225857", "s0999", "PT", "LIB_999_PT", lin, 50, 50)
        _write_m6_shaped_bag("GSE225857", "s0999", "LM", "LIB_999_LM", lin, 1, 1)
        _write_m6_shaped_bag("GSE315534", "P1", "PT", "LIB_P1_PT", lin, 5, 5)
        _write_m6_shaped_bag("GSE315534", "P1", "LM", "LIB_P1_LM", lin, 25, 25)
        _write_m6_shaped_bag("GSE315534", "P4", "PT", "LIB_P4_PT", lin, 80, 80)
        _write_m6_shaped_bag("GSE315534", "P4", "LM", "LIB_P4_LM", lin, 1, 1)
        # Auxiliary GSE203608 pooled bag with `conservative_nonzero_only` MUST NOT abort M7 (`P0-3`)!
        _write_m6_shaped_bag("GSE203608", "D09", "PT", "LIB_203_PT", lin, 10, 10)

    idx_pq = bags_dir / "m6_external_bags_index.parquet"
    pd.DataFrame(idx_rows).to_parquet(idx_pq, index=False)
    idx_sha = sha256_file(idx_pq)
    (iso / "artifacts" / "m6" / "m6_summary_report.json").write_text(
        json.dumps(
            {
                "schema_version": "2.7.0",
                "n_external_prediction_rows": 24,
                "n_adjudications": 1,
                "gse335552_strictly_excluded": True,
                "primary_external_bags_index_rel_path": idx_pq.relative_to(iso).as_posix(),
                "primary_external_bags_index_sha256": idx_sha,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    h5_p = make_synthetic_h5_matrix(
        iso / "syn_xenium" / "M131N_cell_feature_matrix.h5",
        genes=["SPP1", "CD44", "EPCAM", "ACTA2", "HK1", "CD3D", "CD3E", "LYZ", "CSF1R"],
        barcodes=["X1", "X2"],
        counts_cells_by_genes=np.array([[5, 0, 4, 0, 10, 0, 0, 15, 15], [0, 6, 0, 5, 10, 15, 15, 0, 0]], dtype=np.int32),
    )
    pq_p = _write_gzipped_cells_parquet(
        iso / "syn_xenium" / "M131N_cells.parquet.gz",
        pd.DataFrame({"cell_id": ["X2", "X1"], "x_centroid": [25.0, 15.0], "y_centroid": [35.0, 20.0]}),
    )

    monkeypatch.setenv("CRLM_SANDBOX_ACTIVE", "1")
    monkeypatch.setenv("CRLM_SANDBOX_STAGE", "M7_M8")
    monkeypatch.setenv("CRLM_SANDBOX_MODE", "bwrap")
    monkeypatch.setenv("CRLM_REPO_ROOT", str(iso))

    summary_path = iso / "artifacts" / "m6" / "m6_summary_report.json"
    m6_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    m6_summary["primary_external_bags_index_rel_path"] = idx_pq.relative_to(iso).as_posix()
    m6_summary["primary_external_bags_index_sha256"] = sha256_file(idx_pq)
    summary_path.write_text(json.dumps(m6_summary), encoding="utf-8")
    dag_setup = ProvenanceDAG(iso)
    for fp in sorted((iso / "configs").rglob("*")) + sorted((iso / "artifacts").rglob("*")):
        if fp.is_file() and fp.name != "provenance_dag.json" and not fp.name.startswith("."):
            if "audit_logs" in fp.parts or "v2_cache" in fp.parts:
                continue
            dag_setup.record_artifact(fp, stage="M7_M8", producer="test_setup")
    dag_setup.save()

    m7_mod = _load_script_module(repo_root / "scripts" / "m7_run_mechanism_and_spatial.py", "m7_e2e_testmod")

    # P0-2 & P1-1: Alternate index under `artifacts/m6/` OR `--nonmet-315534-donors P1` MUST be rejected without test override!
    alt_idx = iso / "artifacts" / "m6" / "alternate_index.parquet"
    alt_idx.write_bytes(idx_pq.read_bytes())
    with pytest.raises(ValueError, match="non_canonical_external_bags_index"):
        m7_mod.run_m7_mechanism_and_spatial(iso, external_bags_index=alt_idx)
    alt_idx.unlink()
    with pytest.raises(ValueError, match="nonmet_315534_donors"):
        m7_mod.run_m7_mechanism_and_spatial(iso, nonmet_315534_donors=["P1"])

    m7_out = iso / "artifacts" / "m7_e2e_out"
    m7_inputs = dict(
        xenium_slide_specs=[
            {
                "slide_id": "GSM9815457_AdjNormal_M131N",
                "donor_id": "M131",
                "tissue_type": "NL",
                "h5_path": h5_p,
                "cells_parquet_path": pq_p,
            }
        ],
        verify_canonical_gse335552_panel=False,
        ontology_ids=("syn_hallmark",),
        n_perm_gsea=50,
        n_perm_spatial=20,
        register_provenance=True,
        output_dir=m7_out,
        allow_non_canonical_test_overrides=True,
    )
    res = m7_mod.run_m7_mechanism_and_spatial(iso, **m7_inputs)
    assert res["stage"] == "M7_M8"
    spatial_tables = ("m7_xenium_spatial_disjoint_results.csv", "homotypic_or_nested_descriptive_ring_summary.csv")
    serial_tables = [(m7_out / name).read_bytes() for name in spatial_tables]
    m7_mod.run_m7_mechanism_and_spatial(iso, **m7_inputs, n_workers=2)
    assert [(m7_out / name).read_bytes() for name in spatial_tables] == serial_tables
    lr_res_df = pd.read_csv(m7_out / "m7_liana_frozen_family_results.csv").set_index("axis_id")
    assert int(lr_res_df.loc["AX_DISJ_SPP1_CD44", "n_pair"]) == 2
    assert float(lr_res_df.loc["AX_DISJ_SPP1_CD44", "mu_all_pairs_oriented"]) > 0.0

    index_bytes = idx_pq.read_bytes()
    pd.read_parquet(idx_pq).iloc[::-1].to_parquet(idx_pq, index=False)
    assert sha256_file(idx_pq) != m6_summary["primary_external_bags_index_sha256"]
    with pytest.raises(ValueError, match="primary external bags index SHA-256 mismatch"):
        m7_mod.run_m7_mechanism_and_spatial(iso, **m7_inputs)
    idx_pq.write_bytes(index_bytes)

    disj_df = pd.read_csv(m7_out / "m7_xenium_spatial_disjoint_results.csv")
    ring_df = pd.read_csv(m7_out / "homotypic_or_nested_descriptive_ring_summary.csv")
    assert tuple(disj_df.columns) == XENIUM_DISJOINT_TABLE_COLUMNS
    assert tuple(ring_df.columns) == XENIUM_HOMOTYPIC_RING_COLUMNS
    assert list(disj_df["axis_id"]) == ["AX_DISJ_SPP1_CD44"]
    assert list(ring_df["axis_id"]) == ["AX_HOMO_UNEST"]
    assert list(ring_df["status"]) == ["SLIDE_SPATIAL_MISSING_GENES"]

    dag_after_m7 = json.loads((iso / "artifacts" / "provenance_dag.json").read_text(encoding="utf-8"))
    pw_node_key = (m7_out / "m7_pathway_gsea_results.csv").relative_to(iso).as_posix()
    pw_inp_paths = [str(x["path"]) for x in dag_after_m7["nodes"][pw_node_key]["inputs"]]
    assert all(("m6_unsealed_staging" not in p and "syn_xenium" not in p) for p in pw_inp_paths)

    dag_check = verify_v2_integrity(iso, scan_dirs=[m7_out], firewall_stage="M7_M8")
    assert dag_check.ok is True, f"M7 provenance check failed: {dag_check.to_dict()}"

    # P1-2: Deleting `mask_mode` from `.meta.json` while leaving it in index MUST raise ValueError!
    assert first_primary_meta_p is not None
    orig_meta_bytes = first_primary_meta_p.read_bytes()
    meta_no_mm = json.loads(orig_meta_bytes.decode("utf-8"))
    meta_no_mm.pop("mask_mode", None)
    first_primary_meta_p.write_text(json.dumps(meta_no_mm), encoding="utf-8")
    sub_cfg_loaded = yaml.safe_load((iso / "configs" / "frozen_subpop_gates.yaml").read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="unpinned external bags index"):
        m7_mod._load_exported_external_bags(
            iso, idx_pq, gate_axis_genes=syn_genes, subpop_cfg=sub_cfg_loaded, require_index_sha256_pin=True,
        )
    with pytest.raises(ValueError, match="mask_mode"):
        m7_mod._load_exported_external_bags(
            iso,
            idx_pq,
            gate_axis_genes=syn_genes,
            subpop_cfg=sub_cfg_loaded,
        )
    first_primary_meta_p.write_bytes(orig_meta_bytes)

    # P0-7: Missing or exploratory `mask_mode` on injected bags MUST raise ValueError immediately!
    b_inj = BagExpressionInput(
        cohort_id="GSE225857",
        donor_uid="s0107",
        tissue_type="PT",
        lesion_uid="L1",
        library_uid="L1",
        lineage="Myeloid",
        barcodes=np.asarray(["c0"], dtype=object),
        genes=np.asarray(["G1"], dtype=object),
        matrix=sp.csr_matrix(np.ones((1, 1), dtype=np.int32)),
        value_scale="raw_counts",
        measured_genes=frozenset({"G1"}),
        is_eligible=True,
        bag_status="ELIGIBLE",
    )
    with pytest.raises(ValueError, match="mask_mode"):
        m7_mod._filter_primary_ext_e1_bags({"Myeloid": [b_inj]}, repo_root=iso, mask_modes_by_bag_key=None)
    with pytest.raises(ValueError, match="mask_mode"):
        m7_mod._filter_primary_ext_e1_bags(
            {"Myeloid": [b_inj]},
            repo_root=iso,
            mask_modes_by_bag_key={b_inj.bag_key: MASK_MODE_EXPLORATORY_HEADER},
        )

    bad_neg_h5 = make_synthetic_h5_matrix(
        iso / "syn_xenium" / "neg_counts.h5",
        genes=["SPP1", "CD44"],
        barcodes=["X1", "X2"],
        counts_cells_by_genes=np.array([[-1, 0], [0, 5]], dtype=np.int32),
    )
    with pytest.raises(ValueError, match="negative or non-finite"):
        load_aligned_xenium_slide(
            slide_id="NEG_TEST",
            donor_id="D_NEG",
            tissue_type="LM",
            h5_path=bad_neg_h5,
            cells_parquet_path=pq_p,
            stage="M7_M8",
            repo_root=iso,
        )
